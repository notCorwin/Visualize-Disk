//! A single FIFO owns the scene and its layouts. Each command for the current
//! generation produces exactly one reply, including commands that change nothing.
use crate::{
    LayoutMode, NodeId, RenderTimer, SceneStats, TileInfo, ViewportKey, defer_drop,
    file_actions::TargetKind,
    render, scan,
    scan_session::{BatchKind, StreamRoot},
    scene::{self, LayoutTree, SceneTree},
    treemap,
    watcher::{DirectoryUpdates, ScanDepth},
};
use std::{
    collections::{BTreeSet, HashMap},
    path::PathBuf,
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicU64, Ordering},
        mpsc,
    },
};

pub(super) enum WorkerCmd {
    LoadScan {
        scan: scan::ScanResult,
        viewport: ViewportKey,
        mode: LayoutMode,
    },
    Reconcile(scan::ScanResult),
    StreamBatch {
        start: Option<StreamRoot>,
        batch: scan::ScanBatch,
        kind: BatchKind,
        viewport: ViewportKey,
        mode: LayoutMode,
    },
    SetLayoutMode(LayoutMode),
    Resize([usize; 2]),
    Remove {
        path: PathBuf,
        identity: scan::FileIdentity,
        kind: TargetKind,
    },
    WatchEvents(DirectoryUpdates),
}

impl WorkerCmd {
    fn replaces_scene(&self) -> bool {
        matches!(
            self,
            Self::LoadScan { .. } | Self::StreamBatch { start: Some(_), .. }
        )
    }

    fn timing_label(&self) -> &'static str {
        match self {
            Self::LoadScan { .. } | Self::Reconcile(_) => "worker-scan-result",
            Self::StreamBatch {
                kind: BatchKind::Final,
                ..
            } => "worker-final-batch",
            Self::StreamBatch { .. } => "worker-stream-batch",
            Self::SetLayoutMode(_) => "worker-mode",
            Self::Resize(_) => "worker-resize",
            Self::Remove { .. } | Self::WatchEvents(_) => "worker-dirty",
        }
    }
}

pub(super) enum WorkerEvent {
    FullFrame {
        bounds: treemap::Rect,
        patch: render::RasterPatch,
        tiles: HashMap<NodeId, TileInfo>,
        regions: Vec<scene::DirectoryRegion>,
        stats: SceneStats,
        mode: LayoutMode,
    },
    Patch {
        patches: Vec<render::RasterPatch>,
        removed_ids: Vec<NodeId>,
        upserted_tiles: Vec<TileInfo>,
        regions: Vec<scene::DirectoryRegion>,
        stats: SceneStats,
    },
    Stats(SceneStats),
    Unchanged,
    Failed,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct WorkId {
    pub generation: u64,
    sequence: u64,
}

pub(super) struct SceneWorker {
    tx: mpsc::Sender<(WorkId, WorkerCmd)>,
    rx: mpsc::Receiver<(WorkId, WorkerEvent)>,
    token: Arc<AtomicU64>,
    cancel: Arc<AtomicBool>,
    submitted: WorkId,
    completed: WorkId,
}

impl SceneWorker {
    pub fn spawn(
        wake: Arc<dyn Fn() + Send + Sync>,
        use_metal: bool,
        previous_generation: u64,
    ) -> Self {
        let (tx, commands) = mpsc::channel::<(WorkId, WorkerCmd)>();
        let (replies, rx) = mpsc::channel();
        // Retain generation ordering if a failed worker is replaced while
        // a map (and possibly a file operation) from the old one is visible.
        let initial = WorkId {
            generation: previous_generation,
            sequence: 0,
        };
        let token = Arc::new(AtomicU64::new(previous_generation));
        let cancel = Arc::new(AtomicBool::new(false));
        let worker_token = token.clone();
        let worker_cancel = cancel.clone();

        std::thread::spawn(move || {
            let mut scene = None;
            while let Ok((id, cmd)) = commands.recv() {
                let job = RenderJob {
                    token: &worker_token,
                    generation: id.generation,
                    cancel: &worker_cancel,
                    use_metal,
                };
                if job.obsolete() {
                    continue;
                }
                let _timer = RenderTimer::start(cmd.timing_label());
                let event = job.execute(&mut scene, cmd);
                if !job.obsolete() {
                    if replies
                        .send((id, event.unwrap_or(WorkerEvent::Failed)))
                        .is_err()
                    {
                        break;
                    }
                    wake();
                }
            }
        });

        Self {
            tx,
            rx,
            token,
            cancel,
            submitted: initial,
            completed: initial,
        }
    }

    pub fn current_generation(&self) -> u64 {
        self.submitted.generation
    }

    pub fn busy(&self) -> bool {
        self.completed != self.submitted
    }

    pub fn submit(&mut self, cmd: WorkerCmd) -> Result<WorkId, ()> {
        let mut id = self.submitted;
        if cmd.replaces_scene() {
            id.generation = self.token.fetch_add(1, Ordering::Relaxed) + 1;
        }
        id.sequence += 1;
        self.tx.send((id, cmd)).map_err(|_| ())?;
        self.submitted = id;
        Ok(id)
    }

    pub fn try_recv(&mut self) -> Result<(WorkId, WorkerEvent), mpsc::TryRecvError> {
        loop {
            let (id, event) = self.rx.try_recv()?;
            if id.generation == self.current_generation() {
                self.completed = id;
                return Ok((id, event));
            }
            defer_drop(event);
        }
    }
}

impl Drop for SceneWorker {
    fn drop(&mut self) {
        self.cancel.store(true, Ordering::Relaxed);
        self.token.fetch_add(1, Ordering::Relaxed);
    }
}

impl From<&SceneTree> for SceneStats {
    fn from(tree: &SceneTree) -> Self {
        Self {
            root: tree.root.clone(),
            real_root: tree.real_root.clone(),
            total_files: tree.total_files(),
            leaf_files: tree.leaf_files(),
            total_bytes: tree.total_bytes(),
            skipped: tree.skipped,
            errors: tree.errors.clone(),
            elapsed: tree.elapsed,
        }
    }
}

struct WorkerScene {
    tree: SceneTree,
    // A stream can report directory facts before the first drawable batch.
    layouts: Option<ModeLayouts>,
}

struct ModeLayouts {
    active: LayoutTree,
    physical_size: [usize; 2],
    // There are two modes. Only the inactive tree needs deferred edits.
    inactive: Option<CachedLayout>,
}

struct CachedLayout {
    tree: LayoutTree,
    physical_size: [usize; 2],
    pending: Option<PendingEdits>,
}

struct PendingEdits {
    dirty: BTreeSet<usize>,
    kind: EditKind,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum EditKind {
    Streaming,
    Incremental,
}

impl ModeLayouts {
    fn mark_dirty(&mut self, dirty: &[usize], kind: EditKind) {
        if let Some(cache) = &mut self.inactive
            && !dirty.is_empty()
        {
            let pending = cache.pending.get_or_insert_with(|| PendingEdits {
                dirty: BTreeSet::new(),
                kind,
            });
            pending.dirty.extend(dirty);
            if kind == EditKind::Streaming {
                pending.kind = kind;
            }
        }
    }
}

struct RenderJob<'a> {
    token: &'a AtomicU64,
    generation: u64,
    cancel: &'a AtomicBool,
    use_metal: bool,
}

impl RenderJob<'_> {
    fn obsolete(&self) -> bool {
        self.token.load(Ordering::Relaxed) != self.generation || self.cancel.load(Ordering::Relaxed)
    }

    fn execute(&self, scene: &mut Option<WorkerScene>, cmd: WorkerCmd) -> Option<WorkerEvent> {
        match cmd {
            WorkerCmd::LoadScan {
                scan,
                viewport,
                mode,
            } => {
                let tree = SceneTree::from_scan(scan);
                let size = render::capped_size(viewport.physical_size);
                let layouts = self.build(&tree, viewport.bounds(), size, mode)?;
                let event = self.frame(&tree, &layouts)?;
                *scene = Some(WorkerScene {
                    tree,
                    layouts: Some(layouts),
                });
                Some(event)
            }
            WorkerCmd::StreamBatch {
                start,
                batch,
                kind,
                viewport,
                mode,
            } => {
                if let Some(start) = start {
                    *scene = Some(WorkerScene {
                        tree: SceneTree::empty_for_stream(
                            start.root,
                            start.real_root,
                            start.identity,
                        ),
                        layouts: None,
                    });
                }
                self.stream(scene.as_mut()?, batch, kind, viewport, mode)
            }
            WorkerCmd::SetLayoutMode(mode) => {
                let scene = scene.as_mut()?;
                let Some(layouts) = scene.layouts.as_mut() else {
                    // The first drawable batch carries the latest requested mode.
                    return Some(WorkerEvent::Unchanged);
                };
                if layouts.active.mode == mode {
                    return Some(WorkerEvent::Unchanged);
                }
                self.switch_mode(&scene.tree, layouts, mode)?;
                self.frame(&scene.tree, layouts)
            }
            WorkerCmd::Resize(size) => {
                let scene = scene.as_mut()?;
                let layouts = scene.layouts.as_mut()?;
                let size = render::capped_size(size);
                if size == layouts.physical_size {
                    return Some(WorkerEvent::Unchanged);
                }
                self.resize(&scene.tree, layouts, size)
            }
            WorkerCmd::Reconcile(scan) => {
                let scene = scene.as_mut()?;
                let dirty = scene.tree.reconcile_scan(scan)?;
                self.patch(scene, &dirty, EditKind::Incremental)
            }
            WorkerCmd::Remove {
                path,
                identity,
                kind,
            } => {
                let scene = scene.as_mut()?;
                let dirty = match kind {
                    TargetKind::File => scene.tree.remove_file(&path, identity),
                    TargetKind::Directory => scene.tree.remove_directory(&path, identity),
                };
                if dirty.is_empty() {
                    return Some(WorkerEvent::Unchanged);
                }
                self.patch(scene, &dirty, EditKind::Incremental)
            }
            WorkerCmd::WatchEvents(updates) => {
                let scene = scene.as_mut()?;
                let dirty = self.watch(&mut scene.tree, updates);
                if dirty.is_empty() {
                    return Some(WorkerEvent::Unchanged);
                }
                self.patch(scene, &dirty, EditKind::Incremental)
            }
        }
    }

    fn stream(
        &self,
        scene: &mut WorkerScene,
        batch: scan::ScanBatch,
        kind: BatchKind,
        viewport: ViewportKey,
        mode: LayoutMode,
    ) -> Option<WorkerEvent> {
        let tree = &mut scene.tree;
        let dirty = tree.apply_stream_batch(batch);
        let Some(layouts) = &mut scene.layouts else {
            if kind == BatchKind::Preview && tree.total_files() == 0 {
                return Some(WorkerEvent::Unchanged);
            }
            let size = match kind {
                BatchKind::Preview => render::stream_preview_size(viewport.physical_size),
                BatchKind::Final => render::capped_size(viewport.physical_size),
            };
            let layouts = self.build(tree, viewport.bounds(), size, mode)?;
            let event = self.frame(tree, &layouts)?;
            scene.layouts = Some(layouts);
            return Some(event);
        };

        let size = render::capped_size(viewport.physical_size);
        if kind == BatchKind::Final && size != layouts.physical_size {
            layouts.mark_dirty(&dirty, EditKind::Streaming);
            if !dirty.is_empty() {
                self.apply(tree, &mut layouts.active, size, &dirty, EditKind::Streaming)?;
            }
            // The replacement frame includes every visible tile and final stats.
            // No separate patch or completion message can race the upgrade.
            return self.resize(tree, layouts, size);
        }
        self.patch(scene, &dirty, EditKind::Streaming)
    }

    fn build(
        &self,
        tree: &SceneTree,
        bounds: treemap::Rect,
        size: [usize; 2],
        mode: LayoutMode,
    ) -> Option<ModeLayouts> {
        let _timer = RenderTimer::start("full-layout");
        let px = render::logical_pixel_size(bounds, size);
        Some(ModeLayouts {
            active: LayoutTree::build(tree, bounds, px, mode, self.token, self.generation)?,
            physical_size: size,
            inactive: None,
        })
    }

    fn frame(&self, tree: &SceneTree, layouts: &ModeLayouts) -> Option<WorkerEvent> {
        let layout = &layouts.active;
        let patch = {
            let _timer = RenderTimer::start("full-raster-preparation");
            layout.raster_full_for_backend(
                layouts.physical_size,
                self.token,
                self.generation,
                self.use_metal,
            )?
        };
        Some(WorkerEvent::FullFrame {
            bounds: layout.bounds,
            patch,
            tiles: layout.collect_visible_tiles(tree),
            regions: layout.directory_regions(tree),
            stats: tree.into(),
            mode: layout.mode,
        })
    }

    fn apply(
        &self,
        tree: &SceneTree,
        layout: &mut LayoutTree,
        size: [usize; 2],
        dirty: &[usize],
        kind: EditKind,
    ) -> Option<scene::LayoutDiff> {
        let px = render::logical_pixel_size(layout.bounds, size);
        match kind {
            EditKind::Streaming => {
                layout.apply_dirty_streaming(tree, dirty, px, self.token, self.generation)
            }
            EditKind::Incremental => {
                layout.apply_dirty(tree, dirty, px, self.token, self.generation)
            }
        }
    }

    fn resize(
        &self,
        tree: &SceneTree,
        layouts: &mut ModeLayouts,
        size: [usize; 2],
    ) -> Option<WorkerEvent> {
        self.apply(tree, &mut layouts.active, size, &[0], EditKind::Incremental)?;
        layouts.physical_size = size;
        self.frame(tree, layouts)
    }

    fn patch(
        &self,
        scene: &mut WorkerScene,
        dirty: &[usize],
        kind: EditKind,
    ) -> Option<WorkerEvent> {
        let layouts = scene.layouts.as_mut()?;
        let tree = &scene.tree;
        if dirty.is_empty() {
            // Even an empty final batch or unchanged rescan can change errors and elapsed time.
            return Some(WorkerEvent::Stats(tree.into()));
        }
        layouts.mark_dirty(dirty, kind);
        let size = layouts.physical_size;
        let layout = &mut layouts.active;
        let diff = self.apply(tree, layout, size, dirty, kind)?;
        let patches = layout.raster_dirty_for_backend(
            &diff.dirty_rects,
            size,
            self.token,
            self.generation,
            self.use_metal,
        )?;
        Some(WorkerEvent::Patch {
            patches,
            removed_ids: diff.removed_ids,
            upserted_tiles: diff.upserted_tiles,
            regions: layout.directory_regions(tree),
            stats: tree.into(),
        })
    }

    fn switch_mode(
        &self,
        tree: &SceneTree,
        layouts: &mut ModeLayouts,
        mode: LayoutMode,
    ) -> Option<()> {
        let size = layouts.physical_size;
        let next = if let Some(mut cache) = layouts.inactive.take() {
            debug_assert_eq!(cache.tree.mode, mode);
            if let Some(pending) = cache.pending {
                let dirty: Vec<_> = pending.dirty.into_iter().collect();
                self.apply(tree, &mut cache.tree, size, &dirty, pending.kind)?;
            }
            if cache.physical_size != size {
                self.apply(tree, &mut cache.tree, size, &[0], EditKind::Incremental)?;
            }
            cache.tree
        } else {
            self.build(tree, layouts.active.bounds, size, mode)?.active
        };
        layouts.inactive = Some(CachedLayout {
            tree: std::mem::replace(&mut layouts.active, next),
            physical_size: size,
            pending: None,
        });
        Some(())
    }

    fn watch(&self, tree: &mut SceneTree, mut updates: DirectoryUpdates) -> Vec<usize> {
        let mut all_dirty = Vec::new();
        // Path ordering visits a parent before its descendants. A subtree
        // request can thus upgrade any pending shallow scan of its children.
        while let Some((path, depth)) = updates.pop_first() {
            if self.obsolete() {
                break;
            }
            if !path.starts_with(&tree.root) {
                continue;
            }
            let Ok(snapshot) =
                scan::scan_single_directory(&tree.root, &tree.real_root, &path, self.cancel)
            else {
                break;
            };
            if depth == ScanDepth::Subtree
                && let Some(snapshot) = &snapshot
            {
                for (child, _) in &snapshot.subdirs {
                    updates.insert(child.clone(), ScanDepth::Subtree);
                }
            }
            let (dirty, new_subdirs) = tree.apply_dir_snapshot(&path, snapshot);
            all_dirty.extend(dirty);
            for child in new_subdirs {
                updates.insert(child, ScanDepth::Subtree);
            }
        }
        all_dirty
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{App, MapState, ScanState, tests::snapshot};
    use eframe::egui::{Context, Vec2};
    use std::time::Duration;

    fn worker() -> (SceneWorker, mpsc::Receiver<()>) {
        let (tx, wake) = mpsc::channel();
        let worker = SceneWorker::spawn(
            Arc::new(move || {
                let _ = tx.send(());
            }),
            false,
            0,
        );
        (worker, wake)
    }

    fn load() -> WorkerCmd {
        WorkerCmd::LoadScan {
            scan: snapshot(),
            viewport: ViewportKey::new(Vec2::new(120., 80.), 1.),
            mode: LayoutMode::Size,
        }
    }

    #[test]
    fn only_the_last_reply_releases_the_worker() {
        let (mut worker, wake) = worker();
        let load = worker.submit(load()).unwrap();
        let no_change = worker
            .submit(WorkerCmd::SetLayoutMode(LayoutMode::Size))
            .unwrap();
        let resize = worker.submit(WorkerCmd::Resize([96, 64])).unwrap();
        for _ in 0..3 {
            wake.recv_timeout(Duration::from_secs(5)).unwrap();
        }
        assert!(worker.busy());
        assert_eq!(worker.try_recv().unwrap().0, load);
        assert!(worker.busy());
        assert!(matches!(worker.try_recv(), Ok((id, WorkerEvent::Unchanged)) if id == no_change));
        assert!(worker.busy());
        assert!(
            matches!(worker.try_recv(), Ok((id, WorkerEvent::FullFrame { patch, .. })) if id == resize && patch.size == [96, 64])
        );
        assert!(!worker.busy());
        assert!(matches!(worker.try_recv(), Err(mpsc::TryRecvError::Empty)));
    }

    #[test]
    fn replacing_a_root_discards_an_already_queued_frame() {
        let (mut worker, wake) = worker();
        let first = worker.submit(load()).unwrap();
        wake.recv_timeout(Duration::from_secs(5)).unwrap();
        let replacement = worker.submit(load()).unwrap();
        assert_ne!(first.generation, replacement.generation);
        wake.recv_timeout(Duration::from_secs(5)).unwrap();
        assert_eq!(worker.try_recv().unwrap().0, replacement);
        assert!(!worker.busy());
        assert!(matches!(worker.try_recv(), Err(mpsc::TryRecvError::Empty)));
    }

    #[test]
    fn final_frame_commits_once_even_with_another_command_in_flight() {
        let ctx = Context::default();
        let (worker, wake) = worker();
        let mut app = App::default();
        app.worker = Some(worker);
        let tx = app.scan.test_stream();
        let data = snapshot();
        let viewport = ViewportKey::new(Vec2::new(600., 96.), 2.);
        tx.send(scan::ScanStreamEvent::Started {
            root: data.root.clone(),
            real_root: data.root,
            root_identity: data.directories[0].identity,
        })
        .unwrap();
        tx.send(scan::ScanStreamEvent::Batch(scan::ScanBatch {
            directories: data.directories.to_vec(),
            files: data.files,
            ..Default::default()
        }))
        .unwrap();
        app.advance_scan(viewport, &ctx);
        wake.recv_timeout(Duration::from_secs(5)).unwrap();
        app.poll_worker(&ctx);
        let scene = app.ui_scene.as_ref().unwrap();
        assert!(matches!(scene.state, MapState::Partial));
        assert_eq!(
            scene.physical_size,
            render::stream_preview_size(viewport.physical_size)
        );
        let texture = scene.texture.id();
        assert!(!app.can_trash());

        tx.send(scan::ScanStreamEvent::Finished(scan::ScanBatch {
            elapsed: Duration::from_secs(7),
            skipped: 42,
            ..Default::default()
        }))
        .unwrap();
        app.advance_scan(viewport, &ctx);
        assert!(matches!(app.scan, ScanState::Drawing { .. }));
        assert!(!app.can_rescan() && !app.can_trash());
        app.set_layout_mode(LayoutMode::FileCount);
        wake.recv_timeout(Duration::from_secs(5)).unwrap();
        let (id, event) = app.worker.as_mut().unwrap().try_recv().unwrap();
        app.apply_worker_event(id, event, &ctx);
        let scene = app.ui_scene.as_ref().unwrap();
        assert_eq!(scene.texture.id(), texture);
        assert_eq!(scene.physical_size, viewport.physical_size);
        assert_eq!(scene.stats.elapsed, Duration::from_secs(7));
        assert_eq!(scene.stats.skipped, 42);
        assert!(matches!(app.scan, ScanState::Idle));
        assert!(app.can_trash());
        assert!(app.worker_busy() && !app.can_rescan());

        wake.recv_timeout(Duration::from_secs(5)).unwrap();
        app.poll_worker(&ctx);
        assert!(app.can_rescan() && app.can_trash());
        assert_eq!(app.ui_scene.as_ref().unwrap().mode, LayoutMode::FileCount);
        assert!(matches!(
            app.worker.as_mut().unwrap().try_recv(),
            Err(mpsc::TryRecvError::Empty)
        ));
    }

    #[test]
    fn disconnected_worker_keeps_the_visible_map_read_only_until_a_fresh_scan() {
        let ctx = Context::default();
        let (worker, wake) = worker();
        let mut app = App::default();
        app.worker = Some(worker);
        app.scan = ScanState::with_result(snapshot());
        let viewport = ViewportKey::new(Vec2::new(120., 80.), 1.);
        app.advance_scan(viewport, &ctx);
        wake.recv_timeout(Duration::from_secs(5)).unwrap();
        app.poll_worker(&ctx);
        let old = app.ui_scene.as_ref().unwrap().generation;
        assert!(app.can_trash());

        let (closed, rx) = mpsc::channel();
        drop(closed);
        app.worker.as_mut().unwrap().rx = rx;
        app.poll_worker(&ctx);
        assert!(app.worker.is_none() && app.partial_map());
        assert!(app.can_rescan() && !app.can_trash());
        assert_eq!(app.stats().unwrap().total_files, 3);

        app.scan = ScanState::with_result(snapshot());
        app.advance_scan(viewport, &ctx);
        // A click on the old map while the replacement is being drawn must
        // not select a different tile that happens to reuse its numeric ID.
        let id = *app.ui_scene.as_ref().unwrap().tiles.keys().next().unwrap();
        app.selected = Some(id);
        crate::tests::settle(&mut app, &ctx);
        let scene = app.ui_scene.as_ref().unwrap();
        assert_ne!(scene.generation, old);
        assert!(scene.tiles.contains_key(&id));
        assert!(app.selected.is_none());
        assert!(app.can_trash());
    }
}
