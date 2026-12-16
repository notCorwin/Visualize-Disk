#![cfg_attr(all(windows, not(test)), windows_subsystem = "windows")]

mod file_actions;
#[cfg(target_os = "macos")]
mod gpu;
mod permission;
mod platform;
mod render;
mod scan;
mod scan_session;
mod scene;
mod treemap;
mod ui;
mod watcher;
mod worker;

use scan_session::{ScanInterruption, ScanState, ScanUpdate};
use ui::configure;
#[cfg(test)]
use ui::tooltip_size;
use worker::{SceneWorker, WorkId, WorkerCmd, WorkerEvent};

#[cfg(test)]
use eframe::egui::Pos2;
use eframe::egui::{self, Color32, Rect, Vec2};
#[cfg(all(test, target_os = "macos"))]
use eframe::egui::{FontId, RichText};
use scene::{LayoutMode, NodeId, TileInfo};
use std::{
    collections::HashMap,
    hash::{Hash, Hasher},
    path::{Path, PathBuf},
    sync::{Arc, OnceLock, mpsc},
    time::{Duration, Instant},
};

pub(crate) const PALETTE_LEN: usize = 4;
// Adjacent folder colors are assigned by the layout engine. Direct files
// inherit the parent hue and vary in brightness within that family.
const PALETTE: [Color32; PALETTE_LEN] = [
    Color32::from_rgb(96, 148, 232),
    Color32::from_rgb(68, 187, 173),
    Color32::from_rgb(164, 142, 227),
    Color32::from_rgb(238, 176, 105),
];
const FILE_VALUE_STEPS: [f32; PALETTE_LEN] = [0.90, 0.96, 1.02, 1.08];

const RESIZE_DEBOUNCE: Duration = Duration::from_millis(120);

fn render_trace_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("VISUALIZE_DISK_RENDER_TIMING").as_deref() == Ok("1"))
}

struct RenderTimer {
    stage: &'static str,
    start: Instant,
}

impl RenderTimer {
    fn start(stage: &'static str) -> Option<Self> {
        render_trace_enabled().then(|| Self {
            stage,
            start: Instant::now(),
        })
    }

    fn report(stage: &str, start: Instant) {
        eprintln!(
            "visualize-disk render {stage} {:.3} ms",
            start.elapsed().as_secs_f64() * 1000.0
        );
    }
}

impl Drop for RenderTimer {
    fn drop(&mut self) {
        Self::report(self.stage, self.start);
    }
}

fn bytes(n: u64) -> String {
    let mut value = n as f64;
    let mut unit = "B";
    for next in ["KiB", "MiB", "GiB", "TiB", "PiB"] {
        if value < 1024.0 {
            break;
        }
        value /= 1024.0;
        unit = next;
    }
    if unit == "B" {
        format!("{n} B")
    } else {
        format!("{value:.1} {unit}")
    }
}

pub(crate) fn preferred_color_index(path: &Path) -> u8 {
    let mut h = std::collections::hash_map::DefaultHasher::new();
    path.hash(&mut h);
    (h.finish() as usize % PALETTE_LEN) as u8
}

/// Resolve a 4-color slot index with subtle depth lift (stacked-plate aerial
/// perspective) and optional sibling-file luminance variation.
pub(crate) fn tile_color(color_idx: u8, depth: u8, file_variant: Option<u8>) -> Color32 {
    let base = PALETTE[(color_idx as usize) % PALETTE_LEN];
    let depth_lift = 1.0 + (depth as f32 * 0.012).min(0.06);
    let variant = file_variant.map_or(1.0, |v| FILE_VALUE_STEPS[(v as usize) % PALETTE_LEN]);
    let factor = depth_lift * variant;
    let scale = |channel: u8| (channel as f32 * factor).round().clamp(0.0, 255.0) as u8;
    Color32::from_rgb(scale(base.r()), scale(base.g()), scale(base.b()))
}

fn defer_drop<T: Send + 'static>(value: T) {
    rayon::spawn(move || drop(value));
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum NoticeKind {
    Success,
    Info,
    Error,
}

struct Notice {
    text: String,
    kind: NoticeKind,
    expires: Option<Instant>,
}

impl Notice {
    fn new(text: String, kind: NoticeKind) -> Self {
        Self {
            text,
            kind,
            expires: (kind != NoticeKind::Error).then(|| Instant::now() + Duration::from_secs(5)),
        }
    }
    fn expired(&self) -> bool {
        self.expires
            .is_some_and(|deadline| Instant::now() >= deadline)
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct ViewportKey {
    logical_size: Vec2,
    physical_size: [usize; 2],
}

impl ViewportKey {
    fn new(size: Vec2, pixels_per_point: f32) -> Self {
        let logical_size = size.max(Vec2::splat(1.0)).ceil();
        let scale = pixels_per_point.max(0.1);
        Self {
            logical_size,
            physical_size: [
                (logical_size.x * scale).ceil() as usize,
                (logical_size.y * scale).ceil() as usize,
            ],
        }
    }

    fn bounds(self) -> treemap::Rect {
        treemap::Rect {
            x: 0.0,
            y: 0.0,
            w: self.logical_size.x,
            h: self.logical_size.y,
        }
    }
}

struct SceneStats {
    root: PathBuf,
    real_root: PathBuf,
    total_files: usize,
    leaf_files: usize,
    total_bytes: u64,
    skipped: u64,
    errors: Vec<String>,
    elapsed: Duration,
}

impl SceneStats {
    fn displayed_files(&self, mode: LayoutMode) -> usize {
        match mode {
            LayoutMode::Size => self.total_files,
            LayoutMode::FileCount => self.leaf_files,
        }
    }
}

#[derive(Default)]
enum MapRenderer {
    #[default]
    Cpu,
    #[cfg(target_os = "macos")]
    Metal(Box<gpu::Renderer>),
}

enum MapTexture {
    Cpu(egui::TextureHandle),
    #[cfg(target_os = "macos")]
    Metal(gpu::MapTexture),
}

impl MapTexture {
    fn id(&self) -> egui::TextureId {
        match self {
            Self::Cpu(texture) => texture.id(),
            #[cfg(target_os = "macos")]
            Self::Metal(texture) => texture.id(),
        }
    }
}

impl MapRenderer {
    fn uses_metal(&self) -> bool {
        match self {
            Self::Cpu => false,
            #[cfg(target_os = "macos")]
            Self::Metal(_) => true,
        }
    }

    fn create(&mut self, ctx: &egui::Context, patch: render::RasterPatch) -> MapTexture {
        match self {
            Self::Cpu => MapTexture::Cpu(ctx.load_texture(
                "disk-map",
                patch.into_cpu_image(),
                egui::TextureOptions::NEAREST,
            )),
            #[cfg(target_os = "macos")]
            Self::Metal(renderer) => {
                let texture = renderer.create_texture(patch.size);
                renderer.draw(&texture, &patch);
                MapTexture::Metal(texture)
            }
        }
    }

    fn update(&mut self, texture: &mut MapTexture, patch: render::RasterPatch, resize: bool) {
        match (self, texture) {
            (Self::Cpu, MapTexture::Cpu(texture)) => {
                if resize {
                    texture.set(patch.into_cpu_image(), egui::TextureOptions::NEAREST);
                } else {
                    texture.set_partial(
                        patch.origin,
                        patch.into_cpu_image(),
                        egui::TextureOptions::NEAREST,
                    );
                }
            }
            #[cfg(target_os = "macos")]
            (Self::Metal(renderer), MapTexture::Metal(texture)) => {
                if resize {
                    renderer.resize_texture(texture, patch.size);
                }
                renderer.draw(texture, &patch);
            }
            #[cfg(target_os = "macos")]
            _ => unreachable!("the map renderer is fixed for the lifetime of its texture"),
        }
    }
}

// Partial maps survive cancellation for inspection. Only a completed map
// can receive live updates or be used for a destructive file action.
enum MapState {
    Partial,
    Complete,
    Live(watcher::WatchSession),
}

struct UiScene {
    state: MapState,
    stats: SceneStats,
    generation: u64,
    mode: LayoutMode,
    bounds: treemap::Rect,
    physical_size: [usize; 2],
    texture: MapTexture,
    owners: render::OwnerGrid,
    tiles: HashMap<NodeId, TileInfo>,
    regions: Vec<scene::DirectoryRegion>,
}

impl UiScene {
    fn complete(&self) -> bool {
        match &self.state {
            MapState::Partial => false,
            MapState::Complete => true,
            MapState::Live(watcher) => !watcher.root_changed(),
        }
    }

    fn dispose(self) {
        // Detach the native watcher now. Free the heavy map data off the UI thread.
        defer_drop((
            self.owners,
            self.tiles,
            self.regions,
            self.texture,
            self.stats,
        ));
    }
}

struct TrashResult {
    generation: u64,
    path: PathBuf,
    identity: scan::FileIdentity,
    kind: file_actions::TargetKind,
    result: Result<(), String>,
}

#[derive(Default)]
struct App {
    scan: ScanState,
    worker: Option<SceneWorker>,
    ui_scene: Option<UiScene>,
    map_renderer: MapRenderer,
    layout_mode: LayoutMode,
    pending_resize: Option<([usize; 2], Instant)>,
    reveal_rx: Option<mpsc::Receiver<Result<(), String>>>,
    trash_rx: Option<mpsc::Receiver<TrashResult>>,
    selected: Option<NodeId>,
    notice: Option<Notice>,
    show_errors: bool,
    canvas_rect: Option<Rect>,
    view: ui::ViewState,
}

impl App {
    fn start(&mut self) {
        self.scan.check();
        self.notice = None;
    }

    fn launch_scan(&mut self, ctx: &egui::Context) {
        if !matches!(self.scan, ScanState::Idle) {
            return;
        }
        self.notice = None;
        let ctx = ctx.clone();
        self.scan.launch(
            self.ui_scene.is_none(),
            Arc::new(move || ctx.request_repaint()),
        );
    }

    fn stats(&self) -> Option<&SceneStats> {
        self.ui_scene.as_ref().map(|s| &s.stats)
    }

    fn partial_map(&self) -> bool {
        self.ui_scene.as_ref().is_some_and(|s| !s.complete())
    }

    fn worker_busy(&self) -> bool {
        self.worker.as_ref().is_some_and(SceneWorker::busy)
    }

    fn can_rescan(&self) -> bool {
        matches!(self.scan, ScanState::Idle) && self.trash_rx.is_none() && !self.worker_busy()
    }

    fn can_trash(&self) -> bool {
        self.scan.access() == permission::Access::Granted
            && self.trash_rx.is_none()
            && self.ui_scene.as_ref().is_some_and(|scene| {
                scene.complete()
                    && self
                        .worker
                        .as_ref()
                        .is_some_and(|worker| worker.current_generation() == scene.generation)
            })
    }

    fn worker_failed(&mut self) {
        self.worker = None;
        self.pending_resize = None;
        if let Some(scene) = &mut self.ui_scene {
            scene.state = MapState::Partial;
        }
        if self.scan.access() == permission::Access::Granted {
            self.scan = ScanState::Idle;
        }
        self.set_notice(Notice::new(
            "绘图任务意外结束，请重新扫描。".into(),
            NoticeKind::Error,
        ));
    }

    fn submit(&mut self, cmd: WorkerCmd) -> Option<WorkId> {
        match self.worker.as_mut()?.submit(cmd) {
            Ok(work) => Some(work),
            Err(()) => {
                self.worker_failed();
                None
            }
        }
    }

    fn advance_scan(&mut self, viewport: ViewportKey, ctx: &egui::Context) {
        let mode = self.layout_mode;
        let previous = self.ui_scene.as_ref();
        let result = self.scan.advance(self.worker_busy(), |update| {
            let cmd = match update {
                ScanUpdate::Full(scan)
                    if previous
                        .is_some_and(|scene| scene.complete() && scene.stats.root == scan.root) =>
                {
                    WorkerCmd::Reconcile(scan)
                }
                ScanUpdate::Full(scan) => {
                    self.selected = None;
                    self.pending_resize = None;
                    WorkerCmd::LoadScan {
                        scan,
                        viewport,
                        mode,
                    }
                }
                ScanUpdate::Stream { start, batch, kind } => WorkerCmd::StreamBatch {
                    start,
                    batch,
                    kind,
                    viewport,
                    mode,
                },
            };
            let worker = self.worker.get_or_insert_with(|| {
                let ctx = ctx.clone();
                SceneWorker::spawn(
                    Arc::new(move || ctx.request_repaint()),
                    self.map_renderer.uses_metal(),
                    previous.map_or(0, |s| s.generation),
                )
            });
            worker.submit(cmd)
        });

        match result {
            Ok(()) => {}
            Err(ScanInterruption::WorkerDisconnected) => self.worker_failed(),
            Err(ScanInterruption::Failed(error)) => {
                self.set_notice(Notice::new(error, NoticeKind::Error))
            }
            Err(ScanInterruption::Cancelled) => {
                let message = if self.partial_map() {
                    "已取消扫描，当前仅显示部分扫描结果。"
                } else if self.ui_scene.is_some() {
                    "已取消扫描，保留上次扫描结果。"
                } else {
                    "已取消扫描。"
                };
                self.set_notice(Notice::new(message.into(), NoticeKind::Info));
            }
        }
    }

    fn set_layout_mode(&mut self, mode: LayoutMode) {
        if self.layout_mode != mode {
            self.layout_mode = mode;
            self.submit(WorkerCmd::SetLayoutMode(mode));
        }
    }

    fn selected_tile(&self) -> Option<&TileInfo> {
        let id = self.selected?;
        self.ui_scene.as_ref()?.tiles.get(&id)
    }

    fn trash_selected(&mut self, id: NodeId) {
        if !self.can_trash() {
            return;
        }
        let Some((generation, tile)) = self
            .ui_scene
            .as_ref()
            .and_then(|u| u.tiles.get(&id).map(|t| (u.generation, t.clone())))
        else {
            return;
        };
        let target_kind = tile.target_kind();
        if !tile.trash_allowed() {
            return;
        }
        let path = tile.path.clone();
        let identity = tile.identity;
        let (tx, rx) = mpsc::channel();
        self.trash_rx = Some(rx);
        self.set_notice(Notice {
            text: format!("正在移到{}…", platform::TRASH_NAME),
            kind: NoticeKind::Info,
            expires: None,
        });
        rayon::spawn(move || {
            let result =
                file_actions::move_target_to_trash(&path, identity, target_kind).map(|_| ());
            let _ = tx.send(TrashResult {
                generation,
                path,
                identity,
                kind: target_kind,
                result,
            });
        });
    }

    fn reveal(&mut self, id: NodeId) {
        if self.reveal_rx.is_some() {
            return;
        }
        let Some(path) = self
            .ui_scene
            .as_ref()
            .and_then(|u| u.tiles.get(&id))
            .map(|t| t.path.clone())
        else {
            return;
        };
        let (tx, rx) = mpsc::channel();
        self.reveal_rx = Some(rx);
        std::thread::spawn(move || {
            let result = platform::reveal(&path);
            let _ = tx.send(result);
        });
    }

    fn open_permissions(&mut self) {
        if self.reveal_rx.is_some() {
            return;
        }
        let (tx, rx) = mpsc::channel();
        self.reveal_rx = Some(rx);
        std::thread::spawn(move || {
            let result = std::process::Command::new("/usr/bin/open")
                .arg("x-apple.systempreferences:com.apple.preference.security?Privacy_AllFiles")
                .output();
            let result = match result {
                Ok(output) if output.status.success() => Ok(()),
                _ => Err("无法打开系统设置，请手动前往隐私与安全性 > 完全磁盘访问权限。".into()),
            };
            let _ = tx.send(result);
        });
    }

    fn set_notice(&mut self, notice: Notice) {
        if notice.kind != NoticeKind::Error
            && self
                .notice
                .as_ref()
                .is_some_and(|current| current.kind == NoticeKind::Error)
        {
            return;
        }
        self.notice = Some(notice);
    }

    fn poll(&mut self, ctx: &egui::Context) {
        if self.notice.as_ref().is_some_and(Notice::expired) {
            self.notice = None;
        }
        if self.scan.poll_permission() {
            self.launch_scan(ctx);
        }
        self.poll_actions();
        self.poll_worker(ctx);
    }

    fn poll_actions(&mut self) {
        if let Some(rx) = &self.reveal_rx {
            let result = match rx.try_recv() {
                Ok(result) => Some(result),
                Err(mpsc::TryRecvError::Disconnected) => {
                    Some(Err("文件管理器操作未完成，请重试。".into()))
                }
                Err(mpsc::TryRecvError::Empty) => None,
            };
            if let Some(result) = result {
                self.reveal_rx = None;
                if let Err(error) = result {
                    self.set_notice(Notice::new(error, NoticeKind::Error));
                }
            }
        }
        let Some(rx) = &self.trash_rx else { return };
        let output = match rx.try_recv() {
            Ok(output) => output,
            Err(mpsc::TryRecvError::Empty) => return,
            Err(mpsc::TryRecvError::Disconnected) => {
                self.trash_rx = None;
                self.set_notice(Notice::new(
                    format!("{}操作未完成，请重新扫描后重试。", platform::TRASH_NAME),
                    NoticeKind::Error,
                ));
                return;
            }
        };
        self.trash_rx = None;
        if let Err(error) = output.result {
            self.set_notice(Notice::new(error, NoticeKind::Error));
            return;
        }
        if self
            .worker
            .as_ref()
            .is_some_and(|w| w.current_generation() == output.generation)
        {
            self.submit(WorkerCmd::Remove {
                path: output.path,
                identity: output.identity,
                kind: output.kind,
            });
        }
        self.set_notice(Notice::new(
            format!("已移到{}。", platform::TRASH_NAME),
            NoticeKind::Success,
        ));
    }

    fn poll_watcher(&mut self, ctx: &egui::Context) {
        let ready = self.can_rescan();
        let Some(UiScene {
            state: MapState::Live(watch),
            ..
        }) = &mut self.ui_scene
        else {
            return;
        };
        match watch.poll(Instant::now(), ready) {
            Some(watcher::WatchAction::RepaintAfter(delay)) => ctx.request_repaint_after(delay),
            Some(watcher::WatchAction::Submit(updates)) => {
                self.submit(WorkerCmd::WatchEvents(updates));
            }
            Some(watcher::WatchAction::Rescan) => {
                // A replacement at the same path is still a different root.
                if let Some(scene) = &mut self.ui_scene {
                    scene.state = MapState::Partial;
                }
                self.launch_scan(ctx);
            }
            None => {}
        }
    }

    fn poll_worker(&mut self, ctx: &egui::Context) {
        while let Some(worker) = self.worker.as_mut() {
            match worker.try_recv() {
                Ok((id, event)) => self.apply_worker_event(id, event, ctx),
                Err(mpsc::TryRecvError::Empty) => break,
                Err(mpsc::TryRecvError::Disconnected) => {
                    self.worker_failed();
                    break;
                }
            }
        }
    }

    fn apply_worker_event(&mut self, id: WorkId, event: WorkerEvent, ctx: &egui::Context) {
        let generation = id.generation;
        match event {
            WorkerEvent::FullFrame {
                bounds,
                mut patch,
                tiles,
                regions,
                stats,
                mode,
            } => {
                let _timer = RenderTimer::start("ui-full-submit");
                let owners = render::OwnerGrid::take_from_patch(bounds, &mut patch);
                let physical_size = patch.size;
                let first_frame = self.ui_scene.is_none();
                let same_generation = self
                    .ui_scene
                    .as_ref()
                    .is_some_and(|s| s.generation == generation);
                let (texture, state) = match self.ui_scene.take() {
                    Some(UiScene {
                        physical_size: previous_size,
                        mut texture,
                        state,
                        owners: previous_owners,
                        tiles: previous_tiles,
                        ..
                    }) if same_generation
                        || (previous_size == physical_size && self.map_renderer.uses_metal()) =>
                    {
                        defer_drop((previous_owners, previous_tiles));
                        self.map_renderer.update(
                            &mut texture,
                            patch,
                            previous_size != physical_size,
                        );
                        let state = if same_generation {
                            state
                        } else {
                            MapState::Partial
                        };
                        (texture, state)
                    }
                    previous => {
                        if let Some(previous) = previous {
                            previous.dispose();
                        }
                        (self.map_renderer.create(ctx, patch), MapState::Partial)
                    }
                };
                if first_frame && let Some(start) = self.scan.trace_start() {
                    RenderTimer::report("first-map-submitted", start);
                }
                self.selected = self
                    .selected
                    .filter(|id| same_generation && tiles.contains_key(id));
                self.view.invalidate_tiles();
                self.ui_scene = Some(UiScene {
                    state,
                    stats,
                    generation,
                    mode,
                    bounds,
                    physical_size,
                    texture,
                    owners,
                    tiles,
                    regions,
                });
            }
            WorkerEvent::Patch {
                patches,
                removed_ids,
                upserted_tiles,
                regions,
                stats,
            } => {
                if let Some(scene) = self.ui_scene.as_mut()
                    && scene.generation == generation
                {
                    let _timer = RenderTimer::start("ui-dirty-submit");
                    scene.stats = stats;
                    for patch in patches {
                        scene.owners.apply_patch(&patch);
                        self.map_renderer.update(&mut scene.texture, patch, false);
                    }
                    scene.regions = regions;
                    let mut ranking_changed = !removed_ids.is_empty();
                    for id in &removed_ids {
                        scene.tiles.remove(id);
                        if self.selected == Some(*id) {
                            self.selected = None;
                        }
                    }
                    for tile in upserted_tiles {
                        // A layout patch also contains neighbors that
                        // only moved or changed color. Their list order
                        // and search matches are still valid.
                        let entry = scene.tiles.entry(tile.id);
                        if !ranking_changed {
                            ranking_changed = match &entry {
                                std::collections::hash_map::Entry::Occupied(old) => {
                                    let old = old.get();
                                    old.size != tile.size
                                        || old.file_count != tile.file_count
                                        || old.path != tile.path
                                }
                                std::collections::hash_map::Entry::Vacant(_) => true,
                            };
                        }
                        entry.insert_entry(tile);
                    }
                    if ranking_changed {
                        self.view.invalidate_tiles();
                    }
                }
            }
            WorkerEvent::Stats(stats) => {
                if let Some(scene) = self.ui_scene.as_mut()
                    && scene.generation == generation
                {
                    scene.stats = stats;
                }
            }
            WorkerEvent::Unchanged => return,
            WorkerEvent::Failed => {
                self.worker_failed();
                return;
            }
        }

        let trace_start = self.scan.trace_start();
        if self.scan.finish(id) {
            if let Some(start) = trace_start {
                RenderTimer::report("final-map-submitted", start);
            }
            if let Some(scene) = &mut self.ui_scene
                && scene.generation == generation
                && matches!(scene.state, MapState::Partial)
            {
                let ctx = ctx.clone();
                scene.state = watcher::WatchSession::start(
                    scene.stats.root.clone(),
                    scene.stats.real_root.clone(),
                    Arc::new(move || ctx.request_repaint()),
                )
                .map_or(MapState::Complete, MapState::Live);
            }
        }
    }

    fn handle_resize(&mut self, key: ViewportKey, ctx: &egui::Context) {
        if self.scan.is_streaming() || self.worker.is_none() {
            self.pending_resize = None;
            return;
        }
        let target = render::capped_size(key.physical_size);
        let Some(scene) = self.ui_scene.as_ref() else {
            return;
        };
        if scene.physical_size == target {
            self.pending_resize = None;
            return;
        }
        let now = Instant::now();
        match self.pending_resize {
            Some((prev, _)) if prev == target => {}
            _ => {
                self.pending_resize = Some((target, now + RESIZE_DEBOUNCE));
            }
        }
        if let Some((size, deadline)) = self.pending_resize {
            if now >= deadline && !self.worker_busy() {
                self.pending_resize = None;
                self.submit(WorkerCmd::Resize(size));
            } else if now < deadline {
                ctx.request_repaint_after(deadline - now);
            }
        }
    }
}

impl eframe::App for App {
    fn ui(&mut self, ui: &mut egui::Ui, frame: &mut eframe::Frame) {
        self.ui_root(ui, Some(frame));
    }
}

impl Drop for App {
    fn drop(&mut self) {
        if let Some(scene) = self.ui_scene.take() {
            scene.dispose();
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum StartupRenderer {
    Glow,
    #[cfg(target_os = "macos")]
    WgpuCpu,
    #[cfg(target_os = "macos")]
    Metal,
}

impl StartupRenderer {
    fn selected() -> Self {
        #[cfg(target_os = "macos")]
        {
            Self::for_macos(std::env::var("VISUALIZE_DISK_RENDERER").ok().as_deref())
        }
        #[cfg(not(target_os = "macos"))]
        Self::Glow
    }

    #[cfg(target_os = "macos")]
    fn for_macos(override_name: Option<&str>) -> Self {
        match override_name {
            Some("glow") => Self::Glow,
            Some("wgpu-cpu") => Self::WgpuCpu,
            Some("metal") => Self::Metal,
            _ if cfg!(target_arch = "aarch64") => Self::Metal,
            _ => Self::Glow,
        }
    }
}

fn native_options(mode: StartupRenderer) -> eframe::Result<eframe::NativeOptions> {
    let icon = eframe::icon_data::from_png_bytes(include_bytes!("../assets/AppIcon.png"))
        .map_err(|error| eframe::Error::AppCreation(Box::new(error)))?;
    let options = eframe::NativeOptions::default();
    let viewport = egui::ViewportBuilder::default()
        .with_icon(icon)
        .with_inner_size([1180.0, 780.0])
        .with_min_inner_size([860.0, 560.0])
        .with_maximized(true);
    // Keep the titled NSWindow and its standard controls, with the app's
    // toolbar providing the background and the only visible window title.
    #[cfg(target_os = "macos")]
    let viewport = viewport
        .with_fullsize_content_view(true)
        .with_titlebar_shown(false)
        .with_title_shown(false)
        .with_titlebar_buttons_shown(true);
    Ok(eframe::NativeOptions {
        viewport,
        renderer: match mode {
            StartupRenderer::Glow => eframe::Renderer::Glow,
            #[cfg(target_os = "macos")]
            StartupRenderer::WgpuCpu | StartupRenderer::Metal => eframe::Renderer::Wgpu,
        },
        system_font_fallback: false, // configure_fonts sets the locale for the system provider.
        #[cfg(target_os = "macos")]
        wgpu_options: {
            let mut wgpu_options = options.wgpu_options;
            if let eframe::egui_wgpu::WgpuSetup::CreateNew(setup) = &mut wgpu_options.wgpu_setup {
                setup.instance_descriptor.backends = wgpu::Backends::METAL;
            }
            wgpu_options
        },
        ..options
    })
}

fn main() -> eframe::Result {
    let mode = StartupRenderer::selected();
    if render_trace_enabled() {
        eprintln!("visualize-disk renderer {mode:?}");
    }
    eframe::run_native(
        "Visualize Disk",
        native_options(mode)?,
        Box::new(move |cc| {
            configure(&cc.egui_ctx);
            let mut app = App::default();
            #[cfg(target_os = "macos")]
            if mode == StartupRenderer::Metal {
                let state = cc
                    .wgpu_render_state
                    .as_ref()
                    .ok_or("Metal renderer did not provide a GPU device")?;
                app.map_renderer = MapRenderer::Metal(Box::new(gpu::Renderer::new(state)));
            }
            app.start();
            Ok(Box::new(app))
        }),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(target_os = "macos")]
    use std::sync::{Mutex, atomic::AtomicBool};

    pub(super) fn snapshot() -> scan::ScanResult {
        let root = PathBuf::from("/disk");
        scan::ScanResult {
            root: root.clone(),
            files: vec![
                scan::FileEntry {
                    path: PathBuf::from("/disk/a/f1"),
                    parent: Arc::from(Path::new("/disk/a")),
                    size: 500,
                    identity: scan::FileIdentity {
                        device: 1,
                        inode: 10,
                    },
                    parent_identity: scan::FileIdentity {
                        device: 1,
                        inode: 2,
                    },
                    parent_is_leaf: true,
                    can_trash: true,
                },
                scan::FileEntry {
                    path: PathBuf::from("/disk/a/f2"),
                    parent: Arc::from(Path::new("/disk/a")),
                    size: 500,
                    identity: scan::FileIdentity {
                        device: 1,
                        inode: 11,
                    },
                    parent_identity: scan::FileIdentity {
                        device: 1,
                        inode: 2,
                    },
                    parent_is_leaf: true,
                    can_trash: true,
                },
                scan::FileEntry {
                    path: PathBuf::from("/disk/b/g1"),
                    parent: Arc::from(Path::new("/disk/b")),
                    size: 1000,
                    identity: scan::FileIdentity {
                        device: 1,
                        inode: 12,
                    },
                    parent_identity: scan::FileIdentity {
                        device: 1,
                        inode: 3,
                    },
                    parent_is_leaf: true,
                    can_trash: true,
                },
            ],
            directories: vec![
                scan::DirectoryFact {
                    path: root,
                    identity: scan::FileIdentity {
                        device: 1,
                        inode: 1,
                    },
                    enumeration_complete: true,
                    has_subdirectories: true,
                    excluded: false,
                },
                scan::DirectoryFact {
                    path: PathBuf::from("/disk/a"),
                    identity: scan::FileIdentity {
                        device: 1,
                        inode: 2,
                    },
                    enumeration_complete: true,
                    has_subdirectories: false,
                    excluded: false,
                },
                scan::DirectoryFact {
                    path: PathBuf::from("/disk/b"),
                    identity: scan::FileIdentity {
                        device: 1,
                        inode: 3,
                    },
                    enumeration_complete: true,
                    has_subdirectories: false,
                    excluded: false,
                },
            ]
            .into(),
            skipped: 0,
            errors: Vec::new(),
            elapsed: Duration::ZERO,
        }
    }

    fn run_frame(app: &mut App, ctx: &egui::Context, raw: egui::RawInput) {
        let mut output = ctx.run_ui(raw, |ui| app.ui_root(ui, None));
        output.textures_delta.clear();
    }

    pub(super) fn settle(app: &mut App, ctx: &egui::Context) {
        let deadline = Instant::now() + Duration::from_secs(5);
        while Instant::now() < deadline {
            let input = egui::RawInput {
                screen_rect: Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(900.0, 600.0))),
                ..Default::default()
            };
            run_frame(app, ctx, input);
            if app.ui_scene.is_some()
                && !app.worker_busy()
                && !matches!(app.scan, ScanState::Drawing { .. })
            {
                return;
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        panic!("app did not settle in time");
    }

    #[test]
    fn startup_uses_selected_transparent_artwork_as_runtime_icon() {
        let options = native_options(StartupRenderer::Glow).unwrap();
        let icon = options
            .viewport
            .icon
            .expect("custom runtime icon must be set");
        let selected =
            eframe::icon_data::from_png_bytes(include_bytes!("../assets/AppIcon.png")).unwrap();
        assert_eq!(*icon, selected);
        assert_eq!(options.viewport.maximized, Some(true));
    }

    #[test]
    fn scan_log_drawer_toggles_from_the_toolbar() {
        let mut app = App::default();
        let mut data = snapshot();
        data.files.clear();
        data.skipped = 107_462;
        data.errors = (0..24).map(|i| format!("/disk/unreadable/{i}")).collect();
        app.scan = ScanState::with_result(data);
        let ctx = egui::Context::default();
        configure(&ctx);
        settle(&mut app, &ctx);
        ctx.style_mut_of(egui::Theme::Dark, |style| style.animation_time = 0.0);
        let mut frame = |events, skipped| {
            app.ui_scene.as_mut().unwrap().stats.skipped = skipped;
            let input = egui::RawInput {
                screen_rect: Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(900.0, 600.0))),
                events,
                ..Default::default()
            };
            let mut output = ctx.run_ui(input, |ui| app.ui_root(ui, None));
            output.textures_delta.clear();
            (app.canvas_rect.unwrap(), output.shapes)
        };
        let (collapsed, shapes) = frame(vec![], 107_462);
        let trigger = shapes
            .iter()
            .find_map(|shape| match &shape.shape {
                egui::epaint::Shape::Text(text) if text.galley.text() == "已跳过 107,462 项" => {
                    Some(text.pos + text.galley.rect.center().to_vec2())
                }
                _ => None,
            })
            .expect("toolbar shows the scan log button");
        let mode = shapes
            .iter()
            .find_map(|shape| match &shape.shape {
                egui::epaint::Shape::Text(text) if text.galley.text() == "按大小" => {
                    Some(text.pos + text.galley.rect.center().to_vec2())
                }
                _ => None,
            })
            .expect("toolbar shows the layout mode");
        assert!((mode.y - trigger.y).abs() <= 2.0);

        let mut click = |pos, skipped, settled_skipped| {
            for pressed in [true, false] {
                frame(
                    vec![
                        egui::Event::PointerMoved(pos),
                        egui::Event::PointerButton {
                            pos,
                            button: egui::PointerButton::Primary,
                            pressed,
                            modifiers: egui::Modifiers::NONE,
                        },
                    ],
                    skipped,
                );
            }
            let mut settled = frame(vec![], settled_skipped);
            for _ in 0..20 {
                settled = frame(vec![], settled_skipped);
            }
            settled
        };
        let (remaining, opened) = click(trigger, 107_462, 0);
        assert_eq!(remaining, collapsed);
        let drawer = ctx
            .memory(|memory| memory.area_rect(egui::Id::unique("scan_log")))
            .unwrap();
        assert!(
            drawer.height() <= 240.0 && drawer.top() > trigger.y,
            "{drawer:?}"
        );
        let close = opened
            .iter()
            .find_map(|shape| match &shape.shape {
                egui::epaint::Shape::Text(text) if text.galley.text() == "关闭" => {
                    Some(text.pos + text.galley.rect.center().to_vec2())
                }
                _ => None,
            })
            .expect("open drawer shows its close button");
        assert!(close.y > trigger.y);
        assert!(close.x < trigger.x + 480.0);
        let (_, closed) = click(close, 0, 0);
        assert!(!closed.iter().any(|shape| matches!(
            &shape.shape,
            egui::epaint::Shape::Text(text) if text.galley.text() == "关闭"
        )));
    }

    #[test]
    #[cfg(target_os = "macos")]
    fn interface_uses_system_fonts_for_mixed_text() {
        let ctx = egui::Context::default();
        configure(&ctx);
        let font = FontId::proportional(14.0);
        let text = "在 Finder 中显示 · 无法读取的路径（3）";

        for scale in [1.0, 2.0] {
            let mut input = egui::RawInput::default();
            input
                .viewports
                .get_mut(&input.viewport_id)
                .unwrap()
                .native_pixels_per_point = Some(scale);
            let mut output = ctx.run_ui(input, |ui| {
                assert_eq!(ui.ctx().pixels_per_point(), scale);
                ui.fonts_mut(|fonts| {
                    assert_eq!(fonts.definitions().families[&font.family], ["system-ui"]);
                    for c in text.chars() {
                        assert!(fonts.has_glyph(&font, c), "system fonts lack {c:?}");
                    }
                });
                ui.label(RichText::new(text).font(font.clone()));
            });
            assert!(!output.textures_delta.set.is_empty());
            output.textures_delta.clear();
            assert!(!output.shapes.is_empty());
        }
    }

    #[test]
    #[cfg(target_os = "macos")]
    fn metal_is_the_apple_silicon_default_with_renderer_overrides() {
        let default = if cfg!(target_arch = "aarch64") {
            StartupRenderer::Metal
        } else {
            StartupRenderer::Glow
        };
        assert_eq!(StartupRenderer::for_macos(None), default);
        assert_eq!(
            StartupRenderer::for_macos(Some("glow")),
            StartupRenderer::Glow
        );
        assert_eq!(
            StartupRenderer::for_macos(Some("wgpu-cpu")),
            StartupRenderer::WgpuCpu
        );
        assert_eq!(
            StartupRenderer::for_macos(Some("metal")),
            StartupRenderer::Metal
        );
    }

    #[test]
    #[cfg(target_os = "macos")]
    fn metal_map_keeps_the_registration_through_patches_and_resize() {
        use eframe::egui_wgpu::{RenderState, RendererOptions};

        let options = native_options(StartupRenderer::Metal).unwrap();
        let config = options.wgpu_options;
        let instance = pollster::block_on(config.wgpu_setup.new_instance());
        if pollster::block_on(instance.enumerate_adapters(wgpu::Backends::METAL)).is_empty() {
            eprintln!("Skipping native map texture test: no Metal adapter available");
            return;
        }
        let state = pollster::block_on(RenderState::create(
            &config,
            &instance,
            None,
            RendererOptions::default(),
        ))
        .unwrap();
        assert_eq!(state.adapter.get_info().backend, wgpu::Backend::Metal);

        let ctx = egui::Context::default();
        configure(&ctx);
        let mut app = App::default();
        app.map_renderer = MapRenderer::Metal(Box::new(gpu::Renderer::new(&state)));
        app.scan = ScanState::with_result(snapshot());
        settle(&mut app, &ctx);
        let scene = app.ui_scene.as_ref().unwrap();
        let id = scene.texture.id();
        assert!(matches!(id, egui::TextureId::User(_)));
        assert!(state.renderer.read().texture(&id).is_some());

        let mut updated = snapshot();
        updated.files.remove(0);
        app.scan = ScanState::with_result(updated);
        settle(&mut app, &ctx);
        assert_eq!(app.stats().unwrap().total_files, 2);
        assert_eq!(app.ui_scene.as_ref().unwrap().texture.id(), id);

        app.set_layout_mode(LayoutMode::FileCount);
        settle(&mut app, &ctx);
        let scene = app.ui_scene.as_ref().unwrap();
        assert_eq!(scene.mode, LayoutMode::FileCount);
        assert_eq!(scene.texture.id(), id);

        let physical_size = [475, 271];
        app.submit(WorkerCmd::Resize(physical_size)).unwrap();
        settle(&mut app, &ctx);
        let scene = app.ui_scene.take().unwrap();
        assert_eq!(scene.physical_size, physical_size);
        assert_eq!(scene.texture.id(), id);
        assert!(state.renderer.read().texture(&id).is_some());
        drop(scene);
        assert!(state.renderer.read().texture(&id).is_none());
    }

    #[test]
    fn folder_size_uses_folder_label() {
        assert_eq!(tooltip_size(42, true), "文件夹 42 B");
        assert_eq!(tooltip_size(42, false), "42 B");
    }

    #[test]
    fn switches_between_size_and_file_count_without_rescanning() {
        let ctx = egui::Context::default();
        configure(&ctx);
        let mut app = App::default();
        app.scan = ScanState::with_result(snapshot());
        let folder_ratio = |scene: &UiScene| {
            let area = |path| {
                let tile = scene
                    .tiles
                    .values()
                    .find(|tile| tile.path == Path::new(path))
                    .unwrap();
                assert!(tile.is_folder);
                tile.rect.w * tile.rect.h
            };
            area("/disk/a") / area("/disk/b")
        };

        settle(&mut app, &ctx);
        let initial = app.ui_scene.as_ref().unwrap();
        let generation = initial.generation;
        assert_eq!(initial.mode, LayoutMode::Size);
        assert!((folder_ratio(initial) - 1.0).abs() < 1e-5);

        app.set_layout_mode(LayoutMode::FileCount);
        settle(&mut app, &ctx);
        let counted = app.ui_scene.as_ref().unwrap();
        assert_eq!(counted.mode, LayoutMode::FileCount);
        assert_eq!(counted.generation, generation);
        assert!((folder_ratio(counted) - 2.0).abs() < 1e-5);

        app.set_layout_mode(LayoutMode::Size);
        settle(&mut app, &ctx);
        let restored = app.ui_scene.as_ref().unwrap();
        assert_eq!(restored.mode, LayoutMode::Size);
        assert_eq!(restored.generation, generation);
        assert!((folder_ratio(restored) - 1.0).abs() < 1e-5);
    }

    #[test]
    fn incremental_file_and_folder_removal_preserves_texture_and_animates() {
        let ctx = egui::Context::default();
        configure(&ctx);
        let mut app = App::default();
        app.scan = ScanState::Idle;
        run_frame(
            &mut app,
            &ctx,
            egui::RawInput {
                screen_rect: Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(900.0, 600.0))),
                ..Default::default()
            },
        );
        app.scan = ScanState::with_result(snapshot());
        settle(&mut app, &ctx);

        let initial_tex = app.ui_scene.as_ref().unwrap().texture.id();
        assert_eq!(app.stats().unwrap().total_files, 3);

        // Remove one file -> texture handle is preserved (set_partial), transition created!
        app.submit(WorkerCmd::Remove {
            kind: file_actions::TargetKind::File,
            path: PathBuf::from("/disk/a/f1"),
            identity: scan::FileIdentity {
                device: 1,
                inode: 10,
            },
        })
        .unwrap();
        settle(&mut app, &ctx);

        let scene = app.ui_scene.as_ref().unwrap();
        assert_eq!(scene.texture.id(), initial_tex);
        assert_eq!(app.stats().unwrap().total_files, 2);
    }

    #[test]
    fn same_root_rescan_reconciles_incrementally() {
        let ctx = egui::Context::default();
        configure(&ctx);
        let mut app = App::default();
        app.scan = ScanState::with_result(snapshot());
        settle(&mut app, &ctx);
        // Hybrid view: 2 leaf folders (/disk/a, /disk/b).
        assert_eq!(app.ui_scene.as_ref().unwrap().tiles.len(), 2);

        // Same-root rescan with 1 file removed keeps same texture handle!
        let tex_before = app.ui_scene.as_ref().unwrap().texture.id();
        let mut updated = snapshot();
        updated.files.remove(0);
        app.scan = ScanState::with_result(updated);
        settle(&mut app, &ctx);
        assert_eq!(app.ui_scene.as_ref().unwrap().texture.id(), tex_before);
        assert_eq!(app.stats().unwrap().total_files, 2);
    }

    #[test]
    #[cfg(not(windows))]
    fn command_backspace_respects_protection_and_starts_folder_delete_without_confirmation() {
        let ctx = egui::Context::default();
        configure(&ctx);
        let mut app = App::default();
        app.scan = ScanState::with_result(snapshot());
        settle(&mut app, &ctx);

        // Select a leaf folder tile in Hybrid mode.
        let folder_id = app
            .ui_scene
            .as_ref()
            .unwrap()
            .tiles
            .values()
            .find(|t| t.is_folder)
            .unwrap()
            .id;
        app.selected = Some(folder_id);

        // Press Cmd+Backspace -> starts trash immediately (no confirmation dialog).
        let input = egui::RawInput {
            screen_rect: Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(900.0, 600.0))),
            events: vec![egui::Event::Key {
                key: egui::Key::Backspace,
                physical_key: None,
                pressed: true,
                repeat: false,
                modifiers: egui::Modifiers::COMMAND,
            }],
            ..Default::default()
        };
        run_frame(&mut app, &ctx, input);
        assert!(app.trash_rx.is_some());
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn live_fsevents_updates_scene_incrementally_without_replacing_texture() {
        use std::time::{SystemTime, UNIX_EPOCH};
        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!(
            "visualize-disk-live-{}-{stamp}",
            std::process::id()
        ));
        std::fs::create_dir_all(dir.join("sub")).unwrap();
        std::fs::write(dir.join("sub/initial.bin"), vec![1u8; 4096]).unwrap();

        let scanned = scan::scan(
            dir.clone(),
            Arc::new(AtomicBool::new(false)),
            Arc::new(Mutex::new(scan::ScanProgress::default())),
        )
        .unwrap();

        let ctx = egui::Context::default();
        configure(&ctx);
        let mut app = App::default();
        app.scan = ScanState::Idle;
        run_frame(
            &mut app,
            &ctx,
            egui::RawInput {
                screen_rect: Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(900.0, 600.0))),
                ..Default::default()
            },
        );
        app.scan = ScanState::with_result(scanned);
        settle(&mut app, &ctx);

        assert!(matches!(
            app.ui_scene.as_ref().unwrap().state,
            MapState::Live(_)
        ));
        assert_eq!(app.stats().unwrap().total_files, 1);
        let tex_before = app.ui_scene.as_ref().unwrap().texture.id();

        // Externally add a new file on disk and wait for FSEvents -> incremental patch!
        std::fs::write(dir.join("sub/added.bin"), vec![2u8; 8192]).unwrap();
        let deadline = Instant::now() + Duration::from_secs(5);
        while Instant::now() < deadline {
            let input = egui::RawInput {
                screen_rect: Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(900.0, 600.0))),
                ..Default::default()
            };
            run_frame(&mut app, &ctx, input);
            if app.stats().is_some_and(|s| s.total_files == 2) && !app.worker_busy() {
                break;
            }
            std::thread::sleep(Duration::from_millis(25));
        }

        let total_files = app.stats().unwrap().total_files;
        let tex_after = app.ui_scene.as_ref().unwrap().texture.id();
        drop(app);
        let _ = std::process::Command::new("/usr/bin/trash")
            .arg(&dir)
            .status();

        assert_eq!(total_files, 2, "expected live FSEvents update to add file");
        assert_eq!(tex_after, tex_before, "expected incremental texture patch");
    }

    #[test]
    fn initial_scan_streams_progressively_and_preserves_texture_across_batches() {
        let ctx = egui::Context::default();
        configure(&ctx);
        let mut app = App::default();
        app.scan = ScanState::Idle;
        run_frame(
            &mut app,
            &ctx,
            egui::RawInput {
                screen_rect: Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(900.0, 600.0))),
                ..Default::default()
            },
        );

        let stream_tx = app.scan.test_stream();

        let root = PathBuf::from("/stream-test");
        let root_id = scan::FileIdentity {
            device: 1,
            inode: 1,
        };
        stream_tx
            .send(scan::ScanStreamEvent::Started {
                root: root.clone(),
                real_root: root.clone(),
                root_identity: root_id,
            })
            .unwrap();

        // Batch 1 arrives while scan is still running -> first live frame appears!
        stream_tx
            .send(scan::ScanStreamEvent::Batch(scan::ScanBatch {
                directories: vec![
                    scan::DirectoryFact {
                        path: root.clone(),
                        identity: root_id,
                        enumeration_complete: true,
                        has_subdirectories: true,
                        excluded: false,
                    },
                    scan::DirectoryFact {
                        path: root.join("a"),
                        identity: scan::FileIdentity {
                            device: 1,
                            inode: 2,
                        },
                        enumeration_complete: true,
                        has_subdirectories: false,
                        excluded: false,
                    },
                ],
                files: vec![scan::FileEntry {
                    path: root.join("a/f1"),
                    parent: Arc::from(root.join("a").as_path()),
                    size: 1000,
                    identity: scan::FileIdentity {
                        device: 1,
                        inode: 10,
                    },
                    parent_identity: scan::FileIdentity {
                        device: 1,
                        inode: 2,
                    },
                    parent_is_leaf: true,
                    can_trash: true,
                }],
                errors: Vec::new(),
                skipped: 0,
                elapsed: Duration::from_millis(200),
            }))
            .unwrap();

        settle(&mut app, &ctx);
        assert!(
            app.scan.is_streaming(),
            "scan job still running during streaming"
        );
        assert_eq!(app.stats().unwrap().total_files, 1);
        assert_eq!(app.stats().unwrap().total_bytes, 1000);
        let tex_id = app.ui_scene.as_ref().unwrap().texture.id();

        // Final batch arrives -> incrementally updates same texture with smooth animation!
        stream_tx
            .send(scan::ScanStreamEvent::Finished(scan::ScanBatch {
                directories: vec![scan::DirectoryFact {
                    path: root.join("b"),
                    identity: scan::FileIdentity {
                        device: 1,
                        inode: 3,
                    },
                    enumeration_complete: true,
                    has_subdirectories: false,
                    excluded: false,
                }],
                files: vec![scan::FileEntry {
                    path: root.join("b/g1"),
                    parent: Arc::from(root.join("b").as_path()),
                    size: 3000,
                    identity: scan::FileIdentity {
                        device: 1,
                        inode: 11,
                    },
                    parent_identity: scan::FileIdentity {
                        device: 1,
                        inode: 3,
                    },
                    parent_is_leaf: true,
                    can_trash: true,
                }],
                errors: Vec::new(),
                skipped: 0,
                elapsed: Duration::from_millis(450),
            }))
            .unwrap();

        settle(&mut app, &ctx);
        assert!(
            matches!(app.scan, ScanState::Idle),
            "scan job cleared after final batch"
        );
        assert_eq!(app.stats().unwrap().total_files, 2);
        assert_eq!(app.stats().unwrap().total_bytes, 4000);
        assert_eq!(app.ui_scene.as_ref().unwrap().texture.id(), tex_id);

        // Subsequent rescan on an already-loaded scene uses non-streaming Full mode.
        app.launch_scan(&ctx);
        assert!(
            matches!(app.scan, ScanState::Running(_)) && !app.scan.is_streaming(),
            "rescan must NOT stream over an existing map"
        );
        app.scan.stop();
    }

    #[test]
    fn switching_layout_modes_preserves_streamed_and_edited_layouts() {
        let ctx = egui::Context::default();
        configure(&ctx);
        let mut app = App::default();
        app.scan = ScanState::Idle;
        run_frame(
            &mut app,
            &ctx,
            egui::RawInput {
                screen_rect: Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(900.0, 600.0))),
                ..Default::default()
            },
        );

        let stream_tx = app.scan.test_stream();

        let root = PathBuf::from("/switch-test");
        let root_id = scan::FileIdentity {
            device: 1,
            inode: 1,
        };
        stream_tx
            .send(scan::ScanStreamEvent::Started {
                root: root.clone(),
                real_root: root.clone(),
                root_identity: root_id,
            })
            .unwrap();

        let dir_a = root.join("a");
        let dir_b = root.join("b");
        let dir_a_id = scan::FileIdentity {
            device: 1,
            inode: 2,
        };
        let dir_b_id = scan::FileIdentity {
            device: 1,
            inode: 3,
        };

        // Batch 1: smaller folder `a` (1000 B, 2 files) arrives first so streaming
        // places `a` on the left.
        stream_tx
            .send(scan::ScanStreamEvent::Batch(scan::ScanBatch {
                directories: vec![
                    scan::DirectoryFact {
                        path: root.clone(),
                        identity: root_id,
                        enumeration_complete: true,
                        has_subdirectories: true,
                        excluded: false,
                    },
                    scan::DirectoryFact {
                        path: dir_a.clone(),
                        identity: dir_a_id,
                        enumeration_complete: true,
                        has_subdirectories: false,
                        excluded: false,
                    },
                ],
                files: vec![
                    scan::FileEntry {
                        path: dir_a.join("f1"),
                        parent: Arc::from(dir_a.as_path()),
                        size: 500,
                        identity: scan::FileIdentity {
                            device: 1,
                            inode: 10,
                        },
                        parent_identity: dir_a_id,
                        parent_is_leaf: true,
                        can_trash: true,
                    },
                    scan::FileEntry {
                        path: dir_a.join("f2"),
                        parent: Arc::from(dir_a.as_path()),
                        size: 500,
                        identity: scan::FileIdentity {
                            device: 1,
                            inode: 11,
                        },
                        parent_identity: dir_a_id,
                        parent_is_leaf: true,
                        can_trash: true,
                    },
                ],
                errors: Vec::new(),
                skipped: 0,
                elapsed: Duration::from_millis(150),
            }))
            .unwrap();
        settle(&mut app, &ctx);

        // Batch 2 (Finished): larger folder `b` (3000 B, 1 file) arrives later so
        // streaming splices `b` on the right (opposite of a fresh Size build).
        stream_tx
            .send(scan::ScanStreamEvent::Finished(scan::ScanBatch {
                directories: vec![scan::DirectoryFact {
                    path: dir_b.clone(),
                    identity: dir_b_id,
                    enumeration_complete: true,
                    has_subdirectories: false,
                    excluded: false,
                }],
                files: vec![scan::FileEntry {
                    path: dir_b.join("g1"),
                    parent: Arc::from(dir_b.as_path()),
                    size: 3000,
                    identity: scan::FileIdentity {
                        device: 1,
                        inode: 12,
                    },
                    parent_identity: dir_b_id,
                    parent_is_leaf: true,
                    can_trash: true,
                }],
                errors: Vec::new(),
                skipped: 0,
                elapsed: Duration::from_millis(300),
            }))
            .unwrap();
        settle(&mut app, &ctx);

        let rects_by_path = |scene: &UiScene| -> HashMap<PathBuf, treemap::Rect> {
            scene
                .tiles
                .values()
                .map(|t| (t.path.clone(), t.rect))
                .collect()
        };

        let size_before = rects_by_path(app.ui_scene.as_ref().unwrap());
        assert!(
            size_before[&dir_a].x < size_before[&dir_b].x,
            "streamed Size layout should keep earlier `a` to the left of larger `b`"
        );

        // Switch Size -> FileCount -> Size: the Size layout must stay identical!
        app.set_layout_mode(LayoutMode::FileCount);
        settle(&mut app, &ctx);
        let count_first = rects_by_path(app.ui_scene.as_ref().unwrap());
        assert_eq!(app.ui_scene.as_ref().unwrap().mode, LayoutMode::FileCount);

        app.set_layout_mode(LayoutMode::Size);
        settle(&mut app, &ctx);
        let size_after = rects_by_path(app.ui_scene.as_ref().unwrap());
        assert_eq!(app.ui_scene.as_ref().unwrap().mode, LayoutMode::Size);
        assert_eq!(
            size_after, size_before,
            "returning to Size mode must preserve the exact prior Size layout"
        );

        // Switch back to FileCount: FileCount layout must stay identical too!
        app.set_layout_mode(LayoutMode::FileCount);
        settle(&mut app, &ctx);
        assert_eq!(
            rects_by_path(app.ui_scene.as_ref().unwrap()),
            count_first,
            "returning to FileCount mode must preserve the exact prior FileCount layout"
        );

        // Remove a file and resize while in FileCount mode, then switch back to Size:
        // Size must apply both the deferred dirty edit and the resize incrementally
        // while still keeping `a` on the left of `b`.
        app.submit(WorkerCmd::Remove {
            kind: file_actions::TargetKind::File,
            path: dir_a.join("f2"),
            identity: scan::FileIdentity {
                device: 1,
                inode: 11,
            },
        })
        .unwrap();
        settle(&mut app, &ctx);

        let resized_phys = [640, 420];
        app.submit(WorkerCmd::Resize(resized_phys)).unwrap();
        settle(&mut app, &ctx);
        assert_eq!(app.ui_scene.as_ref().unwrap().physical_size, resized_phys);

        app.set_layout_mode(LayoutMode::Size);
        settle(&mut app, &ctx);
        let size_after_edit = app.ui_scene.as_ref().unwrap();
        assert_eq!(size_after_edit.mode, LayoutMode::Size);
        assert_eq!(size_after_edit.physical_size, resized_phys);
        let edited_rects = rects_by_path(size_after_edit);
        assert!(
            edited_rects[&dir_a].x < edited_rects[&dir_b].x,
            "deferred edit + resize on cached Size layout must preserve persistent order"
        );
        let area_a = edited_rects[&dir_a].w * edited_rects[&dir_a].h;
        let area_b = edited_rects[&dir_b].w * edited_rects[&dir_b].h;
        assert!(
            ((area_b / area_a) - 6.0).abs() < 1e-3,
            "expected updated 3000:500 = 6:1 size ratio after deferred removal, got {}",
            area_b / area_a
        );
    }
}
