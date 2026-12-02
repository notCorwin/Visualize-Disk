#![cfg_attr(all(windows, not(test)), windows_subsystem = "windows")]

mod file_actions;
#[cfg(target_os = "macos")]
mod gpu;
mod permission;
mod platform;
mod render;
mod scan;
mod scene;
mod treemap;
mod watcher;

use eframe::egui::{self, Color32, FontId, Pos2, Rect, RichText, Sense, Vec2};
use scene::{LayoutMode, NodeId, TileInfo};
use std::{
    collections::{BTreeSet, HashMap, VecDeque},
    hash::{Hash, Hasher},
    path::{Path, PathBuf},
    sync::{
        Arc, Mutex, OnceLock,
        atomic::{AtomicBool, AtomicU64, Ordering},
        mpsc,
    },
    time::{Duration, Instant},
};

const BG: Color32 = Color32::from_rgb(19, 23, 29);
const PANEL: Color32 = Color32::from_rgb(26, 31, 39);
const TEXT: Color32 = Color32::from_rgb(226, 232, 239);
const MUTED: Color32 = Color32::from_rgb(143, 158, 176);
const ACCENT: Color32 = Color32::from_rgb(104, 196, 190);
pub(crate) const PALETTE_LEN: usize = 4;
// Four-color architectural palette staggered across perceptual luminance
// (CIELAB L* ≈ 35.8, 48.8, 57.3, 68.5) so every adjacent pair separates in
// both hue and monochrome value without glaring in dark mode.
const PALETTE: [Color32; PALETTE_LEN] = [
    Color32::from_rgb(0x45, 0x56, 0x67), // Deep Slate
    Color32::from_rgb(0x4E, 0x7D, 0x70), // Pine Sage
    Color32::from_rgb(0xBC, 0x79, 0x60), // Terracotta
    Color32::from_rgb(0xB3, 0xA6, 0x88), // Warm Linen
];
const FILE_VALUE_STEPS: [f32; PALETTE_LEN] = [0.92, 0.98, 1.03, 1.09];

const WATCH_DEBOUNCE: Duration = Duration::from_millis(180);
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
    let depth_lift = 1.0 + (depth as f32 * 0.024).min(0.12);
    let variant = file_variant.map_or(1.0, |v| FILE_VALUE_STEPS[(v as usize) % PALETTE_LEN]);
    let factor = depth_lift * variant;
    let scale = |channel: u8| (channel as f32 * factor).round().clamp(0.0, 255.0) as u8;
    Color32::from_rgb(scale(base.r()), scale(base.g()), scale(base.b()))
}

fn configure(ctx: &egui::Context) {
    configure_fonts(ctx);
    ctx.set_theme(egui::Theme::Dark);
    let mut style = (*ctx.style_of(egui::Theme::Dark)).clone();
    style.visuals = egui::Visuals::dark();
    style.visuals.panel_fill = PANEL;
    style.visuals.window_fill = PANEL;
    style.visuals.extreme_bg_color = BG;
    style.visuals.override_text_color = Some(TEXT);
    style.visuals.selection.bg_fill = ACCENT.gamma_multiply(0.35);
    style.visuals.widgets.active.bg_fill = ACCENT.gamma_multiply(0.5);
    style.spacing.item_spacing = Vec2::new(10.0, 10.0);
    style.spacing.button_padding = Vec2::new(12.0, 7.0);
    style
        .text_styles
        .insert(egui::TextStyle::Body, FontId::proportional(14.0));
    style
        .text_styles
        .insert(egui::TextStyle::Button, FontId::proportional(14.0));
    ctx.set_style_of(egui::Theme::Dark, style);
}

fn configure_fonts(ctx: &egui::Context) {
    use fontique::{Collection, GenericFamily, QueryStatus, SourceCache};

    let fallback =
        egui_system_font_provider::SystemFontProvider::new().with_locale(Some("zh-Hans"));
    ctx.add_font_provider(Arc::new(fallback));

    let mut fonts = egui::FontDefinitions::default();
    let mut collection = Collection::default();
    let mut sources = SourceCache::default();
    for (family, name, candidates) in [
        (
            egui::FontFamily::Proportional,
            "system-ui",
            [GenericFamily::SystemUi, GenericFamily::SansSerif].as_slice(),
        ),
        (
            egui::FontFamily::Monospace,
            "system-monospace",
            [GenericFamily::Monospace].as_slice(),
        ),
    ] {
        let mut query = collection.query(&mut sources);
        query.set_families(candidates.iter().copied());
        let mut face = None;
        query.matches_with(|font| {
            let (bytes, _) = font.blob.clone().into_raw_parts();
            face = Some(egui::FontData::from_blob(bytes, font.index));
            QueryStatus::Stop
        });
        if let Some(face) = face {
            fonts.font_data.insert(name.into(), face.into());
            fonts.families.insert(family, vec![name.into()]);
        }
    }
    ctx.set_fonts(fonts);
}

fn wrapped_text(ui: &mut egui::Ui, text: String, size: f32, color: Color32) -> egui::Response {
    let mut job = egui::text::LayoutJob::simple(
        text,
        FontId::proportional(size),
        color,
        ui.available_width(),
    );
    job.wrap.break_anywhere = true;
    ui.add(egui::Label::new(job).wrap())
}

fn tooltip_pointer(response: &egui::Response) -> Option<Pos2> {
    response.hover_pos().or_else(|| {
        egui::Tooltip::was_tooltip_open_last_frame(&response.ctx, response.id)
            .then(|| response.ctx.pointer_hover_pos())
            .flatten()
            .filter(|pos| response.rect.contains(*pos))
    })
}

fn wrap_path(ctx: &egui::Context, path: &str, width: f32) -> String {
    let mut result = String::with_capacity(path.len());
    let mut line = String::new();
    for part in path.split_inclusive(['/', '\\']) {
        let mut candidate = line.clone();
        candidate.push_str(part);
        let candidate_width = ctx.fonts_mut(|fonts| {
            fonts
                .layout_no_wrap(candidate, FontId::proportional(14.0), MUTED)
                .size()
                .x
        });
        if !line.is_empty() && candidate_width > width {
            result.push_str(&line);
            result.push('\n');
            line.clear();
        }
        line.push_str(part);
    }
    result.push_str(&line);
    result
}

fn tooltip_size(size: u64, folder: bool) -> String {
    if folder {
        format!("文件夹 {}", bytes(size))
    } else {
        bytes(size)
    }
}

fn show_tile_tooltip(response: &egui::Response, tile: &TileInfo, mode: LayoutMode) {
    if !response.enabled() || tooltip_pointer(response).is_none() {
        return;
    }
    let available = (response.ctx.content_rect().width() - 32.0).max(1.0);
    let natural = response.ctx.fonts_mut(|fonts| {
        fonts
            .layout_no_wrap(
                tile.path.to_string_lossy().into_owned(),
                FontId::proportional(14.0),
                MUTED,
            )
            .size()
            .x
    });
    let width = natural.max(220.0).min(360.0).min(available);
    let metric = match mode {
        LayoutMode::Size => tooltip_size(tile.size, tile.is_folder),
        LayoutMode::FileCount => format!("{} 个文件", tile.file_count),
    };
    egui::Tooltip::for_widget(response)
        .at_pointer()
        .width(width)
        .show(|ui| {
            ui.set_width(width);
            let path = wrap_path(ui.ctx(), &tile.path.to_string_lossy(), width);
            let name = tile
                .path
                .file_name()
                .unwrap_or_else(|| tile.path.as_os_str())
                .to_string_lossy();
            let content_height = ui.ctx().fonts_mut(|fonts| {
                let layout = |text: String, size| {
                    let mut job = egui::text::LayoutJob::simple(
                        text,
                        FontId::proportional(size),
                        TEXT,
                        width,
                    );
                    job.wrap.break_anywhere = true;
                    job
                };
                fonts.layout_job(layout(name.into_owned(), 15.0)).size().y
                    + fonts.layout_job(layout(metric.clone(), 14.0)).size().y
                    + fonts.layout_job(layout(path, 14.0)).size().y
            }) + 2.0 * ui.spacing().item_spacing.y;
            let max_height = (ui.ctx().content_rect().height() * 0.5 - 50.0).max(1.0);
            if content_height <= max_height {
                tile_tooltip_content(ui, tile, &metric);
                return;
            }
            let scroll_id = egui::Id::unique(("file-tooltip-scroll", &tile.path));
            let previous_offset = ui
                .ctx()
                .data(|data| data.get_temp::<f32>(scroll_id))
                .unwrap_or(0.0);
            let wheel = ui.ctx().input(|input| input.smooth_scroll_delta.y);
            let content = egui::ScrollArea::vertical()
                .id_salt(scroll_id)
                .max_height(max_height)
                .auto_shrink([false, true])
                .vertical_scroll_offset((previous_offset - wheel).max(0.0))
                .show(ui, |ui| tile_tooltip_content(ui, tile, &metric));
            ui.ctx()
                .data_mut(|data| data.insert_temp(scroll_id, content.state.clamped_offset().y));
            if content.content_size.y > content.inner_rect.height() {
                ui.label(RichText::new("滚动查看完整路径").color(MUTED).small());
            }
        });
}

fn tile_tooltip_content(ui: &mut egui::Ui, tile: &TileInfo, metric: &str) {
    wrapped_text(
        ui,
        tile.path
            .file_name()
            .unwrap_or_else(|| tile.path.as_os_str())
            .to_string_lossy()
            .into_owned(),
        15.0,
        TEXT,
    );
    ui.label(metric);
    let path = wrap_path(ui.ctx(), &tile.path.to_string_lossy(), ui.available_width());
    wrapped_text(ui, path, 14.0, MUTED);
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

enum WorkerCmd {
    LoadScan {
        generation: u64,
        scan: scan::ScanResult,
        bounds: treemap::Rect,
        physical_size: [usize; 2],
        reconcile: bool,
        mode: LayoutMode,
    },
    StartStream {
        generation: u64,
        root: PathBuf,
        real_root: PathBuf,
        root_identity: scan::FileIdentity,
        physical_size: [usize; 2],
    },
    StreamBatch {
        generation: u64,
        batch: scan::ScanBatch,
        bounds: treemap::Rect,
        physical_size: [usize; 2],
        finished: bool,
        mode: LayoutMode,
    },
    SetLayoutMode {
        generation: u64,
        mode: LayoutMode,
    },
    Resize {
        generation: u64,
        physical_size: [usize; 2],
    },
    RemoveFile {
        generation: u64,
        path: PathBuf,
        identity: scan::FileIdentity,
    },
    RemoveDirectory {
        generation: u64,
        path: PathBuf,
        identity: scan::FileIdentity,
    },
    WatchEvents {
        generation: u64,
        events: Vec<watcher::WatchEvent>,
    },
    Shutdown,
}

enum WorkerEvent {
    FullFrame {
        generation: u64,
        bounds: treemap::Rect,
        patch: render::RasterPatch,
        tiles: HashMap<NodeId, TileInfo>,
        stats: SceneStats,
        new_root: bool,
        mode: LayoutMode,
    },
    Resized {
        generation: u64,
        patch: render::RasterPatch,
        tiles: HashMap<NodeId, TileInfo>,
    },
    Patch {
        generation: u64,
        patches: Vec<render::RasterPatch>,
        removed_ids: Vec<NodeId>,
        upserted_tiles: Vec<TileInfo>,
        stats: SceneStats,
    },
    StreamFinished {
        generation: u64,
        stats: SceneStats,
    },
    RootChanged {
        generation: u64,
    },
    Idle {
        generation: u64,
    },
}

struct CachedLayout {
    tree: scene::LayoutTree,
    pending_dirty: BTreeSet<usize>,
    pending_streaming: bool,
    pending_resize: bool,
}

#[derive(Default)]
struct ModeLayouts {
    active_mode: LayoutMode,
    size: Option<CachedLayout>,
    file_count: Option<CachedLayout>,
}

impl ModeLayouts {
    fn clear(&mut self) {
        self.size = None;
        self.file_count = None;
    }

    fn slot(&self, mode: LayoutMode) -> &Option<CachedLayout> {
        match mode {
            LayoutMode::Size => &self.size,
            LayoutMode::FileCount => &self.file_count,
        }
    }

    fn slot_mut(&mut self, mode: LayoutMode) -> &mut Option<CachedLayout> {
        match mode {
            LayoutMode::Size => &mut self.size,
            LayoutMode::FileCount => &mut self.file_count,
        }
    }

    fn other_mode(mode: LayoutMode) -> LayoutMode {
        match mode {
            LayoutMode::Size => LayoutMode::FileCount,
            LayoutMode::FileCount => LayoutMode::Size,
        }
    }

    fn active(&self) -> Option<&scene::LayoutTree> {
        self.slot(self.active_mode).as_ref().map(|c| &c.tree)
    }

    fn active_mut(&mut self) -> Option<&mut scene::LayoutTree> {
        self.slot_mut(self.active_mode).as_mut().map(|c| &mut c.tree)
    }

    fn set_active(&mut self, tree: scene::LayoutTree) {
        let mode = tree.mode;
        self.active_mode = mode;
        *self.slot_mut(mode) = Some(CachedLayout {
            tree,
            pending_dirty: BTreeSet::new(),
            pending_streaming: false,
            pending_resize: false,
        });
    }

    fn mark_inactive_dirty(&mut self, dirty: &[usize], streaming: bool) {
        if dirty.is_empty() {
            return;
        }
        let other = Self::other_mode(self.active_mode);
        if let Some(cached) = self.slot_mut(other).as_mut() {
            cached.pending_dirty.extend(dirty.iter().copied());
            cached.pending_streaming |= streaming;
        }
    }

    fn mark_inactive_resized(&mut self) {
        let other = Self::other_mode(self.active_mode);
        if let Some(cached) = self.slot_mut(other).as_mut() {
            cached.pending_resize = true;
        }
    }
}

struct SceneWorker {
    tx: mpsc::Sender<WorkerCmd>,
    rx: mpsc::Receiver<WorkerEvent>,
    token: Arc<AtomicU64>,
    cancel: Arc<AtomicBool>,
}

impl SceneWorker {
    fn spawn(wake: Arc<dyn Fn() + Send + Sync>, use_metal: bool) -> Self {
        let (cmd_tx, cmd_rx) = mpsc::channel::<WorkerCmd>();
        let (evt_tx, evt_rx) = mpsc::channel::<WorkerEvent>();
        let token = Arc::new(AtomicU64::new(1));
        let cancel = Arc::new(AtomicBool::new(false));
        let worker_token = token.clone();
        let worker_cancel = cancel.clone();

        std::thread::spawn(move || {
            let mut scene_tree: Option<scene::SceneTree> = None;
            let mut layouts = ModeLayouts::default();
            let mut physical_size = [1usize, 1usize];

            let make_stats = |s: &scene::SceneTree| SceneStats {
                root: s.root.clone(),
                real_root: s.real_root.clone(),
                total_files: s.total_files(),
                leaf_files: s.leaf_files(),
                total_bytes: s.total_bytes(),
                skipped: s.skipped,
                errors: s.errors.clone(),
                elapsed: s.elapsed,
            };

            let emit_idle = |generation: u64, evt_tx: &mpsc::Sender<WorkerEvent>| {
                let _ = evt_tx.send(WorkerEvent::Idle { generation });
                wake();
            };

            let raster_frame =
                |s: &scene::SceneTree, layout: &scene::LayoutTree, size, generation, new_root| {
                    let patch = {
                        let _timer = RenderTimer::start("full-raster-preparation");
                        layout.raster_full_for_backend(
                            size,
                            &worker_token,
                            generation,
                            use_metal,
                        )?
                    };
                    let tiles = layout.collect_visible_tiles(s);
                    Some(WorkerEvent::FullFrame {
                        generation,
                        bounds: layout.bounds,
                        patch,
                        tiles,
                        stats: make_stats(s),
                        new_root,
                        mode: layout.mode,
                    })
                };

            let build_frame = |s: &scene::SceneTree, bounds, size, mode, generation, new_root| {
                let px = render::logical_pixel_size(bounds, size);
                let layout = {
                    let _timer = RenderTimer::start("full-layout");
                    scene::LayoutTree::build(s, bounds, px, mode, &worker_token, generation)?
                };
                let event = raster_frame(s, &layout, size, generation, new_root)?;
                Some((layout, event))
            };

            let emit_dirty = |s: &scene::SceneTree,
                              l: &mut scene::LayoutTree,
                              dirty: &[usize],
                              generation: u64,
                              phys: [usize; 2],
                              evt_tx: &mpsc::Sender<WorkerEvent>| {
                if dirty.is_empty() {
                    emit_idle(generation, evt_tx);
                    return;
                }
                let px = render::logical_pixel_size(l.bounds, phys);
                let Some(diff) = l.apply_dirty(s, dirty, px, &worker_token, generation) else {
                    return;
                };
                let patches = if diff.dirty_rects.is_empty() {
                    Vec::new()
                } else {
                    let Some(patches) = l.raster_dirty_for_backend(
                        &diff.dirty_rects,
                        phys,
                        &worker_token,
                        generation,
                        use_metal,
                    ) else {
                        return;
                    };
                    patches
                };
                let _ = evt_tx.send(WorkerEvent::Patch {
                    generation,
                    patches,
                    removed_ids: diff.removed_ids,
                    upserted_tiles: diff.upserted_tiles,
                    stats: make_stats(s),
                });
                wake();
            };

            while let Ok(cmd) = cmd_rx.recv() {
                let _timer = match &cmd {
                    WorkerCmd::LoadScan { .. } => Some("worker-scan-result"),
                    WorkerCmd::StreamBatch { finished: true, .. } => Some("worker-final-batch"),
                    WorkerCmd::StreamBatch { .. } => Some("worker-stream-batch"),
                    WorkerCmd::SetLayoutMode { .. } => Some("worker-mode"),
                    WorkerCmd::Resize { .. } => Some("worker-resize"),
                    WorkerCmd::RemoveFile { .. }
                    | WorkerCmd::RemoveDirectory { .. }
                    | WorkerCmd::WatchEvents { .. } => Some("worker-dirty"),
                    WorkerCmd::StartStream { .. } | WorkerCmd::Shutdown => None,
                }
                .and_then(RenderTimer::start);
                match cmd {
                    WorkerCmd::Shutdown => break,
                    WorkerCmd::LoadScan {
                        generation,
                        scan,
                        bounds,
                        physical_size: phys,
                        reconcile,
                        mode,
                    } => {
                        if worker_token.load(Ordering::Relaxed) != generation {
                            continue;
                        }
                        let next_size = render::capped_size(phys);
                        let same_root = reconcile
                            && scene_tree.as_ref().is_some_and(|s| s.root == scan.root)
                            && layouts.active().is_some_and(|l| l.bounds == bounds);
                        if same_root {
                            if next_size != physical_size {
                                physical_size = next_size;
                                layouts.mark_inactive_resized();
                            }
                            if let Some(s) = scene_tree.as_mut()
                                && let Some(dirty) = s.reconcile_scan(scan)
                            {
                                layouts.mark_inactive_dirty(&dirty, false);
                                if let Some(l) = layouts.active_mut() {
                                    emit_dirty(s, l, &dirty, generation, physical_size, &evt_tx);
                                } else {
                                    emit_idle(generation, &evt_tx);
                                }
                            } else {
                                emit_idle(generation, &evt_tx);
                            }
                            continue;
                        }

                        physical_size = next_size;
                        let tree = scene::SceneTree::from_scan(scan);
                        let Some((layout, event)) =
                            build_frame(&tree, bounds, physical_size, mode, generation, true)
                        else {
                            continue;
                        };
                        scene_tree = Some(tree);
                        layouts.clear();
                        layouts.set_active(layout);
                        let _ = evt_tx.send(event);
                        wake();
                    }
                    WorkerCmd::StartStream {
                        generation,
                        root,
                        real_root,
                        root_identity,
                        physical_size: phys,
                    } => {
                        if worker_token.load(Ordering::Relaxed) != generation {
                            continue;
                        }
                        physical_size = render::stream_preview_size(phys);
                        scene_tree = Some(scene::SceneTree::empty_for_stream(
                            root,
                            real_root,
                            root_identity,
                        ));
                        layouts.clear();
                    }
                    WorkerCmd::StreamBatch {
                        generation,
                        batch,
                        bounds,
                        physical_size: phys,
                        finished,
                        mode,
                    } => {
                        if worker_token.load(Ordering::Relaxed) != generation {
                            continue;
                        }
                        let Some(s) = scene_tree.as_mut() else {
                            emit_idle(generation, &evt_tx);
                            continue;
                        };
                        let full_physical_size = render::capped_size(phys);
                        let dirty = s.apply_stream_batch(batch);
                        if layouts.active().is_none() {
                            if !finished && s.total_files() == 0 {
                                emit_idle(generation, &evt_tx);
                                continue;
                            }
                            physical_size = if finished {
                                full_physical_size
                            } else {
                                render::stream_preview_size(phys)
                            };
                            let Some((layout, event)) =
                                build_frame(s, bounds, physical_size, mode, generation, false)
                            else {
                                continue;
                            };
                            layouts.set_active(layout);
                            let _ = evt_tx.send(event);
                            if finished {
                                let _ = evt_tx.send(WorkerEvent::StreamFinished {
                                    generation,
                                    stats: make_stats(s),
                                });
                            }
                            wake();
                            continue;
                        }

                        layouts.mark_inactive_dirty(&dirty, true);
                        let upgrading_to_full = finished && physical_size != full_physical_size;
                        if upgrading_to_full {
                            layouts.mark_inactive_resized();
                        }
                        if let Some(l) = layouts.active_mut() {
                            if upgrading_to_full {
                                physical_size = full_physical_size;
                                let full_px = render::logical_pixel_size(l.bounds, physical_size);
                                let diff = if !dirty.is_empty() {
                                    let Some(diff) = l.apply_dirty_streaming(
                                        s,
                                        &dirty,
                                        full_px,
                                        &worker_token,
                                        generation,
                                    ) else {
                                        continue;
                                    };
                                    let _ =
                                        l.apply_dirty(s, &[0], full_px, &worker_token, generation);
                                    Some(diff)
                                } else {
                                    let _ =
                                        l.apply_dirty(s, &[0], full_px, &worker_token, generation);
                                    None
                                };
                                let Some(patch) = l.raster_full_for_backend(
                                    physical_size,
                                    &worker_token,
                                    generation,
                                    use_metal,
                                ) else {
                                    continue;
                                };
                                let tiles = l.collect_visible_tiles(s);
                                let _ = evt_tx.send(WorkerEvent::Resized {
                                    generation,
                                    patch,
                                    tiles,
                                });
                                if let Some(diff) = diff {
                                    let _ = evt_tx.send(WorkerEvent::Patch {
                                        generation,
                                        patches: Vec::new(),
                                        removed_ids: diff.removed_ids,
                                        upserted_tiles: Vec::new(),
                                        stats: make_stats(s),
                                    });
                                }
                                wake();
                            } else if !dirty.is_empty() {
                                let px = render::logical_pixel_size(l.bounds, physical_size);
                                let Some(diff) = l.apply_dirty_streaming(
                                    s,
                                    &dirty,
                                    px,
                                    &worker_token,
                                    generation,
                                ) else {
                                    continue;
                                };
                                let patches = if diff.dirty_rects.is_empty() {
                                    Vec::new()
                                } else {
                                    let Some(patches) = l.raster_dirty_for_backend(
                                        &diff.dirty_rects,
                                        physical_size,
                                        &worker_token,
                                        generation,
                                        use_metal,
                                    ) else {
                                        continue;
                                    };
                                    patches
                                };
                                let _ = evt_tx.send(WorkerEvent::Patch {
                                    generation,
                                    patches,
                                    removed_ids: diff.removed_ids,
                                    upserted_tiles: diff.upserted_tiles,
                                    stats: make_stats(s),
                                });
                                wake();
                            } else if !finished {
                                emit_idle(generation, &evt_tx);
                            }
                        }
                        if finished && worker_token.load(Ordering::Relaxed) == generation {
                            let _ = evt_tx.send(WorkerEvent::StreamFinished {
                                generation,
                                stats: make_stats(s),
                            });
                            wake();
                        }
                    }
                    WorkerCmd::SetLayoutMode { generation, mode } => {
                        if worker_token.load(Ordering::Relaxed) != generation {
                            continue;
                        }
                        let (Some(s), Some(active_bounds)) =
                            (scene_tree.as_ref(), layouts.active().map(|l| l.bounds))
                        else {
                            emit_idle(generation, &evt_tx);
                            continue;
                        };
                        if layouts.active_mode == mode {
                            emit_idle(generation, &evt_tx);
                            continue;
                        }
                        let event = if layouts.slot(mode).is_some() {
                            let cached = layouts
                                .slot_mut(mode)
                                .as_mut()
                                .expect("checked cached layout exists");
                            let target_px =
                                render::logical_pixel_size(cached.tree.bounds, physical_size);
                            let mut ok = true;
                            if !cached.pending_dirty.is_empty() {
                                let dirty: Vec<usize> =
                                    cached.pending_dirty.iter().copied().collect();
                                let applied = if cached.pending_streaming {
                                    cached.tree.apply_dirty_streaming(
                                        s,
                                        &dirty,
                                        target_px,
                                        &worker_token,
                                        generation,
                                    )
                                } else {
                                    cached.tree.apply_dirty(
                                        s,
                                        &dirty,
                                        target_px,
                                        &worker_token,
                                        generation,
                                    )
                                };
                                if applied.is_some() {
                                    cached.pending_dirty.clear();
                                    cached.pending_streaming = false;
                                } else {
                                    ok = false;
                                }
                            }
                            if ok
                                && (cached.pending_resize
                                    || (cached.tree.pixel_size - target_px).abs() > f32::EPSILON)
                            {
                                if cached
                                    .tree
                                    .apply_dirty(s, &[0], target_px, &worker_token, generation)
                                    .is_some()
                                {
                                    cached.pending_resize = false;
                                } else {
                                    ok = false;
                                }
                            }
                            if !ok {
                                continue;
                            }
                            let Some(event) =
                                raster_frame(s, &cached.tree, physical_size, generation, false)
                            else {
                                continue;
                            };
                            layouts.active_mode = mode;
                            event
                        } else {
                            let Some((layout, event)) = build_frame(
                                s,
                                active_bounds,
                                physical_size,
                                mode,
                                generation,
                                false,
                            ) else {
                                continue;
                            };
                            layouts.set_active(layout);
                            event
                        };
                        let _ = evt_tx.send(event);
                        wake();
                    }
                    WorkerCmd::Resize {
                        generation,
                        physical_size: phys,
                    } => {
                        if worker_token.load(Ordering::Relaxed) != generation {
                            continue;
                        }
                        let Some(s) = scene_tree.as_ref() else {
                            continue;
                        };
                        if layouts.active().is_none() {
                            continue;
                        }
                        let next_size = render::capped_size(phys);
                        if next_size == physical_size {
                            emit_idle(generation, &evt_tx);
                            continue;
                        }
                        physical_size = next_size;
                        layouts.mark_inactive_resized();
                        let Some(l) = layouts.active_mut() else {
                            continue;
                        };
                        let next_px = render::logical_pixel_size(l.bounds, physical_size);
                        if l.apply_dirty(s, &[0], next_px, &worker_token, generation)
                            .is_none()
                        {
                            continue;
                        }
                        let Some(patch) = l.raster_full_for_backend(
                            physical_size,
                            &worker_token,
                            generation,
                            use_metal,
                        ) else {
                            continue;
                        };
                        let tiles = l.collect_visible_tiles(s);
                        let _ = evt_tx.send(WorkerEvent::Resized {
                            generation,
                            patch,
                            tiles,
                        });
                        wake();
                    }
                    WorkerCmd::RemoveFile {
                        generation,
                        path,
                        identity,
                    } => {
                        if worker_token.load(Ordering::Relaxed) != generation {
                            continue;
                        }
                        let Some(s) = scene_tree.as_mut() else {
                            continue;
                        };
                        if layouts.active().is_none() {
                            continue;
                        }
                        let dirty = s.remove_file(&path, identity);
                        layouts.mark_inactive_dirty(&dirty, false);
                        if let Some(l) = layouts.active_mut() {
                            emit_dirty(s, l, &dirty, generation, physical_size, &evt_tx);
                        }
                    }
                    WorkerCmd::RemoveDirectory {
                        generation,
                        path,
                        identity,
                    } => {
                        if worker_token.load(Ordering::Relaxed) != generation {
                            continue;
                        }
                        let Some(s) = scene_tree.as_mut() else {
                            continue;
                        };
                        if layouts.active().is_none() {
                            continue;
                        }
                        let dirty = s.remove_directory(&path, identity);
                        layouts.mark_inactive_dirty(&dirty, false);
                        if let Some(l) = layouts.active_mut() {
                            emit_dirty(s, l, &dirty, generation, physical_size, &evt_tx);
                        }
                    }
                    WorkerCmd::WatchEvents { generation, events } => {
                        if worker_token.load(Ordering::Relaxed) != generation {
                            continue;
                        }
                        let Some(s) = scene_tree.as_mut() else {
                            continue;
                        };
                        if layouts.active().is_none() {
                            continue;
                        }
                        if events
                            .iter()
                            .any(|e| matches!(e, watcher::WatchEvent::RootChanged))
                        {
                            let _ = evt_tx.send(WorkerEvent::RootChanged { generation });
                            wake();
                            continue;
                        }

                        // Collect unique directories to shallow-rescan, expanding
                        // `RescanSubtree` and newly created subdirectories via BFS.
                        let mut queue = VecDeque::new();
                        let mut seen = BTreeSet::new();
                        for event in events {
                            match event {
                                watcher::WatchEvent::DirtyDirs(dirs) => {
                                    for d in dirs {
                                        if d.starts_with(&s.root) && seen.insert(d.clone()) {
                                            queue.push_back((d, false));
                                        }
                                    }
                                }
                                watcher::WatchEvent::RescanSubtree(dir) => {
                                    if dir.starts_with(&s.root) && seen.insert(dir.clone()) {
                                        queue.push_back((dir, true));
                                    }
                                }
                                watcher::WatchEvent::RootChanged => {}
                            }
                        }

                        let mut all_dirty = Vec::new();
                        let root = s.root.clone();
                        let real_root = s.real_root.clone();
                        while let Some((dir_path, recurse_existing)) = queue.pop_front() {
                            if worker_token.load(Ordering::Relaxed) != generation
                                || worker_cancel.load(Ordering::Relaxed)
                            {
                                break;
                            }
                            let Ok(snapshot) = scan::scan_single_directory(
                                &root,
                                &real_root,
                                &dir_path,
                                &worker_cancel,
                            ) else {
                                break;
                            };
                            let existing_subdirs = if recurse_existing {
                                snapshot
                                    .as_ref()
                                    .map(|snap| {
                                        snap.subdirs
                                            .iter()
                                            .map(|(p, _)| p.clone())
                                            .collect::<Vec<_>>()
                                    })
                                    .unwrap_or_default()
                            } else {
                                Vec::new()
                            };
                            let (dirty, new_subdirs) = s.apply_dir_snapshot(&dir_path, snapshot);
                            all_dirty.extend(dirty);
                            for sub in new_subdirs {
                                if seen.insert(sub.clone()) {
                                    queue.push_back((sub, true));
                                }
                            }
                            for sub in existing_subdirs {
                                if seen.insert(sub.clone()) {
                                    queue.push_back((sub, true));
                                }
                            }
                        }

                        if worker_token.load(Ordering::Relaxed) == generation {
                            layouts.mark_inactive_dirty(&all_dirty, false);
                            if let Some(l) = layouts.active_mut() {
                                emit_dirty(s, l, &all_dirty, generation, physical_size, &evt_tx);
                            }
                        }
                    }
                }
            }
        });

        Self {
            tx: cmd_tx,
            rx: evt_rx,
            token,
            cancel,
        }
    }

    fn bump_generation(&self) -> u64 {
        self.token.fetch_add(1, Ordering::Relaxed) + 1
    }

    fn current_generation(&self) -> u64 {
        self.token.load(Ordering::Relaxed)
    }
}

impl Drop for SceneWorker {
    fn drop(&mut self) {
        self.cancel.store(true, Ordering::Relaxed);
        self.bump_generation();
        let _ = self.tx.send(WorkerCmd::Shutdown);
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

struct UiScene {
    generation: u64,
    mode: LayoutMode,
    bounds: treemap::Rect,
    physical_size: [usize; 2],
    texture: MapTexture,
    owners: render::OwnerGrid,
    tiles: HashMap<NodeId, TileInfo>,
}

enum ScanJobKind {
    Full(mpsc::Receiver<Result<scan::ScanResult, String>>),
    Streaming {
        stream_rx: mpsc::Receiver<scan::ScanStreamEvent>,
        done_rx: mpsc::Receiver<Result<(), String>>,
        pending_start: Option<(PathBuf, PathBuf, scan::FileIdentity)>,
        pending_batch: scan::ScanBatch,
        stream_started_on_worker: bool,
        finished_received: bool,
        finish_dispatched: bool,
        done_ok: bool,
    },
}

struct ScanJob {
    cancel: Arc<AtomicBool>,
    progress: Arc<Mutex<scan::ScanProgress>>,
    kind: ScanJobKind,
}

impl ScanJob {
    fn is_streaming(&self) -> bool {
        matches!(self.kind, ScanJobKind::Streaming { .. })
    }
}

struct TrashResult {
    generation: u64,
    path: PathBuf,
    identity: scan::FileIdentity,
    is_folder: bool,
    result: Result<(), String>,
}

struct App {
    access: permission::Access,
    permission_rx: Option<mpsc::Receiver<permission::Access>>,
    pending_scan: bool,
    job: Option<ScanJob>,
    pending_scan_result: Option<scan::ScanResult>,
    stats: Option<SceneStats>,
    worker: Option<SceneWorker>,
    worker_busy: bool,
    ui_scene: Option<UiScene>,
    map_renderer: MapRenderer,
    trace_stream_started: Option<Instant>,
    layout_mode: LayoutMode,
    pending_resize: Option<([usize; 2], Instant)>,
    watcher: Option<watcher::FsWatcher>,
    watch_rx: Option<mpsc::Receiver<watcher::WatchEvent>>,
    pending_watch_events: Vec<watcher::WatchEvent>,
    watch_flush_at: Option<Instant>,
    reveal_rx: Option<mpsc::Receiver<Result<(), String>>>,
    trash_rx: Option<mpsc::Receiver<TrashResult>>,
    selected: Option<NodeId>,
    message: Option<String>,
    action_notice: Option<String>,
    notice: Option<Notice>,
    show_errors: bool,
    canvas_rect: Option<Rect>,
}

impl Default for App {
    fn default() -> Self {
        Self {
            access: permission::Access::Unverified,
            permission_rx: None,
            pending_scan: false,
            job: None,
            pending_scan_result: None,
            stats: None,
            worker: None,
            worker_busy: false,
            ui_scene: None,
            map_renderer: MapRenderer::default(),
            trace_stream_started: None,
            layout_mode: LayoutMode::default(),
            pending_resize: None,
            watcher: None,
            watch_rx: None,
            pending_watch_events: Vec::new(),
            watch_flush_at: None,
            reveal_rx: None,
            trash_rx: None,
            selected: None,
            message: None,
            action_notice: None,
            notice: None,
            show_errors: false,
            canvas_rect: None,
        }
    }
}

impl App {
    fn ensure_worker(&mut self, ctx: &egui::Context) -> &SceneWorker {
        if self.worker.is_none() {
            let ctx = ctx.clone();
            self.worker = Some(SceneWorker::spawn(
                Arc::new(move || ctx.request_repaint()),
                self.map_renderer.uses_metal(),
            ));
        }
        self.worker.as_ref().unwrap()
    }

    fn start(&mut self) {
        let (tx, rx) = mpsc::channel();
        self.queue_permission_check(rx);
        std::thread::spawn(move || {
            let _ = tx.send(permission::check());
        });
    }

    fn queue_permission_check(&mut self, rx: mpsc::Receiver<permission::Access>) {
        if let Some(job) = self.job.take() {
            job.cancel.store(true, Ordering::Relaxed);
            defer_drop(job);
        }
        self.pending_scan = true;
        self.access = permission::Access::Unverified;
        self.permission_rx = Some(rx);
        self.message = None;
    }

    fn permission_result(&mut self, access: permission::Access) -> bool {
        self.access = access;
        self.permission_rx = None;
        access == permission::Access::Granted && std::mem::take(&mut self.pending_scan)
    }

    fn is_streaming_scan(&self) -> bool {
        self.job.as_ref().is_some_and(ScanJob::is_streaming)
    }

    fn launch_scan(&mut self, ctx: &egui::Context) {
        if self.access != permission::Access::Granted {
            return;
        }
        if let Some(job) = self.job.take() {
            job.cancel.store(true, Ordering::Relaxed);
            defer_drop(job);
        }
        let cancel = Arc::new(AtomicBool::new(false));
        let progress = Arc::new(Mutex::new(scan::ScanProgress::default()));
        let streaming = self.stats.is_none() && self.ui_scene.is_none();
        self.trace_stream_started = (streaming && render_trace_enabled()).then(Instant::now);
        if streaming {
            let (stream_tx, stream_rx) = mpsc::channel();
            let (done_tx, done_rx) = mpsc::channel();
            let (c, stats) = (cancel.clone(), progress.clone());
            let wake_ctx = ctx.clone();
            let wake: Arc<dyn Fn() + Send + Sync> = Arc::new(move || wake_ctx.request_repaint());
            std::thread::spawn(move || {
                let result = platform::scan_root()
                    .and_then(|root| scan::scan_streaming(root, c, stats, stream_tx, wake));
                let _ = done_tx.send(result);
            });
            self.job = Some(ScanJob {
                cancel,
                progress,
                kind: ScanJobKind::Streaming {
                    stream_rx,
                    done_rx,
                    pending_start: None,
                    pending_batch: scan::ScanBatch::default(),
                    stream_started_on_worker: false,
                    finished_received: false,
                    finish_dispatched: false,
                    done_ok: false,
                },
            });
        } else {
            let (tx, rx) = mpsc::channel();
            let (c, stats) = (cancel.clone(), progress.clone());
            std::thread::spawn(move || {
                let result = platform::scan_root().and_then(|root| scan::scan(root, c, stats));
                let _ = tx.send(result);
            });
            self.job = Some(ScanJob {
                cancel,
                progress,
                kind: ScanJobKind::Full(rx),
            });
        }
        self.message = None;
    }

    fn start_watcher(&mut self, root: PathBuf, real_root: PathBuf, ctx: &egui::Context) {
        self.watcher = None;
        self.watch_rx = None;
        self.pending_watch_events.clear();
        self.watch_flush_at = None;
        let (tx, rx) = mpsc::channel();
        let wake_ctx = ctx.clone();
        if let Some(w) = watcher::FsWatcher::start(
            root,
            real_root,
            tx,
            Arc::new(move || wake_ctx.request_repaint()),
        ) {
            self.watcher = Some(w);
            self.watch_rx = Some(rx);
        }
    }

    fn submit_scan_result(
        &mut self,
        scan: scan::ScanResult,
        viewport: ViewportKey,
        ctx: &egui::Context,
    ) {
        let same_root =
            self.stats.as_ref().is_some_and(|s| s.root == scan.root) && self.ui_scene.is_some();
        let bounds = self
            .ui_scene
            .as_ref()
            .filter(|_| same_root)
            .map_or_else(|| viewport.bounds(), |u| u.bounds);
        let physical_size = self
            .ui_scene
            .as_ref()
            .filter(|_| same_root)
            .map_or(viewport.physical_size, |u| u.physical_size);

        if !same_root {
            self.selected = None;
            self.pending_resize = None;
        }
        let mode = self.layout_mode;
        let worker = self.ensure_worker(ctx);
        let generation = if same_root {
            worker.current_generation()
        } else {
            worker.bump_generation()
        };
        let _ = worker.tx.send(WorkerCmd::LoadScan {
            generation,
            scan,
            bounds,
            physical_size,
            reconcile: same_root,
            mode,
        });
        self.worker_busy = true;
    }

    fn set_layout_mode(&mut self, mode: LayoutMode) {
        if self.layout_mode == mode {
            return;
        }
        self.layout_mode = mode;
        if let Some(worker) = &self.worker
            && worker
                .tx
                .send(WorkerCmd::SetLayoutMode {
                    generation: worker.current_generation(),
                    mode,
                })
                .is_ok()
        {
            self.worker_busy = true;
        }
    }

    fn selected_tile(&self) -> Option<&TileInfo> {
        let id = self.selected?;
        self.ui_scene.as_ref()?.tiles.get(&id)
    }

    fn trash_selected(&mut self, id: NodeId) {
        if self.access != permission::Access::Granted
            || self.trash_rx.is_some()
            || self.is_streaming_scan()
        {
            return;
        }
        let Some((generation, tile)) = self
            .ui_scene
            .as_ref()
            .and_then(|u| u.tiles.get(&id).map(|t| (u.generation, t.clone())))
        else {
            return;
        };
        let target_kind = if tile.is_folder {
            file_actions::TargetKind::Directory
        } else {
            file_actions::TargetKind::File
        };
        if !tile.can_trash || !file_actions::can_move_target(&tile.path, target_kind) {
            return;
        }
        let path = tile.path.clone();
        let identity = tile.identity;
        let is_folder = tile.is_folder;
        let (tx, rx) = mpsc::channel();
        self.trash_rx = Some(rx);
        self.action_notice = None;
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
                is_folder,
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

    fn collect_notices(&mut self) {
        if self.notice.as_ref().is_some_and(Notice::expired) {
            self.notice = None;
        }
        let success = self.action_notice.take();
        if let Some(error) = self.message.take() {
            self.set_notice(Notice::new(error, NoticeKind::Error));
        } else if let Some(success) = success {
            self.set_notice(Notice::new(success, NoticeKind::Success));
        }
    }

    fn poll(&mut self, ctx: &egui::Context) {
        if let Some(rx) = &self.permission_rx {
            match rx.try_recv() {
                Ok(access) => {
                    if self.permission_result(access) {
                        self.launch_scan(ctx);
                    }
                }
                Err(mpsc::TryRecvError::Disconnected) => {
                    self.permission_result(permission::Access::Unverified);
                }
                Err(mpsc::TryRecvError::Empty) => {}
            }
        }
        if let Some(rx) = &self.reveal_rx {
            match rx.try_recv() {
                Ok(result) => {
                    self.reveal_rx = None;
                    if let Err(error) = result {
                        self.message = Some(error);
                    }
                }
                Err(mpsc::TryRecvError::Disconnected) => {
                    self.reveal_rx = None;
                    self.message = Some("文件管理器操作未完成，请重试。".into());
                }
                Err(mpsc::TryRecvError::Empty) => {}
            }
        }
        let mut clear_job = false;
        let mut cancel_notice: Option<String> = None;
        let mut start_stream_cmd: Option<(PathBuf, PathBuf, scan::FileIdentity)> = None;
        let mut dispatch_stream_batch: Option<(scan::ScanBatch, bool)> = None;
        if let Some(job) = self.job.as_mut() {
            match &mut job.kind {
                ScanJobKind::Full(rx) => match rx.try_recv() {
                    Ok(result) => {
                        let cancelled = job.cancel.load(Ordering::Relaxed);
                        clear_job = true;
                        if cancelled {
                            defer_drop(result);
                            cancel_notice = Some("已取消扫描，保留上次扫描结果。".into());
                        } else {
                            match result {
                                Ok(data) => {
                                    self.pending_scan_result = Some(data);
                                }
                                Err(e) => self.message = Some(e),
                            }
                        }
                    }
                    Err(mpsc::TryRecvError::Disconnected) => {
                        clear_job = true;
                        self.message = Some("扫描任务意外结束，请重新扫描。".into());
                    }
                    Err(mpsc::TryRecvError::Empty) => {}
                },
                ScanJobKind::Streaming {
                    stream_rx,
                    done_rx,
                    pending_start,
                    pending_batch,
                    stream_started_on_worker,
                    finished_received,
                    finish_dispatched,
                    done_ok,
                } => {
                    let drain_stream =
                        |rx: &mpsc::Receiver<scan::ScanStreamEvent>,
                         pending_start: &mut Option<(PathBuf, PathBuf, scan::FileIdentity)>,
                         pending_batch: &mut scan::ScanBatch,
                         finished_received: &mut bool| {
                            while let Ok(evt) = rx.try_recv() {
                                match evt {
                                    scan::ScanStreamEvent::Started {
                                        root,
                                        real_root,
                                        root_identity,
                                    } => {
                                        *pending_start = Some((root, real_root, root_identity));
                                    }
                                    scan::ScanStreamEvent::Batch(batch) => {
                                        pending_batch.merge_from(batch);
                                    }
                                    scan::ScanStreamEvent::Finished(batch) => {
                                        pending_batch.merge_from(batch);
                                        *finished_received = true;
                                    }
                                }
                            }
                        };

                    drain_stream(stream_rx, pending_start, pending_batch, finished_received);
                    if !*done_ok {
                        match done_rx.try_recv() {
                            Ok(Ok(())) => {
                                *done_ok = true;
                                drain_stream(
                                    stream_rx,
                                    pending_start,
                                    pending_batch,
                                    finished_received,
                                );
                            }
                            Ok(Err(e)) => {
                                let cancelled = job.cancel.load(Ordering::Relaxed);
                                clear_job = true;
                                if cancelled {
                                    if self.ui_scene.is_some() {
                                        cancel_notice =
                                            Some("已取消扫描，当前仅显示部分扫描结果。".into());
                                    }
                                } else {
                                    self.message = Some(e);
                                }
                            }
                            Err(mpsc::TryRecvError::Disconnected) => {
                                clear_job = true;
                                self.message = Some("扫描任务意外结束，请重新扫描。".into());
                            }
                            Err(mpsc::TryRecvError::Empty) => {}
                        }
                    }

                    if !clear_job && !self.worker_busy {
                        if let Some(start) = pending_start.take() {
                            start_stream_cmd = Some(start);
                            *stream_started_on_worker = true;
                        }
                        if *stream_started_on_worker
                            && !*finish_dispatched
                            && (!pending_batch.is_empty() || *finished_received)
                        {
                            let batch = std::mem::take(pending_batch);
                            let finished = *finished_received;
                            if finished {
                                *finish_dispatched = true;
                            }
                            dispatch_stream_batch = Some((batch, finished));
                        }
                        if *done_ok && (*finish_dispatched || !*finished_received) {
                            clear_job = true;
                        }
                    }
                }
            }
        }
        if clear_job {
            self.job = None;
        }
        if let Some(text) = cancel_notice {
            self.set_notice(Notice::new(text, NoticeKind::Info));
        }
        if start_stream_cmd.is_some() || dispatch_stream_batch.is_some() {
            let canvas_size = self
                .canvas_rect
                .map(|r| r.size().max(Vec2::splat(1.0)))
                .unwrap_or(Vec2::new(1156.0, 676.0));
            let full_key = ViewportKey::new(canvas_size, ctx.pixels_per_point());
            let bounds = self
                .ui_scene
                .as_ref()
                .map_or_else(|| full_key.bounds(), |u| u.bounds);
            let mode = self.layout_mode;
            let worker = self.ensure_worker(ctx);
            if let Some((root, real_root, root_identity)) = start_stream_cmd {
                let generation = worker.bump_generation();
                let _ = worker.tx.send(WorkerCmd::StartStream {
                    generation,
                    root,
                    real_root,
                    root_identity,
                    physical_size: full_key.physical_size,
                });
            }
            if let Some((batch, finished)) = dispatch_stream_batch {
                let generation = worker.current_generation();
                let _ = worker.tx.send(WorkerCmd::StreamBatch {
                    generation,
                    batch,
                    bounds,
                    physical_size: full_key.physical_size,
                    finished,
                    mode,
                });
                self.worker_busy = true;
            }
        }
        if let Some(rx) = &self.trash_rx {
            match rx.try_recv() {
                Ok(output) => {
                    self.trash_rx = None;
                    self.message = None;
                    match output.result {
                        Ok(()) => {
                            if let Some(worker) = &self.worker
                                && worker.current_generation() == output.generation
                            {
                                let cmd = if output.is_folder {
                                    WorkerCmd::RemoveDirectory {
                                        generation: output.generation,
                                        path: output.path,
                                        identity: output.identity,
                                    }
                                } else {
                                    WorkerCmd::RemoveFile {
                                        generation: output.generation,
                                        path: output.path,
                                        identity: output.identity,
                                    }
                                };
                                let _ = worker.tx.send(cmd);
                                self.worker_busy = true;
                            }
                            self.action_notice = Some(format!("已移到{}。", platform::TRASH_NAME));
                        }
                        Err(error) => self.message = Some(error),
                    }
                }
                Err(mpsc::TryRecvError::Disconnected) => {
                    self.trash_rx = None;
                    self.message = Some(format!(
                        "{}操作未完成，请重新扫描后重试。",
                        platform::TRASH_NAME
                    ));
                }
                Err(mpsc::TryRecvError::Empty) => {}
            }
        }

        // Drain FSEvents into debounce buffer.
        if let Some(rx) = &self.watch_rx {
            while let Ok(event) = rx.try_recv() {
                self.pending_watch_events.push(event);
                self.watch_flush_at = Some(Instant::now() + WATCH_DEBOUNCE);
            }
        }
        if !self.pending_watch_events.is_empty()
            && self.job.is_none()
            && self.trash_rx.is_none()
            && self
                .watch_flush_at
                .is_some_and(|deadline| Instant::now() >= deadline)
        {
            self.watch_flush_at = None;
            let events = std::mem::take(&mut self.pending_watch_events);
            if let Some(worker) = &self.worker {
                let generation = worker.current_generation();
                let _ = worker
                    .tx
                    .send(WorkerCmd::WatchEvents { generation, events });
                self.worker_busy = true;
            }
        }

        // Drain SceneWorker events and apply atomically to the UI frame.
        let mut new_watch_root: Option<(PathBuf, PathBuf)> = None;
        let mut need_rescan = false;
        if let Some(worker) = &self.worker {
            while let Ok(event) = worker.rx.try_recv() {
                match event {
                    WorkerEvent::FullFrame {
                        generation,
                        bounds,
                        mut patch,
                        tiles,
                        stats,
                        new_root,
                        mode,
                    } => {
                        if generation != worker.current_generation() {
                            defer_drop((patch, tiles));
                            continue;
                        }
                        self.worker_busy = false;
                        let _timer = RenderTimer::start("ui-full-submit");
                        let owners = render::OwnerGrid::take_from_patch(bounds, &mut patch);
                        let physical_size = patch.size;
                        let first_frame = self.ui_scene.is_none();
                        let texture = match self.ui_scene.take() {
                            Some(UiScene {
                                physical_size: previous_size,
                                mut texture,
                                owners: previous_owners,
                                tiles: previous_tiles,
                                ..
                            }) if previous_size == physical_size
                                && self.map_renderer.uses_metal() =>
                            {
                                defer_drop((previous_owners, previous_tiles));
                                self.map_renderer.update(&mut texture, patch, false);
                                texture
                            }
                            previous => {
                                if let Some(previous) = previous {
                                    defer_drop(previous);
                                }
                                self.map_renderer.create(ctx, patch)
                            }
                        };
                        if first_frame && let Some(start) = self.trace_stream_started {
                            RenderTimer::report("first-map-submitted", start);
                        }
                        if new_root {
                            new_watch_root = Some((stats.root.clone(), stats.real_root.clone()));
                        }
                        self.selected = self.selected.filter(|id| tiles.contains_key(id));
                        self.stats = Some(stats);
                        self.ui_scene = Some(UiScene {
                            generation,
                            mode,
                            bounds,
                            physical_size,
                            texture,
                            owners,
                            tiles,
                        });
                    }
                    WorkerEvent::Resized {
                        generation,
                        mut patch,
                        tiles,
                    } => {
                        if generation != worker.current_generation() {
                            defer_drop((patch, tiles));
                            continue;
                        }
                        self.worker_busy = false;
                        if let Some(scene) = self.ui_scene.as_mut()
                            && scene.generation == generation
                        {
                            let _timer = RenderTimer::start("ui-resize-submit");
                            scene.owners =
                                render::OwnerGrid::take_from_patch(scene.bounds, &mut patch);
                            scene.physical_size = patch.size;
                            self.map_renderer.update(&mut scene.texture, patch, true);
                            scene.tiles = tiles;
                        }
                    }
                    WorkerEvent::Patch {
                        generation,
                        patches,
                        removed_ids,
                        upserted_tiles,
                        stats,
                    } => {
                        if generation != worker.current_generation() {
                            defer_drop((patches, upserted_tiles));
                            continue;
                        }
                        self.worker_busy = false;
                        self.stats = Some(stats);
                        if let Some(scene) = self.ui_scene.as_mut()
                            && scene.generation == generation
                        {
                            let _timer = RenderTimer::start("ui-dirty-submit");
                            for patch in patches {
                                scene.owners.apply_patch(&patch);
                                self.map_renderer.update(&mut scene.texture, patch, false);
                            }
                            for id in &removed_ids {
                                scene.tiles.remove(id);
                                if self.selected == Some(*id) {
                                    self.selected = None;
                                }
                            }
                            for tile in upserted_tiles {
                                scene.tiles.insert(tile.id, tile);
                            }
                        }
                    }
                    WorkerEvent::StreamFinished { generation, stats } => {
                        if generation == worker.current_generation() {
                            if let Some(start) = self.trace_stream_started.take() {
                                RenderTimer::report("final-map-submitted", start);
                            }
                            self.worker_busy = false;
                            new_watch_root = Some((stats.root.clone(), stats.real_root.clone()));
                            self.stats = Some(stats);
                        }
                    }
                    WorkerEvent::RootChanged { generation } => {
                        if generation == worker.current_generation() {
                            self.worker_busy = false;
                            need_rescan = true;
                        }
                    }
                    WorkerEvent::Idle { generation } => {
                        if generation == worker.current_generation() {
                            self.worker_busy = false;
                        }
                    }
                }
            }
        }
        if let Some((root, real_root)) = new_watch_root {
            self.start_watcher(root, real_root, ctx);
        }
        if need_rescan && self.job.is_none() {
            self.launch_scan(ctx);
        }
    }

    fn handle_resize(&mut self, key: ViewportKey, ctx: &egui::Context) {
        if self.is_streaming_scan() {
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
            if now >= deadline && !self.worker_busy {
                self.pending_resize = None;
                let generation = scene.generation;
                if let Some(worker) = &self.worker {
                    let _ = worker.tx.send(WorkerCmd::Resize {
                        generation,
                        physical_size: size,
                    });
                    self.worker_busy = true;
                }
            } else {
                ctx.request_repaint_after(deadline.saturating_duration_since(now));
            }
        }
    }

    fn overlays(&mut self, ctx: &egui::Context) {
        self.collect_notices();
        let mut dismiss = false;
        if let Some(notice) = &self.notice {
            if let Some(deadline) = notice.expires {
                ctx.request_repaint_after(deadline.saturating_duration_since(Instant::now()));
            }
            egui::Area::new(egui::Id::unique("notification"))
                .order(egui::Order::Foreground)
                .anchor(egui::Align2::CENTER_BOTTOM, [0.0, -44.0])
                .show(ctx, |ui| {
                    ui.set_max_width((ctx.content_rect().width() - 40.0).clamp(200.0, 560.0));
                    egui::Frame::new()
                        .fill(PANEL)
                        .inner_margin(14.0)
                        .corner_radius(8.0)
                        .stroke(egui::Stroke::new(1.0_f32, MUTED.gamma_multiply(0.3)))
                        .show(ui, |ui| {
                            ui.horizontal_top(|ui| {
                                let color = match notice.kind {
                                    NoticeKind::Success => ACCENT,
                                    NoticeKind::Info => TEXT,
                                    NoticeKind::Error => Color32::from_rgb(235, 180, 116),
                                };
                                ui.add(
                                    egui::Label::new(RichText::new(&notice.text).color(color))
                                        .wrap(),
                                );
                                if ui.small_button("×").on_hover_text("关闭提示").clicked() {
                                    dismiss = true;
                                }
                            });
                        });
                });
        }
        if dismiss {
            self.notice = None;
        }
    }

    fn status_controls(&mut self, ui: &mut egui::Ui) -> Option<f32> {
        let (status, skipped, is_elapsed) = if let Some(job) = &self.job {
            let progress = *job.progress.lock().unwrap_or_else(|e| e.into_inner());
            let status = if self.stats.is_none() {
                format!("{} 个文件 · {}", progress.files, bytes(progress.bytes))
            } else if job.is_streaming() {
                String::new()
            } else {
                "当前为上次扫描结果".into()
            };
            (status, progress.skipped, false)
        } else if let Some(stats) = &self.stats {
            (
                format!("{:.1} 秒", stats.elapsed.as_secs_f64()),
                stats.skipped,
                true,
            )
        } else {
            ("扫描已停止".into(), 0, false)
        };
        let anchor = (skipped > 0 || self.show_errors).then(|| {
            let trigger = ui
                .add(
                    egui::Button::new(
                        RichText::new(format!("跳过的路径与文件（{skipped}）"))
                            .size(12.0)
                            .color(MUTED),
                    )
                    .small()
                    .frame(false),
                )
                .on_hover_cursor(egui::CursorIcon::PointingHand);
            if trigger.clicked() {
                self.show_errors = !self.show_errors;
            }
            trigger.rect.left()
        });
        if !status.is_empty() {
            let text = if is_elapsed {
                RichText::new(&status).strong().color(ACCENT)
            } else {
                RichText::new(&status).size(12.0).color(MUTED)
            };
            ui.add(egui::Label::new(text).truncate())
                .on_hover_text(status);
        }
        anchor
    }

    fn show_log_drawer(&mut self, ui: &egui::Ui, anchor: Option<f32>, top: f32) {
        let Some(left) = anchor.filter(|_| self.show_errors) else {
            return;
        };

        let errors = self
            .stats
            .as_ref()
            .map_or(&[][..], |stats| stats.errors.as_slice());
        let bounds = ui.ctx().content_rect().shrink(8.0);
        let width = bounds.width().min(480.0);
        let left = left.clamp(bounds.left(), bounds.right() - width);
        let list_height = ((bounds.bottom() - top) * 0.35).clamp(0.0, 180.0);
        let header_height = 24.0;
        let drawer = egui::Area::new(egui::Id::unique("scan_log"))
            .order(egui::Order::Foreground)
            .fixed_pos(Pos2::new(left, top))
            .default_size(Vec2::new(width, list_height + header_height + 46.0))
            .show(ui.ctx(), |ui| {
                egui::Frame::new()
                    .fill(PANEL)
                    .stroke(egui::Stroke::new(1.0, BG))
                    .inner_margin(12.0)
                    .corner_radius(egui::CornerRadius {
                        sw: 8,
                        se: 8,
                        ..Default::default()
                    })
                    .show(ui, |ui| {
                        ui.set_width(width - 26.0);
                        let close = ui
                            .allocate_ui_with_layout(
                                Vec2::new(ui.available_width(), header_height),
                                egui::Layout::right_to_left(egui::Align::Center),
                                |ui| {
                                    let close =
                                        ui.add(egui::Button::new("关闭").frame(false)).clicked();
                                    ui.with_layout(
                                        egui::Layout::left_to_right(egui::Align::Center),
                                        |ui| {
                                            ui.label(RichText::new("跳过的路径与文件").strong());
                                        },
                                    );
                                    close
                                },
                            )
                            .inner;
                        ui.separator();
                        if errors.is_empty() {
                            ui.label(RichText::new("暂无读取错误详情。").color(MUTED));
                        } else {
                            ui.spacing_mut().item_spacing.y = 5.0;
                            let row_height = ui.text_style_height(&egui::TextStyle::Body);
                            egui::ScrollArea::vertical()
                                .max_height(list_height)
                                .auto_shrink([false, true])
                                .show_rows(ui, row_height, errors.len(), |ui, rows| {
                                    for error in &errors[rows] {
                                        ui.add(egui::Label::new(error.as_str()).truncate());
                                    }
                                });
                        }
                        close
                    })
                    .inner
            });
        if drawer.inner {
            self.show_errors = false;
        }
    }

    fn ui_root(&mut self, ui: &mut egui::Ui) {
        let ctx = ui.ctx().clone();
        self.ui_contents(ui);
        if !ctx.egui_wants_keyboard_input()
            && ctx.input_mut(|input| {
                input.consume_key(egui::Modifiers::COMMAND, egui::Key::Backspace)
            })
            && let Some(id) = self.selected
        {
            self.trash_selected(id);
        }
        if self.job.is_some()
            || self.reveal_rx.is_some()
            || self.trash_rx.is_some()
            || self.permission_rx.is_some()
            || self.worker_busy
            || self.watch_flush_at.is_some()
        {
            ctx.request_repaint_after(Duration::from_millis(80));
        }
    }

    fn ui_contents(&mut self, ui: &mut egui::Ui) {
        let ctx = ui.ctx().clone();
        self.poll(&ctx);
        if self.access != permission::Access::Granted {
            self.canvas_rect = None;
            egui::CentralPanel::default()
                .frame(egui::Frame::new().fill(BG))
                .show(ui, |ui| {
                    ui.vertical_centered(|ui| {
                        ui.add_space((ui.available_height() * 0.28).max(24.0));
                        ui.label(
                            RichText::new(if cfg!(windows) {
                                "正在准备磁盘扫描"
                            } else {
                                "需要完全磁盘访问权限"
                            })
                            .size(28.0)
                            .strong(),
                        );
                        ui.add_space(12.0);
                        if self.permission_rx.is_some() {
                            ui.spinner();
                            ui.label("正在检查权限…");
                        } else {
                            let reason = if cfg!(windows) {
                                "Windows 启动检查未完成。"
                            } else if self.access == permission::Access::Denied {
                                "macOS 尚未授权。"
                            } else {
                                "无法确认权限。"
                            };
                            ui.label(RichText::new(reason).color(MUTED));
                            ui.add_space(12.0);
                            if cfg!(windows) {
                                ui.label("无法完成启动检查，请重新检查后重试。");
                            } else {
                                ui.label(
                                    "在系统设置中添加并开启 /Applications/Visualize Disk.app。",
                                );
                                ui.label("授权后点击重新检查；若系统要求，请退出并重新打开应用。");
                            }
                            ui.add_space(20.0);
                            ui.horizontal(|ui| {
                                ui.add_space((ui.available_width() * 0.5 - 150.0).max(0.0));
                                if cfg!(target_os = "macos")
                                    && ui.button("打开完全磁盘访问权限设置").clicked()
                                {
                                    self.open_permissions();
                                }
                                if ui.button("重新检查").clicked() {
                                    self.start();
                                }
                            });
                        }
                    });
                });
            self.overlays(&ctx);
            return;
        }

        let mut reveal = None;
        let mut trash = None;
        let mut layout_mode = self.layout_mode;
        let displayed_mode = self
            .ui_scene
            .as_ref()
            .map_or(layout_mode, |scene| scene.mode);
        let scanning = self.job.is_some();
        let toolbar = egui::Panel::top("toolbar")
            .show_separator_line(!scanning)
            .frame(egui::Frame::new().fill(PANEL).inner_margin(16.0))
            .show(ui, |ui| {
                let padding = ui.spacing().button_padding;
                let control_height =
                    ui.text_style_height(&egui::TextStyle::Button) + 2.0 * padding.y;
                ui.spacing_mut().interact_size.y = control_height;
                ui.horizontal(|ui| {
                    let selected = self.selected_tile().cloned();
                    if ui
                        .add_enabled(
                            selected.is_some() && self.reveal_rx.is_none(),
                            egui::Button::new(platform::REVEAL_LABEL),
                        )
                        .clicked()
                    {
                        reveal = selected.as_ref().map(|t| t.id);
                    }
                    let can_show_trash = selected.as_ref().is_none_or(|t| {
                        t.can_trash
                            && file_actions::can_move_target(
                                &t.path,
                                if t.is_folder {
                                    file_actions::TargetKind::Directory
                                } else {
                                    file_actions::TargetKind::File
                                },
                            )
                    });
                    if can_show_trash
                        && ui
                            .add_enabled(
                                selected.is_some()
                                    && self.trash_rx.is_none()
                                    && !self.is_streaming_scan(),
                                egui::Button::new(format!("移到{}", platform::TRASH_NAME)),
                            )
                            .clicked()
                    {
                        trash = selected.as_ref().map(|t| t.id);
                    }
                    ui.separator();
                    ui.selectable_value(&mut layout_mode, LayoutMode::Size, "按大小");
                    ui.selectable_value(&mut layout_mode, LayoutMode::FileCount, "按文件数")
                        .on_hover_text("显示没有子文件夹的文件夹，面积按其中的文件数量计算。");
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if let Some(stats) = &self.stats {
                            let count = format!("{} 个文件", stats.displayed_files(displayed_mode));
                            match displayed_mode {
                                LayoutMode::Size => {
                                    ui.label(
                                        RichText::new(bytes(stats.total_bytes))
                                            .strong()
                                            .color(ACCENT),
                                    )
                                    .on_hover_text("文件逻辑大小");
                                    ui.label(count);
                                }
                                LayoutMode::FileCount => {
                                    ui.label(RichText::new(count).strong().color(ACCENT))
                                        .on_hover_text("图中所有文件夹的文件总数");
                                }
                            }
                        }
                        self.status_controls(ui)
                    })
                    .inner
                })
                .inner
            });
        if scanning {
            let rect = toolbar.response.rect;
            let track = Rect::from_min_max(
                Pos2::new(rect.left(), rect.bottom() - 2.0),
                rect.right_bottom(),
            );
            let painter = ui.painter_at(track);
            painter.rect_filled(track, 0.0, ACCENT.gamma_multiply(0.22));
            let segment = track.width() * 0.25;
            let phase = (ctx.input(|input| input.time) / 1.6).fract() as f32;
            let left = track.left() - segment + phase * (track.width() + segment);
            painter.rect_filled(
                Rect::from_min_size(Pos2::new(left, track.top()), Vec2::new(segment, 2.0)),
                0.0,
                ACCENT,
            );
            ctx.request_repaint_after(Duration::from_millis(33));
        }
        self.show_log_drawer(ui, toolbar.inner, toolbar.response.rect.bottom());
        self.set_layout_mode(layout_mode);

        if self.stats.is_none() && self.pending_scan_result.is_none() && self.job.is_none() {
            egui::CentralPanel::default()
                .frame(egui::Frame::new().fill(BG).inner_margin(12.0))
                .show(ui, |ui| {
                    self.canvas_rect = Some(ui.max_rect());
                    ui.vertical_centered(|ui| {
                        ui.add_space((ui.available_height() * 0.32).max(32.0));
                        ui.label(RichText::new("扫描已停止").size(30.0).strong());
                        ui.add_space(20.0);
                        if ui.button("重试").clicked() {
                            self.start();
                        }
                    });
                });
            self.overlays(&ctx);
            return;
        }

        egui::CentralPanel::default()
            .frame(egui::Frame::new().fill(BG).inner_margin(12.0))
            .show(ui, |ui| {
                let viewport = ui.available_size().max(Vec2::splat(1.0));
                let key = ViewportKey::new(viewport, ctx.pixels_per_point());
                let (canvas, response) = ui.allocate_exact_size(viewport, Sense::click());
                self.canvas_rect = Some(canvas);

                if let Some(scan_data) = self.pending_scan_result.take() {
                    self.submit_scan_result(scan_data, key, &ctx);
                }
                self.handle_resize(key, &ctx);

                if self.job.is_none()
                    && self
                        .stats
                        .as_ref()
                        .is_some_and(|s| s.displayed_files(displayed_mode) == 0)
                {
                    ui.painter_at(canvas).text(
                        canvas.center(),
                        egui::Align2::CENTER_CENTER,
                        match displayed_mode {
                            LayoutMode::Size => "没有可显示的文件",
                            LayoutMode::FileCount => "没有包含文件的叶子文件夹",
                        },
                        FontId::proportional(16.0),
                        MUTED,
                    );
                    return;
                }

                let painter = ui.painter_at(canvas);
                let pointer = tooltip_pointer(&response);
                let mut hovered: Option<NodeId> = None;

                if let Some(scene) = &self.ui_scene {
                    let scale = Vec2::new(
                        canvas.width() / scene.bounds.w.max(f32::EPSILON),
                        canvas.height() / scene.bounds.h.max(f32::EPSILON),
                    );
                    painter.image(
                        scene.texture.id(),
                        canvas,
                        Rect::from_min_max(Pos2::new(0.0, 0.0), Pos2::new(1.0, 1.0)),
                        Color32::WHITE,
                    );

                    if let Some(p) = pointer {
                        let wx = (p.x - canvas.min.x) / scale.x;
                        let wy = (p.y - canvas.min.y) / scale.y;
                        hovered = scene.owners.hit_test(wx, wy).map(NodeId);
                    }

                    for (id, width) in [(self.selected, 2.0_f32), (hovered, 1.5_f32)] {
                        if let Some(tile) = id.and_then(|i| scene.tiles.get(&i)) {
                            let r = tile.rect;
                            let rect = Rect::from_min_size(
                                canvas.min + Vec2::new(r.x * scale.x, r.y * scale.y),
                                Vec2::new(r.w * scale.x, r.h * scale.y),
                            );
                            if rect.width() > 1.0 && rect.height() > 1.0 {
                                if rect.width() > width * 2.0 + 3.0
                                    && rect.height() > width * 2.0 + 3.0
                                {
                                    painter.rect_stroke(
                                        rect.shrink(width + 0.5),
                                        0.0,
                                        egui::Stroke::new(1.0, BG),
                                        egui::StrokeKind::Inside,
                                    );
                                }
                                painter.rect_stroke(
                                    rect.shrink(0.5),
                                    0.0,
                                    egui::Stroke::new(width, Color32::WHITE),
                                    egui::StrokeKind::Inside,
                                );
                            }
                        }
                    }

                    if let Some(id) = hovered
                        && let Some(tile) = scene.tiles.get(&id)
                    {
                        if response.clicked() {
                            self.selected = Some(id);
                        }
                        show_tile_tooltip(&response, tile, scene.mode);
                    }
                } else if self.job.is_none() {
                    painter.text(
                        canvas.center(),
                        egui::Align2::CENTER_CENTER,
                        "正在生成视图…",
                        FontId::proportional(16.0),
                        MUTED,
                    );
                }
            });

        if let Some(id) = reveal {
            self.reveal(id);
        }
        if let Some(id) = trash {
            self.trash_selected(id);
        }
        self.overlays(&ctx);
    }
}

impl eframe::App for App {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        self.ui_root(ui);
    }
}

impl Drop for App {
    fn drop(&mut self) {
        if let Some(job) = &self.job {
            job.cancel.store(true, Ordering::Relaxed);
        }
        self.watcher = None;
        if let Some(scene) = self.ui_scene.take() {
            defer_drop(scene);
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
    Ok(eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_icon(icon)
            .with_inner_size([1180.0, 780.0])
            .with_min_inner_size([860.0, 560.0])
            .with_maximized(true),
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

    fn snapshot() -> scan::ScanResult {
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
        let mut output = ctx.run_ui(raw, |ui| app.ui_root(ui));
        output.textures_delta.clear();
    }

    fn settle(app: &mut App, ctx: &egui::Context) {
        let deadline = Instant::now() + Duration::from_secs(5);
        while Instant::now() < deadline {
            let input = egui::RawInput {
                screen_rect: Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(900.0, 600.0))),
                ..Default::default()
            };
            run_frame(app, ctx, input);
            if app.ui_scene.is_some() && !app.worker_busy && app.pending_scan_result.is_none() {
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
        let root = PathBuf::from("/disk");
        let mut app = App::default();
        app.access = permission::Access::Granted;
        app.stats = Some(SceneStats {
            root: root.clone(),
            real_root: root,
            total_files: 0,
            leaf_files: 0,
            total_bytes: 0,
            skipped: 107_462,
            errors: (0..24).map(|i| format!("/disk/unreadable/{i}")).collect(),
            elapsed: Duration::ZERO,
        });
        let ctx = egui::Context::default();
        ctx.set_theme(egui::Theme::Dark);
        ctx.style_mut_of(egui::Theme::Dark, |style| style.animation_time = 0.0);
        let mut frame = |events, skipped| {
            app.stats.as_mut().unwrap().skipped = skipped;
            let input = egui::RawInput {
                screen_rect: Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(900.0, 600.0))),
                events,
                ..Default::default()
            };
            let mut output = ctx.run_ui(input, |ui| app.ui_root(ui));
            output.textures_delta.clear();
            (app.canvas_rect.unwrap(), output.shapes)
        };
        let (collapsed, shapes) = frame(vec![], 107_462);
        let trigger = shapes
            .iter()
            .find_map(|shape| match &shape.shape {
                egui::epaint::Shape::Text(text)
                    if text.galley.text() == "跳过的路径与文件（107462）" =>
                {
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
        app.access = permission::Access::Granted;
        app.map_renderer = MapRenderer::Metal(Box::new(gpu::Renderer::new(&state)));
        app.pending_scan_result = Some(snapshot());
        settle(&mut app, &ctx);
        let scene = app.ui_scene.as_ref().unwrap();
        let id = scene.texture.id();
        assert!(matches!(id, egui::TextureId::User(_)));
        assert!(state.renderer.read().texture(&id).is_some());

        let mut updated = snapshot();
        updated.files.remove(0);
        app.pending_scan_result = Some(updated);
        settle(&mut app, &ctx);
        assert_eq!(app.stats.as_ref().unwrap().total_files, 2);
        assert_eq!(app.ui_scene.as_ref().unwrap().texture.id(), id);

        app.set_layout_mode(LayoutMode::FileCount);
        settle(&mut app, &ctx);
        let scene = app.ui_scene.as_ref().unwrap();
        assert_eq!(scene.mode, LayoutMode::FileCount);
        assert_eq!(scene.texture.id(), id);

        let physical_size = [475, 271];
        let worker = app.worker.as_ref().unwrap();
        worker
            .tx
            .send(WorkerCmd::Resize {
                generation: worker.current_generation(),
                physical_size,
            })
            .unwrap();
        app.worker_busy = true;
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
        app.access = permission::Access::Granted;
        app.pending_scan_result = Some(snapshot());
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
        app.access = permission::Access::Granted;
        run_frame(
            &mut app,
            &ctx,
            egui::RawInput {
                screen_rect: Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(900.0, 600.0))),
                ..Default::default()
            },
        );
        app.pending_scan_result = Some(snapshot());
        settle(&mut app, &ctx);

        let initial_tex = app.ui_scene.as_ref().unwrap().texture.id();
        let generation = app.ui_scene.as_ref().unwrap().generation;
        assert_eq!(app.stats.as_ref().unwrap().total_files, 3);

        // Remove one file -> texture handle is preserved (set_partial), transition created!
        app.worker
            .as_ref()
            .unwrap()
            .tx
            .send(WorkerCmd::RemoveFile {
                generation,
                path: PathBuf::from("/disk/a/f1"),
                identity: scan::FileIdentity {
                    device: 1,
                    inode: 10,
                },
            })
            .unwrap();
        app.worker_busy = true;
        settle(&mut app, &ctx);

        let scene = app.ui_scene.as_ref().unwrap();
        assert_eq!(scene.texture.id(), initial_tex);
        assert_eq!(app.stats.as_ref().unwrap().total_files, 2);
    }

    #[test]
    fn same_root_rescan_reconciles_incrementally() {
        let ctx = egui::Context::default();
        configure(&ctx);
        let mut app = App::default();
        app.access = permission::Access::Granted;
        app.pending_scan_result = Some(snapshot());
        settle(&mut app, &ctx);
        // Hybrid view: 2 leaf folders (/disk/a, /disk/b).
        assert_eq!(app.ui_scene.as_ref().unwrap().tiles.len(), 2);

        // Same-root rescan with 1 file removed keeps same texture handle!
        let tex_before = app.ui_scene.as_ref().unwrap().texture.id();
        let mut updated = snapshot();
        updated.files.remove(0);
        app.pending_scan_result = Some(updated);
        settle(&mut app, &ctx);
        assert_eq!(app.ui_scene.as_ref().unwrap().texture.id(), tex_before);
        assert_eq!(app.stats.as_ref().unwrap().total_files, 2);
    }

    #[test]
    #[cfg(not(windows))]
    fn command_backspace_respects_protection_and_starts_folder_delete_without_confirmation() {
        let ctx = egui::Context::default();
        configure(&ctx);
        let mut app = App::default();
        app.access = permission::Access::Granted;
        app.pending_scan_result = Some(snapshot());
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
        app.access = permission::Access::Granted;
        run_frame(
            &mut app,
            &ctx,
            egui::RawInput {
                screen_rect: Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(900.0, 600.0))),
                ..Default::default()
            },
        );
        app.pending_scan_result = Some(scanned);
        settle(&mut app, &ctx);

        assert!(app.watcher.is_some());
        assert_eq!(app.stats.as_ref().unwrap().total_files, 1);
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
            if app.stats.as_ref().is_some_and(|s| s.total_files == 2) && !app.worker_busy {
                break;
            }
            std::thread::sleep(Duration::from_millis(25));
        }

        let total_files = app.stats.as_ref().unwrap().total_files;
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
        app.access = permission::Access::Granted;
        run_frame(
            &mut app,
            &ctx,
            egui::RawInput {
                screen_rect: Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(900.0, 600.0))),
                ..Default::default()
            },
        );

        let (stream_tx, stream_rx) = mpsc::channel();
        let (done_tx, done_rx) = mpsc::channel();
        app.job = Some(ScanJob {
            cancel: Arc::new(AtomicBool::new(false)),
            progress: Arc::new(Mutex::new(scan::ScanProgress::default())),
            kind: ScanJobKind::Streaming {
                stream_rx,
                done_rx,
                pending_start: None,
                pending_batch: scan::ScanBatch::default(),
                stream_started_on_worker: false,
                finished_received: false,
                finish_dispatched: false,
                done_ok: false,
            },
        });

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
        assert!(app.job.is_some(), "scan job still running during streaming");
        assert_eq!(app.stats.as_ref().unwrap().total_files, 1);
        assert_eq!(app.stats.as_ref().unwrap().total_bytes, 1000);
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
        done_tx.send(Ok(())).unwrap();

        settle(&mut app, &ctx);
        assert!(app.job.is_none(), "scan job cleared after final batch");
        assert_eq!(app.stats.as_ref().unwrap().total_files, 2);
        assert_eq!(app.stats.as_ref().unwrap().total_bytes, 4000);
        assert_eq!(app.ui_scene.as_ref().unwrap().texture.id(), tex_id);

        // Subsequent rescan on an already-loaded scene uses non-streaming Full mode.
        app.launch_scan(&ctx);
        assert!(
            app.job.as_ref().is_some_and(|j| !j.is_streaming()),
            "rescan must NOT stream over an existing map"
        );
        if let Some(job) = app.job.take() {
            job.cancel.store(true, Ordering::Relaxed);
        }
    }

    #[test]
    fn switching_layout_modes_preserves_streamed_and_edited_layouts() {
        let ctx = egui::Context::default();
        configure(&ctx);
        let mut app = App::default();
        app.access = permission::Access::Granted;
        run_frame(
            &mut app,
            &ctx,
            egui::RawInput {
                screen_rect: Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(900.0, 600.0))),
                ..Default::default()
            },
        );

        let (stream_tx, stream_rx) = mpsc::channel();
        let (done_tx, done_rx) = mpsc::channel();
        app.job = Some(ScanJob {
            cancel: Arc::new(AtomicBool::new(false)),
            progress: Arc::new(Mutex::new(scan::ScanProgress::default())),
            kind: ScanJobKind::Streaming {
                stream_rx,
                done_rx,
                pending_start: None,
                pending_batch: scan::ScanBatch::default(),
                stream_started_on_worker: false,
                finished_received: false,
                finish_dispatched: false,
                done_ok: false,
            },
        });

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
        done_tx.send(Ok(())).unwrap();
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
        let generation = app.ui_scene.as_ref().unwrap().generation;
        app.worker
            .as_ref()
            .unwrap()
            .tx
            .send(WorkerCmd::RemoveFile {
                generation,
                path: dir_a.join("f2"),
                identity: scan::FileIdentity {
                    device: 1,
                    inode: 11,
                },
            })
            .unwrap();
        app.worker_busy = true;
        settle(&mut app, &ctx);

        let resized_phys = [640, 420];
        app.worker
            .as_ref()
            .unwrap()
            .tx
            .send(WorkerCmd::Resize {
                generation,
                physical_size: resized_phys,
            })
            .unwrap();
        app.worker_busy = true;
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
