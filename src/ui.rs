//! The treemap and the ranked list are two ways to inspect the same scene.
//! The inspector never changes the map's bounds when a selection changes.
mod map;
mod sidebar;
mod states;
#[cfg(test)]
mod tests;
mod titlebar;
mod widgets;

use crate::{
    App, LayoutMode, NodeId, Notice, NoticeKind, SceneStats, TileInfo, UiScene, ViewportKey, bytes,
    permission::Access, platform, scan::ScanProgress,
};
use eframe::egui::{
    self, Align2, Color32, FontId, Key, Modifiers, Pos2, Rect, RichText, Sense, Stroke, StrokeKind,
    Ui, Vec2, pos2, vec2,
};
#[cfg(test)]
pub(crate) use map::tooltip_size;
use std::{
    borrow::Cow,
    sync::atomic::Ordering,
    time::{Duration, Instant},
};
pub(crate) use widgets::configure;
use widgets::*;

#[derive(Default)]
pub(crate) struct ViewState {
    sidebar_hidden: bool,
    labels_hidden: bool,
    search: String,
    focus_search: bool,
    ranking: Option<Vec<NodeId>>,
    matches: Option<Vec<NodeId>>,
    scroll_to_top: bool,
    scroll_to_selection: bool,
}

impl ViewState {
    pub(crate) fn invalidate_tiles(&mut self) {
        self.ranking = None;
        self.matches = None;
    }

    fn reset_search(&mut self) {
        self.search.clear();
        self.matches = None;
        self.scroll_to_top = true;
    }
}

fn number(value: u64) -> String {
    let digits = value.to_string();
    let mut grouped = String::with_capacity(digits.len() + digits.len() / 3);
    for (idx, digit) in digits.chars().enumerate() {
        if idx > 0 && (digits.len() - idx).is_multiple_of(3) {
            grouped.push(',');
        }
        grouped.push(digit);
    }
    grouped
}

fn percent(part: u64, total: u64) -> String {
    if total == 0 {
        return "—".into();
    }
    let value = part as f64 / total as f64 * 100.;
    if part != 0 && value < 0.1 {
        "<0.1%".into()
    } else {
        format!("{value:.1}%")
    }
}

impl LayoutMode {
    fn total(self, stats: &SceneStats) -> u64 {
        match self {
            Self::Size => stats.total_bytes,
            Self::FileCount => stats.leaf_files as u64,
        }
    }

    fn explanation(self) -> &'static str {
        match self {
            Self::Size => "面积按文件逻辑大小计算。没有子文件夹的目录会合并为一个图块。",
            Self::FileCount => "只显示没有子文件夹的目录，面积按其中的文件数计算",
        }
    }
}

impl TileInfo {
    fn name(&self) -> Cow<'_, str> {
        self.path
            .file_name()
            .unwrap_or(self.path.as_os_str())
            .to_string_lossy()
    }

    fn icon(&self) -> Icon {
        if self.is_folder {
            Icon::Folder
        } else {
            Icon::File
        }
    }

    fn weight(&self, mode: LayoutMode) -> u64 {
        match mode {
            LayoutMode::Size => self.size,
            LayoutMode::FileCount => self.file_count as u64,
        }
    }

    fn metric(&self, mode: LayoutMode) -> String {
        match mode {
            LayoutMode::Size => bytes(self.size),
            LayoutMode::FileCount => format!("{} 个文件", number(self.file_count as u64)),
        }
    }
}

/// Geometry is expressed in logical points. The actual canvas is also used
/// for raster resolution, picking, labels and selection outlines.
struct Workspace {
    toolbar: Rect,
    canvas: Rect,
    inspector: Rect,
    sidebar: Option<Rect>,
}

impl Workspace {
    fn toolbar_rect(bounds: Rect) -> Rect {
        let height = if bounds.width() < 1000. { 56. } else { 64. };
        Rect::from_min_size(bounds.min, vec2(bounds.width(), height))
    }

    fn new(bounds: Rect, hide_sidebar: bool) -> Self {
        let narrow = bounds.width() < 1000.;
        let pad = if narrow { 12. } else { 16. };
        let toolbar = Self::toolbar_rect(bounds);
        let mut body = bounds;
        body.min.y = toolbar.bottom();
        let sidebar = (!hide_sidebar && bounds.width() >= 700.).then(|| {
            let width = (bounds.width() * 0.255).round().clamp(272., 368.);
            let rect = Rect::from_min_max(pos2(body.right() - width, body.top()), body.max);
            body.max.x = rect.left();
            rect
        });
        let mut canvas = body.shrink(pad);
        canvas.max.y =
            (body.bottom() - if bounds.height() < 620. { 64. } else { 76. }).max(canvas.top() + 1.);
        let inspector =
            Rect::from_min_max(canvas.left_bottom(), pos2(canvas.right(), body.bottom()));
        Self {
            toolbar,
            canvas,
            inspector,
            sidebar,
        }
    }
}

impl App {
    pub(crate) fn ui_root(&mut self, ui: &mut Ui, frame: Option<&eframe::Frame>) {
        let ctx = ui.ctx().clone();
        self.poll(&ctx);
        egui::CentralPanel::default()
            .frame(egui::Frame::new().fill(BG))
            .show(ui, |ui| {
                if self.access == Access::Granted {
                    self.workspace(ui, frame);
                } else {
                    self.canvas_rect = None;
                    let rect = Workspace::toolbar_rect(ui.max_rect());
                    titlebar::TitleBar::new(ui, frame, rect).handle_input(&[]);
                    self.access_screen(ui);
                }
            });
        self.overlays(&ctx);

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

    fn displayed_mode(&self) -> LayoutMode {
        self.ui_scene
            .as_ref()
            .map_or(self.layout_mode, |scene| scene.mode)
    }

    fn has_map(&self) -> bool {
        self.ui_scene
            .as_ref()
            .is_some_and(|scene| !scene.tiles.is_empty())
            && self
                .stats
                .as_ref()
                .is_some_and(|s| s.displayed_files(self.displayed_mode()) > 0)
    }

    fn workspace(&mut self, ui: &mut Ui, frame: Option<&eframe::Frame>) {
        let ctx = ui.ctx().clone();
        self.shortcuts(&ctx);
        let layout = Workspace::new(ui.max_rect(), self.view.sidebar_hidden);
        let progress = self
            .job
            .as_ref()
            .map(|job| *job.progress.lock().unwrap_or_else(|e| e.into_inner()));
        let log_anchor = self.toolbar(ui, layout.toolbar, frame, progress);
        self.canvas_rect = Some(layout.canvas);
        let key = ViewportKey::new(layout.canvas.size(), ctx.pixels_per_point());
        if let Some(data) = self.pending_scan_result.take() {
            self.submit_scan_result(data, key, &ctx);
        }
        self.handle_resize(key, &ctx);

        if !self.has_map() {
            let body = Rect::from_min_max(layout.toolbar.left_bottom(), ui.max_rect().max);
            self.empty_map(ui, body, progress);
            self.show_log_drawer(ui, log_anchor, layout.toolbar.bottom() + 8.);
            return;
        }
        let response = ui.interact(
            layout.canvas,
            ui.make_persistent_id("disk_map"),
            Sense::click(),
        );
        let hovered = self.map_hit(&response);
        if response.clicked() {
            self.selected = hovered;
            self.view.scroll_to_selection = true;
            if let Some(matches) = &self.view.matches
                && hovered.is_some_and(|id| !matches.contains(&id))
            {
                self.view.reset_search();
            }
        }
        if let Some(scene) = &self.ui_scene {
            self.view
                .ranking
                .get_or_insert_with(|| sidebar::largest(scene, ""));
        }
        let row_hovered = layout
            .sidebar
            .and_then(|rect| self.sidebar(ui, rect, hovered));
        self.map(ui, &response, hovered, row_hovered);
        self.inspector(ui, layout.inspector, hovered.or(row_hovered), progress);
        self.show_log_drawer(ui, log_anchor, layout.toolbar.bottom() + 8.);
    }

    fn shortcuts(&mut self, ctx: &egui::Context) {
        if ctx.input_mut(|i| i.consume_key(Modifiers::NONE, Key::Escape)) {
            if self.show_errors {
                self.show_errors = false;
            } else if self.notice.is_some() {
                self.notice = None;
            } else if !self.view.search.is_empty() {
                self.view.reset_search();
            } else if !ctx.text_edit_focused() {
                self.selected = None;
            }
            ctx.memory_mut(|m| m.surrender_focus(egui::Id::unique("search_tiles")));
        }
        if self.has_map() && ctx.input_mut(|i| i.consume_key(Modifiers::COMMAND, Key::F)) {
            self.view.sidebar_hidden = false;
            self.view.focus_search = true;
            self.show_errors = false;
            return;
        }
        if ctx.text_edit_focused() || self.show_errors {
            return;
        }
        if let Some(id) = self.selected {
            if ctx.input_mut(|i| i.consume_key(Modifiers::COMMAND, Key::Backspace)) {
                self.trash_selected(id);
            } else if ctx.input_mut(|i| {
                i.consume_key(Modifiers::COMMAND, Key::C) || i.events.contains(&egui::Event::Copy)
            }) {
                self.copy_path(ctx);
            } else if !ctx.egui_wants_keyboard_input()
                && ctx.input_mut(|i| i.consume_key(Modifiers::NONE, Key::Enter))
            {
                self.reveal(id);
            }
        }
        if self.can_rescan() && ctx.input_mut(|i| i.consume_key(Modifiers::COMMAND, Key::R)) {
            self.launch_scan(ctx);
        }
    }

    fn can_rescan(&self) -> bool {
        self.job.is_none()
            && self.pending_scan_result.is_none()
            && self.trash_rx.is_none()
            && !self.worker_busy
    }

    fn copy_path(&mut self, ctx: &egui::Context) {
        if let Some(tile) = self.selected_tile() {
            ctx.copy_text(tile.path.to_string_lossy().into_owned());
            self.set_notice(Notice::new("已复制完整路径".into(), NoticeKind::Success));
        }
    }

    fn toolbar(
        &mut self,
        ui: &Ui,
        rect: Rect,
        frame: Option<&eframe::Frame>,
        progress: Option<ScanProgress>,
    ) -> Option<f32> {
        let bar = titlebar::TitleBar::new(ui, frame, rect);
        let p = ui.painter();
        p.rect_filled(rect, 0., PANEL);
        p.hline(rect.x_range(), rect.bottom() - 0.5, Stroke::new(1., LINE));
        let y = rect.center().y;
        let compact = rect.width() < 1000.;
        let has_map = self.has_map();
        let available = rect.width() - bar.controls_width;
        let icon_modes = available < 470.;
        let dense = available < 360.;
        let pad = if dense {
            4.
        } else if compact {
            16.
        } else {
            20.
        };
        let x = rect.left() + bar.controls_width + pad;
        if bar.controls_width > 0. {
            p.vline(
                rect.left() + bar.controls_width,
                y - 10. ..=y + 10.,
                Stroke::new(1., LINE),
            );
        }
        if !dense {
            logo(p, at(x, y, 24., 24.));
        }
        let modes_left = if available >= 770. {
            p.text(
                pos2(x + 36., y),
                Align2::LEFT_CENTER,
                "Visualize Disk",
                strong(16.),
                TEXT,
            );
            x + 184.
        } else if dense {
            x
        } else {
            x + 44.
        };
        // At high UI zoom even the smallest window must fit six actions
        // alongside the native window buttons, including the skipped log.
        let step = ((rect.right() - pad - modes_left - 8.) / 6.).min(40.);
        let button_width = (step - 2.).min(32.);
        let modes_width = if icon_modes {
            2. * step + 8.
        } else if compact {
            196.
        } else {
            216.
        };
        let modes = at(modes_left, y, modes_width, 40.);
        p.rect(modes, 12., BG, Stroke::new(1., LINE), StrokeKind::Inside);
        let slot = (modes_width - 8.) / 2.;
        for (i, mode, icon, label) in [
            (0., LayoutMode::Size, Icon::Blocks, "按大小"),
            (1., LayoutMode::FileCount, Icon::Stack, "按文件数"),
        ] {
            let style = if self.layout_mode == mode {
                Style::Active
            } else {
                Style::Quiet
            };
            let control = Button::new(icon, label, style)
                .compact(icon_modes)
                .show(ui, at(modes.left() + 4. + slot * i, y, slot, 32.))
                .on_hover_text(mode.explanation());
            if control.clicked() {
                self.set_layout_mode(mode);
                self.view.scroll_to_top = true;
            }
        }

        let mut right = rect.right() - pad;
        for (icon, name, hidden) in [
            (Icon::Panel, "侧栏", self.view.sidebar_hidden),
            (Icon::Labels, "图块标签", self.view.labels_hidden),
        ] {
            let label = format!("{}{name}", if hidden { "显示" } else { "隐藏" });
            right -= button_width;
            if Button::new(
                icon,
                &label,
                if !has_map || hidden {
                    Style::Quiet
                } else {
                    Style::Toggled
                },
            )
            .id(name)
            .enabled(has_map)
            .compact(true)
            .show(ui, at(right, y, button_width, 32.))
            .on_hover_text(&label)
            .clicked()
            {
                if matches!(icon, Icon::Panel) {
                    self.view.sidebar_hidden = !hidden;
                    if !hidden {
                        self.view.reset_search();
                    }
                } else {
                    self.view.labels_hidden = !hidden;
                }
                ui.ctx().request_repaint();
            }
            right -= step - button_width;
        }
        if !dense {
            right -= 8.;
            p.vline(right, y - 10. ..=y + 10., Stroke::new(1., LINE));
            right -= 16.;
        }

        let scanning = self.job.is_some();
        let (icon, label) = if scanning {
            (Icon::Stop, "停止扫描")
        } else {
            (Icon::Refresh, "重新扫描")
        };
        let slim = available < 900.;
        let width = if slim { button_width } else { 108. };
        right -= width;
        let enabled = self.job.as_ref().map_or_else(
            || self.can_rescan(),
            |job| !job.cancel.load(Ordering::Relaxed),
        );
        let hint = if scanning {
            if !enabled {
                "正在停止扫描…".to_owned()
            } else if self.is_streaming_scan() {
                "停止扫描并保留当前进度".to_owned()
            } else {
                "停止扫描并保留上次结果".to_owned()
            }
        } else {
            format!(
                "{label}  {}",
                ui.ctx()
                    .format_shortcut(&egui::KeyboardShortcut::new(Modifiers::COMMAND, Key::R))
            )
        };
        let rescan = Button::new(icon, label, Style::Filled)
            .compact(slim)
            .enabled(enabled)
            .show(ui, at(right, y, width, 32.))
            .on_hover_text(hint);
        if rescan.clicked() && enabled {
            if let Some(job) = &self.job {
                job.cancel.store(true, Ordering::Relaxed);
            } else {
                self.launch_scan(ui.ctx());
            }
        }
        right -= if dense { step - button_width } else { 12. };
        let skipped = progress
            .map(|v| v.skipped)
            .or_else(|| self.stats.as_ref().map(|s| s.skipped))
            .unwrap_or(0);
        let anchor = (skipped > 0 || self.show_errors).then(|| {
            let count = number(skipped);
            let label = format!("已跳过 {count} 项");
            let label_width = p
                .layout_no_wrap(label.clone(), FontId::proportional(13.), MUTED)
                .size()
                .x;
            let room = right - modes.right() - 12.;
            let icon_only = dense || label_width + 40. > room;
            let width = if icon_only {
                button_width
            } else {
                (label_width + 40.).max(144.).min(room)
            };
            right -= width;
            if Button::new(
                Icon::List,
                &label,
                if self.show_errors {
                    Style::Toggled
                } else {
                    Style::Quiet
                },
            )
            .id("skipped")
            .compact(icon_only)
            .show(ui, at(right, y, width, 32.))
            .on_hover_text(format!("查看跳过的路径与文件（{count} 项）"))
            .clicked()
            {
                self.show_errors = !self.show_errors;
            }
            right
        });
        let actions = at(right, y, rect.right() - pad - right, 32.);
        bar.handle_input(&[modes, actions]);
        let space = right - modes.right() - 32.;
        let (status, color) = if scanning {
            let text = if !enabled {
                "正在停止"
            } else if self.is_streaming_scan() || self.stats.is_none() {
                "正在扫描"
            } else {
                "重新扫描中"
            };
            (text, ACCENT)
        } else if self.worker_busy && self.partial_scan {
            ("正在绘图", ACCENT)
        } else if self.partial_scan && self.stats.is_some() {
            ("部分扫描结果", WARNING)
        } else if self.stats.is_some() && self.watcher.is_some() {
            ("实时更新", ACCENT)
        } else if self.stats.is_some() {
            ("扫描完成", MUTED)
        } else if self.worker_busy || self.pending_scan_result.is_some() {
            ("正在绘图", ACCENT)
        } else {
            ("扫描已停止", MUTED)
        };
        let fits = |s: &str| {
            p.layout_no_wrap(s.into(), FontId::proportional(13.), MUTED)
                .size()
                .x
                <= space
        };
        if fits(status) {
            let complete = self
                .stats
                .as_ref()
                .filter(|_| !scanning && !self.partial_scan);
            let timed = complete.map(|s| {
                let elapsed = s.elapsed.as_secs_f64();
                if self.watcher.is_some() {
                    format!("{status}  ·  上次扫描 {elapsed:.1} 秒")
                } else {
                    format!("{status}  ·  {elapsed:.1} 秒")
                }
            });
            let text = timed.as_deref().filter(|s| fits(s)).unwrap_or(status);
            let label = p.text(
                pos2(right - 12., y),
                Align2::RIGHT_CENTER,
                text,
                FontId::proportional(13.),
                MUTED,
            );
            if color != MUTED {
                p.circle_filled(pos2(label.left() - 12., y), 3., color);
            }
            if let Some(stats) = complete {
                ui.interact(
                    label.expand(4.),
                    ui.make_persistent_id("elapsed"),
                    Sense::hover(),
                )
                .on_hover_text(format!(
                    "上次扫描用时 {:.1} 秒",
                    stats.elapsed.as_secs_f64()
                ));
            }
        }
        if scanning {
            states::progress_line(ui, rect);
        }
        anchor
    }
}
