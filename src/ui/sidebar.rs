use super::*;
use std::{
    cmp::Reverse,
    collections::BinaryHeap,
    f32::consts::{FRAC_PI_2, TAU},
};

const LIST_LIMIT: usize = 100;
const RING_ITEMS: usize = 5;

/// Keep only the leaders. Never sort or clone every path in a large scene,
/// and never repeat the work just because the pointer moved.
pub(super) fn largest(scene: &UiScene, query: &str) -> Vec<NodeId> {
    let mut leaders = BinaryHeap::with_capacity(LIST_LIMIT + 1);
    let query = query.trim().to_lowercase();
    let ascii = query.is_ascii();
    let mut scratch = String::new();
    for tile in scene.tiles.values() {
        let key = (Reverse(tile.weight(scene.mode)), tile.id);
        if leaders.len() == LIST_LIMIT && Some(&key) >= leaders.peek() {
            continue;
        }
        if !query.is_empty() {
            let path = tile.path.to_string_lossy();
            let matches = if ascii {
                scratch.clear();
                scratch.push_str(&path);
                scratch.make_ascii_lowercase();
                scratch.contains(&query)
            } else {
                path.to_lowercase().contains(&query)
            };
            if !matches {
                continue;
            }
        }
        leaders.push(key);
        if leaders.len() > LIST_LIMIT {
            leaders.pop();
        }
    }
    leaders
        .into_sorted_vec()
        .into_iter()
        .map(|(_, id)| id)
        .collect()
}

impl App {
    pub(super) fn sidebar(
        &mut self,
        ui: &mut Ui,
        rect: Rect,
        hovered: Option<NodeId>,
    ) -> Option<NodeId> {
        let p = ui.painter_at(rect);
        p.rect_filled(rect, 0., PANEL);
        p.vline(rect.left() + 0.5, rect.y_range(), Stroke::new(1., LINE));
        let pad = if rect.width() < 300. { 16. } else { 20. };
        let left = rect.left() + pad;
        let right = rect.right() - pad;
        let top = rect.top();
        let dense = rect.height() < 570.;
        let split = top + if dense { 112. } else { 128. };
        let bottom = rect.bottom() - 8.;
        let inset = Rect::from_min_max(pos2(left, top), pos2(right, split));
        self.summary(ui, inset, self.stats()?);
        p.hline(left..=right, split, Stroke::new(1., LINE));

        let header_y = split + if dense { 24. } else { 28. };
        let title = match self.displayed_mode() {
            LayoutMode::Size => "占用排行",
            LayoutMode::FileCount => "文件数排行",
        };
        p.text(
            pos2(left, header_y),
            Align2::LEFT_CENTER,
            title,
            strong(16.),
            TEXT,
        );
        let search_rect = at(left, header_y + 36., right - left, 36.);
        let submitted = self.search_field(ui, search_rect);

        let scene = self.ui_scene.as_ref()?;
        let total = scene.mode.total(&scene.stats);
        let filtered = !self.view.search.trim().is_empty();
        let rows = if filtered {
            self.view
                .matches
                .get_or_insert_with(|| largest(scene, &self.view.search))
        } else {
            self.view.ranking.as_ref()?
        };
        if submitted {
            self.selected = rows.first().copied();
            self.view.scroll = ScrollTarget::Top;
        } else if filtered && self.selected.is_some_and(|id| !rows.contains(&id)) {
            self.selected = None;
        }
        let mut caption = if rows.len() == LIST_LIMIT {
            format!("前 {LIST_LIMIT} 项")
        } else {
            format!("{} 项", rows.len())
        };
        if filtered {
            caption.insert_str(0, "匹配 ");
        }
        p.text(
            pos2(right, header_y),
            Align2::RIGHT_CENTER,
            caption,
            FontId::proportional(12.),
            MUTED,
        );
        let list = Rect::from_min_max(
            pos2(rect.left() + 8., search_rect.bottom() + 8.),
            pos2(rect.right() - 8., bottom),
        );
        if rows.is_empty() {
            if filtered {
                p.text(
                    list.center_top() + vec2(0., 40.),
                    Align2::CENTER_CENTER,
                    "未找到匹配项",
                    FontId::proportional(14.),
                    MUTED,
                );
            }
            return None;
        }
        if !self.show_errors && !ui.ctx().egui_wants_keyboard_input() {
            let direction = ui.input_mut(|i| {
                if i.consume_key(Modifiers::NONE, Key::ArrowDown) {
                    Some(1)
                } else if i.consume_key(Modifiers::NONE, Key::ArrowUp) {
                    Some(-1)
                } else {
                    None
                }
            });
            if let Some(direction) = direction {
                let index = rows
                    .iter()
                    .position(|&id| self.selected == Some(id))
                    .map_or(0, |i| {
                        i.saturating_add_signed(direction).min(rows.len() - 1)
                    });
                self.selected = Some(rows[index]);
                self.view.scroll = ScrollTarget::Selection;
            }
        }

        let mut list_ui = ui.new_child(
            egui::UiBuilder::new()
                .id_salt("ranked_tiles")
                .max_rect(list),
        );
        list_ui.set_clip_rect(list.intersect(ui.clip_rect()));
        list_ui.spacing_mut().item_spacing.y = 2.;
        let mut scroll = egui::ScrollArea::vertical().auto_shrink([false, false]);
        let target = std::mem::take(&mut self.view.scroll);
        if matches!(target, ScrollTarget::Top) {
            scroll = scroll.vertical_scroll_offset(0.);
        }
        let row_height = if dense { 48. } else { 52. };
        let mut row_hovered = None;
        scroll.show_rows(&mut list_ui, row_height, rows.len(), |ui, range| {
            if matches!(target, ScrollTarget::Selection)
                && let Some(index) = rows.iter().position(|&id| Some(id) == self.selected)
            {
                let dy = (index as f32 - range.start as f32)
                    * (row_height + ui.spacing().item_spacing.y);
                let target = Rect::from_min_size(
                    ui.max_rect().min + vec2(0., dy),
                    vec2(ui.available_width(), row_height),
                );
                ui.scroll_to_rect(target, None);
            }
            for &id in &rows[range] {
                let tile = &scene.tiles[&id];
                let rect = ui.allocate_space(vec2(ui.available_width(), row_height)).1;
                let r = ui
                    .interact(rect, ui.make_persistent_id(id), Sense::click())
                    .on_hover_cursor(egui::CursorIcon::PointingHand);
                r.widget_info(|| {
                    egui::WidgetInfo::selected(
                        egui::Role::Button,
                        true,
                        self.selected == Some(id),
                        format!("{}  {}", tile.name(), tile.metric(scene.mode)),
                    )
                });
                if r.clicked() {
                    self.selected = Some(id);
                }
                let selected = self.selected == Some(id);
                let hot = r.hovered() || r.has_focus();
                if hot {
                    row_hovered = Some(id);
                }
                let p = ui.painter();
                let hover = ui
                    .ctx()
                    .animate_bool_responsive(r.id.with("hover"), hot || hovered == Some(id));
                if selected || hover > 0. {
                    p.rect(
                        rect,
                        8.,
                        if selected {
                            HOVER
                        } else {
                            RAISED.gamma_multiply(hover)
                        },
                        if r.has_focus() {
                            Stroke::new(1., ACCENT)
                        } else if selected {
                            Stroke::new(1., Color32::from_white_alpha(24))
                        } else {
                            Stroke::NONE
                        },
                        StrokeKind::Inside,
                    );
                }
                let y = rect.center().y;
                let left = rect.left() + pad - 8.;
                let right = rect.right() - pad + 8.;
                let x = left + 28.;
                tile.icon().draw(p, pos2(left + 8., y), 16., tile.color);
                let value = match scene.mode {
                    LayoutMode::Size => bytes(tile.size),
                    LayoutMode::FileCount => number(tile.file_count as u64),
                };
                let size = p.text(
                    pos2(right, y - 10.),
                    Align2::RIGHT_CENTER,
                    value,
                    FontId::monospace(14.),
                    TEXT,
                );
                let share = p.text(
                    pos2(right, y + 10.),
                    Align2::RIGHT_CENTER,
                    percent(tile.weight(scene.mode), total),
                    FontId::monospace(13.),
                    MUTED,
                );
                file_line(
                    p,
                    at(x, y - 10., size.left() - x - 8., 20.),
                    &tile.name(),
                    FontId::proportional(14.),
                    TEXT,
                );
                let parent = tile.path.parent().unwrap_or(&tile.path);
                file_line(
                    p,
                    at(x, y + 10., share.left() - x - 8., 20.),
                    &parent.to_string_lossy(),
                    FontId::proportional(12.),
                    SUBTLE,
                );
                r.on_hover_ui(|ui| {
                    ui.set_max_width(360.);
                    map::wrapped_text(ui, tile.path.to_string_lossy().into_owned(), 13., TEXT);
                });
            }
        });
        row_hovered
    }

    fn search_field(&mut self, ui: &mut Ui, rect: Rect) -> bool {
        let id = egui::Id::unique("search_tiles");
        if std::mem::take(&mut self.view.focus_search) {
            ui.memory_mut(|m| m.request_focus(id));
            if let Some(mut state) = egui::TextEdit::load_state(ui.ctx(), id) {
                state
                    .cursor
                    .set_char_range(Some(egui::text::CCursorRange::select_all_str(
                        &self.view.search,
                    )));
                state.store(ui.ctx(), id);
            }
        }
        let focus = ui.memory(|m| m.has_focus(id));
        let p = ui.painter_at(rect);
        let edge = if focus {
            Stroke::new(1.5, ACCENT)
        } else {
            Stroke::new(1., LINE)
        };
        p.rect(rect, 8., BG, edge, StrokeKind::Inside);
        Icon::Search.draw(&p, rect.left_center() + vec2(16., 0.), 16., MUTED);
        let mut edit_ui = ui.new_child(
            egui::UiBuilder::new()
                .id_salt("filter")
                .max_rect(rect)
                .layout(egui::Layout::left_to_right(egui::Align::Center)),
        );
        let response = edit_ui.add(
            egui::TextEdit::singleline(&mut self.view.search)
                .id(id)
                .align(Align2::LEFT_CENTER)
                .frame(egui::Frame::NONE.inner_margin(egui::Margin {
                    left: 32,
                    right: 40,
                    top: 0,
                    bottom: 0,
                }))
                .min_size(rect.size())
                .desired_width(rect.width())
                .font(FontId::proportional(13.))
                .hint_text(RichText::new("搜索名称或路径").color(SUBTLE).size(13.)),
        );
        if response.changed() {
            self.selected = None;
            self.view.matches = None;
            self.view.scroll = ScrollTarget::Top;
        }
        if !self.view.search.is_empty() {
            if Button::new(Icon::Close, "清空搜索", Style::Quiet)
                .compact(true)
                .show(ui, at(rect.right() - 32., rect.center().y, 28., 28.))
                .on_hover_text("清空搜索")
                .clicked()
            {
                self.view.reset_search();
                response.request_focus();
            }
        } else if !focus {
            let (shortcut, width) = if cfg!(target_os = "macos") {
                ("⌘F", 32.)
            } else {
                ("Ctrl F", 44.)
            };
            let cap = at(rect.right() - width - 8., rect.center().y, width, 20.);
            p.rect(cap, 4., RAISED, Stroke::new(1., LINE), StrokeKind::Inside);
            p.text(
                cap.center(),
                Align2::CENTER_CENTER,
                shortcut,
                FontId::proportional(12.),
                MUTED,
            );
        }
        response.lost_focus() && ui.input(|i| i.key_pressed(Key::Enter))
    }

    fn summary(&self, ui: &Ui, rect: Rect, stats: &SceneStats) {
        let p = ui.painter_at(rect);
        let mode = self.displayed_mode();
        let x = rect.left();
        let y = rect.center().y;
        let main = mode == LayoutMode::Size;
        let (label, detail) = if main {
            ("文件总大小", "按文件逻辑大小合计，可能与实际磁盘占用不同")
        } else {
            ("图中文件数", mode.explanation())
        };
        let heading = p.text(
            pos2(x, y - 32.),
            Align2::LEFT_CENTER,
            label,
            FontId::proportional(13.),
            MUTED,
        );
        Icon::Info.draw(&p, heading.right_center() + vec2(12., 0.), 16., SUBTLE);
        ui.interact(
            heading.expand2(vec2(22., 5.)),
            ui.make_persistent_id("summary_hint"),
            Sense::hover(),
        )
        .on_hover_text(detail);

        let total = mode.total(stats);
        let files = stats.total_files as u64;
        let value = if main { bytes(total) } else { number(total) };
        let (amount, unit) = value.split_once(' ').unwrap_or((&value, ""));
        let radius = if rect.width() >= 260. { 40. } else { 36. };
        let center = pos2(rect.right() - radius, y);
        let width = center.x - radius - x - 12.;
        let mut font_size = 32.;
        let unit_width = if unit.is_empty() { 0. } else { 36. };
        while font_size > 16.
            && p.layout_no_wrap(amount.into(), strong(font_size), TEXT)
                .size()
                .x
                + unit_width
                > width
        {
            font_size -= 2.;
        }
        let figure = p.text(
            pos2(x, y),
            Align2::LEFT_CENTER,
            amount,
            strong(font_size),
            TEXT,
        );
        if !unit.is_empty() {
            p.text(
                figure.right_center() + vec2(6., font_size * 0.14),
                Align2::LEFT_CENTER,
                unit,
                FontId::proportional(16.),
                MUTED,
            );
        }
        let subtitle = if main {
            format!("{} 个文件", number(files))
        } else {
            "仅统计无子目录的文件夹".into()
        };
        line(
            &p,
            at(x, y + 32., width, 20.),
            &subtitle,
            FontId::proportional(13.),
            MUTED,
        );
        let Some(scene) = &self.ui_scene else {
            return;
        };
        let Some(leaders) = &self.view.ranking else {
            return;
        };
        if leaders.is_empty() || total == 0 {
            return;
        }
        let count = leaders.len().min(RING_ITEMS);
        let mut end = 0_u64;
        let stroke = 6.;
        p.circle_stroke(center, radius - stroke / 2., Stroke::new(stroke, LINE));
        for id in leaders.iter().take(count) {
            let tile = &scene.tiles[id];
            let start = end;
            end = end.saturating_add(tile.weight(mode)).min(total);
            let arc = |weight: u64| weight as f32 / total as f32 * TAU - FRAC_PI_2;
            let a = arc(start);
            let b = arc(end);
            let gap = 0.035_f32.min((b - a) / 4.);
            if b - a < 0.004 {
                continue;
            }
            let n = ((b - a) * radius / 2.).ceil() as usize;
            let points = (0..=n)
                .map(|i| {
                    center
                        + Vec2::angled(a + gap + (b - a - 2. * gap) * i as f32 / n as f32)
                            * (radius - stroke / 2.)
                })
                .collect();
            p.add(egui::Shape::line(points, Stroke::new(stroke, tile.color)));
        }
        let share = percent(end, total);
        p.text(
            center - vec2(0., 8.),
            Align2::CENTER_CENTER,
            &share,
            FontId::monospace(14.),
            TEXT,
        );
        p.text(
            center + vec2(0., 10.),
            Align2::CENTER_CENTER,
            format!("前 {count} 项"),
            FontId::proportional(12.),
            MUTED,
        );
        ui.interact(
            Rect::from_center_size(center, Vec2::splat(radius * 2.)),
            ui.make_persistent_id("share"),
            Sense::hover(),
        )
        .on_hover_text(format!(
            "前 {count} 项占{label}的 {share}，灰色表示其余项目"
        ));
    }
}
