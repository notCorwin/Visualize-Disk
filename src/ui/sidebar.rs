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
        let pad = if rect.width() < 300. { 16. } else { 22. };
        let left = rect.left() + pad;
        let right = rect.right() - pad;
        let top = rect.top();
        let dense = rect.height() < 570.;
        let split = top + if dense { 116. } else { 138. };
        let bottom = rect.bottom() - 8.;
        let inset = Rect::from_min_max(pos2(left, top), pos2(right, split));
        self.summary(ui, inset, self.stats.as_ref()?);
        p.hline(left..=right, split, Stroke::new(1., LINE));

        let header_y = split + if dense { 23. } else { 29. };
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
        let search_rect = at(left, header_y + 37., right - left, 34.);
        let submitted = self.search_field(ui, search_rect);

        let scene = self.ui_scene.as_ref()?;
        let stats = self.stats.as_ref()?;
        let total = scene.mode.total(stats);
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
            self.view.scroll_to_top = true;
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
            pos2(rect.left() + 8., search_rect.bottom() + 10.),
            pos2(rect.right() - 8., bottom),
        );
        if rows.is_empty() {
            if filtered {
                p.text(
                    list.center_top() + vec2(0., 40.),
                    Align2::CENTER_CENTER,
                    "没有匹配的图块",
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
                self.view.scroll_to_selection = true;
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
        if std::mem::take(&mut self.view.scroll_to_top) {
            scroll = scroll.vertical_scroll_offset(0.);
        }
        let row_height = if dense { 48. } else { 54. };
        let mut row_hovered = None;
        scroll.show_rows(&mut list_ui, row_height, rows.len(), |ui, range| {
            if std::mem::take(&mut self.view.scroll_to_selection)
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
                if selected || hot || hovered == Some(id) {
                    p.rect(
                        rect,
                        8.,
                        if selected {
                            tile.color.gamma_multiply(0.15)
                        } else {
                            RAISED
                        },
                        if r.has_focus() {
                            Stroke::new(1., ACCENT)
                        } else {
                            Stroke::NONE
                        },
                        StrokeKind::Inside,
                    );
                }
                let y = rect.center().y;
                let left = rect.left() + pad - 8.;
                let right = rect.right() - pad + 8.;
                let x = left + 29.;
                tile.icon().draw(p, pos2(left + 9., y), 20., tile.color);
                let value = match scene.mode {
                    LayoutMode::Size => bytes(tile.size),
                    LayoutMode::FileCount => number(tile.file_count as u64),
                };
                let size = p.text(
                    pos2(right, y - 9.5),
                    Align2::RIGHT_CENTER,
                    value,
                    strong(13.),
                    TEXT,
                );
                let share = p.text(
                    pos2(right, y + 10.),
                    Align2::RIGHT_CENTER,
                    percent(tile.weight(scene.mode), total),
                    FontId::proportional(12.),
                    MUTED,
                );
                line(
                    p,
                    at(x, y - 9.5, size.left() - x - 10., 21.),
                    &tile.name(),
                    strong(14.),
                    TEXT,
                );
                let parent = tile.path.parent().unwrap_or(&tile.path);
                line(
                    p,
                    at(x, y + 10., share.left() - x - 10., 19.),
                    &compact_path(parent),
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
        let edge = if focus { ACCENT } else { LINE };
        p.rect(rect, 8., BG, Stroke::new(1., edge), StrokeKind::Inside);
        p.rect_filled(rect.shrink(1.), 7., BG);
        Icon::Search.draw(&p, rect.left_center() + vec2(17., 0.), 16., MUTED);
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
                    left: 31,
                    right: 34,
                    top: 0,
                    bottom: 0,
                }))
                .min_size(rect.size())
                .desired_width(rect.width())
                .font(FontId::proportional(13.))
                .hint_text(RichText::new("搜索图块名称或路径").color(SUBTLE).size(13.)),
        );
        if response.changed() {
            self.selected = None;
            self.view.matches = None;
            self.view.scroll_to_top = true;
        }
        if !self.view.search.is_empty() {
            if Button::new(Icon::Close, "清空搜索", Style::Quiet)
                .compact(true)
                .show(ui, at(rect.right() - 30., rect.center().y, 26., 26.))
                .on_hover_text("清空搜索")
                .clicked()
            {
                self.view.reset_search();
                response.request_focus();
            }
        } else if !focus {
            let shortcut = if cfg!(target_os = "macos") {
                "⌘F"
            } else {
                "Ctrl F"
            };
            p.text(
                rect.right_center() - vec2(10., 0.),
                Align2::RIGHT_CENTER,
                shortcut,
                FontId::proportional(11.5),
                SUBTLE,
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
            ("文件总大小", "按文件逻辑大小合计，可能与实际磁盘占用不同。")
        } else {
            ("图中文件数", mode.explanation())
        };
        let heading = p.text(
            pos2(x, y - 36.),
            Align2::LEFT_CENTER,
            label,
            FontId::proportional(13.),
            MUTED,
        );
        Icon::Info.draw(&p, heading.right_center() + vec2(13., 0.), 14., SUBTLE);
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
        let radius = if rect.width() >= 260. { 41. } else { 35. };
        let center = pos2(rect.right() - radius - 2., y);
        let width = center.x - radius - x - 10.;
        let mut font_size = 35.;
        let unit_width = if unit.is_empty() { 0. } else { 36. };
        while font_size > 16.
            && p.layout_no_wrap(amount.into(), strong(font_size), TEXT)
                .size()
                .x
                + unit_width
                > width
        {
            font_size -= 1.;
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
                strong(16.),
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
            at(x, y + 35., width, 22.),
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
        let stroke = if radius > 40. { 8. } else { 7. };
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
            strong(if radius > 40. { 15. } else { 13. }),
            TEXT,
        );
        p.text(
            center + vec2(0., 10.),
            Align2::CENTER_CENTER,
            format!("前 {count} 项"),
            FontId::proportional(11.),
            MUTED,
        );
        ui.interact(
            Rect::from_center_size(center, Vec2::splat(radius * 2.)),
            ui.make_persistent_id("share"),
            Sense::hover(),
        )
        .on_hover_text(format!(
            "排行前 {count} 项合计占{label}的 {share}，灰色部分为其余项目。"
        ));
    }
}

fn compact_path(path: &Path) -> Cow<'_, str> {
    let Some((name, parent)) = path.file_name().zip(path.parent()) else {
        return path.to_string_lossy();
    };
    let Some(grandparent) = parent.file_name() else {
        return path.to_string_lossy();
    };
    let separator = std::path::MAIN_SEPARATOR;
    format!(
        "…{separator}{}{separator}{}",
        grandparent.to_string_lossy(),
        name.to_string_lossy()
    )
    .into()
}
