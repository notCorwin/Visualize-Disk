use super::*;
use egui::{Painter, Response, epaint::RectShape};

pub(super) fn screen_rect(r: crate::treemap::Rect, scene: &UiScene, canvas: Rect) -> Rect {
    let scale = canvas.size() / vec2(scene.bounds.w, scene.bounds.h);
    Rect::from_min_size(
        canvas.min + vec2(r.x - scene.bounds.x, r.y - scene.bounds.y) * scale,
        vec2(r.w, r.h) * scale,
    )
}

fn uv(rect: Rect, canvas: Rect) -> Rect {
    let normalized = |p: Pos2| ((p - canvas.min) / canvas.size()).to_pos2();
    Rect::from_min_max(normalized(rect.min), normalized(rect.max))
}

fn tile_radius(r: Rect) -> f32 {
    (r.width().min(r.height()) * 0.09).min(7.)
}

fn has_label(rect: Rect) -> bool {
    rect.width() >= 66. && rect.height() >= 34.
}

fn label(p: &Painter, rect: Rect, tile: &TileInfo, mode: LayoutMode) {
    if !has_label(rect) {
        return;
    }
    let roomy = rect.width() >= 160. && rect.height() >= 100.;
    let narrow = rect.width() < 94.;
    let pad = if roomy {
        16.
    } else if narrow {
        8.
    } else {
        12.
    };
    let text = rect.shrink(pad);
    let double = rect.height() >= 56.;
    let y = if double {
        text.top() + 8.
    } else {
        rect.center().y
    };
    let font = strong(if roomy {
        14.
    } else if narrow {
        12.
    } else {
        13.
    });
    let name = tile.name();
    let has_icon = rect.width() >= 120.
        && (roomy
            || p.layout_no_wrap(name.to_string(), font.clone(), INK)
                .size()
                .x
                + 24.
                <= text.width());
    let offset = if has_icon { 24. } else { 0. };
    if has_icon {
        tile.icon()
            .draw(p, pos2(text.left() + 8., y), 16., INK.gamma_multiply(0.85));
    }
    file_line(
        p,
        at(text.left() + offset, y, text.width() - offset, 20.),
        &name,
        font,
        INK,
    );
    if double {
        let font = if roomy {
            strong(20.)
        } else {
            FontId::proportional(12.)
        };
        let metric_y = y + if roomy { 28. } else { 20. };
        let metric = tile.metric(mode);
        let width = p.layout_no_wrap(metric.clone(), font.clone(), INK).size().x;
        let metric = if width <= text.width() {
            metric
        } else if mode == LayoutMode::FileCount {
            number(tile.file_count as u64)
        } else {
            metric.replace(' ', "")
        };
        // Never truncate a number into a different-looking value.
        if p.layout_no_wrap(metric.clone(), font.clone(), INK).size().x <= text.width() {
            line(
                p,
                at(
                    text.left(),
                    metric_y,
                    text.width(),
                    if roomy { 28. } else { 20. },
                ),
                &metric,
                font,
                INK,
            );
        }
    }
}

/// Regions from different branches may have the same preferred color. Keep
/// adjacent groups distinct without changing the underlying file colors.
fn region_color(rect: Rect, preferred: u8, previous: &[(Rect, Color32)]) -> Color32 {
    let palette = crate::PALETTE;
    (0..palette.len())
        .map(|i| palette[(i + preferred as usize) % palette.len()])
        .find(|&color| {
            !previous
                .iter()
                .any(|&(other, used)| used == color && rect.expand(2.).intersects(other))
        })
        .unwrap_or(palette[preferred as usize])
}

/// Label dense directories without covering readable individual tiles.
/// The caption gets out of the way of the pointer.
fn region_labels(
    p: &Painter,
    scene: &UiScene,
    canvas: Rect,
    large: &[(&TileInfo, Rect)],
    pointer: Option<Pos2>,
    active: Option<NodeId>,
) {
    let mut labeled = Vec::<(Rect, Color32)>::new();
    let active = active
        .and_then(|id| scene.tiles.get(&id))
        .map(|t| screen_rect(t.rect, scene, canvas).center());
    for region in &scene.regions {
        let r = screen_rect(region.rect, scene, canvas);
        if r.width() < 100.
            || r.height() < 72.
            || labeled.iter().any(|(outer, _)| outer.contains(r.center()))
        {
            continue;
        }
        let readable = large
            .iter()
            .filter(|(_, tile)| has_label(*tile) && r.contains(tile.center()));
        if readable.clone().map(|(_, tile)| tile.area()).sum::<f32>() > r.area() * 0.35 {
            continue;
        }
        let measure = |text: &str, font| p.layout_no_wrap(text.into(), font, TEXT).size().x;
        let available = r.width() - 16.;
        let name_font = strong(13.);
        let value_font = FontId::proportional(12.);
        let mut value = match scene.mode {
            LayoutMode::Size => bytes(region.weight),
            LayoutMode::FileCount => format!("{} 个文件", number(region.weight)),
        };
        if scene.mode == LayoutMode::FileCount
            && measure(&value, value_font.clone()) + 24. > available
        {
            value = number(region.weight);
        }
        let value_width = measure(&value, value_font.clone());
        if value_width + 24. > available {
            continue;
        }
        let full = region.label.to_string_lossy();
        let name = if measure(&full, name_font.clone()) + 24. <= available {
            full
        } else {
            region
                .label
                .file_name()
                .unwrap_or_default()
                .to_string_lossy()
        };
        let label_width = measure(&name, name_font.clone());
        // A one-line caption leaves more small tiles exposed. Only stack the
        // label and value when there isn't room to read both at full size.
        let inline = label_width + value_width + 36. <= available;
        let content = if inline {
            label_width + 12. + value_width
        } else {
            label_width.max(value_width)
        };
        let icon = content + 48. <= available;
        let leading = if icon { 36. } else { 12. };
        let width = (content + leading + 12.).min(available);
        let badge = Rect::from_center_size(r.center(), vec2(width, if inline { 32. } else { 48. }));
        if readable
            .into_iter()
            .any(|(_, tile)| tile.intersects(badge.expand(4.)))
        {
            continue;
        }
        let color = region_color(r, region.hue, &labeled);
        labeled.push((r, color));
        let obscured = pointer.is_some_and(|pos| badge.expand(16.).contains(pos))
            || active.is_some_and(|pos| badge.expand(8.).contains(pos));
        let fade = p
            .ctx()
            .animate_bool_responsive(egui::Id::unique(("context", region.id)), !obscured);
        let inspecting =
            pointer.is_some_and(|pos| r.contains(pos)) || active.is_some_and(|pos| r.contains(pos));
        let inspected = p
            .ctx()
            .animate_bool_responsive(egui::Id::unique(("inspect", region.id)), inspecting);
        p.rect(
            r.shrink(1.),
            6.,
            color.gamma_multiply(0.56 - 0.44 * inspected),
            Stroke::new(2., BG),
            StrokeKind::Inside,
        );
        if fade < 0.01 {
            continue;
        }
        let mut tag = p.clone();
        tag.set_opacity(fade);
        tag.rect(
            badge,
            8.,
            BG.gamma_multiply(0.94),
            Stroke::new(1., Color32::from_white_alpha(24)),
            StrokeKind::Inside,
        );
        if icon {
            Icon::Stack.draw(&tag, badge.left_center() + vec2(20., 0.), 16., color);
        }
        let x = badge.left() + leading;
        let y = badge.center().y;
        let offset = if inline { 0. } else { 8. };
        let text_width = if inline {
            label_width
        } else {
            width - leading - 12.
        };
        line(
            &tag,
            at(x, y - offset, text_width, 20.),
            &name,
            name_font,
            TEXT,
        );
        let value_x = if inline { x + label_width + 12. } else { x };
        tag.text(
            pos2(value_x, y + offset),
            Align2::LEFT_CENTER,
            value,
            value_font,
            MUTED,
        );
    }
}

fn highlight(p: &Painter, rect: Rect, selected: bool) {
    // For very small targets, a ring remains visible from across the map.
    if rect.width().min(rect.height()) < 9. {
        p.circle_stroke(rect.center(), 8., Stroke::new(4., BG));
        p.circle_stroke(rect.center(), 8., Stroke::new(2., Color32::WHITE));
        return;
    }
    let width = if selected { 2.5 } else { 1.5 };
    let inner = rect.shrink(1.);
    p.rect_stroke(
        inner,
        tile_radius(rect),
        Stroke::new(width + 1.5, INK.gamma_multiply(0.7)),
        StrokeKind::Inside,
    );
    p.rect(
        inner,
        tile_radius(rect),
        Color32::from_white_alpha(if selected { 14 } else { 24 }),
        Stroke::new(width, Color32::WHITE),
        StrokeKind::Inside,
    );
}

impl App {
    pub(super) fn map_hit(&self, response: &Response) -> Option<NodeId> {
        let scene = self.ui_scene.as_ref()?;
        let pos = tooltip_pointer(response)?;
        let rel = (pos - response.rect.min) / response.rect.size();
        let id = NodeId(scene.owners.hit_test(
            scene.bounds.x + rel.x * scene.bounds.w,
            scene.bounds.y + rel.y * scene.bounds.h,
        )?);
        scene.tiles.contains_key(&id).then_some(id)
    }

    pub(super) fn map(
        &mut self,
        ui: &Ui,
        response: &Response,
        hovered: Option<NodeId>,
        row_hovered: Option<NodeId>,
    ) {
        let canvas = response.rect;
        let p = ui.painter_at(canvas);
        let Some(scene) = self.ui_scene.as_ref() else {
            return;
        };
        let texture = scene.texture.id();
        let draw = |rect: Rect, radius: f32, tint| {
            p.add(RectShape::filled(rect, radius, tint).with_texture(texture, uv(rect, canvas)));
        };
        draw(canvas, 8., Color32::WHITE);
        let leaders = self.view.ranking.as_deref().unwrap_or_default();
        // Only the large tiles need a gap and rounded corners. Use the original
        // texture coordinates so rendering and the ownership grid stay aligned.
        let large: Vec<_> = leaders
            .iter()
            .filter_map(|id| {
                let tile = scene.tiles.get(id)?;
                let r = screen_rect(tile.rect, scene, canvas);
                (r.width().min(r.height()) >= 22.).then_some((tile, r))
            })
            .collect();
        for &(_, r) in &large {
            p.rect_filled(r, 0., BG);
        }
        for &(_, r) in &large {
            if !has_label(r) {
                draw(r.shrink(1.5), tile_radius(r), Color32::WHITE);
            }
        }
        if !self.view.labels_hidden && (self.view.matches.is_none() || self.view.sidebar_hidden) {
            region_labels(
                &p,
                scene,
                canvas,
                &large,
                response.hover_pos(),
                row_hovered.or(self.selected),
            );
        }
        for &(_, r) in &large {
            if has_label(r) {
                draw(r.shrink(1.5), tile_radius(r), Color32::WHITE);
            }
        }
        if !self.view.labels_hidden {
            for &(tile, r) in &large {
                label(&p, r, tile, scene.mode);
            }
        }

        if !self.view.sidebar_hidden
            && let Some(matches) = &self.view.matches
        {
            p.rect_filled(canvas, 8., Color32::from_black_alpha(156));
            for id in matches {
                let tile = &scene.tiles[id];
                let r = screen_rect(tile.rect, scene, canvas);
                if r.width().min(r.height()) < 6. {
                    p.circle_filled(r.center(), 2.5, tile.color);
                } else {
                    draw(r.shrink(1.), tile_radius(r), Color32::WHITE);
                    if !self.view.labels_hidden {
                        label(&p, r, tile, scene.mode);
                    }
                }
            }
        }
        let hot = hovered.or(row_hovered);
        for (id, selected) in [
            (hot.filter(|id| Some(*id) != self.selected), false),
            (self.selected, true),
        ] {
            if let Some(tile) = id.and_then(|id| scene.tiles.get(&id)) {
                highlight(&p, screen_rect(tile.rect, scene, canvas), selected);
            }
        }
        if let Some(tile) = hovered.and_then(|id| scene.tiles.get(&id)) {
            response.ctx.set_cursor_icon(egui::CursorIcon::PointingHand);
            show_tile_tooltip(response, tile, scene.mode, None);
        }
    }

    pub(super) fn inspector(
        &mut self,
        ui: &Ui,
        rect: Rect,
        hovered: Option<NodeId>,
        progress: Option<ScanProgress>,
    ) {
        let p = ui.painter_at(rect);
        let x = rect.left();
        let y = rect.center().y;
        let mode = self.displayed_mode();
        let selected = self.selected_tile();
        let tile = selected.or_else(|| self.ui_scene.as_ref()?.tiles.get(&hovered?));
        let icon_bg = at(x, y, 40., 40.);
        let Some(tile) = tile else {
            let start = x + 52.;
            let (icon, heading, caption) = if let Some(progress) = progress {
                let live = if self.is_streaming_scan() {
                    "正在扫描系统盘"
                } else {
                    "重新扫描中，当前显示上次结果"
                };
                (
                    Icon::Refresh,
                    live,
                    format!(
                        "已读取 {} 个文件  ·  {}",
                        number(progress.files),
                        bytes(progress.bytes)
                    ),
                )
            } else if let Some(stats) = &self.stats {
                let root = stats.root.to_string_lossy();
                let count = number(stats.displayed_files(mode) as u64);
                let info = if mode == LayoutMode::Size {
                    format!(
                        "{root}   ·   {count} 个文件   ·   {}",
                        bytes(stats.total_bytes)
                    )
                } else {
                    format!("{root}   ·   图中共 {count} 个文件")
                };
                if self.partial_scan {
                    (Icon::Warning, "部分扫描结果", info)
                } else {
                    (Icon::Disk, "系统磁盘", info)
                }
            } else {
                return;
            };
            p.rect_filled(icon_bg, 10., RAISED);
            icon.draw(
                &p,
                icon_bg.center(),
                18.,
                if self.partial_scan && progress.is_none() {
                    WARNING
                } else {
                    MUTED
                },
            );
            line(
                &p,
                at(start, y - 10., rect.right() - start, 20.),
                heading,
                strong(14.),
                TEXT,
            );
            line(
                &p,
                at(start, y + 10., rect.width() - 60., 20.),
                &caption,
                FontId::proportional(13.),
                MUTED,
            );
            if rect.width() > 600. && progress.is_none() {
                p.text(
                    pos2(rect.right(), y),
                    Align2::RIGHT_CENTER,
                    "点选图块查看详情",
                    FontId::proportional(13.),
                    SUBTLE,
                );
            }
            return;
        };
        // At high zoom the four actions still need separate hit targets.
        let narrow = rect.width() < 376.;
        let start = if narrow {
            x
        } else {
            p.rect_filled(icon_bg, 10., RAISED);
            tile.icon().draw(&p, icon_bg.center(), 18., tile.color);
            x + 52.
        };
        let mut right = rect.right();
        let mut clear = false;
        let mut reveal = false;
        let mut trash = false;
        let mut copy = false;
        if selected.is_some() {
            let compact = rect.width() < 760.;
            let gap = if narrow { 4. } else { 8. };
            let side = ((rect.width() - 52.) / 4. - gap).clamp(20., 32.);
            let can_trash = tile.trash_allowed();
            let deleting = self.trash_rx.is_some() || self.is_streaming_scan() || self.partial_scan;
            let trash_label = format!("移到{}", platform::TRASH_NAME);
            let mut button = |width, icon, label: &str, style, enabled, hint: &str| {
                right -= width;
                let response = Button::new(icon, label, style)
                    .compact(width < 50.)
                    .enabled(enabled)
                    .show(ui, at(right, y, width, 32.))
                    .on_hover_text(hint);
                right -= gap;
                enabled && response.clicked()
            };
            clear = button(
                side,
                Icon::Close,
                "取消选择",
                Style::Quiet,
                true,
                "取消选择  Esc",
            );
            if can_trash {
                let shortcut = ui.ctx().format_shortcut(&egui::KeyboardShortcut::new(
                    Modifiers::COMMAND,
                    Key::Backspace,
                ));
                let action = format!("{trash_label}  {shortcut}");
                let hint = if self.is_streaming_scan() {
                    "首次扫描完成后可移动此项"
                } else if self.partial_scan {
                    "请先重新扫描，确认项目完整"
                } else {
                    &action
                };
                trash = button(
                    if compact { side } else { 116. },
                    Icon::Trash,
                    &trash_label,
                    Style::Danger,
                    !deleting,
                    hint,
                );
            } else {
                button(
                    side,
                    Icon::Lock,
                    "受保护的项目",
                    Style::Quiet,
                    false,
                    &format!("此项受保护，不能移到{}", platform::TRASH_NAME),
                );
            }
            reveal = button(
                if compact { side } else { 148. },
                Icon::Open,
                platform::REVEAL_LABEL,
                Style::Filled,
                self.reveal_rx.is_none(),
                &format!("{}  Enter", platform::REVEAL_LABEL),
            );
            let shortcut = ui
                .ctx()
                .format_shortcut(&egui::KeyboardShortcut::new(Modifiers::COMMAND, Key::C));
            copy = button(
                side,
                Icon::Copy,
                "复制路径",
                Style::Quiet,
                true,
                &format!("复制完整路径  {shortcut}"),
            );
            if !narrow {
                right -= 12.;
            }
        }

        let total = self.stats.as_ref().map_or(0, |s| mode.total(s));
        let primary = tile.metric(mode);
        let share = percent(tile.weight(mode), total);
        let secondary = if tile.is_folder && right - start > 405. {
            let other = if mode == LayoutMode::Size {
                format!("{} 个文件", number(tile.file_count as u64))
            } else {
                bytes(tile.size)
            };
            format!("{other}  ·  {share}")
        } else {
            share
        };
        let inline_metrics = right - start >= 184.;
        let width = if inline_metrics {
            let value = p.text(
                pos2(right, y - 10.),
                Align2::RIGHT_CENTER,
                primary,
                strong(14.),
                TEXT,
            );
            let ratio = p.text(
                pos2(right, y + 10.),
                Align2::RIGHT_CENTER,
                &secondary,
                FontId::proportional(13.),
                MUTED,
            );
            value.left().min(ratio.left()) - start - 16.
        } else {
            // The tooltip still includes both metrics.
            right - start
        };
        file_line(
            &p,
            at(start, y - 10., width, 20.),
            &tile.name(),
            strong(14.),
            TEXT,
        );
        // The name already has its own line. In a narrow inspector, reserve
        // the second line for the directory instead of repeating that name.
        let font = FontId::proportional(13.);
        let mut path = tile.path.to_string_lossy();
        if let Some(parent) = tile.path.parent()
            && !parent.as_os_str().is_empty()
            && p.layout_no_wrap(path.to_string(), font.clone(), MUTED)
                .size()
                .x
                > width
        {
            path = parent.to_string_lossy();
        }
        file_line(&p, at(start, y + 10., width, 20.), &path, font, MUTED);
        let path_response = ui.interact(
            at(start, y, width.max(1.), rect.height().min(48.)),
            ui.make_persistent_id("selection_path"),
            Sense::hover(),
        );
        show_tile_tooltip(
            &path_response,
            tile,
            mode,
            (!inline_metrics).then_some(&secondary),
        );
        let id = tile.id;
        if clear {
            self.selected = None;
        }
        if copy {
            self.copy_path(ui.ctx());
        }
        if reveal {
            self.reveal(id);
        }
        if trash {
            self.trash_selected(id);
        }
    }
}
pub(super) fn wrapped_text(
    ui: &mut egui::Ui,
    text: String,
    size: f32,
    color: Color32,
) -> egui::Response {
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

pub(crate) fn tooltip_size(size: u64, folder: bool) -> String {
    if folder {
        format!("文件夹 {}", bytes(size))
    } else {
        bytes(size)
    }
}

fn show_tile_tooltip(
    response: &egui::Response,
    tile: &TileInfo,
    mode: LayoutMode,
    detail: Option<&str>,
) {
    if !response.enabled()
        || tooltip_pointer(response).is_none()
        || (!response.is_tooltip_open() && !egui::Tooltip::should_show_tooltip(response, true))
    {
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
    let width = natural.clamp(220.0, 360.0).min(available);
    let mut metric = match mode {
        LayoutMode::Size => tooltip_size(tile.size, tile.is_folder),
        LayoutMode::FileCount => tile.metric(mode),
    };
    if let Some(detail) = detail {
        metric.push_str("  ·  ");
        metric.push_str(detail);
    }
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
