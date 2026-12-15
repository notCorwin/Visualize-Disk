use super::*;
use egui::{Painter, Shape, epaint::Mesh};

pub(super) fn progress_line(ui: &Ui, rect: Rect) {
    let track = Rect::from_min_max(rect.left_bottom() - vec2(0., 2.), rect.right_bottom());
    let p = ui.painter_at(track);
    p.rect_filled(track, 0., ACCENT.gamma_multiply(0.16));
    let segment = track.width() * 0.28;
    let phase = (ui.input(|i| i.time) / 1.6).fract() as f32;
    let x = track.left() - segment + phase * (track.width() + segment);
    p.rect_filled(at(x, track.center().y, segment, 2.), 1., ACCENT);
    ui.ctx().request_repaint_after(Duration::from_millis(33));
}

fn glow(p: &Painter, center: Pos2, radius: f32) {
    let mut mesh = Mesh::default();
    mesh.colored_vertex(center, Color32::from_rgb(20, 53, 64));
    for i in 0..48 {
        mesh.colored_vertex(
            center + Vec2::angled(i as f32 * std::f32::consts::TAU / 48.) * radius,
            BG,
        );
        mesh.add_triangle(0, i + 1, (i + 1) % 48 + 1);
    }
    p.add(Shape::mesh(mesh));
}

/// A small isometric version of the treemap. The same drawing is used for
/// first launch and the short wait before the streaming raster arrives.
fn illustration(p: &Painter, center: Pos2, width: f32, lift: f32) {
    let scale = width / 320.;
    let project = |x: f32, y: f32, z: f32| center + vec2(x - y, (x + y - 160.) * 0.52 + z) * scale;
    let corners = |x: f32, y: f32, w: f32, h: f32, z: f32| {
        [
            project(x, y, z),
            project(x + w, y, z),
            project(x + w, y + h, z),
            project(x, y + h, z),
        ]
    };
    for layer in [2., 1., 0.] {
        let z = layer * 30. - 20.;
        let a = corners(0., 0., 160., 160., z);
        let b = corners(0., 0., 160., 160., z + 11.);
        let rim = Color32::from_rgb(49, 77, 98);
        for (i, j, fill) in [
            (1, 2, Color32::from_rgb(16, 32, 49)),
            (2, 3, Color32::from_rgb(23, 43, 62)),
        ] {
            p.add(Shape::convex_polygon(
                vec![a[i], a[j], b[j], b[i]],
                fill,
                Stroke::new(1., rim),
            ));
        }
        p.add(Shape::convex_polygon(
            a.to_vec(),
            Color32::from_rgb(18, 35, 51),
            Stroke::new(1., rim),
        ));
        for x in [11., 17., 23.] {
            p.circle_filled(
                project(x, 160., z + 6.),
                1.45 * scale,
                if x == 11. { ACCENT } else { SUBTLE },
            );
        }
    }
    let (blue, jade, purple, gold) = (
        crate::PALETTE[0],
        crate::PALETTE[1],
        crate::PALETTE[2],
        crate::PALETTE[3],
    );
    for (x, y, w, h, z, color) in [
        (0., 0., 88., 77., 20., jade),
        (88., 0., 72., 42., 9., blue),
        (88., 42., 72., 35., 9., gold),
        (0., 77., 59., 83., 9., blue),
        (59., 77., 48., 44., 7., purple),
        (59., 121., 48., 39., 7., jade),
        (107., 77., 53., 83., 12., blue),
    ] {
        let lower = corners(x + 2., y + 2., w - 4., h - 4., -21.);
        let top = corners(x + 2., y + 2., w - 4., h - 4., -21. - z - lift);
        let shade = |f: f32| {
            Color32::from_rgb(
                (color.r() as f32 * f) as u8,
                (color.g() as f32 * f) as u8,
                (color.b() as f32 * f) as u8,
            )
        };
        for (i, j, f) in [(1, 2, 0.55), (2, 3, 0.73)] {
            p.add(Shape::convex_polygon(
                vec![top[i], top[j], lower[j], lower[i]],
                shade(f),
                Stroke::NONE,
            ));
        }
        let mut mesh = Mesh::default();
        for (pos, f) in top.into_iter().zip([1.13, 1.01, 0.93, 1.05]) {
            mesh.colored_vertex(pos, shade(f));
        }
        mesh.add_triangle(0, 1, 2);
        mesh.add_triangle(0, 2, 3);
        p.add(Shape::mesh(mesh));
        p.add(Shape::closed_line(
            top.to_vec(),
            Stroke::new(1., Color32::from_white_alpha(80)),
        ));
    }
}

impl App {
    pub(super) fn access_screen(&mut self, ui: &Ui) {
        let area = ui.max_rect();
        let center = area.center();
        let p = ui.painter();
        if self.permission_rx.is_some() || !cfg!(target_os = "macos") {
            let pending = self.permission_rx.is_some();
            let title = if pending {
                "正在检查磁盘访问权限"
            } else {
                "未能完成启动检查"
            };
            illustration(p, center - vec2(0., 64.), 144., 0.);
            p.text(
                center + vec2(0., 32.),
                Align2::CENTER_CENTER,
                title,
                strong(21.),
                TEXT,
            );
            if !pending
                && Button::new(Icon::Refresh, "重新检查", Style::Filled)
                    .show(ui, at(center.x - 66., center.y + 88., 132., 38.))
                    .clicked()
            {
                self.start();
            }
            return;
        }
        let half = (area.width() * 0.46).min(440.);
        let art = center - vec2(half * 0.59, 0.);
        let x = center.x - 10.;
        glow(p, art, half * 0.95);
        for row in -11..=11 {
            for col in -11..=11 {
                let offset = vec2(col as f32, row as f32);
                let fade = (1. - offset.length() / 11.).max(0.);
                if fade > 0. {
                    p.circle_filled(art + offset * 21., 1., MUTED.gamma_multiply(0.46 * fade));
                }
            }
        }
        illustration(p, art, half * 0.77, 3.);
        let badge = art + vec2(half * 0.238, half * 0.145);
        p.circle_filled(badge, 36., BG);
        p.circle(badge, 30., RAISED, Stroke::new(1.4, LINE));
        Icon::Lock.draw(p, badge, 30., ACCENT);
        let base = center.y - 164.;
        logo(p, at(x, base + 13., 25., 25.));
        p.text(
            pos2(x + 36., base + 13.),
            Align2::LEFT_CENTER,
            "Visualize Disk",
            strong(17.),
            TEXT,
        );
        let heading = if self.access == Access::Denied {
            "需要完全磁盘访问权限"
        } else {
            "无法确认磁盘访问权限"
        };
        p.text(
            pos2(x, base + 80.),
            Align2::LEFT_CENTER,
            heading,
            strong(28.),
            TEXT,
        );
        p.text(
            pos2(x, base + 124.),
            Align2::LEFT_CENTER,
            "允许读取受保护的文件夹，才能绘制完整的磁盘图。",
            FontId::proportional(15.),
            MUTED,
        );
        for (n, y, first, second) in [
            (
                "1",
                base + 176.,
                "在「隐私与安全性」中打开「完全磁盘访问权限」",
                "点「+」添加 Visualize Disk，然后打开它的开关。",
            ),
            (
                "2",
                base + 238.,
                "回到这里，点击「重新检查」",
                "如果 macOS 提示退出，请重新打开应用。",
            ),
        ] {
            p.circle_filled(pos2(x + 11., y), 11., RAISED);
            p.text(
                pos2(x + 11., y),
                Align2::CENTER_CENTER,
                n,
                strong(13.),
                ACCENT,
            );
            p.text(
                pos2(x + 35., y),
                Align2::LEFT_CENTER,
                first,
                strong(14.),
                TEXT,
            );
            p.text(
                pos2(x + 35., y + 23.),
                Align2::LEFT_CENTER,
                second,
                FontId::proportional(13.),
                MUTED,
            );
        }
        let y = base + 322.;
        if Button::new(Icon::ArrowUpRight, "打开系统设置", Style::Primary)
            .enabled(self.reveal_rx.is_none())
            .show(ui, at(x, y, 166., 42.))
            .clicked()
        {
            self.open_permissions();
        }
        if Button::new(Icon::Refresh, "重新检查", Style::Filled)
            .show(ui, at(x + 178., y, 126., 42.))
            .clicked()
        {
            self.start();
        }
    }

    pub(super) fn empty_map(&mut self, ui: &Ui, canvas: Rect, progress: Option<ScanProgress>) {
        let p = ui.painter_at(canvas);
        let center = canvas.center() - vec2(0., 24.);
        let loading = self.job.is_some() || self.worker_busy || self.pending_scan_result.is_some();
        let stopped = !loading && self.stats.is_none();
        let counts = self.displayed_mode() == LayoutMode::FileCount;
        if loading {
            let lift = (ui.input(|i| i.time) * 3.).sin() as f32 * 5. + 5.;
            glow(&p, center - vec2(0., 48.), 255.);
            illustration(&p, center - vec2(0., 55.), 176., lift);
            ui.ctx().request_repaint_after(Duration::from_millis(33));
            let (title, detail) = if let Some(progress) = progress {
                (
                    "正在扫描系统盘",
                    format!(
                        "已读取 {} 个文件  ·  {}",
                        number(progress.files),
                        bytes(progress.bytes)
                    ),
                )
            } else {
                ("正在生成磁盘图", "正在计算图块位置".into())
            };
            p.text(
                center + vec2(0., 54.),
                Align2::CENTER_CENTER,
                title,
                strong(22.),
                TEXT,
            );
            p.text(
                center + vec2(0., 89.),
                Align2::CENTER_CENTER,
                detail,
                FontId::proportional(14.),
                MUTED,
            );
            return;
        }

        let (title, icon, detail) = if stopped {
            ("扫描已停止", Icon::Stop, "重新扫描系统盘以查看文件分布。")
        } else if counts {
            (
                "没有可统计的文件夹",
                Icon::Folder,
                "此视图只统计不含子文件夹的目录。",
            )
        } else {
            (
                "没有可显示的文件",
                Icon::Disk,
                "未在系统盘中找到可读取的文件。",
            )
        };
        let pos = center - vec2(0., 48.);
        p.circle_filled(pos, 32., RAISED);
        icon.draw(&p, pos, 28., MUTED);
        p.text(
            center + vec2(0., 20.),
            Align2::CENTER_CENTER,
            title,
            strong(22.),
            TEXT,
        );
        p.text(
            center + vec2(0., 55.),
            Align2::CENTER_CENTER,
            detail,
            FontId::proportional(14.),
            MUTED,
        );
        let button = at(center.x - 76., center.y + 110., 152., 38.);
        if !stopped && counts {
            if Button::new(Icon::Blocks, "切换到按大小", Style::Filled)
                .show(ui, button)
                .clicked()
            {
                self.set_layout_mode(LayoutMode::Size);
            }
        } else if Button::new(Icon::Refresh, "重试", Style::Primary)
            .show(ui, button)
            .clicked()
        {
            self.start();
        }
    }

    pub(super) fn overlays(&mut self, ctx: &egui::Context) {
        self.collect_notices();
        let mut dismiss = false;
        if let Some(notice) = &self.notice {
            if let Some(deadline) = notice.expires {
                ctx.request_repaint_after(deadline.saturating_duration_since(Instant::now()));
            }
            egui::Area::new(egui::Id::unique("notification"))
                .order(egui::Order::Foreground)
                .anchor(egui::Align2::CENTER_BOTTOM, [0.0, -88.0])
                .show(ctx, |ui| {
                    ui.set_max_width((ctx.content_rect().width() - 40.0).clamp(200.0, 560.0));
                    egui::Frame::new()
                        .fill(RAISED)
                        .inner_margin(14.0)
                        .corner_radius(8.0)
                        .stroke(egui::Stroke::new(1.0_f32, MUTED.gamma_multiply(0.3)))
                        .show(ui, |ui| {
                            ui.horizontal_top(|ui| {
                                let (icon, color) = match notice.kind {
                                    NoticeKind::Success => (Icon::Check, ACCENT),
                                    NoticeKind::Info => (Icon::Info, MUTED),
                                    NoticeKind::Error => (Icon::Warning, WARNING),
                                };
                                let (_, rect) = ui.allocate_space(Vec2::splat(18.));
                                icon.draw(ui.painter(), rect.center(), 18., color);
                                ui.add(
                                    egui::Label::new(RichText::new(&notice.text).color(TEXT))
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

    pub(super) fn show_log_drawer(&mut self, ui: &egui::Ui, anchor: Option<f32>, top: f32) {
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
        let list_height = ((bounds.bottom() - top) * 0.35).clamp(0.0, 164.0);
        let header_height = 24.0;
        let drawer = egui::Area::new(egui::Id::unique("scan_log"))
            .order(egui::Order::Foreground)
            .fixed_pos(Pos2::new(left, top))
            .default_size(Vec2::new(width, list_height + header_height + 46.0))
            .show(ui.ctx(), |ui| {
                egui::Frame::new()
                    .fill(RAISED)
                    .stroke(egui::Stroke::new(1.0, LINE))
                    .inner_margin(12.0)
                    .corner_radius(10.)
                    .show(ui, |ui| {
                        ui.set_width(width - 26.0);
                        let close = ui
                            .allocate_ui_with_layout(
                                Vec2::new(ui.available_width(), header_height),
                                egui::Layout::right_to_left(egui::Align::Center),
                                |ui| {
                                    let close = ui
                                        .add(
                                            egui::Button::new(RichText::new("关闭").color(ACCENT))
                                                .frame(false),
                                        )
                                        .clicked();
                                    ui.with_layout(
                                        egui::Layout::left_to_right(egui::Align::Center),
                                        |ui| {
                                            ui.label(
                                                RichText::new("跳过的路径与文件").font(strong(15.)),
                                            );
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
                                        ui.add(egui::Label::new(error.as_str()).truncate())
                                            .on_hover_ui(|ui| {
                                                ui.set_max_width(420.);
                                                super::map::wrapped_text(
                                                    ui,
                                                    error.clone(),
                                                    13.,
                                                    TEXT,
                                                );
                                            });
                                    }
                                });
                        }
                        close
                    })
                    .inner
            });
        if drawer.inner
            || (drawer.response.clicked_elsewhere()
                && ui
                    .ctx()
                    .pointer_interact_pos()
                    .is_some_and(|pos| pos.y > top))
        {
            self.show_errors = false;
        }
    }
}
