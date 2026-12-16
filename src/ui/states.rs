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

/// A small isometric version of the treemap. The same drawing is used for
/// first launch and the short wait before the streaming raster arrives.
fn illustration(p: &Painter, center: Pos2, width: f32) {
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
        let rim = Color32::from_rgb(63, 69, 77);
        for (i, j, fill) in [(1, 2, PANEL), (2, 3, RAISED)] {
            p.add(Shape::convex_polygon(
                vec![a[i], a[j], b[j], b[i]],
                fill,
                Stroke::new(1., rim),
            ));
        }
        p.add(Shape::convex_polygon(
            a.to_vec(),
            HOVER,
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
        let top = corners(x + 2., y + 2., w - 4., h - 4., -24. - z);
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
    pub(super) fn access_screen(&mut self, ui: &mut Ui) {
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
            illustration(p, center - vec2(0., 64.), 144.);
            p.text(
                center + vec2(0., 32.),
                Align2::CENTER_CENTER,
                title,
                strong(20.),
                TEXT,
            );
            if !pending
                && Button::new(Icon::Refresh, "重新检查", Style::Filled)
                    .show(ui, at(center.x - 68., center.y + 88., 136., 40.))
                    .clicked()
            {
                self.start();
            }
            return;
        }
        let show_art = area.width() >= 800. && area.height() >= 440.;
        let width = (area.width() - 32.).clamp(1., 384.);
        let left = if show_art {
            let size = (area.width() * 0.34).min(320.);
            let art = center - vec2(size * 0.76, 0.);
            illustration(p, art, size);
            let badge = art + vec2(size * 0.31, size * 0.19);
            p.circle_filled(badge, 32., BG);
            p.circle(badge, 28., RAISED, Stroke::new(1., LINE));
            Icon::Lock.draw(p, badge, 24., ACCENT);
            center.x
        } else {
            center.x - width / 2.
        };
        // At large UI zoom the instructions wrap and scroll below the native controls.
        let top = (center.y - 160.).max(Workspace::toolbar_rect(area).bottom() + 8.);
        let column = Rect::from_min_max(pos2(left, top), pos2(left + width, area.bottom() - 12.));
        ui.scope_builder(egui::UiBuilder::new().max_rect(column), |ui| {
            ui.spacing_mut().item_spacing = vec2(12., 0.);
            egui::ScrollArea::vertical()
                .auto_shrink([false, true])
                .show(ui, |ui| {
                    self.access_instructions(ui);
                });
        });
    }

    fn access_instructions(&mut self, ui: &mut Ui) {
        ui.horizontal(|ui| {
            let mark = ui.allocate_space(Vec2::splat(24.)).1;
            logo(ui.painter(), mark);
            ui.label(RichText::new("Visualize Disk").font(strong(16.)));
        });
        ui.add_space(28.);
        let heading = if self.access == Access::Denied {
            "需要完全磁盘访问权限"
        } else {
            "无法确认磁盘访问权限"
        };
        let size = if ui.available_width() >= 300. {
            28.
        } else {
            20.
        };
        ui.label(RichText::new(heading).font(strong(size)));
        ui.add_space(8.);
        ui.label(
            RichText::new("授权后，磁盘图会包含受保护文件夹中的内容")
                .size(14.)
                .color(MUTED),
        );
        ui.add_space(28.);
        for (number, title, detail) in [
            (
                "1",
                "在「隐私与安全性」中选「完全磁盘访问权限」",
                "点「+」添加 Visualize Disk 并打开开关",
            ),
            (
                "2",
                "返回应用，点「重新检查」",
                "如果 macOS 提示退出，请重新打开应用",
            ),
        ] {
            ui.horizontal_top(|ui| {
                let badge = ui.allocate_space(Vec2::splat(20.)).1;
                ui.painter().circle_filled(badge.center(), 10., RAISED);
                ui.painter().text(
                    badge.center(),
                    Align2::CENTER_CENTER,
                    number,
                    FontId::monospace(12.),
                    MUTED,
                );
                ui.vertical(|ui| {
                    ui.label(RichText::new(title).font(strong(14.)));
                    ui.add_space(4.);
                    ui.label(RichText::new(detail).size(13.).color(MUTED));
                });
            });
            ui.add_space(20.);
        }
        ui.add_space(12.);
        let width = ui.available_width();
        let stacked = width < 296.;
        let row = ui
            .allocate_space(vec2(width, if stacked { 92. } else { 40. }))
            .1;
        let open = at(
            row.left(),
            row.top() + 20.,
            if stacked { width } else { 160. },
            40.,
        );
        let retry = if stacked {
            open.translate(vec2(0., 52.))
        } else {
            at(open.right() + 12., open.center().y, 124., 40.)
        };
        if Button::new(Icon::ArrowUpRight, "打开系统设置", Style::Primary)
            .enabled(self.reveal_rx.is_none())
            .show(ui, open)
            .clicked()
        {
            self.open_permissions();
        }
        if Button::new(Icon::Refresh, "重新检查", Style::Filled)
            .show(ui, retry)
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
            illustration(&p, center - vec2(0., 56.), 176.);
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
                strong(20.),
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
            ("扫描已停止", Icon::Stop, "重新扫描系统盘以查看文件分布")
        } else if counts {
            (
                "没有可统计的文件夹",
                Icon::Folder,
                "此视图只统计不含子文件夹的目录",
            )
        } else {
            ("没有可显示的文件", Icon::Disk, "系统盘中没有可读取的文件")
        };
        let pos = center - vec2(0., 48.);
        p.circle_filled(pos, 32., RAISED);
        icon.draw(&p, pos, 28., MUTED);
        p.text(
            center + vec2(0., 20.),
            Align2::CENTER_CENTER,
            title,
            strong(20.),
            TEXT,
        );
        p.text(
            center + vec2(0., 56.),
            Align2::CENTER_CENTER,
            detail,
            FontId::proportional(14.),
            MUTED,
        );
        let button = at(center.x - 76., center.y + 108., 152., 40.);
        if !stopped && counts {
            if Button::new(Icon::Blocks, "按大小查看", Style::Filled)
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
                        .inner_margin(16.0)
                        .corner_radius(8.0)
                        .stroke(egui::Stroke::new(1.0_f32, LINE))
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
                                let close = ui.allocate_space(Vec2::splat(24.)).1;
                                if Button::new(Icon::Close, "关闭提示", Style::Quiet)
                                    .compact(true)
                                    .show(ui, close)
                                    .on_hover_text("关闭提示")
                                    .clicked()
                                {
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
                                                RichText::new("跳过的路径与文件").font(strong(14.)),
                                            );
                                        },
                                    );
                                    close
                                },
                            )
                            .inner;
                        ui.separator();
                        if errors.is_empty() {
                            ui.label(RichText::new("没有可显示的读取错误").color(MUTED));
                        } else {
                            ui.spacing_mut().item_spacing.y = 4.0;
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
