//! Shared drawing and interaction primitives for the disk explorer.
use eframe::egui;
use egui::{
    Color32, FontId, Painter, Pos2, Rect, Response, Sense, Shape, Stroke, StrokeKind, Ui, Vec2,
    pos2, vec2,
};
use std::sync::Arc;
use unicode_segmentation::UnicodeSegmentation as _;

pub(super) const BG: Color32 = crate::render::BACKGROUND;
pub(super) const PANEL: Color32 = Color32::from_rgb(23, 25, 29);
pub(super) const RAISED: Color32 = Color32::from_rgb(35, 38, 43);
pub(super) const HOVER: Color32 = Color32::from_rgb(43, 46, 52);
pub(super) const LINE: Color32 = Color32::from_rgb(45, 48, 53);
pub(super) const TEXT: Color32 = Color32::from_rgb(236, 237, 239);
pub(super) const MUTED: Color32 = Color32::from_rgb(170, 176, 186);
pub(super) const SUBTLE: Color32 = Color32::from_rgb(145, 153, 164);
pub(super) const ACCENT: Color32 = Color32::from_rgb(97, 223, 202);
pub(super) const WARNING: Color32 = Color32::from_rgb(255, 193, 119);
pub(super) const CORAL: Color32 = Color32::from_rgb(255, 139, 143);
pub(super) const INK: Color32 = Color32::from_rgb(7, 16, 25);

pub(crate) fn configure(ctx: &egui::Context) {
    configure_fonts(ctx);
    ctx.set_theme(egui::Theme::Dark);
    ctx.style_mut_of(egui::Theme::Dark, |style| {
        let v = &mut style.visuals;
        v.panel_fill = PANEL;
        v.window_fill = RAISED;
        v.window_stroke = Stroke::new(1., LINE);
        v.window_corner_radius = egui::CornerRadius::same(10);
        v.extreme_bg_color = BG;
        v.override_text_color = Some(TEXT);
        v.selection.bg_fill = ACCENT.gamma_multiply(0.3);
        v.selection.stroke = Stroke::new(1.5, ACCENT);
        v.widgets.noninteractive.bg_stroke = Stroke::new(1., LINE);
        v.widgets.noninteractive.fg_stroke = Stroke::new(1., MUTED);
        v.widgets.inactive.weak_bg_fill = RAISED;
        v.widgets.hovered.weak_bg_fill = HOVER;
        v.widgets.active.bg_fill = HOVER;
        v.widgets.hovered.bg_stroke = Stroke::new(1., SUBTLE);
        v.widgets.active.bg_stroke = Stroke::new(1., ACCENT);
        style.spacing.item_spacing = vec2(8., 4.);
        style.spacing.button_padding = vec2(12., 8.);
        style.spacing.window_margin = egui::Margin::same(12);
        style.spacing.scroll.bar_width = 5.;
        style.spacing.scroll.floating_width = 3.;
        style.animation_time = 0.14;
        style.interaction.tooltip_delay = 0.35;
        for key in [egui::TextStyle::Body, egui::TextStyle::Button] {
            style.text_styles.insert(key, FontId::proportional(14.));
        }
    });
}

pub(super) fn strong(size: f32) -> FontId {
    FontId::new(size, egui::FontFamily::Name("semibold".into()))
}

fn configure_fonts(ctx: &egui::Context) {
    use egui::FontFamily;
    use fontique::{
        Attributes, Collection, FontWeight, GenericFamily, QueryFamily, QueryStatus, SourceCache,
    };
    let fallback =
        egui_system_font_provider::SystemFontProvider::new().with_locale(Some("zh-Hans"));
    ctx.add_font_provider(Arc::new(fallback));

    let mut fonts = egui::FontDefinitions::default();
    let mut collection = Collection::default();
    let mut sources = SourceCache::default();
    let sans = [
        GenericFamily::SystemUi.into(),
        GenericFamily::SansSerif.into(),
    ];
    let mono = [GenericFamily::Monospace.into()];
    let han: [QueryFamily<'_>; 3] = [
        "PingFang SC".into(),
        "Microsoft YaHei UI".into(),
        "Microsoft YaHei".into(),
    ];
    let mut emphasis = Vec::new();
    for (name, candidates, weight) in [
        ("system-ui", sans.as_slice(), FontWeight::NORMAL),
        ("system-monospace", mono.as_slice(), FontWeight::NORMAL),
        ("system-semibold", sans.as_slice(), FontWeight::SEMI_BOLD),
        ("han-semibold", han.as_slice(), FontWeight::SEMI_BOLD),
    ] {
        let mut query = collection.query(&mut sources);
        query.set_families(candidates.iter().copied());
        query.set_attributes(Attributes {
            weight,
            ..Default::default()
        });
        query.matches_with(|font| {
            let (data, _) = font.blob.clone().into_raw_parts();
            let mut face = egui::FontData::from_blob(data, font.index);
            // Variable system fonts can return the same face for both weights.
            face.tweak.coords.push("wght", weight.value());
            fonts.font_data.insert(name.into(), face.into());
            match name {
                "system-ui" => {
                    fonts
                        .families
                        .insert(FontFamily::Proportional, vec![name.into()]);
                }
                "system-monospace" => {
                    fonts
                        .families
                        .insert(FontFamily::Monospace, vec![name.into()]);
                }
                _ => emphasis.push(name.into()),
            }
            QueryStatus::Stop
        });
    }
    emphasis.extend(fonts.families[&FontFamily::Proportional].iter().cloned());
    fonts.families.insert(strong(14.).family, emphasis);
    ctx.set_fonts(fonts);
}

/// Constrain user-controlled names and paths to a single line, including on
/// filesystems which permit embedded line breaks.
pub(super) fn line(painter: &Painter, rect: Rect, text: &str, font: FontId, color: Color32) {
    if rect.width() <= 0. {
        return;
    }
    let mut job = egui::text::LayoutJob::simple_singleline(
        text.replace(['\n', '\r', '\t'], " "),
        font,
        color,
    );
    job.wrap = egui::text::TextWrapping::truncate_at_width(rect.width());
    paint_line(painter, rect, painter.layout_job(job), color);
}

fn paint_line(painter: &Painter, rect: Rect, galley: Arc<egui::Galley>, color: Color32) {
    painter.with_clip_rect(rect).galley(
        pos2(rect.left(), rect.center().y - galley.size().y * 0.5),
        galley,
        color,
    );
}

/// Keep the identifying ends of names and whole trailing path components.
/// Only the displayed string changes. File operations always use the original path.
pub(super) fn file_line(p: &Painter, rect: Rect, text: &str, font: FontId, color: Color32) {
    if rect.width() <= 0. {
        return;
    }
    let clean = text.replace(['\n', '\r', '\t'], " ");
    let fitted = fit_file_text(&clean, |s| {
        let galley = p.layout_no_wrap(s.to_owned(), font.clone(), color);
        (galley.size().x <= rect.width()).then_some(galley)
    });
    if let Some(galley) = fitted {
        paint_line(p, rect, galley, color);
    }
}

pub(super) fn fit_file_text<T>(text: &str, fit: impl Fn(&str) -> Option<T>) -> Option<T> {
    if let Some(full) = fit(text) {
        return Some(full);
    }
    let separator = std::path::MAIN_SEPARATOR;
    let mut tail = text;
    if let Some((parent, name)) = text.rsplit_once(separator) {
        if let Some((_, dir)) = parent.rsplit_once(separator)
            && let Some(pair) = fit(&format!("…{separator}{dir}{separator}{name}"))
        {
            return Some(pair);
        }
        if let Some(last) = fit(&format!("…{separator}{name}")).or_else(|| fit(name)) {
            return Some(last);
        }
        tail = name;
    }
    // Binary search only when even the last component is too long. Splitting
    // on grapheme boundaries also keeps combining marks attached to letters.
    let offsets: Vec<_> = tail
        .grapheme_indices(true)
        .map(|(i, _)| i)
        .chain([tail.len()])
        .collect();
    let (mut kept, mut limit) = (0, offsets.len() - 1);
    let mut best = fit("…");
    while kept + 1 < limit {
        let n = usize::midpoint(kept, limit);
        let mut left = n.div_ceil(2);
        let mut right = offsets.len() - 1 - n / 2;
        // Keep a letter before the extension so its dot doesn't merge with the ellipsis.
        if left > 1 && tail[offsets[right]..].starts_with('.') {
            left -= 1;
            right -= 1;
        }
        let candidate = format!("{}…{}", &tail[..offsets[left]], &tail[offsets[right]..]);
        if let Some(fitted) = fit(&candidate) {
            best = Some(fitted);
            kept = n;
        } else {
            limit = n;
        }
    }
    best
}

pub(super) fn at(left: f32, center_y: f32, width: f32, height: f32) -> Rect {
    Rect::from_min_size(pos2(left, center_y - height / 2.), vec2(width, height))
}

#[derive(Clone, Copy)]
pub(super) enum Icon {
    Disk,
    Blocks,
    Stack,
    Panel,
    Labels,
    Refresh,
    Stop,
    List,
    Close,
    Open,
    Copy,
    Trash,
    Folder,
    File,
    Search,
    Lock,
    Info,
    Check,
    Warning,
    ArrowUpRight,
}

// Vector marks share a 24-unit grid and remain sharp at fractional display scales.
impl Icon {
    pub(super) fn draw(self, p: &Painter, center: Pos2, size: f32, ink: Color32) {
        let s = size / 24.;
        let pt = |x: f32, y: f32| center + vec2(x - 12., y - 12.) * s;
        let stroke = Stroke::new(1.5, ink);
        let path = |points: &[(f32, f32)]| {
            p.add(Shape::line(
                points.iter().map(|&(x, y)| pt(x, y)).collect(),
                stroke,
            ));
        };
        let outline = |left, top, right, bottom, radius: f32| {
            p.rect_stroke(
                Rect::from_min_max(pt(left, top), pt(right, bottom)),
                radius * s,
                stroke,
                StrokeKind::Middle,
            );
        };
        let dot = |x, y, r| {
            p.circle_filled(pt(x, y), r * s, ink);
        };
        match self {
            Self::Disk => {
                outline(2., 12., 22., 20., 2.6);
                path(&[
                    (2., 14.),
                    (5., 5.),
                    (6., 4.),
                    (18., 4.),
                    (19., 5.),
                    (22., 14.),
                ]);
                dot(6.5, 16., 1.);
                dot(10., 16., 1.);
            }
            Self::Blocks => {
                outline(3., 3., 21., 21., 3.);
                path(&[(11., 3.), (11., 21.)]);
                path(&[(11., 11.), (21., 11.)]);
            }
            Self::Stack => {
                path(&[(2., 7.), (12., 2.), (22., 7.), (12., 12.), (2., 7.)]);
                path(&[(2., 12.), (12., 17.), (22., 12.)]);
                path(&[(2., 17.), (12., 22.), (22., 17.)]);
            }
            Self::Panel => {
                outline(2., 4., 22., 20., 3.);
                path(&[(15., 4.), (15., 20.)]);
                p.rect_filled(
                    Rect::from_min_max(pt(16., 5.), pt(21., 19.)),
                    1.,
                    ink.gamma_multiply(0.25),
                );
            }
            Self::Labels => {
                path(&[(4., 8.), (4., 5.), (20., 5.), (20., 8.)]);
                path(&[(12., 5.), (12., 20.)]);
                path(&[(8., 20.), (16., 20.)]);
            }
            Self::Refresh => {
                let points = (0..=28)
                    .map(|i| {
                        let a = (10. + 322. * i as f32 / 28.).to_radians();
                        center + Vec2::angled(a) * 8.5 * s
                    })
                    .collect();
                p.add(Shape::line(points, stroke));
                path(&[(14., 8.), (19.5, 8.), (19.5, 2.5)]);
            }
            Self::Stop => {
                p.rect_filled(Rect::from_min_max(pt(5., 5.), pt(19., 19.)), 2. * s, ink);
            }
            Self::List => {
                for y in [6., 12., 18.] {
                    dot(4., y, 1.3);
                    path(&[(8., y), (21., y)]);
                }
            }
            Self::Close => {
                path(&[(6., 6.), (18., 18.)]);
                path(&[(6., 18.), (18., 6.)]);
            }
            Self::Open => {
                path(&[
                    (10., 4.),
                    (5., 4.),
                    (3., 6.),
                    (3., 19.),
                    (5., 21.),
                    (18., 21.),
                    (20., 19.),
                    (20., 14.),
                ]);
                path(&[(10., 14.), (21., 3.)]);
                path(&[(13., 3.), (21., 3.), (21., 11.)]);
            }
            Self::Copy => {
                outline(8., 8., 21., 21., 2.5);
                path(&[
                    (5., 16.),
                    (3., 16.),
                    (3., 5.),
                    (5., 3.),
                    (16., 3.),
                    (16., 5.),
                ]);
            }
            Self::Trash => {
                path(&[(2., 6.), (22., 6.)]);
                path(&[(8., 6.), (9., 3.), (15., 3.), (16., 6.)]);
                path(&[
                    (5., 6.),
                    (6., 20.),
                    (7., 21.),
                    (17., 21.),
                    (18., 20.),
                    (19., 6.),
                ]);
                for x in [10., 14.] {
                    path(&[(x, 10.), (x, 17.)]);
                }
            }
            Self::Folder => path(&[
                (4., 4.5),
                (9., 4.5),
                (11.5, 7.),
                (20., 7.),
                (21.5, 8.5),
                (21.5, 18.),
                (20., 19.5),
                (4., 19.5),
                (2.5, 18.),
                (2.5, 6.),
                (4., 4.5),
            ]),
            Self::File => {
                path(&[
                    (14., 2.),
                    (6., 2.),
                    (4., 4.),
                    (4., 20.),
                    (6., 22.),
                    (18., 22.),
                    (20., 20.),
                    (20., 8.),
                    (14., 2.),
                    (14., 8.),
                    (20., 8.),
                ]);
                path(&[(8., 13.), (16., 13.)]);
                path(&[(8., 17.), (14., 17.)]);
            }
            Self::Search => {
                p.circle_stroke(pt(10., 10.), 7. * s, stroke);
                path(&[(15., 15.), (21., 21.)]);
            }
            Self::Lock => {
                outline(4., 10., 20., 21., 3.);
                path(&[
                    (7., 10.),
                    (7., 6.),
                    (8.5, 3.5),
                    (10., 2.5),
                    (14., 2.5),
                    (15.5, 3.5),
                    (17., 6.),
                    (17., 10.),
                ]);
                path(&[(12., 14.), (12., 17.)]);
            }
            Self::Info => {
                p.circle_stroke(center, 9. * s, stroke);
                dot(12., 8., 1.1);
                path(&[(12., 11.), (12., 17.)]);
            }
            Self::Check => path(&[(3., 12.), (9., 18.), (21., 6.)]),
            Self::Warning => {
                path(&[
                    (11., 3.),
                    (2., 19.),
                    (3., 21.),
                    (21., 21.),
                    (22., 19.),
                    (13., 3.),
                    (11., 3.),
                ]);
                path(&[(12., 8.), (12., 14.)]);
                dot(12., 17., 1.);
            }
            Self::ArrowUpRight => {
                path(&[(5., 19.), (19., 5.)]);
                path(&[(6., 5.), (19., 5.), (19., 18.)]);
            }
        }
    }
}

pub(super) fn logo(p: &Painter, rect: Rect) {
    let s = rect.width() / 32.;
    for (x, y, w, h, color) in [
        (0., 0., 16., 18., ACCENT),
        (18., 0., 14., 9., crate::PALETTE[0]),
        (18., 11., 14., 7., crate::PALETTE[3]),
        (0., 20., 13., 12., crate::PALETTE[0]),
        (15., 20., 8., 12., ACCENT),
        (25., 20., 7., 6., crate::PALETTE[0]),
        (25., 28., 7., 4., ACCENT),
    ] {
        p.rect_filled(
            Rect::from_min_size(rect.min + vec2(x, y) * s, vec2(w, h) * s),
            s * 2.4,
            color,
        );
    }
}

#[derive(Clone, Copy, PartialEq)]
pub(super) enum Style {
    Quiet,
    Active,
    Toggled,
    Filled,
    Primary,
    Danger,
}

pub(super) struct Button<'a> {
    icon: Icon,
    label: &'a str,
    id: &'a str,
    style: Style,
    icon_only: bool,
    enabled: bool,
}

impl<'a> Button<'a> {
    pub(super) fn new(icon: Icon, label: &'a str, style: Style) -> Self {
        Self {
            icon,
            label,
            id: label,
            style,
            icon_only: false,
            enabled: true,
        }
    }
    pub(super) fn id(mut self, id: &'a str) -> Self {
        self.id = id;
        self
    }
    pub(super) fn compact(mut self, compact: bool) -> Self {
        self.icon_only = compact;
        self
    }
    pub(super) fn enabled(mut self, enabled: bool) -> Self {
        self.enabled = enabled;
        self
    }
    pub(super) fn show(self, ui: &Ui, rect: Rect) -> Response {
        let id = ui.make_persistent_id(self.id);
        let sense = if self.enabled {
            Sense::click()
        } else {
            Sense::hover()
        };
        let response = ui.interact(rect, id, sense);
        response.widget_info(|| {
            if matches!(self.style, Style::Active | Style::Toggled) {
                egui::WidgetInfo::selected(egui::Role::Button, self.enabled, true, self.label)
            } else {
                egui::WidgetInfo::labeled(egui::Role::Button, self.enabled, self.label)
            }
        });
        let hot = self.enabled && (response.hovered() || response.has_focus());
        let pressed = self.enabled && response.is_pointer_button_down_on();
        let hover = ui.ctx().animate_bool_responsive(id.with("hover"), hot);
        let (fill, color) = match self.style {
            Style::Quiet => (
                RAISED.gamma_multiply(hover),
                MUTED.lerp_to_gamma(TEXT, hover),
            ),
            Style::Active => (RAISED.lerp_to_gamma(HOVER, hover), ACCENT),
            Style::Toggled | Style::Filled => (RAISED.lerp_to_gamma(HOVER, hover), TEXT),
            Style::Primary => (
                ACCENT.lerp_to_gamma(Color32::from_rgb(135, 240, 221), hover),
                INK,
            ),
            Style::Danger => (CORAL.gamma_multiply(0.1 + 0.1 * hover), CORAL),
        };
        let p = ui.painter();
        let tint = |c: Color32| {
            if !self.enabled {
                c.gamma_multiply(0.45)
            } else if pressed {
                c.gamma_multiply(0.82)
            } else {
                c
            }
        };
        let border = if response.has_focus() {
            Stroke::new(1.5, ACCENT)
        } else if matches!(self.style, Style::Active | Style::Filled) {
            Stroke::new(1., Color32::from_white_alpha(24))
        } else {
            Stroke::NONE
        };
        p.rect(rect, 8., tint(fill), border, StrokeKind::Inside);
        let center = rect.center();
        let fg = tint(color);
        if self.icon_only {
            self.icon.draw(p, center, 18., fg);
        } else {
            let font = if self.style == Style::Primary {
                strong(14.)
            } else {
                FontId::proportional(13.)
            };
            let label = p.layout_no_wrap(self.label.to_owned(), font, fg);
            let start = center.x - (24. + label.size().x) / 2.;
            self.icon.draw(p, pos2(start + 8., center.y), 16., fg);
            p.galley(pos2(start + 24., center.y - label.size().y / 2.), label, fg);
        }
        if self.enabled {
            response.on_hover_cursor(egui::CursorIcon::PointingHand)
        } else {
            response
        }
    }
}
