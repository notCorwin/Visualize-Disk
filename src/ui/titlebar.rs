//! Share the first row with AppKit without making the map or search box draggable.
use super::*;
use egui::{PointerButton::Primary, ViewportCommand};

pub(super) struct TitleBar<'a> {
    pub controls_width: f32,
    background: Option<egui::Response>,
    frame: Option<&'a eframe::Frame>,
}

impl<'a> TitleBar<'a> {
    pub fn new(ui: &Ui, frame: Option<&'a eframe::Frame>, rect: Rect) -> Self {
        #[cfg(target_os = "macos")]
        let controls_width = if ui.input(|i| i.viewport().fullscreen.unwrap_or(false)) {
            // In full screen AppKit presents its own title bar on demand.
            0.
        } else {
            native_controls_width(ui.ctx(), frame, rect)
        };
        #[cfg(not(target_os = "macos"))]
        let controls_width = 0.;

        // Register the background before any toolbar controls. They get first
        // refusal on clicks, and none of this region covers the native buttons.
        let background = (controls_width > 0.).then(|| {
            let mut drag_rect = rect;
            drag_rect.min.x += controls_width;
            ui.interact(
                drag_rect,
                ui.make_persistent_id("window_titlebar"),
                Sense::CLICK,
            )
        });
        Self {
            controls_width,
            background,
            frame,
        }
    }

    pub fn handle_input(self, controls: &[Rect]) {
        let Some(response) = self.background else {
            return;
        };
        let ctx = &response.ctx;
        // Ignore egui's expanded hit area and keep disabled controls inert.
        let draggable =
            |pos| response.rect.contains(pos) && !controls.iter().any(|r| r.contains(pos));
        if response.double_clicked_by(Primary)
            && response.interact_pointer_pos().is_some_and(draggable)
        {
            // egui-winit only reads the macOS zoom state on startup. A manual
            // resize or Option-click on the green button can change it later.
            let maximized = self
                .frame
                .and_then(eframe::Frame::winit_window)
                .map_or_else(
                    || ctx.input(|i| i.viewport().maximized.unwrap_or(false)),
                    |w| w.is_maximized(),
                );
            ctx.send_viewport_cmd(ViewportCommand::Maximized(!maximized));
        } else if let Some((origin, command)) = ctx.input(drag_command)
            && draggable(origin)
            && response.enabled()
            && ctx.layer_id_at(origin) == Some(response.layer_id)
        {
            ctx.send_viewport_cmd(command);
        }
    }
}

fn drag_command(input: &egui::InputState) -> Option<(Pos2, ViewportCommand)> {
    if !input.pointer.primary_pressed() {
        return None;
    }
    // AppKit expects the original mouse-down, before the first move.
    if input.pointer.primary_down() {
        return Some((input.pointer.press_origin()?, ViewportCommand::StartDrag));
    }
    // If the whole gesture arrived between paints, AppKit can no longer
    // start a drag. Apply its displacement once, using the press for hit testing.
    if input.pointer.button_clicked(Primary) {
        return None;
    }
    let mut points = input.events.iter().rev().filter_map(|event| match event {
        egui::Event::PointerButton {
            button: Primary,
            pos,
            ..
        } => Some(*pos),
        _ => None,
    });
    let end = points.next()?;
    let start = points.next()?;
    let position = input.viewport().outer_rect?.min + (end - start);
    Some((start, ViewportCommand::OuterPosition(position)))
}

#[cfg(target_os = "macos")]
fn native_controls_width(ctx: &egui::Context, frame: Option<&eframe::Frame>, rect: Rect) -> f32 {
    use wgpu::rwh::HasWindowHandle as _;

    let margin = if rect.width() < 1000. { 14. } else { 18. };
    let zoom = ctx.zoom_factor();
    // AppKit lays the title bar out again when the window is resized. Position
    // first, then measure the entire group including its symmetric margins.
    if let Some(frame) = frame {
        frame.set_traffic_lights_position(ctx, rect.y_range(), margin);
        if let Ok(handle) = frame.window_handle()
            && let Some(metrics) = eframe::WindowChromeMetrics::from_window_handle(&handle.as_raw())
        {
            return metrics.traffic_lights_size.x / zoom;
        }
    }
    // Standard native span (three 14 pt buttons with two 6 pt gaps).
    2. * margin + 54. / zoom
}
