use super::*;
use crate::tests::{settle, snapshot};
use egui::{Context, Event, FullOutput, OutputCommand};

fn workspace() -> (App, Context) {
    let ctx = Context::default();
    configure(&ctx);
    let mut app = App::default();
    app.access = Access::Granted;
    app.pending_scan_result = Some(snapshot());
    settle(&mut app, &ctx);
    (app, ctx)
}

fn frame(app: &mut App, ctx: &Context, events: Vec<Event>) -> FullOutput {
    let input = egui::RawInput {
        screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(900., 600.))),
        events,
        ..Default::default()
    };
    let mut out = ctx.run_ui(input, |ui| app.ui_root(ui));
    out.textures_delta.clear();
    out
}

fn click(app: &mut App, ctx: &Context, pos: Pos2) {
    for pressed in [true, false] {
        frame(
            app,
            ctx,
            vec![
                Event::PointerMoved(pos),
                Event::PointerButton {
                    pos,
                    button: egui::PointerButton::Primary,
                    pressed,
                    modifiers: Modifiers::NONE,
                },
            ],
        );
    }
}

fn key(key: Key, modifiers: Modifiers) -> Event {
    Event::Key {
        key,
        physical_key: None,
        pressed: true,
        repeat: false,
        modifiers,
    }
}

fn tile_id(app: &App, name: &str) -> NodeId {
    app.ui_scene
        .as_ref()
        .unwrap()
        .tiles
        .values()
        .find(|tile| tile.name() == name)
        .unwrap()
        .id
}

#[test]
fn selecting_a_row_or_a_tile_keeps_the_map_still_and_copies_the_right_path() {
    let (mut app, ctx) = workspace();
    let bounds = app.canvas_rect.unwrap();
    let output = frame(&mut app, &ctx, vec![]);
    let row = output
        .shapes
        .iter()
        .find_map(|shape| match &shape.shape {
            egui::Shape::Text(text) if text.galley.text() == "b" && text.pos.x > bounds.right() => {
                Some(text.pos + text.galley.rect.center().to_vec2())
            }
            _ => None,
        })
        .unwrap();
    click(&mut app, &ctx, row);
    assert_eq!(app.selected, Some(tile_id(&app, "b")));
    let path = app
        .selected_tile()
        .unwrap()
        .path
        .to_string_lossy()
        .into_owned();
    let output = frame(&mut app, &ctx, vec![Event::Copy]);
    assert!(
        output
            .platform_output
            .commands
            .iter()
            .any(|cmd| matches!(cmd,OutputCommand::CopyText(text) if *text==path))
    );
    frame(&mut app, &ctx, vec![key(Key::Escape, Modifiers::NONE)]);
    assert!(app.notice.is_none());
    let scene = app.ui_scene.as_ref().unwrap();
    let a = tile_id(&app, "a");
    let center = map::screen_rect(scene.tiles[&a].rect, scene, bounds).center();
    click(&mut app, &ctx, center);
    assert_eq!(app.selected, Some(a));
    frame(&mut app, &ctx, vec![key(Key::Escape, Modifiers::NONE)]);
    assert_eq!(app.selected, None);
    assert_eq!(app.canvas_rect, Some(bounds));
}

#[test]
fn find_opens_the_sidebar_and_keeps_file_shortcuts_out_of_the_editor() {
    let (mut app, ctx) = workspace();
    app.view.sidebar_hidden = true;
    app.selected = Some(tile_id(&app, "b"));
    frame(&mut app, &ctx, vec![key(Key::F, Modifiers::COMMAND)]);
    assert!(!app.view.sidebar_hidden);
    assert!(ctx.text_edit_focused());
    frame(
        &mut app,
        &ctx,
        vec![key(Key::Backspace, Modifiers::COMMAND), Event::Copy],
    );
    assert!(app.trash_rx.is_none() && app.notice.is_none());
    let a = tile_id(&app, "a");
    let path = app.ui_scene.as_ref().unwrap().tiles[&a]
        .path
        .to_string_lossy()
        .to_uppercase();
    frame(&mut app, &ctx, vec![Event::Text(format!(" {path} "))]);
    assert_eq!(app.selected, None);
    assert_eq!(app.view.matches.as_deref(), Some([a].as_slice()));
    frame(&mut app, &ctx, vec![key(Key::Enter, Modifiers::NONE)]);
    assert_eq!(app.selected, Some(a));
    assert!(!ctx.text_edit_focused());
    frame(&mut app, &ctx, vec![key(Key::F, Modifiers::COMMAND)]);
    frame(&mut app, &ctx, vec![Event::Text("没有此目录".into())]);
    assert_eq!(app.view.search, "没有此目录");
    assert_eq!(app.view.matches.as_deref(), Some([].as_slice()));
    frame(&mut app, &ctx, vec![key(Key::Escape, Modifiers::NONE)]);
    assert!(app.view.search.is_empty() && app.view.matches.is_none());
}

#[test]
fn rankings_and_filtered_results_follow_rescans_and_metric_switches() {
    let (mut app, ctx) = workspace();
    let a = tile_id(&app, "a");
    let b = tile_id(&app, "b");
    app.view.search = "DISK".into();
    let mut updated = snapshot();
    updated.files.last_mut().unwrap().size = 20_000;
    app.pending_scan_result = Some(updated);
    settle(&mut app, &ctx);
    assert_eq!(app.view.ranking.as_deref(), Some([b, a].as_slice()));
    assert_eq!(app.view.matches, app.view.ranking);
    app.set_layout_mode(LayoutMode::FileCount);
    settle(&mut app, &ctx);
    assert_eq!(app.view.ranking.as_deref(), Some([a, b].as_slice()));
    assert_eq!(app.view.matches, app.view.ranking);
}

#[test]
fn search_reaches_beyond_the_top_hundred_and_ties_have_a_stable_order() {
    let (mut app, _ctx) = workspace();
    let scene = app.ui_scene.as_mut().unwrap();
    let mut tile = scene.tiles.values().next().unwrap().clone();
    scene.tiles.clear();
    for i in (0..200).rev() {
        tile.id = NodeId(i);
        tile.path = format!("/磁盘/Données/目录{i}").into();
        scene.tiles.insert(tile.id, tile.clone());
    }
    assert_eq!(
        sidebar::largest(scene, ""),
        (0..100).map(NodeId).collect::<Vec<_>>()
    );
    assert_eq!(
        sidebar::largest(scene, "DONNÉES/目录181"),
        vec![NodeId(181)]
    );
}

#[test]
fn unchanged_files_still_refresh_scan_details_and_clear_partial_status() {
    let (mut app, ctx) = workspace();
    let generation = app.ui_scene.as_ref().unwrap().generation;
    let mut updated = snapshot();
    updated.elapsed = Duration::from_secs(9);
    updated.skipped = 17;
    updated.errors = vec!["跳过的路径".into()];
    app.pending_scan_result = Some(updated);
    settle(&mut app, &ctx);
    let stats = app.stats.as_ref().unwrap();
    assert_eq!(stats.elapsed, Duration::from_secs(9));
    assert_eq!(stats.skipped, 17);
    assert_eq!(stats.errors, ["跳过的路径"]);
    assert_eq!(app.ui_scene.as_ref().unwrap().generation, generation);

    app.partial_scan = true;
    app.selected = Some(tile_id(&app, "a"));
    frame(
        &mut app,
        &ctx,
        vec![key(Key::Backspace, Modifiers::COMMAND)],
    );
    assert!(app.trash_rx.is_none());
    app.pending_scan_result = Some(snapshot());
    settle(&mut app, &ctx);
    assert!(!app.partial_scan);
    assert!(app.selected.is_none());
    assert_ne!(app.ui_scene.as_ref().unwrap().generation, generation);
}

#[test]
fn arrows_follow_the_ranking_and_search_glass_focuses_the_full_field() {
    let (mut app, ctx) = workspace();
    let ranks = app.view.ranking.clone().unwrap();
    for (key_code, index) in [
        (Key::ArrowDown, 0),
        (Key::ArrowDown, 1),
        (Key::ArrowDown, 1),
        (Key::ArrowUp, 0),
    ] {
        frame(&mut app, &ctx, vec![key(key_code, Modifiers::NONE)]);
        assert_eq!(app.selected, Some(ranks[index]));
    }
    let search = ctx
        .read_response(egui::Id::unique("search_tiles"))
        .unwrap()
        .rect;
    assert!(search.height() >= 33.);
    let output = frame(&mut app, &ctx, vec![]);
    let hint = output
        .shapes
        .iter()
        .find_map(|shape| match &shape.shape {
            egui::Shape::Text(text) if text.galley.text() == "搜索图块名称或路径" => {
                Some(text.galley.rect.translate(text.pos.to_vec2()))
            }
            _ => None,
        })
        .unwrap();
    assert!(hint.left() >= search.left() + 28. && (hint.center().y - search.center().y).abs() < 3.);
    click(&mut app, &ctx, search.left_center() + vec2(15., 0.));
    assert!(ctx.text_edit_focused());
}

#[test]
fn minimum_window_keeps_the_selection_visible_when_hiding_and_restoring_panels() {
    let (mut app, ctx) = workspace();
    let selected = Some(tile_id(&app, "a"));
    app.selected = selected;
    let screen = Rect::from_min_size(Pos2::ZERO, vec2(860., 560.));
    let mut draw = |events: Vec<Event>| {
        let input = egui::RawInput {
            screen_rect: Some(screen),
            events,
            ..Default::default()
        };
        let mut out = ctx.run_ui(input, |ui| app.ui_root(ui));
        out.textures_delta.clear();
        assert_eq!(app.selected, selected);
        (
            app.canvas_rect.unwrap(),
            app.view.labels_hidden,
            app.view.sidebar_hidden,
        )
    };
    let original = draw(vec![]);
    assert_eq!(original.0, Workspace::new(screen, false).canvas);
    for (x, labels, sidebar) in [
        (789., true, false),
        (829., true, true),
        (789., false, true),
        (829., false, false),
    ] {
        let pos = pos2(x, 28.);
        for pressed in [true, false] {
            draw(vec![
                Event::PointerMoved(pos),
                Event::PointerButton {
                    pos,
                    button: egui::PointerButton::Primary,
                    pressed,
                    modifiers: Modifiers::NONE,
                },
            ]);
        }
        assert_eq!(
            draw(vec![]),
            (Workspace::new(screen, sidebar).canvas, labels, sidebar)
        );
    }
    assert_eq!(draw(vec![]), original);
}
