#![cfg_attr(all(windows, not(debug_assertions)), windows_subsystem = "windows")]

#[cfg(windows)]
mod app_icon;
mod appearance;
mod batch_slice;
mod browser;
mod capture;
mod dialog;
mod empty_state;
mod file_controls;
mod file_table;
mod inspector;
mod lighting;
mod material;
mod preferences;
mod remote;
mod scene;
mod scripting;
mod updates;
mod view_preferences;
mod viewer;
mod worker;

use gpui_kit::prelude::*;
use gpui_kit::*;
use std::path::PathBuf;

fn main() {
    let paths: Vec<_> = std::env::args_os().skip(1).map(PathBuf::from).collect();
    gpui_kit::application()
        .with_assets(gpui_kit::assets::AllAssets)
        .run(move |cx: &mut App| {
            gpui_kit::init(cx);
            osserein_platform::install_glass(cx);
            preferences::init(cx);
            let options = osserein_platform::with_glass(osserein_platform::app_window_options(
                "Batch3D", 1200., 780., cx,
            ));
            let (window, _) = gpui_kit::open_window(options, cx, move |window, cx| {
                #[cfg(windows)]
                app_icon::install(window);
                appearance::install(window, cx);
                cx.new(move |cx| viewer::Viewer::new(paths, window, cx))
            })
            .expect("Cannot open Batch3D window");
            updates::check_on_startup(window, cx);
            cx.on_window_closed(|cx, _| {
                if cx.windows().is_empty() {
                    cx.quit();
                }
            })
            .detach();
            cx.activate(true);
        });
}
