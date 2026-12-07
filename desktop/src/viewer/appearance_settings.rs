use super::Viewer;
use crate::appearance::{AccentColor, AppearanceMode, AppearancePreferences};
use crate::preferences::Preferences;
use crate::updates::{PROJECT_URL, VERSION};
use crate::worker::Input;
use gpui_kit::component::button::{Button, ButtonVariants};
use gpui_kit::component::scroll::ScrollableElement as _;
use gpui_kit::component::slider::{SliderEvent, SliderValue};
use gpui_kit::component::{Icon, IconName, h_flex, v_flex};
use gpui_kit::prelude::*;
use gpui_kit::*;
use osserein_components::{
    OssereinSlider, OssereinSwitch, OssereinTabs, OssereinText, SliderState, TabsVariant, separator,
};
use osserein_core::Space;
use std::sync::{Arc, LazyLock};

static BATCH3D_LOGO: LazyLock<Arc<Image>> = LazyLock::new(|| {
    Arc::new(Image::from_bytes(
        ImageFormat::Svg,
        include_bytes!("../../../icons/batch3d-windows.svg").to_vec(),
    ))
});

const MODES: [(AppearanceMode, &str); 3] = [
    (AppearanceMode::Light, "Light"),
    (AppearanceMode::Dark, "Dark"),
    (AppearanceMode::System, "System"),
];

fn transparency_percent(appearance: &AppearancePreferences) -> f32 {
    ((1. - appearance.viewport_opacity) * 100.).round()
}

pub(super) fn transparency_slider(
    appearance: &AppearancePreferences,
    window: &mut Window,
    cx: &mut Context<Viewer>,
) -> Entity<SliderState> {
    let slider = cx.new(|_| {
        SliderState::new()
            .min(0.)
            .max(100.)
            .step(1.)
            .default_value(transparency_percent(appearance))
    });
    cx.subscribe_in(
        &slider,
        window,
        |viewer, _, event: &SliderEvent, window, cx| {
            if let SliderEvent::Change(SliderValue::Single(percent)) = event {
                viewer.change_appearance(window, cx, |appearance| {
                    appearance.viewport_opacity = (100. - percent.round()) / 100.;
                });
            }
        },
    )
    .detach();
    slider
}

impl Viewer {
    pub(super) fn appearance_panel(&self, cx: &mut Context<Self>) -> AnyElement {
        let preferences = Preferences::get(cx);
        let appearance = preferences.appearance;
        let behavior = preferences.behavior;
        let save_password = preferences.sftp.save_password;
        let modes = OssereinTabs::new("appearance-mode")
            .labels(MODES.map(|(_, label)| label))
            .descriptions([
                "Light appearance",
                "Dark appearance",
                "Follow system appearance",
            ])
            .variant(TabsVariant::Segmented)
            .fill_width()
            .selection(MODES.iter().position(|(mode, _)| *mode == appearance.mode))
            .on_select(cx.listener(|viewer, index: &usize, window, cx| {
                viewer
                    .change_appearance(window, cx, |appearance| appearance.mode = MODES[*index].0);
            }));

        let swatches = AccentColor::ALL
            .into_iter()
            .enumerate()
            .map(|(index, accent)| {
                let selected = accent == appearance.accent;
                let swatch = h_flex()
                    .size(px(24.))
                    .rounded_full()
                    .justify_center()
                    .bg(accent.swatch())
                    .when(selected, |circle| {
                        circle.child(Icon::new(IconName::Check).size(px(15.)).text_color(white()))
                    });
                Button::new(("appearance-accent", index))
                    .ghost()
                    .size(px(32.))
                    .px_0()
                    .rounded(px(16.))
                    .toggled(selected)
                    .tooltip(accent.label())
                    .accessibility_label(format!("{} accent color", accent.label()))
                    .child(swatch)
                    .on_click(cx.listener(move |viewer, _, window, cx| {
                        viewer
                            .change_appearance(window, cx, |appearance| appearance.accent = accent);
                    }))
            });

        let behavior_switches = v_flex().w_full().gap(Space::XS).children([
            OssereinSwitch::new("auto-snap-camera", "Automatically snap to scene cameras")
                .checked(behavior.auto_snap_camera)
                .on_change(cx.listener(|viewer, checked, _, cx| {
                    Preferences::update(cx, |prefs| prefs.behavior.auto_snap_camera = *checked);
                    viewer.workers.input(Input::AutoSnapCamera(*checked));
                    cx.notify();
                })),
            OssereinSwitch::new("auto-fit-scene", "Fit scene when opening a file")
                .checked(behavior.auto_fit_scene)
                .on_change(cx.listener(|viewer, checked, _, cx| {
                    Preferences::update(cx, |prefs| prefs.behavior.auto_fit_scene = *checked);
                    viewer.workers.input(Input::AutoFitScene(*checked));
                    cx.notify();
                })),
            OssereinSwitch::new("auto-load-folder", "Load first file when opening a folder")
                .checked(behavior.auto_load_folder)
                .on_change(cx.listener(|_, checked, _, cx| {
                    Preferences::update(cx, |prefs| prefs.behavior.auto_load_folder = *checked);
                    cx.notify();
                })),
            OssereinSwitch::new("save-sftp-password", "Save SFTP password (plain text)")
                .checked(save_password)
                .tooltip("Store the password in plain text in settings.json")
                .on_change(cx.listener(|viewer, checked, _, cx| {
                    let entered = if *checked {
                        viewer.remote.read(cx).entered_password(cx).to_string()
                    } else {
                        String::new()
                    };
                    Preferences::update(cx, |prefs| {
                        prefs.sftp.save_password = *checked;
                        prefs.sftp.remember_password(entered);
                    });
                    cx.notify();
                })),
        ]);

        let page = v_flex()
            .id("appearance-page-scroll")
            .flex_1()
            .min_h_0()
            .w_full()
            .pr(Space::MD)
            .gap(Space::XXS)
            .overflow_y_scrollbar()
            .child(
                h_flex()
                    .gap(Space::SM)
                    .child(
                        div()
                            .flex_shrink_0()
                            .child(OssereinText::caption("Color mode")),
                    )
                    .child(div().flex_1().min_w_0().child(modes)),
            )
            .child(
                h_flex()
                    .gap(Space::SM)
                    .child(
                        div()
                            .flex_shrink_0()
                            .child(OssereinText::caption("Accent color")),
                    )
                    .child(
                        h_flex()
                            .flex_1()
                            .min_w_0()
                            .flex_wrap()
                            .gap(Space::XS)
                            .children(swatches),
                    ),
            )
            .child(div().pt(Space::XXS).child(separator()))
            .child(
                v_flex()
                    .gap(Space::XS)
                    .child(
                        h_flex()
                            .justify_between()
                            .child(OssereinText::caption("Viewport glass transparency"))
                            .child(OssereinText::secondary(format!(
                                "{}%",
                                transparency_percent(&appearance)
                            ))),
                    )
                    .child(
                        OssereinSlider::new(&self.transparency_slider)
                            .label("Viewport glass transparency, percent"),
                    ),
            )
            .child(div().pt(Space::XXS).child(separator()))
            .child(OssereinText::subheading("Behavior"))
            .child(behavior_switches);

        let footer = v_flex()
            .flex_shrink_0()
            .items_center()
            .pt(Space::XS)
            .gap(Space::XXS)
            .child(img(BATCH3D_LOGO.clone()).size(Space::XL))
            .child(OssereinText::caption(format!("v{VERSION}")))
            .child(
                Button::new("project-github")
                    .ghost()
                    .compact()
                    .size(Space::XL)
                    .px_0()
                    .icon(Icon::empty().path("icons/github.svg"))
                    .accessibility_label("Open Batch3D on GitHub")
                    .on_click(|_, _, cx| cx.open_url(PROJECT_URL)),
            );

        v_flex()
            .size_full()
            .child(page)
            .child(footer)
            .into_any_element()
    }
}
