use super::{CameraControl, Viewer};
use crate::preferences::Preferences;
use crate::view_preferences::CameraEdit;
use crate::worker::Input;
use batch3d_renderer::ViewPreset;
use gpui_kit::component::button::{Button, ButtonVariants};
use gpui_kit::component::input::{InputEvent, InputState};
use gpui_kit::component::scroll::ScrollableElement as _;
use gpui_kit::component::slider::{SliderEvent, SliderValue};
use gpui_kit::component::{ActiveTheme as _, IconName, h_flex, v_flex};
use gpui_kit::prelude::*;
use gpui_kit::*;
use osserein_components::{
    MenuEntry, OssereinButton, OssereinInput, OssereinSlider, OssereinTabs, OssereinText,
    SliderState, TabsVariant, TextTone, dropdown_button, text_state,
};
use osserein_core::{Radius, Space};

const PRESETS: [(ViewPreset, &str); 7] = [
    (ViewPreset::Free, "Free"),
    (ViewPreset::PositiveX, "+X"),
    (ViewPreset::NegativeX, "−X"),
    (ViewPreset::PositiveY, "+Y"),
    (ViewPreset::NegativeY, "−Y"),
    (ViewPreset::PositiveZ, "+Z"),
    (ViewPreset::NegativeZ, "−Z"),
];

pub(super) struct LensFields {
    inputs: [Entity<InputState>; 3],
    slider: Entity<SliderState>,
    source: [f32; 3],
}

impl LensFields {
    pub(super) fn new(source: [f32; 3], window: &mut Window, cx: &mut Context<Viewer>) -> Self {
        let inputs = source.map(|value| {
            let field = text_state("", window, cx);
            field.update(cx, |field, cx| {
                field.set_value(value.to_string(), window, cx)
            });
            cx.subscribe_in(
                &field,
                window,
                |v, _, event: &InputEvent, _, cx| match event {
                    InputEvent::Change => cx.notify(),
                    InputEvent::PressEnter { .. } => v.apply_lens(cx),
                    _ => {}
                },
            )
            .detach();
            field
        });
        let slider = cx.new(|_| {
            SliderState::new()
                .min(1.)
                .max(179.)
                .step(1.)
                .default_value(source[0])
        });
        cx.subscribe_in(&slider, window, |v, _, event: &SliderEvent, window, cx| {
            if let SliderEvent::Change(SliderValue::Single(fov)) = event {
                v.camera_fields.inputs[0].update(cx, |field, cx| {
                    field.set_value(fov.to_string(), window, cx);
                });
                v.edit_camera(CameraEdit::Lens([*fov, v.lens[1], v.lens[2]]), cx);
                cx.notify();
            }
        })
        .detach();
        Self {
            inputs,
            slider,
            source,
        }
    }

    fn number(&self, index: usize, cx: &App) -> Option<f32> {
        self.inputs[index]
            .read(cx)
            .value()
            .trim()
            .parse::<f32>()
            .ok()
            .filter(|n| n.is_finite())
    }

    fn values(&self, cx: &App) -> Result<[f32; 3], (usize, &'static str)> {
        let fov = self
            .number(0, cx)
            .filter(|v| (1. ..=179.).contains(v))
            .ok_or((0, "Enter a field of view from 1° to 179°."))?;
        let near = self
            .number(1, cx)
            .filter(|v| *v > 0.)
            .ok_or((1, "Near clip must be positive."))?;
        let far = self
            .number(2, cx)
            .filter(|v| *v > near)
            .ok_or((2, "Far clip must be greater than near clip."))?;
        Ok([fov, near, far])
    }

    fn sync(&mut self, lens: [f32; 3], window: &mut Window, cx: &mut App) {
        // Merge camera resets and script changes without replacing a field mid-edit.
        for (index, value) in lens.into_iter().enumerate() {
            let previous = self.source[index];
            if previous != value && self.number(index, cx) == Some(previous) {
                self.inputs[index].update(cx, |field, cx| {
                    field.set_value(value.to_string(), window, cx)
                });
            }
        }
        self.source = lens;
        if let Some(fov) = self.number(0, cx).filter(|v| (1. ..=179.).contains(v))
            && self.slider.read(cx).value() != SliderValue::Single(fov)
        {
            self.slider
                .update(cx, |slider, cx| slider.set_value(fov, window, cx));
        }
    }
}

impl Viewer {
    pub(super) fn viewport_menu(&self, cx: &mut Context<Self>) -> Option<AnyElement> {
        let (position, hit) = self.surface_menu.as_ref()?;
        let hit = hit.as_ref()?;
        let ticket = self.loaded;
        Some(
            deferred(
                anchored()
                    .position(*position)
                    .snap_to_window_with_margin(Space::SM)
                    .child(
                        v_flex()
                            .id("surface-menu")
                            .relative()
                            .occlude()
                            .p(Space::XS)
                            .border_1()
                            .border_color(cx.theme().border)
                            .rounded(Radius::MD)
                            .shadow_md()
                            .child(self.frosted_backdrop(Radius::MD, cx))
                            .on_mouse_down_out(cx.listener(|v, _, _, cx| {
                                v.surface_menu = None;
                                cx.notify();
                            }))
                            .when_some(hit.camera.clone(), |menu, id| {
                                menu.child(
                                    Button::new("use-scene-camera")
                                        .label("Use this camera")
                                        .compact()
                                        .ghost()
                                        .on_click(cx.listener(move |v, _, _, cx| {
                                            v.surface_menu = None;
                                            v.workers.input(Input::Calibrate(ticket, id.clone()));
                                            cx.notify();
                                        })),
                                )
                            })
                            .when_some(hit.surface, |menu, point| {
                                menu.child(
                                    Button::new("rotation-center")
                                        .label("Set rotation center")
                                        .compact()
                                        .ghost()
                                        .on_click(cx.listener(move |v, _, _, cx| {
                                            v.surface_menu = None;
                                            v.workers.input(Input::CenterOn(ticket, point));
                                            cx.notify();
                                        })),
                                )
                            }),
                    ),
            )
            .into_any_element(),
        )
    }

    pub(super) fn edit_camera(&mut self, edit: CameraEdit, cx: &mut Context<Self>) {
        Preferences::update(cx, |p| p.camera.edit(edit));
        self.workers.input(Input::CameraEdit(edit));
    }

    fn apply_lens(&mut self, cx: &mut Context<Self>) {
        if let Ok(lens) = self.camera_fields.values(cx) {
            self.edit_camera(CameraEdit::Lens(lens), cx);
        }
        cx.notify();
    }

    fn lens_section(&self, cx: &mut Context<Self>) -> AnyElement {
        let lens = &self.camera_fields;
        let values = lens.values(cx);
        let error = values.as_ref().err().copied();
        let field = |index| {
            OssereinInput::new(&lens.inputs[index])
                .invalid(error.is_some_and(|(field, _)| field == index))
        };
        let clip = |label, index| {
            v_flex()
                .flex_1()
                .min_w_0()
                .gap(Space::XS)
                .child(OssereinText::caption(label))
                .child(field(index))
        };
        v_flex()
            .gap(Space::SM)
            .child(OssereinText::subheading("Lens"))
            .child(
                h_flex()
                    .justify_between()
                    .gap(Space::SM)
                    .child(OssereinText::caption("Vertical FOV (°)"))
                    .child(div().w(px(88.)).child(field(0))),
            )
            .child(OssereinSlider::new(&lens.slider).label("Vertical field of view"))
            .child(
                h_flex()
                    .gap(Space::SM)
                    .child(clip("Near clip", 1))
                    .child(clip("Far clip", 2)),
            )
            .when_some(error, |section, (_, message)| {
                section.child(OssereinText::caption(message).tone(TextTone::Danger))
            })
            .child(
                h_flex().justify_end().child(
                    OssereinButton::new("apply-camera-lens", "Apply lens")
                        .compact()
                        .disabled(values.is_err() || values.ok() == Some(self.lens))
                        .on_click(cx.listener(|v, _, _, cx| v.apply_lens(cx))),
                ),
            )
            .into_any_element()
    }

    pub(super) fn camera_panel(
        &mut self,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        self.camera_fields.sync(self.lens, window, cx);
        let projection = OssereinTabs::new("camera-projection")
            .labels(["Perspective", "Orthographic"])
            .variant(TabsVariant::Segmented)
            .fill_width()
            .selected(usize::from(self.orthographic))
            .on_select(cx.listener(|v, index, _, cx| {
                v.edit_camera(CameraEdit::Projection(*index == 1), cx)
            }));
        let rotation = OssereinTabs::new("camera-rotation")
            .labels(["Orbit", "Arcball"])
            .variant(TabsVariant::Segmented)
            .fill_width()
            .selected(usize::from(self.camera_control == CameraControl::Arcball))
            .on_select(cx.listener(|v, index, _, cx| {
                let control = if *index == 0 {
                    CameraControl::Orbit
                } else {
                    CameraControl::Arcball
                };
                if v.camera_control != control {
                    v.edit_camera(CameraEdit::Control(control), cx);
                }
            }));
        let presets =
            OssereinTabs::new("camera-view-preset")
                .labels(PRESETS.map(|(_, label)| label))
                .variant(TabsVariant::Segmented)
                .fill_width()
                .selection(PRESETS.iter().position(|(preset, _)| {
                    self.observation.is_none() && *preset == self.view_preset
                }))
                .on_select(cx.listener(|v, index: &usize, _, cx| {
                    v.edit_camera(CameraEdit::Preset(PRESETS[*index].0), cx);
                }));
        let mut page = v_flex().w_full().gap(Space::MD);
        if let Some(meta) = self.metadata.as_ref().filter(|m| !m.cameras.is_empty()) {
            let generation = self.loaded;
            let mut cameras = vec![MenuEntry::action(
                "Default 3D",
                cx.listener(|v, _, _, cx| v.edit_camera(CameraEdit::Reset, cx)),
            )];
            for camera in &meta.cameras {
                let id = camera.id.clone();
                cameras.push(MenuEntry::action(
                    id.clone(),
                    cx.listener(move |v, _, _, _| {
                        v.workers.input(Input::Calibrate(generation, id.clone()));
                    }),
                ));
            }
            page = page.child(
                v_flex()
                    .gap(Space::XS)
                    .child(OssereinText::caption("Scene camera"))
                    .child(dropdown_button(
                        "scene-cameras",
                        format!("{} ▾", self.observation.as_deref().unwrap_or("Default 3D")),
                        cameras,
                    )),
            );
        }
        page = page
            .child(
                v_flex()
                    .gap(Space::XS)
                    .child(OssereinText::caption("Projection"))
                    .child(projection),
            )
            .child(
                v_flex()
                    .gap(Space::XS)
                    .child(OssereinText::caption("Rotation"))
                    .child(rotation),
            )
            .child(
                v_flex()
                    .gap(Space::XS)
                    .child(OssereinText::caption("View preset"))
                    .child(presets),
            )
            .child(
                h_flex()
                    .flex_wrap()
                    .gap(Space::XS)
                    .child(
                        OssereinButton::new(
                            "camera-fit",
                            if !self.selected_ids.is_empty() {
                                "Focus selection"
                            } else {
                                "Fit scene"
                            },
                        )
                        .compact()
                        .icon(IconName::Frame)
                        .tooltip("Frame the selection or the whole scene (F)")
                        .on_click(cx.listener(|v, _, _, _| v.focus_objects(true))),
                    )
                    .child(
                        OssereinButton::new("camera-reset", "Reset camera")
                            .compact()
                            .ghost()
                            .icon(IconName::RotateCw)
                            .on_click(
                                cx.listener(|v, _, _, cx| v.edit_camera(CameraEdit::Reset, cx)),
                            ),
                    ),
            )
            .child(div().w_full().h(px(1.)).bg(cx.theme().border))
            .child(self.lens_section(cx));
        div()
            .id("camera-settings-scroll")
            .size_full()
            .overflow_y_scrollbar()
            .child(page)
            .into_any_element()
    }
}
