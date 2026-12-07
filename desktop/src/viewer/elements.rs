use super::Viewer;
use batch3d_renderer::Kind;
use gpui_kit::assets::IconName;
use gpui_kit::base::{Checkbox, CheckboxIndicator, CheckboxState};
use gpui_kit::component::slider::{SliderEvent, SliderValue};
use gpui_kit::component::{ActiveTheme as _, Icon, h_flex, v_flex};
use gpui_kit::prelude::*;
use gpui_kit::*;
use osserein_components::{OssereinSlider, OssereinText, SliderState};
use osserein_core::{Radius, Space};

pub(super) fn visibility_checkbox(
    index: usize,
    label: &str,
    ids: &[String],
    visible: usize,
    generation: u64,
    leaf: bool,
    cx: &mut Context<Viewer>,
) -> impl IntoElement + use<> {
    let state = if visible == 0 {
        CheckboxState::Unchecked
    } else if visible == ids.len() {
        CheckboxState::Checked
    } else {
        CheckboxState::Indeterminate
    };
    let mark = match state {
        CheckboxState::Checked => Some(IconName::Check),
        CheckboxState::Indeterminate => Some(IconName::Minus),
        CheckboxState::Unchecked => None,
    };
    let theme = cx.theme();
    let focus = theme.ring;
    let indicator = CheckboxIndicator::new()
        .state(state)
        .size(Space::LG)
        .flex()
        .items_center()
        .justify_center()
        .rounded(Radius::SM)
        .border_1()
        .border_color(theme.input)
        .bg(theme.input_background())
        .when_some(mark, |square, mark| {
            square.bg(theme.primary).border_color(theme.primary).child(
                Icon::new(mark)
                    .size(Space::MD)
                    .text_color(theme.primary_foreground),
            )
        });
    let owner = cx.weak_entity();
    let ids = ids.to_vec();
    Checkbox::new(("visibility", index))
        .state(state)
        .accessibility_label(format!("{label} visibility"))
        .size(Space::XL)
        .flex_shrink_0()
        .flex()
        .items_center()
        .justify_center()
        .rounded(Radius::SM)
        .focus_visible(move |style| style.border_1().border_color(focus))
        .child(indicator)
        .on_change(move |state, _, _, cx| {
            let _ = owner.update(cx, |viewer, cx| {
                if leaf && viewer.selected_ids.contains(&ids[0]) && viewer.selected_ids.len() > 1 {
                    let selection: Vec<_> = viewer.selected_ids.iter().cloned().collect();
                    viewer.edit_visibility(
                        generation,
                        &selection,
                        state == CheckboxState::Checked,
                        cx,
                    );
                } else {
                    viewer.edit_visibility(generation, &ids, state == CheckboxState::Checked, cx);
                }
            });
        })
}

#[derive(IntoElement)]
pub(super) struct ElementSize {
    id: String,
    generation: u64,
    size: f32,
    label: String,
    viewer: WeakEntity<Viewer>,
}

fn size_slider(size: f32) -> SliderState {
    SliderState::new()
        .min(size.min(1.))
        .max(size.ceil().max(20.))
        .step(0.5)
        .default_value(size)
}

impl ElementSize {
    pub(super) fn new(
        id: &str,
        label: &str,
        generation: u64,
        kind: Kind,
        size: f32,
        cx: &Context<Viewer>,
    ) -> Self {
        let property = if kind == Kind::Points {
            "point size"
        } else {
            "line width"
        };
        Self {
            id: id.into(),
            generation,
            size,
            label: format!("{label} {property}"),
            viewer: cx.weak_entity(),
        }
    }
}

impl RenderOnce for ElementSize {
    fn render(self, window: &mut Window, cx: &mut App) -> impl IntoElement {
        let id = self.id;
        let generation = self.generation;
        let size = self.size;
        let key = ElementId::NamedInteger(format!("element-size/{id}").into(), generation);
        let slider = window.use_keyed_state(key, cx, |_, cx| {
            let viewer = self.viewer;
            cx.subscribe_self(move |_, event: &SliderEvent, cx| {
                if let SliderEvent::Change(SliderValue::Single(size)) = event {
                    let _ = viewer.update(cx, |view, cx| {
                        view.edit_selected_size(generation, &id, *size, cx);
                    });
                }
            })
            .detach();
            size_slider(size)
        });
        // A script can change the same object's size.
        if slider.read(cx).value() != SliderValue::Single(size) {
            slider.update(cx, |state, cx| {
                if size < state.min_value() || size > state.max_value() {
                    *state = size_slider(size);
                    cx.notify();
                } else {
                    state.set_value(size, window, cx);
                }
            });
        }
        OssereinSlider::new(&slider).label(self.label)
    }
}

impl Viewer {
    pub(super) fn selection_controls(
        &self,
        meta: &crate::worker::Metadata,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        let ids: Vec<_> = meta
            .paths
            .iter()
            .filter(|(id, _)| self.selected_ids.contains(id))
            .map(|(id, _)| id.clone())
            .collect();
        let visible = ids.iter().filter(|id| !meta.hidden.contains(*id)).count();
        let mut body = v_flex().id("selection-settings").gap(Space::XS).child(
            h_flex()
                .gap(Space::SM)
                .child(div().flex_1().child(OssereinText::caption(format!(
                    "{} objects selected",
                    ids.len()
                ))))
                .child(OssereinText::caption("Visible"))
                .child(visibility_checkbox(
                    usize::MAX,
                    "Selection",
                    &ids,
                    visible,
                    self.loaded,
                    false,
                    cx,
                )),
        );
        for (kind, label) in [(Kind::Points, "Point size"), (Kind::Lines, "Line width")] {
            let mut matching = ids.iter().filter_map(|id| {
                let (object_kind, display) = meta.displays.get(id)?;
                (*object_kind == kind).then_some((id, display.size))
            });
            if let Some((id, size)) = matching.next() {
                let value = if matching.any(|(_, other)| other != size) {
                    "Mixed".to_owned()
                } else {
                    format!("{size} px")
                };
                body =
                    body.child(
                        h_flex()
                            .gap(Space::SM)
                            .child(div().flex_1().child(OssereinText::caption(label)))
                            .child(OssereinText::caption(value))
                            .child(div().w(relative(0.35)).max_w(px(144.)).child(
                                ElementSize::new(id, "Selection", self.loaded, kind, size, cx),
                            )),
                    );
            }
        }
        body.into_any_element()
    }

    fn edit_selected_size(&mut self, generation: u64, id: &str, size: f32, cx: &mut Context<Self>) {
        let Some(meta) = self.metadata.as_mut().filter(|_| self.loaded == generation) else {
            return;
        };
        let Some(&(kind, _)) = meta.displays.get(id) else {
            return;
        };
        let ids: Vec<String> = if self.selected_ids.contains(id) {
            self.selected_ids
                .iter()
                .filter(|key| meta.displays.get(*key).is_some_and(|(k, _)| *k == kind))
                .cloned()
                .collect()
        } else {
            vec![id.to_owned()]
        };
        for key in &ids {
            if let Some((_, display)) = meta.displays.get_mut(key) {
                display.size = size;
            }
        }
        self.workers
            .input(crate::worker::Input::Size(generation, ids, size));
        cx.notify();
    }
}
