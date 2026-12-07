use super::Viewer;
use crate::appearance::AccentColor;
use crate::batch_slice::{MAX_SLICE_BARS, SliceCandidate, SliceDomain, SliceEdit, SliceEditor};
use crate::empty_state::empty_hint;
use crate::file_controls::icon_button;
use gpui_kit::component::scroll::ScrollableElement as _;
use gpui_kit::component::select::{SearchableVec, Select, SelectEvent, SelectItem, SelectState};
use gpui_kit::component::slider::{SliderEvent, SliderValue};
use gpui_kit::component::{ActiveTheme, Disableable, FocusableExt, IconName, h_flex, v_flex};
use gpui_kit::prelude::*;
use gpui_kit::*;
use osserein_components::{OssereinSlider, OssereinText, SliderState, TextTone};
use osserein_core::{Radius, Space};
use std::collections::HashSet;
use std::hash::{DefaultHasher, Hash, Hasher};

mod tracks;

fn bar_palette(slot: usize, cx: &App) -> osserein_core::OssereinPalette {
    use AccentColor::*;
    let primary = crate::preferences::Preferences::get(cx).appearance.accent;
    let mut accents = std::iter::once(primary).chain(
        [Violet, Teal, Amber, Rose, Blue, Green]
            .into_iter()
            .filter(|&a| a != primary),
    );
    accents
        .nth(slot)
        .unwrap_or(primary)
        .palette(cx.theme().mode)
}

fn bar_color(slot: usize, cx: &App) -> Hsla {
    bar_palette(slot, cx).accent
}

fn bar_ink(slot: usize, cx: &App) -> Hsla {
    bar_palette(slot, cx).accent_text
}

#[derive(Clone)]
struct PickItem {
    id: String,
    label: SharedString,
}

impl SelectItem for PickItem {
    type Value = String;
    fn value(&self) -> &String {
        &self.id
    }
    fn title(&self) -> SharedString {
        self.label.clone()
    }
}

fn dimensions(c: &SliceCandidate) -> String {
    if let Some(suffixes) = &c.suffixes {
        return format!("{} keys", suffixes.len());
    }
    c.shape
        .iter()
        .map(usize::to_string)
        .collect::<Vec<_>>()
        .join(" × ")
}

pub(super) fn key_warning(
    editor: &SliceEditor,
    candidates: &[SliceCandidate],
    added: Option<&SliceCandidate>,
) -> Option<String> {
    let ordered = editor.active_bar().into_iter().chain(
        editor
            .bars
            .iter()
            .filter(|bar| Some(bar.id) != editor.active_id),
    );
    for bar in ordered {
        let missing = editor.missing_at(bar, candidates);
        if let Some((first, others)) = missing.split_first() {
            let groups = match others {
                [] => first.label.clone(),
                [second] => format!("{} and {}", first.label, second.label),
                _ => format!("{} and {} other groups", first.label, others.len()),
            };
            return Some(format!("Bar {} · Missing key for {groups}.", bar.id + 1));
        }
    }
    let group = added.filter(|group| group.has_key_gaps())?;
    Some(format!(
        "{} has gaps between its numbered keys.",
        group.label
    ))
}

impl Viewer {
    fn slice_picker(
        &self,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> impl IntoElement + use<> {
        let selected: HashSet<_> = self.slicer.rows.iter().map(|r| &r.id).collect();
        let available = self
            .slice_candidates()
            .iter()
            .filter(|c| !selected.contains(&c.id));
        let mut key = DefaultHasher::new();
        for c in available.clone() {
            (&c.id, &c.label, &c.shape, c.suffixes.is_some()).hash(&mut key);
        }
        let has_items = available.clone().next().is_some();
        let owner = cx.weak_entity();
        let picker =
            window.use_keyed_state(("slice-picker", key.finish() as usize), cx, |window, cx| {
                let mut options: Vec<_> = available.collect();
                options.sort_by_key(|c| c.suffixes.is_none());
                let items = options
                    .into_iter()
                    .map(|c| PickItem {
                        id: c.id.clone(),
                        label: format!("{}   ·   {}", c.label, dimensions(c)).into(),
                    })
                    .collect::<Vec<_>>();
                cx.subscribe_self(move |_, event: &SelectEvent<SearchableVec<PickItem>>, cx| {
                    if let SelectEvent::Confirm(Some(id)) = event {
                        let _ =
                            owner.update(cx, |v, cx| v.edit_slicer(SliceEdit::Add(id.clone()), cx));
                    }
                })
                .detach();
                SelectState::new(SearchableVec::new(items), None, window, cx).searchable(true)
            });
        Select::new(&picker)
            .w_full()
            .focus_ring(false)
            .bg(osserein_core::theme::field_fill(cx))
            .disabled(!has_items || self.slicer_busy())
            .accessibility_label("Add slice track")
            .search_placeholder("Search elements and key groups")
            .placeholder(if has_items {
                "Add an element or key group…"
            } else {
                "All elements added"
            })
    }

    fn slice_scrubber(
        &self,
        domain: &SliceDomain,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        let active = self.slicer.active_bar().copied();
        let slot = self.slicer.active_id;
        let index = active.map_or(0, |bar| bar.index);
        let name = slot.map_or_else(
            || "No slice bars".to_owned(),
            |id| format!("Bar {}", id + 1),
        );
        let bounds = domain.bounds();
        let (first, last) = bounds.unwrap_or((index, index));
        let (index_label, range_label) = if bounds.is_some() {
            (format!("{name} · Index {index}"), format!("{first}–{last}"))
        } else {
            let mut axes = self.slicer.aligned_axes(self.slice_candidates());
            let hint = if active.is_none() {
                ""
            } else if axes.next().is_some() {
                "No shared index range"
            } else {
                "Select a dimension"
            };
            (name, hint.into())
        };
        let position = domain.slider_position(index) as f32;
        let slider_max = domain.slider_max();
        let owner = cx.weak_entity();
        let slider_id =
            SharedString::from(format!("slice-scrubber-{}", slot.unwrap_or(MAX_SLICE_BARS)));
        let slider = window.use_keyed_state((slider_id, slider_max as usize), cx, |_, cx| {
            cx.subscribe_self(move |_, event: &SliderEvent, cx| {
                if let SliderEvent::Change(SliderValue::Single(pos)) = event {
                    let _ = owner.update(cx, |v, cx| {
                        if slot.is_none() || v.slicer.active_id != slot {
                            return;
                        }
                        let current = v.slicer.domain(v.slice_candidates());
                        let index = current.slider_index(pos.round() as u32);
                        v.edit_slicer(SliceEdit::Index(index), cx)
                    });
                }
            })
            .detach();
            SliderState::new()
                .min(0.)
                .max(slider_max.max(1) as f32)
                .step(1.)
                .default_value(position)
        });
        if slider.read(cx).value() != SliderValue::Single(position) {
            slider.update(cx, |state, cx| state.set_value(position, window, cx));
        }
        let busy = self.slicer_busy();
        let has_missing_key = !self
            .slicer
            .missing_groups(self.slice_candidates())
            .is_empty();
        let mut scrubber = OssereinSlider::new(&slider)
            .label(slot.map_or_else(
                || "Slice index".to_owned(),
                |id| format!("Bar {} slice index", id + 1),
            ))
            .disabled(busy || first == last);
        if let Some(id) = slot {
            let palette = bar_palette(id, cx);
            scrubber = scrubber.colors(palette.accent_text, palette.accent);
        }
        let add = icon_button("slice-add-bar", IconName::Plus, "Add slice bar (up to 5)")
            .disabled(busy || self.slicer.bars.len() >= MAX_SLICE_BARS)
            .on_click(cx.listener(|v, _, _, cx| v.edit_slicer(SliceEdit::AddBar, cx)));
        let remove_label = slot.map_or_else(
            || "Remove slice bar".into(),
            |id| format!("Remove bar {}", id + 1),
        );
        let remove = icon_button("slice-remove-bar", IconName::Minus, remove_label)
            .disabled(busy || slot.is_none())
            .on_click(cx.listener(move |v, _, _, cx| {
                if let Some(id) = slot {
                    v.edit_slicer(SliceEdit::RemoveBar(id), cx);
                }
            }));
        v_flex()
            .w_full()
            .flex_shrink_0()
            .gap(Space::XS)
            .child(
                h_flex()
                    .flex_wrap()
                    .gap_x(Space::XS)
                    .justify_between()
                    .child(
                        h_flex()
                            .gap(Space::SM)
                            .when_some(slot, |row, id| {
                                row.child(
                                    div().size(Space::SM).rounded_full().bg(bar_color(id, cx)),
                                )
                            })
                            .child(OssereinText::subheading(index_label))
                            .when(has_missing_key, |row| {
                                row.child(
                                    OssereinText::caption("Missing key").tone(TextTone::Warning),
                                )
                            }),
                    )
                    .child(
                        h_flex()
                            .gap(Space::XS)
                            .child(OssereinText::caption(range_label))
                            .child(add)
                            .child(remove),
                    ),
            )
            .child(
                h_flex()
                    .gap(Space::XS)
                    .child(
                        icon_button("slice-previous", IconName::ChevronLeft, "Previous slice")
                            .disabled(busy || index <= first)
                            .on_click(cx.listener(move |v, _, _, cx| {
                                v.edit_slicer(SliceEdit::Index(index.saturating_sub(1)), cx)
                            })),
                    )
                    .child(div().flex_1().min_w_0().child(scrubber))
                    .child(
                        icon_button("slice-next", IconName::ChevronRight, "Next slice")
                            .disabled(busy || index >= last)
                            .on_click(cx.listener(move |v, _, _, cx| {
                                v.edit_slicer(SliceEdit::Index(index.saturating_add(1)), cx)
                            })),
                    ),
            )
            .into_any_element()
    }

    pub(super) fn slice_editor_panel(
        &self,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        let legacy = self.metadata.as_ref().is_some_and(|m| m.slice >= 0);
        let empty = self.slicer.rows.is_empty();
        if self.slice_candidates().is_empty() && !legacy {
            return empty_hint(if self.slicer_busy() {
                "Loading sliceable elements…"
            } else if self.metadata.is_none() {
                "Open a file to find sliceable elements."
            } else {
                "No sliceable elements or numbered key groups."
            })
            .into_any_element();
        }
        let header = h_flex()
            .w_full()
            .flex_shrink_0()
            .gap(Space::XS)
            .child(
                div()
                    .flex_1()
                    .min_w_0()
                    .child(self.slice_picker(window, cx)),
            )
            .when(!empty || legacy, |bar| {
                bar.child(
                    icon_button(
                        "slice-clear",
                        gpui_kit::assets::IconName::RotateCcw,
                        "Clear slicer and show full scene",
                    )
                    .disabled(self.slicer_busy())
                    .on_click(cx.listener(|v, _, _, cx| v.edit_slicer(SliceEdit::Clear, cx))),
                )
            });
        let frame = v_flex()
            .relative()
            .flex_1()
            .min_h_0()
            .min_w_0()
            .rounded(Radius::MD)
            .overflow_hidden()
            .border_1()
            .border_color(cx.theme().border)
            .bg(osserein_core::theme::field_fill(cx));
        let board = if empty {
            empty_hint(if legacy {
                "A legacy batch slice is active. Add a track or clear the slicer."
            } else {
                "Add an element or key group to start slicing."
            })
            .into_any_element()
        } else {
            tracks::board(self, window, cx)
        };
        let panel = v_flex()
            .size_full()
            .gap(Space::SM)
            .child(header)
            .when(!empty, |panel| {
                panel.child(OssereinText::caption(
                    "Drag handles or tracks to align dimensions.",
                ))
            })
            .child(frame.child(board));
        div()
            .id("slice-editor-scroll")
            .size_full()
            .overflow_y_scrollbar()
            .child(panel.when(!empty, |panel| {
                let domain = self.slicer.domain(self.slice_candidates());
                // Keep one track usable at the minimum floating window height.
                panel
                    .min_h(px(252.))
                    .child(self.slice_scrubber(&domain, window, cx))
            }))
            .into_any_element()
    }
}
