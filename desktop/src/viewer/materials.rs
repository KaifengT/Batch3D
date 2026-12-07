use super::{Viewer, list_row};
use crate::empty_state::empty_hint;
use crate::material::{self, MaterialEdit};
use gpui_kit::assets::IconName;
use gpui_kit::component::scroll::ScrollableElement as _;
use gpui_kit::component::{h_flex, v_flex};
use gpui_kit::prelude::*;
use gpui_kit::*;
use osserein_components::{OssereinButton, OssereinText};
use osserein_core::Space;

impl Viewer {
    fn selected_meshes(&self) -> Vec<String> {
        let Some(meta) = &self.metadata else {
            return Vec::new();
        };
        self.selected_ids
            .intersection(&meta.meshes)
            .cloned()
            .collect()
    }

    pub(super) fn materials_panel(
        &self,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        let Some(meta) = self.metadata.as_ref().filter(|m| !m.meshes.is_empty()) else {
            return empty_hint("No meshes with editable RT materials.").into_any_element();
        };
        let generation = self.loaded;
        let selected = self.selected_meshes();
        if let [id] = selected.as_slice() {
            let name = meta
                .paths
                .iter()
                .find(|(mesh_id, _)| mesh_id == id)
                .map_or_else(|| id.clone(), |(_, path)| path.join(" / "));
            let draft = meta.materials.get(id).cloned().unwrap_or_default();
            let editor = material::inline_editor(id, generation, &draft, window, cx);
            let id = id.clone();
            let back = OssereinButton::new("list-rt-material-meshes", "All meshes")
                .icon(IconName::ArrowLeft)
                .compact()
                .ghost()
                .on_click(cx.listener(move |v, _, _, cx| {
                    if v.loaded == generation && v.selected_ids.contains(&id) {
                        v.select_object(None);
                        cx.notify();
                    }
                }));
            return v_flex()
                .size_full()
                .gap(Space::SM)
                .child(
                    h_flex()
                        .w_full()
                        .flex_shrink_0()
                        .gap(Space::SM)
                        .child(back)
                        .child(
                            div()
                                .flex_1()
                                .min_w_0()
                                .truncate()
                                .font_weight(FontWeight::MEDIUM)
                                .child(name),
                        ),
                )
                .child(editor)
                .into_any_element();
        }

        let mut meshes: Vec<_> = meta
            .paths
            .iter()
            .filter(|(id, _)| meta.meshes.contains(id))
            .collect();
        meshes.sort_unstable_by(|(_, a), (_, b)| a.cmp(b));

        let mut rows = v_flex().gap(Space::XS);
        if selected.len() > 1 {
            let count = selected.len();
            let edit = OssereinButton::new(
                "edit-mesh-selection",
                format!("Edit {count} selected meshes"),
            )
            .compact()
            .on_click(cx.listener(move |v, _, window, cx| {
                if let Some(meta) = v.metadata.as_ref().filter(|_| v.loaded == generation) {
                    material::open_editor(
                        selected.clone(),
                        &format!("{count} meshes"),
                        generation,
                        &meta.materials,
                        window,
                        cx,
                    );
                }
            }));
            rows = rows.child(edit);
        }
        for (index, (id, path)) in meshes.into_iter().enumerate() {
            let name = path.join(" / ");
            let overridden = meta
                .materials
                .get(id)
                .is_some_and(|edit| *edit != MaterialEdit::default());
            let is_selected = self.selected_ids.contains(id);
            let id = id.clone();
            let select = move |viewer: &mut Viewer,
                               event: &ClickEvent,
                               window: &mut Window,
                               cx: &mut Context<Viewer>| {
                if viewer.loaded == generation {
                    window.focus(&viewer.focus, cx);
                    viewer.selection_revision += 1;
                    viewer.update_selection(Self::selection_mode(event, cx), Some(id.clone()));
                    cx.notify();
                }
            };
            let hint = format!("Edit RT material for {name}");
            let mesh = list_row(
                ("material-mesh", index),
                name,
                IconName::Box,
                is_selected,
                cx,
            )
            .tooltip(hint.clone())
            .on_click(cx.listener(select.clone()));
            let edit = OssereinButton::new(("edit-rt-material", index), "Edit")
                .compact()
                .tooltip(hint)
                .on_click(cx.listener(select));
            rows = rows.child(
                h_flex()
                    .w_full()
                    .gap(Space::SM)
                    .child(div().flex_1().min_w_0().child(mesh))
                    .child(OssereinText::caption(if overridden {
                        "Overrides"
                    } else {
                        "Inherited"
                    }))
                    .child(edit),
            );
        }
        div()
            .id("rt-material-objects")
            .flex_1()
            .min_h_0()
            .overflow_y_scrollbar()
            .child(rows)
            .into_any_element()
    }
}
