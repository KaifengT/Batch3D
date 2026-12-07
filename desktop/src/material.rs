use crate::dialog::DialogActions;
use crate::viewer::Viewer;
use gpui_kit::assets::IconName;
use gpui_kit::component::color_picker::{ColorPicker, ColorPickerEvent, ColorPickerState};
use gpui_kit::component::input::{InputEvent, InputState};
use gpui_kit::component::scroll::ScrollableElement as _;
use gpui_kit::component::{Sizable as _, WindowExt, h_flex, v_flex};
use gpui_kit::prelude::*;
use gpui_kit::*;
use osserein_components::{OssereinButton, OssereinInput, OssereinText, TextTone, text_state};
use osserein_core::{Layout, Space};
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub(crate) struct MaterialEdit {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) base_color: Option<[f32; 3]>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) transmission: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) ior: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) roughness: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) metallic: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) emission_color: Option<[f32; 3]>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) emission_strength: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) glossiness: Option<f32>,
}

const LABELS: [&str; 8] = [
    "Base color (sRGB)",
    "Transmission",
    "Index of refraction",
    "Roughness",
    "Metallic",
    "Emission color (sRGB)",
    "Emission strength",
    "Glossiness",
];

const BASE_COLOR: usize = 0;
const EMISSION_COLOR: usize = 5;

fn range_hint(index: usize) -> &'static str {
    match index {
        BASE_COLOR | EMISSION_COLOR => "RGB, each 0–1",
        2 => "1–3",
        6 => "≥ 0, finite",
        _ => "0–1",
    }
}

fn color_text(value: Option<[f32; 3]>) -> String {
    value
        .map(|[r, g, b]| format!("{r}, {g}, {b}"))
        .unwrap_or_default()
}

pub(crate) struct MaterialPatch {
    values: MaterialEdit,
    fields: [bool; LABELS.len()],
}

impl MaterialPatch {
    pub(crate) fn all(values: MaterialEdit) -> Self {
        Self {
            values,
            fields: [true; LABELS.len()],
        }
    }

    pub(crate) fn apply_to(&self, material: &mut MaterialEdit) {
        material.apply_fields(&self.values, self.fields);
    }
}

impl MaterialEdit {
    fn apply_fields(&mut self, edit: &Self, fields: [bool; LABELS.len()]) {
        if fields[0] {
            self.base_color = edit.base_color;
        }
        if fields[1] {
            self.transmission = edit.transmission;
        }
        if fields[2] {
            self.ior = edit.ior;
        }
        if fields[3] {
            self.roughness = edit.roughness;
        }
        if fields[4] {
            self.metallic = edit.metallic;
        }
        if fields[5] {
            self.emission_color = edit.emission_color;
        }
        if fields[6] {
            self.emission_strength = edit.emission_strength;
        }
        if fields[7] {
            self.glossiness = edit.glossiness;
        }
    }

    fn text(&self) -> [String; LABELS.len()] {
        let number = |value: Option<f32>| value.map(|v| v.to_string()).unwrap_or_default();
        [
            color_text(self.base_color),
            number(self.transmission),
            number(self.ior),
            number(self.roughness),
            number(self.metallic),
            color_text(self.emission_color),
            number(self.emission_strength),
            number(self.glossiness),
        ]
    }

    fn parse(text: [&str; LABELS.len()]) -> Result<Self, String> {
        let scalar = |index: usize, min, max| {
            parse_values::<1>(text[index], LABELS[index], min, max).map(|value| value.map(|[v]| v))
        };
        Ok(Self {
            base_color: parse_values(text[BASE_COLOR], LABELS[BASE_COLOR], 0., 1.)?,
            transmission: scalar(1, 0., 1.)?,
            ior: scalar(2, 1., 3.)?,
            roughness: scalar(3, 0., 1.)?,
            metallic: scalar(4, 0., 1.)?,
            emission_color: parse_values(text[EMISSION_COLOR], LABELS[EMISSION_COLOR], 0., 1.)?,
            emission_strength: scalar(6, 0., f32::MAX)?,
            glossiness: scalar(7, 0., 1.)?,
        })
    }
}

fn parse_values<const N: usize>(
    text: &str,
    field: &str,
    min: f32,
    max: f32,
) -> Result<Option<[f32; N]>, String> {
    if text.trim().is_empty() {
        return Ok(None);
    }
    let mut tokens = text
        .split(|c: char| c == ',' || c.is_whitespace())
        .filter(|t| !t.is_empty());
    let mut values = [0.; N];
    let error = || {
        let count = if N == 1 {
            "one number"
        } else {
            "three RGB values"
        };
        if max == f32::MAX {
            format!("{field} requires {count}, finite and at least {min}.")
        } else {
            format!("{field} requires {count} between {min} and {max}.")
        }
    };
    for value in &mut values {
        *value = tokens
            .next()
            .and_then(|t| t.parse::<f32>().ok())
            .filter(|n| (min..=max).contains(n))
            .ok_or_else(error)?;
    }
    if tokens.next().is_some() {
        return Err(error());
    }
    Ok(Some(values))
}

pub(crate) fn open_editor(
    ids: Vec<String>,
    name: &str,
    generation: u64,
    materials: &std::collections::HashMap<String, MaterialEdit>,
    window: &mut Window,
    cx: &mut Context<Viewer>,
) {
    let Some(first) = ids.first() else { return };
    let first = materials.get(first).cloned().unwrap_or_default();
    let first_values = first.text();
    let mut mixed = [false; LABELS.len()];
    for id in ids.iter().skip(1) {
        let values = materials.get(id).cloned().unwrap_or_default().text();
        for index in 0..LABELS.len() {
            mixed[index] |= values[index] != first_values[index];
        }
    }
    let mut draft = first;
    draft.apply_fields(&MaterialEdit::default(), mixed);
    let owner = cx.weak_entity();
    let editor = cx.new(|cx| MaterialEditor::new(&draft, mixed, window, cx));
    let title = format!("RT material · {name}");
    window.open_alert_dialog(cx, move |dialog, _, _| {
        let owner = owner.clone();
        let editor = editor.clone();
        let ids = ids.clone();
        dialog
            .title(title.clone())
            .width(Layout::DIALOG_WIDTH + Space::XXL)
            .description(editor.clone())
            .centered()
            .footer(DialogActions("Apply"))
            .on_ok(move |_, _, cx| {
                let Some(patch) = editor.update(cx, |e, cx| {
                    let edit = e.finish(cx)?;
                    let before = e.source.text();
                    let after = edit.text();
                    let changed =
                        std::array::from_fn(|i| e.explicit_fields[i] || before[i] != after[i]);
                    Some(MaterialPatch {
                        values: edit,
                        fields: changed,
                    })
                }) else {
                    return false;
                };
                let _ = owner.update(cx, |v, cx| {
                    v.edit_material(generation, ids.clone(), patch, cx);
                });
                true
            })
    });
}

pub(crate) fn inline_editor(
    id: &str,
    generation: u64,
    draft: &MaterialEdit,
    window: &mut Window,
    cx: &mut Context<Viewer>,
) -> AnyElement {
    let key = ElementId::NamedInteger(format!("inline-rt-material/{id}").into(), generation);
    let owner = cx.weak_entity();
    let editor = window.use_keyed_state(key, cx, |window, cx| MaterialEditor {
        inline: Some(InlineTarget {
            owner,
            id: id.to_owned(),
            generation,
        }),
        ..MaterialEditor::new(draft, [false; LABELS.len()], window, cx)
    });
    if &editor.read(cx).source != draft {
        editor.update(cx, |editor, cx| editor.update_source(draft, window, cx));
    }
    editor.into_any_element()
}

#[derive(Clone)]
struct InlineTarget {
    owner: WeakEntity<Viewer>,
    id: String,
    generation: u64,
}

struct MaterialField {
    input: Entity<InputState>,
    picker: Option<Entity<ColorPickerState>>,
}

impl MaterialField {
    fn set_text(&self, text: &str, window: &mut Window, cx: &mut App) {
        self.input
            .update(cx, |input, cx| input.set_value(text.to_owned(), window, cx));
        self.sync_picker(text, window, cx);
    }

    fn sync_picker(&self, text: &str, window: &mut Window, cx: &mut App) {
        let Some(picker) = &self.picker else { return };
        let color = parse_values::<3>(text, "sRGB", 0., 1.).ok().flatten();
        picker.update(cx, |picker, cx| match color {
            Some([r, g, b]) => picker.set_value(Rgba { r, g, b, a: 1. }, window, cx),
            None => picker.clear_value(window, cx),
        });
    }
}

struct MaterialEditor {
    fields: [MaterialField; LABELS.len()],
    source: MaterialEdit,
    explicit_fields: [bool; LABELS.len()],
    error: Option<String>,
    inline: Option<InlineTarget>,
}

impl MaterialEditor {
    fn new(
        draft: &MaterialEdit,
        mixed: [bool; LABELS.len()],
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> Self {
        let values = draft.text();
        let fields = std::array::from_fn(|i| {
            let hint = range_hint(i);
            let placeholder = if mixed[i] {
                format!("Mixed · {hint}")
            } else {
                hint.to_owned()
            };
            let picker = matches!(i, BASE_COLOR | EMISSION_COLOR)
                .then(|| cx.new(|cx| ColorPickerState::new(window, cx)));
            let field = MaterialField {
                input: text_state(placeholder, window, cx),
                picker,
            };
            field.set_text(&values[i], window, cx);
            if mixed[i] || field.picker.is_some() {
                cx.subscribe_in(
                    &field.input,
                    window,
                    move |editor, input, event: &InputEvent, window, cx| {
                        if matches!(event, InputEvent::Change) {
                            let text = input.read(cx).value();
                            editor.fields[i].sync_picker(&text, window, cx);
                            if !text.is_empty() {
                                editor.mark_explicit(i, window, cx);
                            }
                        }
                    },
                )
                .detach();
            }
            if let Some(picker) = &field.picker {
                cx.subscribe_in(
                    picker,
                    window,
                    move |editor, picker, event: &ColorPickerEvent, window, cx| {
                        let ColorPickerEvent::Change(color) = event;
                        let rgb = color.map(|c| {
                            let Rgba { r, g, b, .. } = c.into();
                            [r, g, b]
                        });
                        // Material colors store RGB only. Keep the swatch opaque too.
                        if let Some(c) = color.filter(|c| c.a != 1.) {
                            picker.update(cx, |p, cx| p.set_value(Hsla { a: 1., ..c }, window, cx));
                        }
                        editor.mark_explicit(i, window, cx);
                        editor.fields[i]
                            .input
                            .update(cx, |input, cx| input.set_value(color_text(rgb), window, cx));
                    },
                )
                .detach();
            }
            field
        });
        Self {
            fields,
            source: draft.clone(),
            explicit_fields: [false; LABELS.len()],
            error: None,
            inline: None,
        }
    }

    fn mark_explicit(&mut self, index: usize, window: &mut Window, cx: &mut App) {
        if !self.explicit_fields[index] {
            self.explicit_fields[index] = true;
            self.fields[index].input.update(cx, |input, cx| {
                input.set_placeholder(range_hint(index), window, cx)
            });
        }
    }

    fn update_source(&mut self, draft: &MaterialEdit, window: &mut Window, cx: &mut App) {
        // The previous edit can be acknowledged after this panel has opened.
        // Refresh inherited values without overwriting input already entered here.
        for ((field, previous), next) in
            self.fields.iter().zip(self.source.text()).zip(draft.text())
        {
            if previous != next && field.input.read(cx).value().as_ref() == previous {
                field.set_text(&next, window, cx);
            }
        }
        self.source = draft.clone();
    }

    fn finish(&mut self, cx: &mut Context<Self>) -> Option<MaterialEdit> {
        let values = self.fields.each_ref().map(|f| f.input.read(cx).value());
        match MaterialEdit::parse(values.each_ref().map(|v| v.as_ref())) {
            Ok(edit) => {
                if self.error.take().is_some() {
                    cx.notify();
                }
                Some(edit)
            }
            Err(message) => {
                self.error = Some(message);
                cx.notify();
                None
            }
        }
    }
}

impl Render for MaterialEditor {
    fn render(&mut self, _: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let mut body = v_flex().gap(Space::SM).w_full();
        for (label, field) in LABELS.iter().zip(&self.fields) {
            let input = h_flex()
                .flex_1()
                .min_w_0()
                .gap(Space::XS)
                .child(
                    div()
                        .flex_1()
                        .min_w_0()
                        .child(OssereinInput::new(&field.input)),
                )
                .when_some(field.picker.as_ref(), |row, picker| {
                    row.child(
                        ColorPicker::new(picker)
                            .small()
                            .accessibility_label(*label)
                            .when(picker.read(cx).value().is_none(), |picker| {
                                picker.icon(IconName::SwatchBook)
                            }),
                    )
                });
            body = body.child(
                h_flex()
                    .w_full()
                    .gap(Space::MD)
                    .child(div().flex_1().child(OssereinText::caption(*label)))
                    .child(input),
            );
        }
        let glass = OssereinButton::new("glass-material", "Glass preset")
            .compact()
            .on_click(cx.listener(|editor, _, window, cx| {
                // Preserve the user's tint and emission when switching to a glass surface.
                for (i, value) in (1..5).zip(["1", "1.5", "0.05", "0"]) {
                    editor.mark_explicit(i, window, cx);
                    editor.fields[i].set_text(value, window, cx);
                }
                editor.error = None;
                cx.notify();
            }));
        let clear = OssereinButton::new("clear-material", "Clear overrides")
            .compact()
            .ghost()
            .on_click(cx.listener(|editor, _, window, cx| {
                for i in 0..editor.fields.len() {
                    editor.mark_explicit(i, window, cx);
                    editor.fields[i].set_text("", window, cx);
                }
                editor.error = None;
                cx.notify();
            }));
        let actions = h_flex()
            .flex_wrap()
            .gap(Space::XS)
            .child(glass)
            .child(clear);
        let error = self
            .error
            .clone()
            .map(|message| OssereinText::caption(message).tone(TextTone::Danger));
        if let Some(target) = self.inline.clone() {
            let apply = OssereinButton::new("apply-rt-material", "Apply")
                .compact()
                .primary()
                .on_click(cx.listener(move |editor, _, _, cx| {
                    if let Some(edit) = editor.finish(cx) {
                        let _ = target.owner.update(cx, |v, cx| {
                            v.edit_material(
                                target.generation,
                                vec![target.id.clone()],
                                MaterialPatch::all(edit),
                                cx,
                            )
                        });
                    }
                }));
            return v_flex()
                .flex_1()
                .min_h_0()
                .w_full()
                .gap(Space::SM)
                .child(
                    div()
                        .id("inline-material-fields")
                        .flex_1()
                        .min_h_0()
                        .overflow_y_scrollbar()
                        .child(body),
                )
                .child(
                    v_flex()
                        .flex_shrink_0()
                        .gap(Space::XS)
                        .children(error)
                        .child(actions.child(apply)),
                )
                .into_any_element();
        }
        div()
            .id("material-fields")
            .max_h(Layout::DIALOG_WIDTH)
            .overflow_y_scrollbar()
            .child(body.child(actions).children(error))
            .into_any_element()
    }
}

#[cfg(test)]
mod tests {
    use super::{LABELS, MaterialEdit};

    #[test]
    fn empty_and_zero_are_different_overrides() {
        let fields = ["", "0", "", "", "", ".5, 0, 1", "", "0.1"];
        let edit = MaterialEdit::parse(fields).unwrap();
        assert_eq!(
            serde_json::to_value(&edit).unwrap(),
            serde_json::json!({
                "transmission": 0., "emission_color": [0.5, 0., 1.], "glossiness": 0.1_f32
            })
        );
        assert_eq!(
            MaterialEdit::parse(edit.text().each_ref().map(String::as_str)).unwrap(),
            edit
        );
        assert_eq!(
            MaterialEdit::parse([""; LABELS.len()]).unwrap(),
            MaterialEdit::default()
        );
    }

    #[test]
    fn batch_edit_keeps_unedited_material_fields_per_mesh() {
        let first = MaterialEdit {
            metallic: Some(0.8),
            roughness: Some(0.5),
            ..Default::default()
        };
        let mut second = MaterialEdit {
            roughness: Some(0.2),
            ..Default::default()
        };
        let mut changed = [false; LABELS.len()];
        changed[4] = true;
        second.apply_fields(&first, changed);
        assert_eq!(second.roughness, Some(0.2));
        assert_eq!(second.metallic, Some(0.8));
        second.apply_fields(&MaterialEdit::default(), changed);
        assert_eq!(second.metallic, None);
        assert_eq!(second.roughness, Some(0.2));
    }

    #[test]
    fn rejects_invalid_channels_and_nonphysical_parameters() {
        for (index, text) in [
            (0, "0,1"),
            (5, "1,0,2"),
            (2, "0.99"),
            (1, "1.1"),
            (4, "NaN"),
            (6, "-1"),
            (6, "inf"),
            (7, "1.1"),
        ] {
            let mut fields = [""; LABELS.len()];
            fields[index] = text;
            assert!(MaterialEdit::parse(fields).is_err());
        }
    }
}
