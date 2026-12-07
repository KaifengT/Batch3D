//! Filter tags: a removable or selectable chip.
//!
//! Distinct from `OssereinBadge`: a badge reports status and is read-only, a tag is
//! an object the user chose and can remove or toggle.

use std::rc::Rc;

use gpui_kit::component::h_flex;
use gpui_kit::prelude::*;
use gpui_kit::*;
use osserein_core::{Radius, Space, TextRole, active_palette};

use crate::ClickHandler;
use crate::badge::BadgeTone;
use crate::text::{OssereinText, TextTone};

/// A chip the user picked from a filter row.
#[derive(IntoElement)]
pub struct OssereinTag {
    id: ElementId,
    label: SharedString,
    tone: BadgeTone,
    selected: bool,
    dot: bool,
    on_remove: Option<ClickHandler>,
    on_click: Option<ClickHandler>,
}

impl OssereinTag {
    pub fn new(id: impl Into<ElementId>, label: impl Into<SharedString>) -> Self {
        Self {
            id: id.into(),
            label: label.into(),
            tone: BadgeTone::Neutral,
            selected: false,
            dot: false,
            on_remove: None,
            on_click: None,
        }
    }

    pub fn tone(mut self, tone: BadgeTone) -> Self {
        self.tone = tone;
        self
    }

    /// Selected tags are filled; unselected ones are outlined.
    pub fn selected(mut self, selected: bool) -> Self {
        self.selected = selected;
        self
    }

    /// Prefix a status dot — use it for state-carrying tags only.
    pub fn dot(mut self, dot: bool) -> Self {
        self.dot = dot;
        self
    }

    /// Adding a handler is what makes the remove affordance appear.
    pub fn on_remove(
        mut self,
        handler: impl Fn(&ClickEvent, &mut Window, &mut App) + 'static,
    ) -> Self {
        self.on_remove = Some(Rc::new(handler));
        self
    }

    pub fn on_click(
        mut self,
        handler: impl Fn(&ClickEvent, &mut Window, &mut App) + 'static,
    ) -> Self {
        self.on_click = Some(Rc::new(handler));
        self
    }
}

impl RenderOnce for OssereinTag {
    fn render(self, _window: &mut Window, cx: &mut App) -> impl IntoElement {
        let palette = active_palette(cx);
        let tone_color = match self.tone {
            BadgeTone::Neutral => palette.text_secondary,
            BadgeTone::Accent => palette.accent,
            BadgeTone::Success => palette.success,
            BadgeTone::Warning => palette.warning,
            BadgeTone::Danger => palette.danger,
            BadgeTone::Info => palette.info,
        };
        let filled = self.selected || self.tone != BadgeTone::Neutral;
        let background = if self.selected {
            palette.accent_subtle
        } else {
            palette.surface_secondary
        };
        let border = if self.selected {
            palette.accent
        } else {
            palette.border_subtle
        };

        let mut chip = h_flex()
            .id(self.id)
            .items_center()
            .gap(px(6.))
            .h(px(24.))
            .px(Space::SM)
            .rounded(Radius::SM)
            .when(filled, |this| this.bg(background))
            .border_1()
            .border_color(border)
            .child(
                OssereinText::new(TextRole::Caption, self.label).tone(if self.selected {
                    TextTone::Accent
                } else {
                    TextTone::Secondary
                }),
            );
        if self.dot {
            chip = chip.child(div().size(px(6.)).rounded_full().bg(tone_color));
        }
        if let Some(handler) = self.on_click {
            chip = chip
                .cursor_pointer()
                .on_click(move |event, window, cx| handler(event, window, cx));
        }
        if let Some(handler) = self.on_remove {
            chip = chip.child(
                div()
                    .id("remove")
                    .cursor_pointer()
                    .px(px(2.))
                    .text_color(palette.text_tertiary)
                    .child(OssereinText::new(TextRole::Caption, "✕"))
                    .on_click(move |event, window, cx| handler(event, window, cx)),
            );
        }
        chip
    }
}
