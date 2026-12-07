//! Keyboard hints.
//!
//! A shortcut written as plain text reads as a word; the kbd treatment makes it
//! obviously a key. Use it in menus, tooltips and the keyboard page.

use gpui_kit::component::h_flex;
use gpui_kit::component::kbd::Kbd;
use gpui_kit::prelude::*;
use gpui_kit::*;
use osserein_core::{Space, TextRole};

use crate::text::{OssereinText, TextTone};

/// A single key, drawn as a keycap.
#[derive(IntoElement)]
pub struct OssereinKbd {
    stroke: Keystroke,
}

impl OssereinKbd {
    pub fn new(stroke: Keystroke) -> Self {
        Self { stroke }
    }

    /// Parse `ctrl-k`, `shift-enter`, `escape` and friends.
    pub fn parse(stroke: &'static str) -> Self {
        Self::new(Keystroke::parse(stroke).unwrap_or_else(|_| Keystroke::parse("escape").unwrap()))
    }
}

impl RenderOnce for OssereinKbd {
    fn render(self, _window: &mut Window, _cx: &mut App) -> impl IntoElement {
        Kbd::new(self.stroke).outline()
    }
}

/// A chord: keycaps joined by "+", for hints like `Ctrl + Shift + P`.
pub fn kbd_combo(keys: Vec<OssereinKbd>) -> impl IntoElement {
    h_flex()
        .items_center()
        .gap(Space::XS)
        .children(keys.into_iter().enumerate().map(|(index, key)| {
            let sep = if index == 0 {
                None
            } else {
                Some(
                    OssereinText::new(TextRole::Caption, "+")
                        .tone(TextTone::Tertiary)
                        .into_any_element(),
                )
            };
            h_flex()
                .items_center()
                .gap(Space::XS)
                .children(sep)
                .child(key)
        }))
}
