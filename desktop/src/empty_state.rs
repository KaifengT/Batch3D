use gpui_kit::prelude::*;
use gpui_kit::*;
use osserein_components::{OssereinText, TextTone};

/// Center a quiet hint in the space left by a panel's toolbar and footer.
pub(crate) fn empty_hint(message: &'static str) -> Div {
    div()
        .flex()
        .flex_1()
        .w_full()
        .min_h_0()
        .items_center()
        .justify_center()
        .text_center()
        .child(OssereinText::secondary(message).tone(TextTone::Tertiary))
}
