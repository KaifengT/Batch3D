//! Hover cards: a preview that opens on hover without a click.
//!
//! For information the user needs before committing to a click — a longer
//! description, a thumbnail set, a short stat block. Not for actions.

use std::time::Duration;

use gpui_kit::component::hover_card::HoverCard;
use gpui_kit::prelude::*;
use gpui_kit::*;

/// Hover card with a caller-supplied body.
pub fn hover_card(
    id: impl Into<ElementId>,
    trigger: impl IntoElement + 'static,
    content: impl Fn(&mut Window, &mut App) -> AnyElement + 'static,
) -> impl IntoElement {
    HoverCard::new(id)
        .trigger(trigger)
        .open_delay(Duration::from_millis(600))
        .close_delay(Duration::from_millis(300))
        .content(move |_state, window, cx| content(window, cx))
}
