//! Tooltip helpers. GPUI Kit exposes tooltips through each component's
//! .tooltip(text) method; for arbitrary elements use this module's helper.

use gpui_kit::component::text::Text;
use gpui_kit::component::tooltip::Tooltip;
use gpui_kit::*;

/// Build a tooltip renderer for InteractiveElement::tooltip.
pub fn tooltip(text: impl Into<Text>) -> impl Fn(&mut Window, &mut App) -> AnyView + 'static {
    let text = text.into();
    move |window, cx| Tooltip::new(text.clone()).build(window, cx)
}
