//! Separators. Thin wrappers keep page code out of the component module.

use gpui_kit::component::separator::Separator;
use gpui_kit::*;

/// Horizontal rule used between sections.
pub fn horizontal() -> Separator {
    Separator::horizontal()
}

/// Horizontal rule with a centred label.
pub fn labelled(label: impl Into<SharedString>) -> Separator {
    Separator::horizontal().label(label)
}

/// Vertical rule used inside toolbars and split layouts.
///
/// The line itself is absolutely positioned, so the wrapper has to carry the
/// size: with only a width the wrapper's height collapsed to zero inside a
/// centred row and the rule never painted (it read as a gap, not a divider).
/// 16 is the height the design system asks for inside a 32-high control row.
pub fn vertical() -> Separator {
    Separator::vertical().w(px(1.)).h(px(16.))
}
