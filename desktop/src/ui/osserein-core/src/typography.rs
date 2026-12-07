//! Type scale. Sizes are logical pixels at the default 16 px rem.

use gpui_kit::{FontWeight, Pixels, px};

/// Semantic text roles used across Osserein UI.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TextRole {
    /// Page title. One per screen.
    Display,
    /// Section title inside a page.
    Heading,
    /// Group title above a label/value block.
    Subheading,
    /// Default body copy.
    Body,
    /// Supporting copy next to a primary value.
    Secondary,
    /// Helper text, metadata, timestamps.
    Caption,
    /// Logs, paths, numeric readouts.
    Mono,
}

pub fn role_size(role: TextRole) -> Pixels {
    match role {
        TextRole::Display => px(28.),
        TextRole::Heading => px(16.),
        TextRole::Subheading => px(14.),
        TextRole::Body => px(14.),
        TextRole::Secondary => px(13.),
        TextRole::Caption => px(12.),
        TextRole::Mono => px(12.),
    }
}

pub fn role_line_height(role: TextRole) -> Pixels {
    match role {
        TextRole::Display => px(36.),
        TextRole::Heading => px(24.),
        TextRole::Subheading => px(20.),
        TextRole::Body => px(22.),
        TextRole::Secondary => px(20.),
        TextRole::Caption => px(18.),
        TextRole::Mono => px(18.),
    }
}

pub fn role_weight(role: TextRole) -> FontWeight {
    match role {
        TextRole::Display | TextRole::Heading => FontWeight::SEMIBOLD,
        TextRole::Subheading => FontWeight::SEMIBOLD,
        TextRole::Body | TextRole::Secondary | TextRole::Mono => FontWeight::NORMAL,
        TextRole::Caption => FontWeight::MEDIUM,
    }
}

/// Applies a semantic role's size, line height and weight in one call.
///
/// Business views should use this instead of `text_sm()` / `text_size(px(..))`
/// so every string traces back to the type scale. Letter spacing is not part of
/// GPUI's `Styled` trait, so it stays a documentation-only token.
pub trait OssereinTextExt: Sized {
    fn text_role(self, role: TextRole) -> Self;
}

impl<T: gpui_kit::Styled> OssereinTextExt for T {
    fn text_role(self, role: TextRole) -> Self {
        self.text_size(role_size(role))
            .line_height(role_line_height(role))
            .font_weight(role_weight(role))
    }
}

/// Letter spacing for headings; 0 for body copy.
pub fn role_letter_spacing(role: TextRole) -> Pixels {
    match role {
        TextRole::Display => px(-0.1),
        _ => px(0.),
    }
}
