//! The Osserein UI palette.
//!
//! Semantic roles only — a page never asks for "grey 700", it asks for
//! `surface-secondary`. The palette is a neutral graphite system: surfaces are
//! separated by lightness, borders stay quiet, and colour is reserved for
//! selection, state and the single primary action.
//!
//! Phase 1.1 tightened the ladder: each step is a deliberate, visible-but-quiet
//! difference (`background` → `surface` → `surface_raised`), and every text and
//! button pair was measured against WCAG AA before it was accepted.

use gpui_kit::{Hsla, rgb, rgba};

/// A complete semantic palette for one appearance mode.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OssereinPalette {
    // Surfaces, from the window background up to hover and selection fills.
    /// Window chrome and workspace background (Surface 0).
    pub background: Hsla,
    /// Navigation column; deliberately a step away from the workspace (Surface 1).
    pub sidebar: Hsla,
    /// Primary content surface: panels and grouped content (Surface 2).
    pub surface: Hsla,
    /// Raised surface: popovers, menus, dialogs (Surface 3–4).
    pub surface_raised: Hsla,
    /// Recessed fill: inputs, table heads, secondary buttons.
    pub surface_secondary: Hsla,
    /// Strongest neutral fill: track backgrounds, dividers-as-fill.
    pub surface_tertiary: Hsla,
    /// Hover fill for rows, list items and ghost buttons.
    pub surface_hover: Hsla,
    /// Selected fill for navigation rows and list selection.
    pub surface_selected: Hsla,
    // Lines.
    pub border: Hsla,
    pub border_subtle: Hsla,
    /// Visible outline for inputs and other interactive frames.
    pub border_strong: Hsla,
    // Content.
    pub text_primary: Hsla,
    pub text_secondary: Hsla,
    pub text_tertiary: Hsla,
    // Brand and states.
    /// Solid brand fill. Always paired with `accent_foreground`.
    pub accent: Hsla,
    pub accent_hover: Hsla,
    pub accent_active: Hsla,
    pub accent_foreground: Hsla,
    /// Tinted fill behind selected rows and active navigation.
    pub accent_subtle: Hsla,
    /// Accent used as text or icon on a neutral surface.
    pub accent_text: Hsla,
    pub success: Hsla,
    pub success_subtle: Hsla,
    pub warning: Hsla,
    pub warning_subtle: Hsla,
    pub danger: Hsla,
    pub danger_subtle: Hsla,
    pub info: Hsla,
    pub overlay: Hsla,
}

/// Dark is the primary design target.
///
/// Contrast (WCAG 2.1, sRGB): text 16.2:1 on background / 15.2:1 on surface,
/// secondary 8.5:1, tertiary 4.9:1, white on accent 4.6:1, accent text 8.8:1.
pub fn dark_palette() -> OssereinPalette {
    OssereinPalette {
        background: rgb(0x101114).into(),
        sidebar: rgb(0x0B0C0E).into(),
        surface: rgb(0x17191E).into(),
        surface_raised: rgb(0x1E2127).into(),
        surface_secondary: rgb(0x1B1D22).into(),
        surface_tertiary: rgb(0x24272E).into(),
        surface_hover: rgb(0x202329).into(),
        surface_selected: rgb(0x282C34).into(),
        border: rgb(0x2C3037).into(),
        border_subtle: rgb(0x21242A).into(),
        border_strong: rgb(0x3C414A).into(),
        text_primary: rgb(0xECEDEF).into(),
        text_secondary: rgb(0xA8ACB4).into(),
        text_tertiary: rgb(0x7C8189).into(),
        accent: rgb(0x2F6FEB).into(),
        accent_hover: rgb(0x2A64D6).into(),
        accent_active: rgb(0x2458C2).into(),
        accent_foreground: rgb(0xFFFFFF).into(),
        accent_subtle: rgb(0x182338).into(),
        accent_text: rgb(0x8AB0FF).into(),
        success: rgb(0x46A758).into(),
        success_subtle: rgb(0x16241A).into(),
        warning: rgb(0xD9A441).into(),
        warning_subtle: rgb(0x2A2113).into(),
        danger: rgb(0xE04A4F).into(),
        danger_subtle: rgb(0x2C1618).into(),
        info: rgb(0x5C9BFF).into(),
        overlay: rgba(0x000000AA).into(),
    }
}

/// Light keeps the same roles so a screen flips without redesign.
///
/// This is a soft light theme, not an inversion of the dark one: background is
/// a warm-neutral grey rather than pure white, and surfaces come *up* to white.
/// Contrast: text 16.7:1, secondary 6.8:1, tertiary 4.7:1, white on accent 4.9:1.
pub fn light_palette() -> OssereinPalette {
    OssereinPalette {
        background: rgb(0xF6F7F9).into(),
        sidebar: rgb(0xEFF1F4).into(),
        surface: rgb(0xFFFFFF).into(),
        surface_raised: rgb(0xFFFFFF).into(),
        surface_secondary: rgb(0xF4F5F8).into(),
        surface_tertiary: rgb(0xE9EBEF).into(),
        surface_hover: rgb(0xEEF0F4).into(),
        surface_selected: rgb(0xE4E8EE).into(),
        border: rgb(0xDCDFE5).into(),
        border_subtle: rgb(0xEAECF0).into(),
        border_strong: rgb(0xC5CAD2).into(),
        text_primary: rgb(0x15171A).into(),
        text_secondary: rgb(0x53575E).into(),
        text_tertiary: rgb(0x6A6F77).into(),
        accent: rgb(0x2D6AE3).into(),
        accent_hover: rgb(0x2560D4).into(),
        accent_active: rgb(0x1E52BA).into(),
        accent_foreground: rgb(0xFFFFFF).into(),
        accent_subtle: rgb(0xE8EEFC).into(),
        accent_text: rgb(0x1E5AC8).into(),
        success: rgb(0x18794E).into(),
        success_subtle: rgb(0xE6F4EA).into(),
        warning: rgb(0x946800).into(),
        warning_subtle: rgb(0xFAF0D7).into(),
        danger: rgb(0xCE2C31).into(),
        danger_subtle: rgb(0xFBE7E8).into(),
        info: rgb(0x0B6BCB).into(),
        overlay: rgba(0x0000004D).into(),
    }
}
