//! Osserein UI Core — design tokens, palette, theme and typography.
//!
//! Every value a Osserein UI surface may use lives here. Business pages must not
//! define colours, spacing or radii themselves; they read these tokens (or the
//! helpers in `osserein-components`) so light and dark stay in step.

pub mod accessibility;
pub mod colors;
pub mod icons;
pub mod theme;
pub mod tokens;
pub mod typography;

pub use colors::{OssereinPalette, dark_palette, light_palette};
pub use theme::{
    GLASS_TINT_MAX, GLASS_TINT_MIN, OssereinGlassTint, OssereinThemeMode, ThemePreference,
    active_palette, apply_mode, glass, glass_over, init_theme, is_dark, toggle_mode,
};
pub use tokens::{Density, IconSize, Layout, Motion, OssereinDensity, Radius, Space};
pub use typography::{OssereinTextExt, TextRole, role_line_height, role_size, role_weight};
