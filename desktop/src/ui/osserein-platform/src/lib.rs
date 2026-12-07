//! Osserein UI platform adaptation layer.
//!
//! The interface is shared; only the 20% that genuinely differs between Windows
//! and macOS lives in the platform modules. Everything here is a bridge, never a
//! reimplementation of GPUI's own window or keyboard handling.

pub mod keyboard;
pub mod window;

#[cfg(target_os = "macos")]
pub mod macos;
#[cfg(target_os = "windows")]
pub mod windows;

pub use keyboard::{
    Keymap, ModifierKey, format_shortcut, is_primary_modifier, primary_shortcut,
    register_default_keymap, shortcut,
};
pub use window::{
    GlassSurface, OssereinTitleBar, Platform, app_window_options, install_glass, watch_appearance,
    window_appearance_is_dark, with_glass, wordmark,
};
