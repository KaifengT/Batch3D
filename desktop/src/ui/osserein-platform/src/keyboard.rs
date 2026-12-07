//! Keyboard conventions shared by Windows and macOS.
//!
//! Shortcuts are written once as `primary-modifier` combinations; this module
//! maps them to the platform's real modifier and to the label users expect
//! (Ctrl on Windows, ⌘ on macOS).

use gpui_kit::component::ActiveTheme;
use gpui_kit::prelude::*;
use gpui_kit::*;

use crate::window::Platform;

actions!(
    osserein_ui,
    [FocusSearch, ToggleDensity, ToggleTheme, ToggleSidebar]
);

/// The modifier that owns "primary" shortcuts on this platform.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ModifierKey {
    Control,
    Command,
}

impl ModifierKey {
    pub fn current() -> Self {
        if Platform::current().is_macos() {
            ModifierKey::Command
        } else {
            ModifierKey::Control
        }
    }

    /// The keystroke prefix understood by GPUI.
    pub fn keystroke_prefix(self) -> &'static str {
        match self {
            ModifierKey::Control => "ctrl",
            ModifierKey::Command => "cmd",
        }
    }

    /// The label shown in menus and tooltips.
    pub fn label(self) -> &'static str {
        match self {
            ModifierKey::Control => "Ctrl",
            ModifierKey::Command => "⌘",
        }
    }
}

/// Is the platform's primary modifier currently held?
pub fn is_primary_modifier(modifiers: &Modifiers, cx: &App) -> bool {
    modifiers.secondary(cx)
}

/// Compose a keystroke string, e.g. `shortcut("shift", "d")` → `ctrl-shift-d`.
pub fn shortcut(keys: &str) -> String {
    format!("{}-{}", ModifierKey::current().keystroke_prefix(), keys)
}

/// Compose a primary-modifier keystroke string.
pub fn primary_shortcut(key: &str) -> String {
    shortcut(key)
}

/// Human-readable label for a keystroke string such as `ctrl-shift-d`.
pub fn format_shortcut(keys: &str) -> String {
    let mac = Platform::current().is_macos();
    let mut parts: Vec<String> = Vec::new();
    for part in keys.split('-') {
        let token = match part {
            "ctrl" if mac => continue,
            "cmd" if !mac => continue,
            "secondary" => {
                if mac {
                    continue;
                } else {
                    "Ctrl"
                }
            }
            "ctrl" => "Ctrl",
            "cmd" => "⌘",
            "shift" => {
                if mac {
                    "⇧"
                } else {
                    "Shift"
                }
            }
            "alt" => {
                if mac {
                    "⌥"
                } else {
                    "Alt"
                }
            }
            other => {
                let upper = other.to_uppercase();
                parts.push(upper);
                continue;
            }
        };
        parts.push(token.to_string());
    }

    if mac { parts.join("") } else { parts.join("+") }
}

use gpui_kit::component::button::Button;

/// Keystroke strings are `&'static str` because `KeyBinding::new` stores them.
pub const FOCUS_SEARCH_KEY: &str = if cfg!(target_os = "macos") {
    "cmd-k"
} else {
    "ctrl-k"
};
pub const TOGGLE_DENSITY_KEY: &str = if cfg!(target_os = "macos") {
    "cmd-shift-d"
} else {
    "ctrl-shift-d"
};
pub const TOGGLE_THEME_KEY: &str = if cfg!(target_os = "macos") {
    "cmd-shift-t"
} else {
    "ctrl-shift-t"
};
pub const TOGGLE_SIDEBAR_KEY: &str = if cfg!(target_os = "macos") {
    "cmd-shift-l"
} else {
    "ctrl-shift-l"
};

/// The library-wide shortcut set. Applications bind these once at startup.
pub struct Keymap;

impl Keymap {
    /// Bindings shared by every Osserein application window.
    pub fn default_bindings() -> Vec<KeyBinding> {
        vec![
            KeyBinding::new(FOCUS_SEARCH_KEY, FocusSearch, None),
            KeyBinding::new(TOGGLE_DENSITY_KEY, ToggleDensity, None),
            KeyBinding::new(TOGGLE_THEME_KEY, ToggleTheme, None),
            KeyBinding::new(TOGGLE_SIDEBAR_KEY, ToggleSidebar, None),
        ]
    }

    /// Register the shared bindings on the application.
    pub fn install(cx: &mut App) {
        cx.bind_keys(Self::default_bindings());
    }
}

/// Register the shared bindings on the application (convenience wrapper).
pub fn register_default_keymap(cx: &mut App) {
    Keymap::install(cx);
}

/// A small labelled hint showing a shortcut, used in menus and toolbars.
pub fn shortcut_hint(keys: &str, cx: &mut App) -> impl IntoElement {
    let muted = cx.theme().muted_foreground;
    div()
        .text_size(px(11.))
        .text_color(muted)
        .child(format_shortcut(keys))
}

/// A button that renders its label plus the platform shortcut.
pub fn shortcut_button(
    id: impl Into<ElementId>,
    label: impl Into<SharedString>,
    keys: &str,
) -> Button {
    let label = label.into();
    let hint = format_shortcut(keys);
    Button::new(id).label(label).tooltip(hint)
}
