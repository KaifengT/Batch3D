use crate::preferences::Preferences;
use gpui_kit::{App, Hsla, Window, WindowAppearance, rgb};
use osserein_core::{
    OssereinPalette, OssereinThemeMode, ThemePreference, dark_palette, light_palette,
};
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum AppearanceMode {
    System,
    Light,
    #[default]
    #[serde(other)]
    Dark,
}

impl AppearanceMode {
    fn resolve(self, system: WindowAppearance) -> OssereinThemeMode {
        match self {
            Self::System => ThemePreference::System,
            Self::Light => ThemePreference::Light,
            Self::Dark => ThemePreference::Dark,
        }
        .resolve(system)
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum AccentColor {
    Teal,
    Green,
    Amber,
    Rose,
    Violet,
    #[default]
    #[serde(other)]
    Blue,
}

impl AccentColor {
    pub(crate) const ALL: [Self; 6] = [
        Self::Blue,
        Self::Teal,
        Self::Green,
        Self::Amber,
        Self::Rose,
        Self::Violet,
    ];

    pub(crate) fn label(self) -> &'static str {
        match self {
            Self::Blue => "Blue",
            Self::Teal => "Teal",
            Self::Green => "Green",
            Self::Amber => "Amber",
            Self::Rose => "Rose",
            Self::Violet => "Violet",
        }
    }

    pub(crate) fn swatch(self) -> Hsla {
        match self {
            Self::Blue => dark_palette().accent,
            Self::Teal => rgb(0x0F776F).into(),
            Self::Green => rgb(0x397B40).into(),
            Self::Amber => rgb(0xA6630B).into(),
            Self::Rose => rgb(0xB04471).into(),
            Self::Violet => rgb(0x7951CB).into(),
        }
    }

    pub(crate) fn palette(self, mode: OssereinThemeMode) -> OssereinPalette {
        let dark = mode.is_dark();
        let mut p = if dark {
            dark_palette()
        } else {
            light_palette()
        };
        let dark_ink = match self {
            Self::Blue => return p,
            Self::Teal => 0x75D4C8,
            Self::Green => 0x8BD59B,
            Self::Amber => 0xE9B972,
            Self::Rose => 0xF0A1BC,
            Self::Violet => 0xBDABF8,
        };
        let shadow: Hsla = rgb(0).into();
        p.accent = self.swatch();
        p.accent_hover = p.accent.blend(shadow.opacity(0.09));
        p.accent_active = p.accent.blend(shadow.opacity(0.19));
        p.accent_text = if dark {
            rgb(dark_ink).into()
        } else {
            p.accent_active
        };
        p.accent_subtle = p.surface.blend(p.accent_text.opacity(0.12));
        p
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub(crate) struct AppearancePreferences {
    pub mode: AppearanceMode,
    pub accent: AccentColor,
    pub viewport_opacity: f32,
}

impl Default for AppearancePreferences {
    fn default() -> Self {
        Self {
            mode: AppearanceMode::default(),
            accent: AccentColor::default(),
            viewport_opacity: 0.77,
        }
    }
}

fn apply_for(prefs: AppearancePreferences, system: WindowAppearance, cx: &mut App) {
    let mode = prefs.mode.resolve(system);
    osserein_core::theme::apply_palette(mode, prefs.accent.palette(mode), cx);
}

pub(crate) fn apply(prefs: AppearancePreferences, window: &Window, cx: &mut App) {
    // The native macOS title bar and file panels follow NSApplication's appearance.
    let system = if cfg!(target_os = "macos") {
        cx.set_window_appearance(match prefs.mode {
            AppearanceMode::System => None,
            AppearanceMode::Light => Some(WindowAppearance::Light),
            AppearanceMode::Dark => Some(WindowAppearance::Dark),
        });
        cx.window_appearance()
    } else {
        window.appearance()
    };
    apply_for(prefs, system, cx);
}

pub(crate) fn install(window: &mut Window, cx: &mut App) {
    apply(Preferences::get(cx).appearance, window, cx);
    osserein_platform::watch_appearance(window, |window, cx| {
        let prefs = Preferences::get(cx).appearance;
        if prefs.mode == AppearanceMode::System {
            apply_for(prefs, window.appearance(), cx);
        }
    })
    .detach();
}

#[cfg(test)]
mod tests {
    use super::*;
    use osserein_core::accessibility::{MIN_BODY_CONTRAST, contrast_ratio};

    #[test]
    fn only_system_mode_follows_the_platform() {
        for system in [
            WindowAppearance::Light,
            WindowAppearance::VibrantLight,
            WindowAppearance::Dark,
            WindowAppearance::VibrantDark,
        ] {
            let dark = matches!(
                system,
                WindowAppearance::Dark | WindowAppearance::VibrantDark
            );
            assert_eq!(AppearanceMode::System.resolve(system).is_dark(), dark);
            assert!(AppearanceMode::Dark.resolve(system).is_dark());
            assert!(!AppearanceMode::Light.resolve(system).is_dark());
        }
    }

    #[test]
    fn all_accents_remain_legible_in_both_modes() {
        for mode in [OssereinThemeMode::Dark, OssereinThemeMode::Light] {
            for accent in AccentColor::ALL {
                let p = accent.palette(mode);
                assert!(contrast_ratio(p.accent_foreground, p.accent) >= MIN_BODY_CONTRAST);
                assert!(contrast_ratio(p.accent_text, p.surface_selected) >= MIN_BODY_CONTRAST);
            }
        }
    }
}
