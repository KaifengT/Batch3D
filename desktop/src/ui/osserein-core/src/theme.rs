//! Theme installation on top of GPUI Kit's theme engine.
//!
//! Osserein UI owns the palette and radii; GPUI Kit keeps owning every component
//! token derived from them. Installing a mode loads the official theme for that
//! mode first, then overwrites the semantic colours with the Osserein palette, so
//! component tokens stay consistent with the design system.

use gpui_kit::component::{Theme, ThemeColor, ThemeMode};
use gpui_kit::px;
use gpui_kit::{App, Global, Hsla, WindowAppearance};

use crate::colors::{OssereinPalette, dark_palette, light_palette};
use crate::tokens::Radius;

// Input wells and segmented tracks share the same translucency over a panel.
const CONTROL_FILL_ALPHA: f32 = 0.5;

/// What the user picked in the appearance switch.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ThemePreference {
    System,
    Light,
    #[default]
    Dark,
}

impl ThemePreference {
    pub fn label(self) -> &'static str {
        match self {
            ThemePreference::System => "System",
            ThemePreference::Light => "Light",
            ThemePreference::Dark => "Dark",
        }
    }

    pub fn next(self) -> Self {
        match self {
            ThemePreference::System => ThemePreference::Light,
            ThemePreference::Light => ThemePreference::Dark,
            ThemePreference::Dark => ThemePreference::System,
        }
    }

    /// Resolve the preference against the current OS appearance.
    pub fn resolve(self, appearance: WindowAppearance) -> ThemeMode {
        match self {
            ThemePreference::Light => ThemeMode::Light,
            ThemePreference::Dark => ThemeMode::Dark,
            ThemePreference::System => match appearance {
                WindowAppearance::Dark | WindowAppearance::VibrantDark => ThemeMode::Dark,
                _ => ThemeMode::Light,
            },
        }
    }
}

/// The public name used by the app shell to read the active mode.
pub type OssereinThemeMode = ThemeMode;

/// Is the application currently dark?
pub fn is_dark(cx: &App) -> bool {
    Theme::global(cx).is_dark()
}

/// Install Osserein UI as the active theme for a concrete mode.
pub fn apply_mode(mode: ThemeMode, cx: &mut App) {
    let palette = if mode.is_dark() {
        dark_palette()
    } else {
        light_palette()
    };
    apply_palette(mode, palette, cx);
}

struct InstalledPalette(OssereinPalette);
impl Global for InstalledPalette {}

/// Install an application's palette in both GPUI Kit and Osserein components.
pub fn apply_palette(mode: ThemeMode, palette: OssereinPalette, cx: &mut App) {
    cx.set_global(InstalledPalette(palette));
    // Load the official theme for the mode (registers it in the registry)…
    Theme::change(mode, None, cx);
    // …then replace the semantic palette with the Osserein one. No mode change
    // happens inside this closure, so nothing reloads over the edits.
    Theme::update(cx, |theme| {
        theme.colors = palette_colors(palette);
        // Controls derive their radius from their painted height (¼ of it), so
        // the official widgets that read `theme.radius` follow the same rule as
        // the ones Osserein UI sizes itself. Dialogs and sheets take 12 px. Shadows
        // stay off for ordinary surfaces: depth comes from the surface ladder,
        // and GPUI Kit's overlay shadows are unconditional where they matter.
        theme.radius = Radius::for_height(px(32.));
        theme.radius_lg = Radius::LG;
        theme.window_radius = Radius::SM;
        theme.shadow = false;
        theme.focus_ring = true;
        theme.mono_font_size = px(12.);
    });
}

/// Initialise the theme from a user preference, defaulting to dark.
pub fn init_theme(preference: ThemePreference, cx: &mut App) {
    apply_mode(preference.resolve(cx.window_appearance()), cx);
}

/// Switch to the opposite appearance.
pub fn toggle_mode(cx: &mut App) -> ThemePreference {
    let dark = is_dark(cx);
    let next = if dark {
        ThemePreference::Light
    } else {
        ThemePreference::Dark
    };
    apply_mode(next.resolve(cx.window_appearance()), cx);
    next
}

/// Map the semantic palette onto GPUI Kit's theme colours.
///
/// Only roles GPUI Kit actually reads are touched; anything not listed keeps
/// the official theme value, which is what makes overlays and tables look right
/// without a second layer of hand-tuned constants.
fn palette_colors(p: OssereinPalette) -> ThemeColor {
    // ThemeColor is Copy, so the deref itself is the copy; an extra .clone()
    // would just read as intent we do not have.
    let base = if is_dark_palette(&p) {
        *ThemeColor::dark()
    } else {
        *ThemeColor::light()
    };
    let mut c = base;

    c.background = p.background;
    c.foreground = p.text_primary;
    c.border = p.border;
    c.input = p.border_strong;
    c.ring = p.accent_text;

    // Surfaces.
    c.muted = p.surface_secondary;
    c.muted_foreground = p.text_tertiary;
    c.secondary = p.surface_secondary;
    c.secondary_hover = p.surface_hover;
    c.secondary_active = p.surface_selected;
    c.secondary_foreground = p.text_primary;
    c.accent = p.surface_tertiary;
    c.accent_foreground = p.text_primary;
    // Floating surfaces sit one tier above the panel they cover.
    c.popover = p.surface_raised;
    c.popover_foreground = p.text_primary;
    c.group_box = p.surface;
    c.group_box_foreground = p.text_primary;
    c.sidebar = p.sidebar;
    c.sidebar_foreground = p.text_secondary;
    c.sidebar_border = p.border_subtle;
    let clear = p.background.opacity(0.);
    c.sidebar_accent = clear;
    c.sidebar_accent_foreground = p.accent_text;
    c.sidebar_primary = clear;
    c.sidebar_primary_foreground = p.accent_text;

    // Primary action.
    c.primary = p.accent;
    c.primary_hover = p.accent_hover;
    c.primary_active = p.accent_active;
    c.primary_foreground = p.accent_foreground;

    // Button surfaces rest clear over the same glass as their parent. Give
    // pointer feedback with a tint derived from the action's own foreground.
    let hover = |ink: Hsla| ink.opacity(0.08);
    let pressed = |ink: Hsla| ink.opacity(0.15);
    c.button = clear;
    c.button_hover = hover(p.text_primary);
    c.button_active = pressed(p.text_primary);
    c.button_foreground = p.text_primary;
    c.button_primary = clear;
    c.button_primary_hover = hover(p.accent_text);
    c.button_primary_active = pressed(p.accent_text);
    c.button_primary_foreground = p.accent_text;
    c.button_secondary = clear;
    c.button_secondary_hover = c.button_hover;
    c.button_secondary_active = c.button_active;
    c.button_secondary_foreground = p.text_primary;

    // States.
    c.success = p.success;
    c.success_hover = p.success;
    c.success_active = p.success;
    c.success_foreground = p.accent_foreground;
    c.warning = p.warning;
    c.warning_hover = p.warning;
    c.warning_active = p.warning;
    c.warning_foreground = p.accent_foreground;
    c.danger = p.danger;
    c.danger_hover = p.danger;
    c.danger_active = p.danger;
    c.danger_foreground = p.accent_foreground;
    c.info = p.info;
    c.info_hover = p.info;
    c.info_active = p.info;
    c.info_foreground = p.accent_foreground;
    c.button_danger = clear;
    c.button_danger_hover = hover(p.danger);
    c.button_danger_active = pressed(p.danger);
    c.button_danger_foreground = p.danger;
    c.button_warning = clear;
    c.button_warning_hover = hover(p.warning);
    c.button_warning_active = pressed(p.warning);
    c.button_warning_foreground = p.warning;
    c.button_success = clear;
    c.button_success_hover = hover(p.success);
    c.button_success_active = pressed(p.success);
    c.button_success_foreground = p.success;
    c.button_info = clear;
    c.button_info_hover = hover(p.info);
    c.button_info_active = pressed(p.info);
    c.button_info_foreground = p.info;

    // Lists, tabs and tables.
    c.list = p.surface;
    c.list_hover = p.surface_hover;
    c.list_active = p.surface_selected;
    c.list_active_border = p.accent;
    c.list_even = p.surface_secondary;
    c.list_head = p.surface_secondary;
    c.tab = p.surface;
    c.tab_active = p.surface_selected;
    c.tab_active_foreground = p.text_primary;
    c.tab_bar = p.surface;
    let track = if is_dark_palette(&p) {
        p.sidebar
    } else {
        p.surface_tertiary
    };
    c.tab_bar_segmented = track.opacity(CONTROL_FILL_ALPHA);
    c.tab_foreground = p.text_secondary;
    c.table = p.surface;
    c.table_head = p.surface_secondary;
    c.table_head_foreground = p.text_secondary;
    c.table_even = p.surface_secondary;
    c.table_hover = p.surface_hover;
    c.table_active = p.surface_selected;
    c.table_active_border = p.accent;
    c.table_row_border = p.border_subtle;
    c.table_foot = p.surface;
    c.table_foot_foreground = p.text_secondary;

    // Chrome.
    //
    // The title bar, the sidebar and the gutter around the document are one
    // glass sheet, painted once by the application root (see `glass`). Each
    // region is transparent here: letting the components paint their own tint
    // would stack a second translucent layer on the first, push the sheet
    // towards opaque, and bring back the seams the shared sheet removes.
    // Their hairlines go with them, so the document frame is the only edge.
    let glass_vanish = p.sidebar.opacity(0.0);
    c.title_bar = glass_vanish;
    c.title_bar_border = glass_vanish;
    c.sidebar = glass_vanish;
    c.sidebar_border = glass_vanish;
    c.status_bar = p.sidebar;
    c.status_bar_border = p.border_subtle;
    c.window_border = p.border;
    c.overlay = p.overlay;
    c.selection = p.accent_subtle;
    c.caret = p.accent_text;
    c.link = p.accent_text;
    c.link_hover = p.accent_text;
    c.link_active = p.accent_text;

    // Scrolling and switches.
    //
    // The scrollbar track is invisible: GPUI Kit paints the track across the
    // whole 16 px hit area, so any opaque value reads as a slab laid over the
    // chrome (a white bar on the light sidebar). Only the thumb carries colour,
    // and it is a neutral at partial alpha so one thumb works on the glass
    // chrome, on the document surface and inside dialogs.
    c.scrollbar = p.sidebar.opacity(0.0);
    c.scrollbar_thumb = if is_dark_palette(&p) {
        p.text_tertiary.opacity(0.7)
    } else {
        p.text_tertiary.opacity(0.5)
    };
    c.scrollbar_thumb_hover = if is_dark_palette(&p) {
        p.text_secondary.opacity(0.9)
    } else {
        p.text_secondary.opacity(0.75)
    };
    // The switch track is neutral when off: the accent belongs to the checked
    // state alone. Mapping this token to `accent` painted every switch blue
    // regardless of state, because GPUI Kit uses `switch` as the unchecked
    // track colour and only overrides it with `primary` when checked.
    // The thumb stays light so it reads on both the neutral track and the
    // accent track; the light palette needs a darker off-track for the white
    // thumb to stay perceivable (>= 3:1, WCAG 1.4.11).
    c.switch = if is_dark_palette(&p) {
        p.border_strong
    } else {
        p.text_tertiary
    };
    c.switch_thumb = p.accent_foreground;
    c.skeleton = p.surface_secondary;
    c.slider_bar = p.accent_text;
    c.slider_thumb = p.accent;
    c.progress_bar = p.accent;
    c.description_list_label = p.surface_secondary;
    c.description_list_label_foreground = p.text_secondary;
    c.drag_border = p.accent_text;
    c.drop_target = p.accent_subtle;

    // Charts keep the palette coherent rather than the stock rainbow.
    c.chart_1 = p.accent_text;
    c.chart_2 = p.success;
    c.chart_3 = p.warning;
    c.chart_4 = p.info;
    c.chart_5 = p.danger;
    c.chart_grid = p.border_subtle;

    c
}

fn is_dark_palette(p: &OssereinPalette) -> bool {
    // The background lightness is the reliable discriminator between the two
    // palettes (dark is near-black, light is near-white).
    p.background.l < 0.5
}

/// A colour token helper for callers that only have the active theme.
pub fn border_subtle(cx: &App) -> Hsla {
    active_palette(cx).border_subtle
}

/// Opacity of the chrome sheet, per theme, adjustable at runtime.
///
/// Dark chrome needs a heavier tint to stay readable over a bright wallpaper;
/// light chrome can stay thinner because its own value is already high. The
/// defaults are the shipped values; the gallery exposes a slider so a designer
/// can trade transparency against text contrast and see the cost immediately.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OssereinGlassTint {
    pub dark: f32,
    pub light: f32,
}

impl Default for OssereinGlassTint {
    fn default() -> Self {
        Self {
            dark: DEFAULT_GLASS_ALPHA_DARK,
            light: DEFAULT_GLASS_ALPHA_LIGHT,
        }
    }
}

impl Global for OssereinGlassTint {}

const DEFAULT_GLASS_ALPHA_DARK: f32 = 0.82;
const DEFAULT_GLASS_ALPHA_LIGHT: f32 = 0.74;

/// Lowest tint the slider offers. At 0.58 the dark sheet still reaches 4.5:1
/// against a white wallpaper (the worst case), so the slider cannot produce a
/// chrome label that fails WCAG AA; 0.55 would land at 4.1:1.
pub const GLASS_TINT_MIN: f32 = 0.58;

/// Full tint: the sheet becomes opaque and the backdrop stops showing.
pub const GLASS_TINT_MAX: f32 = 0.98;

impl OssereinGlassTint {
    /// The tint in force (defaults when nothing has set one).
    pub fn current(cx: &App) -> Self {
        cx.try_global::<OssereinGlassTint>()
            .copied()
            .unwrap_or_default()
    }

    /// Replace the tint. Panels repaint on the next frame; invalid text
    /// contrast is allowed on purpose — the caller shows the cost.
    pub fn set(cx: &mut App, tint: Self) {
        let tint = Self {
            dark: tint.dark.clamp(GLASS_TINT_MIN, GLASS_TINT_MAX),
            light: tint.light.clamp(GLASS_TINT_MIN, GLASS_TINT_MAX),
        };
        if Self::current(cx) != tint {
            cx.set_global(tint);
        }
    }

    /// Tint for a palette (dark chrome is denser than light).
    pub fn alpha(&self, dark: bool) -> f32 {
        if dark { self.dark } else { self.light }
    }
}

/// The translucent sheet behind the window chrome.
///
/// One colour for the title bar, the sidebar and the gutter around the
/// document: they are painted by a single element, so there is no seam where
/// the three regions meet. The window must be composited with a blurred
/// backdrop (`WindowBackgroundAppearance::Blurred`) for the sheet to read as
/// glass; over an opaque window it is simply a flat tint.
pub fn glass(cx: &App) -> Hsla {
    let p = active_palette(cx);
    let alpha = OssereinGlassTint::current(cx).alpha(is_dark_palette(&p));
    p.sidebar.opacity(alpha)
}

/// The tinted sheet flattened over an opaque backdrop.
///
/// This is what the chrome actually looks like on screen once the compositor
/// has blurred what is behind the window, so contrast checks measure the blend
/// rather than the token's own value.
pub fn glass_over(cx: &App, backdrop: Hsla) -> Hsla {
    crate::accessibility::over(glass(cx), backdrop)
}

/// The opaque document surface drawn inside the rounded frame.
///
/// Everything the user reads sits here: the glass sheet is chrome only, never
/// a backdrop for body text.
pub fn document(cx: &App) -> Hsla {
    active_palette(cx).background
}

/// The active Osserein palette (useful for Gallery token previews).
pub fn active_palette(cx: &App) -> OssereinPalette {
    if let Some(installed) = cx.try_global::<InstalledPalette>()
        && is_dark_palette(&installed.0) == is_dark(cx)
    {
        return installed.0;
    }
    if is_dark(cx) {
        dark_palette()
    } else {
        light_palette()
    }
}

/// Recessed fill for single-line, multi-line and numeric text fields.
pub fn field_fill(cx: &App) -> Hsla {
    active_palette(cx)
        .surface_secondary
        .opacity(CONTROL_FILL_ALPHA)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn button_transparency_is_independent_of_segment_selection() {
        for palette in [dark_palette(), light_palette()] {
            let colors = palette_colors(palette);
            for fill in [
                colors.button,
                colors.button_secondary,
                colors.button_primary,
                colors.button_danger,
                colors.button_warning,
                colors.button_success,
                colors.button_info,
            ] {
                assert_eq!(fill.a, 0.);
            }
            assert_eq!(colors.button_primary_foreground, palette.accent_text);
            assert_eq!(colors.primary, palette.accent);
            assert_eq!(colors.primary_foreground, palette.accent_foreground);
            assert_eq!(colors.tab_bar_segmented.a, CONTROL_FILL_ALPHA);
        }
    }
}
