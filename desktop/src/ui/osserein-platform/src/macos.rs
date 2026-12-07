//! macOS adaptation: traffic lights, title bar insets, material surfaces.

use gpui_kit::*;

/// Default traffic light position inside the custom title bar.
pub fn traffic_light_position() -> Point<Pixels> {
    point(px(14.), px(14.))
}

/// Horizontal space the traffic lights occupy.
pub fn title_bar_inset() -> Pixels {
    px(78.)
}

/// macOS renders its own window buttons; never draw a second set.
pub fn uses_native_controls() -> bool {
    true
}

/// macOS expects the system menu bar to carry every shortcut, with ⌘ symbols.
pub fn menu_shortcut_label(keys: &str) -> String {
    crate::keyboard::format_shortcut(keys)
}

/// Whether the reduced-transparency accessibility setting is on.
///
/// GPUI exposes this through the window appearance (Vibrant* means materials are
/// allowed), so callers should query `window.appearance()` instead of guessing.
pub fn materials_available(appearance: WindowAppearance) -> bool {
    matches!(
        appearance,
        WindowAppearance::VibrantLight | WindowAppearance::VibrantDark
    )
}

/// A one-line description for diagnostics.
pub fn platform_summary() -> String {
    "macOS · 原生 traffic lights · 系统菜单栏".to_string()
}
