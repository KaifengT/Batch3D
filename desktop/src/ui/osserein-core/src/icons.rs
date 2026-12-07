//! Icon re-exports.
//!
//! The full Lucide catalog (1830 glyphs) is available as `AssetIconName`; the
//! component set (106 glyphs) is `IconName` and is what GPUI Kit components
//! expect. Both implement `IconNamed`, so `Icon::new` accepts either.

pub use gpui_kit::assets::IconName as AssetIconName;
pub use gpui_kit::component::{Icon, IconName};

/// The asset bundle, required for every icon to render.
pub use gpui_kit::assets::Assets;

/// Build an icon with the default sizing; callers set size and colour.
pub fn icon(name: impl Into<Icon>) -> Icon {
    Icon::new(name)
}
