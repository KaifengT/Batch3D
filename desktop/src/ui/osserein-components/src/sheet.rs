//! Sheets: a side panel for multi-step or side-by-side work.
//!
//! Re-exported rather than wrapped — `Sheet::new` needs the live `Window`, so
//! the calling view builds it and owns the position in its tree.

pub use gpui_kit::component::sheet::Sheet;

use gpui_kit::*;

/// A right-side sheet, the default placement.
pub fn side_sheet(window: &mut Window, cx: &mut App) -> Sheet {
    Sheet::new(window, cx)
}
