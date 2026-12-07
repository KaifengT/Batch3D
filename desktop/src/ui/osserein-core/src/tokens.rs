//! Spacing, radius, motion, icon, density and layout tokens.
//!
//! Spacing follows a 4 px base. Layout-critical sizes (title bar, sidebar) are
//! kept separate on purpose: they are structural, not rhythm.
//!
//! Radius is a *tier system*, not one value applied everywhere: a badge is not
//! a dialog. The tiers below are the ones the Fluent Desktop refinement settled
//! on (Phase 1.1) and every component maps to exactly one of them.

use gpui_kit::{App, Global, Pixels, px};

/// Spacing scale. Values are the single source of truth for rhythm.
pub struct Space;

impl Space {
    pub const XXS: Pixels = px(2.);
    pub const XS: Pixels = px(4.);
    pub const SM: Pixels = px(8.);
    pub const MD: Pixels = px(12.);
    pub const LG: Pixels = px(16.);
    pub const XL: Pixels = px(24.);
    pub const XXL: Pixels = px(32.);
    pub const XXXL: Pixels = px(40.);
}

/// Corner radii. Five tiers, each visibly different from its neighbour; only a
/// genuine circle or pill uses `FULL`.
///
/// | Tier | Use |
/// | --- | --- |
/// | `XS` 4 | status badges, checkbox boxes, colour chips |
/// | `SM` 6 | buttons, inputs, tabs, navigation rows |
/// | `MD` 8 | panels, popovers, menu surfaces |
/// | `LG` 12 | dialogs, sheets, large containers |
/// | `XL` 16 | full-window media surfaces |
pub struct Radius;

impl Radius {
    /// Small marks: badges, checkbox boxes, colour chips.
    pub const XS: Pixels = px(4.);
    /// Controls: buttons, inputs, tabs, nav rows.
    pub const SM: Pixels = px(6.);
    /// Panels and popovers.
    pub const MD: Pixels = px(8.);
    /// Dialogs and large floating surfaces.
    pub const LG: Pixels = px(12.);
    /// Oversized media surfaces and full-bleed containers.
    pub const XL: Pixels = px(16.);
    pub const FULL: Pixels = px(9999.);

    /// Fraction of a control's height used as its corner radius. One number
    /// drives every sized control, so a 24 px chip and a 44 px field keep the
    /// same corner *curvature* instead of sharing one tier value.
    pub const CONTROL_RATIO: f32 = 0.25;
    /// Fraction of a surface's shorter side used as its corner radius.
    pub const SURFACE_RATIO: f32 = 0.06;

    /// Radius for a control painted at `height`. Scales with the control rather
    /// than snapping to a tier: 20 → 5, 28 → 7, 32 → 8, 44 → 10.
    pub fn for_height(height: Pixels) -> Pixels {
        px((height.as_f32() * Self::CONTROL_RATIO).clamp(Self::XS.as_f32(), 10.))
    }

    /// Radius for a surface, derived from its shorter side so a wide panel and a
    /// square dialog do not read as different geometry.
    pub fn for_surface(width: Pixels, height: Pixels) -> Pixels {
        let side = width.as_f32().min(height.as_f32());
        px((side * Self::SURFACE_RATIO).clamp(Self::MD.as_f32(), Self::XL.as_f32()))
    }
}

/// Motion durations. Fast = hover/press, base = overlays, slow = sheets.
///
/// These mirror the Fluent 2 guidance: nothing above 200 ms for a control
/// response, nothing spring-based, nothing that delays the next click.
pub struct Motion;

impl Motion {
    pub const INSTANT: u64 = 60;
    /// Hover and pressed feedback (100–140 ms).
    pub const FAST: u64 = 120;
    /// Popovers, tooltips, toasts, dialogs (160–200 ms).
    pub const BASE: u64 = 180;
    pub const SLOW: u64 = 260;
}

/// Icon sizes in logical pixels.
pub struct IconSize;

impl IconSize {
    pub const SM: Pixels = px(14.);
    pub const MD: Pixels = px(16.);
    pub const LG: Pixels = px(20.);
}

/// Structural layout sizes shared by every Osserein UI application shell.
pub struct Layout;

impl Layout {
    pub const TITLE_BAR_HEIGHT: Pixels = px(44.);
    pub const SIDEBAR_WIDTH: Pixels = px(236.);
    pub const SIDEBAR_COLLAPSED_WIDTH: Pixels = px(56.);
    pub const STATUS_BAR_HEIGHT: Pixels = px(26.);
    /// Navigation row height and the gap between rows inside one group.
    pub const NAV_ROW_HEIGHT: Pixels = px(28.);
    pub const NAV_ROW_GAP: Pixels = px(4.);
    pub const NAV_GROUP_GAP: Pixels = px(16.);
    /// Page skeleton: content column and reading measure.
    pub const PAGE_PADDING_X: Pixels = px(40.);
    pub const PAGE_PADDING_TOP: Pixels = px(36.);
    pub const PAGE_PADDING_BOTTOM: Pixels = px(48.);
    pub const CONTENT_MAX_WIDTH: Pixels = px(1080.);
    /// Reading measure for prose blocks; longer lines are harder to scan.
    pub const READING_MAX_WIDTH: Pixels = px(680.);
    /// Vertical rhythm between page blocks.
    pub const SECTION_GAP: Pixels = px(44.);
    /// Wider column for three-up media grids and data tables.
    pub const CONTENT_WIDE_MAX_WIDTH: Pixels = px(1160.);
    pub const PREVIEW_MIN_HEIGHT: Pixels = px(120.);
    pub const TOOLBAR_HEIGHT: Pixels = px(48.);
    /// Default dialog width. Dialog copy stays readable at this measure.
    pub const DIALOG_WIDTH: Pixels = px(440.);
    /// Panel measures used by the component gallery and application panes.
    pub const PANE_MAX_WIDTH: Pixels = px(660.);
    pub const EMPTY_PANE_MAX_WIDTH: Pixels = px(560.);
    /// Status dot used by badges and engine rows (not on the 4 px grid by design).
    pub const DOT_SIZE: Pixels = px(6.);
    /// Product mark square used inside sidebar headers.
    pub const MARK_SIZE: Pixels = px(26.);
    /// Media card width for asset grids (three fit a 1180 px content column).
    pub const ASSET_CARD_WIDTH: Pixels = px(368.);
    /// Cover thumbnail height inside an asset card.
    pub const ASSET_THUMB_HEIGHT: Pixels = px(176.);
    /// Fixed table columns: label, duration, check detail, name, resolution, size.
    pub const COL_LABEL: Pixels = px(96.);
    pub const COL_DURATION: Pixels = px(88.);
    pub const COL_CHECK: Pixels = px(112.);
    pub const COL_NAME: Pixels = px(152.);
    pub const COL_RESOLUTION: Pixels = px(96.);
    pub const COL_BYTES: Pixels = px(88.);
    /// Row ordinal column.
    pub const COL_INDEX: Pixels = px(40.);
    /// Narrative columns that carry a name plus a caption line.
    pub const COL_STORY: Pixels = px(200.);
    pub const COL_MEDIA_THUMB: Pixels = px(132.);
}

/// Component density. Compact targets data-dense workbenches; comfortable is
/// the default desktop look.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Density {
    Compact,
    #[default]
    Comfortable,
}

impl Density {
    pub fn label(self) -> &'static str {
        match self {
            Density::Compact => "Compact",
            Density::Comfortable => "Comfortable",
        }
    }

    /// Height of a standard control (button, select, icon button).
    pub fn control_height(self) -> Pixels {
        match self {
            Density::Compact => px(28.),
            Density::Comfortable => px(32.),
        }
    }

    /// Height of a text field. It follows the control ladder of the underlying
    /// input component (Medium `h_8` / Small `h_6`), so the token must not
    /// disagree with what is actually painted.
    pub fn input_height(self) -> Pixels {
        match self {
            Density::Compact => px(24.),
            Density::Comfortable => px(32.),
        }
    }

    /// Vertical inset inside a control, used for padding tokens.
    pub fn control_pad_y(self) -> Pixels {
        match self {
            Density::Compact => px(4.),
            Density::Comfortable => px(6.),
        }
    }

    /// Horizontal inset inside a control.
    pub fn control_pad_x(self) -> Pixels {
        match self {
            Density::Compact => px(10.),
            Density::Comfortable => px(12.),
        }
    }

    /// Height of a list row in data surfaces.
    pub fn row_height(self) -> Pixels {
        match self {
            Density::Compact => px(28.),
            Density::Comfortable => px(34.),
        }
    }

    /// Preferred icon size inside controls.
    pub fn icon_size(self) -> Pixels {
        match self {
            Density::Compact => IconSize::SM,
            Density::Comfortable => IconSize::MD,
        }
    }

    /// Navigation row height. The sidebar is the one surface that keeps a fixed
    /// rhythm across densities: switching density must not reflow the shell.
    pub fn nav_row_height(self) -> Pixels {
        Layout::NAV_ROW_HEIGHT
    }

    pub fn toggle(self) -> Self {
        match self {
            Density::Compact => Density::Comfortable,
            Density::Comfortable => Density::Compact,
        }
    }
}

/// Application-wide density stored as a GPUI global.
#[derive(Clone, Copy, Debug)]
pub struct OssereinDensity(pub Density);

impl Global for OssereinDensity {}

impl Default for OssereinDensity {
    fn default() -> Self {
        Self(Density::Comfortable)
    }
}

impl OssereinDensity {
    /// Read the active density, falling back to comfortable.
    pub fn current(cx: &App) -> Density {
        cx.try_global::<OssereinDensity>()
            .map(|density| density.0)
            .unwrap_or_default()
    }

    /// Install a density (idempotent).
    pub fn set(cx: &mut App, density: Density) {
        if cx.try_global::<OssereinDensity>().map(|d| d.0) != Some(density) {
            cx.set_global(OssereinDensity(density));
            cx.refresh_windows();
        }
    }
}
#[cfg(test)]
mod tests {
    use super::*;

    fn approx(pixels: Pixels, expected: f32) -> bool {
        (pixels.as_f32() - expected).abs() < 0.01
    }

    /// The radius of a control has to follow its height, otherwise a 28 px chip
    /// and a 44 px field end up with the same corner and one of them looks wrong.
    #[test]
    fn control_radius_scales_with_height() {
        for (height, expected) in [
            (20.0, 5.0),
            (24.0, 6.0),
            (28.0, 7.0),
            (32.0, 8.0),
            (36.0, 9.0),
        ] {
            let radius = Radius::for_height(px(height));
            assert!(
                approx(radius, expected),
                "height {height} -> {radius:?}, expected {expected}"
            );
        }
    }

    #[test]
    fn control_radius_clamps_to_xs_and_ten() {
        assert!(approx(Radius::for_height(px(4.)), Radius::XS.as_f32()));
        assert!(approx(Radius::for_height(px(44.)), 10.0));
        assert!(approx(Radius::for_height(px(200.)), 10.0));
    }

    /// Surfaces derive their radius from the shorter side, clamped to the
    /// panel tier range, so a wide pane and a square dialog stay in one family.
    #[test]
    fn surface_radius_uses_shorter_side_and_stays_in_tier_range() {
        assert!(approx(
            Radius::for_surface(px(100.), px(60.)),
            Radius::MD.as_f32()
        ));
        assert!(approx(
            Radius::for_surface(px(440.), px(300.)),
            Radius::XL.as_f32()
        ));
        assert!(approx(
            Radius::for_surface(px(236.), px(900.)),
            236.0 * Radius::SURFACE_RATIO
        ));
    }

    /// Density is a ladder, not a single number: fields and rows do not move in
    /// lockstep with controls, and the navigation rhythm never moves at all.
    #[test]
    fn density_ladder_matches_the_documented_values() {
        let comfortable = Density::Comfortable;
        let compact = Density::Compact;

        assert!(approx(comfortable.control_height(), 32.0));
        assert!(approx(compact.control_height(), 28.0));
        assert!(approx(comfortable.input_height(), 32.0));
        assert!(approx(compact.input_height(), 24.0));
        assert!(approx(comfortable.row_height(), 34.0));
        assert!(approx(compact.row_height(), 28.0));

        assert!(approx(
            comfortable.nav_row_height(),
            Layout::NAV_ROW_HEIGHT.as_f32()
        ));
        assert!(approx(
            compact.nav_row_height(),
            Layout::NAV_ROW_HEIGHT.as_f32()
        ));
        assert_eq!(comfortable.toggle(), compact);
        assert_eq!(compact.toggle(), comfortable);
    }
}
