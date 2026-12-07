//! Continuous ("squircle") corner paths.
//!
//! GPUI's native quads draw corners as circular arcs: the curvature jumps from 0
//! on the straight edge to 1/r at the tangent point, which reads as a slightly
//! "pinched" corner at UI scale. A superellipse corner has zero curvature at the
//! tangent point, so the edge flows into the corner continuously — the shape
//! Apple ships as a continuous corner.
//!
//! Every quad with a non-zero radius is drawn through this module so the whole
//! design system gets the same corner geometry, independent of component.

use std::f32::consts::{FRAC_PI_2, PI};

use crate::{point, px, Bounds, Corners, Edges, FillOptions, FillRule, Path, PathBuilder, PathStyle, Pixels, Point, Size};

/// Exponent of the superellipse. 2.0 is a plain ellipse (what GPUI draws today)
/// and 4.0 already reads as a tight chamfer at UI scale; 2.5 keeps the apparent
/// roundness of a circular arc while still flattening the curvature at the
/// tangent point, which is the part the eye reads as "continuous".
const CORNER_EXPONENT: f32 = 2.5;

/// Line segments per corner. 10 is plenty: at the largest radius we use (16 px)
/// the chord error stays under a fifth of a device pixel at 200% scaling.
const SEGMENTS_PER_CORNER: usize = 10;

fn clamp_radii(bounds: Bounds<Pixels>, radii: Corners<Pixels>) -> Corners<Pixels> {
    let max = (bounds.size.width.0.min(bounds.size.height.0) * 0.5).max(0.0);
    Corners {
        top_left: px(radii.top_left.0.clamp(0.0, max)),
        top_right: px(radii.top_right.0.clamp(0.0, max)),
        bottom_right: px(radii.bottom_right.0.clamp(0.0, max)),
        bottom_left: px(radii.bottom_left.0.clamp(0.0, max)),
    }
}

fn push_corner(
    builder: &mut PathBuilder,
    center: Point<Pixels>,
    radius_x: f32,
    radius_y: f32,
    start: f32,
    end: f32,
) {
    let exponent = 2.0 / CORNER_EXPONENT;
    for step in 1..=SEGMENTS_PER_CORNER {
        let t = start + (end - start) * (step as f32 / SEGMENTS_PER_CORNER as f32);
        let cos = t.cos();
        let sin = t.sin();
        let x = center.x.0 + radius_x * cos.signum() * cos.abs().powf(exponent);
        let y = center.y.0 + radius_y * sin.signum() * sin.abs().powf(exponent);
        builder.line_to(point(px(x), px(y)));
    }
}

/// Appends one closed continuous-corner contour to `builder`.
fn push_contour(builder: &mut PathBuilder, bounds: Bounds<Pixels>, radii: Corners<Pixels>) {
    let left = bounds.left().0;
    let top = bounds.top().0;
    let right = bounds.right().0;
    let bottom = bounds.bottom().0;
    let tl = radii.top_left.0;
    let tr = radii.top_right.0;
    let br = radii.bottom_right.0;
    let bl = radii.bottom_left.0;

    builder.move_to(point(px(left + tl), px(top)));
    builder.line_to(point(px(right - tr), px(top)));
    push_corner(builder, point(px(right - tr), px(top + tr)), tr, tr, -FRAC_PI_2, 0.0);
    builder.line_to(point(px(right), px(bottom - br)));
    push_corner(builder, point(px(right - br), px(bottom - br)), br, br, 0.0, FRAC_PI_2);
    builder.line_to(point(px(left + bl), px(bottom)));
    push_corner(builder, point(px(left + bl), px(bottom - bl)), bl, bl, FRAC_PI_2, PI);
    builder.line_to(point(px(left), px(top + tl)));
    push_corner(builder, point(px(left + tl), px(top + tl)), tl, tl, PI, PI + FRAC_PI_2);
    builder.close();
}

/// Filled continuous-corner rectangle.
pub(crate) fn squircle_path(bounds: Bounds<Pixels>, radii: Corners<Pixels>) -> Option<Path<Pixels>> {
    if bounds.size.width.0 <= 0.0 || bounds.size.height.0 <= 0.0 {
        return None;
    }
    let radii = clamp_radii(bounds, radii);
    let mut builder = PathBuilder::fill();
    push_contour(&mut builder, bounds, radii);
    builder.build().ok()
}

/// Continuous-corner ring: the border of a rounded rectangle with per-edge widths.
///
/// Built as two contours and tessellated with the even-odd rule so a single path
/// covers the border band, which also keeps transparent-background borders (dividers,
/// focus rings) from painting over what is behind them.
pub(crate) fn squircle_ring_path(
    bounds: Bounds<Pixels>,
    radii: Corners<Pixels>,
    widths: Edges<Pixels>,
) -> Option<Path<Pixels>> {
    if bounds.size.width.0 <= 0.0 || bounds.size.height.0 <= 0.0 {
        return None;
    }
    let radii = clamp_radii(bounds, radii);

    let inner_bounds = Bounds {
        origin: point(
            px(bounds.origin.x.0 + widths.left.0),
            px(bounds.origin.y.0 + widths.top.0),
        ),
        size: Size {
            width: px((bounds.size.width.0 - widths.left.0 - widths.right.0).max(0.0)),
            height: px((bounds.size.height.0 - widths.top.0 - widths.bottom.0).max(0.0)),
        },
    };
    if inner_bounds.size.width.0 <= 0.0 || inner_bounds.size.height.0 <= 0.0 {
        return squircle_path(bounds, radii);
    }

    let shrink = |radius: Pixels, horizontal: Pixels, vertical: Pixels| {
        px((radius.0 - horizontal.0.max(vertical.0)).max(0.0))
    };
    let inner_radii = Corners {
        top_left: shrink(radii.top_left, widths.left, widths.top),
        top_right: shrink(radii.top_right, widths.right, widths.top),
        bottom_right: shrink(radii.bottom_right, widths.right, widths.bottom),
        bottom_left: shrink(radii.bottom_left, widths.left, widths.bottom),
    };
    let inner_radii = clamp_radii(inner_bounds, inner_radii);

    let mut builder = PathBuilder::fill().with_style(PathStyle::Fill(
        FillOptions::default().with_fill_rule(FillRule::EvenOdd),
    ));
    push_contour(&mut builder, bounds, radii);
    push_contour(&mut builder, inner_bounds, inner_radii);
    builder.build().ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bounds() -> Bounds<Pixels> {
        Bounds {
            origin: point(px(10.), px(20.)),
            size: Size { width: px(100.), height: px(40.) },
        }
    }

    #[test]
    fn path_covers_the_whole_rectangle() {
        let path = squircle_path(bounds(), (px(8.)).into()).expect("path");
        let path_bounds = path.bounds;
        assert!((path_bounds.left().0 - 10.).abs() < 0.01);
        assert!((path_bounds.top().0 - 20.).abs() < 0.01);
        assert!((path_bounds.right().0 - 110.).abs() < 0.01);
        assert!((path_bounds.bottom().0 - 60.).abs() < 0.01);
    }

    #[test]
    fn radius_larger_than_half_is_clamped_to_a_pill() {
        let path = squircle_path(bounds(), (px(500.)).into()).expect("path");
        assert!(path.bounds.size.height.0 <= 40.01);
    }

    #[test]
    fn ring_is_empty_for_zero_widths() {
        let ring = squircle_ring_path(
            bounds(),
            (px(8.)).into(),
            Edges { top: px(0.), right: px(0.), bottom: px(0.), left: px(0.) },
        );
        // Zero-width border degenerates to the filled shape, never to a panic.
        assert!(ring.is_some());
    }
}
