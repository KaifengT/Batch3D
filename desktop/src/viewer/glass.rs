use super::*;
use image::{ImageBuffer, Rgba, imageops};

/// Back the four exposed corners with the same glass as the adjacent chrome.
/// The center stays open to the native backdrop, even for a fully clear scene.
pub(super) fn viewport_corners(chrome: Hsla) -> impl IntoElement {
    canvas(
        |_, _, _| (),
        move |bounds, (), window, _| {
            let radius = Radius::LG
                .min(bounds.size.width * 0.5)
                .min(bounds.size.height * 0.5);
            if radius <= px(0.) {
                return;
            }
            let mut corners = PathBuilder::fill();
            for (corner, dx, dy) in [
                (bounds.origin, 1., 1.),
                (bounds.top_right(), -1., 1.),
                (bounds.bottom_right(), -1., -1.),
                (bounds.bottom_left(), 1., -1.),
            ] {
                corners.move_to(corner);
                corners.line_to(point(corner.x + radius * dx, corner.y));
                // The circular arc tucks just under the continuous-corner border.
                corners.arc_to(
                    point(radius, radius),
                    px(0.),
                    false,
                    dx != dy,
                    point(corner.x, corner.y + radius * dy),
                );
                corners.close();
            }
            if let Ok(path) = corners.build() {
                window.paint_path(path, chrome);
            }
        },
    )
    .absolute()
    .inset_0()
    .size_full()
}

// The GPU stretches this small, softened texture over the viewport. Keep
// sampling work bounded even on high-DPI displays and retain native BGRA.
fn blurred_frame(frame: &RenderImage) -> Arc<RenderImage> {
    let size = frame.size(0);
    let (width, height) = (size.width.0 as u32, size.height.0 as u32);
    let source = ImageBuffer::<Rgba<u8>, _>::from_raw(width, height, frame.as_bytes(0).unwrap())
        .expect("RenderImage frame has valid dimensions");
    let step = width.max(height).div_ceil(128).max(8);
    let small = RgbaImage::from_fn(width.div_ceil(step), height.div_ceil(step), |col, row| {
        let x = (col * step + step / 2).min(width - 1);
        let y = (row * step + step / 2).min(height - 1);
        let mut pixel = *source.get_pixel(x, y);
        let alpha = u16::from(pixel[3]);
        for value in &mut pixel.0[..3] {
            *value = ((u16::from(*value) * alpha + 127) / 255) as u8;
        }
        pixel
    });
    // Average premultiplied samples so clear pixels do not add a black fringe
    // to a soft model edge. RenderImage takes straight BGRA again.
    let mut blurred = imageops::fast_blur(&small, 1.5);
    for pixel in blurred.pixels_mut() {
        let alpha = u16::from(pixel[3]);
        if alpha > 0 {
            for value in &mut pixel.0[..3] {
                *value = ((u16::from(*value) * 255 + alpha / 2) / alpha).min(255) as u8;
            }
        }
    }
    Arc::new(RenderImage::new(vec![Frame::new(blurred)]))
}

impl Viewer {
    pub(super) fn frosted_backdrop(
        &self,
        radius: Pixels,
        cx: &Context<Self>,
    ) -> impl IntoElement + use<> {
        let image = self.frame.as_ref().map(|frame| {
            self.frosted_frame
                .get_or_init(|| blurred_frame(frame))
                .clone()
        });
        let viewport = self.viewport.clone();
        // The scene has already been blurred. Use a lighter tint here so its
        // colors remain visible beneath the tool on a dark viewport.
        let tint = osserein_core::theme::glass(cx).opacity(0.86);
        let backing = osserein_core::theme::document(cx).opacity(0.28);
        canvas(
            |_, _, _| (),
            move |bounds, (), window, _| {
                let (left, top, scale, width, height) = viewport.get();
                if let Some(image) = image.filter(|_| scale > 0.) {
                    let scene = Bounds::new(
                        point(px(left), px(top)),
                        size(px(width as f32 / scale), px(height as f32 / scale)),
                    );
                    window.paint_quad(fill(bounds, backing).corner_radii(radius));
                    let _ = window.paint_image(bounds, scene, radius.into(), image, 0, false);
                }
                window.paint_quad(fill(bounds, tint).corner_radii(radius));
            },
        )
        .absolute()
        .left_0()
        .top_0()
        .size_full()
    }
}
