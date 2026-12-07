use gpui_kit::{App, RenderImage, Window};
use image::{ImageEncoder as _, Rgba, RgbaImage, codecs::png::PngEncoder};

pub fn rgba(
    frame: &RenderImage,
    (width, height): (u32, u32),
    crop: Option<[u32; 4]>,
    background: [f32; 4],
) -> Result<RgbaImage, String> {
    let bgra = frame.as_bytes(0).ok_or("Empty frame")?;
    let source = image::ImageBuffer::<Rgba<u8>, _>::from_raw(width, height, bgra)
        .ok_or("Invalid viewport buffer")?;
    let [x, y, w, h] = crop.unwrap_or([0, 0, width, height]);
    if w == 0 || h == 0 {
        return Err("No camera image pixels are visible".into());
    }
    if w > width || h > height || x > width - w || y > height - h {
        return Err("Invalid viewport crop".into());
    }
    let background = Rgba(background.map(|value| (value * 255.).round() as u8));
    Ok(RgbaImage::from_fn(w, h, |col, row| {
        let [b, g, r, a] = source.get_pixel(x + col, y + row).0;
        over_background(Rgba([r, g, b, a]), background)
    }))
}

/// Source-over on straight RGBA8, rounding once after combining both coverages.
fn over_background(foreground: Rgba<u8>, background: Rgba<u8>) -> Rgba<u8> {
    let alpha = u32::from(foreground[3]);
    if alpha == 0 {
        return background;
    }
    if alpha == 255 || background[3] == 0 {
        return foreground;
    }
    let source = alpha * 255;
    let behind = u32::from(background[3]) * (255 - alpha);
    let total = source + behind;
    let mut pixel = foreground;
    for i in 0..3 {
        pixel[i] =
            ((u32::from(foreground[i]) * source + u32::from(background[i]) * behind + total / 2)
                / total) as u8;
    }
    pixel[3] = ((total + 127) / 255) as u8;
    pixel
}

pub(crate) struct ClipboardImage {
    png: Vec<u8>,
    #[cfg(windows)]
    dib: Vec<u8>,
}

pub(crate) fn copy_path(path: &str, window: &Window, cx: &App) -> Result<(), String> {
    #[cfg(windows)]
    {
        let _ = cx;
        windows::write_path(window, path)
    }
    #[cfg(not(windows))]
    {
        let _ = window;
        cx.write_to_clipboard(gpui_kit::ClipboardItem::new_string(path.into()));
        Ok(())
    }
}

impl ClipboardImage {
    pub(crate) fn encode(rgba: &RgbaImage) -> Result<Self, String> {
        let mut png = Vec::new();
        PngEncoder::new(&mut png)
            .write_image(
                rgba.as_raw(),
                rgba.width(),
                rgba.height(),
                image::ExtendedColorType::Rgba8,
            )
            .map_err(|e| e.to_string())?;
        Ok(Self {
            png,
            #[cfg(windows)]
            dib: windows::dib_v5(rgba)?,
        })
    }

    #[cfg(windows)]
    pub(crate) fn write(self, window: &Window, _: &App) -> Result<(), String> {
        windows::write(window, &self.png, &self.dib)
    }

    #[cfg(not(windows))]
    pub(crate) fn write(self, _: &Window, cx: &App) -> Result<(), String> {
        use gpui_kit::{ClipboardItem, Image, ImageFormat};
        let png = Image::from_bytes(ImageFormat::Png, self.png);
        cx.write_to_clipboard(ClipboardItem::new_image(&png));
        Ok(())
    }
}

#[cfg(windows)]
mod windows {
    use gpui_kit::Window;
    use image::RgbaImage;
    use raw_window_handle::{HasWindowHandle, RawWindowHandle};
    use std::{ffi::c_void, io::Error, ptr};

    const CF_DIBV5: u32 = 17;
    const CF_UNICODETEXT: u32 = 13;
    const GMEM_MOVEABLE: u32 = 2;
    const PNG: [u16; 4] = [b'P' as u16, b'N' as u16, b'G' as u16, 0];

    type Handle = *mut c_void;

    #[link(name = "user32")]
    unsafe extern "system" {
        fn OpenClipboard(owner: Handle) -> i32;
        fn CloseClipboard() -> i32;
        fn EmptyClipboard() -> i32;
        fn RegisterClipboardFormatW(name: *const u16) -> u32;
        fn SetClipboardData(format: u32, memory: Handle) -> Handle;
    }
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GlobalAlloc(flags: u32, len: usize) -> Handle;
        fn GlobalLock(memory: Handle) -> *mut u8;
        fn GlobalUnlock(memory: Handle) -> i32;
        fn GlobalFree(memory: Handle) -> Handle;
    }

    fn os_error(operation: &str) -> String {
        format!("{operation}: {}", Error::last_os_error())
    }

    struct Clipboard;
    impl Clipboard {
        fn open(window: &Window) -> Result<Self, String> {
            let window_handle =
                HasWindowHandle::window_handle(window).map_err(|e| e.to_string())?;
            let RawWindowHandle::Win32(handle) = window_handle.as_raw() else {
                return Err("No Win32 window handle".into());
            };
            // EmptyClipboard needs a real window owner for SetClipboardData.
            if unsafe { OpenClipboard(handle.hwnd.get() as Handle) } == 0 {
                return Err(os_error("Opening clipboard"));
            }
            let clipboard = Self;
            if unsafe { EmptyClipboard() } == 0 {
                return Err(os_error("Clearing clipboard"));
            }
            Ok(clipboard)
        }
    }

    impl Drop for Clipboard {
        fn drop(&mut self) {
            unsafe { CloseClipboard() };
        }
    }

    struct GlobalMemory(Handle);
    impl GlobalMemory {
        fn copy_bytes(bytes: &[u8]) -> Result<Self, String> {
            unsafe {
                let handle = GlobalAlloc(GMEM_MOVEABLE, bytes.len());
                if handle.is_null() {
                    return Err(os_error("Allocating clipboard data"));
                }
                let memory = Self(handle);
                let pointer = GlobalLock(handle);
                if pointer.is_null() {
                    return Err(os_error("Opening clipboard data buffer"));
                }
                ptr::copy_nonoverlapping(bytes.as_ptr(), pointer, bytes.len());
                GlobalUnlock(handle);
                Ok(memory)
            }
        }

        fn publish(mut self, format: u32) -> Result<(), String> {
            if unsafe { SetClipboardData(format, self.0) }.is_null() {
                return Err(os_error("Publishing clipboard data"));
            }
            // The clipboard owns the handle after SetClipboardData succeeds.
            self.0 = ptr::null_mut();
            Ok(())
        }
    }
    impl Drop for GlobalMemory {
        fn drop(&mut self) {
            if !self.0.is_null() {
                unsafe { GlobalFree(self.0) };
            }
        }
    }

    pub(super) fn write(window: &Window, png: &[u8], dib: &[u8]) -> Result<(), String> {
        let png_format = unsafe { RegisterClipboardFormatW(PNG.as_ptr()) };
        if png_format == 0 {
            return Err(os_error("Registering PNG clipboard format"));
        }
        let png = GlobalMemory::copy_bytes(png)?;
        let dib = GlobalMemory::copy_bytes(dib)?;
        let _clipboard = Clipboard::open(window)?;
        png.publish(png_format)?;
        dib.publish(CF_DIBV5)
    }

    pub(super) fn write_path(window: &Window, path: &str) -> Result<(), String> {
        let bytes: Vec<_> = path
            .encode_utf16()
            .chain([0])
            .flat_map(u16::to_le_bytes)
            .collect();
        let text = GlobalMemory::copy_bytes(&bytes)?;
        let _clipboard = Clipboard::open(window)?;
        text.publish(CF_UNICODETEXT)
    }

    pub(super) fn dib_v5(rgba: &RgbaImage) -> Result<Vec<u8>, String> {
        const HEADER_SIZE: usize = 124;
        let width = i32::try_from(rgba.width()).map_err(|_| "Clipboard image is too wide")?;
        let height = i32::try_from(rgba.height()).map_err(|_| "Clipboard image is too tall")?;
        if width == 0 || height == 0 {
            return Err("Clipboard image is empty".into());
        }
        let size = u32::try_from(rgba.len()).map_err(|_| "Clipboard image is too large")?;
        let mut dib = vec![0u8; HEADER_SIZE];
        for (offset, value) in [
            (0, HEADER_SIZE as u32), // bV5Size
            (4, width as u32),
            (8, (-height) as u32), // Negative height makes rows top-down.
            (12, (32 << 16) | 1),  // One plane, 32 bits per pixel.
            (16, 3),               // BI_BITFIELDS
            (20, size),
            (40, 0x00ff_0000), // BGRA byte order with straight alpha.
            (44, 0x0000_ff00),
            (48, 0x0000_00ff),
            (52, 0xff00_0000),
            (56, 0x7352_4742), // LCS_sRGB
            (108, 4),          // LCS_GM_IMAGES
        ] {
            dib[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
        }
        dib.reserve(rgba.len());
        for pixel in rgba.pixels() {
            let [r, g, b, a] = pixel.0;
            dib.extend_from_slice(&[b, g, r, a]);
        }
        Ok(dib)
    }
}

#[cfg(test)]
mod tests {
    use super::{ClipboardImage, rgba};
    use gpui_kit::RenderImage;
    use image::{Frame, ImageFormat, RgbaImage, load_from_memory_with_format};

    #[test]
    fn capture_composites_the_scene_over_its_configured_background() {
        let layer =
            RgbaImage::from_raw(3, 1, vec![0, 0, 0, 0, 0, 0, 255, 128, 0, 255, 0, 255]).unwrap();
        let frame = RenderImage::new(vec![Frame::new(layer)]);
        let out = rgba(&frame, (3, 1), None, [0., 0., 1., 1.]).unwrap();
        assert_eq!(out.get_pixel(0, 0).0, [0, 0, 255, 255]);
        assert_eq!(out.get_pixel(2, 0).0, [0, 255, 0, 255]);
        let [r, g, b, a] = out.get_pixel(1, 0).0;
        assert!(r.abs_diff(128) <= 1 && b.abs_diff(127) <= 1);
        assert_eq!([g, a], [0, 255]);
        let transparent = rgba(&frame, (3, 1), Some([1, 0, 1, 1]), [0.; 4]).unwrap();
        assert_eq!(transparent.get_pixel(0, 0).0, [255, 0, 0, 128]);
        let translucent = rgba(&frame, (3, 1), Some([1, 0, 1, 1]), [0., 0., 1., 0.5]).unwrap();
        assert_eq!(translucent.get_pixel(0, 0).0, [170, 0, 85, 192]);
    }

    #[test]
    fn clipboard_encodings_keep_rgb_and_alpha_in_top_down_order() {
        let rgba = RgbaImage::from_raw(1, 2, vec![9, 8, 7, 0, 100, 80, 70, 55]).unwrap();
        let image = ClipboardImage::encode(&rgba).unwrap();
        let png = load_from_memory_with_format(&image.png, ImageFormat::Png)
            .unwrap()
            .to_rgba8();
        assert_eq!(png, rgba);
        #[cfg(windows)]
        {
            let field =
                |offset| u32::from_le_bytes(image.dib[offset..offset + 4].try_into().unwrap());
            assert_eq!(field(0), 124); // header length
            assert_eq!(field(8) as i32, -2); // top-down, two rows
            assert_eq!(field(52), 0xff00_0000); // alpha byte
            assert_eq!(&image.dib[124..], &[7, 8, 9, 0, 70, 80, 100, 55]);
        }
    }
}
