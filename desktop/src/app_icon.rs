use gpui_kit::Window;
use raw_window_handle::{HasWindowHandle, RawWindowHandle};
use windows::Win32::Foundation::{HINSTANCE, HWND, LPARAM, WPARAM};
use windows::Win32::System::LibraryLoader::GetModuleHandleW;
use windows::Win32::UI::WindowsAndMessaging::{
    ICON_BIG, ICON_SMALL, LoadIconW, SendMessageW, WM_SETICON,
};
use windows::core::PCWSTR;

pub(crate) fn install(window: &Window) {
    let Ok(handle) = HasWindowHandle::window_handle(window) else {
        return;
    };
    let RawWindowHandle::Win32(handle) = handle.as_raw() else {
        return;
    };
    let hwnd = HWND(handle.hwnd.get() as *mut _);
    // LoadIconW returns a shared icon from the executable. The system owns its lifetime.
    // Integer resource IDs use MAKEINTRESOURCE's low-word pointer encoding.
    const APP_ICON: PCWSTR = PCWSTR::from_raw(1 as *const u16);
    unsafe {
        let Ok(module) = GetModuleHandleW(PCWSTR::null()) else {
            return;
        };
        let Ok(icon) = LoadIconW(Some(HINSTANCE(module.0)), APP_ICON) else {
            return;
        };
        for size in [ICON_BIG, ICON_SMALL] {
            SendMessageW(
                hwnd,
                WM_SETICON,
                Some(WPARAM(size as usize)),
                Some(LPARAM(icon.0 as isize)),
            );
        }
    }
}
