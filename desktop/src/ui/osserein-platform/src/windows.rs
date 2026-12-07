//! Windows 11 adaptation: version probing and backdrop support.
//!
//! GPUI's Windows backend already applies the DWM immersive dark frame and the
//! Mica backdrop when the window appearance asks for it, so this module only
//! decides *whether* those calls are meaningful on the running build.

use gpui_kit::Window;

/// The window backdrop requested from the compositor.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Backdrop {
    /// Plain solid background, the safe default.
    #[default]
    Solid,
    /// Windows 11 Mica material.
    Mica,
    /// Windows 11 Mica Alt (tabbed) material.
    MicaAlt,
}

#[repr(C)]
struct OsVersionInfoW {
    os_version_info_size: u32,
    major_version: u32,
    minor_version: u32,
    build_number: u32,
    platform_id: u32,
    csd_version: [u16; 128],
}

#[link(name = "ntdll")]
unsafe extern "system" {
    fn RtlGetVersion(version_info: *mut OsVersionInfoW) -> i32;
}

/// The running Windows build number, e.g. 22631.
pub fn build_number() -> Option<u32> {
    let mut info = OsVersionInfoW {
        os_version_info_size: std::mem::size_of::<OsVersionInfoW>() as u32,
        major_version: 0,
        minor_version: 0,
        build_number: 0,
        platform_id: 0,
        csd_version: [0; 128],
    };
    // SAFETY: RtlGetVersion only writes into the caller-provided buffer, whose
    // declared size matches the struct layout above.
    let status = unsafe { RtlGetVersion(&mut info) };
    if status == 0 {
        Some(info.build_number)
    } else {
        None
    }
}

/// Windows 11 is build 22000 and later.
pub fn is_windows_11() -> bool {
    build_number().is_some_and(|build| build >= 22000)
}

/// Mica needs Windows 11; there is no supported fallback on Windows 10.
pub fn supports_mica() -> bool {
    is_windows_11()
}

/// Apply a backdrop to an existing window.
///
/// Returns `false` when the requested material is unavailable on this build, so
/// callers can keep a solid background rather than assuming success.
pub fn apply_backdrop(window: &Window, backdrop: Backdrop) -> bool {
    match backdrop {
        Backdrop::Solid => {
            window.set_background_appearance(gpui_kit::WindowBackgroundAppearance::Transparent);
            true
        }
        Backdrop::Mica | Backdrop::MicaAlt => {
            if !supports_mica() {
                return false;
            }
            let appearance = match backdrop {
                Backdrop::MicaAlt => gpui_kit::WindowBackgroundAppearance::MicaAltBackdrop,
                _ => gpui_kit::WindowBackgroundAppearance::MicaBackdrop,
            };
            window.set_background_appearance(appearance);
            true
        }
    }
}

/// A one-line description for diagnostics.
pub fn platform_summary() -> String {
    match build_number() {
        Some(build) => format!(
            "Windows build {} · {}",
            build,
            if build >= 22000 {
                "Windows 11 (Mica 可用)"
            } else {
                "Windows 10 (Mica 不可用)"
            }
        ),
        None => "Windows (版本未知)".to_string(),
    }
}
