use super::*;
use std::ffi::{CStr, c_void};
use std::os::windows::ffi::OsStrExt;
use std::sync::{Arc, Mutex};

type Handle = *mut c_void;
#[link(name = "kernel32")]
unsafe extern "system" {
    fn LoadLibraryExW(name: *const u16, file: Handle, flags: u32) -> Handle;
    fn FreeLibrary(module: Handle) -> i32;
    fn GetProcAddress(module: Handle, name: *const c_char) -> *mut c_void;
}

struct Library(Handle);
impl Drop for Library {
    fn drop(&mut self) {
        unsafe {
            FreeLibrary(self.0);
        }
    }
}
fn wide(path: &Path) -> Result<Vec<u16>, String> {
    let mut s: Vec<_> = path.as_os_str().encode_wide().collect();
    if s.contains(&0) {
        return Err("Embedded NUL in plugin path".into());
    }
    s.push(0);
    Ok(s)
}
impl Library {
    fn open(path: &Path) -> Result<Self, String> {
        let full_path = path
            .canonicalize()
            .map_err(|e| format!("{}: {e}", path.display()))?;
        // Search the plugin directory and System32 (nvcuda.dll).
        let module = unsafe {
            LoadLibraryExW(
                wide(&full_path)?.as_ptr(),
                std::ptr::null_mut(),
                0x100 | 0x800,
            )
        };
        if module.is_null() {
            return Err(format!(
                "Loading {}: {}",
                path.display(),
                std::io::Error::last_os_error()
            ));
        }
        Ok(Self(module))
    }
    fn symbol(&self, name: &CStr) -> Result<*mut c_void, String> {
        let addr = unsafe { GetProcAddress(self.0, name.as_ptr()) };
        if addr.is_null() {
            Err(format!("OptiX plugin lacks {}", name.to_string_lossy()))
        } else {
            Ok(addr)
        }
    }
}
type Version = unsafe extern "C" fn() -> u32;
type LastError = unsafe extern "C" fn() -> *const c_char;
type Create = unsafe extern "C" fn(*const u16, *mut Handle) -> i32;
type Sync = unsafe extern "C" fn(Handle, *const RawMesh, u32) -> i32;
type Render = unsafe extern "C" fn(Handle, *const Camera, *const Light, u32, u32, *mut u32) -> i32;
type Present = unsafe extern "C" fn(Handle, u32, u32, u32, u32) -> i32;
type Unregister = unsafe extern "C" fn(Handle) -> i32;
type Action = unsafe extern "C" fn(Handle);

/// Thread-safe interruption of an active launch. A token becomes inert when
/// the GL worker drops its renderer, before the library can unload.
#[derive(Clone)]
pub struct Cancellation {
    live: Arc<Mutex<Option<usize>>>,
    cancel: Action,
}
impl Cancellation {
    pub fn cancel(&self) {
        let live = self.live.lock().unwrap_or_else(|p| p.into_inner());
        if let Some(ptr) = *live {
            unsafe {
                (self.cancel)(ptr as Handle);
            }
        }
    }
}

/// Owns one native renderer in the thread's current GL share group.
pub struct Optix {
    _library: Library,
    handle: Handle,
    error: LastError,
    sync: Sync,
    render: Render,
    present: Present,
    unregister: Unregister,
    cancellation: Cancellation,
    destroy: Action,
}
fn result(code: i32, error: LastError) -> Result<(), String> {
    if code == 0 {
        return Ok(());
    }
    // ABI guarantees a NUL-terminated, thread-local message.
    Err(unsafe { CStr::from_ptr(error()) }
        .to_string_lossy()
        .into_owned())
}
impl Optix {
    pub fn open(dll: &Path, ptx: &Path) -> Result<Self, String> {
        let lib = Library::open(dll)?;
        // The ABI names, signatures and layouts match desktop_api.h.
        macro_rules! bind {
            ($t:ty, $name:expr) => {
                unsafe { std::mem::transmute::<*mut c_void, $t>(lib.symbol($name)?) }
            };
        }
        let version = bind!(Version, c"b3d_optix_version");
        if unsafe { version() } != 3 {
            return Err("Incompatible OptiX plugin ABI".into());
        }
        let error = bind!(LastError, c"b3d_optix_last_error");
        let create = bind!(Create, c"b3d_optix_create");
        let sync = bind!(Sync, c"b3d_optix_sync");
        let render = bind!(Render, c"b3d_optix_render");
        let present = bind!(Present, c"b3d_optix_present");
        let unregister = bind!(Unregister, c"b3d_optix_unregister");
        let cancel = bind!(Action, c"b3d_optix_cancel");
        let destroy = bind!(Action, c"b3d_optix_destroy");
        let mut handle = std::ptr::null_mut();
        result(unsafe { create(wide(ptx)?.as_ptr(), &mut handle) }, error)?;
        let cancellation = Cancellation {
            live: Arc::new(Mutex::new(Some(handle as usize))),
            cancel,
        };
        Ok(Self {
            _library: lib,
            handle,
            error,
            sync,
            render,
            present,
            unregister,
            cancellation,
            destroy,
        })
    }
    pub fn sync_scene(&mut self, meshes: &[Mesh<'_>]) -> Result<(), String> {
        let ids: Vec<_> = meshes
            .iter()
            .map(|m| CString::new(m.id).map_err(|_| "Embedded NUL in mesh ID"))
            .collect::<Result<_, _>>()?;
        let raw: Vec<_> = meshes
            .iter()
            .zip(&ids)
            .map(|(m, id)| RawMesh::checked(m, id))
            .collect::<Result<_, _>>()?;
        let count = raw.len().try_into().map_err(|_| "Too many meshes")?;
        result(
            unsafe { (self.sync)(self.handle, raw.as_ptr(), count) },
            self.error,
        )
    }
    /// Launches exactly one sample, returning its accumulation count.
    pub fn render(
        &mut self,
        camera: &Camera,
        lights: &[Light],
        reset: bool,
    ) -> Result<u32, String> {
        let count = lights.len().try_into().map_err(|_| "Too many lights")?;
        let mut samples = 0;
        result(
            unsafe {
                (self.render)(
                    self.handle,
                    camera,
                    lights.as_ptr(),
                    count,
                    reset.into(),
                    &mut samples,
                )
            },
            self.error,
        )?;
        Ok(samples)
    }
    pub fn present(
        &mut self,
        pbo: u32,
        width: u32,
        height: u32,
        denoise: bool,
    ) -> Result<(), String> {
        result(
            unsafe { (self.present)(self.handle, pbo, width, height, denoise.into()) },
            self.error,
        )
    }
    pub fn unregister_output(&mut self) -> Result<(), String> {
        result(unsafe { (self.unregister)(self.handle) }, self.error)
    }
    pub fn cancellation(&self) -> Cancellation {
        self.cancellation.clone()
    }
    pub fn cancel(&self) {
        self.cancellation.cancel();
    }
}
impl Drop for Optix {
    fn drop(&mut self) {
        self.cancellation
            .live
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .take();
        unsafe { (self.destroy)(self.handle) };
    }
}
