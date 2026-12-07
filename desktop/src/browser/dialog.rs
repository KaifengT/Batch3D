use gpui_kit::{App, PathPromptOptions, Task, Window};
use std::path::PathBuf;

type Selection = Result<Option<Vec<PathBuf>>, String>;

pub(crate) fn pick(folder: bool, multiple: bool, window: &Window, cx: &App) -> Task<Selection> {
    // GPUI's open dialog doesn't accept a starting directory. Keep its normal
    // first-run behavior and seed subsequent native pickers from the settings.
    #[cfg(any(windows, target_os = "macos"))]
    if let Some(start) = crate::preferences::Preferences::get(cx)
        .last_open_path
        .clone()
    {
        return native::pick(folder, multiple, start, window, cx);
    }
    let _ = window;
    let answer = cx.prompt_for_paths(PathPromptOptions {
        files: !folder,
        directories: folder,
        multiple,
        prompt: None,
    });
    cx.background_executor().spawn(async move {
        answer
            .await
            .map_err(|err| err.to_string())?
            .map_err(|err| err.to_string())
    })
}

#[cfg(windows)]
mod native {
    use super::*;
    use raw_window_handle::{HasWindowHandle, RawWindowHandle};
    use std::{ffi::OsString, os::windows::ffi::OsStringExt};
    use windows::{
        Win32::{
            Foundation::{ERROR_CANCELLED, HWND},
            System::Com::{
                CLSCTX_INPROC_SERVER, COINIT_APARTMENTTHREADED, CoCreateInstance, CoInitializeEx,
                CoTaskMemFree, CoUninitialize,
            },
            UI::Shell::{
                FOS_ALLOWMULTISELECT, FOS_FILEMUSTEXIST, FOS_FORCEFILESYSTEM, FOS_NOCHANGEDIR,
                FOS_PICKFOLDERS, FileOpenDialog, IFileOpenDialog, IShellItem,
                SHCreateItemFromParsingName, SIGDN_FILESYSPATH,
            },
        },
        core::{HRESULT, HSTRING},
    };

    pub(super) fn pick(
        folder: bool,
        multiple: bool,
        start: PathBuf,
        window: &Window,
        cx: &App,
    ) -> Task<Selection> {
        let Ok(handle) = HasWindowHandle::window_handle(window) else {
            return Task::ready(Err("Cannot open file picker without a window".into()));
        };
        let RawWindowHandle::Win32(handle) = handle.as_raw() else {
            return Task::ready(Err("Expected a Windows window".into()));
        };
        let owner = handle.hwnd.get();
        let (tx, rx) = async_channel::bounded(1);
        // Shell dialogs require an STA thread. Keep GPUI's event loop running
        // while Windows disables the owner for the duration of the modal.
        let started = std::thread::Builder::new()
            .name("local-file-picker".into())
            .spawn(move || {
                let selection = unsafe { CoInitializeEx(None, COINIT_APARTMENTTHREADED) }
                    .ok()
                    .and_then(|()| {
                        let result = show(owner, folder, multiple, start);
                        unsafe { CoUninitialize() };
                        result
                    });
                let _ = tx.try_send(selection.map_err(|err| err.to_string()));
            });
        if let Err(err) = started {
            return Task::ready(Err(err.to_string()));
        }
        cx.background_executor()
            .spawn(async move { rx.recv().await.map_err(|err| err.to_string())? })
    }

    fn show(
        owner: isize,
        folder: bool,
        multiple: bool,
        start: PathBuf,
    ) -> windows::core::Result<Option<Vec<PathBuf>>> {
        unsafe {
            let dialog: IFileOpenDialog =
                CoCreateInstance(&FileOpenDialog, None, CLSCTX_INPROC_SERVER)?;
            let mut flags =
                dialog.GetOptions()? | FOS_FORCEFILESYSTEM | FOS_FILEMUSTEXIST | FOS_NOCHANGEDIR;
            if folder {
                flags |= FOS_PICKFOLDERS;
            }
            if multiple {
                flags |= FOS_ALLOWMULTISELECT;
            }
            dialog.SetOptions(flags)?;
            if let Some(dir) = start.ancestors().find(|p| p.is_dir())
                && let Ok(item) = SHCreateItemFromParsingName::<_, _, IShellItem>(
                    &HSTRING::from(dir.as_os_str()),
                    None,
                )
            {
                let _ = dialog.SetFolder(&item);
            }
            if let Err(err) = dialog.Show(Some(HWND(owner as _))) {
                if err.code() == HRESULT::from_win32(ERROR_CANCELLED.0) {
                    return Ok(None);
                }
                return Err(err);
            }
            let selection = dialog.GetResults()?;
            let count = selection.GetCount()?;
            let mut paths = Vec::with_capacity(count as usize);
            for i in 0..count {
                let name = selection.GetItemAt(i)?.GetDisplayName(SIGDN_FILESYSPATH)?;
                paths.push(PathBuf::from(OsString::from_wide(name.as_wide())));
                CoTaskMemFree(Some(name.0.cast()));
            }
            Ok(Some(paths))
        }
    }
}

#[cfg(target_os = "macos")]
mod native {
    use super::*;
    use block::ConcreteBlock;
    use objc::{
        class, msg_send,
        runtime::{BOOL, Object, YES},
        sel, sel_impl,
    };
    use raw_window_handle::{HasWindowHandle, RawWindowHandle};
    use std::{
        ffi::{CStr, CString, OsStr, c_char},
        os::unix::ffi::OsStrExt,
        ptr,
    };

    pub(super) fn pick(
        folder: bool,
        multiple: bool,
        start: PathBuf,
        window: &Window,
        cx: &App,
    ) -> Task<Selection> {
        let Ok(handle) = HasWindowHandle::window_handle(window) else {
            return Task::ready(Err("Cannot open file picker without a window".into()));
        };
        let RawWindowHandle::AppKit(handle) = handle.as_raw() else {
            return Task::ready(Err("Expected an AppKit window".into()));
        };
        let (tx, rx) = async_channel::bounded(1);
        // GPUI invokes the picker on the main thread. AppKit keeps the sheet
        // and its completion block alive until the user accepts or cancels.
        unsafe {
            let view = handle.ns_view.as_ptr() as *mut Object;
            let owner: *mut Object = msg_send![view, window];
            let panel: *mut Object = msg_send![class!(NSOpenPanel), openPanel];
            let _: () = msg_send![panel, setCanChooseDirectories: folder as BOOL];
            let _: () = msg_send![panel, setCanChooseFiles: (!folder) as BOOL];
            let _: () = msg_send![panel, setAllowsMultipleSelection: multiple as BOOL];
            if let Some(dir) = start.ancestors().find(|p| p.is_dir())
                && let Ok(bytes) = CString::new(dir.as_os_str().as_bytes())
            {
                let base: *mut Object = ptr::null_mut();
                let url: *mut Object = msg_send![class!(NSURL), fileURLWithFileSystemRepresentation: bytes.as_ptr() isDirectory: YES relativeToURL: base];
                let _: () = msg_send![panel, setDirectoryURL: url];
            }
            let on_close = ConcreteBlock::new(move |response: isize| {
                let result = if response == 1 {
                    let urls: *mut Object = msg_send![panel, URLs];
                    let count: usize = msg_send![urls, count];
                    let mut paths = Vec::with_capacity(count);
                    for i in 0..count {
                        let url: *mut Object = msg_send![urls, objectAtIndex: i];
                        let bytes: *const c_char = msg_send![url, fileSystemRepresentation];
                        if !bytes.is_null() {
                            paths.push(PathBuf::from(OsStr::from_bytes(
                                CStr::from_ptr(bytes).to_bytes(),
                            )));
                        }
                    }
                    Some(paths)
                } else {
                    None
                };
                let _ = tx.try_send(result);
            })
            .copy();
            let _: () =
                msg_send![panel, beginSheetModalForWindow: owner completionHandler: &*on_close];
        }
        cx.background_executor()
            .spawn(async move { rx.recv().await.map_err(|err| err.to_string()) })
    }
}
