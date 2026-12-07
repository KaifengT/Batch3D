use crate::appearance::AppearancePreferences;
use crate::view_preferences::{CameraPreferences, RenderPreferences};
use async_channel::{Receiver, Sender};
use gpui_kit::{App, Global};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::fs::{self, File};
use std::hash::{DefaultHasher, Hash, Hasher};
use std::io::{self, ErrorKind, Write};
use std::path::{Path, PathBuf};

#[derive(Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum SftpAuthMethod {
    #[default]
    Password,
    SshKey,
}

#[derive(Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub(crate) struct SftpPreferences {
    pub host: String,
    pub username: String,
    pub port: String,
    pub path: String,
    pub auth_method: SftpAuthMethod,
    pub key_path: String,
    pub save_password: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub password: Option<String>,
}

impl Default for SftpPreferences {
    fn default() -> Self {
        Self {
            host: String::new(),
            username: String::new(),
            port: "22".into(),
            path: String::new(),
            auth_method: SftpAuthMethod::default(),
            key_path: String::new(),
            save_password: false,
            password: None,
        }
    }
}

impl SftpPreferences {
    pub fn remember_password(&mut self, entered: String) {
        self.password = (self.save_password && !entered.is_empty()).then_some(entered);
    }

    fn clear_disabled_password(&mut self) {
        if !self.save_password {
            self.password = None;
        }
    }
}

#[derive(Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub(crate) struct BehaviorPreferences {
    pub auto_snap_camera: bool,
    pub auto_fit_scene: bool,
    pub auto_load_folder: bool,
}

impl Default for BehaviorPreferences {
    fn default() -> Self {
        Self {
            auto_snap_camera: true,
            auto_fit_scene: true,
            auto_load_folder: false,
        }
    }
}

#[derive(Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub(crate) struct Preferences {
    pub appearance: AppearancePreferences,
    pub behavior: BehaviorPreferences,
    pub camera: CameraPreferences,
    pub render: RenderPreferences,
    pub last_open_path: Option<PathBuf>,
    pub sftp: SftpPreferences,
}

struct Store {
    current: Preferences,
    changes: Sender<Preferences>,
}

impl Global for Store {}

impl Preferences {
    pub(crate) fn get(cx: &App) -> &Self {
        &cx.global::<Store>().current
    }

    pub(crate) fn update(cx: &mut App, edit: impl FnOnce(&mut Self)) {
        let store = cx.global_mut::<Store>();
        let mut next = store.current.clone();
        edit(&mut next);
        if next != store.current {
            let _ = store.changes.try_send(next.clone());
            store.current = next;
        }
    }
}

pub(crate) fn init(cx: &mut App) {
    let (changes, receiver) = async_channel::unbounded();
    let (warnings, messages) = async_channel::unbounded();
    let path = std::env::current_exe().map(|exe| exe.with_file_name("settings.json"));
    let loaded = match &path {
        Ok(path) => read(path),
        Err(error) => Err(io::Error::new(error.kind(), error.to_string())),
    };
    let initial = match loaded {
        Ok(settings) => settings.unwrap_or_default(),
        Err(error) => {
            let _ = warnings.try_send(format!(
                "Could not read settings.json. Using defaults. {error}"
            ));
            Preferences::default()
        }
    };
    cx.set_global(Store {
        current: initial.clone(),
        changes: changes.clone(),
    });
    let mut writer = Some(cx.background_executor().spawn(async move {
        if let Ok(path) = path {
            write_changes(path, initial, receiver, warnings).await;
        }
    }));
    cx.on_app_quit(move |_| {
        changes.close();
        let task = writer.take();
        async move {
            if let Some(task) = task {
                task.await;
            }
        }
    })
    .detach();
    cx.spawn(async move |cx| {
        while let Ok(message) = messages.recv().await {
            cx.update(|cx| {
                if let Some(handle) = cx.windows().first() {
                    let _ = handle.update(cx, |_, window, cx| {
                        osserein_components::toast(
                            window,
                            cx,
                            osserein_components::ToastKind::Warning,
                            message,
                        );
                    });
                }
            });
        }
    })
    .detach();
}

fn read(path: &Path) -> io::Result<Option<Preferences>> {
    match fs::read(path) {
        Ok(bytes) => decode(&bytes)
            .map(Some)
            .map_err(|error| io::Error::new(ErrorKind::InvalidData, error)),
        Err(error) if error.kind() == ErrorKind::NotFound => Ok(None),
        Err(error) => Err(error),
    }
}

fn decode(bytes: &[u8]) -> serde_json::Result<Preferences> {
    let json: Value = serde_json::from_slice(bytes)?;
    let has_viewport_opacity = json.pointer("/appearance/viewport_opacity").is_some();
    let mut prefs: Preferences = serde_json::from_value(json)?;
    crate::view_preferences::normalize(&mut prefs.camera, &mut prefs.render);
    if !has_viewport_opacity {
        // Older versions tinted the viewport using the scene's export alpha.
        prefs.appearance.viewport_opacity *= prefs.render.background[3];
    }
    prefs.appearance.viewport_opacity = prefs.appearance.viewport_opacity.clamp(0., 1.);
    prefs.sftp.clear_disabled_password();
    Ok(prefs)
}

async fn write_changes(
    path: PathBuf,
    mut saved: Preferences,
    receiver: Receiver<Preferences>,
    warnings: Sender<String>,
) {
    let mut last_error = None;
    while let Ok(mut latest) = receiver.recv().await {
        while let Ok(newer) = receiver.try_recv() {
            latest = newer;
        }
        match save(&path, &saved, &latest) {
            Ok(()) => {
                saved = latest;
                last_error = None;
            }
            Err(error) => {
                let message = format!("Could not save {}. {error}", path.display());
                if last_error.as_ref() != Some(&message) {
                    let _ = warnings.try_send(message.clone());
                    last_error = Some(message);
                }
            }
        }
    }
}

// Apply just this instance's changed fields to the latest on-disk settings.
// Arrays such as the light list are one setting and are replaced as a unit.
fn merge_changes(previous: &Value, current: &Value, disk: &mut Value) {
    if previous == current {
        return;
    }
    if let (Some(before), Some(after), Some(target)) = (
        previous.as_object(),
        current.as_object(),
        disk.as_object_mut(),
    ) {
        for key in before.keys().filter(|key| !after.contains_key(*key)) {
            target.remove(key);
        }
        for (key, value) in after {
            merge_changes(
                before.get(key).unwrap_or(&Value::Null),
                value,
                target.entry(key.clone()).or_insert(Value::Null),
            );
        }
    } else {
        *disk = current.clone();
    }
}

fn save(path: &Path, previous: &Preferences, current: &Preferences) -> io::Result<()> {
    // The lock must survive replacement of the JSON inode. Keep it in the OS
    // temporary directory so only the settings file travels with the executable.
    let mut hash = DefaultHasher::new();
    path.hash(&mut hash);
    let lock_path =
        std::env::temp_dir().join(format!("batch3d-settings-{:016x}.lock", hash.finish()));
    let lock = File::options()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(lock_path)?;
    lock.lock()?;
    let current = serde_json::to_value(current)?;
    let value = match read(path) {
        Ok(Some(existing)) => {
            let mut disk = serde_json::to_value(existing)?;
            merge_changes(&serde_json::to_value(previous)?, &current, &mut disk);
            disk
        }
        Ok(None) => current,
        Err(error) if error.kind() == ErrorKind::InvalidData => current,
        Err(error) => return Err(error),
    };
    // Serialize the typed settings so f32 controls keep their short decimal form.
    let mut merged: Preferences = serde_json::from_value(value)?;
    merged.sftp.clear_disabled_password();
    let mut bytes = serde_json::to_vec_pretty(&merged)?;
    bytes.push(b'\n');
    // Stage on the same filesystem. Readers see either the complete old file
    // or the complete new file, including if a write or rename fails.
    let tmp = path.with_extension(format!("{}.tmp", std::process::id()));
    let mut file = File::options()
        .create(true)
        .truncate(true)
        .write(true)
        .open(&tmp)?;
    let result = file.write_all(&bytes).and_then(|_| file.sync_all());
    drop(file);
    let result = result.and_then(|_| fs::rename(&tmp, path));
    if result.is_err() {
        let _ = fs::remove_file(tmp);
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    #[test]
    fn legacy_export_alpha_initializes_viewport_opacity_only_once() {
        let mut prefs = decode(br#"{"render":{"background":[0.1,0.2,0.3,0.5]}}"#).unwrap();
        assert_eq!(prefs.appearance.viewport_opacity, 0.77 * 0.5);
        prefs.appearance.viewport_opacity = 1.;
        let restored = decode(&serde_json::to_vec(&prefs).unwrap()).unwrap();
        assert_eq!(restored.appearance.viewport_opacity, 1.);
        assert_eq!(restored.render.background, [0.1, 0.2, 0.3, 0.5]);
    }

    #[test]
    fn behavior_switches_default_for_older_settings_and_preserve_explicit_choices() {
        let legacy = decode(br#"{"appearance":{"mode":"light"}}"#).unwrap();
        assert!(legacy.behavior.auto_snap_camera);
        assert!(legacy.behavior.auto_fit_scene);
        assert!(!legacy.behavior.auto_load_folder);

        let mut edited = legacy;
        edited.behavior.auto_snap_camera = false;
        edited.behavior.auto_fit_scene = false;
        edited.behavior.auto_load_folder = true;
        let restored = decode(&serde_json::to_vec(&edited).unwrap()).unwrap();
        assert!(!restored.behavior.auto_snap_camera);
        assert!(!restored.behavior.auto_fit_scene);
        assert!(restored.behavior.auto_load_folder);
    }

    #[test]
    fn simultaneous_instances_keep_independent_edits_and_only_save_known_fields() {
        let id = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir =
            std::env::temp_dir().join(format!("batch3d-settings-test-{}-{id}", std::process::id()));
        fs::create_dir(&dir).unwrap();
        let path = dir.join("settings.json");
        fs::write(
            &path,
            br#"{"sftp":{"host":"test","password":"discard-this-field"}}"#,
        )
        .unwrap();
        let initial = read(&path).unwrap().unwrap();
        assert_eq!(initial.sftp.port, "22");
        assert!(matches!(initial.sftp.auth_method, SftpAuthMethod::Password));
        assert!(initial.sftp.key_path.is_empty());
        let mut user_change = initial.clone();
        user_change.sftp.username = "artist".into();
        let mut port_change = initial.clone();
        port_change.sftp.port = "2222".into();
        let mut key_change = initial.clone();
        let key_path = r"C:\SSH Keys\id_ed25519";
        key_change.sftp.auth_method = SftpAuthMethod::SshKey;
        key_change.sftp.key_path = key_path.into();
        std::thread::scope(|scope| {
            scope.spawn(|| save(&path, &initial, &user_change).unwrap());
            scope.spawn(|| save(&path, &initial, &port_change).unwrap());
            scope.spawn(|| save(&path, &initial, &key_change).unwrap());
        });
        let saved = read(&path).unwrap().unwrap();
        assert_eq!(saved.sftp.host, "test");
        assert_eq!(saved.sftp.username, "artist");
        assert_eq!(saved.sftp.port, "2222");
        assert!(matches!(saved.sftp.auth_method, SftpAuthMethod::SshKey));
        assert_eq!(saved.sftp.key_path, key_path);
        let text = fs::read_to_string(&path).unwrap();
        let json: Value = serde_json::from_str(&text).unwrap();
        assert!(!saved.sftp.save_password);
        assert!(json.pointer("/sftp/password").is_none());
        assert!(!text.contains("discard-this-field"));
        let mut password_change = saved.clone();
        password_change.sftp.auth_method = SftpAuthMethod::Password;
        save(&path, &saved, &password_change).unwrap();
        let restored = read(&path).unwrap().unwrap();
        assert!(matches!(
            restored.sftp.auth_method,
            SftpAuthMethod::Password
        ));
        assert_eq!(restored.sftp.key_path, key_path);
        fs::remove_file(&path).unwrap();
        fs::remove_dir(&dir).unwrap();
    }

    #[test]
    fn sftp_password_is_saved_on_opt_in_and_removed_on_opt_out() {
        let id = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir =
            std::env::temp_dir().join(format!("batch3d-password-test-{}-{id}", std::process::id()));
        fs::create_dir(&dir).unwrap();
        let path = dir.join("settings.json");
        let default = Preferences::default();

        let mut enabled = default.clone();
        enabled.sftp.save_password = true;
        enabled.sftp.remember_password("sample-only".into());
        save(&path, &default, &enabled).unwrap();
        let restored = read(&path).unwrap().unwrap();
        assert!(restored.sftp.save_password);
        assert_eq!(restored.sftp.password.as_deref(), Some("sample-only"));

        let mut emptied = enabled.clone();
        emptied.sftp.remember_password(String::new());
        save(&path, &enabled, &emptied).unwrap();
        let restored_empty = read(&path).unwrap().unwrap();
        assert!(restored_empty.sftp.save_password);
        assert!(restored_empty.sftp.password.is_none());
        save(&path, &emptied, &enabled).unwrap();

        let mut disabled = enabled.clone();
        disabled.sftp.save_password = false;
        disabled.sftp.remember_password("sample-only".into());
        save(&path, &enabled, &disabled).unwrap();

        // An older instance can still write unrelated settings. Its stale opt-in
        // must not bring the password back after another instance disables saving.
        let mut stale_instance = enabled.clone();
        stale_instance.sftp.path = "/new-path".into();
        stale_instance.sftp.remember_password("sample-stale".into());
        save(&path, &enabled, &stale_instance).unwrap();
        let final_settings = read(&path).unwrap().unwrap();
        assert_eq!(final_settings.sftp.path, "/new-path");
        assert!(!final_settings.sftp.save_password);
        assert!(final_settings.sftp.password.is_none());
        let disk: Value = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
        assert!(disk.pointer("/sftp/password").is_none());
        fs::remove_file(&path).unwrap();
        fs::remove_dir(&dir).unwrap();
    }
}
