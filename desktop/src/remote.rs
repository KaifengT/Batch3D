use crate::browser;
use crate::file_table::{self, FileSort};
use crate::preferences::{Preferences, SftpAuthMethod, SftpPreferences};
use crate::scene::python_command;
use crate::viewer::Viewer;
use crate::viewer::file_menu::{FileAction, file_menu_row};
use gpui_kit::assets::IconName;
use gpui_kit::component::input::{InputEvent, InputState};
use gpui_kit::component::scroll::ScrollableElement as _;
use gpui_kit::component::{Disableable as _, h_flex, v_flex};
use gpui_kit::prelude::*;
use gpui_kit::*;
use osserein_components::{OssereinButton, OssereinInput, OssereinText, text_state};
use osserein_core::{Layout, Space};
use serde::Deserialize;
use serde_json::{Value, json};
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

mod header;
mod keyboard;
mod transfer_rate;
use transfer_rate::TransferRate;

const KEY_DISCOVERY_ID: u64 = 0;

#[derive(Deserialize)]
struct Entry {
    // Entries from subdirectories carry the path relative to the listed directory.
    name: String,
    folder: bool,
    modified: Option<i64>,
    size: Option<u64>,
}

impl Entry {
    fn matches(&self, filter: &str) -> bool {
        let name = self.name.rsplit('/').next().unwrap_or(&self.name);
        self.folder || browser::matches_file(name, &self.name, filter)
    }

    fn modified_at(&self) -> Option<SystemTime> {
        let seconds = self.modified?;
        let offset = Duration::from_secs(seconds.unsigned_abs());
        if seconds < 0 {
            UNIX_EPOCH.checked_sub(offset)
        } else {
            UNIX_EPOCH.checked_add(offset)
        }
    }
}

#[derive(Deserialize)]
struct Reply {
    id: u64,
    #[serde(flatten)]
    event: RemoteEvent,
}

#[derive(Deserialize)]
#[serde(tag = "event", rename_all = "snake_case")]
enum RemoteEvent {
    Keys {
        paths: Vec<PathBuf>,
    },
    Listing {
        directory: String,
        entries: Vec<Entry>,
        #[serde(default)]
        recursive: bool,
        open_path: Option<String>,
    },
    Progress {
        bytes: u64,
        total: u64,
    },
    Downloaded {
        path: PathBuf,
        bytes: u64,
    },
    UnknownHost {
        host: String,
        fingerprint: String,
    },
    Cancelled,
    Disconnected,
    Error {
        message: String,
    },
}

struct Process {
    child: Option<Child>,
    input: Option<ChildStdin>,
}

impl Process {
    fn start(events: async_channel::Sender<Result<Reply, String>>) -> Result<Self, String> {
        let mut child = python_command("sftp.py")?
            .spawn()
            .map_err(|e| format!("Cannot start the SFTP service: {e}"))?;
        let input = child.stdin.take();
        let output = child.stdout.take().ok_or("Missing SFTP output")?;
        std::thread::spawn(move || {
            for line in BufReader::new(output).lines() {
                let result = line.map_err(|e| e.to_string()).and_then(|line| {
                    serde_json::from_str(&line).map_err(|e| format!("Invalid SFTP reply: {e}"))
                });
                let failed = result.is_err();
                if events.send_blocking(result).is_err() || failed {
                    return;
                }
            }
            let _ = events.send_blocking(Err(
                "SFTP service exited. Check the Python and Paramiko installation.".into(),
            ));
        });
        Ok(Self {
            child: Some(child),
            input,
        })
    }

    fn send(&mut self, request: Value) -> Result<(), String> {
        let input = self.input.as_mut().ok_or("SFTP service is unavailable")?;
        writeln!(input, "{request}")
            .and_then(|_| input.flush())
            .map_err(|e| e.to_string())
    }
}

impl Drop for Process {
    fn drop(&mut self) {
        self.input.take();
        if let Some(mut child) = self.child.take() {
            // EOF closes the session and cleans up its downloaded files.
            std::thread::spawn(move || {
                let _ = child.wait();
            });
        }
    }
}

#[derive(Clone, Copy)]
enum Operation {
    Connect,
    Browse,
    Download { merge: bool, cancelling: bool },
}

enum Navigation {
    Open(String),
    Browse(String),
}

pub struct RemoteBrowser {
    owner: WeakEntity<Viewer>,
    process: Option<Process>,
    request_id: u64,
    operation: Option<Operation>,
    progress: Option<f32>,
    rate: TransferRate,
    host: Entity<InputState>,
    port: Entity<InputState>,
    user: Entity<InputState>,
    password: Entity<InputState>,
    auth_method: SftpAuthMethod,
    key_path: Entity<InputState>,
    passphrase: Entity<InputState>,
    key_paths: Vec<PathBuf>,
    discovering_keys: bool,
    key_discovery_error: Option<String>,
    path: Entity<InputState>,
    filter: Entity<InputState>,
    recursive: bool,
    sort: FileSort,
    server: Option<String>,
    directory: Option<String>,
    entries: Vec<Entry>,
    selected: Option<String>,
    pending_navigation: Option<Navigation>,
    panel_focus: FocusHandle,
    list_focus: FocusHandle,
    list_scroll: ScrollHandle,
    panel_scroll: ScrollHandle,
    trust: Option<(String, String)>,
    status: String,
}

impl RemoteBrowser {
    pub fn new(owner: WeakEntity<Viewer>, window: &mut Window, cx: &mut Context<Self>) -> Self {
        let saved = Preferences::get(cx).sftp.clone();
        let mut saved_field =
            |label: &'static str, value: String, set: fn(&mut SftpPreferences, String)| {
                let input = text_state(label, window, cx);
                input.update(cx, |state, cx| state.set_value(value, window, cx));
                cx.subscribe(&input, move |_, input, event: &InputEvent, cx| {
                    if matches!(event, InputEvent::Change) {
                        let value = input.read(cx).value().to_string();
                        Preferences::update(cx, |prefs| set(&mut prefs.sftp, value));
                    }
                })
                .detach();
                input
            };
        let host = saved_field("Server", saved.host, |prefs, value| prefs.host = value);
        let port = saved_field("Port", saved.port, |prefs, value| prefs.port = value);
        let user = saved_field("Username", saved.username, |prefs, value| {
            prefs.username = value
        });
        let path = saved_field("Remote path (default: home)", saved.path, |prefs, value| {
            prefs.path = value
        });
        let key_path = saved_field(
            "Private key path (automatic if empty)",
            saved.key_path,
            |prefs, value| prefs.key_path = value,
        );
        let passphrase = cx.new(|cx| {
            InputState::new(window, cx)
                .placeholder("Key passphrase (optional)")
                .masked(true)
        });
        let password = cx.new(|cx| {
            InputState::new(window, cx)
                .placeholder("Password")
                .masked(true)
        });
        if let Some(saved_password) = saved.password {
            password.update(cx, |state, cx| state.set_value(saved_password, window, cx));
        }
        cx.subscribe(&password, |_, input, event: &InputEvent, cx| {
            if matches!(event, InputEvent::Change) && Preferences::get(cx).sftp.save_password {
                let entered = input.read(cx).value().to_string();
                Preferences::update(cx, |prefs| prefs.sftp.remember_password(entered));
            }
        })
        .detach();
        let filter = text_state("Filter files", window, cx);
        cx.subscribe_in(&filter, window, |_, _, event: &InputEvent, _, cx| {
            if matches!(event, InputEvent::Change) {
                cx.notify();
            }
        })
        .detach();
        for field in [
            &host,
            &port,
            &user,
            &password,
            &key_path,
            &passphrase,
            &path,
        ] {
            cx.subscribe_in(
                field,
                window,
                |this, field, event: &InputEvent, window, cx| {
                    if matches!(event, InputEvent::PressEnter { .. })
                        && !this.connect_if_disconnected(window, cx)
                        && *field == this.path
                    {
                        this.go(window, cx);
                    }
                },
            )
            .detach();
        }
        Self {
            owner,
            process: None,
            request_id: 0,
            operation: None,
            progress: None,
            rate: TransferRate::default(),
            host,
            port,
            user,
            password,
            auth_method: saved.auth_method,
            key_path,
            passphrase,
            key_paths: Vec::new(),
            discovering_keys: false,
            key_discovery_error: None,
            path,
            filter,
            recursive: false,
            sort: FileSort::default(),
            server: None,
            directory: None,
            entries: vec![],
            selected: None,
            pending_navigation: None,
            panel_focus: cx.focus_handle(),
            list_focus: cx.focus_handle().tab_stop(true),
            list_scroll: ScrollHandle::new(),
            panel_scroll: ScrollHandle::new(),
            trust: None,
            status: String::new(),
        }
    }

    pub(crate) fn entered_password(&self, cx: &App) -> SharedString {
        self.password.read(cx).value()
    }

    fn set_auth_method(&mut self, method: SftpAuthMethod, window: &Window, cx: &mut Context<Self>) {
        if self.auth_method == method || self.operation.is_some() || self.trust.is_some() {
            return;
        }
        self.auth_method = method;
        self.status.clear();
        Preferences::update(cx, |prefs| prefs.sftp.auth_method = method);
        self.discover_keys(window, cx);
        cx.notify();
    }

    fn discover_keys(&mut self, window: &Window, cx: &mut Context<Self>) {
        if self.auth_method != SftpAuthMethod::SshKey
            || self.discovering_keys
            || self.operation.is_some()
            || self.trust.is_some()
        {
            return;
        }
        self.key_discovery_error = None;
        match self.send(
            json!({"id": KEY_DISCOVERY_ID, "op": "discover_keys"}),
            window,
            cx,
        ) {
            Ok(()) => self.discovering_keys = true,
            Err(error) => {
                self.key_paths.clear();
                self.key_discovery_error = Some(error);
            }
        }
        cx.notify();
    }

    fn set_key_path(&mut self, path: &Path, window: &mut Window, cx: &mut Context<Self>) {
        let value = path.to_string_lossy().into_owned();
        self.key_path
            .update(cx, |input, cx| input.set_value(value.clone(), window, cx));
        Preferences::update(cx, |prefs| prefs.sftp.key_path = value);
        cx.notify();
    }

    fn choose_key_file(&self, window: &Window, cx: &mut Context<Self>) {
        let dialog = browser::dialog::pick(false, false, window, cx);
        cx.spawn_in(window, async move |this, cx| {
            let result = dialog.await;
            let _ = this.update_in(cx, |v, window, cx| match result {
                Ok(Some(paths)) => {
                    if let Some(path) = paths.first() {
                        v.set_key_path(path, window, cx);
                    }
                }
                Err(error) => {
                    v.status = error;
                    cx.notify();
                }
                Ok(None) => {}
            });
        })
        .detach();
    }

    fn send(
        &mut self,
        payload: Value,
        window: &Window,
        cx: &mut Context<Self>,
    ) -> Result<(), String> {
        if self.process.is_none() {
            let (events, replies) = async_channel::unbounded();
            self.process = Some(Process::start(events)?);
            cx.spawn_in(window, async move |this, cx| {
                while let Ok(reply) = replies.recv().await {
                    if this
                        .update_in(cx, |view, window, cx| view.reply(reply, window, cx))
                        .is_err()
                    {
                        break;
                    }
                }
            })
            .detach();
        }
        self.process.as_mut().unwrap().send(payload)
    }

    fn request(
        &mut self,
        op: Operation,
        mut payload: Value,
        window: &Window,
        cx: &mut Context<Self>,
    ) {
        if self.operation.is_some() {
            return;
        }
        self.request_id += 1;
        payload["id"] = self.request_id.into();
        match self.send(payload, window, cx) {
            Ok(()) => {
                self.operation = Some(op);
                self.status = match op {
                    Operation::Connect => "Connecting…",
                    Operation::Browse => "Reading directory…",
                    Operation::Download { .. } => {
                        self.progress = None;
                        self.rate = TransferRate::default();
                        self.watch_transfer_rate(cx);
                        ""
                    }
                }
                .into();
            }
            Err(e) => self.status = e,
        }
        cx.notify();
    }

    fn watch_transfer_rate(&self, cx: &mut Context<Self>) {
        let request_id = self.request_id;
        cx.spawn(async move |this, cx| {
            loop {
                cx.background_executor()
                    .timer(transfer_rate::STALL_TIMEOUT)
                    .await;
                let running = this.update(cx, |view, cx| {
                    if view.request_id != request_id
                        || !matches!(view.operation, Some(Operation::Download { .. }))
                    {
                        return false;
                    }
                    if view.rate.clear_if_stalled() {
                        cx.notify();
                    }
                    true
                });
                if !matches!(running, Ok(true)) {
                    break;
                }
            }
        })
        .detach();
    }

    fn reply(&mut self, reply: Result<Reply, String>, window: &mut Window, cx: &mut Context<Self>) {
        let Reply { id, event } = match reply {
            Ok(reply) => reply,
            Err(e) => {
                if self.discovering_keys {
                    self.discovering_keys = false;
                    self.key_paths.clear();
                    self.key_discovery_error = Some(e.clone());
                }
                self.status = e;
                self.operation = None;
                self.pending_navigation = None;
                self.process = None;
                self.server = None;
                self.directory = None;
                self.selected = None;
                self.entries.clear();
                cx.notify();
                return;
            }
        };
        if id == KEY_DISCOVERY_ID {
            self.discovering_keys = false;
            match event {
                RemoteEvent::Keys { paths } => self.key_paths = paths,
                RemoteEvent::Error { message } => {
                    self.key_paths.clear();
                    self.key_discovery_error = Some(message);
                }
                _ => {}
            }
            cx.notify();
            return;
        }
        if id != self.request_id {
            return;
        }
        let operation = self.operation;
        if !matches!(event, RemoteEvent::Progress { .. }) {
            self.operation = None;
            self.status.clear();
        }
        match event {
            RemoteEvent::Keys { .. } => {}
            RemoteEvent::Listing {
                directory,
                entries,
                recursive,
                open_path,
            } => {
                if self.directory.as_deref() != Some(directory.as_str()) {
                    self.selected = None;
                    self.list_scroll.scroll_to_top_of_item(0);
                }
                if matches!(operation, Some(Operation::Connect)) {
                    if self.panel_focus.contains_focused(window, cx) {
                        window.focus(&self.list_focus, cx);
                    }
                    let host = self.host.read(cx).value();
                    let host = host.trim().trim_matches(['[', ']']);
                    let port = self.port.read(cx).value();
                    self.server = Some(match (port.trim(), host.contains(':')) {
                        ("22", _) => host.to_owned(),
                        (port, true) => format!("[{host}]:{port}"),
                        (port, false) => format!("{host}:{port}"),
                    });
                }
                if self.path.read(cx).value().as_ref() != directory {
                    self.path.update(cx, |state, cx| {
                        state.set_value(directory.clone(), window, cx)
                    });
                    Preferences::update(cx, |prefs| prefs.sftp.path = directory.clone());
                }
                let prefix = format!("{}/", directory.trim_end_matches('/'));
                self.directory = Some(directory);
                self.entries = entries;
                self.recursive = recursive;
                self.sort();
                self.selected = self.selected.take().filter(|path| {
                    let name = path.strip_prefix(&prefix);
                    name == Some("..")
                        || self
                            .entries
                            .iter()
                            .any(|entry| Some(entry.name.as_str()) == name)
                });
                if let Some(path) = open_path {
                    self.download(&path, false, window, cx);
                }
            }
            RemoteEvent::UnknownHost { host, fingerprint } => {
                self.trust = Some((host, fingerprint));
            }
            RemoteEvent::Progress { bytes, total } => {
                if matches!(operation, Some(Operation::Download { .. })) {
                    self.progress =
                        (total > 0).then(|| 100. * bytes.min(total) as f32 / total as f32);
                    self.rate.record(bytes);
                }
            }
            RemoteEvent::Downloaded { path, bytes } => {
                if let Some(Operation::Download { merge, cancelling }) = operation {
                    if cancelling {
                        self.status = "Download cancelled".into();
                    } else {
                        self.progress = Some(100.);
                        self.rate.record(bytes);
                        let _ = self
                            .owner
                            .update(cx, |viewer, cx| viewer.open_remote(path, merge, cx));
                    }
                }
            }
            RemoteEvent::Cancelled => self.status = "Download cancelled".into(),
            RemoteEvent::Disconnected => {
                self.server = None;
                self.directory = None;
                self.entries.clear();
                self.selected = None;
            }
            RemoteEvent::Error { message } => self.status = message,
        }
        if self.operation.is_none()
            && let Some(next) = self.pending_navigation.take()
        {
            self.navigate(Some(next), window, cx);
        }
        cx.notify();
    }

    fn connect(&mut self, trust: bool, window: &Window, cx: &mut Context<Self>) {
        let host = self.host.read(cx).value();
        let user = self.user.read(cx).value();
        let Ok(port) = self.port.read(cx).value().trim().parse::<u16>() else {
            self.status = "Port must be between 1 and 65535".into();
            cx.notify();
            return;
        };
        let fingerprint = trust
            .then(|| self.trust.as_ref().map(|(_, key)| key.clone()))
            .flatten();
        self.trust = None;
        let mut payload = json!({
            "op": "connect",
            "host": host.as_ref(),
            "port": port,
            "user": user.as_ref(),
            "auth_method": self.auth_method,
            "directory": self.path.read(cx).value().as_ref(),
            "recursive": self.recursive,
            "fingerprint": fingerprint,
        });
        match self.auth_method {
            SftpAuthMethod::Password => {
                payload["password"] = self.password.read(cx).value().as_ref().into();
            }
            SftpAuthMethod::SshKey => {
                payload["key_path"] = self.key_path.read(cx).value().trim().into();
                payload["passphrase"] = self.passphrase.read(cx).value().as_ref().into();
            }
        }
        self.request(Operation::Connect, payload, window, cx);
    }

    fn browse(&mut self, path: &str, window: &Window, cx: &mut Context<Self>) {
        self.browse_with_mode(path, self.recursive, window, cx);
    }

    fn browse_with_mode(
        &mut self,
        path: &str,
        recursive: bool,
        window: &Window,
        cx: &mut Context<Self>,
    ) {
        self.request(
            Operation::Browse,
            json!({"op": "list", "path": path, "recursive": recursive}),
            window,
            cx,
        );
    }

    fn go(&mut self, window: &Window, cx: &mut Context<Self>) {
        let path = self.path.read(cx).value();
        self.request(
            Operation::Browse,
            json!({"op": "go", "path": path.as_ref(), "recursive": self.recursive}),
            window,
            cx,
        );
    }

    fn browse_parent(&mut self, _: &ClickEvent, window: &mut Window, cx: &mut Context<Self>) {
        window.focus(&self.list_focus, cx);
        self.navigate(Some(Navigation::Browse("..".into())), window, cx);
    }

    fn download(&mut self, path: &str, merge: bool, window: &Window, cx: &mut Context<Self>) {
        if self.operation.is_none() && !merge {
            self.selected = Some(path.to_owned());
        }
        self.request(
            Operation::Download {
                merge,
                cancelling: false,
            },
            json!({"op": "download", "path": path}),
            window,
            cx,
        );
    }

    fn cancel(&mut self, cx: &mut Context<Self>) {
        if let Some(Operation::Download { cancelling, .. }) = &mut self.operation
            && let Some(process) = &mut self.process
        {
            match process.send(json!({"op": "cancel", "id": self.request_id})) {
                Ok(()) => {
                    *cancelling = true;
                }
                Err(e) => self.status = e,
            }
            cx.notify();
        }
    }

    fn sort(&mut self) {
        self.sort.sort_by(&mut self.entries, |entry| {
            (
                Path::new(&entry.name),
                entry.folder,
                entry.modified_at(),
                entry.size,
            )
        });
    }

    fn login_form(&self, busy: bool, cx: &mut Context<Self>) -> impl IntoElement {
        use osserein_components::{MenuEntry, OssereinTabs, TabsVariant, dropdown_button};

        let trust = self.trust.is_some();
        let locked = busy || trust;
        let using_key = self.auth_method == SftpAuthMethod::SshKey;
        let mut method = OssereinTabs::new("sftp-auth-method")
            .labels(["Password", "SSH Key"])
            .variant(TabsVariant::Segmented)
            .fill_width()
            .selected(usize::from(using_key))
            .on_select(cx.listener(|browser, index, window, cx| {
                let method = if *index == 0 {
                    SftpAuthMethod::Password
                } else {
                    SftpAuthMethod::SshKey
                };
                browser.set_auth_method(method, window, cx);
            }));
        if locked {
            method = method.disabled_at(0).disabled_at(1);
        }

        let credentials = if using_key {
            let key_status = if locked {
                None
            } else if self.discovering_keys {
                Some("Looking for private keys in ~/.ssh…".into())
            } else if let Some(error) = &self.key_discovery_error {
                Some(error.clone())
            } else if self.key_paths.is_empty() {
                Some("No private keys found in ~/.ssh.".into())
            } else {
                None
            };
            let passphrase_row = h_flex().gap(Space::XS).child(
                div()
                    .flex_1()
                    .min_w_0()
                    .child(OssereinInput::new(&self.passphrase).disabled(locked)),
            );
            let passphrase_row = if !locked && key_status.is_none() {
                let entries = std::iter::once(MenuEntry::action(
                    "Automatic (~/.ssh)",
                    cx.listener(|browser, _, window, cx| {
                        browser.set_key_path(Path::new(""), window, cx);
                    }),
                ))
                .chain(self.key_paths.iter().cloned().map(|path| {
                    let label = path
                        .file_name()
                        .unwrap_or(path.as_os_str())
                        .to_string_lossy()
                        .into_owned();
                    MenuEntry::action(
                        label,
                        cx.listener(move |browser, _, window, cx| {
                            browser.set_key_path(&path, window, cx);
                        }),
                    )
                }))
                .collect();
                passphrase_row.child(div().flex_shrink_0().child(dropdown_button(
                    "detected-ssh-keys",
                    "Detected keys",
                    entries,
                )))
            } else {
                passphrase_row
            };

            v_flex()
                .gap(Space::XS)
                .child(
                    h_flex()
                        .gap(Space::XS)
                        .child(
                            div()
                                .flex_1()
                                .min_w_0()
                                .child(OssereinInput::new(&self.key_path).disabled(locked)),
                        )
                        .child(
                            OssereinButton::new("browse-ssh-key", "Browse")
                                .compact()
                                .disabled(locked)
                                .on_click(cx.listener(|browser, _, window, cx| {
                                    browser.choose_key_file(window, cx);
                                })),
                        ),
                )
                .when_some(key_status, |fields, status| {
                    fields.child(OssereinText::caption(status))
                })
                .child(passphrase_row)
                .into_any_element()
        } else {
            OssereinInput::new(&self.password)
                .disabled(locked)
                .into_any_element()
        };

        v_flex()
            .gap(Space::XS)
            .child(
                h_flex()
                    .gap(Space::XS)
                    .child(
                        div()
                            .flex_1()
                            .child(OssereinInput::new(&self.host).disabled(locked)),
                    )
                    .child(
                        div()
                            .w(px(88.))
                            .flex_shrink_0()
                            .child(OssereinInput::new(&self.port).disabled(locked)),
                    ),
            )
            .child(OssereinInput::new(&self.user).disabled(locked))
            .child(method)
            .child(credentials)
            .child(OssereinInput::new(&self.path).disabled(locked))
            .when_some(self.trust.as_ref(), |form, (host, fingerprint)| {
                form.child(OssereinText::caption(format!(
                    "Confirm the fingerprint for {host} with the server administrator."
                )))
                .child(OssereinText::caption(fingerprint.clone()))
                .child(
                    OssereinButton::new("reject-ssh-host", "Back")
                        .compact()
                        .on_click(cx.listener(|v, _, _, cx| {
                            v.trust = None;
                            cx.notify();
                        })),
                )
            })
            .child(
                OssereinButton::new(
                    "connect-ssh",
                    if trust {
                        "Trust and connect"
                    } else {
                        "Connect SFTP"
                    },
                )
                .primary()
                .compact()
                .disabled(busy)
                .on_click(cx.listener(move |v, _, window, cx| v.connect(trust, window, cx))),
            )
    }

    fn file_list(
        &self,
        directory: &str,
        has_parent: bool,
        busy: bool,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> impl IntoElement {
        let filter = self.filter.read(cx).value();
        let navigating = self.can_navigate();
        let mut rows = v_flex()
            .id("sftp-entries")
            .absolute()
            .inset_0()
            .overflow_y_scroll()
            .track_scroll(&self.list_scroll);
        let mut any_visible = false;
        for (i, entry) in self.entries.iter().enumerate() {
            if !entry.matches(&filter) {
                continue;
            }
            any_visible = true;
            let path = format!("{}/{}", directory.trim_end_matches('/'), entry.name);
            let target = path.clone();
            let folder = entry.folder;
            let file = file_table::row(
                ("remote-file", i),
                entry.name.clone(),
                folder,
                entry.modified_at(),
                entry.size,
                self.selected.as_ref() == Some(&path),
                !navigating,
                path.clone(),
                cx,
            )
            .flex_shrink_0()
            .on_click(cx.listener(move |v, _, window, cx| {
                window.focus(&v.list_focus, cx);
                v.selected = Some(target.clone());
                let action = if folder {
                    Navigation::Browse(target.clone())
                } else {
                    Navigation::Open(target.clone())
                };
                v.navigate(Some(action), window, cx);
            }));
            let source = path.clone();
            let owner = cx.weak_entity();
            let mut menu = vec![FileAction::new("Copy remote path", move |window, cx| {
                let status = crate::capture::copy_path(&source, window, cx).map_or_else(
                    |error| format!("Copy failed · {error}"),
                    |_| "Copied remote path".into(),
                );
                let _ = owner.update(cx, |browser, cx| {
                    browser.status = status;
                    cx.notify();
                });
            })];
            if !folder {
                let owner = cx.weak_entity();
                menu.push(
                    FileAction::new("Merge into scene", move |window, cx| {
                        let _ = owner.update(cx, |v, cx| v.download(&path, true, window, cx));
                    })
                    .disabled(busy),
                );
            }
            rows = rows.child(file_menu_row(
                file,
                ("remote-context", i),
                menu,
                self.owner.clone(),
            ));
        }
        v_flex()
            .size_full()
            .gap(Space::XS)
            .child(self.connection_header(window, cx))
            .child(
                h_flex()
                    .flex_shrink_0()
                    .gap(Space::XS)
                    .child(
                        crate::file_controls::icon_button(
                            "remote-up",
                            IconName::ArrowUp,
                            "Parent directory",
                        )
                        .disabled(!navigating || !has_parent)
                        .on_click(cx.listener(Self::browse_parent)),
                    )
                    .child(
                        div()
                            .flex_1()
                            .min_w_0()
                            .child(OssereinInput::new(&self.path).disabled(busy)),
                    )
                    .child(
                        crate::file_controls::icon_button(
                            "remote-go",
                            IconName::ArrowRight,
                            "Go to directory or open file",
                        )
                        .disabled(busy)
                        .on_click(cx.listener(|v, _, window, cx| v.go(window, cx))),
                    ),
            )
            .child(crate::file_controls::toolbar(
                &self.filter,
                !busy,
                cx.listener(|v, _, window, cx| v.browse(".", window, cx)),
                crate::file_controls::recursive_checkbox(
                    self.recursive,
                    !busy,
                    cx.listener(|v, checked: &bool, window, cx| {
                        v.browse_with_mode(".", *checked, window, cx);
                    }),
                ),
            ))
            .child(file_table::header(
                self.sort,
                cx.listener(|v, sort: &FileSort, _, cx| {
                    v.sort = *sort;
                    v.sort();
                    cx.notify();
                }),
                cx,
            ))
            .child(
                v_flex()
                    .id("remote-list")
                    .track_focus(&self.list_focus)
                    .tab_index(0)
                    .on_mouse_down(
                        MouseButton::Left,
                        cx.listener(|v, _, window, cx| {
                            window.focus(&v.list_focus, cx);
                        }),
                    )
                    .on_key_down(cx.listener(Self::list_key_down))
                    .flex_1()
                    .min_h_0()
                    .w_full()
                    .gap(Space::XS)
                    .when(has_parent, |list| {
                        list.child(
                            file_table::row(
                                "sftp-parent-row",
                                "..".into(),
                                true,
                                None,
                                None,
                                self.selected.as_deref().is_some_and(|s| s.ends_with("/..")),
                                !navigating,
                                "Parent directory".into(),
                                cx,
                            )
                            .flex_shrink_0()
                            .accessibility_label("Open parent directory")
                            .on_click(cx.listener(Self::browse_parent)),
                        )
                    })
                    .child(if any_visible {
                        div()
                            .relative()
                            .flex_1()
                            .min_h_0()
                            .child(rows)
                            .vertical_scrollbar(&self.list_scroll)
                            .into_any_element()
                    } else {
                        crate::empty_state::empty_hint(if self.entries.is_empty() {
                            "No folders or supported files."
                        } else {
                            "No files match this filter."
                        })
                        .into_any_element()
                    }),
            )
    }
}

impl Render for RemoteBrowser {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let busy = self.operation.is_some();
        let mut panel = v_flex().w_full().gap(Space::XS);
        if let Some(directory) = &self.directory {
            let has_parent = directory != "/";
            // Reserve space for the controls, pinned parent and one scrolling row.
            // When the floating window is shorter, scroll the entire remote pane.
            let min_height = px(170.)
                + if has_parent {
                    Layout::NAV_ROW_HEIGHT + Space::XS
                } else {
                    px(0.)
                }
                + if self.status.is_empty() {
                    px(0.)
                } else {
                    px(28.)
                };
            panel = panel.h_full().min_h(min_height).child(
                div()
                    .flex_1()
                    .min_h_0()
                    .child(self.file_list(directory, has_parent, busy, window, cx)),
            );
        }
        panel = panel.when(!self.status.is_empty(), |panel| {
            panel.child(OssereinText::caption(self.status.clone()))
        });
        if self.directory.is_none() {
            panel = panel.child(self.login_form(busy, cx));
        }
        div()
            .relative()
            .size_full()
            .child(
                div()
                    .id("sftp-scroll")
                    .track_focus(&self.panel_focus)
                    .size_full()
                    .track_scroll(&self.panel_scroll)
                    .overflow_y_scroll()
                    .child(panel),
            )
            .vertical_scrollbar(&self.panel_scroll)
    }
}
