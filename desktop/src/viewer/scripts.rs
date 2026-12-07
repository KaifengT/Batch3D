use super::{Tool, Viewer};
use crate::empty_state::empty_hint;
use crate::scene::Load;
use crate::scripting::{Event, SceneFile, Session};
use crate::view_preferences::CameraEdit;
use crate::worker::Input;
use batch3d_renderer::{RenderMode, ViewPreset};
use gpui_kit::component::input::{
    InputEvent, InputState, NumberInput, NumberInputEvent, StepAction,
};
use gpui_kit::component::scroll::ScrollableElement as _;
use gpui_kit::component::select::{SelectEvent, SelectState};
use gpui_kit::component::slider::{SliderEvent, SliderValue};
use gpui_kit::component::{ActiveTheme as _, Disableable as _, FocusableExt as _, h_flex, v_flex};
use gpui_kit::prelude::*;
use gpui_kit::*;
use osserein_components::{
    OssereinButton, OssereinCheckbox, OssereinInput, OssereinSelect, OssereinSlider, OssereinText,
    SliderState, select_state, text_state,
};
use osserein_core::{Radius, Space};
use serde::Deserialize;
use serde_json::{Value, json};
use std::collections::{BTreeMap, HashSet, VecDeque};
use std::path::{Path, PathBuf};

const MAX_TRANSCRIPT: usize = 40_000;

fn is_python_script(path: &Path) -> bool {
    path.extension()
        .is_some_and(|ext| ext.eq_ignore_ascii_case("py"))
}

#[derive(Clone, Copy, Default, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
enum Kind {
    Row,
    #[default]
    Column,
    Label,
    Button,
    Select,
    Check,
    Slider,
    Number,
    Text,
}

#[derive(Clone, Default, Deserialize)]
#[serde(default)]
struct Node {
    kind: Kind,
    id: String,
    label: String,
    value: Value,
    options: Vec<String>,
    min: Option<f64>,
    max: Option<f64>,
    step: Option<f64>,
    enabled: Option<bool>,
    children: Vec<Node>,
}

impl Node {
    fn enabled(&self) -> bool {
        self.enabled.unwrap_or(true)
    }

    fn slider(&self) -> (f32, f32, f32, f32) {
        let min = self.min.unwrap_or(0.) as f32;
        let max = self.max.unwrap_or(1.) as f32;
        let step = self.step.unwrap_or(1.) as f32;
        let value = self.value.as_f64().unwrap_or(f64::from(min)) as f32;
        (min, max, step, value)
    }

    fn input_value(&self) -> String {
        match &self.value {
            Value::String(text) => text.clone(),
            Value::Number(number) => number.to_string(),
            _ => String::new(),
        }
    }

    fn number(&self, text: &str, delta: f64) -> Option<Value> {
        let value = text.trim().parse::<f64>().ok()? + delta * self.step.unwrap_or(1.);
        if !value.is_finite() {
            return None;
        }
        let value = value.max(self.min.unwrap_or(f64::NEG_INFINITY));
        let value = value.min(self.max.unwrap_or(f64::INFINITY));
        value.is_finite().then(|| json!(value))
    }
}

#[derive(Deserialize)]
struct Panel {
    id: String,
    title: String,
    layout: Node,
}

enum Control {
    Input(Entity<InputState>, Value, bool),
    Slider(Entity<SliderState>, (f32, f32, f32)),
    Select(Entity<SelectState<Vec<String>>>, Vec<String>),
}

enum Job {
    Run(PathBuf),
    Console(String),
    Widget(String, Value, bool),
    Event(String, Value),
}

enum Update {
    Scene(Option<SceneFile>),
    Command(Value),
}

pub(super) struct ScriptWorkbench {
    path: Option<PathBuf>,
    session: Option<Session>,
    epoch: u64,
    busy: bool,
    more: bool,
    input: Entity<InputState>,
    transcript: String,
    scroll: ScrollHandle,
    history: Vec<String>,
    history_index: Option<usize>,
    panels: Vec<Panel>,
    controls: BTreeMap<String, Control>,
    pending: VecDeque<Job>,
    updates: VecDeque<Update>,
    listeners: HashSet<String>,
    pick: Option<(u64, [u32; 2], &'static str)>,
    has_script_scene: bool,
    discard_scene_until_done: bool,
}

impl ScriptWorkbench {
    pub(super) fn new(window: &mut Window, cx: &mut Context<Viewer>) -> Self {
        let input = text_state("Enter Python code", window, cx);
        cx.subscribe_in(
            &input,
            window,
            |viewer, _, event: &InputEvent, window, cx| {
                if matches!(event, InputEvent::PressEnter { .. }) {
                    viewer.submit_python(window, cx);
                }
            },
        )
        .detach();
        Self {
            path: None,
            session: None,
            epoch: 0,
            busy: false,
            more: false,
            input,
            transcript: String::new(),
            scroll: ScrollHandle::new(),
            history: Vec::new(),
            history_index: None,
            panels: Vec::new(),
            controls: BTreeMap::new(),
            pending: VecDeque::new(),
            updates: VecDeque::new(),
            listeners: HashSet::new(),
            pick: None,
            has_script_scene: false,
            discard_scene_until_done: false,
        }
    }

    fn log(&mut self, text: &str) {
        self.transcript.push_str(text);
        if self.transcript.len() > MAX_TRANSCRIPT {
            let start = self
                .transcript
                .ceil_char_boundary(self.transcript.len() - MAX_TRANSCRIPT);
            self.transcript.drain(..start);
        }
        self.scroll.scroll_to_bottom();
    }
}

impl Viewer {
    pub(super) fn open_mixed(
        &mut self,
        mut paths: Vec<PathBuf>,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        let mut script = None;
        paths.retain(|path| {
            if path.is_file() && is_python_script(path) {
                script = Some(path.clone());
                false
            } else {
                true
            }
        });
        if !paths.is_empty() {
            self.open(paths, cx);
        }
        if let Some(path) = script {
            self.open_script(path, window, cx);
        }
    }

    pub(super) fn focus_console(&self, window: &mut Window, cx: &mut Context<Self>) {
        window.focus(&self.script.input.focus_handle(cx), cx);
    }

    fn choose_script(&self, window: &Window, cx: &mut Context<Self>) {
        let dialog = crate::browser::dialog::pick(false, false, window, cx);
        cx.spawn_in(window, async move |this, cx| {
            let result = dialog.await;
            let _ = this.update_in(cx, |viewer, window, cx| {
                match result {
                    Ok(Some(paths)) => {
                        if let Some(path) = paths.into_iter().next() {
                            if is_python_script(&path) {
                                viewer.open_script(path, window, cx);
                            } else {
                                viewer.feedback.warning("Choose a Python (.py) script", cx);
                            }
                        }
                    }
                    Err(error) => viewer.feedback.error(error, cx),
                    _ => {}
                }
                cx.notify();
            });
        })
        .detach();
    }

    fn open_script(&mut self, path: PathBuf, window: &mut Window, cx: &mut Context<Self>) {
        if let Some(directory) = path.parent() {
            crate::browser::remember_directory(directory, cx);
        }
        self.script.path = Some(path);
        self.active_tool = Some(Tool::Scripts);
        self.run_script(window, cx);
    }

    fn run_script(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if let Some(path) = self.script.path.clone() {
            match std::path::absolute(path) {
                Ok(path) => self.queue_python(Job::Run(path), window, cx),
                Err(error) => self.script_error(error.to_string(), cx),
            }
        }
    }

    fn script_error(&mut self, error: String, cx: &mut Context<Self>) {
        self.script.log(&format!("{error}\n"));
        self.active_tool = Some(Tool::Console);
        cx.notify();
    }

    fn start_python(&mut self, window: &mut Window, cx: &mut Context<Self>) -> Result<(), String> {
        let (session, receiver) = Session::start()?;
        let epoch = self.script.epoch;
        self.script.session = Some(session);
        cx.spawn_in(window, async move |this, cx| {
            while let Ok(event) = receiver.recv().await {
                let result = this.update_in(cx, |viewer, window, cx| {
                    if viewer.script.epoch != epoch {
                        return false;
                    }
                    viewer.python_event(event, window, cx);
                    true
                });
                if !matches!(result, Ok(true)) {
                    break;
                }
            }
        })
        .detach();
        Ok(())
    }

    fn queue_python(&mut self, job: Job, window: &mut Window, cx: &mut Context<Self>) {
        if self.script.session.is_none()
            && let Err(error) = self.start_python(window, cx)
        {
            self.script_error(error, cx);
            return;
        }
        if let Job::Widget(id, value, true) = &job
            && let Some(Job::Widget(last, previous, true)) = self.script.pending.back_mut()
            && last == id
        {
            *previous = value.clone();
        } else if matches!(&job, Job::Run(_)) || self.script.pending.len() < 128 {
            self.script.pending.push_back(job);
        }
        self.dispatch_python(cx);
        cx.notify();
    }

    fn dispatch_python(&mut self, cx: &mut Context<Self>) {
        if self.script.busy
            || self.loading
            || !self.script.updates.is_empty()
            // A script opened with scene files should see the newly loaded scene.
            || (self.local_browsing && matches!(self.script.pending.front(), Some(Job::Run(_))))
        {
            return;
        }
        let Some(session) = &self.script.session else {
            return;
        };
        let Some(job) = self.script.pending.pop_front() else {
            return;
        };
        let state = self.python_state();
        let result = session.state(state).and_then(|_| match job {
            Job::Run(path) => session.run_file(&path),
            Job::Console(code) => session.console(&code),
            Job::Widget(id, value, _) => session.widget_event(&id, value),
            Job::Event(name, value) => session.host_event(&name, value),
        });
        match result {
            Ok(()) => self.script.busy = true,
            Err(error) => self.script_error(error, cx),
        }
    }

    fn submit_python(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if self.script.busy || self.loading {
            return;
        }
        let code = self.script.input.read(cx).value().to_string();
        if code.trim().is_empty() && !self.script.more {
            return;
        }
        let prefix = if self.script.more { "..." } else { ">>>" };
        self.script.log(&format!("{prefix} {code}\n"));
        if !code.trim().is_empty() {
            self.script.history.push(code.clone());
            if self.script.history.len() > 256 {
                self.script.history.remove(0);
            }
        }
        self.script.history_index = None;
        self.script
            .input
            .update(cx, |input, cx| input.set_value("", window, cx));
        self.queue_python(Job::Console(code), window, cx);
    }

    fn python_history(&mut self, previous: bool, window: &mut Window, cx: &mut Context<Self>) {
        let len = self.script.history.len();
        let current = self.script.history_index.unwrap_or(len);
        let index = if previous {
            current.saturating_sub(1)
        } else {
            (current + 1).min(len)
        };
        self.script.history_index = (index < len).then_some(index);
        let value = self.script.history.get(index).cloned().unwrap_or_default();
        self.script
            .input
            .update(cx, |input, cx| input.set_value(value, window, cx));
    }

    fn reset_python(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        self.script.epoch += 1;
        self.script.session.take();
        self.script.busy = false;
        self.script.more = false;
        self.script.pending.clear();
        self.script.updates.clear();
        self.script.controls.clear();
        self.script.panels.clear();
        self.script.listeners.clear();
        self.script.history.clear();
        self.script.history_index = None;
        self.script.pick = None;
        self.script.discard_scene_until_done = false;
        self.script
            .input
            .update(cx, |input, cx| input.set_value("", window, cx));
        self.script.log("\nPython session reset.\n");
        if self.script.has_script_scene {
            self.script.updates.push_back(Update::Scene(None));
            self.finish_script_load(cx);
        }
        cx.notify();
    }

    pub(super) fn clear_script_workspace(&mut self) {
        if let Some(session) = &self.script.session {
            let _ = session.clear_scene();
        }
        self.script
            .updates
            .retain(|update| !matches!(update, Update::Scene(_)));
        self.script.has_script_scene = false;
        self.script.discard_scene_until_done = self.script.busy;
    }

    fn python_event(&mut self, event: Event, window: &mut Window, cx: &mut Context<Self>) {
        match event {
            Event::Ready => {}
            Event::Output { stream, text } => {
                self.script.log(&text);
                if stream == "stderr" {
                    self.active_tool = Some(Tool::Console);
                }
            }
            Event::Done { more } => {
                self.script.busy = false;
                self.script.more = more;
                self.script.discard_scene_until_done = false;
            }
            Event::Panel(panel) => self.set_python_panel(panel, window, cx),
            Event::Command(command) => self.script.updates.push_back(Update::Command(command)),
            Event::Scene { path } if !self.script.discard_scene_until_done => {
                self.script.updates.push_back(Update::Scene(Some(path)));
            }
            Event::Scene { .. } => {}
            Event::Exited(error) => {
                self.script.epoch += 1;
                self.script.session.take();
                self.script.busy = false;
                self.script.more = false;
                self.script.discard_scene_until_done = false;
                self.script.pending.clear();
                self.script.listeners.clear();
                self.script.controls.clear();
                self.script.panels.clear();
                self.script_error(error, cx);
            }
        }
        // Wait for the current Python call to finish publishing its snapshot
        // and actions before dispatching the next UI event.
        if !self.script.busy {
            self.finish_script_load(cx);
        }
        cx.notify();
    }

    pub(super) fn finish_script_load(&mut self, cx: &mut Context<Self>) {
        while !self.loading {
            match self.script.updates.pop_front() {
                Some(Update::Scene(path)) => {
                    self.script.has_script_scene = path.is_some();
                    self.load_scene(Load::Script(path), "Updating script objects".into(), cx);
                }
                Some(Update::Command(command)) => {
                    if let Err(error) = self.python_command(&command, cx) {
                        self.script_error(error, cx);
                    }
                }
                None => break,
            }
        }
        self.dispatch_python(cx);
    }

    pub(super) fn script_scene_loaded(&mut self, script_update: bool, cx: &mut Context<Self>) {
        self.script.pick = None;
        if !script_update && self.script.listeners.contains("scene.loaded") {
            let state = self.python_state();
            self.script
                .pending
                .push_back(Job::Event("scene.loaded".into(), state));
        }
        self.finish_script_load(cx);
    }

    pub(super) fn request_script_pick(&mut self, position: Point<Pixels>, button: &'static str) {
        if !self.script.listeners.contains("viewport.pick") || self.loading {
            return;
        }
        let (x, y, scale, _, _) = self.viewport.get();
        let [x, y] = [
            (f32::from(position.x) - x) * scale,
            (f32::from(position.y) - y) * scale,
        ];
        let (w, h) = self.dimensions;
        if x >= 0. && y >= 0. && x < w as f32 && y < h as f32 {
            self.surface_request += 1;
            let uv = [x as u32, y as u32];
            self.script.pick = Some((self.surface_request, uv, button));
            self.workers.input(Input::SurfaceAt(
                self.loaded,
                self.surface_request,
                uv,
                [w, h],
            ));
        }
    }

    pub(super) fn script_pick_result(
        &mut self,
        request: u64,
        point: Option<[f32; 3]>,
        cx: &mut Context<Self>,
    ) -> bool {
        let Some((id, uv, button)) = self.script.pick else {
            return false;
        };
        if id != request {
            return false;
        }
        self.script.pick = None;
        if let Some(position) = point
            && self.script.pending.len() < 128
        {
            self.script.pending.push_back(Job::Event(
                "viewport.pick".into(),
                json!({"uv": uv, "position": position, "button": button}),
            ));
            self.dispatch_python(cx);
        }
        true
    }

    fn python_state(&self) -> Value {
        let mut objects = Vec::new();
        if let Some(meta) = &self.metadata {
            for (id, path) in &meta.paths {
                let parts = if id.starts_with("~script/") {
                    &path[1..]
                } else {
                    path.as_slice()
                };
                objects.push(json!({
                    "id": id, "name": parts.join("/"), "path": path,
                    "visible": !meta.hidden.contains(id)
                }));
            }
        }
        json!({
            "api_version": 1,
            "file": self.displayed_path,
            "objects": objects,
            "selected": self.selected_ids.iter().min(),
            "selected_ids": self.metadata.iter().flat_map(|m| &m.paths).map(|(id, _)| id)
                .filter(|id| self.selected_ids.contains(*id)).collect::<Vec<_>>(),
            "batch": self.metadata.as_ref().map(|m| m.slice),
            "max_batch": self.metadata.as_ref().map(|m| m.max_slice),
            "camera": {"orthographic":self.orthographic, "lens":self.lens, "observing":self.observation},
            "renderer": {"raytracing":self.settings.pathtrace, "grid":self.settings.show_grid,
                         "axis":self.settings.show_axis, "ssao":self.settings.ssao},
            "ui": {"settings":self.active_tool == Some(Tool::Render), "console":self.active_tool == Some(Tool::Console)},
        })
    }

    fn script_ids(&self, name: &str) -> Vec<String> {
        let Some(meta) = &self.metadata else {
            return Vec::new();
        };
        let is_group = |candidate: &str| {
            candidate
                .strip_prefix(name)
                .is_some_and(|tail| tail.starts_with('/'))
        };
        let exact = meta
            .paths
            .iter()
            .filter(|(id, _)| id == name || is_group(id))
            .map(|(id, _)| id.clone())
            .collect::<Vec<_>>();
        if !exact.is_empty() {
            return exact;
        }
        let script_name = format!("~script/{}", name.replace('~', "~0").replace('/', "~1"));
        let scripted = meta
            .paths
            .iter()
            .filter(|(id, _)| {
                id == &script_name
                    || id
                        .strip_prefix(&script_name)
                        .is_some_and(|tail| tail.starts_with('/'))
            })
            .map(|(id, _)| id.clone())
            .collect::<Vec<_>>();
        if !scripted.is_empty() {
            return scripted;
        }
        meta.paths
            .iter()
            .filter_map(|(id, path)| {
                let full = path.join("/");
                let short = path
                    .get(1..)
                    .filter(|_| id.starts_with("~script/"))
                    .map(|p| p.join("/"));
                (full == name
                    || is_group(&full)
                    || short.is_some_and(|p| p == name || is_group(&p)))
                .then(|| id.clone())
            })
            .collect()
    }

    fn python_command(&mut self, command: &Value, cx: &mut Context<Self>) -> Result<(), String> {
        let action = command["command"]
            .as_str()
            .ok_or("Python host command has no name")?;
        let value = &command["value"];
        let bad = || format!("Invalid value for Python host command {action}");
        let string = |value: &Value| value.as_str().map(str::to_owned).ok_or_else(bad);
        let flag = |value: &Value| value.as_bool().ok_or_else(bad);
        match action {
            "app.listen" => {
                let name = string(&value["name"])?;
                if !matches!(name.as_str(), "viewport.pick" | "scene.loaded") {
                    return Err(format!("Unknown host event: {name}"));
                }
                if flag(&value["enabled"])? {
                    self.script.listeners.insert(name);
                } else {
                    self.script.listeners.remove(&name);
                }
            }
            "app.status" => self.feedback.info(string(value)?, cx),
            "app.settings" | "app.console" => {
                let tool = if action == "app.settings" {
                    Tool::Render
                } else {
                    Tool::Console
                };
                if flag(value)? {
                    self.active_tool = Some(tool);
                } else if self.active_tool == Some(tool) {
                    self.active_tool = None;
                }
            }
            "app.open" => {
                let path = PathBuf::from(string(value)?);
                self.current = None;
                self.load_scene(
                    Load::Open(path),
                    "Opening script-requested scene".into(),
                    cx,
                );
            }
            "app.clear_scene" => {
                self.clear_script_workspace();
                self.current = None;
                self.load_scene(Load::Clear, "Clearing scene".into(), cx);
            }
            "camera.reset" => self.edit_camera(CameraEdit::Reset, cx),
            "camera.fit" => {
                let id = value
                    .as_str()
                    .and_then(|name| self.script_ids(name).into_iter().next());
                self.workers.input(Input::Fit(id));
            }
            "camera.center" => self.workers.input(Input::ScriptCamera {
                center: Some(vector(value).ok_or_else(bad)?),
                yaw: None,
                pitch: None,
                distance: None,
            }),
            "camera.set" if value.is_object() => {
                let angle = |key| number(&value[key]).map(f32::to_radians);
                self.workers.input(Input::ScriptCamera {
                    center: vector(&value["center"]),
                    yaw: angle("yaw"),
                    pitch: angle("pitch"),
                    distance: number(&value["distance"]).filter(|v| *v > 0.),
                });
            }
            "camera.projection" => self.edit_camera(
                CameraEdit::Projection(match value.as_str() {
                    Some("orthographic" | "ortho") => true,
                    Some("perspective") => false,
                    _ => flag(value)?,
                }),
                cx,
            ),
            "camera.lens" => self.edit_camera(CameraEdit::Lens(vector(value).ok_or_else(bad)?), cx),
            "camera.preset" => self.edit_camera(
                CameraEdit::Preset(match value.as_str() {
                    Some("+x" | "+X") => ViewPreset::PositiveX,
                    Some("-x" | "-X") => ViewPreset::NegativeX,
                    Some("+y" | "+Y") => ViewPreset::PositiveY,
                    Some("-y" | "-Y") => ViewPreset::NegativeY,
                    Some("+z" | "+Z") => ViewPreset::PositiveZ,
                    Some("-z" | "-Z") => ViewPreset::NegativeZ,
                    Some("free") => ViewPreset::Free,
                    _ => return Err(bad()),
                }),
                cx,
            ),
            "camera.observe" => {
                self.workers
                    .input(Input::Calibrate(self.loaded, string(value)?));
            }
            "scene.select" => {
                self.select_object(self.script_ids(&string(value)?).into_iter().next());
            }
            "scene.visible" | "scene.props" => {
                let ids = self.script_ids(&string(&value["name"])?);
                let props = if action == "scene.visible" {
                    value
                } else {
                    &value["props"]
                };
                if let Some(visible) = props["visible"].as_bool() {
                    self.edit_visibility(self.loaded, &ids, visible, cx);
                }
                if let Some(size) = number(&props["size"]).filter(|v| *v > 0.) {
                    for id in &ids {
                        self.edit_display(
                            self.loaded,
                            id,
                            batch3d_renderer::ObjectDisplay { size },
                            cx,
                        );
                    }
                }
            }
            "scene.transform" => {
                let ids = self.script_ids(&string(&value["name"])?);
                let transform = vector(&value["transform"]).ok_or_else(bad)?;
                self.workers
                    .input(Input::ScriptTransform(self.loaded, ids, transform));
            }
            "scene.slice" => self.set_slice(
                value
                    .as_i64()
                    .and_then(|i| i32::try_from(i).ok())
                    .ok_or_else(bad)?,
                cx,
            ),
            "renderer.mode" => {
                match value.as_str() {
                    Some("rt" | "raytracing") if cfg!(windows) => self.settings.pathtrace = true,
                    Some("raster") => self.settings.pathtrace = false,
                    Some("color" | "shaded" | "normals" | "textured" | "ao" | "wireframe") => {
                        self.settings.mode = match value.as_str().unwrap() {
                            "color" => RenderMode::Color,
                            "shaded" => RenderMode::Shaded,
                            "normals" => RenderMode::Normals,
                            "textured" => RenderMode::Textured,
                            "ao" => RenderMode::AmbientOcclusion,
                            _ => RenderMode::Wireframe,
                        };
                        self.settings.pathtrace = false;
                    }
                    _ => return Err(bad()),
                }
                self.update_settings(cx);
            }
            "renderer.settings" if value.is_object() => {
                let mut settings = self.settings.clone();
                for (key, value) in value.as_object().unwrap() {
                    match key.as_str() {
                        "grid" => settings.show_grid = flag(value)?,
                        "axis" => settings.show_axis = flag(value)?,
                        "ssao" => settings.ssao = flag(value)?,
                        "flat_shading" => settings.flat_shading = flag(value)?,
                        "double_sided" => settings.force_double_sided = flag(value)?,
                        "denoise" => settings.denoise = flag(value)?,
                        "max_samples" => {
                            settings.max_samples = positive_u32(value)
                                .filter(|v| *v <= crate::lighting::MAX_SAMPLES)
                                .ok_or_else(bad)?
                        }
                        "max_bounces" => {
                            settings.max_bounces = positive_u32(value)
                                .filter(|v| *v <= crate::lighting::MAX_BOUNCES)
                                .ok_or_else(bad)?
                        }
                        "exposure" => settings.exposure = number(value).ok_or_else(bad)?,
                        _ => return Err(format!("Unknown renderer setting: {key}")),
                    }
                }
                self.settings = settings;
                self.update_settings(cx);
            }
            "renderer.lighting" => {
                super::script_lighting::apply(&mut self.settings, value)?;
                self.update_settings(cx);
            }
            _ => return Err(format!("Unknown Python host command: {action}")),
        }
        Ok(())
    }

    fn set_python_panel(&mut self, message: Value, window: &mut Window, cx: &mut Context<Self>) {
        let Some(id) = message["id"].as_str() else {
            return;
        };
        if message["removed"] == true {
            self.script.panels.retain(|panel| panel.id != id);
        } else {
            let panel: Panel = match serde_json::from_value(message) {
                Ok(panel) => panel,
                Err(error) => {
                    self.script_error(format!("Invalid script panel: {error}"), cx);
                    return;
                }
            };
            self.sync_controls(&panel.layout, window, cx);
            if let Some(previous) = self.script.panels.iter_mut().find(|p| p.id == panel.id) {
                *previous = panel;
            } else {
                self.script.panels.push(panel);
                self.active_tool = Some(Tool::Scripts);
            }
        }
        let mut active = HashSet::new();
        for panel in &self.script.panels {
            collect_controls(&panel.layout, &mut active);
        }
        self.script
            .controls
            .retain(|id, _| active.contains(id.as_str()));
    }

    fn sync_controls(&mut self, node: &Node, window: &mut Window, cx: &mut Context<Self>) {
        let id = &node.id;
        match node.kind {
            Kind::Row | Kind::Column => {
                for child in &node.children {
                    self.sync_controls(child, window, cx);
                }
            }
            Kind::Text | Kind::Number => {
                if let Some(Control::Input(input, value, _)) = self.script.controls.get_mut(id) {
                    if *value != node.value {
                        *value = node.value.clone();
                        input.update(cx, |input, cx| {
                            input.set_value(node.input_value(), window, cx)
                        });
                    }
                    return;
                }
                let input = text_state("", window, cx);
                input.update(cx, |input, cx| {
                    input.set_value(node.input_value(), window, cx)
                });
                let input_id = id.clone();
                cx.subscribe_in(
                    &input,
                    window,
                    move |viewer, _, event: &InputEvent, window, cx| {
                        if matches!(event, InputEvent::PressEnter { .. } | InputEvent::Blur) {
                            viewer.commit_python_input(&input_id, 0., window, cx);
                        }
                    },
                )
                .detach();
                if node.kind == Kind::Number {
                    let input_id = id.clone();
                    cx.subscribe_in(
                        &input,
                        window,
                        move |viewer, _, event: &NumberInputEvent, window, cx| {
                            let NumberInputEvent::Step(action) = event;
                            let direction = if *action == StepAction::Increment {
                                1.
                            } else {
                                -1.
                            };
                            viewer.commit_python_input(&input_id, direction, window, cx);
                        },
                    )
                    .detach();
                }
                self.script
                    .controls
                    .insert(id.clone(), Control::Input(input, node.value.clone(), false));
            }
            Kind::Slider => {
                let (min, max, step, value) = node.slider();
                if !min.is_finite()
                    || !max.is_finite()
                    || max <= min
                    || !step.is_finite()
                    || step <= 0.
                {
                    return;
                }
                if let Some(Control::Slider(state, range)) = self.script.controls.get(id)
                    && *range == (min, max, step)
                {
                    let pending = self
                        .script
                        .pending
                        .iter()
                        .any(|job| matches!(job, Job::Widget(widget, _, true) if widget == id));
                    if !pending && state.read(cx).value() != SliderValue::Single(value) {
                        state.update(cx, |slider, cx| slider.set_value(value, window, cx));
                    }
                    return;
                }
                let slider = cx.new(|_| {
                    SliderState::new()
                        .min(min)
                        .max(max)
                        .step(step)
                        .default_value(value)
                });
                let id = id.clone();
                let widget = id.clone();
                cx.subscribe_in(
                    &slider,
                    window,
                    move |viewer, _, event: &SliderEvent, window, cx| {
                        if let SliderEvent::Change(SliderValue::Single(value)) = event {
                            viewer.widget_input(&widget, json!(value), true, window, cx);
                        }
                    },
                )
                .detach();
                self.script
                    .controls
                    .insert(id, Control::Slider(slider, (min, max, step)));
            }
            Kind::Select => {
                let selected = node.value.as_str().map(str::to_owned);
                if let Some(Control::Select(state, options)) = self.script.controls.get_mut(id) {
                    let items_changed = node.options != *options;
                    if items_changed || state.read(cx).selected_value() != selected.as_ref() {
                        state.update(cx, |select, cx| {
                            if items_changed {
                                select.set_items(node.options.clone(), window, cx);
                            }
                            set_select(select, selected.as_ref(), window, cx);
                        });
                        *options = node.options.clone();
                    }
                    return;
                }
                let select = select_state(node.options.clone(), window, cx);
                select.update(cx, |select, cx| {
                    set_select(select, selected.as_ref(), window, cx)
                });
                let widget = id.clone();
                cx.subscribe_in(
                    &select,
                    window,
                    move |viewer,
                          _,
                          SelectEvent::Confirm(value): &SelectEvent<Vec<String>>,
                          window,
                          cx| {
                        if let Some(value) = value {
                            viewer.widget_input(&widget, json!(value), false, window, cx);
                        }
                    },
                )
                .detach();
                self.script
                    .controls
                    .insert(id.clone(), Control::Select(select, node.options.clone()));
            }
            _ => {}
        }
    }

    fn widget_input(
        &mut self,
        id: &str,
        value: Value,
        continuous: bool,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        if self
            .script
            .panels
            .iter_mut()
            .filter_map(|p| node_mut(&mut p.layout, id))
            .find(|node| node.enabled())
            .is_some_and(|node| {
                let changed = node.kind == Kind::Button || node.value != value;
                node.value = value.clone();
                changed
            })
        {
            self.queue_python(Job::Widget(id.to_owned(), value, continuous), window, cx);
        }
    }

    fn commit_python_input(
        &mut self,
        id: &str,
        delta: f64,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        let Some(Control::Input(input, current, invalid)) = self.script.controls.get_mut(id) else {
            return;
        };
        let Some(node) = self
            .script
            .panels
            .iter()
            .find_map(|panel| find_node(&panel.layout, id))
        else {
            return;
        };
        if !node.enabled() {
            return;
        }
        let text = input.read(cx).value();
        let value = if node.kind == Kind::Number {
            node.number(&text, delta)
        } else {
            Some(json!(text.as_ref()))
        };
        let Some(value) = value else {
            *invalid = true;
            cx.notify();
            return;
        };
        *invalid = false;
        *current = value.clone();
        if node.kind == Kind::Number {
            input.update(cx, |input, cx| {
                input.set_value(value.to_string(), window, cx)
            });
        }
        self.widget_input(id, value, false, window, cx);
        cx.notify();
    }

    pub(super) fn script_panel(&self, cx: &mut Context<Self>) -> AnyElement {
        let mut panels = v_flex().gap(Space::MD);
        for panel in &self.script.panels {
            panels = panels.child(
                v_flex()
                    .gap(Space::SM)
                    .border_t_1()
                    .border_color(cx.theme().border)
                    .pt(Space::SM)
                    .child(OssereinText::heading(panel.title.clone()))
                    .child(self.python_node(&panel.layout, cx)),
            );
        }
        v_flex()
            .size_full()
            .gap(Space::SM)
            .when_some(self.script.path.as_deref(), |panel, path| {
                panel.child(OssereinText::caption(super::filename(path)))
            })
            .child(
                h_flex()
                    .flex_wrap()
                    .gap(Space::XS)
                    .child(
                        OssereinButton::new("choose-script", "Open script")
                            .compact()
                            .on_click(cx.listener(|v, _, window, cx| v.choose_script(window, cx))),
                    )
                    .child(
                        OssereinButton::new(
                            "run-script",
                            if self.script.busy {
                                "Running…"
                            } else {
                                "Run script"
                            },
                        )
                        .compact()
                        .primary()
                        .disabled(
                            self.script.path.is_none()
                                || self.script.busy
                                || self.loading
                                || self.local_browsing,
                        )
                        .on_click(cx.listener(|v, _, window, cx| v.run_script(window, cx))),
                    )
                    .child(
                        OssereinButton::new("reset-script-session", "Reset")
                            .compact()
                            .tooltip("Stop Python and clear its panels, objects and variables")
                            .disabled(
                                self.script.session.is_none() && !self.script.has_script_scene,
                            )
                            .on_click(cx.listener(|v, _, window, cx| v.reset_python(window, cx))),
                    ),
            )
            .when_else(
                self.script.panels.is_empty(),
                |panel| {
                    panel.child(empty_hint(if self.script.path.is_none() {
                        "Select or drop a .py file"
                    } else {
                        "No script controls."
                    }))
                },
                |panel| panel.child(panels),
            )
            .id("script-panels")
            .overflow_y_scrollbar()
            .into_any_element()
    }

    fn python_node(&self, node: &Node, cx: &mut Context<Self>) -> AnyElement {
        let id = node.id.clone();
        let disabled = !node.enabled() || self.script.session.is_none();
        if matches!(node.kind, Kind::Row | Kind::Column) {
            let mut layout = if node.kind == Kind::Row {
                h_flex().items_start().flex_wrap()
            } else {
                v_flex()
            };
            for child in &node.children {
                layout = layout.child(self.python_node(child, cx));
            }
            return layout.gap(Space::SM).w_full().into_any_element();
        }
        let label = node.label.clone();
        let titled = |control: AnyElement| {
            v_flex()
                .flex_1()
                .min_w(px(92.))
                .gap(Space::XXS)
                .child(OssereinText::caption(label.clone()))
                .child(control)
                .into_any_element()
        };
        match (node.kind, self.script.controls.get(&node.id)) {
            (Kind::Label, _) => OssereinText::body(label).into_any_element(),
            (Kind::Button, _) => OssereinButton::new(SharedString::from(id.clone()), label)
                .compact()
                .disabled(disabled)
                .on_click(
                    cx.listener(move |v, _, w, cx| v.widget_input(&id, Value::Null, false, w, cx)),
                )
                .into_any_element(),
            (Kind::Check, _) => OssereinCheckbox::new(SharedString::from(id.clone()), label)
                .checked(node.value == true)
                .disabled(disabled)
                .on_change(cx.listener(move |v, checked, w, cx| {
                    v.widget_input(&id, json!(checked), false, w, cx)
                }))
                .into_any_element(),
            (Kind::Slider, Some(Control::Slider(slider, _))) => {
                let value = node.input_value();
                v_flex()
                    .flex_1()
                    .min_w(px(92.))
                    .gap(Space::XXS)
                    .child(
                        h_flex()
                            .justify_between()
                            .gap(Space::XS)
                            .child(OssereinText::caption(label.clone()))
                            .child(OssereinText::caption(value)),
                    )
                    .child(OssereinSlider::new(slider).disabled(disabled).label(label))
                    .into_any_element()
            }
            (Kind::Select, Some(Control::Select(select, _))) => titled(
                OssereinSelect::new(select)
                    .disabled(disabled)
                    .placeholder(label.clone())
                    .into_any_element(),
            ),
            (Kind::Text, Some(Control::Input(input, _, _))) => titled(
                OssereinInput::new(input)
                    .disabled(disabled)
                    .into_any_element(),
            ),
            (Kind::Number, Some(Control::Input(input, _, invalid))) => {
                let field = NumberInput::new(input)
                    .disabled(disabled)
                    .focus_ring(false)
                    .when(!disabled, |field| field.border_color(cx.theme().input))
                    .bg(osserein_core::theme::field_fill(cx))
                    .accessibility_label(label.clone());
                titled(
                    v_flex()
                        .gap(Space::XXS)
                        .child(field)
                        .when(*invalid, |field| {
                            field.child(OssereinText::caption("Enter a finite number"))
                        })
                        .into_any_element(),
                )
            }
            _ => OssereinText::caption(label).into_any_element(),
        }
    }

    pub(super) fn script_console(&self, cx: &mut Context<Self>) -> AnyElement {
        let transcript = self.script.transcript.clone();
        let busy = self.script.busy || self.loading;
        v_flex()
            .size_full()
            .min_h_0()
            .gap(Space::SM)
            .child(
                h_flex()
                    .flex_wrap()
                    .gap(Space::XS)
                    .child(
                        OssereinButton::new("copy-python-log", "Copy output")
                            .compact()
                            .ghost()
                            .disabled(transcript.is_empty())
                            .on_click(cx.listener(|v, _, _, cx| {
                                cx.write_to_clipboard(ClipboardItem::new_string(
                                    v.script.transcript.clone(),
                                ));
                            })),
                    )
                    .child(
                        OssereinButton::new("clear-python-log", "Clear output")
                            .compact()
                            .ghost()
                            .on_click(cx.listener(|v, _, _, cx| {
                                v.script.transcript.clear();
                                cx.notify();
                            })),
                    )
                    .child(
                        OssereinButton::new("reset-python", "Reset session")
                            .compact()
                            .tooltip("Stop Python and clear its panels, objects and variables")
                            .disabled(
                                self.script.session.is_none() && !self.script.has_script_scene,
                            )
                            .on_click(cx.listener(|v, _, w, cx| v.reset_python(w, cx))),
                    ),
            )
            .child(
                div()
                    .id("python-output")
                    .flex_1()
                    .min_h_0()
                    .w_full()
                    .p(Space::SM)
                    .rounded(Radius::SM)
                    .bg(cx.theme().background.opacity(0.55))
                    .when_else(
                        transcript.is_empty(),
                        |output| {
                            output.flex().flex_col().child(empty_hint(
                                "Python variables and script callbacks share this session.",
                            ))
                        },
                        |output| {
                            output
                                .track_scroll(&self.script.scroll)
                                .overflow_y_scroll()
                                .font_family(if cfg!(windows) { "Consolas" } else { "Menlo" })
                                .text_sm()
                                .child(transcript)
                        },
                    ),
            )
            .child(
                h_flex()
                    .gap(Space::XS)
                    .child(OssereinText::caption(if self.script.more {
                        "..."
                    } else {
                        ">>>"
                    }))
                    .child(
                        div()
                            .id("python-input-container")
                            .flex_1()
                            .min_w_0()
                            .on_key_down(cx.listener(|v, e: &KeyDownEvent, w, cx| {
                                if !v.script.more
                                    && matches!(e.keystroke.key.as_str(), "up" | "down")
                                {
                                    v.python_history(e.keystroke.key == "up", w, cx);
                                    cx.stop_propagation();
                                }
                            }))
                            .child(OssereinInput::new(&self.script.input)),
                    )
                    .child(
                        OssereinButton::new(
                            "execute-python",
                            if self.script.busy {
                                "Running…"
                            } else {
                                "Run"
                            },
                        )
                        .compact()
                        .disabled(busy)
                        .on_click(cx.listener(|v, _, w, cx| v.submit_python(w, cx))),
                    ),
            )
            .into_any_element()
    }
}

fn set_select(
    select: &mut SelectState<Vec<String>>,
    selected: Option<&String>,
    window: &mut Window,
    cx: &mut Context<SelectState<Vec<String>>>,
) {
    if let Some(value) = selected {
        select.set_selected_value(value, window, cx);
    } else {
        select.set_selected_index(None, window, cx);
    }
}

fn collect_controls<'a>(node: &'a Node, active: &mut HashSet<&'a str>) {
    if !node.id.is_empty() {
        active.insert(node.id.as_str());
    }
    for child in &node.children {
        collect_controls(child, active);
    }
}

fn find_node<'a>(node: &'a Node, id: &str) -> Option<&'a Node> {
    if node.id == id {
        Some(node)
    } else {
        node.children.iter().find_map(|child| find_node(child, id))
    }
}

fn node_mut<'a>(node: &'a mut Node, id: &str) -> Option<&'a mut Node> {
    if node.id == id {
        Some(node)
    } else {
        node.children
            .iter_mut()
            .find_map(|child| node_mut(child, id))
    }
}

fn number(value: &Value) -> Option<f32> {
    value.as_f64().map(|v| v as f32).filter(|v| v.is_finite())
}

fn positive_u32(value: &Value) -> Option<u32> {
    u32::try_from(value.as_u64()?).ok().filter(|v| *v > 0)
}

fn vector<const N: usize>(value: &Value) -> Option<[f32; N]> {
    let values = value.as_array()?;
    if values.len() != N {
        return None;
    }
    let mut vector = [0.; N];
    for (out, value) in vector.iter_mut().zip(values) {
        *out = number(value)?;
    }
    Some(vector)
}
