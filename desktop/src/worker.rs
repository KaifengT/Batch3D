use crate::batch_slice::{SliceCandidate, SlicePlan};
use crate::material::{MaterialEdit, MaterialPatch};
use crate::scene::{Calibration, Inspection, Load, Scene, Service, rt_override};
use crate::view_preferences::{CameraControl, CameraEdit, CameraPreferences};
use async_channel::Sender as Events;
use batch3d_renderer::{
    Camera, DepthImage, Interrupt, Kind, Object, ObjectDisplay, Renderer, Settings, ViewPreset,
};
use serde_json::Value;
use std::collections::{HashMap, HashSet};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, mpsc};
use std::time::{Duration, Instant};

#[cfg(all(test, any(windows, target_os = "macos")))]
#[path = "worker_tests.rs"]
mod tests;

pub struct Metadata {
    pub new_file: bool,
    pub script_update: bool,
    pub source: Option<PathBuf>,
    pub meshes: HashSet<String>,
    pub displays: HashMap<String, (Kind, ObjectDisplay)>,
    pub hidden: HashSet<String>,
    pub materials: HashMap<String, MaterialEdit>,
    pub paths: Vec<(String, Vec<String>)>,
    pub cameras: Vec<Calibration>,
    pub slice: i32,
    pub max_slice: i32,
    pub slice_candidates: Vec<SliceCandidate>,
    pub slice_plan: Option<SlicePlan>,
    pub warnings: Vec<String>,
}

pub enum Event {
    Loaded(u64, Metadata),
    LoadError(u64, String),
    Error(String),
    CameraState {
        orthographic: bool,
        preset: ViewPreset,
        control: CameraControl,
        lens: [f32; 3],
        observation: Option<String>,
    },
    Frame {
        generation: u64,
        width: u32,
        height: u32,
        crop: Option<[u32; 4]>,
        bgra: Vec<u8>,
        samples: u32,
        rt_target: Option<u32>,
        reason: Option<String>,
    },
    Pick(u64, u64, SelectionMode, Option<String>),
    MaterialApplied(u64, Vec<(String, MaterialEdit)>),
    Surface(u64, u64, Option<[f32; 3]>),
    ContextMenu(u64, u64, Option<ViewportHit>),
}

pub struct ViewportHit {
    pub camera: Option<String>,
    pub surface: Option<[f32; 3]>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum SelectionMode {
    Replace,
    Add,
    Remove,
}

pub enum Input {
    Resize(u32, u32),
    RefreshInterval(Option<Duration>),
    Scene(u64, Scene, bool, Option<SceneCommit>),
    Settings(Settings),
    AutoSnapCamera(bool),
    AutoFitScene(bool),
    LightPreview(Option<batch3d_renderer::LightGuideDraft>),
    Orbit(f32, f32),
    Arcball([f32; 2], [f32; 2]),
    Pan(f32, f32),
    Pan2D([f32; 2]),
    Zoom2D {
        steps: f32,
        cursor: [f32; 2],
    },
    Zoom(f32),
    CameraEdit(CameraEdit),
    SurfaceAt(u64, u64, [u32; 2], [u32; 2]),
    ContextMenuAt(u64, u64, [u32; 2], [u32; 2]),
    CenterOn(u64, [f32; 3]),
    FocusObjects {
        generation: u64,
        ids: HashSet<String>,
        fit_distance: bool,
    },
    ScriptCamera {
        center: Option<[f32; 3]>,
        yaw: Option<f32>,
        pitch: Option<f32>,
        distance: Option<f32>,
    },
    ScriptTransform(u64, Vec<String>, [f32; 16]),
    Fit(Option<String>),
    Calibrate(u64, String),
    Visible(u64, Vec<String>, bool),
    Material(u64, Vec<String>, MaterialPatch),
    Display(u64, String, ObjectDisplay),
    Size(u64, Vec<String>, f32),
    Selection(u64, HashSet<String>),
    Pick(u64, u64, SelectionMode, u32, u32),
    CaptureDepth(u64, [u32; 2], Events<Result<DepthImage, String>>),
    Presented,
}

pub struct SceneCommit {
    source: Option<PathBuf>,
    layer_generation: Arc<AtomicU64>,
    script_update: bool,
    accepted: mpsc::Sender<()>,
}

enum DataRequest {
    Load(Load, Arc<AtomicU64>),
    Inspect {
        path: Vec<usize>,
        page: usize,
        reply: Events<Result<Inspection, String>>,
    },
}

pub struct Workers {
    pub gpu: mpsc::Sender<Input>,
    load: mpsc::Sender<(u64, DataRequest)>,
    pub generation: Arc<AtomicU64>,
    file_generation: Arc<AtomicU64>,
    script_generation: Arc<AtomicU64>,
    pub interrupt: Interrupt,
}

impl Workers {
    pub fn start(events: Events<Event>, camera: CameraPreferences, settings: Settings) -> Self {
        let (gpu, inputs) = mpsc::channel();
        let (load, requests) = mpsc::channel::<(u64, DataRequest)>();
        let generation = Arc::new(AtomicU64::new(0));
        let current = generation.clone();
        let render_events = events.clone();
        let interrupt = Interrupt::default();
        let render_interrupt = interrupt.clone();
        std::thread::spawn(move || {
            if let Err(e) = render_loop(
                inputs,
                &render_events,
                current,
                render_interrupt,
                camera,
                settings,
            ) {
                let _ = render_events.send_blocking(Event::Error(format!("OpenGL: {e}")));
            }
        });
        let target = gpu.clone();
        let current = generation.clone();
        std::thread::spawn(move || {
            let mut parser: Option<Service> = None;
            let mut source = None;
            for (ticket, request) in requests {
                if parser.as_mut().is_some_and(Service::exited) {
                    parser = None;
                }
                let (op, layer_generation) = match request {
                    DataRequest::Load(op, generation) => {
                        if generation.load(Ordering::Acquire) != ticket {
                            continue;
                        }
                        (op, generation)
                    }
                    DataRequest::Inspect { path, page, reply } => {
                        if current.load(Ordering::Acquire) != ticket {
                            continue;
                        }
                        let result = parser
                            .as_mut()
                            .ok_or_else(|| "Open a file before inspecting its contents".to_owned())
                            .and_then(|service| service.inspect(&path, page));
                        let _ = reply.send_blocking(result);
                        continue;
                    }
                };
                let new_file = match &op {
                    Load::Open(_) | Load::Clear => true,
                    Load::Merge(_) => source.is_none(),
                    Load::Slice(_) | Load::SlicePlan(_) | Load::Script(_) => false,
                };
                let script_update = matches!(op, Load::Script(_));
                let next_source = match &op {
                    Load::Open(path) => Some(path.clone()),
                    Load::Merge(paths) => paths.last().cloned().or_else(|| source.clone()),
                    Load::Slice(_) | Load::SlicePlan(_) | Load::Script(_) => source.clone(),
                    Load::Clear => None,
                };
                let result = (|| {
                    if parser.is_none() {
                        parser = Some(Service::start()?);
                    }
                    parser
                        .as_mut()
                        .unwrap()
                        .prepare_load(op, || layer_generation.load(Ordering::Acquire) == ticket)
                })();
                let committed = match result {
                    Ok(Some(scene)) => {
                        let (accepted, rendered) = mpsc::channel();
                        let commit = SceneCommit {
                            source: next_source.clone(),
                            layer_generation,
                            script_update,
                            accepted,
                        };
                        if target
                            .send(Input::Scene(ticket, scene, new_file, Some(commit)))
                            .is_err()
                        {
                            let _ = events.send_blocking(Event::LoadError(
                                ticket,
                                "OpenGL renderer is unavailable".into(),
                            ));
                        }
                        rendered.recv().is_ok()
                    }
                    Ok(None) => false,
                    Err(e) => {
                        let _ = events.send_blocking(Event::LoadError(ticket, e));
                        continue;
                    }
                };
                if committed {
                    source = next_source;
                }
                if let Err(e) = parser.as_mut().unwrap().settle_load(committed) {
                    let _ = events.send_blocking(Event::Error(e));
                }
            }
        });
        Self {
            gpu,
            load,
            generation,
            file_generation: Arc::new(AtomicU64::new(0)),
            script_generation: Arc::new(AtomicU64::new(0)),
            interrupt,
        }
    }
    pub fn load(&self, op: Load) {
        let ticket = self.generation.fetch_add(1, Ordering::AcqRel) + 1;
        // Independent snapshots and file loads must both commit in request order.
        // Only newer requests for the same layer supersede in-flight work.
        let layer = match op {
            Load::Script(_) => self.script_generation.clone(),
            Load::Clear => {
                self.script_generation.store(ticket, Ordering::Release);
                self.file_generation.store(ticket, Ordering::Release);
                // Global clear affects both layers, even if another open follows it.
                Arc::new(AtomicU64::new(ticket))
            }
            _ => self.file_generation.clone(),
        };
        layer.store(ticket, Ordering::Release);
        self.interrupt.cancel();
        let _ = self.load.send((ticket, DataRequest::Load(op, layer)));
    }

    pub fn inspector(&self) -> InspectorClient {
        InspectorClient {
            load: self.load.clone(),
            ticket: self.generation.load(Ordering::Acquire),
        }
    }
    pub fn input(&self, event: Input) {
        if matches!(
            event,
            Input::Orbit(..)
                | Input::Arcball(..)
                | Input::Pan(..)
                | Input::Pan2D(..)
                | Input::Zoom2D { .. }
                | Input::Zoom(..)
                | Input::CameraEdit(..)
                | Input::CenterOn(..)
                | Input::FocusObjects { .. }
                | Input::ScriptCamera { .. }
                | Input::ScriptTransform(..)
                | Input::SurfaceAt(..)
                | Input::ContextMenuAt(..)
                | Input::CaptureDepth(..)
                | Input::Settings(..)
                | Input::Fit(..)
                | Input::Calibrate(..)
                | Input::Material(..)
        ) {
            self.interrupt.cancel();
        }
        let _ = self.gpu.send(event);
    }
}

impl Drop for Workers {
    fn drop(&mut self) {
        self.interrupt.cancel();
    }
}

pub struct InspectorClient {
    load: mpsc::Sender<(u64, DataRequest)>,
    ticket: u64,
}

impl InspectorClient {
    pub fn inspect(
        &self,
        path: Vec<usize>,
        page: usize,
    ) -> async_channel::Receiver<Result<Inspection, String>> {
        let (reply, result) = async_channel::bounded(1);
        let _ = self
            .load
            .send((self.ticket, DataRequest::Inspect { path, page, reply }));
        result
    }
}

fn merged_material(source: Option<&Value>, edit: &MaterialEdit) -> Result<Value, String> {
    let mut fields = source
        .and_then(Value::as_object)
        .cloned()
        .unwrap_or_default();
    let user = serde_json::to_value(edit).map_err(|e| e.to_string())?;
    if let Value::Object(values) = user {
        fields.extend(values.into_iter().filter(|(_, v)| !v.is_null()));
    }
    Ok(Value::Object(fields))
}

// Store only explicit edits, so each file still supplies its own untouched values and textures.
#[derive(Default)]
struct ObjectOverrides {
    visible: Option<bool>,
    point_size: Option<f32>,
    line_width: Option<f32>,
    material: Option<MaterialEdit>,
}

impl ObjectOverrides {
    fn apply(&self, obj: &mut Object, source_rt: Option<&Value>) -> Result<(), String> {
        if let Some(visible) = self.visible {
            obj.visible = visible;
        }
        match obj.kind {
            Kind::Points => obj.size = self.point_size.unwrap_or(obj.size),
            Kind::Lines => obj.size = self.line_width.unwrap_or(obj.size),
            Kind::Mesh => {
                if let Some(edit) = &self.material {
                    let merged = merged_material(source_rt, edit)?;
                    obj.rt_material = rt_override(&obj.material, &merged)?;
                    obj.rt_color_override = merged.get("base_color").is_some();
                }
            }
        }
        Ok(())
    }
}

const DEFAULT_FRAME_INTERVAL: Duration = Duration::from_nanos(1_000_000_000 / 60);

enum CameraTransition {
    Animated {
        from: Camera,
        start: Instant,
    },
    Drag {
        displayed: Camera,
        sampled_at: Option<Instant>,
    },
}

#[derive(Default)]
struct CameraMotion {
    target: Camera,
    transition: Option<CameraTransition>,
}

impl CameraMotion {
    fn observe(&mut self, calibration: &Calibration, size: [u32; 2], animate: bool) -> bool {
        let mut to = self.target.clone();
        if !to.observe_calibration(
            calibration.intrinsic,
            calibration.extrinsic,
            calibration.image_size(),
        ) {
            return false;
        }
        if animate {
            self.change(size, |camera| *camera = to);
        } else {
            self.target = to;
            self.transition = None;
        }
        true
    }

    fn sample(&mut self, now: Instant, size: [u32; 2], frame_interval: Duration) -> Camera {
        let (pose, done) = match &mut self.transition {
            Some(CameraTransition::Animated { from, start }) => {
                from.animated_towards(&self.target, now - *start, size)
            }
            Some(CameraTransition::Drag {
                displayed,
                sampled_at,
            }) => {
                let elapsed = sampled_at
                    .replace(now)
                    .map_or(frame_interval, |last| now - last);
                let (pose, done) = displayed.track_drag(&self.target, elapsed, size);
                *displayed = pose.clone();
                (pose, done)
            }
            None => return self.target.clone(),
        };
        if done {
            self.transition = None;
        }
        pose
    }

    fn change(&mut self, size: [u32; 2], update: impl FnOnce(&mut Camera)) {
        let mut target = self.target.clone();
        update(&mut target);
        if target != self.target {
            let now = Instant::now();
            // Take over from the last tracked frame when manual motion is interrupted.
            let from = match &self.transition {
                Some(CameraTransition::Drag { displayed, .. }) => displayed.clone(),
                _ => self.sample(now, size, DEFAULT_FRAME_INTERVAL),
            };
            self.transition =
                (from != target).then_some(CameraTransition::Animated { from, start: now });
            self.target = target;
        }
    }

    fn drag(&mut self, update: impl Fn(&mut Camera)) {
        let previous = self.target.clone();
        update(&mut self.target);
        if previous == self.target {
            return;
        }
        match &mut self.transition {
            // Keep the preset/projection animation on its original timeline.
            Some(CameraTransition::Animated { from, .. }) => {
                // A drag can start immediately after unlocking an axis view.
                from.preset = self.target.preset;
                update(from);
            }
            Some(CameraTransition::Drag { .. }) => {}
            None => {
                self.transition = Some(CameraTransition::Drag {
                    displayed: previous,
                    sampled_at: None,
                })
            }
        }
    }
}

fn render_loop(
    rx: mpsc::Receiver<Input>,
    events: &Events<Event>,
    latest: Arc<AtomicU64>,
    interrupt: Interrupt,
    mut preferences: CameraPreferences,
    mut settings: Settings,
) -> Result<(), String> {
    let mut renderer = Renderer::with_interrupt(interrupt)?;
    let mut camera = CameraMotion {
        target: preferences.camera(),
        transition: None,
    };
    let mut control = preferences.control;
    let mut auto_snap_camera = true;
    let mut auto_fit_scene = true;
    let mut calibrations = Vec::<Calibration>::new();
    let mut observation: Option<String> = None;
    let mut dimensions = (0u32, 0u32);
    let mut generation = 0;
    let mut dirty = true;
    let mut in_flight = false;
    let mut sampling = false;
    let mut frame_interval = DEFAULT_FRAME_INTERVAL;
    let mut next_frame = Instant::now();
    let mut source_rt = HashMap::<String, Value>::new();
    let mut overrides = HashMap::<String, ObjectOverrides>::new();
    let mut transforms = HashMap::<String, [f32; 16]>::new();
    loop {
        let needs_frame = dirty || camera.transition.is_some() || sampling;
        let first = if !in_flight && needs_frame && dimensions.0 != 0 && dimensions.1 != 0 {
            match rx.recv_timeout(next_frame.saturating_duration_since(Instant::now())) {
                Ok(cmd) => Some(cmd),
                Err(mpsc::RecvTimeoutError::Timeout) => None,
                Err(_) => break,
            }
        } else {
            match rx.recv() {
                Ok(cmd) => Some(cmd),
                Err(_) => break,
            }
        };
        let previous_controls = (
            camera.target.orthographic,
            camera.target.preset,
            control,
            camera.target.lens(),
            observation.clone(),
        );
        for cmd in first.into_iter().chain(rx.try_iter()) {
            let size = [dimensions.0.max(1), dimensions.1.max(1)];
            match cmd {
                Input::Scene(ticket, mut scene, new_file, commit) => {
                    let script_update = commit.as_ref().is_some_and(|c| c.script_update);
                    let accepted_generation =
                        commit.as_ref().map_or(&latest, |c| &c.layer_generation);
                    if ticket != accepted_generation.load(Ordering::Acquire) {
                        continue;
                    }
                    let first_script_geometry = commit
                        .as_ref()
                        .is_some_and(|c| c.script_update && c.source.is_none())
                        && renderer.objects().is_empty()
                        && !scene.objects.is_empty();
                    for obj in &mut scene.objects {
                        if let Some(saved) = overrides.get(&obj.id) {
                            saved.apply(obj, scene.source_rt.get(&obj.id))?;
                        }
                        if new_file && !obj.id.starts_with("~script/") {
                            continue;
                        }
                        if let Some(transform) = transforms.get(&obj.id) {
                            obj.transform = *transform;
                        }
                    }
                    if let Err(e) = renderer.set_objects_owned(scene.objects) {
                        let _ = events.send_blocking(Event::LoadError(ticket, e));
                        continue;
                    }
                    if new_file || script_update {
                        let script_ids: HashSet<_> = scene
                            .paths
                            .iter()
                            .filter_map(|(id, _)| id.starts_with("~script/").then_some(id.as_str()))
                            .collect();
                        let preserve = |id: &str| {
                            if id.starts_with("~script/") {
                                script_ids.contains(id)
                            } else {
                                !new_file
                            }
                        };
                        transforms.retain(|id, _| preserve(id));
                        renderer.retain_selection(preserve);
                    }
                    generation = ticket;
                    if (new_file && auto_fit_scene) || first_script_geometry {
                        if observation.is_some() {
                            camera.target = preferences.camera();
                            control = preferences.control;
                        }
                        camera.target.fit(renderer.objects());
                        camera.transition = None;
                    }
                    // Automatic framing and snapping are independent. Preserve
                    // canvas position across updates of the same scene.
                    let new_scene = new_file || first_script_geometry;
                    let selected = if new_scene {
                        if auto_snap_camera {
                            scene.cameras.first()
                        } else {
                            None
                        }
                    } else {
                        scene
                            .cameras
                            .iter()
                            .find(|c| Some(&c.id) == observation.as_ref())
                    };
                    let observing = selected.is_some_and(|c| {
                        if !new_scene && calibrations.iter().any(|previous| previous.same_view(c)) {
                            true
                        } else if camera.observe(c, size, false) {
                            observation = Some(c.id.clone());
                            control = CameraControl::Arcball;
                            true
                        } else {
                            false
                        }
                    });
                    if !observing && observation.take().is_some() {
                        camera.target.exit_observation();
                        camera.transition = None;
                    }
                    source_rt = scene.source_rt;
                    let meshes = source_rt.keys().cloned().collect();
                    let materials = source_rt
                        .keys()
                        .filter_map(|id| {
                            let edit = overrides.get(id)?.material.as_ref()?;
                            Some((id.clone(), edit.clone()))
                        })
                        .collect();
                    let hidden = renderer
                        .objects()
                        .iter()
                        .filter(|obj| !obj.visible)
                        .map(|obj| obj.id.clone())
                        .collect();
                    let displays = renderer
                        .objects()
                        .iter()
                        .filter(|obj| obj.kind != Kind::Mesh)
                        .map(|obj| (obj.id.clone(), (obj.kind, obj.display())))
                        .collect();
                    calibrations = scene.cameras;
                    let _ = events.send_blocking(Event::Loaded(
                        ticket,
                        Metadata {
                            new_file,
                            script_update,
                            source: commit.as_ref().and_then(|c| c.source.clone()),
                            meshes,
                            displays,
                            hidden,
                            materials,
                            paths: scene.paths,
                            cameras: calibrations.clone(),
                            slice: scene.slice,
                            max_slice: scene.max_slice,
                            slice_candidates: scene.slice_candidates,
                            slice_plan: scene.slice_plan,
                            warnings: scene.warnings,
                        },
                    ));
                    if let Some(commit) = commit {
                        let _ = commit.accepted.send(());
                    }
                }
                Input::Resize(w, h) => {
                    dimensions = (w, h);
                }
                Input::RefreshInterval(interval) => {
                    frame_interval = interval
                        .filter(|d| !d.is_zero())
                        .unwrap_or(DEFAULT_FRAME_INTERVAL);
                    next_frame = Instant::now();
                    continue;
                }
                Input::Settings(s) => settings = s,
                Input::AutoSnapCamera(enabled) => {
                    auto_snap_camera = enabled;
                    continue;
                }
                Input::AutoFitScene(enabled) => {
                    auto_fit_scene = enabled;
                    continue;
                }
                Input::LightPreview(draft) => renderer.set_light_guide_draft(draft),
                Input::Material(ticket, ids, patch) => {
                    if generation != ticket {
                        continue;
                    }
                    let mut applied = Vec::with_capacity(ids.len());
                    for id in ids {
                        let Some(obj) = renderer.object(&id).filter(|o| o.kind == Kind::Mesh)
                        else {
                            continue;
                        };
                        let saved = overrides.entry(id.clone()).or_default();
                        let mut edit = saved.material.clone().unwrap_or_default();
                        patch.apply_to(&mut edit);
                        let merged = merged_material(source_rt.get(&id), &edit)?;
                        let material = rt_override(&obj.material, &merged)?;
                        renderer.set_rt_material(&id, material, merged.get("base_color").is_some());
                        saved.material = (edit != MaterialEdit::default()).then(|| edit.clone());
                        applied.push((id, edit));
                    }
                    let _ = events.send_blocking(Event::MaterialApplied(ticket, applied));
                }
                Input::Presented => {
                    in_flight = false;
                    continue;
                }
                Input::Fit(id) => {
                    let item = renderer
                        .objects()
                        .iter()
                        .find(|o| Some(&o.id) == id.as_ref());
                    let objects = item.map(std::slice::from_ref).unwrap_or(renderer.objects());
                    camera.change(size, |c| {
                        c.exit_observation();
                        c.fit(objects);
                    });
                }
                Input::Calibrate(ticket, id) => {
                    if ticket == generation
                        && let Some(c) = calibrations.iter().find(|c| c.id == id)
                        && camera.observe(c, size, true)
                    {
                        observation = Some(id);
                        control = CameraControl::Arcball;
                    }
                }
                Input::CameraEdit(edit) => {
                    preferences.edit(edit);
                    camera.change(size, |c| edit.apply(c, &mut control));
                }
                Input::SurfaceAt(ticket, request, [x, y], frame_size) => {
                    let point = (ticket == generation && renderer.frame_size() == Some(frame_size))
                        .then(|| renderer.surface_point(x, y))
                        .flatten();
                    let _ = events.send_blocking(Event::Surface(ticket, request, point));
                    continue;
                }
                Input::ContextMenuAt(ticket, request, [x, y], frame_size) => {
                    let hit = (ticket == generation
                        && size == frame_size
                        && renderer.frame_size() == Some(frame_size))
                    .then(|| {
                        let camera = if calibrations.is_empty() {
                            None
                        } else {
                            renderer.pick(x, y).and_then(|id| {
                                calibrations
                                    .iter()
                                    .find(|c| {
                                        c.id == id
                                            || c.background_id.as_deref() == Some(id.as_str())
                                    })
                                    .map(|c| c.id.clone())
                            })
                        };
                        ViewportHit {
                            camera,
                            surface: renderer.surface_point(x, y),
                        }
                    })
                    .filter(|hit| hit.camera.is_some() || hit.surface.is_some());
                    let _ = events.send_blocking(Event::ContextMenu(ticket, request, hit));
                    continue;
                }
                Input::CenterOn(ticket, point) if ticket == generation => {
                    camera.change(size, |c| c.center_on(point));
                }
                Input::CenterOn(..) => continue,
                Input::FocusObjects {
                    generation: ticket,
                    ids,
                    fit_distance,
                } => {
                    if ticket != generation {
                        continue;
                    }
                    let objects = renderer
                        .objects()
                        .iter()
                        .filter(|obj| ids.contains(&obj.id));
                    camera.change(size, |c| c.focus_objects(objects, fit_distance));
                }
                Input::ScriptCamera {
                    center,
                    yaw,
                    pitch,
                    distance,
                } => {
                    camera.change(size, |c| c.set_pose(center, yaw, pitch, distance));
                }
                Input::ScriptTransform(ticket, ids, transform) if generation == ticket => {
                    for id in ids {
                        renderer.set_object_transform(&id, transform);
                        transforms.insert(id, transform);
                    }
                }
                Input::ScriptTransform(..) => continue,
                Input::Zoom(delta) => camera.drag(|c| c.zoom(delta)),
                Input::Orbit(x, y) => camera.drag(|c| c.orbit(x, y)),
                Input::Arcball(start, end) => camera.drag(|c| c.arcball(start, end, size)),
                Input::Pan(x, y) => {
                    if camera.target.canvas_2d() {
                        camera.change(size, Camera::exit_observation);
                    }
                    camera.drag(|c| c.pan(x, y, size[1] as f32));
                }
                Input::Pan2D(delta) => camera.target.pan_2d(delta, size),
                Input::Zoom2D { steps, cursor } => camera.target.zoom_2d(steps, cursor, size),
                Input::Selection(ticket, selection) if ticket == generation => {
                    if !renderer.set_selected_objects(selection) {
                        continue;
                    }
                }
                Input::Selection(..) => continue,
                Input::Pick(ticket, revision, mode, x, y) => {
                    if ticket == generation {
                        let _ = events.send_blocking(Event::Pick(
                            ticket,
                            revision,
                            mode,
                            renderer.pick(x, y),
                        ));
                    }
                    continue;
                }
                Input::Display(ticket, id, display) if ticket == generation => {
                    let Some(obj) = renderer.object(&id) else {
                        continue;
                    };
                    if obj.size != display.size && display.size.is_finite() && display.size > 0. {
                        let saved = overrides.entry(id.clone()).or_default();
                        match obj.kind {
                            Kind::Points => saved.point_size = Some(display.size),
                            Kind::Lines => saved.line_width = Some(display.size),
                            Kind::Mesh => {}
                        }
                    }
                    renderer.set_object_display(&id, display);
                }
                Input::Display(..) => continue,
                Input::Size(ticket, ids, size) => {
                    if ticket != generation || !size.is_finite() || size <= 0. {
                        continue;
                    }
                    for id in ids {
                        let Some(obj) = renderer.object(&id) else {
                            continue;
                        };
                        match obj.kind {
                            Kind::Points => {
                                overrides.entry(id.clone()).or_default().point_size = Some(size)
                            }
                            Kind::Lines => {
                                overrides.entry(id.clone()).or_default().line_width = Some(size)
                            }
                            Kind::Mesh => continue,
                        }
                        renderer.set_object_display(&id, ObjectDisplay { size });
                    }
                }
                Input::CaptureDepth(ticket, frame_size, response) => {
                    let result =
                        if ticket == generation && renderer.frame_size() == Some(frame_size) {
                            renderer.capture_depth()
                        } else {
                            Err("The viewport changed before depth capture".into())
                        };
                    let _ = response.send_blocking(result);
                    continue;
                }
                Input::Visible(ticket, ids, visible) if ticket == generation => {
                    for id in ids {
                        renderer.set_visible(&id, visible);
                        overrides.entry(id).or_default().visible = Some(visible);
                    }
                }
                Input::Visible(..) => continue,
            }
            dirty = true;
        }
        if !camera.target.canvas_2d() {
            observation = None;
        }
        let controls = (
            camera.target.orthographic,
            camera.target.preset,
            control,
            camera.target.lens(),
            observation.clone(),
        );
        if controls != previous_controls {
            let (orthographic, preset, control, lens, observation) = controls;
            if events
                .send_blocking(Event::CameraState {
                    orthographic,
                    preset,
                    control,
                    lens,
                    observation,
                })
                .is_err()
            {
                break;
            }
        }
        let (width, height) = dimensions;
        let now = Instant::now();
        let needs_frame = dirty || camera.transition.is_some() || sampling;
        if !needs_frame || in_flight || width == 0 || height == 0 || now < next_frame {
            continue;
        }
        dirty = false;
        // Input only updates the target. Render once at the deadline with all
        // deltas in order, even when the mouse reports faster than the display.
        next_frame += frame_interval;
        if next_frame <= now {
            next_frame = now + frame_interval;
        }
        let frame_camera = camera.sample(now, [width, height], frame_interval);
        // Keep the scene separate from its backdrop. The viewer places it on
        // native glass and the export path applies the configured RGBA color.
        settings.background[3] = 0.;
        match renderer.draw(&frame_camera, &settings, width, height) {
            Ok(bgra) => {
                let status = renderer.status();
                sampling = settings.pathtrace
                    && status.reason.is_none()
                    && status.samples < settings.max_samples;
                let frame = Event::Frame {
                    generation,
                    width,
                    height,
                    crop: frame_camera.observation_crop([width, height]),
                    bgra,
                    samples: status.samples,
                    rt_target: settings.pathtrace.then_some(settings.max_samples),
                    reason: status.reason.clone(),
                };
                if events.send_blocking(frame).is_err() {
                    break;
                }
                in_flight = true;
            }
            Err(e) => {
                sampling = false;
                camera.transition = None;
                if events.send_blocking(Event::Error(e)).is_err() {
                    break;
                }
            }
        }
    }
    Ok(())
}
