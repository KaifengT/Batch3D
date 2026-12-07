use crate::appearance::{self, AppearancePreferences};
use crate::batch_slice::{SliceCandidate, SliceEdit, SliceEditor, SlicePlan};
use crate::browser::{self, FileEntry, Sources};
use crate::empty_state::empty_hint;
use crate::file_table::{self, FileSort};
use crate::material::MaterialPatch;
use crate::preferences::Preferences;
use crate::remote::RemoteBrowser;
use crate::scene::Load;
use crate::view_preferences::{CameraControl, CameraEdit};
use crate::worker::{Event, Input, Metadata, SelectionMode, ViewportHit, Workers};
use batch3d_renderer::{ObjectDisplay, Settings, ViewPreset};
use gpui_kit::component::button::{Button, ButtonVariants};
use gpui_kit::component::input::{InputEvent, InputState};
use gpui_kit::component::scroll::ScrollableElement as _;
use gpui_kit::component::{ActiveTheme as _, Icon, IconName, Selectable as _, h_flex, v_flex};
use gpui_kit::prelude::*;
use gpui_kit::*;
use image::{Frame, RgbaImage};
use osserein_components::{OssereinButton, OssereinText, text_state};
use osserein_core::{Layout, Radius, Space};
use osserein_platform::OssereinTitleBar;
use std::cell::Cell;
use std::collections::{BTreeMap, HashSet};
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::sync::{Arc, atomic::Ordering};

mod appearance_settings;
mod arrows;
mod camera;
mod elements;
mod feedback;
pub(crate) mod file_menu;
mod floating;
mod glass;
mod materials;
mod render_settings;
mod rt_progress;
mod script_lighting;
mod scripts;
mod shortcuts;
mod sidebar;
mod slice_editor;
use scripts::ScriptWorkbench;

fn filename(path: &Path) -> String {
    path.file_name()
        .unwrap_or(path.as_os_str())
        .to_string_lossy()
        .into_owned()
}

fn list_row(
    id: impl Into<ElementId>,
    label: String,
    icon: gpui_kit::assets::IconName,
    selected: bool,
    cx: &App,
) -> Button {
    Button::new(id)
        .ghost()
        .selected(selected)
        .when(selected, |button| {
            button
                .bg(cx.theme().transparent)
                .text_color(cx.theme().link)
        })
        .accessibility_label(label.clone())
        .rounded(Radius::SM)
        .w_full()
        .h(Layout::NAV_ROW_HEIGHT)
        .child(
            h_flex()
                .w_full()
                .min_w_0()
                .gap(Space::SM)
                .child(Icon::new(icon).size(px(14.)))
                .child(div().min_w_0().truncate().child(label)),
        )
}

fn wheel_steps(delta: ScrollDelta) -> f32 {
    #[cfg(windows)]
    if let ScrollDelta::Lines(lines) = delta {
        // GPUI multiplies WM_MOUSEWHEEL detents by the user's lines-per-notch
        // setting. Camera dolly uses the physical detents, as in Qt angleDelta.
        #[link(name = "user32")]
        unsafe extern "system" {
            fn SystemParametersInfoW(action: u32, param: u32, value: *mut u32, flags: u32) -> i32;
        }
        const SPI_GETWHEELSCROLLLINES: u32 = 0x0068;
        let mut count = 3;
        unsafe { SystemParametersInfoW(SPI_GETWHEELSCROLLLINES, 0, &mut count, 0) };
        return lines.y / count.max(1) as f32;
    }
    f32::from(delta.pixel_delta(Space::XXL).y) / f32::from(Space::XXL)
}

struct ViewportDrag {
    origin: Point<Pixels>,
    previous: Point<Pixels>,
    exceeded_click_distance: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Tool {
    Files,
    FileDetails,
    Elements,
    Materials,
    BatchSlicer,
    Camera,
    Render,
    Console,
    Scripts,
    Settings,
}

impl Tool {
    fn title(self) -> &'static str {
        match self {
            Self::Files => "Files",
            Self::FileDetails => "File details",
            Self::Elements => "Objects",
            Self::Materials => "RT materials",
            Self::BatchSlicer => "Batch slicer",
            Self::Camera => "Camera settings",
            Self::Render => "Render settings",
            Self::Console => "Python console",
            Self::Scripts => "Scripts",
            Self::Settings => "Settings",
        }
    }
}

fn exceeds_click_distance(from: Point<Pixels>, to: Point<Pixels>) -> bool {
    let delta = to - from;
    f32::from(delta.x).abs() + f32::from(delta.y).abs() > 3.
}

pub struct Viewer {
    workers: Workers,
    focus: FocusHandle,
    files: Vec<FileEntry>,
    sources: Option<Sources>,
    local_recursive: bool,
    local_browsing: bool,
    file_filter: Entity<InputState>,
    file_sort: FileSort,
    remote: Entity<RemoteBrowser>,
    remote_tab: bool,
    remote_paths: HashSet<PathBuf>,
    current: Option<usize>,
    displayed_path: Option<PathBuf>,
    inspector: Option<Entity<crate::inspector::FileInspector>>,
    branches: Vec<(Vec<String>, Vec<String>, bool)>,
    browse_id: u64,
    metadata: Option<Metadata>,
    slicer: SliceEditor,
    pending_slice: Option<SlicePlan>,
    collapsed: HashSet<Vec<String>>,
    selected_ids: HashSet<String>,
    // Ignore pending viewport picks after a selection made in a tool or script.
    selection_revision: u64,
    pub(crate) settings: Settings,
    arrow_size: Entity<InputState>,
    transparency_slider: Entity<osserein_components::SliderState>,
    render_controls: render_settings::RenderControls,
    lighting_editor: Option<Entity<crate::lighting::LightingEditor>>,
    feedback: feedback::Feedback,
    loading_message: String,
    rt_progress: rt_progress::RtProgress,
    rt_fallback: Option<String>,
    loaded: u64,
    loading: bool,
    frame: Option<Arc<RenderImage>>,
    frosted_frame: std::cell::OnceCell<Arc<RenderImage>>,
    dimensions: (u32, u32),
    frame_crop: Option<[u32; 4]>,
    viewport: Rc<Cell<(f32, f32, f32, u32, u32)>>,
    drag: Option<ViewportDrag>,
    previous_was_click: bool,
    camera_control: CameraControl,
    orthographic: bool,
    view_preset: ViewPreset,
    observation: Option<String>,
    lens: [f32; 3],
    camera_fields: camera::LensFields,
    surface_request: u64,
    surface_menu: Option<(Point<Pixels>, Option<ViewportHit>)>,
    file_menu: Option<file_menu::FileMenu>,
    active_tool: Option<Tool>,
    sidebar_collapsed: bool,
    floating: floating::FloatingWindow,
    script: ScriptWorkbench,
}

impl Viewer {
    fn edit_visibility(
        &mut self,
        generation: u64,
        ids: &[String],
        visible: bool,
        cx: &mut Context<Self>,
    ) {
        if generation == self.loaded
            && let Some(meta) = self.metadata.as_mut()
        {
            for id in ids {
                if visible {
                    meta.hidden.remove(id);
                } else {
                    meta.hidden.insert(id.clone());
                }
            }
            self.workers
                .input(Input::Visible(generation, ids.to_vec(), visible));
            cx.notify();
        }
    }

    pub(crate) fn edit_display(
        &mut self,
        generation: u64,
        id: &str,
        display: ObjectDisplay,
        cx: &mut Context<Self>,
    ) {
        if self.loaded == generation
            && let Some((_, style)) = self
                .metadata
                .as_mut()
                .and_then(|metadata| metadata.displays.get_mut(id))
        {
            *style = display;
            self.workers
                .input(Input::Display(generation, id.into(), display));
            cx.notify();
        }
    }

    pub(crate) fn edit_material(
        &mut self,
        generation: u64,
        ids: Vec<String>,
        patch: MaterialPatch,
        cx: &mut Context<Self>,
    ) {
        if generation != self.loaded
            || !self
                .metadata
                .as_ref()
                .is_some_and(|meta| ids.iter().all(|id| meta.meshes.contains(id)))
        {
            self.feedback.warning(
                "The scene changed before the material edit could be applied.",
                cx,
            );
            return;
        }
        self.workers.input(Input::Material(generation, ids, patch));
    }
    pub(crate) fn update_settings(&mut self, cx: &mut Context<Self>) {
        Preferences::update(cx, |p| p.render = self.settings.clone());
        if !self.settings.pathtrace {
            self.rt_progress.stop();
            self.rt_fallback = None;
        }
        self.workers.input(Input::Settings(self.settings.clone()));
        cx.notify();
    }

    fn change_appearance(
        &mut self,
        window: &Window,
        cx: &mut Context<Self>,
        edit: impl FnOnce(&mut AppearancePreferences),
    ) {
        let previous = Preferences::get(cx).appearance;
        let mut next = previous;
        edit(&mut next);
        if next == previous {
            return;
        }
        Preferences::update(cx, |p| p.appearance = next);
        if next.mode != previous.mode || next.accent != previous.accent {
            appearance::apply(next, window, cx);
        }
        cx.notify();
    }

    pub(crate) fn open_lighting(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let owner = cx.weak_entity();
        self.lighting_editor = Some(
            cx.new(|cx| crate::lighting::LightingEditor::new(&self.settings, owner, window, cx)),
        );
        cx.notify();
    }

    pub(crate) fn close_lighting(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        self.discard_lighting();
        window.focus(&self.focus, cx);
        cx.notify();
    }

    fn discard_lighting(&mut self) {
        if self.lighting_editor.take().is_some() {
            self.preview_lights(None);
        }
    }

    pub(crate) fn preview_lights(&self, draft: Option<batch3d_renderer::LightGuideDraft>) {
        self.workers.input(Input::LightPreview(draft));
    }
    pub fn new(paths: Vec<PathBuf>, window: &mut Window, cx: &mut Context<Self>) -> Self {
        let (tx, rx) = async_channel::unbounded();
        let preferences = Preferences::get(cx);
        let camera = preferences.camera;
        let lens = camera.camera().lens();
        let mut settings = preferences.render.clone();
        settings.light_grid = !cx.theme().is_dark();
        let appearance = preferences.appearance;
        let workers = Workers::start(tx, camera, settings.clone());
        workers.input(Input::AutoSnapCamera(preferences.behavior.auto_snap_camera));
        workers.input(Input::AutoFitScene(preferences.behavior.auto_fit_scene));
        workers.input(Input::RefreshInterval(window.refresh_interval(cx)));
        cx.observe_global::<gpui_kit::component::Theme>(|viewer, cx| {
            let light_grid = !cx.theme().is_dark();
            if viewer.settings.light_grid != light_grid {
                viewer.settings.light_grid = light_grid;
                viewer
                    .workers
                    .input(Input::Settings(viewer.settings.clone()));
            }
        })
        .detach();
        cx.observe_window_display(window, |viewer, window, cx| {
            viewer
                .workers
                .input(Input::RefreshInterval(window.refresh_interval(cx)));
        })
        .detach();
        let focus = cx.focus_handle();
        window.focus(&focus, cx);
        let file_filter = text_state("Filter files", window, cx);
        cx.subscribe_in(&file_filter, window, |_, _, event: &InputEvent, _, cx| {
            if matches!(event, InputEvent::Change) {
                cx.notify();
            }
        })
        .detach();
        let owner = cx.weak_entity();
        let remote = cx.new(|cx| RemoteBrowser::new(owner, window, cx));
        let render_controls = render_settings::RenderControls::new(&settings, window, cx);
        let arrow_size = arrows::size_input(settings.line_arrows.size, window, cx);
        let transparency_slider = appearance_settings::transparency_slider(&appearance, window, cx);
        cx.spawn(async move |this, cx| {
            while let Ok(event) = rx.recv().await {
                if this
                    .update(cx, |viewer, cx| viewer.event(event, cx))
                    .is_err()
                {
                    break;
                }
            }
        })
        .detach();
        let mut viewer = Self {
            workers,
            focus,
            files: vec![],
            sources: None,
            local_recursive: false,
            local_browsing: false,
            file_filter,
            file_sort: FileSort::default(),
            remote,
            remote_tab: false,
            remote_paths: HashSet::new(),
            current: None,
            displayed_path: None,
            inspector: None,
            branches: vec![],
            browse_id: 0,
            metadata: None,
            slicer: SliceEditor::default(),
            pending_slice: None,
            collapsed: HashSet::new(),
            selected_ids: HashSet::new(),
            selection_revision: 0,
            settings,
            arrow_size,
            transparency_slider,
            render_controls,
            lighting_editor: None,
            feedback: feedback::Feedback::new(window, cx),
            loading_message: String::new(),
            rt_progress: Default::default(),
            rt_fallback: None,
            loaded: 0,
            loading: false,
            frame: None,
            frosted_frame: Default::default(),
            dimensions: (0, 0),
            frame_crop: None,
            viewport: Default::default(),
            drag: None,
            previous_was_click: false,
            camera_control: camera.control,
            orthographic: camera.orthographic,
            view_preset: camera.preset,
            observation: None,
            lens,
            camera_fields: camera::LensFields::new(lens, window, cx),
            surface_request: 0,
            surface_menu: None,
            file_menu: None,
            active_tool: None,
            sidebar_collapsed: false,
            floating: Default::default(),
            script: ScriptWorkbench::new(window, cx),
        };
        if !paths.is_empty() {
            viewer.open_mixed(paths, window, cx);
        }
        viewer
    }

    fn event(&mut self, event: Event, cx: &mut Context<Self>) {
        let latest = self.workers.generation.load(Ordering::Acquire);
        match event {
            Event::Loaded(id, data) if id >= self.loaded => {
                self.surface_menu = None;
                if self.loaded != id {
                    self.rt_progress.stop();
                    self.rt_fallback = None;
                }
                self.loaded = id;
                if id == latest {
                    self.loading = false;
                    if !data.warnings.is_empty() {
                        self.feedback.warning(data.warnings.join(" · "), cx);
                    }
                }
                let mut branches = BTreeMap::<Vec<String>, (Vec<String>, bool)>::new();
                for (id, path) in &data.paths {
                    for depth in 1..=path.len() {
                        let branch = branches.entry(path[..depth].to_vec()).or_default();
                        branch.0.push(id.clone());
                        branch.1 |= depth < path.len();
                    }
                }
                self.branches = branches
                    .into_iter()
                    .map(|(path, (ids, group))| (path, ids, group))
                    .collect();
                if data.new_file {
                    self.collapsed.clear();
                    self.selected_ids.retain(|id| id.starts_with("~script/"));
                }
                if data.new_file || (id == latest && data.slice >= 0) {
                    self.slicer = SliceEditor::default();
                }
                if id == latest {
                    self.pending_slice = None;
                    self.slicer
                        .reconcile(&data.slice_candidates, data.slice_plan.as_ref());
                }
                let present: HashSet<_> = data.paths.iter().map(|(id, _)| id).collect();
                self.selected_ids.retain(|id| present.contains(id));
                self.sync_selection();
                self.displayed_path = data.source.clone();
                let script_update = data.script_update;
                self.metadata = Some(data);
                if !self.loading {
                    self.script_scene_loaded(script_update, cx);
                }
            }
            Event::LoadError(id, message) if id == latest => {
                self.loading = false;
                self.feedback.set_slice_warning(None, cx);
                let was_slice = self.pending_slice.take().is_some();
                if let Some(meta) = &self.metadata {
                    self.slicer
                        .reconcile(&meta.slice_candidates, meta.slice_plan.as_ref());
                }
                self.current = self
                    .displayed_path
                    .as_ref()
                    .and_then(|path| self.files.iter().position(|file| &file.path == path));
                let action = if was_slice {
                    "Slice failed"
                } else {
                    "Open failed"
                };
                self.feedback.error(format!("{action} · {message}"), cx);
                self.finish_script_load(cx);
            }
            Event::Error(message) => {
                self.rt_progress.stop();
                self.feedback.error(message, cx);
            }
            Event::CameraState {
                orthographic,
                preset,
                control,
                lens,
                observation,
            } => {
                self.orthographic = orthographic;
                self.view_preset = preset;
                self.camera_control = control;
                self.lens = lens;
                self.observation = observation;
            }
            Event::Surface(generation, request, point)
                if generation == self.loaded && request == self.surface_request =>
            {
                self.script_pick_result(request, point, cx);
            }
            Event::ContextMenu(generation, request, hit)
                if generation == self.loaded && request == self.surface_request =>
            {
                let (_, _, _, width, height) = self.viewport.get();
                let hit = hit.filter(|_| self.dimensions == (width, height));
                self.surface_menu = self
                    .surface_menu
                    .take()
                    .and_then(|(position, _)| hit.map(|hit| (position, Some(hit))));
            }
            Event::Pick(id, revision, mode, picked)
                if id == self.loaded && revision == self.selection_revision =>
            {
                self.update_selection(mode, picked);
            }
            Event::MaterialApplied(generation, edits) if generation == self.loaded => {
                if let Some(meta) = self.metadata.as_mut() {
                    meta.materials.extend(edits);
                }
            }
            Event::Frame {
                generation,
                width,
                height,
                bgra,
                samples,
                rt_target,
                reason,
                crop,
            } => {
                self.workers.input(Input::Presented);
                if generation != self.loaded {
                    return;
                }
                if let Some(buffer) = RgbaImage::from_raw(width, height, bgra) {
                    let next = Arc::new(RenderImage::new(vec![Frame::new(buffer)]));
                    if let Some(old) = self.frame.replace(next) {
                        cx.drop_image(old, None);
                    }
                    if let Some(old) = self.frosted_frame.take() {
                        cx.drop_image(old, None);
                    }
                    self.dimensions = (width, height);
                    self.frame_crop = crop;
                }
                if self.settings.pathtrace
                    && let Some(target) = rt_target
                {
                    self.rt_progress.frame(reason.is_none(), samples, target);
                    self.rt_fallback = reason;
                } else {
                    self.rt_progress.stop();
                    self.rt_fallback = None;
                }
            }
            _ => return,
        }
        cx.notify();
    }

    fn select_object(&mut self, selection: Option<String>) {
        self.selection_revision += 1;
        self.update_selection(SelectionMode::Replace, selection);
    }

    fn select_all_objects(&mut self) {
        self.selection_revision += 1;
        self.selected_ids = self
            .metadata
            .iter()
            .flat_map(|m| &m.paths)
            .map(|(id, _)| id.clone())
            .collect();
        self.sync_selection();
    }

    fn sync_selection(&mut self) {
        self.workers
            .input(Input::Selection(self.loaded, self.selected_ids.clone()));
    }

    fn update_selection(&mut self, mode: SelectionMode, ids: impl IntoIterator<Item = String>) {
        match mode {
            SelectionMode::Replace => self.selected_ids = ids.into_iter().collect(),
            SelectionMode::Add => self.selected_ids.extend(ids),
            SelectionMode::Remove => {
                for id in ids {
                    self.selected_ids.remove(&id);
                }
            }
        }
        self.sync_selection();
    }

    fn selection_mode(event: &ClickEvent, cx: &App) -> SelectionMode {
        let modifiers = event.modifiers();
        if modifiers.shift {
            SelectionMode::Remove
        } else if modifiers.control || modifiers.secondary(cx) {
            SelectionMode::Add
        } else {
            SelectionMode::Replace
        }
    }

    fn open(&mut self, paths: Vec<PathBuf>, cx: &mut Context<Self>) {
        self.browse_id += 1;
        let request = self.browse_id;
        let recursive = self.local_recursive;
        self.local_browsing = true;
        cx.notify();
        cx.spawn(async move |this, cx| {
            let files = cx
                .background_executor()
                .spawn(async move { browser::enumerate(paths, recursive) })
                .await;
            let _ = this.update(cx, |v, cx| {
                if v.browse_id != request {
                    return;
                }
                v.local_browsing = false;
                match files {
                    Ok(listing) => {
                        if let Some(directory) = listing.directory() {
                            browser::remember_directory(directory, cx);
                        }
                        v.sources = Some(listing.sources);
                        v.remote_tab = false;
                        v.replace_file_list(listing.files, listing.requested.as_deref());
                        let auto_load = Preferences::get(cx).behavior.auto_load_folder;
                        if v.files.is_empty() {
                            v.feedback
                                .warning("No supported scene files in this folder", cx);
                        } else if v.current.is_some() || auto_load {
                            v.select_file(v.current.unwrap_or(0), cx);
                            return;
                        }
                    }
                    Err(e) => v.feedback.error(e, cx),
                }
                v.finish_script_load(cx);
                cx.notify();
            });
        })
        .detach();
    }

    fn replace_file_list(&mut self, files: Vec<FileEntry>, selected: Option<&Path>) {
        self.files = files;
        self.sort_file_list(selected);
    }

    fn sort_file_list(&mut self, selected: Option<&Path>) {
        self.file_sort.sort_by(&mut self.files, |file| {
            (file.path.as_path(), false, file.modified, file.size)
        });
        self.current = selected.and_then(|path| self.files.iter().position(|f| f.path == path));
    }

    fn refresh_files(&mut self, recursive: bool, cx: &mut Context<Self>) {
        if self.local_browsing {
            return;
        }
        let Some(sources) = self.sources.clone() else {
            self.local_recursive = recursive;
            cx.notify();
            return;
        };
        self.browse_id += 1;
        let request = self.browse_id;
        self.local_browsing = true;
        cx.notify();
        cx.spawn(async move |this, cx| {
            let result = cx
                .background_executor()
                .spawn(async move { sources.scan(recursive) })
                .await;
            let _ = this.update(cx, |v, cx| {
                if v.browse_id != request {
                    return;
                }
                v.local_browsing = false;
                match result {
                    Ok(files) => {
                        let selected = v
                            .current
                            .map(|i| v.files[i].path.clone())
                            .or_else(|| v.displayed_path.clone());
                        v.local_recursive = recursive;
                        v.replace_file_list(files, selected.as_deref());
                    }
                    Err(e) => v.feedback.error(e, cx),
                }
                v.finish_script_load(cx);
                cx.notify();
            });
        })
        .detach();
    }

    fn local_file_label(&self, path: &Path) -> String {
        if !self.local_recursive {
            return filename(path);
        }
        if let Some(relative) = self
            .sources
            .as_ref()
            .and_then(Sources::single_folder)
            .and_then(|root| path.strip_prefix(root).ok())
        {
            return relative.to_string_lossy().replace('\\', "/");
        }
        browser::friendly_path(path)
    }

    fn select_file(&mut self, i: usize, cx: &mut Context<Self>) {
        if let Some(file) = self.files.get(i) {
            self.current = Some(i);
            let path = file.path.clone();
            if let Some(directory) = path.parent() {
                browser::remember_directory(directory, cx);
            }
            let status = format!("Opening {}", filename(&path));
            self.load_scene(Load::Open(path), status, cx);
        }
    }

    fn load_scene(&mut self, request: Load, status: String, cx: &mut Context<Self>) {
        self.pending_slice = match &request {
            Load::SlicePlan(plan) => Some(plan.clone()),
            _ => {
                self.feedback.set_slice_warning(None, cx);
                None
            }
        };
        // Inspection requests address fields by index within one workspace.
        self.inspector = None;
        self.loading = true;
        self.loading_message = status;
        self.workers.load(request);
        cx.notify();
    }

    fn merge_paths(&mut self, paths: Vec<PathBuf>, cx: &mut Context<Self>) {
        if !paths.is_empty() {
            if let Some(directory) = paths
                .iter()
                .find(|p| !self.remote_paths.contains(*p) && crate::scene::supported(p))
                .and_then(|p| p.parent())
            {
                browser::remember_directory(directory, cx);
            }
            let status = format!("Merging {} file(s)", paths.len());
            self.load_scene(Load::Merge(paths), status, cx);
        }
    }

    pub(crate) fn open_remote(&mut self, path: PathBuf, merge: bool, cx: &mut Context<Self>) {
        self.remote_paths.insert(path.clone());
        if merge {
            self.merge_paths(vec![path], cx);
        } else {
            self.current = None;
            let status = format!("Opening {}", filename(&path));
            self.load_scene(Load::Open(path), status, cx);
        }
    }

    fn choose(&mut self, directory: bool, window: &Window, cx: &mut Context<Self>) {
        let dialog = browser::dialog::pick(directory, !directory, window, cx);
        cx.spawn(async move |this, cx| match dialog.await {
            Ok(Some(paths)) => {
                let _ = this.update(cx, |v, cx| v.open(paths, cx));
            }
            Err(e) => {
                let _ = this.update(cx, |v, cx| {
                    v.feedback.error(e.to_string(), cx);
                });
            }
            _ => {}
        })
        .detach();
    }

    fn screenshot(&mut self, cx: &mut Context<Self>) {
        let Some(frame) = self.frame.clone() else {
            return;
        };
        let size = self.dimensions;
        let crop = self.frame_crop;
        let background = self.settings.background;
        if crop.is_some_and(|[_, _, w, h]| w == 0 || h == 0) {
            self.feedback
                .warning("No camera image pixels are visible", cx);
            return;
        }
        let dialog = cx.prompt_for_new_path(self.capture_folder(), Some("batch3d.png"));
        cx.spawn(async move |this, cx| {
            if let Ok(Ok(Some(path))) = dialog.await {
                let result = cx
                    .background_executor()
                    .spawn(async move {
                        crate::capture::rgba(&frame, size, crop, background)?
                            .save_with_format(&path, image::ImageFormat::Png)
                            .map_err(|e| e.to_string())?;
                        Ok::<_, String>(format!("Saved {}", path.display()))
                    })
                    .await;
                let _ = this.update(cx, |v, cx| match result {
                    Ok(message) => v.feedback.success(message, cx),
                    Err(error) => v.feedback.error(format!("Export failed · {error}"), cx),
                });
            }
        })
        .detach();
    }

    fn capture_folder(&self) -> &Path {
        self.displayed_path
            .as_deref()
            .filter(|path| !self.remote_paths.contains(*path))
            .and_then(Path::parent)
            .unwrap_or(Path::new("."))
    }

    fn copy_frame(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let Some(frame) = self.frame.clone() else {
            return;
        };
        let window = window.window_handle();
        let size = self.dimensions;
        let crop = self.frame_crop;
        let background = self.settings.background;
        cx.spawn(async move |this, cx| {
            let result = cx
                .background_executor()
                .spawn(async move {
                    let rgba = crate::capture::rgba(&frame, size, crop, background)?;
                    crate::capture::ClipboardImage::encode(&rgba)
                })
                .await
                .and_then(|image| {
                    window
                        .update(cx, |_, window, cx| image.write(window, cx))
                        .map_err(|e| e.to_string())?
                });
            let _ = this.update(cx, |v, cx| match result {
                Ok(()) => v.feedback.success("Copied RGBA image", cx),
                Err(error) => v.feedback.error(format!("Copy failed · {error}"), cx),
            });
        })
        .detach();
    }

    fn save_depth(&mut self, cx: &mut Context<Self>) {
        let folder = self.capture_folder().to_path_buf();
        let (tx, rx) = async_channel::bounded(1);
        let (w, h) = self.dimensions;
        self.workers
            .input(Input::CaptureDepth(self.loaded, [w, h], tx));
        cx.spawn(async move |this, cx| {
            let result = async {
                let depth = rx
                    .recv()
                    .await
                    .map_err(|_| "Renderer is unavailable".to_owned())??;
                let dialog = cx.update(|cx| cx.prompt_for_new_path(&folder, Some("depth.png")));
                let Some(path) = dialog
                    .await
                    .map_err(|e| e.to_string())?
                    .map_err(|e| e.to_string())?
                else {
                    return Ok(None);
                };
                cx.background_executor()
                    .spawn(async move {
                        let image = image::ImageBuffer::<image::Luma<u16>, _>::from_raw(
                            depth.width,
                            depth.height,
                            depth.pixels,
                        )
                        .ok_or("Invalid depth buffer")?;
                        image
                            .save_with_format(&path, image::ImageFormat::Png)
                            .map_err(|e| e.to_string())?;
                        Ok::<_, String>(Some(format!("Saved {}", path.display())))
                    })
                    .await
            }
            .await;
            let _ = this.update(cx, |v, cx| match result {
                Ok(Some(message)) => v.feedback.success(message, cx),
                Ok(None) => {}
                Err(error) => v
                    .feedback
                    .error(format!("Depth export failed · {error}"), cx),
            });
        })
        .detach();
    }

    pub(crate) fn set_slice(&mut self, index: i32, cx: &mut Context<Self>) {
        let Some(meta) = &self.metadata else {
            return;
        };
        if self.loading
            || (index == meta.slice && meta.slice_plan.is_none())
            || !(-1..=meta.max_slice).contains(&index)
        {
            return;
        }
        self.load_scene(Load::Slice(index), "Loading slice".into(), cx);
    }

    fn slice_candidates(&self) -> &[SliceCandidate] {
        self.metadata
            .as_ref()
            .map_or(&[], |meta| &meta.slice_candidates)
    }

    fn slicer_busy(&self) -> bool {
        self.loading && self.pending_slice.is_none()
    }

    fn edit_slicer(&mut self, edit: SliceEdit, cx: &mut Context<Self>) {
        if self.slicer_busy() {
            return;
        }
        let Some(meta) = self.metadata.as_ref() else {
            return;
        };
        let added = if let SliceEdit::Add(id) = &edit {
            meta.slice_candidates.iter().find(|c| &c.id == id)
        } else {
            None
        };
        self.slicer.edit(edit, &meta.slice_candidates);
        self.feedback.set_slice_warning(
            slice_editor::key_warning(&self.slicer, &meta.slice_candidates, added),
            cx,
        );
        let plan = self.slicer.plan(&meta.slice_candidates).unwrap_or_default();
        let changed = if let Some(pending) = &self.pending_slice {
            *pending != plan
        } else if let Some(applied) = &meta.slice_plan {
            *applied != plan
        } else {
            !plan.targets.is_empty() || meta.slice >= 0
        };
        if changed {
            self.load_scene(Load::SlicePlan(plan), "Updating slice".into(), cx);
        } else {
            cx.notify();
        }
    }

    fn viewport(&self, cx: &mut Context<Self>) -> impl IntoElement {
        let bounds_cell = self.viewport.clone();
        let tx = self.workers.gpu.clone();
        let interrupt = self.workers.interrupt.clone();
        let image = self.frame.clone();
        let content = canvas(
            move |bounds, window, _| {
                let scale = window.scale_factor();
                let width = (f32::from(bounds.size.width) * scale).round() as u32;
                let height = (f32::from(bounds.size.height) * scale).round() as u32;
                let (_, _, _, last_w, last_h) = bounds_cell.replace((
                    bounds.origin.x.into(),
                    bounds.origin.y.into(),
                    scale,
                    width,
                    height,
                ));
                if (width, height) != (last_w, last_h) {
                    interrupt.cancel();
                    let _ = tx.send(Input::Resize(width, height));
                }
            },
            move |bounds, (), window, _| {
                if let Some(frame) = image {
                    let inner_radius = Radius::LG - px(1.);
                    let _ =
                        window.paint_image(bounds, bounds, inner_radius.into(), frame, 0, false);
                }
            },
        )
        .size_full();
        let down = |v: &mut Self, e: &MouseDownEvent, w: &mut Window, cx: &mut Context<Self>| {
            w.focus(&v.focus, cx);
            if v.surface_menu.take().is_some() {
                cx.notify();
            }
            v.drag = Some(ViewportDrag {
                origin: e.position,
                previous: e.position,
                exceeded_click_distance: false,
            });
        };
        div()
            .id("viewport")
            .flex_1()
            .min_w_0()
            .h_full()
            .overflow_hidden()
            .on_mouse_down(MouseButton::Left, cx.listener(down))
            .on_mouse_down(MouseButton::Middle, cx.listener(down))
            .on_mouse_down(MouseButton::Right, cx.listener(down))
            .on_mouse_up(
                MouseButton::Right,
                cx.listener(|v, e: &MouseUpEvent, _, cx| {
                    let Some(drag) = v.drag.take() else {
                        return;
                    };
                    if drag.exceeded_click_distance
                        || exceeds_click_distance(drag.origin, e.position)
                    {
                        return;
                    }
                    let (left, top, scale, w, h) = v.viewport.get();
                    if v.dimensions != (w, h) {
                        return;
                    }
                    let x = (f32::from(e.position.x) - left) * scale;
                    let y = (f32::from(e.position.y) - top) * scale;
                    if x >= 0. && y >= 0. && x < w as f32 && y < h as f32 {
                        v.surface_request += 1;
                        v.surface_menu = Some((e.position, None));
                        v.workers.input(Input::ContextMenuAt(
                            v.loaded,
                            v.surface_request,
                            [x as u32, y as u32],
                            [w, h],
                        ));
                        cx.notify();
                    }
                }),
            )
            .on_mouse_up_out(MouseButton::Right, cx.listener(|v, _, _, _| v.drag = None))
            .on_mouse_up(
                MouseButton::Middle,
                cx.listener(|v, e: &MouseUpEvent, _, _| {
                    if let Some(drag) = v.drag.take()
                        && !drag.exceeded_click_distance
                        && !exceeds_click_distance(drag.origin, e.position)
                    {
                        v.request_script_pick(e.position, "middle");
                    }
                }),
            )
            .on_mouse_up_out(
                MouseButton::Left,
                cx.listener(|v, _, _, _| {
                    v.drag = None;
                    v.previous_was_click = false;
                }),
            )
            .on_mouse_move(cx.listener(|v, e: &MouseMoveEvent, _, _| {
                let Some(button) = e.pressed_button else {
                    v.drag = None;
                    return;
                };
                let Some(drag) = &mut v.drag else {
                    return;
                };
                let was_dragging = drag.exceeded_click_distance;
                let previous = drag.previous;
                drag.previous = e.position;
                drag.exceeded_click_distance |= exceeds_click_distance(drag.origin, e.position);
                if drag.exceeded_click_distance {
                    v.previous_was_click = false;
                }
                let (left, top, scale, _, _) = v.viewport.get();
                // A click with slight jitter keeps the calibrated image frame. On
                // crossing the drag threshold consume the entire initial delta.
                let previous =
                    if (v.observation.is_some() || button == MouseButton::Right) && !was_dragging {
                        if !drag.exceeded_click_distance {
                            return;
                        }
                        drag.origin
                    } else {
                        previous
                    };
                let dx = f32::from(e.position.x - previous.x);
                let dy = f32::from(e.position.y - previous.y);
                if dx == 0. && dy == 0. {
                    return;
                }
                if v.observation.is_some()
                    && matches!(button, MouseButton::Left | MouseButton::Middle)
                {
                    v.workers.input(Input::Pan2D([dx * scale, dy * scale]));
                } else if button == MouseButton::Left && !e.modifiers.shift {
                    if v.view_preset != ViewPreset::Free {
                        return;
                    }
                    match v.camera_control {
                        CameraControl::Orbit => v.workers.input(Input::Orbit(dx, dy)),
                        CameraControl::Arcball => {
                            let local = |p: Point<Pixels>| {
                                [
                                    (f32::from(p.x) - left) * scale,
                                    (f32::from(p.y) - top) * scale,
                                ]
                            };
                            v.workers
                                .input(Input::Arcball(local(previous), local(e.position)));
                        }
                    }
                } else {
                    v.workers.input(Input::Pan(dx, dy));
                }
            }))
            .on_click(cx.listener(|v, e: &ClickEvent, _, cx| {
                if let ClickEvent::Mouse(click) = e {
                    let drag = v.drag.take();
                    if click.up.button != MouseButton::Left
                        || drag.is_some_and(|d| d.exceeded_click_distance)
                        || exceeds_click_distance(click.down.position, click.up.position)
                    {
                        v.previous_was_click = false;
                        return;
                    }
                } else if !matches!(e, ClickEvent::Touch(_)) {
                    return;
                }
                let mode = Self::selection_mode(e, cx);
                let double_click = mode == SelectionMode::Replace
                    && e.click_count() == 2
                    && (v.previous_was_click || matches!(e, ClickEvent::Touch(_)));
                v.previous_was_click = true;
                if double_click {
                    v.edit_camera(CameraEdit::Reset, cx);
                    return;
                }
                let position = e.position();
                let (x, y, scale, _, _) = v.viewport.get();
                v.workers.input(Input::Pick(
                    v.loaded,
                    v.selection_revision,
                    mode,
                    ((f32::from(position.x) - x) * scale) as u32,
                    ((f32::from(position.y) - y) * scale) as u32,
                ));
                v.request_script_pick(position, "left");
            }))
            .on_scroll(cx.listener(|v, e: &ScrollEvent, _, _| {
                let steps = wheel_steps(e.delta);
                if steps != 0. {
                    if v.observation.is_some() {
                        let (left, top, scale, _, _) = v.viewport.get();
                        v.workers.input(Input::Zoom2D {
                            steps,
                            cursor: [
                                (f32::from(e.position.x) - left) * scale,
                                (f32::from(e.position.y) - top) * scale,
                            ],
                        });
                    } else {
                        v.workers.input(Input::Zoom(steps));
                    }
                }
            }))
            .child(content)
    }

    fn object_tree(&self, cx: &mut Context<Self>) -> AnyElement {
        use batch3d_renderer::Kind;
        use gpui_kit::assets::IconName;

        let Some(meta) = &self.metadata else {
            return div().into_any_element();
        };
        let camera_ids: HashSet<_> = meta
            .cameras
            .iter()
            .map(|camera| camera.id.as_str())
            .collect();
        let generation = self.loaded;
        let mut rows = v_flex().gap(Space::XXS);
        for (i, (path, ids, is_group)) in self.branches.iter().enumerate() {
            if (1..path.len()).any(|n| self.collapsed.contains(&path[..n])) {
                continue;
            }
            let group = *is_group;
            let depth = path.len().saturating_sub(1).min(6);
            let collapsed = self.collapsed.contains(path);
            let visible = ids.iter().filter(|id| !meta.hidden.contains(*id)).count();
            let label = path.last().cloned().unwrap_or_default();
            let path = path.clone();
            let id = ids[0].clone();
            let selected = ids.iter().all(|id| self.selected_ids.contains(id));
            let display = meta.displays.get(&id).copied();
            let icon = match (group, collapsed, display) {
                (true, true, _) => IconName::ChevronRight,
                (true, false, _) => IconName::ChevronDown,
                (false, _, _) if camera_ids.contains(id.as_str()) => Tool::Camera.icon(),
                (_, _, Some((Kind::Points, _))) => IconName::ChartScatter,
                (_, _, Some((Kind::Lines, _))) => IconName::Spline,
                _ => IconName::Box,
            };
            let visibility =
                elements::visibility_checkbox(i, &label, ids, visible, generation, !group, cx);
            let slider = display.filter(|_| !group).map(|(kind, display)| {
                elements::ElementSize::new(&id, &label, self.loaded, kind, display.size, cx)
            });
            let targets = ids.clone();
            let name = list_row(("node", i), label, icon, selected, cx)
                .tooltip(if group {
                    if collapsed {
                        "Expand group"
                    } else {
                        "Collapse group"
                    }
                } else {
                    "Select object"
                })
                .on_click(cx.listener(move |v, event, window, cx| {
                    if v.loaded != generation {
                        return;
                    }
                    window.focus(&v.focus, cx);
                    let mode = Self::selection_mode(event, cx);
                    if group && mode == SelectionMode::Replace {
                        if !v.collapsed.remove(&path) {
                            v.collapsed.insert(path.clone());
                        }
                    } else {
                        v.selection_revision += 1;
                        v.update_selection(mode, targets.iter().cloned());
                    }
                    cx.notify();
                }));
            rows = rows.child(
                h_flex()
                    .pl(Space::SM * depth as f32)
                    .gap(Space::SM)
                    .child(div().flex_1().min_w_0().child(name))
                    .when_some(slider, |row, slider| {
                        row.child(div().w(relative(0.27)).max_w(px(144.)).child(slider))
                    })
                    .child(visibility),
            );
        }
        rows.into_any_element()
    }

    fn local_files(&self, cx: &mut Context<Self>) -> impl IntoElement {
        let filter = self.file_filter.read(cx).value();
        let files = v_flex()
            .size_full()
            .gap(Space::SM)
            .child(
                div()
                    .w_full()
                    .grid()
                    .grid_cols(2)
                    .gap(Space::SM)
                    .child(
                        OssereinButton::new("open", "Open file")
                            .primary()
                            .icon(IconName::File)
                            .compact()
                            .on_click(cx.listener(|v, _, window, cx| v.choose(false, window, cx))),
                    )
                    .child(
                        OssereinButton::new("folder", "Open folder")
                            .icon(IconName::FolderOpen)
                            .compact()
                            .on_click(cx.listener(|v, _, window, cx| v.choose(true, window, cx))),
                    ),
            )
            .child(crate::file_controls::toolbar(
                &self.file_filter,
                self.sources.is_some() && !self.local_browsing,
                cx.listener(|v, _, _, cx| v.refresh_files(v.local_recursive, cx)),
                crate::file_controls::recursive_checkbox(
                    self.local_recursive,
                    !self.local_browsing,
                    cx.listener(|v, checked, _, cx| v.refresh_files(*checked, cx)),
                ),
            ));
        let header = file_table::header(
            self.file_sort,
            cx.listener(|v, next: &FileSort, _, cx| {
                let selected = v.current.map(|i| v.files[i].path.clone());
                v.file_sort = *next;
                v.sort_file_list(selected.as_deref());
                cx.notify();
            }),
            cx,
        );
        let mut rows = v_flex();
        let mut any_visible = false;
        for (i, entry) in self.files.iter().enumerate() {
            let path = &entry.path;
            let name = self.local_file_label(path);
            if !browser::matches_file(&filename(path), &name, &filter) {
                continue;
            }
            let label = browser::friendly_path(path);
            any_visible = true;
            let file = file_table::row(
                ("file", i),
                name,
                false,
                entry.modified,
                entry.size,
                self.current == Some(i),
                false,
                label.clone(),
                cx,
            )
            .on_click(cx.listener(move |v, _, window, cx| {
                window.focus(&v.focus, cx);
                v.select_file(i, cx);
            }));
            let reveal = path.clone();
            let merge = path.clone();
            let owner = cx.weak_entity();
            let reporter = owner.clone();
            let copy_reporter = owner.clone();
            let actions = vec![
                file_menu::FileAction::new("Copy path", move |window, cx| {
                    let result = crate::capture::copy_path(&label, window, cx);
                    let _ = copy_reporter.update(cx, |viewer, cx| match result {
                        Ok(()) => viewer.feedback.success("Copied file path", cx),
                        Err(error) => viewer.feedback.error(format!("Copy failed · {error}"), cx),
                    });
                }),
                file_menu::FileAction::new("Show in file manager", move |_, cx| {
                    if let Err(e) = browser::reveal(&reveal) {
                        let _ = reporter.update(cx, |v, cx| {
                            v.feedback.error(e, cx);
                        });
                    }
                }),
                file_menu::FileAction::new("Merge into scene", move |_, cx| {
                    let _ = owner.update(cx, |v, cx| v.merge_paths(vec![merge.clone()], cx));
                }),
            ];
            rows = rows.child(file_menu::file_menu_row(
                file,
                ("local-row", i),
                actions,
                cx.weak_entity(),
            ));
        }
        let body = if any_visible {
            div()
                .flex_1()
                .min_h_0()
                .overflow_y_scrollbar()
                .child(rows)
                .into_any_element()
        } else {
            empty_hint(if self.files.is_empty() {
                "Open a file or folder to browse scenes."
            } else {
                "No files match this filter."
            })
            .into_any_element()
        };
        files.child(
            v_flex()
                .flex_1()
                .min_h(Layout::NAV_ROW_HEIGHT * 2.)
                .child(header)
                .child(body),
        )
    }

    fn files_panel(&self, cx: &mut Context<Self>) -> AnyElement {
        let tabs = osserein_components::OssereinTabs::new("file-source")
            .labels(["Local", "Remote"])
            .variant(osserein_components::TabsVariant::Segmented)
            .fill_width()
            .selected(usize::from(self.remote_tab))
            .on_select(cx.listener(|v, index, window, cx| {
                v.remote_tab = *index == 1;
                if v.remote_tab {
                    v.remote
                        .update(cx, |remote, cx| remote.focus_browser(window, cx));
                } else {
                    window.focus(&v.focus, cx);
                }
                cx.notify();
            }));
        let content = if self.remote_tab {
            self.remote.clone().into_any_element()
        } else {
            self.local_files(cx).into_any_element()
        };
        v_flex()
            .size_full()
            .gap(Space::SM)
            .child(div().w_full().flex_shrink_0().child(tabs))
            .child(
                div()
                    .id("files-body")
                    .flex_1()
                    .min_h_0()
                    .overflow_y_scroll()
                    .child(content),
            )
            .when(self.loading, |body| {
                body.child(
                    h_flex()
                        .gap(Space::SM)
                        .child(osserein_components::OssereinSpinner::new())
                        .child(OssereinText::caption(self.loading_message.clone())),
                )
            })
            .into_any_element()
    }

    fn elements_panel(&self, cx: &mut Context<Self>) -> AnyElement {
        let empty_scene = self.metadata.as_ref().is_none_or(|m| m.paths.is_empty())
            && self.displayed_path.is_none()
            && !self.loading;
        let clear = OssereinButton::new("clear-scene", "Clear scene")
            .danger()
            .compact()
            .icon(gpui_kit::assets::IconName::Trash)
            .disabled(empty_scene)
            .on_click(cx.listener(|v, _, _, cx| {
                v.browse_id += 1;
                v.local_browsing = false;
                v.current = None;
                v.clear_script_workspace();
                v.load_scene(Load::Clear, "Clearing scene".into(), cx);
            }));
        let mut nodes = v_flex().gap(Space::SM);
        if self.selected_ids.len() > 1
            && let Some(meta) = &self.metadata
        {
            nodes = nodes.child(self.selection_controls(meta, cx));
        }
        let body = if self.branches.is_empty() {
            empty_hint("No objects in the scene.").into_any_element()
        } else {
            div()
                .id("objects")
                .flex_1()
                .min_h_0()
                .overflow_y_scrollbar()
                .child(nodes.child(self.object_tree(cx)))
                .into_any_element()
        };
        v_flex()
            .size_full()
            .gap(Space::SM)
            .child(h_flex().justify_end().flex_shrink_0().child(clear))
            .child(body)
            .into_any_element()
    }

    fn open_tool(&mut self, tool: Tool, window: &mut Window, cx: &mut Context<Self>) {
        self.file_menu = None;
        self.discard_lighting();
        self.active_tool = Some(tool);
        self.surface_menu = None;
        self.drag = None;
        self.previous_was_click = false;
        if tool == Tool::Console {
            self.focus_console(window, cx);
        } else if tool == Tool::Files && self.remote_tab {
            self.remote
                .update(cx, |remote, cx| remote.focus_browser(window, cx));
        } else {
            window.focus(&self.focus, cx);
        }
        cx.notify();
    }

    fn file_details_panel(&mut self, cx: &mut Context<Self>) -> AnyElement {
        if self.loading {
            return OssereinText::caption(self.loading_message.clone()).into_any_element();
        }
        if self.displayed_path.is_none() {
            return empty_hint("Open a file to inspect its contents.").into_any_element();
        }
        self.inspector
            .get_or_insert_with(|| {
                let client = self.workers.inspector();
                cx.new(|cx| crate::inspector::FileInspector::new(client, cx))
            })
            .clone()
            .into_any_element()
    }

    fn close_tool(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        self.file_menu = None;
        self.discard_lighting();
        self.active_tool = None;
        window.focus(&self.focus, cx);
        cx.notify();
    }
}

impl Render for Viewer {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        // Python can switch tools or render engines while the light preview is active.
        if self.active_tool != Some(Tool::Render) || !self.settings.pathtrace {
            self.discard_lighting();
        }
        let corners = gpui_kit::component::window_corner_radii(window, cx);
        let chrome = osserein_core::theme::glass(cx);
        let root = v_flex()
            .id("viewer")
            .track_focus(&self.focus)
            .size_full()
            .rounded_tl(corners.top_left)
            .rounded_tr(corners.top_right)
            .rounded_bl(corners.bottom_left)
            .rounded_br(corners.bottom_right)
            .text_color(cx.theme().foreground)
            .on_drop(cx.listener(|v, p: &ExternalPaths, window, cx| {
                v.open_mixed(p.0.to_vec(), window, cx);
            }))
            .on_key_down(cx.listener(Self::handle_shortcut))
            .child(
                div()
                    .flex_shrink_0()
                    .rounded_tl(corners.top_left)
                    .rounded_tr(corners.top_right)
                    .bg(chrome)
                    .child(
                        OssereinTitleBar::new("Batch3D")
                            .when_some(self.displayed_path.as_deref(), |bar, path| {
                                bar.subtitle(filename(path))
                            }),
                    ),
            );

        let mut stage = h_flex()
            .relative()
            .flex_1()
            .min_h_0()
            .w_full()
            .overflow_hidden()
            .child(self.viewport(cx));
        if let Some(tool) = self.active_tool {
            let content = match tool {
                Tool::Files => self.files_panel(cx),
                Tool::FileDetails => self.file_details_panel(cx),
                Tool::Elements => self.elements_panel(cx),
                Tool::Materials => self.materials_panel(window, cx),
                Tool::BatchSlicer => self.slice_editor_panel(window, cx),
                Tool::Camera => self.camera_panel(window, cx),
                Tool::Render => match &self.lighting_editor {
                    Some(editor) => editor.clone().into_any_element(),
                    None => {
                        self.render_controls.sync(&self.settings, window, cx);
                        self.render_panel(cx)
                    }
                },
                Tool::Console => self.script_console(cx),
                Tool::Scripts => self.script_panel(cx),
                Tool::Settings => self.appearance_panel(cx),
            };
            stage = stage.child(self.tool_window(tool, content, cx));
        }
        stage = stage.children(self.rt_progress.overlay(window, cx));
        let viewport_base = if cx.theme().is_dark() {
            let [r, g, b, _] = self.settings.background;
            Rgba {
                r: r * 0.45,
                g: g * 0.45,
                b: b * 0.45,
                a: 1.,
            }
            .into()
        } else {
            osserein_core::theme::active_palette(cx).surface
        };
        let workspace = v_flex()
            .size_full()
            .rounded(Radius::LG)
            .overflow_hidden()
            .border_1()
            .border_color(osserein_core::theme::border_subtle(cx))
            .bg(viewport_base.opacity(Preferences::get(cx).appearance.viewport_opacity))
            .child(stage);
        root.child(
            h_flex()
                .w_full()
                .flex_1()
                .min_h_0()
                .items_stretch()
                .border_r(Space::SM)
                .border_b(Space::SM)
                .border_color(chrome)
                .rounded_bl(corners.bottom_left)
                .rounded_br(corners.bottom_right)
                .child(
                    div()
                        .h_full()
                        .bg(chrome)
                        .child(self.workspace_sidebar(window, cx)),
                )
                .child(
                    div()
                        .relative()
                        .flex_1()
                        .min_w_0()
                        .h_full()
                        .child(glass::viewport_corners(chrome))
                        .child(workspace),
                ),
        )
        .when_some(self.viewport_menu(cx), |root, menu| root.child(menu))
        .when_some(self.file_context_menu(cx), |root, menu| root.child(menu))
    }
}
