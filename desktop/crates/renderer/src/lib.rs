//! Offscreen desktop OpenGL renderer. Construct, use, and drop the backend on
//! one worker thread. The returned frame is straight-alpha, top-down BGRA8.
#![allow(clippy::too_many_arguments)]
#[allow(unsafe_op_in_unsafe_fn, clippy::all)]
mod gl {
    include!(concat!(env!("OUT_DIR"), "/gl.rs"));
}
mod camera;
mod capture;
mod gpu;
mod grid;
mod light_preview;
mod rt;
mod scene;
mod ssao;
mod target;

pub use batch3d_optix::Light;
pub use camera::{Camera, ViewPreset};
pub use capture::DepthImage;
use capture::DisplayedView;
use glam::{Mat4, Vec3};
use gpu::{Device, Geometry, Program, Resource, ResourceKind};
pub use light_preview::{LightGuideDraft, LightSource};
pub use rt::{Interrupt, RenderStatus};
pub use scene::{srgb_to_linear, Kind, Material, Object, ObjectDisplay, Texture};
use std::{
    collections::{HashMap, HashSet},
    rc::Rc,
};
use target::Targets;

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
#[repr(i32)]
pub enum RenderMode {
    Color = 0,
    Shaded = 1,
    Normals = 2,
    #[default]
    Textured = 3,
    AmbientOcclusion = 4,
    Wireframe = 5,
}

#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(default)]
pub struct Environment {
    /// sRGB tint before scaling its linear radiance.
    pub color: [u8; 3],
    pub intensity: f32,
}

impl Default for Environment {
    fn default() -> Self {
        Self {
            color: scene::WARM_WHITE,
            intensity: 0.55,
        }
    }
}

impl Environment {
    pub fn radiance(self) -> [f32; 3] {
        srgb_to_linear(self.color.map(|value| f32::from(value) / 255.))
            .map(|channel| channel * self.intensity)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(default)]
pub struct LineArrows {
    pub size: f32,
    pub relative: bool,
}

impl Default for LineArrows {
    fn default() -> Self {
        Self {
            size: 0.05,
            relative: true,
        }
    }
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(default)]
pub struct Settings {
    pub show_grid: bool,
    /// The desktop derives the grid palette from the active window theme.
    #[serde(skip)]
    pub light_grid: bool,
    pub show_axis: bool,
    pub axis_length: f32,
    pub show_line_arrows: bool,
    pub line_arrows: LineArrows,
    pub ssao: bool,
    pub ssao_kernel: u32,
    pub ssao_strength: f32,
    pub msaa: u32,
    pub mode: RenderMode,
    pub background: [f32; 4],
    pub flat_shading: bool,
    pub force_double_sided: bool,
    pub pathtrace: bool,
    pub max_samples: u32,
    pub max_bounces: u32,
    pub exposure: f32,
    pub denoise: bool,
    pub environment: Environment,
    pub studio_lights: bool,
    pub light_guides: bool,
    pub lights: Vec<LightSource>,
}
impl Default for Settings {
    fn default() -> Self {
        Self {
            show_grid: true,
            light_grid: false,
            show_axis: true,
            axis_length: 1.,
            show_line_arrows: false,
            line_arrows: LineArrows::default(),
            ssao: true,
            ssao_kernel: 64,
            ssao_strength: 60.,
            msaa: 4,
            mode: RenderMode::Textured,
            background: [0.10, 0.11, 0.13, 1.],
            flat_shading: false,
            force_double_sided: true,
            pathtrace: false,
            max_samples: 256,
            max_bounces: 8,
            exposure: 0.,
            denoise: true,
            environment: Environment::default(),
            studio_lights: true,
            light_guides: false,
            lights: Vec::new(),
        }
    }
}
pub trait RenderBackend {
    fn set_objects(&mut self, objects: &[Object]) -> Result<(), String>;
    fn set_visible(&mut self, id: &str, visible: bool);
    fn set_rt_material(&mut self, id: &str, material: Option<Material>, color_override: bool);
    fn draw(
        &mut self,
        camera: &Camera,
        settings: &Settings,
        width: u32,
        height: u32,
    ) -> Result<Vec<u8>, String>;
    fn pick(&self, x: u32, y: u32) -> Option<String>;
    fn status(&self) -> &RenderStatus;
}
struct Entry {
    object: Object,
    gpu: Geometry,
}
pub struct Renderer {
    device: Rc<Device>,
    geo: Program,
    composite: Program,
    ao_sample: Program,
    ao_filter: Program,
    rt_present: Program,
    screen: Resource,
    // The tracer sees the current device until it releases its registered PBO.
    tracer: rt::Tracer,
    targets: Option<Targets>,
    objects: Vec<Object>,
    object_indices: HashMap<String, usize>,
    geometry: Vec<Geometry>,
    selection: HashSet<String>,
    grid: Program,
    light_preview: light_preview::Preview,
    axis: Entry,
    revisions: rt::Revisions,
    max_samples: u32,
    last: Option<DisplayedView>,
}
fn axis() -> Object {
    let mut axis = Object {
        id: "Axis".into(),
        kind: Kind::Lines,
        size: 6.,
        material: Material {
            base_color: [1.; 4],
            ..Default::default()
        },
        ..Default::default()
    };
    for (i, rgb) in [[176., 48., 82.], [136., 194., 115.], [2., 76., 170.]]
        .iter()
        .enumerate()
    {
        let mut endpoint = [0.; 3];
        endpoint[i] = 1.;
        let color = [rgb[0] / 255., rgb[1] / 255., rgb[2] / 255., 1.];
        axis.positions.extend([[0.; 3], endpoint]);
        axis.colors.extend([color; 2]);
    }
    axis
}
impl Renderer {
    pub fn new() -> Result<Self, String> {
        Self::with_interrupt(Interrupt::default())
    }
    pub fn with_interrupt(interrupt: Interrupt) -> Result<Self, String> {
        let device = Device::open()?;
        unsafe {
            let g = &device.gl;
            let geo = Program::build(
                &device,
                include_str!("geometry.vert"),
                include_str!("geometry.frag"),
            )?;
            let composite = Program::build(
                &device,
                include_str!("screen.vert"),
                include_str!("composite.frag"),
            )?;
            let ao_sample = Program::build(
                &device,
                include_str!("screen.vert"),
                include_str!("ssao.frag"),
            )?;
            let ao_filter = Program::build(
                &device,
                include_str!("screen.vert"),
                include_str!("ssao_filter.frag"),
            )?;
            let rt_shader = concat!("#version 410 core\n", include_str!("rt_present.frag"));
            let rt_present = Program::build(&device, include_str!("screen.vert"), rt_shader)?;
            let screen = Resource::new(&device, ResourceKind::Vao);
            let grid = Program::build(
                &device,
                include_str!("grid.vert"),
                include_str!("grid.frag"),
            )?;
            let axis_object = axis();
            let light_preview = light_preview::Preview::new(&device)?;
            let axis = Entry {
                gpu: Geometry::upload(&device, &axis_object)?,
                object: axis_object,
            };
            let mut samples = 1;
            g.GetIntegerv(gl::MAX_SAMPLES, &mut samples);
            g.Enable(gl::PROGRAM_POINT_SIZE);
            g.Enable(gl::MULTISAMPLE);
            g.Disable(gl::DITHER);
            g.DepthFunc(gl::LEQUAL);
            device.check("initialize renderer")?;
            Ok(Self {
                device,
                geo,
                composite,
                ao_sample,
                ao_filter,
                rt_present,
                screen,
                tracer: rt::Tracer::new(interrupt),
                targets: None,
                objects: vec![],
                object_indices: HashMap::new(),
                geometry: vec![],
                selection: HashSet::new(),
                grid,
                light_preview,
                axis,
                revisions: Default::default(),
                max_samples: samples.max(1) as u32,
                last: None,
            })
        }
    }
    /// Transfers ownership so a file loader can release its scene buffers.
    pub fn set_objects_owned(&mut self, objects: Vec<Object>) -> Result<(), String> {
        let mut indices = HashMap::with_capacity(objects.len());
        for (index, object) in objects.iter().enumerate() {
            if indices.insert(object.id.clone(), index).is_some() {
                return Err("duplicate scene object ID".into());
            }
        }
        let geometry = objects
            .iter()
            .map(|o| unsafe { Geometry::upload(&self.device, o) })
            .collect::<Result<_, _>>()?;
        self.objects = objects;
        self.object_indices = indices;
        self.geometry = geometry;
        self.revisions.replace();
        self.last = None;
        Ok(())
    }
    pub fn set_objects(&mut self, objects: &[Object]) -> Result<(), String> {
        self.set_objects_owned(objects.to_vec())
    }
    pub fn objects(&self) -> &[Object] {
        &self.objects
    }
    pub fn object(&self, id: &str) -> Option<&Object> {
        self.object_indices
            .get(id)
            .map(|&index| &self.objects[index])
    }
    pub fn set_selection(&mut self, id: Option<String>) -> bool {
        self.set_selected_objects(id.into_iter().collect())
    }
    pub fn set_selected_objects(&mut self, ids: HashSet<String>) -> bool {
        if self.selection == ids {
            return false;
        }
        self.selection = ids;
        true
    }
    pub fn retain_selection(&mut self, keep: impl Fn(&str) -> bool) {
        self.selection.retain(|id| keep(id));
    }
    pub fn set_visible(&mut self, id: &str, visible: bool) {
        if let Some(&index) = self.object_indices.get(id) {
            let o = &mut self.objects[index];
            if o.visible == visible {
                return;
            }
            o.visible = visible;
            if o.kind == Kind::Mesh {
                self.revisions.visibility_changed();
            }
        }
    }
    pub fn set_rt_material(&mut self, id: &str, material: Option<Material>, color_override: bool) {
        if let Some(&index) = self.object_indices.get(id) {
            let o = &mut self.objects[index];
            if o.kind != Kind::Mesh {
                return;
            }
            o.rt_color_override = material.is_some() && color_override;
            o.rt_material = material;
            self.revisions.material_changed(id);
        }
    }
    pub fn set_object_display(&mut self, id: &str, display: ObjectDisplay) {
        if let Some(&index) = self.object_indices.get(id) {
            display.apply(&mut self.objects[index]);
        }
    }
    pub fn set_object_transform(&mut self, id: &str, transform: [f32; 16]) {
        if let Some(object) = self
            .objects
            .iter_mut()
            .find(|o| o.id == id && o.transform != transform)
        {
            object.transform = transform;
            if object.kind == Kind::Mesh {
                self.revisions.replace();
            }
        }
    }
    pub fn status(&self) -> &RenderStatus {
        &self.tracer.status
    }
    pub fn set_light_guide_draft(&mut self, draft: Option<LightGuideDraft>) {
        self.light_preview.draft = draft;
    }
    unsafe fn setup_geo(&self, vp: Mat4, eye: [f32; 3], mode: RenderMode, flat: bool) {
        self.geo.bind();
        if let Some(t) = &self.targets {
            self.geo.vec2("viewport", [t.w as f32, t.h as f32]);
        }
        self.geo.matrix("vp", vp);
        self.geo.vec3("eye", eye);
        self.geo.int("mode", mode as i32);
        self.geo.int("flatShade", i32::from(flat));
    }
    pub fn draw(
        &mut self,
        camera: &Camera,
        s: &Settings,
        width: u32,
        height: u32,
    ) -> Result<Vec<u8>, String> {
        if width == 0 || height == 0 {
            return Err("zero viewport extent".into());
        }
        let samples = s.msaa.clamp(1, self.max_samples);
        let (w, h) = (
            i32::try_from(width).map_err(|_| "invalid viewport width")?,
            i32::try_from(height).map_err(|_| "invalid viewport height")?,
        );
        unsafe {
            if self.targets.as_ref().map(|t| (t.w, t.h, t.samples)) != Some((w, h, samples)) {
                self.targets = Some(Targets::new(&self.device, w, h, samples)?)
            }
            let (view, proj) = camera.matrices(width, height);
            let vp = proj * view;
            let eye = view.inverse().w_axis.truncate().to_array();
            let observing = camera.canvas_2d();
            let arrows = s.show_line_arrows.then_some(s.line_arrows);
            let rt = self.tracer.tick(
                &self.device,
                &self.objects,
                &self.revisions,
                camera,
                s,
                [width, height],
                view,
                proj,
            );
            let g = &self.device.gl;
            g.Disable(gl::BLEND);
            g.Disable(gl::CULL_FACE);
            g.Disable(gl::SCISSOR_TEST);
            let ao_view = s.mode == RenderMode::AmbientOcclusion && rt.is_none();
            let meshes = || {
                self.objects
                    .iter()
                    .zip(&self.geometry)
                    .filter(|(o, _)| o.visible && o.kind == Kind::Mesh)
            };
            let use_ao = rt.is_none()
                && (ao_view
                    || (s.ssao && matches!(s.mode, RenderMode::Shaded | RenderMode::Textured)))
                && meshes().next().is_some();
            if use_ao {
                let t = self.targets.as_mut().unwrap();
                if t.ao.is_none() {
                    t.ao = Some(ssao::AoTargets::new(&self.device, w, h, t.pick_depth)?);
                }
                let ao = t.ao.as_ref().unwrap();
                g.Viewport(0, 0, w, h);
                ao.begin_geometry(g);
                self.geo.bind();
                self.geo.matrix("vp", vp);
                self.geo.matrix("view", view);
                self.geo.int("flatShade", i32::from(s.flat_shading));
                self.geo.int("passId", 4);
                for (o, geo) in meshes() {
                    geo.draw(&self.geo, o, false, s.force_double_sided, None);
                }
                ao.evaluate(g, &self.ao_sample, &self.ao_filter, self.screen.id, proj, s);
                // Geometry material textures use units 0 through 4.
                g.ActiveTexture(gl::TEXTURE5);
                g.BindTexture(gl::TEXTURE_2D, ao.filtered());
            }
            let t = self.targets.as_ref().unwrap();
            t.begin(g, s.background);
            g.DrawBuffer(gl::COLOR_ATTACHMENT0);
            g.DepthMask(gl::TRUE);
            let wire = s.mode == RenderMode::Wireframe && rt.is_none();
            if let Some(tex) = rt {
                g.Disable(gl::DEPTH_TEST);
                self.rt_present.bind();
                self.rt_present.vec4("u_Background", s.background);
                self.rt_present.float("u_Exposure", s.exposure);
                self.rt_present.int("u_Texture", 0);
                g.ActiveTexture(gl::TEXTURE0);
                g.BindTexture(gl::TEXTURE_2D, tex);
                g.BindVertexArray(self.screen.id);
                g.DrawArrays(gl::TRIANGLES, 0, 3);
            }
            g.Enable(gl::DEPTH_TEST);
            self.setup_geo(vp, eye, s.mode, s.flat_shading);
            self.geo.int("screenAO", 5);
            self.geo
                .int("aoMode", if ao_view { 2 } else { i32::from(use_ao) });
            if rt.is_some() {
                g.DrawBuffer(gl::NONE);
                self.geo.int("passId", 3);
                for (o, geo) in self.objects.iter().zip(&self.geometry) {
                    let m = o.rt_material.as_ref().unwrap_or(&o.material);
                    if o.visible
                        && o.kind == Kind::Mesh
                        && m.transmission <= 0.001
                        && !m.alpha_mode.eq_ignore_ascii_case("BLEND")
                        && m.base_color[3] >= 0.99
                    {
                        // OptiX intersects both sides, including dielectric exits.
                        geo.draw(&self.geo, o, false, true, None);
                    }
                }
                g.DrawBuffer(gl::COLOR_ATTACHMENT0);
            }
            self.geo.int("passId", 0);
            for (o, geo) in self.objects.iter().zip(&self.geometry) {
                if o.visible_in(observing)
                    && !geo.transparent
                    && !(rt.is_some() && o.kind == Kind::Mesh)
                {
                    geo.draw(&self.geo, o, wire, s.force_double_sided, arrows)
                }
            }
            g.DepthMask(gl::FALSE);
            if s.show_grid {
                grid::draw(
                    g,
                    &self.grid,
                    self.screen.id,
                    vp,
                    eye.into(),
                    camera.preset,
                    [w as f32, h as f32],
                    s,
                );
                self.geo.bind();
            }
            if s.show_axis {
                self.axis.object.transform =
                    Mat4::from_scale(Vec3::splat(s.axis_length)).to_cols_array();
                self.axis
                    .gpu
                    .draw(&self.geo, &self.axis.object, false, false, None);
            }
            g.Enable(gl::BLEND);
            let outputs = [gl::NONE, gl::COLOR_ATTACHMENT1, gl::COLOR_ATTACHMENT2];
            g.DrawBuffers(3, outputs.as_ptr());
            g.BlendFunci(1, gl::ONE, gl::ONE);
            g.BlendFunci(2, gl::ZERO, gl::ONE_MINUS_SRC_COLOR);
            self.geo.int("passId", 1);
            for (o, geo) in self.objects.iter().zip(&self.geometry) {
                if o.visible_in(observing)
                    && geo.transparent
                    && !(rt.is_some() && o.kind == Kind::Mesh)
                {
                    geo.draw(&self.geo, o, wire, s.force_double_sided, arrows)
                }
            }
            g.PolygonMode(gl::FRONT_AND_BACK, gl::FILL);
            g.Disable(gl::BLEND);
            g.DepthMask(gl::TRUE);
            g.Disable(gl::DEPTH_TEST);
            g.Disable(gl::CULL_FACE);
            t.resolve(g);
            let force_double_sided = s.force_double_sided || rt.is_some();
            let displayed = DisplayedView {
                vp,
                view,
                eye,
                observing,
                force_double_sided,
                arrows,
                far: camera.far,
                crop: camera.observation_crop([width, height]),
            };
            let show_selection = self.render_selection_mask(t, &displayed);
            g.BindFramebuffer(gl::FRAMEBUFFER, t.final_fbo.id);
            g.DrawBuffer(gl::COLOR_ATTACHMENT0);
            self.composite.bind();
            let camera_frame = camera
                .observation_frame([width, height])
                .unwrap_or_default();
            self.composite.vec4("cameraRect", camera_frame.bounds);
            self.composite
                .float("cameraBorder", camera_frame.border_width);
            self.composite
                .int("showSelection", i32::from(show_selection));
            self.composite.int("selectionTex", 3);
            for (i, name) in ["opaqueTex", "accumTex", "revealTex"].iter().enumerate() {
                self.composite.int(name, i as i32);
                g.ActiveTexture(gl::TEXTURE0 + i as u32);
                g.BindTexture(gl::TEXTURE_2D, t.surfaces[i].id);
            }
            if show_selection {
                g.ActiveTexture(gl::TEXTURE3);
                g.BindTexture(gl::TEXTURE_2D, t.pick_color.id);
            }
            g.BindVertexArray(self.screen.id);
            g.DrawArrays(gl::TRIANGLES, 0, 3);
            self.light_preview.draw(
                &self.device,
                &self.objects,
                self.revisions.bounds,
                s,
                vp,
                [w as f32, h as f32],
                camera_frame,
            )?;
            let frame = t.read(g);
            self.device.check("draw scene")?;
            self.last = Some(displayed);
            Ok(frame)
        }
    }
}
impl RenderBackend for Renderer {
    fn set_objects(&mut self, objs: &[Object]) -> Result<(), String> {
        Renderer::set_objects(self, objs)
    }
    fn set_visible(&mut self, id: &str, visible: bool) {
        Renderer::set_visible(self, id, visible)
    }
    fn set_rt_material(&mut self, id: &str, material: Option<Material>, color_override: bool) {
        Renderer::set_rt_material(self, id, material, color_override)
    }
    fn draw(&mut self, c: &Camera, s: &Settings, w: u32, h: u32) -> Result<Vec<u8>, String> {
        Renderer::draw(self, c, s, w, h)
    }
    fn pick(&self, x: u32, y: u32) -> Option<String> {
        Renderer::pick(self, x, y)
    }
    fn status(&self) -> &RenderStatus {
        Renderer::status(self)
    }
}
