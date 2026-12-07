use crate::{
    gl,
    gpu::{alloc_texture, Device, Resource, ResourceKind},
    srgb_to_linear, Camera, Kind, Object, Settings,
};
use batch3d_optix as rt;
use glam::{Mat4, Vec3};
use std::{
    path::{Path, PathBuf},
    ptr,
    rc::Rc,
    time::{Duration, Instant},
};

#[derive(Default, Debug, Clone)]
pub struct RenderStatus {
    pub samples: u32,
    pub effective_rt: bool,
    pub reason: Option<String>,
}
#[derive(Default)]
pub(crate) struct Revisions {
    update: u64,
    geometry: u64,
    pub(crate) bounds: u64,
    materials: std::collections::HashMap<String, u64>,
}
impl Revisions {
    pub fn replace(&mut self) {
        self.visibility_changed();
        self.geometry = self.update;
        self.materials.clear();
    }
    pub fn visibility_changed(&mut self) {
        self.update = self.update.wrapping_add(1);
        self.bounds = self.update;
    }
    pub fn material_changed(&mut self, id: &str) {
        self.update = self.update.wrapping_add(1);
        self.materials.insert(id.into(), self.update);
    }
}

/// Texture coordinates in scene files use the GL convention. The GPU shader
/// flips V on lookup. OptiX reads the top-down byte image using these UVs.
struct Attributes {
    uv: Vec<[f32; 2]>,
    colors: Vec<[f32; 4]>,
    generated_indices: Vec<u32>,
}
fn attributes(scene: &[Object]) -> Vec<Attributes> {
    scene
        .iter()
        .map(|o| Attributes {
            uv: if o.kind == Kind::Mesh {
                o.uv.iter().map(|v| [v[0], 1. - v[1]]).collect()
            } else {
                vec![]
            },
            colors: if o.kind == Kind::Mesh {
                o.colors
                    .iter()
                    .map(|&[r, g, b, a]| {
                        let [r, g, b] = srgb_to_linear([r, g, b]);
                        [r, g, b, a]
                    })
                    .collect()
            } else {
                vec![]
            },
            generated_indices: if o.kind == Kind::Mesh && o.indices.is_empty() {
                (0..o.positions.len() as u32).collect()
            } else {
                vec![]
            },
        })
        .collect()
}
fn sync(
    plugin: &mut rt::Optix,
    scene: &[Object],
    attrs: &[Attributes],
    revisions: &Revisions,
) -> Result<(), String> {
    fn tex(t: Option<&crate::Texture>) -> Option<rt::Texture<'_>> {
        t.map(|t| rt::Texture {
            width: t.width,
            height: t.height,
            rgba: &t.rgba,
        })
    }
    let meshes: Vec<_> = scene
        .iter()
        .zip(attrs)
        .filter(|(o, _)| o.visible && o.kind == Kind::Mesh && !o.positions.is_empty())
        .map(|(o, a)| {
            let m = o.rt_material.as_ref().unwrap_or(&o.material);
            let mut base = m.base_color;
            // The worker emits glTF material factors in linear color. RT-only
            // editor colors are converted to linear by the scene decoder.
            for c in &mut base {
                *c = c.clamp(0., 1.)
            }
            let material = rt::Material {
                base_color: base,
                metallic: m.metallic,
                roughness: m.roughness,
                glossiness: m.glossiness,
                transmission: m.transmission,
                ior: m.ior,
                alpha_cutoff: m.alpha_cutoff,
                alpha_mode: if m.alpha_mode.eq_ignore_ascii_case("MASK") {
                    1
                } else if m.alpha_mode.eq_ignore_ascii_case("BLEND") {
                    2
                } else {
                    0
                },
                emission_color: m.emission_color,
                emission_strength: m.emission_strength,
                double_sided: m.double_sided,
                ignore_vertex_rgb: o.rt_color_override,
                base_texture: tex(m.texture.as_ref()),
                mr_texture: tex(m.metallic_roughness_texture.as_ref()),
                emission_texture: tex(m.emission_texture.as_ref()),
            };
            rt::Mesh {
                id: &o.id,
                geometry_revision: revisions.geometry,
                material_revision: revisions
                    .materials
                    .get(&o.id)
                    .copied()
                    .unwrap_or(revisions.geometry),
                instance_revision: revisions.geometry,
                positions: &o.positions,
                normals: &o.normals,
                colors: &a.colors,
                uv: &a.uv,
                indices: if o.indices.is_empty() {
                    &a.generated_indices
                } else {
                    &o.indices
                },
                transform: Mat4::from_cols_array(&o.transform)
                    .transpose()
                    .to_cols_array(),
                material,
            }
        })
        .collect();
    plugin.sync_scene(&meshes)
}
fn load() -> Result<rt::Optix, String> {
    let executable = std::env::current_exe().map_err(|e| e.to_string())?;
    let dir = executable.parent().unwrap_or(Path::new("."));
    let dirs = match std::env::var_os("BATCH3D_OPTIX_DIR") {
        Some(d) => vec![PathBuf::from(d)],
        None => vec![dir.join("optix"), dir.to_owned()],
    };
    for dir in &dirs {
        let dll = dir.join("batch3d_optix.dll");
        let ptx = dir.join("pathtracer.ptx");
        if dll.is_file() && ptx.is_file() {
            return rt::Optix::open(&dll, &ptx);
        }
    }
    Err(if cfg!(windows) {
        format!(
            "Optional OptiX plugin or PTX missing in {}",
            dirs[0].display()
        )
    } else {
        "OptiX requires Windows x64 and a compatible NVIDIA GPU".into()
    })
}
#[derive(PartialEq)]
struct Key {
    view: Mat4,
    projection: Mat4,
    orthographic: bool,
    size: [u32; 2],
    scene: u64,
    bounces: u32,
    flat: bool,
    studio: bool,
    environment: [f32; 3],
    lights: Vec<u32>,
}
pub(crate) fn lighting_bounds(objects: &[Object]) -> (Vec3, f32) {
    crate::scene::world_bounds(objects.iter().filter(|o| o.visible && o.kind == Kind::Mesh))
        .filter(|(center, radius)| center.is_finite() && radius.is_finite())
        .map(|(center, radius)| (center, radius.clamp(0.001, f32::MAX.sqrt() / 6.)))
        .unwrap_or((Vec3::ZERO, 1.))
}
pub(crate) fn studio_lights(center: Vec3, radius: f32) -> impl Iterator<Item = rt::Light> {
    [
        ([-2.5, -3.5, 4.0], 28., 0.8),
        ([3., -1.5, 2.], 12., 1.25),
        ([0.5, 3., 3.5], 22., 0.65),
    ]
    .into_iter()
    .map(move |(offset, power, spread)| rt::Light {
        kind: 1,
        position: (center + Vec3::from(offset) * radius).to_array(),
        color: srgb_to_linear(crate::scene::WARM_WHITE.map(|value| f32::from(value) / 255.)),
        intensity: power * radius * radius,
        radius: spread * radius,
        ..Default::default()
    })
}
pub(crate) fn lights_key<'a>(lights: impl IntoIterator<Item = &'a rt::Light>) -> Vec<u32> {
    let mut values = Vec::new();
    for l in lights {
        values.extend([l.kind, l.two_sided]);
        for v in [l.position, l.direction, l.color, l.axis_u, l.axis_v] {
            values.extend(v.map(f32::to_bits))
        }
        values.extend(
            [
                l.intensity,
                l.radius,
                l.width,
                l.height,
                l.inner_angle,
                l.outer_angle,
            ]
            .map(f32::to_bits),
        );
    }
    values
}
struct Output {
    pbo: Resource,
    texture: Resource,
    size: [u32; 2],
}
#[derive(Clone, Default)]
pub struct Interrupt(std::sync::Arc<std::sync::Mutex<Option<rt::Cancellation>>>);
impl Interrupt {
    /// Safe to use from the UI thread while a GPU sample is in progress.
    pub fn cancel(&self) {
        if let Some(token) = self.0.lock().unwrap_or_else(|e| e.into_inner()).as_ref() {
            token.cancel()
        }
    }
    fn set(&self, token: Option<rt::Cancellation>) {
        *self.0.lock().unwrap_or_else(|e| e.into_inner()) = token;
    }
}
pub(crate) struct Tracer {
    // Unregister before the GL buffer is released.
    plugin: Option<rt::Optix>,
    output: Option<Output>,
    key: Option<Key>,
    uploaded: Option<u64>,
    studio: Vec<rt::Light>,
    attributes: Vec<Attributes>,
    geometry_revision: Option<u64>,
    bounds_revision: Option<u64>,
    since: Instant,
    presented: Option<(u32, bool)>,
    pub status: RenderStatus,
    interrupt: Interrupt,
}
impl Tracer {
    pub fn new(interrupt: Interrupt) -> Self {
        Self {
            plugin: None,
            output: None,
            key: None,
            uploaded: None,
            studio: Vec::new(),
            attributes: vec![],
            geometry_revision: None,
            bounds_revision: None,
            since: Instant::now(),
            presented: None,
            status: RenderStatus::default(),
            interrupt,
        }
    }
    fn release(&mut self) {
        self.interrupt.set(None);
        if let Some(mut p) = self.plugin.take() {
            let _ = p.unregister_output();
        }
        self.output = None;
        self.uploaded = None;
        self.attributes.clear();
        self.geometry_revision = None;
        self.bounds_revision = None;
        self.key = None;
        self.presented = None;
    }
    pub unsafe fn tick(
        &mut self,
        d: &Rc<Device>,
        scene: &[Object],
        revisions: &Revisions,
        c: &Camera,
        s: &Settings,
        size: [u32; 2],
        view: Mat4,
        proj: Mat4,
    ) -> Option<u32> {
        if !s.pathtrace {
            if self.key.is_some() || self.status.reason.is_some() {
                self.release();
                self.status = RenderStatus::default()
            }
            return None;
        }
        if self.status.reason.is_some() {
            return None;
        }
        let environment = s.environment.radiance();
        let key = Key {
            view,
            projection: proj,
            orthographic: c.orthographic,
            size,
            scene: revisions.update,
            bounces: s.max_bounces,
            flat: s.flat_shading,
            studio: s.studio_lights,
            environment,
            lights: lights_key(s.enabled_lights()),
        };
        if self.key.as_ref() != Some(&key) {
            self.key = Some(key);
            self.since = Instant::now();
            self.status.samples = 0;
            self.status.effective_rt = false;
            self.presented = None;
        }
        if self.since.elapsed() < Duration::from_millis(200) {
            return None;
        }
        let mut render = || -> Result<Option<u32>, String> {
            if self.plugin.is_none() {
                let plugin = load()?;
                self.interrupt.set(Some(plugin.cancellation()));
                self.plugin = Some(plugin);
            }
            let plugin = self.plugin.as_mut().unwrap();
            if self.geometry_revision != Some(revisions.geometry) {
                self.attributes = attributes(scene);
                self.geometry_revision = Some(revisions.geometry);
            }
            if self.uploaded != Some(revisions.update) {
                sync(plugin, scene, &self.attributes, revisions)?;
                self.uploaded = Some(revisions.update);
            }
            if self.bounds_revision != Some(revisions.bounds) {
                let (center, radius) = lighting_bounds(scene);
                self.studio = studio_lights(center, radius).collect();
                self.bounds_revision = Some(revisions.bounds);
            }
            let g = &d.gl;
            if self.output.as_ref().map(|o| o.size) != Some(size) {
                plugin.unregister_output()?;
                let pbo = Resource::new(d, ResourceKind::Buffer);
                g.BindBuffer(gl::PIXEL_UNPACK_BUFFER, pbo.id);
                g.BufferData(
                    gl::PIXEL_UNPACK_BUFFER,
                    size[0] as isize * size[1] as isize * 16,
                    ptr::null(),
                    gl::STREAM_DRAW,
                );
                g.BindBuffer(gl::PIXEL_UNPACK_BUFFER, 0);
                let texture = alloc_texture(
                    d,
                    size[0] as i32,
                    size[1] as i32,
                    gl::RGBA32F,
                    gl::RGBA,
                    gl::FLOAT,
                    ptr::null(),
                    gl::NEAREST,
                );
                d.check("allocate OptiX output")?;
                self.output = Some(Output { pbo, texture, size });
            }
            let output = self.output.as_ref().unwrap();
            if self.status.samples < s.max_samples.clamp(1, 16384) {
                let cam = rt::Camera {
                    width: size[0],
                    height: size[1],
                    max_bounces: s.max_bounces.clamp(1, 32),
                    orthographic: c.orthographic.into(),
                    flat_shading: s.flat_shading.into(),
                    inverse_view_projection: (proj * view).inverse().transpose().to_cols_array(),
                    position: view.inverse().w_axis.truncate().to_array(),
                    environment,
                };
                let mut lights = Vec::with_capacity(s.lights.len() + 3);
                if s.studio_lights {
                    lights.extend_from_slice(&self.studio)
                }
                lights.extend(s.enabled_lights().copied());
                self.status.samples = plugin.render(&cam, &lights, self.status.samples == 0)?;
                if self.status.samples == 0 {
                    self.presented = None;
                    return Ok(None);
                }
            }
            let stamp = (self.status.samples, s.denoise);
            if self.presented != Some(stamp) {
                plugin.present(output.pbo.id, size[0], size[1], s.denoise)?;
                g.BindBuffer(gl::PIXEL_UNPACK_BUFFER, output.pbo.id);
                g.BindTexture(gl::TEXTURE_2D, output.texture.id);
                g.TexSubImage2D(
                    gl::TEXTURE_2D,
                    0,
                    0,
                    0,
                    size[0] as i32,
                    size[1] as i32,
                    gl::RGBA,
                    gl::FLOAT,
                    ptr::null(),
                );
                g.BindBuffer(gl::PIXEL_UNPACK_BUFFER, 0);
                d.check("present OptiX output")?;
                self.presented = Some(stamp);
            }
            Ok(Some(output.texture.id))
        };
        match render() {
            Ok(t) => {
                self.status.effective_rt = t.is_some();
                t
            }
            Err(e) => {
                self.release();
                self.status = RenderStatus {
                    reason: Some(e),
                    ..Default::default()
                };
                None
            }
        }
    }
}
impl Drop for Tracer {
    fn drop(&mut self) {
        self.release()
    }
}
