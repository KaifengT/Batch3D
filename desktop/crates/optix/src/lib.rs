//! Optional OptiX 9 backend. Opening the plugin is explicit so raster works
//! on systems without an NVIDIA driver. Keep this object on the GL thread.
use std::ffi::{CString, c_char};
use std::path::Path;

#[derive(Clone, Copy, Debug)]
pub struct Texture<'a> {
    pub width: u32,
    pub height: u32,
    pub rgba: &'a [u8],
}

#[derive(Clone, Copy, Debug)]
pub struct Material<'a> {
    pub base_color: [f32; 4],
    pub metallic: f32,
    pub roughness: f32,
    /// Strength of opaque dielectric highlights, independent of roughness.
    pub glossiness: f32,
    pub transmission: f32,
    pub ior: f32,
    pub alpha_cutoff: f32,
    pub alpha_mode: u32,
    pub emission_color: [f32; 3],
    pub emission_strength: f32,
    pub double_sided: bool,
    /// An explicit base-color override replaces vertex/texture RGB. Their alpha still controls coverage.
    pub ignore_vertex_rgb: bool,
    pub base_texture: Option<Texture<'a>>,
    pub mr_texture: Option<Texture<'a>>,
    pub emission_texture: Option<Texture<'a>>,
}
impl Default for Material<'_> {
    fn default() -> Self {
        Self {
            base_color: [1., 0.930_110_9, 0.791_297_9, 1.], // sRGB #FFF7E6 in linear light
            metallic: 0.,
            roughness: 1.,
            glossiness: 0.1,
            transmission: 0.,
            ior: 1.5,
            alpha_cutoff: 0.5,
            alpha_mode: 0,
            emission_color: [0.; 3],
            emission_strength: 0.,
            double_sided: false,
            ignore_vertex_rgb: false,
            base_texture: None,
            mr_texture: None,
            emission_texture: None,
        }
    }
}

pub struct Mesh<'a> {
    pub id: &'a str,
    pub geometry_revision: u64,
    pub material_revision: u64,
    pub instance_revision: u64,
    pub positions: &'a [[f32; 3]],
    pub normals: &'a [[f32; 3]],
    pub colors: &'a [[f32; 4]],
    pub uv: &'a [[f32; 2]],
    pub indices: &'a [u32],
    pub transform: [f32; 16],
    pub material: Material<'a>,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Camera {
    pub width: u32,
    pub height: u32,
    pub max_bounces: u32,
    pub orthographic: u32,
    pub flat_shading: u32,
    pub inverse_view_projection: [f32; 16],
    pub position: [f32; 3],
    pub environment: [f32; 3],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(default)]
pub struct Light {
    pub kind: u32,
    pub direction: [f32; 3],
    pub position: [f32; 3],
    pub color: [f32; 3],
    pub axis_u: [f32; 3],
    pub axis_v: [f32; 3],
    pub intensity: f32,
    pub radius: f32,
    pub width: f32,
    pub height: f32,
    pub inner_angle: f32,
    pub outer_angle: f32,
    pub two_sided: u32,
}
impl Default for Light {
    fn default() -> Self {
        Self {
            kind: 0,
            direction: [0., 0., -1.],
            position: [0.; 3],
            color: [1.; 3],
            axis_u: [1., 0., 0.],
            axis_v: [0., 1., 0.],
            intensity: 1.,
            radius: 0.,
            width: 1.,
            height: 1.,
            inner_angle: 20.,
            outer_angle: 30.,
            two_sided: 0,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct RawTexture {
    rgba: *const u8,
    width: u32,
    height: u32,
}
impl RawTexture {
    fn checked(value: Option<Texture<'_>>) -> Result<Self, String> {
        let Some(t) = value else {
            return Ok(Self::default());
        };
        if !(1..=32768).contains(&t.width)
            || !(1..=32768).contains(&t.height)
            || u64::from(t.width) * u64::from(t.height) * 4 != t.rgba.len() as u64
        {
            return Err("OptiX texture must contain width × height × 4 RGBA8 bytes".into());
        }
        Ok(Self {
            rgba: t.rgba.as_ptr(),
            width: t.width,
            height: t.height,
        })
    }
}
#[repr(C)]
struct RawMaterial {
    base_color: [f32; 4],
    metallic: f32,
    roughness: f32,
    glossiness: f32,
    transmission: f32,
    ior: f32,
    alpha_cutoff: f32,
    alpha_mode: u32,
    emission_color: [f32; 3],
    emission_strength: f32,
    double_sided: u32,
    ignore_vertex_rgb: u32,
    base_texture: RawTexture,
    mr_texture: RawTexture,
    emission_texture: RawTexture,
}
#[repr(C)]
struct RawMesh {
    id: *const c_char,
    geometry_revision: u64,
    material_revision: u64,
    instance_revision: u64,
    positions: *const f32,
    normals: *const f32,
    colors: *const f32,
    uv: *const f32,
    indices: *const u32,
    vertices: u32,
    triangles: u32,
    transform: [f32; 16],
    material: RawMaterial,
}
impl RawMesh {
    fn checked(m: &Mesh<'_>, id: &CString) -> Result<Self, String> {
        if m.positions.is_empty() || m.indices.is_empty() || m.indices.len() % 3 != 0 {
            return Err(format!("{} needs triangle indices and vertices", m.id));
        }
        for count in [m.normals.len(), m.colors.len(), m.uv.len()] {
            if count != 0 && count != m.positions.len() {
                return Err(format!("{} has inconsistent vertex attributes", m.id));
            }
        }
        fn optional<const N: usize>(s: &[[f32; N]]) -> *const f32 {
            if s.is_empty() {
                std::ptr::null()
            } else {
                s.as_ptr().cast()
            }
        }
        let a = m.material;
        Ok(Self {
            id: id.as_ptr(),
            geometry_revision: m.geometry_revision,
            instance_revision: m.instance_revision,
            material_revision: m.material_revision,
            positions: m.positions.as_ptr().cast(),
            normals: optional(m.normals),
            colors: optional(m.colors),
            uv: optional(m.uv),
            indices: m.indices.as_ptr(),
            vertices: m
                .positions
                .len()
                .try_into()
                .map_err(|_| "Too many vertices")?,
            triangles: (m.indices.len() / 3)
                .try_into()
                .map_err(|_| "Too many triangles")?,
            transform: m.transform,
            material: RawMaterial {
                base_color: a.base_color,
                metallic: a.metallic,
                roughness: a.roughness,
                glossiness: a.glossiness,
                transmission: a.transmission,
                ior: a.ior,
                alpha_cutoff: a.alpha_cutoff,
                alpha_mode: a.alpha_mode,
                emission_color: a.emission_color,
                emission_strength: a.emission_strength,
                double_sided: a.double_sided.into(),
                ignore_vertex_rgb: a.ignore_vertex_rgb.into(),
                base_texture: RawTexture::checked(a.base_texture)?,
                mr_texture: RawTexture::checked(a.mr_texture)?,
                emission_texture: RawTexture::checked(a.emission_texture)?,
            },
        })
    }
}

#[cfg(windows)]
mod windows;
#[cfg(windows)]
pub use windows::{Cancellation, Optix};

#[cfg(not(windows))]
pub struct Optix;
#[cfg(not(windows))]
#[derive(Clone)]
pub struct Cancellation;
#[cfg(not(windows))]
impl Cancellation {
    pub fn cancel(&self) {}
}
#[cfg(not(windows))]
impl Optix {
    pub fn open(_: &Path, _: &Path) -> Result<Self, String> {
        Err("OptiX plugin requires Windows x64".into())
    }
    pub fn sync_scene(&mut self, _: &[Mesh<'_>]) -> Result<(), String> {
        Err("OptiX unavailable".into())
    }
    pub fn render(&mut self, _: &Camera, _: &[Light], _: bool) -> Result<u32, String> {
        Err("OptiX unavailable".into())
    }
    pub fn present(&mut self, _: u32, _: u32, _: u32, _: bool) -> Result<(), String> {
        Err("OptiX unavailable".into())
    }
    pub fn cancel(&self) {}
    pub fn cancellation(&self) -> Cancellation {
        Cancellation
    }
    pub fn unregister_output(&mut self) -> Result<(), String> {
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[cfg(target_pointer_width = "64")]
    fn layouts_match_plugin_abi() {
        assert_eq!(std::mem::size_of::<Camera>(), 108);
        assert_eq!(std::mem::size_of::<Light>(), 92);
        assert_eq!(std::mem::size_of::<RawMaterial>(), 120);
        assert_eq!(std::mem::offset_of!(RawMaterial, glossiness), 24);
        assert_eq!(std::mem::size_of::<RawMesh>(), 264);
        assert_eq!(std::mem::offset_of!(RawMesh, material), 144);
    }

    #[test]
    fn reject_truncated_texture_before_ffi() {
        assert!(
            RawTexture::checked(Some(Texture {
                width: 4,
                height: 3,
                rgba: &[0; 47]
            }))
            .is_err()
        );
        assert!(
            RawTexture::checked(Some(Texture {
                width: 4,
                height: 3,
                rgba: &[0; 48]
            }))
            .is_ok()
        );
    }

    #[test]
    fn missing_plugin_is_recoverable() {
        let dll = Path::new("missing-batch3d-test-plugin.invalid");
        assert!(Optix::open(dll, Path::new("pathtracer.ptx")).is_err());
    }
}
