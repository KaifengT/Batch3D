use glam::{Mat4, Vec3};

pub(crate) const WARM_WHITE: [u8; 3] = [255, 247, 230];

pub fn srgb_to_linear(rgb: [f32; 3]) -> [f32; 3] {
    rgb.map(|v| {
        if v <= 0.04045 {
            v / 12.92
        } else {
            ((v + 0.055) / 1.055).powf(2.4)
        }
    })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Kind {
    #[default]
    Mesh,
    Lines,
    Points,
}

#[derive(Debug, Clone)]
pub struct Texture {
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<u8>,
}

#[derive(Debug, Clone)]
pub struct Material {
    pub base_color: [f32; 4],
    pub metallic: f32,
    pub roughness: f32,
    /// Weight of dielectric specular highlights, independent of roughness.
    pub glossiness: f32,
    pub transmission: f32,
    pub ior: f32,
    pub emission_color: [f32; 3],
    pub emission_strength: f32,
    pub alpha_mode: String,
    pub alpha_cutoff: f32,
    pub double_sided: bool,
    pub texture: Option<Texture>,
    pub metallic_roughness_texture: Option<Texture>,
    pub emission_texture: Option<Texture>,
    pub normal_texture: Option<Texture>,
    pub occlusion_texture: Option<Texture>,
    pub nearest: bool,
}
impl Default for Material {
    fn default() -> Self {
        let [r, g, b] = srgb_to_linear(WARM_WHITE.map(|v| f32::from(v) / 255.));
        Self {
            base_color: [r, g, b, 1.],
            metallic: 0.,
            roughness: 1.,
            glossiness: 0.1,
            transmission: 0.,
            ior: 1.5,
            emission_color: [0.; 3],
            emission_strength: 0.,
            alpha_mode: "OPAQUE".into(),
            alpha_cutoff: 0.5,
            double_sided: true,
            texture: None,
            metallic_roughness_texture: None,
            emission_texture: None,
            normal_texture: None,
            occlusion_texture: None,
            nearest: false,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ObjectDisplay {
    pub size: f32,
}

impl ObjectDisplay {
    pub fn apply(self, object: &mut Object) {
        if self.size.is_finite() && self.size > 0. {
            object.size = self.size;
        }
    }
}

#[derive(Debug, Clone)]
pub struct Object {
    pub id: String,
    pub kind: Kind,
    pub positions: Vec<[f32; 3]>,
    pub normals: Vec<[f32; 3]>,
    pub colors: Vec<[f32; 4]>,
    pub uv: Vec<[f32; 2]>,
    pub indices: Vec<u32>,
    pub material: Material,
    pub rt_material: Option<Material>,
    pub rt_color_override: bool,
    pub size: f32,
    pub visible: bool,
    /// Calibration frustums are only drawn when looking at the scene in 3D.
    pub camera_guide: bool,
    /// World transform, column major.
    pub transform: [f32; 16],
}
impl Default for Object {
    fn default() -> Self {
        Self {
            id: String::new(),
            kind: Kind::Mesh,
            positions: vec![],
            normals: vec![],
            colors: vec![],
            uv: vec![],
            indices: vec![],
            material: Material::default(),
            rt_material: None,
            rt_color_override: false,
            size: 1.,
            visible: true,
            camera_guide: false,
            transform: Mat4::IDENTITY.to_cols_array(),
        }
    }
}
impl Object {
    pub fn display(&self) -> ObjectDisplay {
        ObjectDisplay { size: self.size }
    }

    pub(crate) fn visible_in(&self, camera_observation: bool) -> bool {
        self.visible && !(camera_observation && self.camera_guide)
    }

    pub(crate) fn validate(&self) -> Result<(), String> {
        let count = self.positions.len();
        let fail = |s: &str| Err(format!("{}: {s}", self.id));
        if self.indices.len().max(count) > i32::MAX as usize {
            return fail("too many vertices");
        }
        for n in [self.normals.len(), self.colors.len(), self.uv.len()] {
            if n != 0 && n != count {
                return fail("vertex attribute lengths differ");
            }
        }
        if self.indices.iter().any(|i| *i as usize >= count) {
            return fail("index outside vertex buffer");
        }
        let elements = if self.indices.is_empty() {
            count
        } else {
            self.indices.len()
        };
        if (self.kind == Kind::Mesh && elements % 3 != 0)
            || (self.kind == Kind::Lines && elements % 2 != 0)
        {
            return fail("incomplete triangle or line");
        }
        for t in [
            &self.material.texture,
            &self.material.metallic_roughness_texture,
            &self.material.emission_texture,
            &self.material.normal_texture,
            &self.material.occlusion_texture,
        ]
        .into_iter()
        .flatten()
        {
            let bytes = (t.width as usize)
                .checked_mul(t.height as usize)
                .and_then(|x| x.checked_mul(4));
            if t.width == 0 || t.height == 0 || bytes != Some(t.rgba.len()) {
                return fail("invalid RGBA texture");
            }
        }
        Ok(())
    }
}

pub(crate) fn world_bounds<'a>(objects: impl Iterator<Item = &'a Object>) -> Option<(Vec3, f32)> {
    let mut min = Vec3::splat(f32::INFINITY);
    let mut max = -min;
    for object in objects {
        let model = Mat4::from_cols_array(&object.transform);
        for p in &object.positions {
            let p = model.transform_point3((*p).into());
            if p.is_finite() {
                min = min.min(p);
                max = max.max(p)
            }
        }
    }
    min.is_finite()
        .then(|| ((min + max) * 0.5, (max - min).length() * 0.5))
}
