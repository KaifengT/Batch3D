use crate::{
    camera::ObservationFrame,
    gpu::{Device, Geometry, Program},
    rt, Kind, Light, Object, Settings,
};
use glam::{Mat4, Vec3};
use std::{f32::consts::TAU, rc::Rc};

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct LightSource {
    pub name: String,
    pub enabled: bool,
    pub light: Light,
}

impl Settings {
    pub(crate) fn enabled_lights(&self) -> impl Iterator<Item = &Light> {
        self.lights
            .iter()
            .filter(|source| source.enabled)
            .map(|source| &source.light)
    }
}

/// The dialog draft affects guides only. The committed lights power OptiX.
#[derive(Default)]
pub struct LightGuideDraft {
    pub enabled: bool,
    pub studio: bool,
    pub lights: Vec<Light>,
}

#[derive(PartialEq)]
struct Key {
    bounds_revision: u64,
    studio: bool,
    lights: Vec<u32>,
}

pub(crate) struct Preview {
    program: Program,
    pub draft: Option<LightGuideDraft>,
    key: Option<Key>,
    geometry: Option<(Object, Geometry)>,
}

impl Preview {
    pub unsafe fn new(device: &Rc<Device>) -> Result<Self, String> {
        Ok(Self {
            program: Program::build(
                device,
                include_str!("geometry.vert"),
                include_str!("light_preview.frag"),
            )?,
            draft: None,
            key: None,
            geometry: None,
        })
    }

    pub unsafe fn draw(
        &mut self,
        device: &Rc<Device>,
        scene: &[Object],
        bounds_revision: u64,
        settings: &Settings,
        vp: Mat4,
        viewport: [f32; 2],
        camera_frame: ObservationFrame,
    ) -> Result<(), String> {
        let (enabled, studio) = self
            .draft
            .as_ref()
            .map(|draft| (draft.enabled, draft.studio))
            .unwrap_or((settings.light_guides, settings.studio_lights));
        if !enabled || !settings.pathtrace {
            return Ok(());
        }
        let user_lights = || {
            self.draft
                .iter()
                .flat_map(|draft| &draft.lights)
                .chain(settings.enabled_lights().filter(|_| self.draft.is_none()))
        };
        let key = Key {
            bounds_revision,
            studio,
            lights: rt::lights_key(user_lights()),
        };
        if self.key.as_ref() != Some(&key) {
            let (center, radius) = rt::lighting_bounds(scene);
            let mut object = Object {
                id: "Light guides".into(),
                kind: Kind::Lines,
                size: 2.,
                ..Default::default()
            };
            let studio_lights = rt::studio_lights(center, radius).filter(|_| studio);
            for light in studio_lights.chain(user_lights().copied()) {
                add_guide(&mut object, &light, center, radius);
            }
            self.geometry = if object.positions.is_empty() {
                None
            } else {
                let geometry = Geometry::upload(device, &object)?;
                Some((object, geometry))
            };
            self.key = Some(key);
        }
        if let Some((object, geometry)) = &self.geometry {
            self.program.bind();
            self.program.matrix("vp", vp);
            self.program.vec2("viewport", viewport);
            self.program.vec4("cameraRect", camera_frame.bounds);
            self.program
                .float("cameraBorder", camera_frame.border_width);
            geometry.draw(&self.program, object, false, false, None);
        }
        Ok(())
    }
}

fn guide_color(color: [f32; 3]) -> [f32; 4] {
    let srgb = Vec3::from_array(color)
        .clamp(Vec3::ZERO, Vec3::ONE)
        .to_array()
        .map(|v| {
            if v <= 0.003_130_8 {
                12.92 * v
            } else {
                1.055 * v.powf(1. / 2.4) - 0.055
            }
        });
    let peak = Vec3::from_array(srgb).max_element();
    if peak > 0. {
        let [r, g, b] = srgb.map(|v| v * (0.4f32 / peak).max(1.));
        [r, g, b, 1.]
    } else {
        [0.6, 0.6, 0.6, 1.]
    }
}

fn add_guide(object: &mut Object, light: &Light, center: Vec3, radius: f32) {
    let color = guide_color(light.color);
    let mut line = |a: Vec3, b: Vec3| {
        if a.is_finite() && b.is_finite() && a != b {
            object.positions.extend([a.to_array(), b.to_array()]);
            object.colors.extend([color; 2]);
        }
    };
    let position = Vec3::from_array(light.position);
    let direction = Vec3::from_array(light.direction).normalize_or_zero();
    let (u, v) = if direction == Vec3::ZERO {
        (Vec3::X, Vec3::Y)
    } else {
        let u = direction.any_orthonormal_vector();
        (u, direction.cross(u))
    };
    let glyph_size = radius * 0.025;
    match light.kind {
        0 if direction != Vec3::ZERO => {
            arrow(
                &mut line,
                center - direction * radius * 0.8,
                direction,
                u,
                radius * 0.4,
            );
        }
        1 => {
            let emitter_radius = if light.radius > 0. {
                light.radius.min(radius * 0.25)
            } else {
                glyph_size
            };
            marker(&mut line, position, glyph_size);
            for (a, b) in [(Vec3::X, Vec3::Y), (Vec3::X, Vec3::Z), (Vec3::Y, Vec3::Z)] {
                circle(&mut line, position, a, b, emitter_radius, 24);
            }
        }
        2 if direction != Vec3::ZERO && light.outer_angle > 0. && light.outer_angle < 90. => {
            let slope = light.outer_angle.to_radians().tan();
            let depth = radius * 0.35 / slope.max(1.);
            let base = position + direction * depth;
            let outer = depth * slope;
            marker(&mut line, position, glyph_size);
            circle(&mut line, base, u, v, outer, 24);
            for axis in [u, v, -u, -v] {
                line(position, base + axis * outer);
            }
            if light.inner_angle > 0. && light.inner_angle < light.outer_angle {
                circle(
                    &mut line,
                    base,
                    u,
                    v,
                    depth * light.inner_angle.to_radians().tan(),
                    12,
                );
            }
            arrow(&mut line, position, direction, u, depth * 0.8);
        }
        3 if direction != Vec3::ZERO => {
            let u = Vec3::from_array(light.axis_u);
            let v = Vec3::from_array(light.axis_v);
            let half_width = u * (light.width * 0.5);
            let half_height = v * (light.height * 0.5);
            let corners = [
                position - half_width - half_height,
                position + half_width - half_height,
                position + half_width + half_height,
                position - half_width + half_height,
            ];
            for i in 0..corners.len() {
                line(corners[i], corners[(i + 1) % corners.len()]);
            }
            arrow(&mut line, position, direction, u, radius * 0.12);
            if light.two_sided != 0 {
                arrow(&mut line, position, -direction, u, radius * 0.12);
            }
        }
        _ => {}
    }
}

fn marker(line: &mut impl FnMut(Vec3, Vec3), center: Vec3, size: f32) {
    for axis in [Vec3::X, Vec3::Y, Vec3::Z] {
        line(center - axis * size, center + axis * size);
    }
}

fn circle(
    line: &mut impl FnMut(Vec3, Vec3),
    center: Vec3,
    u: Vec3,
    v: Vec3,
    radius: f32,
    segments: u32,
) {
    let at = |i| {
        let angle = TAU * (i as f32 / segments as f32);
        let (sin, cos) = angle.sin_cos();
        center + radius * (u * cos + v * sin)
    };
    for i in 0..segments {
        line(at(i), at((i + 1) % segments));
    }
}

fn arrow(line: &mut impl FnMut(Vec3, Vec3), position: Vec3, direction: Vec3, side: Vec3, len: f32) {
    let tip = position + direction * len;
    let back = tip - direction * (len * 0.3);
    let wing = side * (len * 0.18);
    line(position, tip);
    line(tip, back + wing);
    line(tip, back - wing);
}
