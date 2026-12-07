use batch3d_renderer::{Camera, ViewPreset};
use serde::{Deserialize, Serialize};

pub(crate) use batch3d_renderer::Settings as RenderPreferences;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum CameraControl {
    #[default]
    Orbit,
    Arcball,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub(crate) struct CameraPreferences {
    pub control: CameraControl,
    pub preset: ViewPreset,
    pub orthographic: bool,
    pub vertical_fov: f32,
    pub near_clip: f32,
    pub far_clip: f32,
}

impl Default for CameraPreferences {
    fn default() -> Self {
        Self::from_camera(&Camera::default(), CameraControl::default())
    }
}

impl CameraPreferences {
    fn from_camera(camera: &Camera, control: CameraControl) -> Self {
        Self {
            control,
            preset: camera.preset,
            orthographic: camera.orthographic,
            vertical_fov: camera.vertical_fov,
            near_clip: camera.near,
            far_clip: camera.far,
        }
    }

    pub fn camera(self) -> Camera {
        let mut camera = Camera::default();
        camera.set_preset(self.preset);
        camera.set_orthographic(self.orthographic);
        camera.set_lens([self.vertical_fov, self.near_clip, self.far_clip]);
        camera
    }

    pub fn edit(&mut self, change: CameraEdit) {
        let mut camera = self.camera();
        change.apply(&mut camera, &mut self.control);
        *self = Self::from_camera(&camera, self.control);
    }
}

/// Explicit changes made through the Camera tool or its scripting API.
/// Imported calibrations, scene framing and mouse navigation are scene-local.
#[derive(Clone, Copy)]
pub(crate) enum CameraEdit {
    Control(CameraControl),
    Projection(bool),
    Preset(ViewPreset),
    Lens([f32; 3]),
    Reset,
}

impl CameraEdit {
    pub fn apply(self, camera: &mut Camera, control: &mut CameraControl) {
        match self {
            Self::Control(mode) => {
                *control = mode;
                camera.reset_view();
            }
            Self::Projection(orthographic) => camera.set_orthographic(orthographic),
            Self::Preset(preset) => camera.set_preset(preset),
            Self::Lens(lens) => camera.set_lens(lens),
            Self::Reset => camera.reset_view(),
        }
    }
}

pub(crate) fn normalize(camera: &mut CameraPreferences, render: &mut RenderPreferences) {
    // Apply the same lens checks used by the live viewport.
    *camera = CameraPreferences::from_camera(&camera.camera(), camera.control);
    let defaults = RenderPreferences::default();
    if !matches!(render.msaa, 1 | 2 | 4 | 8) {
        render.msaa = defaults.msaa;
    }
    render.ssao_kernel = render.ssao_kernel.clamp(8, 128);
    render.ssao_strength = render.ssao_strength.clamp(1., 1000.);
    render.axis_length = render.axis_length.clamp(0.001, 100.);
    if !render.line_arrows.size.is_finite() || render.line_arrows.size <= 0. {
        render.line_arrows.size = defaults.line_arrows.size;
    }
    render.max_samples = render.max_samples.clamp(1, crate::lighting::MAX_SAMPLES);
    render.max_bounces = render.max_bounces.clamp(1, crate::lighting::MAX_BOUNCES);
    render.background = render.background.map(|channel| channel.clamp(0., 1.));
    if !render.exposure.is_finite() {
        render.exposure = defaults.exposure;
    }
    if !render.environment.intensity.is_finite() || render.environment.intensity < 0. {
        render.environment.intensity = defaults.environment.intensity;
    }
    render.pathtrace &= cfg!(windows);
    render.lights.retain(|source| {
        let light = &source.light;
        // The lighting editor uses kind as an index and the GPU consumes f32 vectors directly.
        light.kind < 4
            && light
                .position
                .into_iter()
                .chain(light.direction)
                .chain(light.axis_u)
                .chain(light.axis_v)
                .all(f32::is_finite)
            && light
                .color
                .into_iter()
                .all(|c| c >= 0. && (c * light.intensity).is_finite())
            && [
                light.intensity,
                light.radius,
                light.width,
                light.height,
                light.inner_angle,
                light.outer_angle,
            ]
            .into_iter()
            .all(|n| n.is_finite() && n >= 0.)
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use batch3d_renderer::{Light, LightSource, RenderMode};

    #[test]
    fn camera_settings_round_trip_without_scene_pose() {
        let mut preferences = CameraPreferences::default();
        preferences.edit(CameraEdit::Control(CameraControl::Arcball));
        preferences.edit(CameraEdit::Preset(ViewPreset::NegativeZ));
        preferences.edit(CameraEdit::Projection(false));
        preferences.edit(CameraEdit::Lens([86., 0.125, 400.]));
        let json = serde_json::to_string(&preferences).unwrap();
        let reopened: CameraPreferences = serde_json::from_str(&json).unwrap();
        assert_eq!(reopened, preferences);
        let camera = reopened.camera();
        assert_eq!(camera.preset, ViewPreset::NegativeZ);
        assert!(!camera.orthographic);
        assert_eq!(camera.lens(), [86., 0.125, 400.]);
    }

    #[test]
    fn render_preferences_round_trip_lights_and_fill_missing_settings() {
        let mut settings = RenderPreferences::default();
        settings.mode = RenderMode::Wireframe;
        settings.show_line_arrows = true;
        settings.line_arrows.size = 0.3;
        settings.line_arrows.relative = false;
        settings.lights.push(LightSource {
            name: "Rim".into(),
            enabled: true,
            light: Light {
                kind: 1,
                position: [2., 4., 1.],
                intensity: 3.,
                ..Light::default()
            },
        });
        let mut json = serde_json::to_value(&settings).unwrap();
        json.as_object_mut().unwrap().remove("ssao_kernel");
        let recovered: RenderPreferences = serde_json::from_value(json.clone()).unwrap();
        assert_eq!(recovered, settings);
        json.as_object_mut().unwrap().remove("line_arrows");
        json.as_object_mut().unwrap().remove("show_line_arrows");
        let legacy: RenderPreferences = serde_json::from_value(json).unwrap();
        assert!(!legacy.show_line_arrows);
        assert_eq!(legacy.line_arrows, Default::default());
    }

    #[test]
    fn invalid_persisted_values_stay_within_viewport_limits() {
        let mut camera = CameraPreferences {
            near_clip: -1.,
            ..Default::default()
        };
        let mut render = RenderPreferences {
            max_samples: 0,
            msaa: 7,
            ssao_kernel: 999,
            ..Default::default()
        };
        normalize(&mut camera, &mut render);
        assert_eq!(camera, CameraPreferences::default());
        assert_eq!(
            (render.max_samples, render.msaa, render.ssao_kernel),
            (1, 4, 128)
        );
    }
}
