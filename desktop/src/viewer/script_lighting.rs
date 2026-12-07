use batch3d_renderer::{Environment, Light, LightSource, Settings, srgb_to_linear};
use serde::Deserialize;
use serde_json::Value;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Lighting {
    environment_color: Option<[f32; 3]>,
    environment_intensity: Option<f32>,
    studio_enabled: Option<bool>,
    preview_enabled: Option<bool>,
    #[serde(alias = "point_lights")]
    lights: Option<Vec<Source>>,
}

#[derive(Default, Deserialize)]
#[serde(rename_all = "lowercase")]
enum Kind {
    #[default]
    Point,
    Spot,
    Area,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Source {
    name: Option<String>,
    #[serde(rename = "type", default)]
    kind: Kind,
    position: [f32; 3],
    enabled: Option<bool>,
    color: Option<[f32; 3]>,
    intensity: Option<f32>,
    radius: Option<f32>,
    direction: Option<[f32; 3]>,
    inner_angle: Option<f32>,
    outer_angle: Option<f32>,
    width: Option<f32>,
    height: Option<f32>,
    roll: Option<f32>,
    two_sided: Option<bool>,
}

fn srgb(color: [f32; 3]) -> Result<[f32; 3], String> {
    if color.iter().all(|c| (0.0..=1.0).contains(c)) {
        Ok(color)
    } else {
        Err("sRGB channels must be between 0 and 1".into())
    }
}

fn nonnegative(value: f32, field: &str) -> Result<f32, String> {
    if value.is_finite() && value >= 0. {
        Ok(value)
    } else {
        Err(format!("{field} must be finite and nonnegative"))
    }
}

fn unit(a: [f32; 3]) -> Result<[f32; 3], String> {
    let length = a
        .into_iter()
        .map(|v| f64::from(v).powi(2))
        .sum::<f64>()
        .sqrt();
    if !length.is_finite() || length == 0. {
        return Err("direction must be finite and nonzero".into());
    }
    Ok(a.map(|v| (f64::from(v) / length) as f32))
}

fn cross([x, y, z]: [f32; 3], [a, b, c]: [f32; 3]) -> [f32; 3] {
    [y * c - z * b, z * a - x * c, x * b - y * a]
}

impl Source {
    fn resolve(self, index: usize) -> Result<LightSource, String> {
        if !self.position.iter().all(|p| p.is_finite()) {
            return Err("position must contain three finite coordinates".into());
        }
        let default_color = Environment::default().color.map(|c| f32::from(c) / 255.);
        let mut light = Light {
            kind: match self.kind {
                Kind::Point => 1,
                Kind::Spot => 2,
                Kind::Area => 3,
            },
            position: self.position,
            color: srgb_to_linear(srgb(self.color.unwrap_or(default_color))?),
            intensity: nonnegative(self.intensity.unwrap_or(1.), "intensity")?,
            ..Light::default()
        };
        match self.kind {
            Kind::Point => light.radius = nonnegative(self.radius.unwrap_or(0.), "radius")?,
            Kind::Spot => {
                light.direction = unit(self.direction.unwrap_or(light.direction))?;
                light.inner_angle = self.inner_angle.unwrap_or(light.inner_angle);
                light.outer_angle = self.outer_angle.unwrap_or(light.outer_angle);
                if !(light.inner_angle >= 0.
                    && light.inner_angle <= light.outer_angle
                    && light.outer_angle > 0.
                    && light.outer_angle < 90.)
                {
                    return Err("spot angles require 0 <= inner <= outer < 90 and outer > 0".into());
                }
            }
            Kind::Area => {
                let normal = unit(self.direction.unwrap_or(light.direction))?;
                light.direction = normal;
                light.width = nonnegative(self.width.unwrap_or(1.), "width")?;
                light.height = nonnegative(self.height.unwrap_or(1.), "height")?;
                let area = light.width * light.height;
                if !area.is_normal() {
                    return Err(
                        "area light dimensions must give a positive, representable area".into(),
                    );
                }
                let roll = self.roll.unwrap_or(0.);
                if !roll.is_finite() {
                    return Err("roll must be a finite angle in degrees".into());
                }
                let reference = if normal[2].abs() < 0.999 {
                    [0., 0., 1.]
                } else {
                    [0., 1., 0.]
                };
                let u = unit(cross(reference, normal))?;
                let v = cross(normal, u);
                let (sin, cos) = roll.to_radians().sin_cos();
                light.axis_u = std::array::from_fn(|i| cos * u[i] + sin * v[i]);
                light.axis_v = std::array::from_fn(|i| -sin * u[i] + cos * v[i]);
                light.two_sided = self.two_sided.unwrap_or(false).into();
            }
        }
        Ok(LightSource {
            name: self.name.unwrap_or_else(|| format!("Light {}", index + 1)),
            enabled: self.enabled.unwrap_or(true),
            light,
        })
    }
}

pub(super) fn apply(settings: &mut Settings, value: &Value) -> Result<(), String> {
    let patch: Lighting = serde_json::from_value(value.clone()).map_err(|e| e.to_string())?;
    let mut environment = settings.environment;
    if let Some(rgb) = patch.environment_color {
        environment.color = srgb(rgb)?.map(|c| (255. * c).round() as u8);
    }
    if let Some(intensity) = patch.environment_intensity {
        environment.intensity = nonnegative(intensity, "environment_intensity")?;
    }
    if let Some(sources) = patch.lights {
        settings.lights = sources
            .into_iter()
            .enumerate()
            .map(|(i, source)| source.resolve(i).map_err(|e| format!("lights[{i}]: {e}")))
            .collect::<Result<_, _>>()?;
    }
    settings.environment = environment;
    if let Some(enabled) = patch.studio_enabled {
        settings.studio_lights = enabled;
    }
    if let Some(enabled) = patch.preview_enabled {
        settings.light_guides = enabled;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn example_lighting_converts_srgb_and_defaults_to_point() {
        let mut settings = Settings::default();
        apply(
            &mut settings,
            &json!({
                "environment_color": [1., 247./255., 230./255.], "environment_intensity": 0.55,
                "studio_enabled": true, "lights": [{"name":"warm_light", "position":[-1.5,-3.,3.8],
                    "color":[1.,0.78,0.55], "intensity":18., "radius":0.35, "enabled":true}]
            }),
        )
        .unwrap();
        assert_eq!(settings.environment.color, [255, 247, 230]);
        let source = &settings.lights[0];
        assert_eq!((source.name.as_str(), source.enabled), ("warm_light", true));
        assert_eq!(source.light.kind, 1);
        assert_eq!(source.light.color, srgb_to_linear([1., 0.78, 0.55]));
        assert_eq!((source.light.intensity, source.light.radius), (18., 0.35));
        let invalid = json!({"studio_enabled":false, "lights":[{"position":[0,0,0],"radius":-1}]});
        assert!(apply(&mut settings, &invalid).is_err());
        assert!(settings.studio_lights);
        assert_eq!(settings.lights[0].name, "warm_light");
    }

    #[test]
    fn area_frame_follows_legacy_roll_and_spot_angles_are_validated() {
        let mut settings = Settings::default();
        apply(
            &mut settings,
            &json!({"lights":[
                {"type":"area","position":[0,0,1],"direction":[0,0,-3],"roll":90,
                    "width":4,"height":2,"two_sided":true},
                {"type":"spot","position":[0,0,1],"inner_angle":10,"outer_angle":35}
            ]}),
        )
        .unwrap();
        let area = settings.lights[0].light;
        assert_eq!(
            (area.kind, area.direction, area.two_sided),
            (3, [0., 0., -1.], 1)
        );
        assert!((area.axis_u[1] - 1.).abs() < 1e-6 && area.axis_u[0].abs() < 1e-6);
        assert!((area.axis_v[0] - 1.).abs() < 1e-6 && area.axis_v[1].abs() < 1e-6);
        let spot = settings.lights[1].light;
        assert_eq!(
            (spot.kind, spot.inner_angle, spot.outer_angle),
            (2, 10., 35.)
        );
        assert!(
            apply(
                &mut settings,
                &json!({"lights":[
                    {"type":"spot","position":[0,0,1],"inner_angle":35,"outer_angle":10}
                ]})
            )
            .is_err()
        );
        assert_eq!(settings.lights.len(), 2);
    }
}
