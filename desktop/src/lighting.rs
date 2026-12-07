use crate::viewer::Viewer;
use batch3d_renderer::{Environment, Light, LightGuideDraft, LightSource, Settings};
use gpui_kit::component::input::{InputEvent, InputState};
use gpui_kit::component::scroll::ScrollableElement as _;
use gpui_kit::component::{IconName, h_flex, v_flex};
use gpui_kit::prelude::*;
use gpui_kit::*;
use osserein_components::{
    OssereinButton, OssereinInput, OssereinSwitch, OssereinText, text_state,
};
use osserein_core::Space;

const KINDS: [&str; 4] = ["Directional", "Point", "Spot", "Area"];
pub(crate) const MAX_SAMPLES: u32 = 16384;
pub(crate) const MAX_BOUNCES: u32 = 32;

pub(crate) fn panel(settings: &Settings, cx: &mut Context<Viewer>) -> AnyElement {
    OssereinButton::new(
        "edit-rt-lights",
        format!("Lighting ({})", settings.lights.len()),
    )
    .compact()
    .on_click(cx.listener(|viewer, _, window, cx| viewer.open_lighting(window, cx)))
    .into_any_element()
}

pub(crate) fn positive_integer(value: &str, label: &str, max: u32) -> Result<u32, String> {
    value
        .trim()
        .parse::<u32>()
        .ok()
        .filter(|n| (1..=max).contains(n))
        .ok_or_else(|| format!("{label} must be a whole number from 1 to {max}."))
}

fn input(values: &[f32], window: &mut Window, cx: &mut App) -> Entity<InputState> {
    let text = values
        .iter()
        .map(f32::to_string)
        .collect::<Vec<_>>()
        .join(", ");
    text_input(text, window, cx)
}

fn text_input(text: String, window: &mut Window, cx: &mut App) -> Entity<InputState> {
    let field = text_state("", window, cx);
    field.update(cx, |state, cx| state.set_value(text, window, cx));
    field
}

fn environment_color_text([r, g, b]: [u8; 3]) -> String {
    format!("#{r:02X}{g:02X}{b:02X}")
}

fn environment_value(color: &str, intensity: &str) -> Result<Environment, String> {
    let hex = color.trim();
    let hex = hex.strip_prefix('#').unwrap_or(hex);
    let color_error = || "Enter a six-digit sRGB color such as #FFF7E6.".to_string();
    if hex.len() != 6 || !hex.bytes().all(|byte| byte.is_ascii_hexdigit()) {
        return Err(color_error());
    }
    let rgb = u32::from_str_radix(hex, 16).map_err(|_| color_error())?;
    let [_, r, g, b] = rgb.to_be_bytes();
    let intensity = intensity
        .trim()
        .parse::<f32>()
        .ok()
        .filter(|value| value.is_finite() && *value >= 0.)
        .ok_or_else(|| "Environment intensity must be a finite, nonnegative number.".to_string())?;
    Ok(Environment {
        color: [r, g, b],
        intensity,
    })
}

/// Accept space- and comma-separated components, including scientific notation.
fn components<const N: usize>(value: &str, label: &str) -> Result<[f32; N], String> {
    let mut parts = value
        .split(|c: char| c == ',' || c.is_whitespace())
        .filter(|s| !s.is_empty());
    let mut result = [0.; N];
    let error = || format!("{label} needs {N} finite numeric component(s).");
    for out in &mut result {
        *out = parts
            .next()
            .and_then(|p| p.parse::<f32>().ok())
            .filter(|p| p.is_finite())
            .ok_or_else(error)?;
    }
    if parts.next().is_some() {
        return Err(error());
    }
    Ok(result)
}

fn nonnegative<const N: usize>(v: [f32; N], name: &str) -> Result<[f32; N], String> {
    if v.iter().any(|x| *x < 0.) {
        return Err(format!("{name} must be nonnegative."));
    }
    Ok(v)
}
fn dot(a: [f32; 3], b: [f32; 3]) -> f64 {
    a.into_iter()
        .zip(b)
        .map(|(x, y)| f64::from(x) * f64::from(y))
        .sum()
}
fn normalized(a: [f32; 3], name: &str) -> Result<[f32; 3], String> {
    let len = dot(a, a).sqrt();
    if len < 1e-12 {
        return Err(format!("{name} must be nonzero."));
    }
    // Reopening the editor should not change the sampling signature for
    // directions that already round to a unit vector in f32.
    if (len - 1.).abs() <= f64::from(f32::EPSILON) {
        Ok(a)
    } else {
        Ok(a.map(|v| (f64::from(v) / len) as f32))
    }
}
fn cross(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[derive(Clone, Copy)]
enum Parameter {
    Color,
    Intensity,
    Position,
    Direction,
    Radius,
    Cone,
    Dimensions,
    WidthAxis,
}
impl Parameter {
    fn name(self) -> &'static str {
        match self {
            Self::Color => "Color (linear RGB)",
            Self::Intensity => "Intensity",
            Self::Position => "Position (X, Y, Z)",
            Self::Direction => "Direction (X, Y, Z)",
            Self::Radius => "Emitter radius",
            Self::Cone => "Inner, outer angle (°)",
            Self::Dimensions => "Width, height",
            Self::WidthAxis => "Width direction (X, Y, Z)",
        }
    }
}
struct LightDraft {
    serial: usize,
    original: Light,
    name: Entity<InputState>,
    enabled: bool,
    fields: Vec<(Parameter, Entity<InputState>)>,
    two_sided: bool,
    _subscriptions: Vec<Subscription>,
}
impl LightDraft {
    fn new(
        serial: usize,
        source: LightSource,
        window: &mut Window,
        cx: &mut Context<LightingEditor>,
    ) -> Self {
        use Parameter::*;
        let light = source.light;
        let name = text_input(source.name, window, cx);
        let mut fields = Vec::new();
        let mut add = |p, values: &[f32]| fields.push((p, input(values, window, cx)));
        add(Color, &light.color);
        add(Intensity, &[light.intensity]);
        if light.kind != 0 {
            add(Position, &light.position);
        }
        if light.kind != 1 {
            add(Direction, &light.direction);
        }
        match light.kind {
            1 => add(Radius, &[light.radius]),
            2 => add(Cone, &[light.inner_angle, light.outer_angle]),
            3 => {
                add(Dimensions, &[light.width, light.height]);
                add(WidthAxis, &light.axis_u);
            }
            _ => {}
        }
        let mut subscriptions = Vec::with_capacity(fields.len() + 1);
        subscriptions.push(cx.subscribe(&name, |_, _, event, cx| {
            if matches!(event, InputEvent::Change) {
                cx.notify();
            }
        }));
        for (_, field) in &fields {
            subscriptions.push(cx.subscribe(field, |editor, _, event, cx| {
                if matches!(event, InputEvent::Change) {
                    editor.preview(cx);
                }
            }));
        }
        Self {
            serial,
            original: light,
            name,
            enabled: source.enabled,
            fields,
            two_sided: light.two_sided != 0,
            _subscriptions: subscriptions,
        }
    }
    fn name(&self, cx: &App) -> String {
        let name = self.name.read(cx).value();
        let name = name.trim();
        if name.is_empty() {
            format!("Light {}", self.serial + 1)
        } else {
            name.to_string()
        }
    }
    fn read(&self, cx: &App) -> Result<Light, String> {
        let mut light = self.original;
        for (param, field) in &self.fields {
            let text = field.read(cx).value();
            let name = param.name();
            match param {
                Parameter::Color => light.color = nonnegative(components(&text, name)?, name)?,
                Parameter::Intensity => {
                    [light.intensity] = nonnegative(components(&text, name)?, name)?
                }
                Parameter::Position => light.position = components(&text, name)?,
                Parameter::Direction => {
                    light.direction = normalized(components(&text, name)?, name)?
                }
                Parameter::Radius => [light.radius] = nonnegative(components(&text, name)?, name)?,
                Parameter::Cone => {
                    [light.inner_angle, light.outer_angle] = components(&text, name)?;
                    if !(0. <= light.inner_angle
                        && light.inner_angle <= light.outer_angle
                        && light.outer_angle > 0.
                        && light.outer_angle < 90.)
                    {
                        return Err(
                            "Use 0 ≤ inner ≤ outer < 90 degrees with a positive outer angle."
                                .into(),
                        );
                    }
                }
                Parameter::Dimensions => {
                    [light.width, light.height] = nonnegative(components(&text, name)?, name)?;
                    let area = f64::from(light.width) * f64::from(light.height);
                    if !(f64::from(f32::MIN_POSITIVE)..=f64::from(f32::MAX)).contains(&area) {
                        return Err(
                            "Width and height must give a positive, representable area.".into()
                        );
                    }
                }
                Parameter::WidthAxis => {
                    let u = normalized(components(&text, name)?, name)?;
                    let n = light.direction;
                    if u != self.original.axis_u || n != self.original.direction {
                        light.axis_v = normalized(
                            cross(n, u),
                            "Width direction perpendicular to the light direction",
                        )
                        .map_err(|_| {
                            "Width direction must not be parallel to the light direction."
                                .to_string()
                        })?;
                        light.axis_u = cross(light.axis_v, n);
                    }
                }
            }
        }
        light.two_sided = self.two_sided.into();
        if light
            .color
            .iter()
            .any(|c| !(*c * light.intensity).is_finite())
        {
            return Err("Color multiplied by intensity exceeds the supported range.".into());
        }
        Ok(light)
    }
}
struct LightingValues {
    environment: Environment,
    studio: bool,
    guides: bool,
    lights: Vec<LightSource>,
}
pub(crate) struct LightingEditor {
    owner: WeakEntity<Viewer>,
    environment_color: Entity<InputState>,
    environment_intensity: Entity<InputState>,
    studio: bool,
    guides: bool,
    lights: Vec<LightDraft>,
    selected: Option<usize>,
    next: usize,
    error: Option<String>,
}
impl LightingEditor {
    pub(crate) fn new(
        settings: &Settings,
        owner: WeakEntity<Viewer>,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> Self {
        let lights: Vec<_> = settings
            .lights
            .iter()
            .enumerate()
            .map(|(i, l)| LightDraft::new(i, l.clone(), window, cx))
            .collect();
        Self {
            owner,
            environment_color: text_input(
                environment_color_text(settings.environment.color),
                window,
                cx,
            ),
            environment_intensity: text_input(
                settings.environment.intensity.to_string(),
                window,
                cx,
            ),
            studio: settings.studio_lights,
            guides: settings.light_guides,
            selected: (!lights.is_empty()).then_some(0),
            next: lights.len(),
            lights,
            error: None,
        }
    }
    fn add(&mut self, kind: u32, window: &mut Window, cx: &mut Context<Self>) {
        let new = Light {
            kind,
            position: [0., 0., 3.],
            ..Default::default()
        };
        self.selected = Some(self.next);
        let source = LightSource {
            name: format!("{} {}", KINDS[kind as usize], self.next + 1),
            enabled: true,
            light: new,
        };
        self.lights
            .push(LightDraft::new(self.next, source, window, cx));
        self.next += 1;
        self.error = None;
        self.preview(cx);
        cx.notify();
    }
    fn preview(&self, cx: &mut Context<Self>) {
        let draft = if self.guides {
            let Ok(lights) = self
                .lights
                .iter()
                .filter(|draft| draft.enabled)
                .map(|draft| draft.read(cx))
                .collect::<Result<Vec<_>, _>>()
            else {
                // While a numeric field is incomplete, leave the last valid guides visible.
                return;
            };
            LightGuideDraft {
                enabled: true,
                studio: self.studio,
                lights,
            }
        } else {
            LightGuideDraft::default()
        };
        let _ = self
            .owner
            .update(cx, |viewer, _| viewer.preview_lights(Some(draft)));
    }
    fn finish(&mut self, cx: &mut Context<Self>) -> Option<LightingValues> {
        let environment = environment_value(
            &self.environment_color.read(cx).value(),
            &self.environment_intensity.read(cx).value(),
        );
        let environment = match environment {
            Ok(value) => value,
            Err(e) => {
                self.error = Some(e);
                cx.notify();
                return None;
            }
        };
        let mut lights = Vec::with_capacity(self.lights.len());
        for draft in &self.lights {
            let name = draft.name(cx);
            match draft.read(cx) {
                Ok(light) => lights.push(LightSource {
                    name,
                    enabled: draft.enabled,
                    light,
                }),
                Err(e) => {
                    self.error = Some(format!("{name} · {e}"));
                    self.selected = Some(draft.serial);
                    cx.notify();
                    return None;
                }
            }
        }
        Some(LightingValues {
            environment,
            studio: self.studio,
            guides: self.guides,
            lights,
        })
    }
}
fn row(label: &'static str, field: &Entity<InputState>) -> AnyElement {
    h_flex()
        .w_full()
        .gap(Space::MD)
        .child(div().flex_1().child(OssereinText::caption(label)))
        .child(div().flex_1().min_w_0().child(OssereinInput::new(field)))
        .into_any_element()
}
impl Render for LightingEditor {
    fn render(&mut self, _: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let mut add = h_flex()
            .gap(Space::XS)
            .flex_wrap()
            .child(OssereinText::caption("Add light"));
        for (kind, label) in KINDS.iter().enumerate() {
            add = add.child(
                OssereinButton::new(("add-light", kind), *label)
                    .compact()
                    .on_click(cx.listener(move |e, _, w, cx| e.add(kind as u32, w, cx))),
            );
        }
        let mut tabs = h_flex().flex_wrap().gap(Space::XS);
        for d in &self.lights {
            let id = d.serial;
            let status = if d.enabled { "" } else { " · Off" };
            let button = OssereinButton::new(
                ("light-tab", id),
                format!(
                    "{} ({}){status}",
                    d.name(cx),
                    KINDS[d.original.kind as usize]
                ),
            )
            .compact()
            .on_click(cx.listener(move |e, _, _, cx| {
                e.selected = Some(id);
                e.error = None;
                cx.notify();
            }));
            tabs = tabs.child(if self.selected == Some(id) {
                button.primary()
            } else {
                button.ghost()
            });
        }
        let mut body = v_flex()
            .w_full()
            .pr(Space::MD)
            .gap(Space::SM)
            .child(row("Environment color (sRGB hex)", &self.environment_color))
            .child(row(
                "Environment intensity (0 = off)",
                &self.environment_intensity,
            ))
            .child(
                OssereinSwitch::new("studio-lights", "Studio lighting")
                    .checked(self.studio)
                    .on_change(cx.listener(|editor, on, _, cx| {
                        editor.studio = *on;
                        editor.preview(cx);
                        cx.notify();
                    })),
            )
            .child(
                OssereinSwitch::new("preview-light-guides", "Preview lights in viewport")
                    .checked(self.guides)
                    .on_change(cx.listener(|editor, on, _, cx| {
                        editor.guides = *on;
                        editor.preview(cx);
                        cx.notify();
                    })),
            )
            .child(add)
            .child(tabs);
        if let Some(d) = self.lights.iter().find(|d| Some(d.serial) == self.selected) {
            let id = d.serial;
            body = body.child(row("Name", &d.name)).child(
                OssereinSwitch::new(("enable-light", id), "Enabled")
                    .checked(d.enabled)
                    .on_change(cx.listener(move |e, checked, _, cx| {
                        if let Some(d) = e.lights.iter_mut().find(|d| d.serial == id) {
                            d.enabled = *checked;
                        }
                        e.preview(cx);
                        cx.notify();
                    })),
            );
            for (p, field) in &d.fields {
                body = body.child(row(p.name(), field));
            }
            if d.original.kind == 3 {
                body = body.child(
                    OssereinSwitch::new(("two-sided", id), "Emit from both sides")
                        .checked(d.two_sided)
                        .on_change(cx.listener(move |e, checked, _, cx| {
                            if let Some(d) = e.lights.iter_mut().find(|d| d.serial == id) {
                                d.two_sided = *checked;
                            }
                            e.preview(cx);
                            cx.notify();
                        })),
                );
            }
            body = body.child(
                OssereinButton::new(("remove-light", id), "Remove light")
                    .compact()
                    .ghost()
                    .on_click(cx.listener(move |e, _, _, cx| {
                        e.lights.retain(|d| d.serial != id);
                        e.selected = e.lights.first().map(|d| d.serial);
                        e.error = None;
                        e.preview(cx);
                        cx.notify();
                    })),
            );
        }
        if let Some(e) = &self.error {
            body = body.child(OssereinText::caption(e.clone()));
        }
        let actions = h_flex()
            .w_full()
            .justify_between()
            .child(
                OssereinButton::new("leave-lighting", "Back")
                    .compact()
                    .ghost()
                    .icon(IconName::ChevronLeft)
                    .tooltip("Discard pending edits and return to render settings")
                    .on_click(cx.listener(|editor, _, window, cx| {
                        let _ = editor
                            .owner
                            .update(cx, |viewer, cx| viewer.close_lighting(window, cx));
                    })),
            )
            .child(
                OssereinButton::new("apply-lighting", "Apply lights")
                    .compact()
                    .primary()
                    .on_click(cx.listener(|editor, _, window, cx| {
                        let Some(values) = editor.finish(cx) else {
                            return;
                        };
                        let _ = editor.owner.update(cx, |viewer, cx| {
                            viewer.settings.environment = values.environment;
                            viewer.settings.studio_lights = values.studio;
                            viewer.settings.light_guides = values.guides;
                            viewer.settings.lights = values.lights;
                            viewer.close_lighting(window, cx);
                            viewer.update_settings(cx);
                        });
                    })),
            );
        v_flex()
            .size_full()
            .min_h_0()
            .gap(Space::SM)
            .child(actions)
            .child(
                div()
                    .id("lighting-fields")
                    .min_h_0()
                    .flex_1()
                    .overflow_y_scrollbar()
                    .child(body),
            )
    }
}

#[cfg(test)]
mod tests {
    use super::{
        Environment, MAX_BOUNCES, MAX_SAMPLES, components, environment_color_text,
        environment_value, nonnegative, normalized, positive_integer,
    };

    #[test]
    fn environment_accepts_srgb_hex_and_separate_nonnegative_intensity() {
        let default = Environment::default();
        let hex = environment_color_text(default.color);
        assert_eq!(hex, "#FFF7E6");
        let reopened = environment_value(&hex, &default.intensity.to_string()).unwrap();
        assert_eq!(reopened.color, default.color);
        assert_eq!(reopened.intensity, 0.55);

        let off = environment_value(" 00aAff ", "0").unwrap();
        assert_eq!(off.color, [0, 170, 255]);
        assert_eq!(off.intensity, 0.);
        for hex in ["#fff", "#ffffffff", "#00ggFF", "００Ｆ"] {
            assert!(environment_value(hex, "1").is_err());
        }
        for intensity in ["-0.2", "inf", "NaN", "1,2"] {
            assert!(environment_value("#112233", intensity).is_err());
        }
    }

    #[test]
    fn accepts_decimal_and_scientific_coordinates() {
        assert_eq!(
            components("-.25, 2e1  3", "position"),
            Ok([-0.25, 20.0, 3.0])
        );
    }

    #[test]
    fn rejects_invalid_or_incomplete_lighting_inputs() {
        for invalid in ["0, 1", "0 1 2 3", "0 NaN 0", "0 1e99 0"] {
            assert!(components::<3>(invalid, "color").is_err());
        }
        assert!(nonnegative([1., -1., 0.], "color").is_err());
        assert!(normalized([0.; 3], "direction").is_err());
    }

    #[test]
    fn sampling_accepts_any_supported_integer() {
        assert_eq!(positive_integer(" 777 ", "Samples", MAX_SAMPLES), Ok(777));
        assert_eq!(positive_integer("16384", "Samples", MAX_SAMPLES), Ok(16384));
        assert_eq!(positive_integer("3", "Bounces", MAX_BOUNCES), Ok(3));
        for value in ["0", "33", "4.5", "1e1", "-1", ""] {
            assert!(positive_integer(value, "Bounces", MAX_BOUNCES).is_err());
        }
    }
}
