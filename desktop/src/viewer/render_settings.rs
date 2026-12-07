use super::Viewer;
use crate::lighting::{MAX_BOUNCES, MAX_SAMPLES, positive_integer};
use batch3d_renderer::{RenderMode, Settings};
use gpui_kit::component::input::{InputEvent, InputState};
use gpui_kit::component::scroll::ScrollableElement as _;
use gpui_kit::component::slider::{SliderEvent, SliderScale, SliderValue};
use gpui_kit::component::{Size, h_flex, v_flex};
use gpui_kit::prelude::*;
use gpui_kit::*;
use osserein_components::{
    OssereinInput, OssereinSlider, OssereinSwitch, OssereinTabs, OssereinText, SliderState,
    TabsVariant, separator, text_state,
};
use osserein_core::Space;

const MODES: [(RenderMode, &str); 6] = [
    (RenderMode::Textured, "Textured"),
    (RenderMode::Shaded, "Shaded"),
    (RenderMode::Color, "Color"),
    (RenderMode::Normals, "Normals"),
    (RenderMode::AmbientOcclusion, "Occlusion"),
    (RenderMode::Wireframe, "Wireframe"),
];

#[derive(Clone, Copy)]
enum Parameter {
    AxisLength,
    AoSamples,
    AoStrength,
    Samples,
    Bounces,
    Exposure,
}

impl Parameter {
    const ALL: [Self; 6] = [
        Self::AxisLength,
        Self::AoSamples,
        Self::AoStrength,
        Self::Samples,
        Self::Bounces,
        Self::Exposure,
    ];

    fn label(self) -> &'static str {
        match self {
            Self::AxisLength => "Axis length",
            Self::AoSamples => "Occlusion samples",
            Self::AoStrength => "Occlusion strength",
            Self::Samples => "Samples per pixel",
            Self::Bounces => "Maximum bounces",
            Self::Exposure => "Exposure (EV)",
        }
    }

    fn range(self) -> (f32, f32, f32, SliderScale) {
        use SliderScale::{Linear, Logarithmic};
        match self {
            Self::AxisLength => (0.001, 100., 0.001, Logarithmic),
            Self::AoSamples => (8., 128., 1., Linear),
            Self::AoStrength => (1., 1000., 1., Logarithmic),
            Self::Samples => (1., MAX_SAMPLES as f32, 1., Logarithmic),
            Self::Bounces => (1., MAX_BOUNCES as f32, 1., Linear),
            Self::Exposure => (-10., 10., 0.1, Linear),
        }
    }

    fn get(self, settings: &Settings) -> f32 {
        match self {
            Self::AxisLength => settings.axis_length,
            Self::AoSamples => settings.ssao_kernel as f32,
            Self::AoStrength => settings.ssao_strength,
            Self::Samples => settings.max_samples as f32,
            Self::Bounces => settings.max_bounces as f32,
            Self::Exposure => settings.exposure,
        }
    }

    fn apply(self, viewer: &mut Viewer, value: f32, cx: &mut Context<Viewer>) {
        if self.get(&viewer.settings) == value {
            return;
        }
        let settings = &mut viewer.settings;
        match self {
            Self::AxisLength => settings.axis_length = value,
            Self::AoSamples => settings.ssao_kernel = value as u32,
            Self::AoStrength => settings.ssao_strength = value,
            Self::Samples => settings.max_samples = value as u32,
            Self::Bounces => settings.max_bounces = value as u32,
            Self::Exposure => settings.exposure = value,
        }
        viewer.update_settings(cx);
    }

    fn parse(self, text: &str) -> Result<f32, String> {
        let (min, max, _, _) = self.range();
        let integer = matches!(self, Self::AoSamples | Self::Samples | Self::Bounces);
        let value = if integer {
            positive_integer(text, self.label(), max as u32)? as f32
        } else {
            text.trim().parse::<f32>().unwrap_or(f32::NAN)
        };
        // Scripts and precise text entry support exposure outside the slider's usual EV range.
        if matches!(self, Self::Exposure) {
            return value
                .is_finite()
                .then_some(value)
                .ok_or_else(|| "Enter a finite exposure.".into());
        }
        (min..=max)
            .contains(&value)
            .then_some(value)
            .ok_or_else(|| format!("Enter a value from {min} to {max}."))
    }
}

struct NumericControl {
    parameter: Parameter,
    input: Entity<InputState>,
    slider: Entity<SliderState>,
    last_value: f32,
}

impl NumericControl {
    fn new(
        parameter: Parameter,
        settings: &Settings,
        window: &mut Window,
        cx: &mut Context<Viewer>,
    ) -> Self {
        let value = parameter.get(settings);
        let (min, max, step, scale) = parameter.range();
        let input = text_state("", window, cx);
        input.update(cx, |input, cx| {
            input.set_value(value.to_string(), window, cx)
        });
        cx.subscribe_in(
            &input,
            window,
            move |viewer, input, event, _, cx| match event {
                InputEvent::PressEnter { .. } | InputEvent::Blur => {
                    if let Ok(value) = parameter.parse(&input.read(cx).value()) {
                        parameter.apply(viewer, value, cx);
                    }
                }
                InputEvent::Change => cx.notify(),
                _ => {}
            },
        )
        .detach();
        let slider = cx.new(|_| {
            SliderState::new()
                .min(min)
                .max(max)
                .step(step)
                .scale(scale)
                .default_value(value)
        });
        cx.subscribe(&slider, move |viewer, _, event, cx| {
            if let SliderEvent::Change(SliderValue::Single(value)) = event {
                // Decimal steps arrive as binary floats; keep their readouts on the chosen step.
                let value = match parameter {
                    Parameter::AxisLength => (value * 1000.).round() / 1000.,
                    Parameter::Exposure => (value * 10.).round() / 10.,
                    _ => *value,
                };
                parameter.apply(viewer, value, cx);
            }
        })
        .detach();
        Self {
            parameter,
            input,
            slider,
            last_value: value,
        }
    }

    fn sync(&mut self, settings: &Settings, window: &mut Window, cx: &mut App) {
        let value = self.parameter.get(settings);
        if value != self.last_value {
            self.last_value = value;
            self.input.update(cx, |input, cx| {
                input.set_value(value.to_string(), window, cx)
            });
            self.slider
                .update(cx, |slider, cx| slider.set_value(value, window, cx));
        }
    }

    fn render(&self, enabled: bool, cx: &App) -> AnyElement {
        let error = self.parameter.parse(&self.input.read(cx).value()).err();
        let label = self.parameter.label();
        v_flex()
            .w_full()
            .gap(Space::XS)
            .child(
                h_flex()
                    .w_full()
                    .gap(Space::SM)
                    .child(div().flex_1().min_w_0().child(OssereinText::caption(label)))
                    .child(
                        div().w(px(92.)).child(
                            OssereinInput::new(&self.input)
                                .size(Size::Small)
                                .disabled(!enabled)
                                .invalid(error.is_some()),
                        ),
                    ),
            )
            .child(
                OssereinSlider::new(&self.slider)
                    .label(label)
                    .disabled(!enabled),
            )
            .when_some(error, |row, message| {
                row.child(OssereinText::caption(message))
            })
            .into_any_element()
    }
}

pub(super) struct RenderControls {
    numbers: [NumericControl; 6],
}

impl RenderControls {
    pub(super) fn new(settings: &Settings, window: &mut Window, cx: &mut Context<Viewer>) -> Self {
        Self {
            numbers: Parameter::ALL.map(|p| NumericControl::new(p, settings, window, cx)),
        }
    }

    pub(super) fn sync(&mut self, settings: &Settings, window: &mut Window, cx: &mut App) {
        for field in &mut self.numbers {
            field.sync(settings, window, cx);
        }
    }

    fn number(&self, p: Parameter, enabled: bool, cx: &App) -> AnyElement {
        self.numbers[p as usize].render(enabled, cx)
    }
}

impl Viewer {
    pub(super) fn render_panel(&self, cx: &mut Context<Self>) -> AnyElement {
        let s = &self.settings;
        let controls = &self.render_controls;
        let switch = |id, label, checked, change: fn(&mut Settings, bool)| {
            OssereinSwitch::new(id, label)
                .checked(checked)
                .on_change(cx.listener(move |viewer, value, _, cx| {
                    change(&mut viewer.settings, *value);
                    viewer.update_settings(cx);
                }))
        };
        let engine = OssereinTabs::new("render-engine")
            .labels(["Raster", "Ray tracing"])
            .variant(TabsVariant::Segmented)
            .fill_width()
            .selected(usize::from(s.pathtrace))
            .on_select(cx.listener(|v, index, _, cx| {
                v.settings.pathtrace = *index == 1 && cfg!(windows);
                v.update_settings(cx);
            }));
        let guides = v_flex()
            .w_full()
            .gap(Space::MD)
            .child(switch("render-grid", "Grid", s.show_grid, |s, v| {
                s.show_grid = v
            }))
            .child(switch("render-axes", "Axes", s.show_axis, |s, v| {
                s.show_axis = v
            }));
        let flat_shading = switch("render-flat", "Flat shading", s.flat_shading, |s, v| {
            s.flat_shading = v
        });
        let mut content = v_flex()
            .w_full()
            .pr(Space::MD)
            .gap(Space::MD)
            .child(if cfg!(windows) {
                engine
            } else {
                engine.disabled_at(1)
            });
        if s.pathtrace {
            content = content
                .when_some(self.rt_fallback.as_ref(), |panel, reason| {
                    panel.child(OssereinText::secondary(format!(
                        "Using raster rendering · {reason}"
                    )))
                })
                .child(flat_shading)
                .child(separator())
                .child(OssereinText::subheading("Sampling"))
                .child(controls.number(Parameter::Samples, true, cx))
                .child(controls.number(Parameter::Bounces, true, cx))
                .child(switch("rt-denoise", "Denoise", s.denoise, |s, v| {
                    s.denoise = v
                }))
                .child(separator())
                .child(OssereinText::subheading("Lighting"))
                .child(controls.number(Parameter::Exposure, true, cx))
                .child(h_flex().child(crate::lighting::panel(s, cx)));
        } else {
            let display_mode = OssereinTabs::new("render-display-mode")
                .labels(MODES.map(|(_, label)| label))
                .variant(TabsVariant::Segmented)
                .fill_width()
                .columns(3)
                .descriptions(MODES.map(|(mode, label)| {
                    if mode == RenderMode::AmbientOcclusion {
                        "Ambient occlusion"
                    } else {
                        label
                    }
                }))
                .selection(MODES.iter().position(|(mode, _)| *mode == s.mode))
                .on_select(cx.listener(|v, index: &usize, _, cx| {
                    v.settings.mode = MODES[*index].0;
                    v.update_settings(cx);
                }));
            let msaa = [1, 2, 4, 8];
            let samples = OssereinTabs::new("msaa-samples")
                .labels(["Off", "2×", "4×", "8×"])
                .variant(TabsVariant::Segmented)
                .fill_width()
                .selected(msaa.iter().position(|n| *n == s.msaa).unwrap_or(0))
                .on_select(cx.listener(move |v, index, _, cx| {
                    v.settings.msaa = msaa[*index];
                    v.update_settings(cx);
                }));
            content = content
                .child(OssereinText::subheading("Surface"))
                .child(
                    v_flex()
                        .gap(Space::XS)
                        .child(OssereinText::caption("Display mode"))
                        .child(display_mode),
                )
                .child(
                    v_flex()
                        .gap(Space::XS)
                        .child(OssereinText::caption("Anti-aliasing"))
                        .child(samples),
                )
                .child(flat_shading)
                .child(switch(
                    "raster-double-sided",
                    "Double-sided faces",
                    s.force_double_sided,
                    |s, v| s.force_double_sided = v,
                ))
                .child(separator())
                .child(switch(
                    "raster-ssao",
                    "Ambient occlusion",
                    s.ssao,
                    |s, v| s.ssao = v,
                ))
                .child(controls.number(
                    Parameter::AoSamples,
                    s.ssao || s.mode == RenderMode::AmbientOcclusion,
                    cx,
                ))
                .child(controls.number(
                    Parameter::AoStrength,
                    s.ssao || s.mode == RenderMode::AmbientOcclusion,
                    cx,
                ));
        }
        let content = content
            .child(separator())
            .child(OssereinText::subheading("Guides"))
            .child(guides)
            .child(controls.number(Parameter::AxisLength, s.show_axis, cx))
            .child(separator())
            .child(self.arrow_switch(cx))
            .when(s.show_line_arrows, |panel| {
                panel.child(self.arrow_options(cx))
            });
        div()
            .id("render-page-scroll")
            .size_full()
            .overflow_y_scrollbar()
            .child(content)
            .into_any_element()
    }
}
