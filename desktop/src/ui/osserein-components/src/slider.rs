//! Slider built on GPUI Kit's Slider, so the thumb and track follow tokens.
//!
//! The state carries the range; build it once with
//! `SliderState::new().min(..).max(..).step(..).default_value(..)`.

use gpui_kit::component::ActiveTheme;
use gpui_kit::component::slider::Slider;
use gpui_kit::prelude::*;
use gpui_kit::*;
use osserein_core::Space;

pub use gpui_kit::component::slider::SliderState;

/// A horizontal slider for a single numeric value.
#[derive(IntoElement)]
pub struct OssereinSlider {
    state: Entity<SliderState>,
    disabled: bool,
    label: SharedString,
    colors: Option<(Hsla, Hsla)>,
}

impl OssereinSlider {
    pub fn new(state: &Entity<SliderState>) -> Self {
        Self {
            state: state.clone(),
            disabled: false,
            label: "数值".into(),
            colors: None,
        }
    }

    pub fn disabled(mut self, disabled: bool) -> Self {
        self.disabled = disabled;
        self
    }

    /// Announced name; the visible label belongs to the surrounding field row.
    pub fn label(mut self, label: impl Into<SharedString>) -> Self {
        self.label = label.into();
        self
    }

    /// Match the filled segment and thumb to the item controlled by this slider.
    pub fn colors(mut self, fill: Hsla, thumb: Hsla) -> Self {
        self.colors = Some((fill, thumb));
        self
    }
}

impl RenderOnce for OssereinSlider {
    fn render(self, _window: &mut Window, cx: &mut App) -> impl IntoElement {
        // GPUI centers its 16 px thumb on the track's endpoints. Reserve space
        // for its radius and 3 px hover ring within the control's bounds.
        let end_inset = Space::MD;
        let slider = Slider::new(&self.state)
            .px(end_inset)
            .disabled(self.disabled)
            .accessibility_label(self.label)
            .when_some(self.colors, |slider, (fill, thumb)| {
                slider.bg(fill).text_color(thumb)
            });
        // GPUI paints the unfilled rail at 20% opacity. Back it with a neutral
        // rail of the same height so both ends stay visible over glass.
        let theme = cx.theme();
        let rail = if theme.is_dark() {
            theme.muted_foreground.opacity(0.68)
        } else {
            theme.foreground.opacity(0.72)
        };
        div()
            .relative()
            .flex()
            .flex_1()
            .min_w_0()
            .w_full()
            .when(self.disabled, |el| el.opacity(0.5))
            .child(
                div()
                    .absolute()
                    .inset_0()
                    .px(end_inset)
                    .flex()
                    .items_center()
                    .child(div().w_full().h_1p5().rounded_full().bg(rail)),
            )
            .child(slider)
    }
}
