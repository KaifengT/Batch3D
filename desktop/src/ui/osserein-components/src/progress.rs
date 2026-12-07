//! Linear and circular progress indicators.

use crate::text::OssereinText;
use gpui_kit::component::ActiveTheme;
use gpui_kit::component::progress::{Progress, ProgressCircle};
use gpui_kit::prelude::*;
use gpui_kit::*;

/// A determinate linear progress bar. `value` is a percentage (0.0-100.0),
/// matching GPUI Kit's `Progress::value` contract.
#[derive(IntoElement)]
pub struct OssereinProgress {
    id: ElementId,
    value: f32,
    loading: bool,
}

impl OssereinProgress {
    pub fn new(id: impl Into<ElementId>, value: f32) -> Self {
        Self {
            id: id.into(),
            value: value.clamp(0.0, 100.0),
            loading: false,
        }
    }

    pub fn loading(mut self) -> Self {
        self.loading = true;
        self
    }
}

impl RenderOnce for OssereinProgress {
    fn render(self, _window: &mut Window, cx: &mut App) -> impl IntoElement {
        Progress::new(self.id)
            .value(self.value)
            .loading(self.loading)
            .color(cx.theme().primary)
    }
}

/// A ring for a single value: a diameter large enough to hold a centred caption.
///
/// Diameters below 40 px cannot hold a two-digit number, so summary rings start
/// there. For a bare inline indicator with no text, use `OssereinSpinner`.
pub fn ring(
    id: impl Into<ElementId>,
    value: f32,
    diameter: Pixels,
    label: impl Into<SharedString>,
) -> AnyElement {
    ProgressCircle::new(id)
        .value(value.clamp(0.0, 100.0))
        .size(diameter)
        .child(OssereinText::caption(label).tone(crate::TextTone::Primary))
        .into_any_element()
}
