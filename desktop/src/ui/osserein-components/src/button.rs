//! Buttons with Osserein UI defaults.
//!
//! The wrapper keeps every official builder (click, tooltip, focus, keyboard
//! activation) and only fills in density, radius and variant defaults.

use gpui_kit::component::button::{Button, ButtonVariants};
use gpui_kit::component::{ActiveTheme, Disableable, FocusableExt, Icon, Sizable, Size};
use gpui_kit::prelude::*;
use gpui_kit::*;
use osserein_core::{Density, OssereinDensity, Radius};

/// The four button intents Osserein UI exposes. Everything else is a system
/// component concern, not a product decision.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ButtonTone {
    #[default]
    Secondary,
    Primary,
    Ghost,
    Danger,
}

/// A Osserein UI button.
#[derive(IntoElement)]
pub struct OssereinButton {
    inner: Button,
    density: Option<Density>,
    size: Option<Size>,
    tone: ButtonTone,
    has_label: bool,
    square: bool,
    disabled: bool,
    loading: bool,
}

impl OssereinButton {
    pub fn new(id: impl Into<ElementId>, label: impl Into<SharedString>) -> Self {
        Self {
            inner: Button::new(id).label(label),
            density: None,
            size: None,
            tone: ButtonTone::Secondary,
            has_label: true,
            square: false,
            disabled: false,
            loading: false,
        }
    }

    /// Icon-only button. The label is omitted entirely so the official button
    /// takes its square geometry instead of leaving an empty text run.
    pub fn icon_only(id: impl Into<ElementId>, icon: impl Into<Icon>) -> Self {
        Self {
            inner: Button::new(id).icon(icon),
            density: None,
            size: None,
            tone: ButtonTone::Secondary,
            has_label: false,
            square: true,
            disabled: false,
            loading: false,
        }
    }

    /// Pin an explicit control size instead of deriving it from density.
    pub fn size(mut self, size: impl Into<Size>) -> Self {
        self.size = Some(size.into());
        self
    }

    /// Force a square hit area (icon buttons). Height drives the width.
    pub fn square(mut self) -> Self {
        self.square = true;
        self
    }

    /// Set the action's visual intent.
    pub fn tone(mut self, tone: ButtonTone) -> Self {
        self.tone = tone;
        self
    }

    pub fn primary(self) -> Self {
        self.tone(ButtonTone::Primary)
    }

    pub fn secondary(self) -> Self {
        self.tone(ButtonTone::Secondary)
    }

    pub fn ghost(self) -> Self {
        self.tone(ButtonTone::Ghost)
    }

    /// Inline destructive action with a red label.
    pub fn danger(self) -> Self {
        self.tone(ButtonTone::Danger)
    }

    /// Destructive confirmation action, retained for existing callers.
    pub fn danger_solid(self) -> Self {
        self.danger()
    }

    /// Pin a density instead of following the application density global.
    pub fn density(mut self, density: Density) -> Self {
        self.density = Some(density);
        self
    }

    pub fn icon(mut self, icon: impl Into<Icon>) -> Self {
        self.inner = self.inner.icon(icon);
        self
    }

    pub fn loading(mut self, loading: bool) -> Self {
        self.loading = loading;
        self
    }

    pub fn disabled(mut self, disabled: bool) -> Self {
        self.disabled = disabled;
        self
    }

    pub fn tooltip(mut self, text: impl Into<SharedString>) -> Self {
        self.inner = self.inner.tooltip(text);
        self
    }

    pub fn compact(mut self) -> Self {
        self.inner = self.inner.compact();
        self
    }

    pub fn on_click(
        mut self,
        handler: impl Fn(&ClickEvent, &mut Window, &mut App) + 'static,
    ) -> Self {
        self.inner = self.inner.on_click(handler);
        self
    }
}

/// Height for an explicit button size. The medium size follows density, so a
/// compact workbench shrinks its default controls without changing the API.
fn height_for(size: Size, density: Density) -> Pixels {
    match size {
        Size::XSmall => px(24.),
        Size::Small => px(28.),
        Size::Large => px(36.),
        _ => density.control_height(),
    }
}

impl RenderOnce for OssereinButton {
    fn render(self, _window: &mut Window, cx: &mut App) -> impl IntoElement {
        let density = self.density.unwrap_or_else(|| OssereinDensity::current(cx));
        let size = self.size.unwrap_or(if density == Density::Compact {
            Size::Small
        } else {
            Size::Medium
        });
        let height = height_for(size, density);
        let clear = cx.theme().transparent;
        let button = match (self.tone, self.has_label) {
            // Primary already supplies its accent border color for every
            // pointer state. Only its border width is missing.
            (ButtonTone::Primary, true) => self.inner.primary().border_1(),
            (ButtonTone::Danger, true) => self.inner.danger().outline().bg(clear),
            (ButtonTone::Primary, false) => self.inner.primary(),
            (ButtonTone::Danger, false) => self.inner.danger(),
            (ButtonTone::Ghost, false) => self.inner.ghost(),
            // Labeled ghost and secondary actions share the native neutral hairline.
            (ButtonTone::Ghost, true) | (ButtonTone::Secondary, _) => self.inner,
        };
        let button = button
            .with_size(size)
            .rounded(Radius::for_height(height))
            .h(height)
            .loading(self.loading)
            .disabled(self.disabled)
            // The upstream disabled default button otherwise uses the input fill.
            .when(self.disabled, |b| b.bg(clear))
            // Keep the inset so text stays still as an action becomes available.
            .when(self.has_label && (self.disabled || self.loading), |b| {
                b.border_color(clear).focus_ring(false)
            });
        if self.square {
            button.w(height)
        } else {
            button
        }
    }
}
