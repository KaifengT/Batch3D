//! Text input with Osserein UI density and focus defaults.

use gpui_kit::component::input::{Input, InputState, Textarea, TextareaState};
use gpui_kit::component::{ActiveTheme, FocusableExt as _, Sizable};
use gpui_kit::prelude::*;
use gpui_kit::*;
use osserein_core::{Density, OssereinDensity, active_palette};

/// Create an input state. App code owns the entity; the widget is a view.
pub fn text_state(
    placeholder: impl Into<SharedString>,
    window: &mut Window,
    cx: &mut App,
) -> Entity<InputState> {
    let placeholder = placeholder.into();
    cx.new(|cx| InputState::new(window, cx).placeholder(placeholder))
}

/// Create a multi-line input state with auto-grow bounds.
pub fn area_state(
    placeholder: impl Into<SharedString>,
    rows: usize,
    window: &mut Window,
    cx: &mut App,
) -> Entity<TextareaState> {
    let placeholder = placeholder.into();
    cx.new(|cx| {
        TextareaState::new(window, cx)
            .placeholder(placeholder)
            .auto_grow(rows, rows + 6)
    })
}

/// Height the underlying input paints for a given size, in pixels.
fn size_height(size: gpui_kit::component::Size) -> Pixels {
    use gpui_kit::component::Size;
    match size {
        Size::Large => px(44.),
        Size::Small => px(24.),
        Size::XSmall => px(20.),
        _ => px(32.),
    }
}

/// A single-line input.
#[derive(IntoElement)]
pub struct OssereinInput {
    inner: Input,
    density: Option<Density>,
    size: Option<gpui_kit::component::Size>,
    /// Draws the field with the danger border. The caption below the field says
    /// what went wrong; the border is what tells the eye *which* field it is, so
    /// a validation demo without it is only half there.
    invalid: bool,
}

impl OssereinInput {
    pub fn new(state: &Entity<InputState>) -> Self {
        Self {
            inner: Input::new(state).cleanable(true).focus_ring(false),
            density: None,
            size: None,
            invalid: false,
        }
    }

    /// Pin an explicit control size instead of deriving it from density.
    pub fn size(mut self, size: impl Into<gpui_kit::component::Size>) -> Self {
        self.size = Some(size.into());
        self
    }

    /// Pin a density instead of following the application density global.
    pub fn density(mut self, density: Density) -> Self {
        self.density = Some(density);
        self
    }

    pub fn disabled(mut self, disabled: bool) -> Self {
        self.inner = self.inner.disabled(disabled);
        self
    }

    pub fn prefix(mut self, prefix: impl IntoElement) -> Self {
        self.inner = self.inner.prefix(prefix);
        self
    }

    pub fn suffix(mut self, suffix: impl IntoElement) -> Self {
        self.inner = self.inner.suffix(suffix);
        self
    }

    pub fn mask_toggle(mut self) -> Self {
        self.inner = self.inner.mask_toggle();
        self
    }

    /// Mark the field as failed validation (danger border).
    pub fn invalid(mut self, invalid: bool) -> Self {
        self.invalid = invalid;
        self
    }
}

impl RenderOnce for OssereinInput {
    fn render(self, _window: &mut Window, cx: &mut App) -> impl IntoElement {
        let density = self.density.unwrap_or_else(|| OssereinDensity::current(cx));
        let size = self.size.unwrap_or(if density == Density::Compact {
            gpui_kit::component::Size::Small
        } else {
            gpui_kit::component::Size::Medium
        });
        let palette = active_palette(cx);
        // The component owns its height ladder (Medium `h_8` = 32, Small
        // `h_6` = 24); an outer `.h()` is overridden inside `Input::render`,
        // so density is expressed by picking the size, not by pinning a height.
        if self.size.is_none() {
            debug_assert_eq!(size_height(size), density.input_height());
        }
        let border = if self.invalid {
            palette.danger
        } else {
            palette.border_strong
        };
        self.inner
            .with_size(size)
            // The corner follows the field's own height so the 44 px large field
            // and the 24 px compact one do not share one radius.
            .rounded(osserein_core::Radius::for_height(size_height(size)))
            .bg(osserein_core::theme::field_fill(cx))
            .border_color(border)
    }
}

/// A multi-line text area.
#[derive(IntoElement)]
pub struct OssereinTextarea {
    inner: Textarea,
}

impl OssereinTextarea {
    pub fn new(state: &Entity<TextareaState>) -> Self {
        Self {
            inner: Textarea::new(state),
        }
    }

    pub fn height(mut self, height: impl Into<gpui_kit::DefiniteLength>) -> Self {
        self.inner = self.inner.h(height);
        self
    }
}

impl RenderOnce for OssereinTextarea {
    fn render(self, _window: &mut Window, cx: &mut App) -> impl IntoElement {
        // Textarea exposes a single switch for the native border and focus ring.
        self.inner
            .bordered(false)
            .border_1()
            .border_color(field_border(cx))
            .bg(osserein_core::theme::field_fill(cx))
    }
}

/// Use the theme's input border for wrapper containers that frame an input.
pub fn field_border(cx: &App) -> Hsla {
    cx.theme().input
}
