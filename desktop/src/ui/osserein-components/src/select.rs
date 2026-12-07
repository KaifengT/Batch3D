//! Select — a single-choice field whose menu is searchable.
//!
//! The state has to be built in a window context, so it is created by
//! [`select_state`] and owned by the view; the widget itself is stateless.

use gpui_kit::component::FocusableExt as _;
use gpui_kit::component::select::{Select, SelectState};
use gpui_kit::prelude::*;
use gpui_kit::*;

/// Build the state a [`OssereinSelect`] renders.
///
/// Items are the labels; the selected value is the label itself, which keeps
/// this wrapper free of a business item type. Build it once — rebuilding it
/// every frame drops the search query and the open menu.
pub fn select_state(
    items: impl IntoIterator<Item = impl Into<String>>,
    window: &mut Window,
    cx: &mut App,
) -> Entity<SelectState<Vec<String>>> {
    let items: Vec<String> = items.into_iter().map(Into::into).collect();
    cx.new(|cx| SelectState::new(items, None, window, cx))
}

/// A select field wearing the design system's radius, height and menu styling.
#[derive(IntoElement)]
pub struct OssereinSelect {
    state: Entity<SelectState<Vec<String>>>,
    placeholder: SharedString,
    disabled: bool,
    cleanable: bool,
}

impl OssereinSelect {
    pub fn new(state: &Entity<SelectState<Vec<String>>>) -> Self {
        Self {
            state: state.clone(),
            placeholder: "请选择".into(),
            disabled: false,
            cleanable: false,
        }
    }

    pub fn placeholder(mut self, placeholder: impl Into<SharedString>) -> Self {
        self.placeholder = placeholder.into();
        self
    }

    pub fn disabled(mut self, disabled: bool) -> Self {
        self.disabled = disabled;
        self
    }

    /// Show a clear button once a value is selected.
    pub fn cleanable(mut self, cleanable: bool) -> Self {
        self.cleanable = cleanable;
        self
    }
}

impl RenderOnce for OssereinSelect {
    fn render(self, _window: &mut Window, cx: &mut App) -> impl IntoElement {
        let mut select = Select::new(&self.state)
            .focus_ring(false)
            .bg(osserein_core::theme::field_fill(cx))
            .placeholder(self.placeholder)
            .cleanable(self.cleanable);
        if self.disabled {
            select = select.disabled(true);
        }
        select
    }
}
