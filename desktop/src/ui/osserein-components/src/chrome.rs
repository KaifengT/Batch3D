//! Window chrome: the top bar and the status bar.
//!
//! Both were hand-built inside each example before, which is exactly how two
//! near-identical headers drift apart. They live here now and read the same
//! layout tokens as the sidebar.

use gpui_kit::component::status_bar::StatusBar;
use gpui_kit::component::{h_flex, v_flex};
use gpui_kit::prelude::*;
use gpui_kit::*;
use osserein_core::{Layout, Space, active_palette};

/// The bar above the content pane: context on the left, actions on the right.
#[derive(IntoElement)]
pub struct OssereinTopBar {
    left: AnyElement,
    right: AnyElement,
}

impl OssereinTopBar {
    pub fn new() -> Self {
        Self {
            left: div().into_any_element(),
            right: div().into_any_element(),
        }
    }

    /// Page title, breadcrumb or search — whatever the view puts first.
    pub fn left(mut self, left: impl IntoElement) -> Self {
        self.left = left.into_any_element();
        self
    }

    /// Actions, theme switch, density switch.
    pub fn right(mut self, right: impl IntoElement) -> Self {
        self.right = right.into_any_element();
        self
    }
}

impl Default for OssereinTopBar {
    fn default() -> Self {
        Self::new()
    }
}

impl RenderOnce for OssereinTopBar {
    fn render(self, _window: &mut Window, cx: &mut App) -> impl IntoElement {
        let palette = active_palette(cx);
        h_flex()
            .w_full()
            .h(Layout::TITLE_BAR_HEIGHT)
            .flex_shrink_0()
            .items_center()
            .justify_between()
            .gap(Space::MD)
            .px(Space::MD)
            .border_b_1()
            .border_color(palette.border_subtle)
            .child(
                h_flex()
                    .flex_1()
                    .min_w_0()
                    .items_center()
                    .gap(Space::SM)
                    .child(self.left),
            )
            .child(h_flex().items_center().gap(Space::SM).child(self.right))
    }
}

/// The bar along the bottom: shortcuts, counts, build information.
pub fn status_bar(
    left: impl IntoIterator<Item = AnyElement>,
    right: impl IntoIterator<Item = AnyElement>,
    cx: &App,
) -> impl IntoElement {
    let palette = active_palette(cx);
    v_flex()
        .w_full()
        .flex_shrink_0()
        .h(Layout::STATUS_BAR_HEIGHT)
        .justify_center()
        .border_t_1()
        .border_color(palette.border_subtle)
        .child(
            StatusBar::new()
                .left(h_flex().gap(Space::MD).children(left))
                .right(h_flex().gap(Space::MD).children(right)),
        )
}
