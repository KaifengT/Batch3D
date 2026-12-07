//! Loading placeholders.
//!
//! A skeleton holds the shape of the content that is coming, so the layout does
//! not jump when it arrives. It is not a spinner: use `OssereinSpinner` when the
//! shape is unknown.

use gpui_kit::component::{h_flex, v_flex};
use gpui_kit::prelude::*;
use gpui_kit::*;
use osserein_core::{Radius, Space, active_palette};

/// One placeholder block.
#[derive(IntoElement)]
pub struct OssereinSkeleton {
    width: Length,
    height: Pixels,
    circle: bool,
}

impl OssereinSkeleton {
    /// A full-width line of the given height.
    pub fn new() -> Self {
        Self {
            width: Length::Auto,
            height: px(12.),
            circle: false,
        }
    }

    /// A round placeholder — an avatar or an icon slot.
    pub fn circle(size: Pixels) -> Self {
        Self {
            width: Length::Definite(size.into()),
            height: size,
            circle: true,
        }
    }

    pub fn width(mut self, width: impl Into<Length>) -> Self {
        self.width = width.into();
        self
    }

    pub fn height(mut self, height: impl Into<Pixels>) -> Self {
        self.height = height.into();
        self
    }
}

impl Default for OssereinSkeleton {
    fn default() -> Self {
        Self::new()
    }
}

impl RenderOnce for OssereinSkeleton {
    fn render(self, _window: &mut Window, cx: &mut App) -> impl IntoElement {
        let palette = active_palette(cx);
        div()
            .w(self.width)
            .h(self.height)
            .flex_shrink_0()
            .bg(palette.surface_secondary)
            .border_1()
            .border_color(palette.border_subtle)
            .when(self.circle, |this| this.rounded_full())
            .when(!self.circle, |this| this.rounded(Radius::XS))
    }
}

/// A block of text placeholders: one wide line, then `lines - 1` shorter ones.
pub fn skeleton_text_lines(lines: usize, cx: &App) -> impl IntoElement {
    let _ = cx;
    v_flex()
        .w_full()
        .gap(Space::SM)
        .children((0..lines.max(1)).map(|index| {
            let width = if index == 0 {
                100.
            } else if index + 1 == lines {
                60.
            } else {
                88.
            };
            OssereinSkeleton::new()
                .width(relative(width / 100.))
                .height(px(10.))
                .into_any_element()
        }))
}

/// A row that mirrors a list item: square thumb, two text lines.
pub fn skeleton_list_row(cx: &App) -> impl IntoElement {
    let _ = cx;
    h_flex()
        .w_full()
        .items_center()
        .gap(Space::MD)
        .child(OssereinSkeleton::circle(px(32.)))
        .child(
            v_flex()
                .flex_1()
                .gap(Space::XS)
                .child(
                    OssereinSkeleton::new()
                        .width(relative(0.55))
                        .height(px(10.)),
                )
                .child(
                    OssereinSkeleton::new()
                        .width(relative(0.32))
                        .height(px(10.)),
                ),
        )
}
