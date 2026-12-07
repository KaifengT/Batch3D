use super::{SliceCandidate, SliceEdit, Viewer, bar_color, bar_ink, dimensions, icon_button};
use gpui_kit::assets::IconName;
use gpui_kit::base::{Button, transition};
use gpui_kit::component::scroll::ScrollableElement as _;
use gpui_kit::component::{ActiveTheme, Disableable, h_flex, v_flex};
use gpui_kit::prelude::*;
use gpui_kit::*;
use osserein_core::{Radius, Space};

mod bars;
mod gesture;

use bars::BarView;
use gesture::{Handle, Placement, Press, drag_events, snap_transition};

// Every track uses the same cell pitch so dimensions line up across rows.
const PITCH: Pixels = px(46.);

struct Track<'a> {
    data: &'a SliceCandidate,
    row: usize,
    offset: usize,
    bars: &'a [BarView],
    max_offset: usize,
    busy: bool,
}

impl Track<'_> {
    fn render(
        self,
        gesture: &Entity<Option<Press>>,
        window: &mut Window,
        cx: &mut Context<Viewer>,
    ) -> impl IntoElement + use<> {
        let data = self.data;
        let row = self.row;
        let removing = data.id.clone();
        let title = h_flex()
            .gap(Space::XS)
            .items_center()
            .child(
                div()
                    .max_w(px(146.))
                    .truncate()
                    .text_sm()
                    .font_weight(FontWeight::MEDIUM)
                    .child(data.label.clone()),
            )
            .child(
                div()
                    .text_xs()
                    .text_color(cx.theme().muted_foreground)
                    .child(dimensions(data)),
            )
            .child(
                icon_button(
                    ("slice-remove", row),
                    IconName::X,
                    format!("Remove {}", data.label),
                )
                .disabled(self.busy)
                .on_click(cx.listener(move |v, _, _, cx| {
                    v.edit_slicer(SliceEdit::Remove(removing.clone()), cx)
                })),
            );
        let held = gesture
            .read(cx)
            .as_ref()
            .filter(|p| matches!(&p.handle, Handle::Track { id, .. } if id == &data.id))
            .map(Press::left);
        let placement = Placement::new(
            (ElementId::from("slice-track-position"), data.id.clone()),
            self.offset,
            held,
            window,
            cx,
        );
        let aligned = |bar: &BarView| {
            bar.column
                .checked_sub(placement.preview_column)
                .filter(|axis| data.axes.contains(axis))
        };
        let height = Space::XL;
        let radius = Radius::for_height(height);
        let theme = cx.theme();
        let surface = div()
            .absolute()
            .inset_0()
            .rounded(radius)
            .border_1()
            .border_color(theme.border)
            .bg(theme.tokens.tab_bar_segmented);
        let mut strip = h_flex()
            .relative()
            .flex_shrink_0()
            .ml(placement.left)
            .w(PITCH * data.shape.len() as f32)
            .h(height)
            .child(surface);
        for bar in self.bars {
            let Some(axis) = aligned(bar) else {
                continue;
            };
            let color = bar_color(bar.id, cx);
            let thumb = transition(
                (
                    ElementId::from(("slice-axis-thumb", bar.id)),
                    data.id.clone(),
                ),
                PITCH * axis as f32,
                snap_transition(),
                window,
                cx,
            );
            strip = strip.child(
                div()
                    .absolute()
                    .left(thumb + Space::XXS)
                    .top(Space::XXS)
                    .bottom(Space::XXS)
                    .w(PITCH - Space::XS)
                    .rounded(radius - Space::XXS)
                    .bg(if bar.active {
                        color
                    } else {
                        color.opacity(0.22)
                    }),
            );
        }
        for (axis, length) in data.shape.iter().enumerate() {
            let enabled = data.axes.contains(&axis);
            let bar = self.bars.iter().find(|bar| aligned(bar) == Some(axis));
            let column = self.offset + axis;
            let label = if data.suffixes.is_some() {
                "Keys".to_string()
            } else {
                format!("D{}", axis + 1)
            };
            let description = if enabled {
                format!("{} · {} · {} values", data.label, label, length)
            } else {
                format!("{} · {} is required for display", data.label, label)
            };
            let theme = cx.theme();
            let ink = match bar {
                Some(bar) if bar.active => theme.primary_foreground,
                Some(bar) => bar_ink(bar.id, cx),
                None if enabled => theme.tab_foreground,
                None => theme.muted_foreground,
            };
            let focus = theme.ring;
            let cell = Button::new((SharedString::from(format!("slice-axis-{row}")), axis))
                .w(PITCH)
                .h(height)
                .flex_shrink_0()
                .flex()
                .items_center()
                .justify_center()
                .rounded(radius)
                .text_sm()
                .line_height(relative(1.25))
                .text_color(ink)
                .when(!enabled, |b| b.opacity(0.55))
                .disabled(self.busy || !enabled)
                .focus_visible(move |s| s.border_1().border_color(focus))
                .accessibility_label(description.clone())
                .when(gesture.read(cx).is_none(), |b| {
                    b.tooltip(osserein_components::tooltip(description))
                })
                .child(label);
            let cell = if enabled && !self.busy {
                placement.bind(
                    cell,
                    Handle::Track {
                        id: data.id.clone(),
                        column,
                    },
                    self.max_offset,
                    gesture,
                    cx,
                )
            } else {
                cell
            };
            strip = strip.child(cell);
        }
        v_flex()
            .flex_shrink_0()
            .gap(Space::XXS)
            .child(title)
            .child(strip)
    }
}

pub(super) fn board(viewer: &Viewer, window: &mut Window, cx: &mut Context<Viewer>) -> AnyElement {
    let gesture = window.use_keyed_state("slice-track-press", cx, |window, cx| {
        cx.observe_window_activation(window, |press: &mut Option<Press>, window, cx| {
            if !window.is_window_active() && press.take().is_some() {
                cx.notify();
            }
        })
        .detach();
        None
    });
    let rows: Vec<_> = viewer
        .slicer
        .rows
        .iter()
        .filter_map(|r| {
            viewer
                .slice_candidates()
                .iter()
                .find(|c| c.id == r.id)
                .map(|c| (r.offset, c))
        })
        .collect();
    let rank = rows.iter().map(|(_, c)| c.shape.len()).max().unwrap_or(1);
    let last_bar = viewer
        .slicer
        .bars
        .iter()
        .map(|b| b.column)
        .max()
        .unwrap_or(0);
    let last_track = rows.iter().map(|(offset, _)| *offset).max().unwrap_or(0);
    // Leave at least one empty column past the bars to park a track on its own.
    let max_offset = (rank - 1).max(last_bar + 1).max(last_track);
    let last_axis = rows
        .iter()
        .map(|(offset, c)| offset + c.shape.len().saturating_sub(1))
        .max()
        .unwrap_or(0);
    let max_column = last_axis
        .max(last_bar + 1)
        .max(crate::batch_slice::MAX_SLICE_BARS - 1);
    let width = PITCH * (max_column + 1).max(max_offset + rank) as f32 + Space::LG;
    let mut bars: Vec<_> = viewer
        .slicer
        .bars
        .iter()
        .map(|b| BarView::new(b, viewer, &gesture, window, cx))
        .collect();
    // When moving across another handle, keep the grabbed one on top.
    bars.sort_by_key(|bar| bar.active);
    let handles = div()
        .relative()
        .w_full()
        .h(Space::XL)
        .flex_shrink_0()
        .children(
            bars.iter()
                .map(|b| b.handle(max_column, &gesture, viewer, cx)),
        );
    let table = v_flex()
        .relative()
        .flex_shrink_0()
        .min_w_full()
        .w(width)
        .min_h_full()
        .p(Space::SM)
        .pb(Space::LG)
        .gap(Space::SM)
        .children(bars.iter().map(|b| b.guide(cx)))
        .child(drag_events(gesture.clone(), cx.weak_entity()))
        .child(handles)
        .children(rows.into_iter().enumerate().map(|(row, (offset, data))| {
            Track {
                data,
                row,
                offset,
                bars: &bars,
                max_offset,
                busy: viewer.slicer_busy(),
            }
            .render(&gesture, window, cx)
        }));
    div()
        .id("slice-track-board")
        .size_full()
        .overflow_scrollbar()
        .child(table)
        .into_any_element()
}
