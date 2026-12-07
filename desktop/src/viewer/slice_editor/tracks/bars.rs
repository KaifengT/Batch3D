use super::gesture::{Handle, Placement, Press};
use super::{PITCH, SliceEdit, Viewer, bar_color, bar_ink};
use crate::batch_slice::SliceBar;
use gpui_kit::assets::IconName;
use gpui_kit::base::Button;
use gpui_kit::component::{ActiveTheme, Icon};
use gpui_kit::prelude::*;
use gpui_kit::*;
use osserein_core::{Radius, Space};

pub(super) struct BarView {
    pub id: usize,
    pub column: usize,
    pub active: bool,
    placement: Placement,
}

impl BarView {
    pub fn new(
        bar: &SliceBar,
        viewer: &Viewer,
        gesture: &Entity<Option<Press>>,
        window: &mut Window,
        cx: &mut Context<Viewer>,
    ) -> Self {
        let held = gesture
            .read(cx)
            .as_ref()
            .filter(|p| matches!(&p.handle, Handle::Bar(id) if *id == bar.id))
            .map(Press::left);
        let placement =
            Placement::new(("slice-bar-position", bar.id), bar.column, held, window, cx);
        let column = if held.is_some() {
            viewer.slicer.snap_column(bar.id, placement.preview_column)
        } else {
            bar.column
        };
        Self {
            id: bar.id,
            column,
            active: viewer.slicer.active_id == Some(bar.id),
            placement,
        }
    }

    pub fn guide(&self, cx: &App) -> impl IntoElement + use<> {
        div()
            .absolute()
            .top(Space::SM)
            .bottom(Space::XS)
            .left(self.placement.left + Space::SM)
            .w(PITCH)
            .rounded(Radius::for_height(Space::XL))
            .bg(bar_ink(self.id, cx).opacity(if self.active { 0.15 } else { 0.08 }))
    }

    pub fn handle(
        &self,
        max_column: usize,
        gesture: &Entity<Option<Press>>,
        viewer: &Viewer,
        cx: &mut Context<Viewer>,
    ) -> Button {
        let id = self.id;
        let column = self.column;
        let ink = bar_ink(id, cx);
        let solid = bar_color(id, cx);
        let foreground = if self.active {
            cx.theme().primary_foreground
        } else {
            ink
        };
        let focus = cx.theme().ring;
        let busy = viewer.slicer_busy();
        let description = format!("Slice bar {} · drag to move", id + 1);
        let handle = Button::new(("slice-bar-handle", id))
            .absolute()
            .top_0()
            .left(self.placement.left + Space::XXS)
            .w(PITCH - Space::XS)
            .h(Space::XL)
            .flex()
            .gap(Space::XXS)
            .items_center()
            .justify_center()
            .rounded(Radius::for_height(Space::XL))
            .border_1()
            .border_color(if self.active {
                solid
            } else {
                ink.opacity(0.65)
            })
            .bg(if self.active {
                solid
            } else {
                solid.opacity(0.16)
            })
            .text_color(foreground)
            .text_xs()
            .font_weight(FontWeight::SEMIBOLD)
            .disabled(busy)
            .selected(self.active)
            .focus_visible(move |s| s.border_color(focus))
            .accessibility_label(format!(
                "Slice bar {}, column {}. Use left and right arrows to move.",
                id + 1,
                column + 1
            ))
            .when(gesture.read(cx).is_none(), |b| {
                b.tooltip(osserein_components::tooltip(description))
            })
            .child(Icon::new(IconName::GripVertical).size(Space::MD))
            .child((id + 1).to_string());
        if busy {
            return handle;
        }
        let handle = handle.on_key_down(cx.listener(move |v, event: &KeyDownEvent, window, cx| {
            if event.keystroke.modifiers.modified() {
                return;
            }
            let occupied = |c: &usize| v.slicer.bars.iter().any(|b| b.column == *c);
            let next = match event.keystroke.key.as_str() {
                "left" => (0..column).rev().find(|c| !occupied(c)),
                "right" => (column + 1..=max_column).find(|c| !occupied(c)),
                _ => return,
            };
            if let Some(next) = next {
                v.edit_slicer(SliceEdit::MoveBar(id, next), cx);
            }
            window.prevent_default();
            cx.stop_propagation();
        }));
        self.placement
            .bind(handle, Handle::Bar(id), max_column, gesture, cx)
    }
}
