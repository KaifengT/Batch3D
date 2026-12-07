use super::{Tool, Viewer};
use gpui_kit::component::{ActiveTheme as _, Sizable as _, h_flex, v_flex};
use gpui_kit::prelude::*;
use gpui_kit::*;
use osserein_components::{OssereinButton, OssereinText};
use osserein_core::icons::{Icon, IconName};
use osserein_core::{IconSize, Layout, Radius, Space};

pub(super) struct FloatingWindow {
    // Keep the requested size so shrinking and restoring the main window is reversible.
    preferred: Bounds<Pixels>,
    pointer_down: Point<Pixels>,
}

impl Default for FloatingWindow {
    fn default() -> Self {
        Self {
            preferred: Bounds::new(point(Space::LG, Space::LG), size(px(380.), px(390.))),
            pointer_down: Point::default(),
        }
    }
}

#[derive(Clone, Copy)]
enum Operation {
    Move,
    Resize,
}

#[derive(Clone, Copy)]
struct WindowDrag {
    operation: Operation,
    start: Bounds<Pixels>,
}

// On a very small viewport, give the available space to the content first.
fn margin(extent: Pixels, minimum: Pixels) -> Pixels {
    ((extent - minimum) * 0.5).clamp(px(0.), Space::SM)
}

const MIN_WIDTH: Pixels = px(280.);
const MIN_HEIGHT: Pixels = px(176.);

fn fit(rect: Bounds<Pixels>, viewport: Size<Pixels>) -> Bounds<Pixels> {
    let mx = margin(viewport.width, MIN_WIDTH);
    let my = margin(viewport.height, MIN_HEIGHT);
    let width = rect.size.width.min(viewport.width - mx * 2.);
    let height = rect.size.height.min(viewport.height - my * 2.);
    Bounds::new(
        point(
            rect.origin
                .x
                .clamp(mx, (viewport.width - width - mx).max(mx)),
            rect.origin
                .y
                .clamp(my, (viewport.height - height - my).max(my)),
        ),
        size(width, height),
    )
}

impl WindowDrag {
    fn bounds(self, delta: Point<Pixels>, viewport: Size<Pixels>) -> Bounds<Pixels> {
        let mut rect = fit(self.start, viewport);
        match self.operation {
            Operation::Move => rect.origin = rect.origin + delta,
            Operation::Resize => {
                let right = viewport.width - margin(viewport.width, MIN_WIDTH);
                let bottom = viewport.height - margin(viewport.height, MIN_HEIGHT);
                rect.size.width = (rect.size.width + delta.x)
                    .max(MIN_WIDTH)
                    .min(right - rect.origin.x);
                rect.size.height = (rect.size.height + delta.y)
                    .max(MIN_HEIGHT)
                    .min(bottom - rect.origin.y);
            }
        }
        fit(rect, viewport)
    }
}

impl Viewer {
    pub(super) fn tool_window(
        &self,
        tool: Tool,
        content: AnyElement,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        let title = if tool == Tool::Render && self.lighting_editor.is_some() {
            "Lighting"
        } else {
            tool.title()
        };
        let preferred = self.floating.preferred;
        let owner = cx.weak_entity();
        let backdrop = self.frosted_backdrop(Radius::LG, cx);
        let close = OssereinButton::icon_only("tool-close", IconName::Close)
            .compact()
            .ghost()
            .tooltip("Close tool window")
            .on_click(cx.listener(|v, _, window, cx| v.close_tool(window, cx)));

        // Measure against the actual viewport during layout, including the first frame
        // after opening or resizing. Only the panel's hitbox occludes the scene.
        container_query(move |viewport, _, cx| {
            let rect = fit(preferred, viewport);
            let accent = cx.theme().link;
            let grip = |part, operation, el: Div| {
                let owner = owner.clone();
                el.id(part)
                    .on_mouse_down(MouseButton::Left, move |e, _, cx| {
                        let _ = owner.update(cx, |v, _| v.floating.pointer_down = e.position);
                    })
                    .on_drag(
                        WindowDrag {
                            operation,
                            start: rect,
                        },
                        |_, _, _, cx| cx.new(|_| EmptyView),
                    )
            };
            let drag_bar = grip(
                "tool-move",
                Operation::Move,
                h_flex()
                    .flex_1()
                    .h_full()
                    .min_w_0()
                    .gap(Space::SM)
                    .cursor_move()
                    .child(
                        Icon::new(tool.icon())
                            .with_size(IconSize::MD)
                            .text_color(accent),
                    )
                    .child(OssereinText::subheading(title)),
            );
            let resize = grip(
                "tool-resize",
                Operation::Resize,
                div()
                    .absolute()
                    .bottom_0()
                    .right_0()
                    .size(Space::XL)
                    .flex()
                    .items_center()
                    .justify_center()
                    .rounded_br(Radius::LG)
                    .cursor(CursorStyle::ResizeUpLeftDownRight)
                    .text_color(cx.theme().muted_foreground)
                    .hover(move |s| s.text_color(accent))
                    .child(Icon::new(IconName::ResizeCorner).with_size(IconSize::SM)),
            );
            let panel = v_flex()
                .id("floating-tool-window")
                .absolute()
                .left(rect.origin.x)
                .top(rect.origin.y)
                .w(rect.size.width)
                .h(rect.size.height)
                .rounded(Radius::LG)
                .overflow_hidden()
                .shadow_lg()
                .border_1()
                .border_color(cx.theme().border)
                .occlude()
                .on_drag_move(move |e: &DragMoveEvent<WindowDrag>, _, cx| {
                    let drag = *e.drag(cx);
                    let _ = owner.update(cx, |v, cx| {
                        let next =
                            drag.bounds(e.event.position - v.floating.pointer_down, viewport);
                        if next != v.floating.preferred {
                            v.floating.preferred = next;
                            cx.notify();
                        }
                    });
                    cx.stop_propagation();
                })
                .child(backdrop)
                .child(
                    h_flex()
                        .flex_shrink_0()
                        .h(Layout::TITLE_BAR_HEIGHT)
                        .pl(Space::LG)
                        .pr(Space::SM)
                        .border_b_1()
                        .border_color(cx.theme().border.opacity(0.68))
                        .child(drag_bar)
                        .child(close),
                )
                .child(
                    v_flex()
                        .flex_1()
                        .min_h_0()
                        .min_w_0()
                        .overflow_hidden()
                        .p(Space::MD)
                        .child(content),
                )
                .child(resize);
            div().relative().size_full().child(panel)
        })
        .absolute()
        .inset_0()
        .into_any_element()
    }
}

#[cfg(test)]
mod tests {
    use super::{FloatingWindow, Operation, WindowDrag, fit};
    use gpui_kit::{Bounds, point, px, size};

    #[test]
    fn move_stops_at_viewport_edges() {
        let viewport = size(px(800.), px(600.));
        let drag = WindowDrag {
            operation: Operation::Move,
            start: FloatingWindow::default().preferred,
        };
        let far = drag.bounds(point(px(900.), px(900.)), viewport);
        assert_eq!(far.size, drag.start.size);
        assert_eq!(far.bottom_right(), point(px(792.), px(592.)));
        let near = drag.bounds(point(px(-900.), px(-900.)), viewport);
        assert_eq!(near.origin, point(px(8.), px(8.)));
    }

    #[test]
    fn resize_keeps_the_title_corner_fixed_and_fits_tiny_viewports() {
        let viewport = size(px(750.), px(520.));
        let start = Bounds::new(point(px(210.), px(120.)), size(px(340.), px(240.)));
        let drag = WindowDrag {
            start,
            operation: Operation::Resize,
        };
        let large = drag.bounds(point(px(1000.), px(1000.)), viewport);
        assert_eq!(large.origin, start.origin);
        assert_eq!(large.bottom_right(), point(px(742.), px(512.)));
        let small = drag.bounds(point(px(-1000.), px(-1000.)), viewport);
        assert_eq!(small.size, size(px(280.), px(176.)));
        let tiny = size(px(128.), px(80.));
        assert_eq!(fit(large, tiny), Bounds::new(point(px(0.), px(0.)), tiny));
    }
}
