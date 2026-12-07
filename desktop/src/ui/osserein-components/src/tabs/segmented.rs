//! Filled, draggable selection for GPUI's unstyled tab primitives.

use super::{OssereinTabs, SelectHandler};
use gpui_kit::base::{Tab, Tabs, Transition, TransitionState};
use gpui_kit::component::ActiveTheme;
use gpui_kit::prelude::*;
use gpui_kit::*;
use osserein_core::{Motion, OssereinDensity, Radius, Space};
use std::{cell::Cell, rc::Rc, time::Duration};

#[derive(Clone, Copy)]
struct Grid {
    columns: usize,
    rows: usize,
}

impl Grid {
    fn cell(self, bounds: Bounds<Pixels>) -> Size<Pixels> {
        size(
            bounds.size.width / self.columns as f32,
            bounds.size.height / self.rows as f32,
        )
    }

    fn origin(self, index: usize, cell: Size<Pixels>) -> Point<Pixels> {
        point(
            cell.width * (index % self.columns) as f32,
            cell.height * (index / self.columns) as f32,
        )
    }

    fn index(self, position: Point<Pixels>, bounds: Bounds<Pixels>) -> usize {
        let cell = self.cell(bounds);
        let local = position - bounds.origin;
        let col = ((local.x / cell.width).floor() as usize).min(self.columns - 1);
        let row = ((local.y / cell.height).floor() as usize).min(self.rows - 1);
        row * self.columns + col
    }
}

#[derive(Clone, Copy)]
struct Press {
    index: usize,
    start: Point<Pixels>,
    current: Point<Pixels>,
    moved: bool,
}

impl Press {
    fn move_to(&mut self, position: Point<Pixels>) {
        self.current = position;
        let delta = self.current - self.start;
        self.moved |= delta.x.abs().max(delta.y.abs()) >= Space::XXS;
    }

    fn preview(self, grid: Grid, bounds: Bounds<Pixels>) -> Point<Pixels> {
        let cell = grid.cell(bounds);
        let delta = self.current - self.start;
        let target = grid.origin(self.index, cell) + delta;
        point(
            target.x.clamp(Pixels::ZERO, bounds.size.width - cell.width),
            target
                .y
                .clamp(Pixels::ZERO, bounds.size.height - cell.height),
        )
    }

    fn release(mut self, position: Point<Pixels>, grid: Grid, bounds: Bounds<Pixels>) -> usize {
        self.move_to(position);
        self.target(grid, bounds)
    }

    fn target(self, grid: Grid, bounds: Bounds<Pixels>) -> usize {
        if !self.moved {
            return self.index;
        }
        let thumb = Bounds::new(
            bounds.origin + self.preview(grid, bounds),
            grid.cell(bounds),
        );
        grid.index(thumb.center(), bounds)
    }
}

struct State {
    bounds: Cell<Bounds<Pixels>>,
    press: Cell<Option<Press>>,
    motion: TransitionState<Point<Pixels>>,
    focus: FocusHandle,
    _activation: Subscription,
}

struct Options {
    count: usize,
    disabled: Vec<usize>,
    selected: Option<usize>,
    handler: Option<SelectHandler>,
}

impl Options {
    fn enabled(&self, index: usize) -> bool {
        index < self.count && !self.disabled.contains(&index)
    }

    fn select(&self, index: usize, window: &mut Window, cx: &mut App) {
        if self.enabled(index)
            && let Some(handler) = &self.handler
        {
            handler(&index, window, cx);
        }
    }

    fn keyboard_target(&self, key: &str, columns: usize) -> Option<usize> {
        let first = || (0..self.count).find(|&i| self.enabled(i));
        let last = || (0..self.count).rev().find(|&i| self.enabled(i));
        let step = match key {
            "home" => return first(),
            "end" => return last(),
            "left" => -1,
            "right" => 1,
            "up" if columns < self.count => -(columns as isize),
            "down" if columns < self.count => columns as isize,
            "space" | "enter" => return self.selected.or_else(first),
            _ => return None,
        };
        let Some(mut next) = self.selected else {
            return if step > 0 { first() } else { last() };
        };
        loop {
            next = next.checked_add_signed(step)?;
            if next >= self.count {
                return None;
            }
            if self.enabled(next) {
                return Some(next);
            }
        }
    }
}

pub(super) fn render(tabs: OssereinTabs, window: &mut Window, cx: &mut App) -> AnyElement {
    let count = tabs.labels.len();
    if count == 0 {
        return div().into_any_element();
    }
    let columns = tabs
        .columns
        .unwrap_or(count)
        .min(count)
        .min(u16::MAX as usize);
    let grid = Grid {
        columns,
        rows: count.div_ceil(columns),
    };
    let options = Rc::new(Options {
        count,
        disabled: tabs.disabled,
        selected: tabs.selected.filter(|index| *index < count),
        handler: tabs.on_select,
    });
    let state = window
        .use_keyed_state((tabs.id.clone(), "slider"), cx, |window, cx| {
            let activation =
                cx.observe_window_activation(window, |state: &mut Rc<State>, window, cx| {
                    if !window.is_window_active() && state.press.take().is_some() {
                        cx.notify();
                    }
                });
            Rc::new(State {
                bounds: Cell::default(),
                press: Cell::default(),
                motion: Default::default(),
                focus: cx.focus_handle().tab_stop(true),
                _activation: activation,
            })
        })
        .read(cx)
        .clone();
    let view = window.current_view();
    let height = OssereinDensity::current(cx).control_height();
    let radius = Radius::for_height(height);
    let cell_height = height - Space::XS;
    let inner_radius = radius - Space::XXS;
    let interactive = options.handler.is_some() && (0..count).any(|i| options.enabled(i));
    let mut track = Tabs::new(tabs.id.clone())
        .min_w_0()
        .flex_shrink_0()
        .rounded(radius)
        .border_1()
        .border_color(cx.theme().border)
        .bg(cx.theme().tokens.tab_bar_segmented)
        .p(Space::XXS);
    if interactive {
        let focus_color = cx.theme().ring;
        let keys = options.clone();
        let key_state = state.clone();
        let down = state.clone();
        let down_options = options.clone();
        track = track
            .track_focus(&state.focus)
            .tab_index(0)
            .focus_visible(move |s| s.border_color(focus_color))
            .on_key_down(move |event, window, cx| {
                let key = event.keystroke.key.as_str();
                if event.keystroke.modifiers.modified() {
                    return;
                }
                if key == "escape" && key_state.press.take().is_some() {
                    cx.notify(view);
                } else if key_state.press.get().is_none()
                    && let Some(index) = keys.keyboard_target(key, columns)
                {
                    keys.select(index, window, cx);
                } else {
                    return;
                }
                window.prevent_default();
                cx.stop_propagation();
            })
            .capture_any_mouse_down(move |event, window, cx| {
                if event.button != MouseButton::Left {
                    return;
                }
                let index = grid.index(event.position, down.bounds.get());
                if !down_options.enabled(index) {
                    return;
                }
                down.focus.focus(window, cx);
                down.press.set(Some(Press {
                    index,
                    start: event.position,
                    current: event.position,
                    moved: false,
                }));
                cx.notify(view);
                window.prevent_default();
                cx.stop_propagation();
            });
    }

    let paint_state = state.clone();
    let paint_options = options.clone();
    let indicator = canvas(
        |_, _, _| {},
        move |bounds, _, window, cx| {
            paint_state.bounds.set(bounds);
            let press = paint_state.press.get();
            let cell = grid.cell(bounds);
            let target = match press {
                Some(p) if p.moved => Some(p.preview(grid, bounds)),
                _ => press
                    .map(|p| p.index)
                    .or(paint_options.selected)
                    .map(|i| grid.origin(i, cell)),
            };
            if let Some(target) = target {
                // During a drag the pointer owns the thumb. On release the same
                // motion channel eases from the last painted position into its cell.
                let duration = if press.is_some_and(|p| p.moved) {
                    0
                } else {
                    Motion::FAST
                };
                let offset = paint_state
                    .motion
                    .sample(
                        target,
                        Transition::new(Duration::from_millis(duration)),
                        window,
                        cx,
                    )
                    .value;
                let thumb = Bounds::new(bounds.origin + offset, cell);
                window.paint_quad(fill(thumb, cx.theme().primary).corner_radii(inner_radius));
            }
            if !interactive {
                return;
            }
            // Window capture-phase listeners keep a gesture owned by its initial
            // control while crossing segments, the panel edge, or the 3D viewport.
            let moving = paint_state.clone();
            window.on_mouse_event(move |event: &MouseMoveEvent, phase, _, cx| {
                if phase != DispatchPhase::Capture {
                    return;
                }
                let Some(mut press) = moving.press.get() else {
                    return;
                };
                if event.pressed_button == Some(MouseButton::Left) {
                    press.move_to(event.position);
                    moving.press.set(Some(press));
                } else {
                    moving.press.set(None);
                }
                cx.notify(view);
                cx.stop_propagation();
            });
            let releasing = paint_state.clone();
            let options = paint_options.clone();
            window.on_mouse_event(move |event: &MouseUpEvent, phase, window, cx| {
                if phase != DispatchPhase::Capture || event.button != MouseButton::Left {
                    return;
                }
                let Some(press) = releasing.press.take() else {
                    return;
                };
                let target = press.release(event.position, grid, releasing.bounds.get());
                options.select(target, window, cx);
                cx.notify(view);
                window.prevent_default();
                cx.stop_propagation();
            });
        },
    )
    .absolute()
    .inset_0();

    let mut cells = div()
        .relative()
        .grid()
        .grid_cols_min_content(columns as u16)
        .child(indicator);
    for (index, label) in tabs.labels.into_iter().enumerate() {
        let description = tabs.descriptions.get(index);
        let tooltip = description.filter(|text| *text != &label && state.press.get().is_none());
        let enabled = options.enabled(index);
        let is_selected = options.selected == Some(index);
        let tab = Tab::new(("segment", index))
            .selected(is_selected)
            .disabled(!enabled)
            .accessibility_label(description.unwrap_or(&label).clone())
            .set_position(index + 1, count)
            .h(cell_height)
            .min_w_0()
            .px(if columns > 4 { Space::XXS } else { Space::SM })
            .rounded(inner_radius)
            .text_sm()
            .line_height(relative(1.25))
            .whitespace_nowrap()
            .text_color(if is_selected {
                cx.theme().primary_foreground
            } else {
                cx.theme().tab_foreground
            })
            .when(!enabled, |t| t.opacity(0.55))
            .when(enabled && interactive, |t| {
                let options = options.clone();
                t.cursor_pointer().on_click(move |event, window, cx| {
                    // Pointer release is handled once at the track. Preserve
                    // the base tab's synthetic accessibility and touch clicks.
                    if !matches!(event, ClickEvent::Mouse(_)) {
                        options.select(index, window, cx);
                    }
                })
            })
            .when_some(tooltip, |t, text| t.tooltip(crate::tooltip(text.clone())))
            // Ellipsize to the cell width without masking glyphs at the text baseline.
            .child(div().min_w_0().text_ellipsis().child(label));
        cells = cells.child(tab);
    }
    track.child(cells).into_any_element()
}

#[cfg(test)]
mod tests {
    use super::{Grid, Options, Press};
    use gpui_kit::{Bounds, point, px, size};

    #[test]
    fn dragging_from_an_edge_preserves_the_grab_offset_and_stays_on_the_track() {
        let grid = Grid {
            columns: 3,
            rows: 2,
        };
        let bounds = Bounds::new(point(px(100.), px(30.)), size(px(270.), px(60.)));
        let start = point(px(109.), px(38.));
        let mut press = Press {
            index: grid.index(start, bounds),
            start,
            current: start,
            moved: true,
        };
        press.current = point(px(222.), px(66.));
        assert_eq!(press.preview(grid, bounds), point(px(113.), px(28.)));
        assert_eq!(grid.index(press.current, bounds), 4);
        press.current = point(px(456.), px(128.));
        assert_eq!(press.preview(grid, bounds), point(px(180.), px(30.)));
        assert_eq!(grid.index(press.current, bounds), 5);
    }

    #[test]
    fn releasing_with_an_off_center_grip_snaps_the_thumb_to_its_nearest_cell() {
        let grid = Grid {
            columns: 3,
            rows: 2,
        };
        let bounds = Bounds::new(point(px(0.), px(0.)), size(px(300.), px(60.)));
        let start = point(px(98.), px(28.));
        let press = Press {
            index: 0,
            start,
            current: start,
            moved: false,
        };
        assert_eq!(press.release(point(px(102.), px(32.)), grid, bounds), 0);
        assert_eq!(press.release(point(px(155.), px(47.)), grid, bounds), 4);
    }

    #[test]
    fn grid_navigation_skips_unavailable_options_and_handles_no_selection() {
        let mut options = Options {
            count: 6,
            disabled: vec![0, 2],
            selected: None,
            handler: None,
        };
        assert_eq!(options.keyboard_target("right", 3), Some(1));
        assert_eq!(options.keyboard_target("end", 3), Some(5));
        options.selected = Some(1);
        assert_eq!(options.keyboard_target("right", 3), Some(3));
        assert_eq!(options.keyboard_target("down", 3), Some(4));
        assert_eq!(options.keyboard_target("left", 3), None);
        assert_eq!(options.keyboard_target("enter", 3), Some(1));
    }
}
