use super::{PITCH, SliceEdit, Viewer};
use gpui_kit::base::{Button, Transition, TransitionState};
use gpui_kit::prelude::*;
use gpui_kit::*;
use osserein_core::{Motion, Space};
use std::time::Duration;

#[derive(Clone)]
pub(super) enum Handle {
    Track { id: String, column: usize },
    Bar(usize),
}

impl Handle {
    fn click(&self) -> SliceEdit {
        match self {
            Self::Track { column, .. } => SliceEdit::Column(*column),
            Self::Bar(id) => SliceEdit::SelectBar(*id),
        }
    }

    fn drop_at(&self, column: usize) -> SliceEdit {
        match self {
            Self::Track { id, .. } => SliceEdit::Offset(id.clone(), column),
            Self::Bar(id) => SliceEdit::MoveBar(*id, column),
        }
    }
}

pub(super) struct Press {
    pub handle: Handle,
    start_left: Pixels,
    max_column: usize,
    origin: Pixels,
    delta: Pixels,
    dragged: bool,
    motion: TransitionState<Pixels>,
}

impl Press {
    fn move_to(&mut self, x: Pixels) {
        self.delta = x - self.origin;
        self.dragged |= self.delta.abs() >= Space::XS;
    }

    pub fn left(&self) -> Pixels {
        let delta = if self.dragged {
            self.delta
        } else {
            Pixels::ZERO
        };
        (self.start_left + delta).clamp(Pixels::ZERO, PITCH * self.max_column as f32)
    }
}

pub(super) fn snap_transition() -> Transition {
    Transition::new(Duration::from_millis(Motion::FAST))
}

pub(super) struct Placement {
    pub left: Pixels,
    pub preview_column: usize,
    pub held: bool,
    motion: TransitionState<Pixels>,
}

impl Placement {
    pub fn new(
        key: impl Into<ElementId>,
        column: usize,
        held_left: Option<Pixels>,
        window: &mut Window,
        cx: &mut Context<Viewer>,
    ) -> Self {
        let motion = window
            .use_keyed_state(key, cx, |_, _| TransitionState::<Pixels>::default())
            .read(cx)
            .clone();
        let (target, transition) = match held_left {
            Some(left) => (left, Transition::new(Duration::ZERO)),
            None => (PITCH * column as f32, snap_transition()),
        };
        Self {
            left: motion.sample(target, transition, window, cx).value,
            preview_column: (target / PITCH).round() as usize,
            held: held_left.is_some(),
            motion,
        }
    }

    pub fn bind(
        &self,
        button: Button,
        handle: Handle,
        max_column: usize,
        state: &Entity<Option<Press>>,
        cx: &mut Context<Viewer>,
    ) -> Button {
        let start_left = self.left;
        let motion = self.motion.clone();
        let click = handle.clone();
        let gesture = state.clone();
        button
            .cursor(if self.held {
                CursorStyle::ClosedHand
            } else {
                CursorStyle::OpenHand
            })
            .capture_any_mouse_down(cx.listener(move |v, e: &MouseDownEvent, window, cx| {
                if e.button != MouseButton::Left {
                    return;
                }
                gesture.update(cx, |press, cx| {
                    *press = Some(Press {
                        handle: handle.clone(),
                        start_left,
                        max_column,
                        origin: e.position.x,
                        delta: Pixels::ZERO,
                        dragged: false,
                        motion: motion.clone(),
                    });
                    cx.notify();
                });
                if let Handle::Bar(id) = &handle
                    && v.slicer.active_id != Some(*id)
                {
                    v.edit_slicer(SliceEdit::SelectBar(*id), cx);
                }
                window.prevent_default();
                cx.stop_propagation();
            }))
            .on_click(cx.listener(move |v, e, _, cx| {
                if !matches!(e, ClickEvent::Mouse(_)) {
                    // Keyboard and accessibility activation bypass the captured pointer gesture.
                    v.edit_slicer(click.click(), cx);
                }
            }))
    }
}

pub(super) fn drag_events(
    state: Entity<Option<Press>>,
    viewer: WeakEntity<Viewer>,
) -> impl IntoElement {
    canvas(
        |_, _, _| (),
        move |_, (), window, _| {
            let moving = state.clone();
            window.on_mouse_event(move |event: &MouseMoveEvent, phase, _, cx| {
                if phase != DispatchPhase::Capture || moving.read(cx).is_none() {
                    return;
                }
                moving.update(cx, |press, cx| {
                    if event.pressed_button == Some(MouseButton::Left) {
                        if let Some(p) = press {
                            p.move_to(event.position.x);
                        }
                    } else {
                        *press = None;
                    }
                    cx.notify();
                });
                cx.stop_propagation();
            });
            let releasing = state.clone();
            window.on_mouse_event(move |event: &MouseUpEvent, phase, window, cx| {
                if phase != DispatchPhase::Capture
                    || event.button != MouseButton::Left
                    || releasing.read(cx).is_none()
                {
                    return;
                }
                let pressed = releasing.update(cx, |press, cx| {
                    cx.notify();
                    press.take()
                });
                if let Some(mut p) = pressed {
                    p.move_to(event.position.x);
                    let edit = if p.dragged {
                        // The release can arrive before the final pointer position paints.
                        let left = p.left();
                        p.motion
                            .sample(left, Transition::new(Duration::ZERO), window, cx);
                        p.handle.drop_at((left / PITCH).round() as usize)
                    } else {
                        p.handle.click()
                    };
                    let _ = viewer.update(cx, |v, cx| v.edit_slicer(edit, cx));
                }
                window.prevent_default();
                cx.stop_propagation();
            });
        },
    )
    .absolute()
    .inset_0()
}

#[cfg(test)]
mod tests {
    use super::{Handle, PITCH, Press};
    use gpui_kit::base::TransitionState;
    use gpui_kit::{Pixels, px};

    #[test]
    fn regrabbing_a_settling_handle_preserves_its_visible_position() {
        for handle in [
            Handle::Track {
                id: "cloud".into(),
                column: 1,
            },
            Handle::Bar(2),
        ] {
            let mut press = Press {
                handle,
                start_left: px(30.),
                max_column: 3,
                origin: px(200.),
                delta: Pixels::ZERO,
                dragged: false,
                motion: TransitionState::default(),
            };
            press.move_to(px(203.));
            assert!(!press.dragged);
            assert_eq!(press.left(), px(30.));
            press.move_to(px(221.));
            assert_eq!(press.left(), px(51.));
            press.move_to(px(400.));
            assert_eq!(press.left(), PITCH * 3.);
            press.move_to(px(120.));
            assert_eq!(press.left(), Pixels::ZERO);
        }
    }
}
