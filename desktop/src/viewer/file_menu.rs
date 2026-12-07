use super::Viewer;
use gpui_kit::component::{ActiveTheme as _, v_flex};
use gpui_kit::prelude::*;
use gpui_kit::*;
use osserein_core::{Radius, Space};
use std::rc::Rc;

#[derive(Clone)]
pub(crate) struct FileAction {
    text: &'static str,
    enabled: bool,
    run: Rc<dyn Fn(&mut Window, &mut App)>,
}

impl FileAction {
    pub(crate) fn new(text: &'static str, run: impl Fn(&mut Window, &mut App) + 'static) -> Self {
        Self {
            text,
            enabled: true,
            run: Rc::new(run),
        }
    }

    pub(crate) fn disabled(mut self, disabled: bool) -> Self {
        self.enabled = !disabled;
        self
    }
}

pub(super) struct FileMenu {
    position: Point<Pixels>,
    actions: Rc<[FileAction]>,
    highlighted: Option<usize>,
    focus: FocusHandle,
    previous_focus: Option<FocusHandle>,
}

pub(crate) fn file_menu_row(
    row: impl IntoElement,
    id: impl Into<ElementId>,
    actions: Vec<FileAction>,
    owner: WeakEntity<Viewer>,
) -> impl IntoElement {
    let actions: Rc<[FileAction]> = actions.into();
    let open = move |position, window: &mut Window, cx: &mut App| {
        let _ = owner.update(cx, |viewer, cx| {
            viewer.dismiss_file_menu(window, cx);
            let previous_focus = window.focused(cx);
            let focus = cx.focus_handle();
            window.focus(&focus, cx);
            viewer.file_menu = Some(FileMenu {
                position,
                actions: actions.clone(),
                highlighted: None,
                focus,
                previous_focus,
            });
            cx.notify();
        });
        cx.stop_propagation();
    };
    let touch_open = open.clone();
    div()
        .id(id)
        .relative()
        .flex_shrink_0()
        .on_mouse_down(MouseButton::Right, move |event, window, cx| {
            open(event.position, window, cx);
        })
        .child(
            canvas(
                |bounds, window, _| window.insert_hitbox(bounds, HitboxBehavior::Normal),
                move |_, hitbox, window, _| {
                    window.on_mouse_event(move |event: &LongPressEvent, phase, window, cx| {
                        if phase.bubble()
                            && event.phase == TouchPhase::Started
                            && !window.default_prevented()
                            && hitbox.is_hovered(window)
                        {
                            window.prevent_default();
                            touch_open(event.start_position, window, cx);
                        }
                    });
                },
            )
            .absolute()
            .inset_0(),
        )
        .child(row)
}

impl Viewer {
    fn dismiss_file_menu(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if let Some(menu) = self.file_menu.take() {
            if menu.focus.is_focused(window)
                && let Some(previous) = menu.previous_focus
            {
                window.focus(&previous, cx);
            }
            cx.notify();
        }
    }

    fn run_file_action(&mut self, index: usize, window: &mut Window, cx: &mut Context<Self>) {
        let Some(action) = self
            .file_menu
            .as_ref()
            .and_then(|menu| menu.actions.get(index))
            .filter(|action| action.enabled)
            .cloned()
        else {
            return;
        };
        self.dismiss_file_menu(window, cx);
        window.defer(cx, move |window, cx| (action.run)(window, cx));
    }

    pub(super) fn file_context_menu(&self, cx: &mut Context<Self>) -> Option<AnyElement> {
        let menu = self.file_menu.as_ref()?;
        let mut body = v_flex()
            .id("file-context-menu")
            .role(Role::Menu)
            .track_focus(&menu.focus)
            .relative()
            .occlude()
            .min_w(px(140.))
            .p(Space::XS)
            .border_1()
            .border_color(cx.theme().border)
            .rounded(Radius::MD)
            .shadow_md()
            .child(self.frosted_backdrop(Radius::MD, cx))
            .on_mouse_down_out(cx.listener(|v, _, window, cx| v.dismiss_file_menu(window, cx)))
            .on_key_down(cx.listener(|v, e: &KeyDownEvent, window, cx| {
                let Some(menu) = v.file_menu.as_mut() else {
                    return;
                };
                match e.keystroke.key.as_str() {
                    "escape" => v.dismiss_file_menu(window, cx),
                    "enter" => {
                        if let Some(index) = menu.highlighted {
                            v.run_file_action(index, window, cx);
                        }
                    }
                    key @ ("up" | "down") => {
                        let mut enabled = menu
                            .actions
                            .iter()
                            .enumerate()
                            .filter_map(|(index, action)| action.enabled.then_some(index));
                        let current = menu.highlighted;
                        menu.highlighted = if key == "down" {
                            enabled
                                .clone()
                                .find(|&i| current.is_none_or(|old| i > old))
                                .or_else(|| enabled.next())
                        } else {
                            enabled
                                .clone()
                                .rfind(|&i| current.is_none_or(|old| i < old))
                                .or_else(|| enabled.next_back())
                        };
                        cx.notify();
                    }
                    _ => {}
                }
                cx.stop_propagation();
            }));
        for (index, action) in menu.actions.iter().enumerate() {
            let active = menu.highlighted == Some(index);
            let tint = cx.theme().foreground.opacity(0.10);
            body = body.child(
                div()
                    .id(("file-context-item", index))
                    .role(Role::MenuItem)
                    .aria_label(action.text)
                    .aria_selected(active)
                    .text_sm()
                    .px(Space::SM)
                    .py(Space::XS)
                    .rounded(Radius::SM)
                    .when(!action.enabled, |row| {
                        row.text_color(cx.theme().muted_foreground)
                    })
                    .when(action.enabled, |row| {
                        row.cursor_pointer()
                            .when(active, |row| row.bg(tint))
                            .on_hover(cx.listener(move |v, hovered, _, cx| {
                                if *hovered && let Some(menu) = v.file_menu.as_mut() {
                                    menu.highlighted = Some(index);
                                    cx.notify();
                                }
                            }))
                            .on_click(cx.listener(move |v, _, window, cx| {
                                v.run_file_action(index, window, cx)
                            }))
                    })
                    .child(action.text),
            );
        }
        Some(
            deferred(
                anchored()
                    .position(menu.position)
                    .snap_to_window_with_margin(Space::SM)
                    .child(body),
            )
            .with_priority(gpui_kit::base::POPUP_PRIORITY)
            .into_any_element(),
        )
    }
}
