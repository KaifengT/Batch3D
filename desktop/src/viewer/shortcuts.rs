use super::{Input, Tool, Viewer, browser, filename};
use gpui_kit::prelude::*;
use gpui_kit::{KeyDownEvent, Modifiers, Window};

impl Viewer {
    pub(super) fn focus_objects(&self, fit_distance: bool) {
        if !self.selected_ids.is_empty() {
            self.workers.input(Input::FocusObjects {
                generation: self.loaded,
                ids: self.selected_ids.clone(),
                fit_distance,
            });
        } else if fit_distance {
            self.workers.input(Input::Fit(None));
        }
    }

    pub(super) fn handle_shortcut(
        &mut self,
        event: &KeyDownEvent,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        let key = event.keystroke.key.as_str();
        let modifiers = event.keystroke.modifiers;
        // GPUI inputs (including numeric editors and password fields) own their editing shortcuts.
        if window
            .context_stack()
            .iter()
            .any(|context| context.contains("Input"))
        {
            return;
        }
        let command = Modifiers::secondary_key(cx);
        let command_shift = Modifiers {
            shift: true,
            ..command
        };
        match (key, modifiers) {
            ("a", m) if m == command => {
                self.select_all_objects();
                cx.notify();
            }
            ("c", m) if m == command && !event.is_held => self.copy_frame(window, cx),
            ("o", m) if (m == command || m == command_shift) && !event.is_held => {
                self.choose(m.shift, window, cx);
            }
            _ if modifiers.modified() => return,
            ("escape", _) if self.surface_menu.take().is_some() => cx.notify(),
            ("escape", _) if self.active_tool.is_some() => self.close_tool(window, cx),
            ("enter", _) if self.active_tool == Some(Tool::Files) && self.remote_tab => {
                if !self
                    .remote
                    .update(cx, |remote, cx| remote.connect_if_disconnected(window, cx))
                {
                    return;
                }
            }
            ("space", _) if self.focus.is_focused(window) && !self.selected_ids.is_empty() => {
                self.focus_objects(false);
            }
            ("f", _) => self.focus_objects(true),
            ("up" | "down", _)
                if !self.remote_tab
                    && (self.focus.is_focused(window) || self.active_tool == Some(Tool::Files)) =>
            {
                self.step_local_file(key == "up", cx);
            }
            _ => return,
        }
        window.prevent_default();
        cx.stop_propagation();
    }

    fn step_local_file(&mut self, previous: bool, cx: &mut Context<Self>) {
        let filter = self.file_filter.read(cx).value();
        let mut visible = self
            .files
            .iter()
            .enumerate()
            .filter(|(_, file)| {
                browser::matches_file(
                    &filename(&file.path),
                    &self.local_file_label(&file.path),
                    &filter,
                )
            })
            .map(|(i, _)| i);
        let next = if previous {
            visible
                .rev()
                .find(|i| self.current.is_none_or(|current| *i < current))
        } else {
            visible.find(|i| self.current.is_none_or(|current| *i > current))
        };
        if let Some(i) = next {
            self.select_file(i, cx);
        }
    }
}
