use super::{Navigation, Operation, RemoteBrowser};
use gpui_kit::prelude::*;
use gpui_kit::*;

impl RemoteBrowser {
    pub(crate) fn focus_browser(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if self.directory.is_some() {
            window.focus(&self.list_focus, cx);
        } else {
            self.discover_keys(window, cx);
            window.focus(&self.host.read(cx).focus_handle(cx), cx);
        }
    }

    pub(crate) fn connect_if_disconnected(
        &mut self,
        window: &Window,
        cx: &mut Context<Self>,
    ) -> bool {
        if self.directory.is_some() {
            return false;
        }
        if self.operation.is_none() && self.trust.is_none() {
            self.connect(false, window, cx);
        }
        true
    }

    pub(super) fn can_navigate(&self) -> bool {
        matches!(
            self.operation,
            None | Some(Operation::Download { merge: false, .. })
        )
    }

    pub(super) fn navigate(
        &mut self,
        action: Option<Navigation>,
        window: &Window,
        cx: &mut Context<Self>,
    ) {
        match self.operation {
            Some(Operation::Download {
                merge: false,
                cancelling,
            }) => {
                // Finish cancelling the old transfer before starting the latest selection.
                self.pending_navigation = action;
                if !cancelling {
                    self.cancel(cx);
                }
            }
            None => match action {
                Some(Navigation::Open(path)) => self.download(&path, false, window, cx),
                Some(Navigation::Browse(path)) => self.browse(&path, window, cx),
                None => {}
            },
            _ => {}
        }
        cx.notify();
    }

    pub(super) fn list_key_down(
        &mut self,
        event: &KeyDownEvent,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        let key = event.keystroke.key.as_str();
        if !self.list_focus.contains_focused(window, cx)
            || event.keystroke.modifiers.modified()
            || !matches!(key, "up" | "down" | "home" | "end" | "enter" | "backspace")
        {
            return;
        }
        window.prevent_default();
        cx.stop_propagation();
        if !self.can_navigate() {
            return;
        }
        let Some(directory) = &self.directory else {
            return;
        };
        let parent = directory != "/";
        if key == "backspace" {
            if parent && !event.is_held {
                self.navigate(Some(Navigation::Browse("..".into())), window, cx);
            }
            return;
        }
        let filter = self.filter.read(cx).value();
        let rows: Vec<_> = parent
            .then_some(("..", true))
            .into_iter()
            .chain(
                self.entries
                    .iter()
                    .filter(|entry| entry.matches(&filter))
                    .map(|entry| (entry.name.as_str(), entry.folder)),
            )
            .collect();
        let prefix = format!("{}/", directory.trim_end_matches('/'));
        let current = self
            .selected
            .as_deref()
            .and_then(|path| path.strip_prefix(&prefix))
            .and_then(|selected| rows.iter().position(|(name, _)| *name == selected));
        let Some(index) = target_index(key, current, rows.len(), parent) else {
            return;
        };
        let (name, folder) = rows[index];
        let path = format!("{prefix}{name}");
        if key == "enter" {
            if !event.is_held && (folder || self.operation.is_none()) {
                let action = if folder {
                    Navigation::Browse(path)
                } else {
                    Navigation::Open(path)
                };
                self.navigate(Some(action), window, cx);
            }
        } else if current != Some(index) {
            if let Some(row) = index.checked_sub(usize::from(parent)) {
                self.list_scroll.scroll_to_item(row);
            }
            self.selected = Some(path.clone());
            self.navigate((!folder).then_some(Navigation::Open(path)), window, cx);
        }
    }
}

fn target_index(key: &str, current: Option<usize>, count: usize, parent: bool) -> Option<usize> {
    let last = count.checked_sub(1)?;
    match key {
        "down" => Some(current.map_or(usize::from(parent), |i| i + 1).min(last)),
        "up" => Some(current.map_or(last, |i| i.saturating_sub(1))),
        "home" => Some(0),
        "end" => Some(last),
        "enter" => current,
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::target_index;

    #[test]
    fn navigation_selects_visible_entries_and_reaches_the_parent_row() {
        assert_eq!(target_index("down", None, 0, false), None);
        assert_eq!(target_index("down", None, 3, false), Some(0));
        assert_eq!(target_index("down", None, 3, true), Some(1));
        assert_eq!(target_index("up", Some(1), 3, true), Some(0));
        assert_eq!(target_index("down", Some(2), 3, true), Some(2));
        assert_eq!(target_index("enter", None, 1, true), None);
        assert_eq!(target_index("down", None, 1, true), Some(0));
    }
}
