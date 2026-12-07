use gpui_kit::component::WindowExt;
use gpui_kit::component::notification::{Notification, NotificationDelivery};
use gpui_kit::{AnyWindowHandle, App, SharedString, Window};
use osserein_components::configure_toast_layer;
use osserein_core::{Layout, Space};

pub(super) struct Feedback {
    window: AnyWindowHandle,
    slice_warning: Option<SharedString>,
}

struct SliceWarning;

impl Feedback {
    pub(super) fn new(window: &Window, cx: &mut App) -> Self {
        configure_toast_layer(cx, Layout::TITLE_BAR_HEIGHT + Space::SM);
        Self {
            window: window.window_handle(),
            slice_warning: None,
        }
    }

    pub(super) fn info(&self, message: String, cx: &mut App) {
        // Progress messages sent by a Python script share a single transient slot.
        if message.is_empty() {
            self.with_window(cx, |window, cx| window.remove_notification::<Self>(cx));
        } else {
            self.push(Notification::info(message).id::<Self>(), cx);
        }
    }

    pub(super) fn success(&self, message: impl Into<SharedString>, cx: &mut App) {
        let message = message.into();
        self.push(
            Notification::success(message.clone()).id1::<Self>(message),
            cx,
        );
    }

    pub(super) fn warning(&self, message: impl Into<SharedString>, cx: &mut App) {
        let message = message.into();
        self.push(
            Notification::warning(message.clone()).id1::<Self>(message),
            cx,
        );
    }

    /// Scrubbing can cross many missing keys in one gesture. Keep one toast for the slicer.
    pub(super) fn set_slice_warning(&mut self, message: Option<String>, cx: &mut App) {
        let message = message.map(SharedString::from);
        if self.slice_warning == message {
            return;
        }
        self.slice_warning = message.clone();
        if let Some(message) = message {
            self.push(Notification::warning(message).id::<SliceWarning>(), cx);
        } else {
            self.with_window(cx, |window, cx| {
                window.remove_notification::<SliceWarning>(cx)
            });
        }
    }

    pub(super) fn error(&self, message: impl Into<SharedString>, cx: &mut App) {
        let message = message.into();
        self.push(
            Notification::error(message.clone()).id1::<Self>(message),
            cx,
        );
    }

    fn push(&self, note: Notification, cx: &mut App) {
        self.with_window(cx, move |window, cx| {
            window.push_notification(note.delivery(NotificationDelivery::InApp), cx);
        });
    }

    fn with_window(&self, cx: &mut App, update: impl FnOnce(&mut Window, &mut App) + 'static) {
        let handle = self.window;
        // A result can arrive from a worker or from inside this window's event handler.
        cx.defer(move |cx| {
            let _ = handle.update(cx, |_, window, cx| update(window, cx));
        });
    }
}
