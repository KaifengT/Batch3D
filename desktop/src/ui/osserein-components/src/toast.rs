//! In-app toast notifications.

use gpui_kit::component::notification::Notification;
use gpui_kit::component::{Theme, WindowExt};
use gpui_kit::*;

/// Toast severity.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ToastKind {
    Info,
    Success,
    Warning,
    Error,
}

/// Push a toast into the current window's notification layer.
pub fn toast(window: &mut Window, cx: &mut App, kind: ToastKind, message: impl Into<SharedString>) {
    let message = message.into();
    let note = match kind {
        ToastKind::Info => Notification::info(message),
        ToastKind::Success => Notification::success(message),
        ToastKind::Warning => Notification::warning(message),
        ToastKind::Error => Notification::error(message),
    };
    window.push_notification(note, cx);
}

/// Configure the toast layer for an application window.
///
/// GPUI Kit places the notification stack just under the title bar, so an app
/// that draws a toolbar with controls on the right has those controls covered
/// by every toast. Call this once with `title bar + toolbar` height (for
/// example `Layout::TITLE_BAR_HEIGHT + Layout::TOOLBAR_HEIGHT + Space::SM`).
///
/// The stack is capped at three toasts: upstream defaults to ten, which on a
/// 900-point window covers the whole content column. Older toasts are dropped
/// first, and every toast still auto-hides on its own timer.
pub fn configure_toast_layer(cx: &mut App, inset: Pixels) {
    Theme::update(cx, |theme| {
        theme.notification.margins.top = inset;
        theme.notification.max_items = 3;
    });
}
