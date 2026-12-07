//! Modal dialogs. Built on GPUI Kit's Dialog / AlertDialog, which require the
//! component Root installed by gpui_kit::open_window.

use std::rc::Rc;

use gpui_kit::component::WindowExt;
use gpui_kit::component::button::ButtonVariant;
use gpui_kit::component::dialog::AlertDialog;
use gpui_kit::component::h_flex;
use gpui_kit::prelude::*;
use gpui_kit::*;
use osserein_core::Space;

use crate::text::OssereinText;

/// A modal confirmation request.
#[derive(Clone, Debug)]
pub struct ConfirmSpec {
    pub title: SharedString,
    pub description: SharedString,
    pub ok_text: SharedString,
    pub cancel_text: SharedString,
    pub danger: bool,
}

impl ConfirmSpec {
    pub fn new(title: impl Into<SharedString>, description: impl Into<SharedString>) -> Self {
        Self {
            title: title.into(),
            description: description.into(),
            ok_text: "确认".into(),
            cancel_text: "取消".into(),
            danger: false,
        }
    }

    pub fn ok_text(mut self, text: impl Into<SharedString>) -> Self {
        self.ok_text = text.into();
        self
    }

    pub fn cancel_text(mut self, text: impl Into<SharedString>) -> Self {
        self.cancel_text = text.into();
        self
    }

    pub fn danger(mut self) -> Self {
        self.danger = true;
        self
    }
}

/// Open a confirm dialog. The callback runs only when the user confirms.
pub fn confirm(
    window: &mut Window,
    cx: &mut App,
    spec: ConfirmSpec,
    on_ok: impl Fn(&mut Window, &mut App) + 'static,
) {
    let on_ok = Rc::new(on_ok);
    window.open_alert_dialog(cx, move |dialog, _window, _cx| {
        let spec = spec.clone();
        let danger = spec.danger;
        let callback = on_ok.clone();
        dialog
            .title(OssereinText::heading(spec.title))
            .description(OssereinText::secondary(spec.description))
            .ok_text(spec.ok_text)
            .cancel_text(spec.cancel_text)
            .show_cancel(true)
            .width(osserein_core::Layout::DIALOG_WIDTH)
            // Default placement is a tenth from the top; a Fluent dialog reads
            // as a modal when it is optically centred in the window.
            .centered()
            .ok_variant(if danger {
                ButtonVariant::Danger
            } else {
                ButtonVariant::Primary
            })
            .on_ok(move |_, window, cx| {
                callback(window, cx);
                true
            })
    });
}

/// Open a dismiss-only information dialog.
pub fn info(
    window: &mut Window,
    cx: &mut App,
    title: impl Into<SharedString>,
    description: impl Into<SharedString>,
) {
    let title = title.into();
    let description = description.into();
    window.open_alert_dialog(cx, move |dialog: AlertDialog, _window, _cx| {
        dialog
            .title(OssereinText::heading(title.clone()))
            .description(OssereinText::secondary(description.clone()))
            .ok_text("知道了")
            .show_cancel(false)
            .width(osserein_core::Layout::DIALOG_WIDTH)
            .centered()
    });
}

/// Footer row used by custom dialog surfaces.
pub fn footer(children: impl IntoIterator<Item = impl IntoElement>) -> impl IntoElement {
    h_flex()
        .w_full()
        .justify_end()
        .gap(Space::SM)
        .children(children)
}
