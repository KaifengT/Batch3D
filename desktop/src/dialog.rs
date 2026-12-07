use gpui_kit::component::dialog::{Cancel, Confirm, DialogFooter};
use gpui_kit::prelude::*;
use gpui_kit::*;
use osserein_components::OssereinButton;

/// The Cancel and primary action buttons for Batch3D editor dialogs.
#[derive(IntoElement)]
pub(crate) struct DialogActions(pub &'static str);

impl RenderOnce for DialogActions {
    fn render(self, window: &mut Window, cx: &mut App) -> impl IntoElement {
        // Dispatch on this dialog even when an input or the viewport holds focus.
        let anchor = window
            .use_keyed_state("editor-dialog-actions", cx, |_, cx| cx.focus_handle())
            .read(cx)
            .clone();
        let cancel = anchor.clone();
        DialogFooter::new()
            .child(div().absolute().size_0().track_focus(&anchor))
            .child(
                OssereinButton::new("cancel", "Cancel").on_click(move |_, window, cx| {
                    cancel.dispatch_action(&Cancel, window, cx);
                }),
            )
            .child(
                OssereinButton::new("ok", self.0)
                    .primary()
                    .on_click(move |_, window, cx| {
                        anchor.dispatch_action(&Confirm { secondary: false }, window, cx);
                    }),
            )
    }
}
