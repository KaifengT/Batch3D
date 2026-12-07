use super::{Operation, RemoteBrowser};
use gpui_kit::assets::IconName;
use gpui_kit::base::{Button, Transition, transition};
use gpui_kit::component::progress::Progress;
use gpui_kit::component::{ActiveTheme as _, Disableable as _, Icon, Sizable as _, h_flex};
use gpui_kit::prelude::*;
use gpui_kit::*;
use osserein_core::{Motion, Radius, Space};
use serde_json::json;
use std::time::Duration;

impl RemoteBrowser {
    pub(super) fn connection_header(&self, window: &mut Window, cx: &mut Context<Self>) -> Div {
        let downloading = matches!(self.operation, Some(Operation::Download { .. }));
        let opacity = transition(
            "sftp-download-header-opacity",
            if downloading { 1_f32 } else { 0. },
            Transition::new(Duration::from_millis(Motion::BASE)).ease(ease_in_out),
            window,
            cx,
        );
        // Both layers occupy the same row. Keep the active controls on top
        // when a transfer starts, finishes or reverses an unfinished fade.
        let server = (opacity < 1.).then(|| self.server_row(cx).opacity(1. - opacity));
        let download = (opacity > 0.).then(|| self.download_row(cx).opacity(opacity));
        let header = div().relative().w_full().h_6().flex_shrink_0();
        if downloading {
            header.children(server).children(download)
        } else {
            header.children(download).children(server)
        }
    }

    fn server_row(&self, cx: &mut Context<Self>) -> Div {
        let server = self.server.clone().unwrap_or_default();
        h_flex()
            .absolute()
            .inset_0()
            .gap(Space::XS)
            .child(
                Icon::new(IconName::Server)
                    .small()
                    .text_color(cx.theme().muted_foreground),
            )
            .child(
                div()
                    .id("sftp-host")
                    .flex_1()
                    .min_w_0()
                    .text_sm()
                    .whitespace_nowrap()
                    .text_ellipsis()
                    .tooltip(osserein_components::tooltip(server.clone()))
                    .child(server),
            )
            .child(
                crate::file_controls::icon_button(
                    "remote-disconnect",
                    IconName::Unplug,
                    "Disconnect from server",
                )
                .disabled(self.operation.is_some())
                .on_click(cx.listener(|v, _, window, cx| {
                    v.request(Operation::Browse, json!({"op": "disconnect"}), window, cx);
                })),
            )
    }

    fn download_row(&self, cx: &mut Context<Self>) -> Div {
        let (label, can_cancel) = match self.operation {
            Some(Operation::Download {
                cancelling: true, ..
            }) => ("Cancelling download…", false),
            Some(Operation::Download { .. }) => ("Cancel download", true),
            _ => ("Cancel download", false),
        };
        // The cancel action keeps the same red when the application theme changes.
        let red = osserein_core::dark_palette().danger;
        let cancel = Button::new("cancel-remote-download")
            .size_6()
            .flex_shrink_0()
            .flex()
            .items_center()
            .justify_center()
            .rounded(Radius::SM)
            .text_color(red)
            .when(can_cancel, |button| {
                button
                    .cursor_pointer()
                    .hover(move |b| b.bg(red.opacity(0.23)))
                    .active(move |b| b.bg(red.opacity(0.34)))
            })
            .focus_visible(move |b| b.border_1().border_color(red))
            .disabled(!can_cancel)
            .accessibility_label(label)
            .tooltip(osserein_components::tooltip(label))
            .on_click(cx.listener(|v, _, _, cx| v.cancel(cx)))
            .child(Icon::new(IconName::X).small());
        h_flex()
            .absolute()
            .inset_0()
            .gap(Space::SM)
            .child(
                div().flex_1().min_w_0().child(
                    Progress::new("sftp-progress")
                        .accessibility_label("Download progress")
                        .small()
                        .color(cx.theme().primary)
                        .value(self.progress.unwrap_or_default())
                        .loading(self.progress.is_none()),
                ),
            )
            .child(
                div()
                    .w(px(76.))
                    .flex_shrink_0()
                    .whitespace_nowrap()
                    .text_right()
                    .text_sm()
                    .child(self.rate.label()),
            )
            .child(cancel)
    }
}
