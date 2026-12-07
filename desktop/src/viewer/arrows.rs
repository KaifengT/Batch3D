use super::Viewer;
use gpui_kit::component::input::{InputEvent, InputState};
use gpui_kit::component::{Size, h_flex, v_flex};
use gpui_kit::prelude::*;
use gpui_kit::*;
use osserein_components::{OssereinInput, OssereinSwitch, OssereinText, text_state};
use osserein_core::Space;

fn positive_size(text: &str) -> Option<f32> {
    text.trim()
        .parse::<f32>()
        .ok()
        .filter(|v| v.is_finite() && *v > 0.)
}

pub(super) fn size_input(
    size: f32,
    window: &mut Window,
    cx: &mut Context<Viewer>,
) -> Entity<InputState> {
    let input = text_state("", window, cx);
    input.update(cx, |field, cx| {
        field.set_value(size.to_string(), window, cx)
    });
    cx.subscribe(&input, |viewer, input, event, cx| match event {
        InputEvent::PressEnter { .. } | InputEvent::Blur => {
            if let Some(size) = positive_size(&input.read(cx).value())
                && size != viewer.settings.line_arrows.size
            {
                viewer.settings.line_arrows.size = size;
                viewer.update_settings(cx);
            }
        }
        InputEvent::Change => cx.notify(),
        _ => {}
    })
    .detach();
    input
}

impl Viewer {
    pub(super) fn arrow_switch(&self, cx: &mut Context<Self>) -> OssereinSwitch {
        OssereinSwitch::new("line-arrows", "Line arrows")
            .checked(self.settings.show_line_arrows)
            .tooltip("Show arrowheads on all line objects")
            .on_change(cx.listener(|viewer, enabled, _, cx| {
                viewer.settings.show_line_arrows = *enabled;
                viewer.update_settings(cx);
            }))
    }

    pub(super) fn arrow_options(&self, cx: &mut Context<Self>) -> impl IntoElement {
        let relative = self.settings.line_arrows.relative;
        let invalid = positive_size(&self.arrow_size.read(cx).value()).is_none();
        v_flex()
            .gap(Space::SM)
            .child(
                h_flex()
                    .gap(Space::SM)
                    .child(
                        div()
                            .flex_1()
                            .min_w_0()
                            .child(OssereinText::caption(if relative {
                                "Arrow size (fraction)"
                            } else {
                                "Arrow size (scene units)"
                            })),
                    )
                    .child(
                        div().w(px(92.)).child(
                            OssereinInput::new(&self.arrow_size)
                                .size(Size::Small)
                                .invalid(invalid),
                        ),
                    ),
            )
            .when(invalid, |body| {
                body.child(OssereinText::caption("Enter a positive arrow size."))
            })
            .child(
                OssereinSwitch::new("relative-arrows", "Scale with line length")
                    .checked(relative)
                    .on_change(cx.listener(|viewer, relative, _, cx| {
                        viewer.settings.line_arrows.relative = *relative;
                        viewer.update_settings(cx);
                    })),
            )
    }
}
