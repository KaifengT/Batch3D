//! Checkbox and switch controls.

use gpui_kit::component::checkbox::Checkbox;
use gpui_kit::component::switch::Switch;
use gpui_kit::component::text::Text;
use gpui_kit::component::{ActiveTheme as _, Disableable, FocusableExt as _, h_flex};
use gpui_kit::prelude::*;
use gpui_kit::*;
use std::rc::Rc;

/// A labelled checkbox.
#[derive(IntoElement)]
pub struct OssereinCheckbox {
    inner: Checkbox,
}

impl OssereinCheckbox {
    pub fn new(id: impl Into<ElementId>, label: impl Into<Text>) -> Self {
        Self {
            inner: Checkbox::new(id).label(label),
        }
    }

    pub fn checked(mut self, checked: bool) -> Self {
        self.inner = self.inner.checked(checked);
        self
    }

    pub fn disabled(mut self, disabled: bool) -> Self {
        self.inner = self.inner.disabled(disabled);
        self
    }

    pub fn tooltip(mut self, text: impl Into<SharedString>) -> Self {
        self.inner = self.inner.tooltip(text);
        self
    }

    pub fn on_change(mut self, handler: impl Fn(&bool, &mut Window, &mut App) + 'static) -> Self {
        self.inner = self.inner.on_change(handler);
        self
    }
}

impl RenderOnce for OssereinCheckbox {
    fn render(self, _window: &mut Window, _cx: &mut App) -> impl IntoElement {
        self.inner
    }
}

type SwitchHandler = Rc<dyn Fn(&bool, &mut Window, &mut App)>;

/// A full-width switch row with the label on the left and the control on the right.
#[derive(IntoElement)]
pub struct OssereinSwitch {
    id: ElementId,
    label: SharedString,
    checked: bool,
    disabled: bool,
    tooltip: Option<SharedString>,
    on_change: Option<SwitchHandler>,
}

impl OssereinSwitch {
    pub fn new(id: impl Into<ElementId>, label: impl Into<SharedString>) -> Self {
        Self {
            id: id.into(),
            label: label.into(),
            checked: false,
            disabled: false,
            tooltip: None,
            on_change: None,
        }
    }

    pub fn checked(mut self, checked: bool) -> Self {
        self.checked = checked;
        self
    }

    pub fn disabled(mut self, disabled: bool) -> Self {
        self.disabled = disabled;
        self
    }

    pub fn tooltip(mut self, text: impl Into<SharedString>) -> Self {
        self.tooltip = Some(text.into());
        self
    }

    pub fn on_change(mut self, handler: impl Fn(&bool, &mut Window, &mut App) + 'static) -> Self {
        self.on_change = Some(Rc::new(handler));
        self
    }
}

impl RenderOnce for OssereinSwitch {
    fn render(self, _window: &mut Window, cx: &mut App) -> impl IntoElement {
        let checked = self.checked;
        let label = div()
            .id((self.id.clone(), "label"))
            .flex_1()
            .min_w_0()
            .text_sm()
            .line_height(px(20.))
            .child(self.label.clone())
            .when(self.disabled, |label| {
                label
                    .text_color(cx.theme().muted_foreground)
                    .cursor_not_allowed()
            })
            .when_some(
                self.on_change.clone().filter(|_| !self.disabled),
                |label, change| {
                    label
                        .cursor_pointer()
                        .on_click(move |_, window, cx| change(&!checked, window, cx))
                },
            );
        let switch = Switch::new(self.id)
            .accessibility_label(self.label)
            .checked(checked)
            .disabled(self.disabled)
            .focus_ring(false)
            .when_some(self.tooltip, |switch, text| switch.tooltip(text))
            .when_some(self.on_change, |switch, change| {
                switch.on_change(move |checked, window, cx| change(checked, window, cx))
            });
        h_flex()
            .w_full()
            .gap_2()
            .child(label)
            .child(div().flex_shrink_0().child(switch))
    }
}
