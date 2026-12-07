//! Inline links inside body copy.
//!
//! A link goes to somewhere else; a button does something here. If the text
//! would still make sense as a sentence without a box around it, it is a link.

use std::rc::Rc;

use gpui_kit::component::link::Link;
use gpui_kit::prelude::*;
use gpui_kit::*;

use crate::ClickHandler;

/// A text link.
#[derive(IntoElement)]
pub struct OssereinLink {
    id: ElementId,
    label: SharedString,
    href: Option<SharedString>,
    disabled: bool,
    on_click: Option<ClickHandler>,
}

impl OssereinLink {
    pub fn new(id: impl Into<ElementId>, label: impl Into<SharedString>) -> Self {
        Self {
            id: id.into(),
            label: label.into(),
            href: None,
            disabled: false,
            on_click: None,
        }
    }

    /// Documented destination. Shown in the status bar on hover.
    pub fn href(mut self, href: impl Into<SharedString>) -> Self {
        self.href = Some(href.into());
        self
    }

    pub fn disabled(mut self, disabled: bool) -> Self {
        self.disabled = disabled;
        self
    }

    pub fn on_click(
        mut self,
        handler: impl Fn(&ClickEvent, &mut Window, &mut App) + 'static,
    ) -> Self {
        self.on_click = Some(Rc::new(handler));
        self
    }
}

impl RenderOnce for OssereinLink {
    fn render(self, _window: &mut Window, _cx: &mut App) -> impl IntoElement {
        let mut link = Link::new(self.id).disabled(self.disabled);
        if let Some(href) = self.href {
            link = link.href(href);
        }
        if let Some(handler) = self.on_click {
            link = link.on_click(move |event, window, cx| handler(event, window, cx));
        }
        link.child(self.label)
    }
}
