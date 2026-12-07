//! Inline alerts: a persistent message tied to the content around it.
//!
//! Toast is for transient results; an alert stays until the condition is gone.
//! Four tones, optional title, optional close button.

use std::rc::Rc;

use gpui_kit::component::alert::Alert;
use gpui_kit::prelude::*;
use gpui_kit::*;

use crate::ClickHandler;

/// Severity of the message, mapped to the semantic colours.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum AlertTone {
    #[default]
    Info,
    Success,
    Warning,
    Danger,
}

/// A message block that stays in the layout.
#[derive(IntoElement)]
pub struct OssereinAlert {
    id: ElementId,
    tone: AlertTone,
    title: Option<SharedString>,
    message: SharedString,
    on_close: Option<ClickHandler>,
}

impl OssereinAlert {
    pub fn new(
        id: impl Into<ElementId>,
        tone: AlertTone,
        message: impl Into<SharedString>,
    ) -> Self {
        Self {
            id: id.into(),
            tone,
            title: None,
            message: message.into(),
            on_close: None,
        }
    }

    pub fn info(id: impl Into<ElementId>, message: impl Into<SharedString>) -> Self {
        Self::new(id, AlertTone::Info, message)
    }

    pub fn success(id: impl Into<ElementId>, message: impl Into<SharedString>) -> Self {
        Self::new(id, AlertTone::Success, message)
    }

    pub fn warning(id: impl Into<ElementId>, message: impl Into<SharedString>) -> Self {
        Self::new(id, AlertTone::Warning, message)
    }

    pub fn danger(id: impl Into<ElementId>, message: impl Into<SharedString>) -> Self {
        Self::new(id, AlertTone::Danger, message)
    }

    pub fn title(mut self, title: impl Into<SharedString>) -> Self {
        self.title = Some(title.into());
        self
    }

    /// Adding a handler is what makes the close button appear.
    pub fn on_close(
        mut self,
        handler: impl Fn(&ClickEvent, &mut Window, &mut App) + 'static,
    ) -> Self {
        self.on_close = Some(Rc::new(handler));
        self
    }
}

impl RenderOnce for OssereinAlert {
    fn render(self, _window: &mut Window, _cx: &mut App) -> impl IntoElement {
        let alert = match self.tone {
            AlertTone::Info => Alert::info(self.id, self.message),
            AlertTone::Success => Alert::success(self.id, self.message),
            AlertTone::Warning => Alert::warning(self.id, self.message),
            AlertTone::Danger => Alert::error(self.id, self.message),
        };
        let alert = match self.title {
            Some(title) => alert.title(title),
            None => alert,
        };
        match self.on_close {
            Some(handler) => alert.on_close(move |event, window, cx| handler(event, window, cx)),
            None => alert,
        }
    }
}
