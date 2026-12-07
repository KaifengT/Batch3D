//! Empty state block built on GPUI Kit's Empty family.

use gpui_kit::component::empty::{
    Empty, EmptyContent, EmptyDescription, EmptyHeader, EmptyMedia, EmptyTitle,
};
use gpui_kit::component::{Icon, v_flex};
use gpui_kit::prelude::*;
use gpui_kit::*;

/// An empty state with an icon, a title, an explanation and an optional action.
#[derive(IntoElement)]
pub struct OssereinEmptyState {
    icon: Option<Icon>,
    title: SharedString,
    description: SharedString,
    action: Option<AnyElement>,
}

impl OssereinEmptyState {
    pub fn new(title: impl Into<SharedString>, description: impl Into<SharedString>) -> Self {
        Self {
            icon: None,
            title: title.into(),
            description: description.into(),
            action: None,
        }
    }

    pub fn icon(mut self, icon: impl Into<Icon>) -> Self {
        self.icon = Some(icon.into());
        self
    }

    pub fn action(mut self, action: impl IntoElement) -> Self {
        self.action = Some(action.into_any_element());
        self
    }
}

impl RenderOnce for OssereinEmptyState {
    fn render(self, _window: &mut Window, _cx: &mut App) -> impl IntoElement {
        let mut header = EmptyHeader::new()
            .title(EmptyTitle::new().child(self.title))
            .description(EmptyDescription::new().child(self.description));
        if let Some(icon) = self.icon {
            header = header.media(EmptyMedia::new().child(icon));
        }
        let mut empty = Empty::new().header(header);
        if let Some(action) = self.action {
            empty = empty.content(EmptyContent::new().child(action));
        }
        v_flex().w_full().py_8().child(empty)
    }
}
