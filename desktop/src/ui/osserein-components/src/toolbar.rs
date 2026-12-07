//! Toolbar container for page actions.

use gpui_kit::component::h_flex;
use gpui_kit::component::toolbar::{Toolbar, ToolbarGroup};
use gpui_kit::prelude::*;
use gpui_kit::*;
use osserein_core::Space;

/// A horizontal action bar.
#[derive(IntoElement)]
pub struct OssereinToolbar {
    id: ElementId,
    children: Vec<AnyElement>,
}

impl OssereinToolbar {
    pub fn new(id: impl Into<ElementId>) -> Self {
        Self {
            id: id.into(),
            children: Vec::new(),
        }
    }

    pub fn child(mut self, child: impl IntoElement) -> Self {
        self.children.push(child.into_any_element());
        self
    }

    pub fn children(mut self, children: impl IntoIterator<Item = impl IntoElement>) -> Self {
        self.children
            .extend(children.into_iter().map(IntoElement::into_any_element));
        self
    }
}

impl RenderOnce for OssereinToolbar {
    fn render(self, _window: &mut Window, _cx: &mut App) -> impl IntoElement {
        Toolbar::new(self.id).content(
            h_flex()
                .w_full()
                .gap(Space::SM)
                .items_center()
                .children(self.children),
        )
    }
}

/// A labelled group inside a toolbar.
pub fn group(id: impl Into<ElementId>, label: impl Into<SharedString>) -> ToolbarGroup {
    ToolbarGroup::new(id).label(label)
}
