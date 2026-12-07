//! Breadcrumbs: where the current view sits in the tree.
//!
//! One path, last segment current and not clickable. Use it on depth-three and
//! deeper views; on a two-level app the top bar title is enough.

use std::rc::Rc;

use gpui_kit::component::breadcrumb::{Breadcrumb, BreadcrumbItem};
use gpui_kit::prelude::*;
use gpui_kit::*;

type CrumbHandler = Rc<dyn Fn(&ClickEvent, &mut Window, &mut App)>;

struct Crumb {
    label: SharedString,
    handler: Option<CrumbHandler>,
}

/// A path of segments, each clickable except the last.
#[derive(IntoElement)]
pub struct OssereinBreadcrumb {
    items: Vec<Crumb>,
}

impl OssereinBreadcrumb {
    pub fn new() -> Self {
        Self { items: Vec::new() }
    }

    /// An ancestor the user can go back to.
    pub fn item(
        mut self,
        label: impl Into<SharedString>,
        handler: impl Fn(&ClickEvent, &mut Window, &mut App) + 'static,
    ) -> Self {
        self.items.push(Crumb {
            label: label.into(),
            handler: Some(Rc::new(handler)),
        });
        self
    }

    /// The current view. Rendered last, never clickable.
    pub fn current(mut self, label: impl Into<SharedString>) -> Self {
        self.items.push(Crumb {
            label: label.into(),
            handler: None,
        });
        self
    }

    /// A middle segment that is not reachable right now.
    pub fn disabled(mut self, label: impl Into<SharedString>) -> Self {
        self.items.push(Crumb {
            label: label.into(),
            handler: None,
        });
        self
    }
}

impl Default for OssereinBreadcrumb {
    fn default() -> Self {
        Self::new()
    }
}

impl RenderOnce for OssereinBreadcrumb {
    fn render(self, _window: &mut Window, _cx: &mut App) -> impl IntoElement {
        let count = self.items.len();
        Breadcrumb::new().children(
            self.items
                .into_iter()
                .enumerate()
                .map(move |(index, crumb)| {
                    let is_last = index + 1 == count;
                    let item = BreadcrumbItem::new(crumb.label);
                    match crumb.handler {
                        Some(handler) if !is_last => {
                            item.on_click(move |event, window, cx| handler(event, window, cx))
                        }
                        _ => item.disabled(true),
                    }
                }),
        )
    }
}
