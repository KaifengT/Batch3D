//! Pagination: page switching for a table or list.
//!
//! Controlled — the caller owns `current` and receives the requested page.

use std::rc::Rc;

use gpui_kit::component::pagination::Pagination;
use gpui_kit::prelude::*;
use gpui_kit::*;

use crate::ValueHandler;

/// A page bar with a current page and a total.
#[derive(IntoElement)]
pub struct OssereinPagination {
    id: ElementId,
    current: usize,
    total: usize,
    compact: bool,
    on_change: Option<ValueHandler<usize>>,
}

impl OssereinPagination {
    /// `current` and `total` are one-based, matching what the bar displays.
    pub fn new(id: impl Into<ElementId>, current: usize, total: usize) -> Self {
        Self {
            id: id.into(),
            current,
            total: total.max(1),
            compact: false,
            on_change: None,
        }
    }

    /// Only the arrows, no page numbers — for narrow side panels.
    pub fn compact(mut self, compact: bool) -> Self {
        self.compact = compact;
        self
    }

    pub fn on_change(mut self, handler: impl Fn(&usize, &mut Window, &mut App) + 'static) -> Self {
        self.on_change = Some(Rc::new(handler));
        self
    }
}

impl RenderOnce for OssereinPagination {
    fn render(self, _window: &mut Window, _cx: &mut App) -> impl IntoElement {
        let bar = Pagination::new(self.id)
            .current_page(self.current)
            .total_pages(self.total);
        let bar = if self.compact { bar.compact() } else { bar };
        match self.on_change {
            Some(handler) => bar.on_click(move |page, window, cx| handler(page, window, cx)),
            None => bar,
        }
    }
}
