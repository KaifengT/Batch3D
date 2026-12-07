//! Data table: a header row plus body rows, built from tokens.
//!
//! GPUI Kit's `DataTable` requires a delegate plus a virtual list state, which
//! is the right tool for ten thousand rows and the wrong one for a settings
//! table. This widget covers the common case — a fixed column set rendered from
//! owned elements — and stays out of the way.

use gpui_kit::component::{h_flex, v_flex};
use gpui_kit::prelude::*;
use gpui_kit::*;
use osserein_core::{Space, active_palette};

use crate::text::{OssereinText, TextTone};

/// One column: heading text plus how wide it should be.
#[derive(Clone)]
pub struct OssereinColumn {
    title: SharedString,
    width: Option<Pixels>,
    align_right: bool,
}

impl OssereinColumn {
    pub fn new(title: impl Into<SharedString>) -> Self {
        Self {
            title: title.into(),
            width: None,
            align_right: false,
        }
    }

    /// Fixed width. Without it the column shares the remaining space.
    pub fn width(mut self, width: impl Into<Pixels>) -> Self {
        self.width = Some(width.into());
        self
    }

    /// Right-align numeric columns so digits line up.
    pub fn right(mut self) -> Self {
        self.align_right = true;
        self
    }
}

/// A token-styled table.
#[derive(IntoElement)]
pub struct OssereinTable {
    columns: Vec<OssereinColumn>,
    rows: Vec<Vec<AnyElement>>,
    striped: bool,
    empty: SharedString,
}

impl OssereinTable {
    pub fn new(columns: Vec<OssereinColumn>) -> Self {
        Self {
            columns,
            rows: Vec::new(),
            striped: false,
            empty: "没有数据".into(),
        }
    }

    /// Append a row. Cell count must match the column count.
    pub fn row(mut self, cells: Vec<AnyElement>) -> Self {
        self.rows.push(cells);
        self
    }

    /// Alternate row background — use it for dense tables with no dividers.
    pub fn striped(mut self, striped: bool) -> Self {
        self.striped = striped;
        self
    }

    pub fn empty(mut self, message: impl Into<SharedString>) -> Self {
        self.empty = message.into();
        self
    }
}

impl RenderOnce for OssereinTable {
    fn render(self, _window: &mut Window, cx: &mut App) -> impl IntoElement {
        let palette = active_palette(cx);
        let border = palette.border_subtle;
        let columns = self.columns;
        let row_count = self.rows.len();

        let header = h_flex()
            .w_full()
            .px(Space::MD)
            .py(Space::SM)
            .gap(Space::SM)
            .border_b_1()
            .border_color(border)
            .children(columns.iter().map(|column| {
                let mut cell = h_flex().items_center();
                cell = match column.width {
                    Some(width) => cell.w(width),
                    None => cell.flex_1(),
                };
                if column.align_right {
                    cell = cell.justify_end();
                }
                cell.child(
                    OssereinText::new(osserein_core::TextRole::Caption, column.title.clone())
                        .tone(TextTone::Secondary),
                )
            }));

        let body = v_flex()
            .w_full()
            .children(self.rows.into_iter().enumerate().map(|(row_index, cells)| {
                let mut row = h_flex()
                    .id(("row", row_index))
                    .w_full()
                    .px(Space::MD)
                    .py(Space::SM)
                    .gap(Space::SM)
                    .items_center()
                    .hover(|style| style.bg(palette.surface_hover));
                if self.striped && row_index % 2 == 1 {
                    row = row.bg(palette.surface_secondary);
                }
                if row_index + 1 < row_count {
                    row = row.border_b_1().border_color(border);
                }
                row.children(cells.into_iter().enumerate().map(|(cell_index, cell)| {
                    let column = columns.get(cell_index);
                    // The slot is a flex row, not a block: a block would stretch
                    // every child to the column width and a badge would read as a
                    // filled bar instead of a label.
                    let mut slot = h_flex().items_center().min_w_0();
                    slot = match column.and_then(|column| column.width) {
                        Some(width) => slot.w(width),
                        None => slot.flex_1(),
                    };
                    if column.is_some_and(|column| column.align_right) {
                        slot = slot.justify_end();
                    }
                    slot.child(cell)
                }))
            }));

        let empty = h_flex()
            .w_full()
            .px(Space::MD)
            .py(Space::LG)
            .justify_center()
            .child(OssereinText::caption(self.empty));

        v_flex()
            .w_full()
            .rounded(osserein_core::Radius::for_surface(px(400.), px(240.)))
            .border_1()
            .border_color(border)
            .overflow_hidden()
            .child(header)
            .child(if row_count == 0 { empty } else { body })
    }
}

/// Body cell with body-size primary text — the default for text columns.
pub fn cell(text: impl Into<SharedString>, cx: &App) -> AnyElement {
    let _ = cx;
    OssereinText::body(text).into_any_element()
}

/// Body cell in the secondary tone, for metadata columns.
pub fn cell_muted(text: impl Into<SharedString>, cx: &App) -> AnyElement {
    let _ = cx;
    OssereinText::secondary(text).into_any_element()
}

/// Body cell in the mono face, for numbers, ids and sizes.
pub fn cell_mono(text: impl Into<SharedString>, cx: &App) -> AnyElement {
    let _ = cx;
    OssereinText::mono(text).into_any_element()
}
