use crate::browser;
use chrono::{DateTime, Local};
use gpui_kit::base::Button;
use gpui_kit::component::{Icon, IconName, h_flex};
use gpui_kit::prelude::*;
use gpui_kit::*;
use osserein_core::{IconSize, Layout, OssereinTextExt, Radius, Space, TextRole, active_palette};
use std::cmp::Ordering;
use std::path::Path;
use std::rc::Rc;
use std::time::{SystemTime, UNIX_EPOCH};

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
enum Column {
    #[default]
    Name,
    Modified,
    Size,
}

impl Column {
    fn label(self) -> &'static str {
        match self {
            Self::Name => "Name",
            Self::Modified => "Modified",
            Self::Size => "Size",
        }
    }

    // Date and byte counts need predictable space even in the smallest float.
    // The filename receives all remaining width, including any panel expansion.
    fn width<T: Styled>(self, cell: T) -> T {
        match self {
            Self::Name => cell.flex_1().min_w_0(),
            Self::Modified => cell.w(px(72.)).flex_shrink_0(),
            Self::Size => cell.w(px(56.)).flex_shrink_0(),
        }
    }
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(crate) struct FileSort {
    column: Column,
    descending: bool,
}

impl FileSort {
    fn next(self, column: Column) -> Self {
        Self {
            column,
            descending: if column == self.column {
                !self.descending
            } else {
                column != Column::Name
            },
        }
    }

    pub(crate) fn sort_by<T>(
        self,
        entries: &mut [T],
        fields: impl Fn(&T) -> (&Path, bool, Option<SystemTime>, Option<u64>),
    ) {
        // Compute natural filename keys once. The stable metadata sort retains
        // this order for ties, including same-named files from merged folders.
        entries.sort_by_cached_key(|entry| {
            let path = fields(entry).0;
            (browser::name_key(path), path.to_owned())
        });
        if self.column == Column::Name && self.descending {
            entries.reverse();
        }
        entries.sort_by(|a, b| {
            let (_, dir_a, time_a, size_a) = fields(a);
            let (_, dir_b, time_b, size_b) = fields(b);
            dir_b.cmp(&dir_a).then_with(|| match self.column {
                Column::Modified => compare_values(time_a, time_b, self.descending),
                Column::Size if !dir_a => compare_values(size_a, size_b, self.descending),
                _ => Ordering::Equal,
            })
        });
    }
}

fn compare_values<T: Ord>(a: Option<T>, b: Option<T>, descending: bool) -> Ordering {
    match (a, b) {
        (Some(a), Some(b)) if descending => b.cmp(&a),
        (Some(a), Some(b)) => a.cmp(&b),
        (a, b) => b.is_some().cmp(&a.is_some()),
    }
}

fn local_date(time: SystemTime) -> Option<DateTime<Local>> {
    // Servers can supply timestamps outside the supported calendar range.
    let seconds = match time.duration_since(UNIX_EPOCH) {
        Ok(elapsed) => i64::try_from(elapsed.as_secs()).ok()?,
        Err(error) => {
            let elapsed = error.duration();
            let whole = i64::try_from(elapsed.as_secs()).ok()?;
            -whole - i64::from(elapsed.subsec_nanos() != 0)
        }
    };
    DateTime::from_timestamp(seconds, 0).map(|date| date.with_timezone(&Local))
}

fn file_size(bytes: u64) -> String {
    if bytes < 1024 {
        return format!("{bytes} B");
    }
    let mut value = bytes as f64;
    let mut unit = "B";
    for next in ["KiB", "MiB", "GiB", "TiB", "PiB", "EiB"] {
        if value < 1024. {
            break;
        }
        value /= 1024.;
        unit = next;
    }
    if value < 10. && value.fract() != 0. {
        format!("{value:.1} {unit}")
    } else {
        format!("{value:.0} {unit}")
    }
}

fn cells() -> Div {
    h_flex()
        .w_full()
        .min_w_0()
        .pl(Space::SM)
        .pr(Space::MD)
        .gap(Space::XS)
        .items_center()
}

pub(crate) fn header(
    sort: FileSort,
    change: impl Fn(&FileSort, &mut Window, &mut App) + 'static,
    cx: &App,
) -> AnyElement {
    let palette = active_palette(cx);
    let change = Rc::new(change);
    cells()
        .rounded(Radius::SM)
        .bg(palette.surface_secondary.opacity(0.76))
        .children(
            [Column::Name, Column::Modified, Column::Size].map(|column| {
                let active = column == sort.column;
                let next = sort.next(column);
                let label = column.label();
                let action = format!(
                    "Sort by {label}, {}",
                    if next.descending {
                        "descending"
                    } else {
                        "ascending"
                    }
                );
                let change = change.clone();
                let caption = h_flex()
                    .w_full()
                    .gap(Space::XXS)
                    .when(column == Column::Size, |cell| cell.justify_end())
                    .child(label)
                    .when(active, |cell| {
                        cell.child(
                            Icon::new(if sort.descending {
                                IconName::ChevronDown
                            } else {
                                IconName::ChevronUp
                            })
                            .size(IconSize::SM)
                            .text_color(palette.accent_text),
                        )
                    });
                column.width(
                    Button::new(("file-heading", column as usize))
                        .h(Layout::NAV_ROW_HEIGHT)
                        .rounded(Radius::XS)
                        .cursor_pointer()
                        .text_role(TextRole::Caption)
                        .text_color(if active {
                            palette.text_primary
                        } else {
                            palette.text_secondary
                        })
                        .focus_visible(move |s| s.bg(palette.accent.opacity(0.16)))
                        .hover(move |s| s.text_color(palette.text_primary))
                        .accessibility_label(action.clone())
                        .tooltip(osserein_components::tooltip(action))
                        .on_click(move |_, window, cx| change(&next, window, cx))
                        .child(caption),
                )
            }),
        )
        .into_any_element()
}

pub(crate) fn row(
    id: impl Into<ElementId>,
    name: String,
    folder: bool,
    modified: Option<SystemTime>,
    bytes: Option<u64>,
    selected: bool,
    disabled: bool,
    mut path: String,
    cx: &App,
) -> Button {
    let palette = active_palette(cx);
    let stamp = modified.and_then(local_date);
    let date = stamp.as_ref().map_or_else(
        || "—".to_owned(),
        |date| date.format("%Y-%m-%d").to_string(),
    );
    if let Some(date) = stamp {
        path.push_str(&format!("\n{}", date.format("%Y-%m-%d %H:%M:%S %:z")));
    }
    let bytes = bytes.filter(|_| !folder);
    if let Some(bytes) = bytes {
        path.push_str(&format!("\n{bytes} bytes"));
    }
    let amount = bytes.map_or_else(|| "—".to_owned(), file_size);
    let filename = h_flex()
        .gap(Space::XS)
        .child(
            Icon::new(if folder {
                IconName::Folder
            } else {
                IconName::File
            })
            .size(IconSize::SM)
            .flex_shrink_0()
            .text_color(if selected || folder {
                palette.accent_text
            } else {
                palette.text_secondary
            }),
        )
        .child(
            div()
                .min_w_0()
                .whitespace_nowrap()
                .text_ellipsis_middle()
                .child(name.clone()),
        );
    Button::new(id)
        .w_full()
        .h(Layout::NAV_ROW_HEIGHT)
        .rounded(Radius::SM)
        .disabled(disabled)
        .selected(selected)
        .accessibility_label(format!("{name}, {date}, {amount}"))
        .tooltip(osserein_components::tooltip(path))
        .text_role(TextRole::Secondary)
        .text_color(if selected {
            palette.accent_text
        } else {
            palette.text_primary
        })
        .relative()
        .when(selected, |button| {
            button.child(
                div()
                    .absolute()
                    .left_0()
                    .top(Space::XS)
                    .bottom(Space::XS)
                    .w(Space::XXS)
                    .rounded_full()
                    .bg(palette.accent),
            )
        })
        .when(disabled, |button| button.opacity(0.55))
        .when(!disabled, |button| {
            button
                .cursor_pointer()
                .focus_visible(move |s| s.bg(palette.accent.opacity(0.16)))
                .when(!selected, |button| {
                    button.hover(move |s| s.bg(palette.text_primary.opacity(0.07)))
                })
        })
        .child(
            cells()
                .child(Column::Name.width(filename))
                .child(
                    Column::Modified.width(
                        div()
                            .text_role(TextRole::Caption)
                            .text_color(palette.text_secondary)
                            .child(date),
                    ),
                )
                .child(
                    Column::Size.width(
                        div()
                            .text_role(TextRole::Caption)
                            .text_color(palette.text_secondary)
                            .text_right()
                            .child(amount),
                    ),
                ),
        )
}

#[cfg(test)]
mod tests {
    use super::{Column, FileSort, file_size};
    use std::{
        path::Path,
        time::{Duration, SystemTime, UNIX_EPOCH},
    };

    #[test]
    fn folders_and_missing_values_keep_their_positions_in_both_directions() {
        let mut entries = [
            ("model10", false, Some(8), Some(0)),
            ("model2", false, Some(8), Some(12)),
            ("missing", false, None, None),
            ("folder", true, None, None),
        ];
        fn key<'a>(
            entry: &'a (&'static str, bool, Option<u64>, Option<u64>),
        ) -> (&'a Path, bool, Option<SystemTime>, Option<u64>) {
            (
                Path::new(entry.0),
                entry.1,
                entry.2.map(|s| UNIX_EPOCH + Duration::from_secs(s)),
                entry.3,
            )
        }
        let mut sort = FileSort::default().next(Column::Size);
        sort.sort_by(&mut entries, key);
        assert_eq!(
            entries.map(|e| e.0),
            ["folder", "model2", "model10", "missing"]
        );
        sort = sort.next(Column::Size);
        sort.sort_by(&mut entries, key);
        assert_eq!(
            entries.map(|e| e.0),
            ["folder", "model10", "model2", "missing"]
        );
        sort.next(Column::Modified).sort_by(&mut entries, key);
        assert_eq!(
            entries.map(|e| e.0),
            ["folder", "model2", "model10", "missing"]
        );
        FileSort::default()
            .next(Column::Name)
            .sort_by(&mut entries, key);
        assert_eq!(
            entries.map(|e| e.0),
            ["folder", "model10", "model2", "missing"]
        );
    }

    #[test]
    fn byte_sizes_use_binary_units_and_preserve_zero() {
        assert_eq!(file_size(0), "0 B");
        assert_eq!(file_size(1023), "1023 B");
        assert_eq!(file_size(1024), "1 KiB");
        assert_eq!(file_size(1536), "1.5 KiB");
        assert_eq!(file_size(1024 * 1024), "1 MiB");
        assert_eq!(file_size(u64::MAX), "16 EiB");
    }
}
