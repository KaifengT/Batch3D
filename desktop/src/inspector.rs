use crate::empty_state::empty_hint;
use crate::file_controls::icon_button;
use crate::scene::{Detail, Inspection};
use crate::worker::InspectorClient;
use gpui_kit::component::scroll::ScrollableElement as _;
use gpui_kit::component::{ActiveTheme as _, Disableable as _, IconName, h_flex, v_flex};
use gpui_kit::prelude::*;
use gpui_kit::*;
use osserein_components::{OssereinButton, OssereinText};
use osserein_core::Space;

pub(crate) struct FileInspector {
    client: InspectorClient,
    path: Vec<(usize, usize)>,
    details: Option<Inspection>,
    busy: bool,
    error: Option<String>,
}

impl FileInspector {
    pub(crate) fn new(client: InspectorClient, cx: &mut Context<Self>) -> Self {
        let mut view = Self {
            client,
            path: Vec::new(),
            details: None,
            busy: false,
            error: None,
        };
        view.request(Vec::new(), 0, cx);
        view
    }

    fn request(&mut self, path: Vec<(usize, usize)>, page: usize, cx: &mut Context<Self>) {
        if self.busy {
            return;
        }
        self.busy = true;
        self.error = None;
        let response = self
            .client
            .inspect(path.iter().map(|&(index, _)| index).collect(), page);
        cx.spawn(async move |this, cx| {
            let result = response
                .recv()
                .await
                .unwrap_or_else(|_| Err("File details are unavailable.".into()));
            let _ = this.update(cx, |editor, cx| {
                editor.busy = false;
                match result {
                    Ok(details) => {
                        editor.path = path;
                        editor.details = Some(details);
                    }
                    Err(message) => editor.error = Some(message),
                }
                cx.notify();
            });
        })
        .detach();
        cx.notify();
    }
}

fn description(item: &Detail) -> String {
    let mut parts = vec![item.type_name.clone()];
    if !item.shape.is_empty() {
        if item.dtype.is_empty() {
            parts.push(item.shape.clone());
        } else {
            parts.push(format!("shape {}", item.shape));
        }
    }
    if !item.dtype.is_empty() {
        parts.push(format!("dtype {}", item.dtype));
    }
    parts.join(" · ")
}

fn preview(value: &str, cx: &App) -> Div {
    div()
        .font_family(cx.theme().mono_font_family.clone())
        .text_sm()
        .children(value.lines().map(|line| div().child(line.to_owned())))
}

impl Render for FileInspector {
    fn render(&mut self, _: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let mut view = v_flex().size_full().min_h_0().gap(Space::SM);
        if self.busy {
            view = view.child(OssereinText::caption("Reading file details…"));
        }
        if let Some(error) = &self.error {
            view = view.child(
                h_flex()
                    .gap(Space::SM)
                    .child(
                        div()
                            .flex_1()
                            .min_w_0()
                            .child(OssereinText::caption(error.clone())),
                    )
                    .child(
                        OssereinButton::new("retry-inspection", "Retry")
                            .compact()
                            .on_click(
                                cx.listener(|editor, _, _, cx| editor.request(Vec::new(), 0, cx)),
                            ),
                    ),
            );
        }
        let Some(details) = &self.details else {
            return view;
        };
        let page = details.page;
        let path = self.path.clone();
        let trail = details.trail.join(" / ");
        let mut header = h_flex().flex_shrink_0().gap(Space::XS).w_full().child(
            icon_button("details-up", IconName::ArrowUp, "Parent field")
                .disabled(path.is_empty() || self.busy)
                .on_click(cx.listener(|editor, _, _, cx| {
                    let mut parent = editor.path.clone();
                    if let Some((_, parent_page)) = parent.pop() {
                        editor.request(parent, parent_page, cx);
                    }
                })),
        );
        header = header.child(
            div()
                .flex_1()
                .min_w_0()
                .whitespace_nowrap()
                .text_ellipsis_start()
                .child(trail),
        );
        if details.page_count > 1 {
            header = header
                .child(
                    icon_button("details-previous", IconName::ChevronLeft, "Previous page")
                        .disabled(page == 0 || self.busy)
                        .on_click(cx.listener(move |editor, _, _, cx| {
                            editor.request(editor.path.clone(), page.saturating_sub(1), cx);
                        })),
                )
                .child(OssereinText::caption(format!(
                    "{} / {}",
                    page + 1,
                    details.page_count
                )))
                .child(
                    icon_button("details-next", IconName::ChevronRight, "Next page")
                        .disabled(page + 1 >= details.page_count || self.busy)
                        .on_click(cx.listener(move |editor, _, _, cx| {
                            editor.request(editor.path.clone(), page + 1, cx);
                        })),
                );
        }
        let view = view
            .child(header)
            .child(OssereinText::caption(description(&details.node)));
        // The workspace root is a dictionary. Scalar and array previews live in its rows.
        if path.is_empty() && details.entries.is_empty() {
            return view.child(empty_hint("This file has no fields."));
        }
        let mut rows = v_flex().gap(Space::SM).w_full();
        for (row, item) in details.entries.iter().enumerate() {
            let index = details.start + row;
            let mut heading = h_flex().gap(Space::SM).child(
                v_flex()
                    .flex_1()
                    .min_w_0()
                    .child(
                        div()
                            .whitespace_nowrap()
                            .text_ellipsis()
                            .child(item.name.clone()),
                    )
                    .child(OssereinText::caption(description(item))),
            );
            if item.child_count != 0 {
                heading = heading.child(
                    icon_button(
                        ("details-expand", index),
                        IconName::ChevronRight,
                        format!("Open {}", item.name),
                    )
                    .disabled(self.busy)
                    .on_click(cx.listener(move |editor, _, _, cx| {
                        let mut path = editor.path.clone();
                        path.push((index, page));
                        editor.request(path, 0, cx);
                    })),
                );
            }
            let mut row = v_flex()
                .w_full()
                .p(Space::SM)
                .border_b_1()
                .border_color(cx.theme().border)
                .child(heading);
            if !item.preview.is_empty() {
                row = row.child(preview(&item.preview, cx));
            }
            rows = rows.child(row);
        }
        let scroll_id = format!("details-{path:?}-{page}");
        view.child(
            div()
                .id(scroll_id)
                .flex_1()
                .min_h_0()
                .overflow_y_scrollbar()
                .child(rows),
        )
    }
}
