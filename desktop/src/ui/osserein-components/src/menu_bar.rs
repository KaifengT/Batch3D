//! Menu bar and right-click menus, sharing one item type with the dropdown.
//!
//! GPUI Kit exposes three menu shapes — a popup anchored to a trigger, an app
//! menu bar, and a context menu on an element. The dropdown button already
//! covers the first; this module adds the other two so product code never has
//! to reach for `PopupMenu` directly.

use std::rc::Rc;

use gpui_kit::component::button::{Button, ButtonVariants};
use gpui_kit::component::h_flex;
use gpui_kit::component::menu::{ContextMenuExt, DropdownMenu};
use gpui_kit::prelude::*;
use gpui_kit::*;
use osserein_core::Space;

use crate::dropdown::MenuEntry;

/// A horizontal bar of menus, each opening on click.
///
/// `menus` is (label, entries) per top-level menu. Labels must be stable across
/// renders — they double as element ids.
pub fn menu_bar(
    id_prefix: impl Into<SharedString>,
    menus: Vec<(SharedString, Vec<MenuEntry>)>,
) -> impl IntoElement {
    let id_prefix: SharedString = id_prefix.into();
    h_flex()
        .gap(Space::XS)
        .children(
            menus
                .into_iter()
                .enumerate()
                .map(move |(index, (label, entries))| {
                    let entries = Rc::new(entries);
                    let id = ElementId::Name(format!("{}-{index}", id_prefix).into());
                    Button::new(id)
                        .ghost()
                        .label(label)
                        .dropdown_menu(move |menu, _window, _cx| {
                            let mut menu = menu;
                            for entry in entries.iter() {
                                if entry.is_separator() {
                                    menu = menu.separator();
                                } else {
                                    menu = menu.item(entry.clone().into_item());
                                }
                            }
                            menu
                        })
                }),
        )
}

/// Attach a right-click menu to any interactive element.
///
/// The element keeps its own layout; the menu is drawn as an absolute child, so
/// wrap-only usage is safe.
pub fn with_context_menu<E>(element: E, entries: Vec<MenuEntry>) -> impl IntoElement
where
    E: ContextMenuExt + ParentElement + Styled + IntoElement + 'static,
{
    let entries = Rc::new(entries);
    element.context_menu(move |menu, _window, _cx| {
        let mut menu = menu;
        for entry in entries.iter() {
            if entry.is_separator() {
                menu = menu.separator();
            } else {
                menu = menu.item(entry.clone().into_item());
            }
        }
        menu
    })
}
