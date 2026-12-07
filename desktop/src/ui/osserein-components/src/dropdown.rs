//! Dropdown menus built on GPUI Kit's PopupMenu + DropdownMenu.

use std::rc::Rc;

use gpui_kit::component::button::Button;
use gpui_kit::component::menu::{DropdownMenu, PopupMenuItem};
use gpui_kit::prelude::*;
use gpui_kit::*;

/// Click handler for a menu entry. Aliased because the spelled-out type shows up
/// in several signatures and reads as noise there.
type MenuHandler = Rc<dyn Fn(&ClickEvent, &mut Window, &mut App)>;

/// A dropdown menu item definition.
#[derive(Clone)]
pub struct MenuEntry {
    label: SharedString,
    handler: Option<MenuHandler>,
    disabled: bool,
}

impl MenuEntry {
    pub fn new(label: impl Into<SharedString>) -> Self {
        Self {
            label: label.into(),
            handler: None,
            disabled: false,
        }
    }

    pub fn separator() -> Self {
        Self {
            label: "".into(),
            handler: None,
            disabled: false,
        }
    }

    pub fn action(
        label: impl Into<SharedString>,
        handler: impl Fn(&ClickEvent, &mut Window, &mut App) + 'static,
    ) -> Self {
        Self {
            label: label.into(),
            handler: Some(Rc::new(handler)),
            disabled: false,
        }
    }

    pub fn disabled(mut self, disabled: bool) -> Self {
        self.disabled = disabled;
        self
    }

    /// True for the divider entry. Menus that build their item list elsewhere
    /// need to branch on this before calling `into_item`.
    pub fn is_separator(&self) -> bool {
        self.handler.is_none() && self.label.is_empty()
    }

    pub(crate) fn into_item(self) -> PopupMenuItem {
        let item = PopupMenuItem::new(self.label).disabled(self.disabled);
        match self.handler {
            Some(handler) => item.on_click(move |event, window, cx| handler(event, window, cx)),
            None => item,
        }
    }
}

/// A button that opens a dropdown menu.
pub fn dropdown_button(
    id: impl Into<ElementId>,
    label: impl Into<SharedString>,
    entries: Vec<MenuEntry>,
) -> impl IntoElement {
    let entries = Rc::new(entries);
    Button::new(id)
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
}
