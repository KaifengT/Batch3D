//! Osserein UI component layer.
//!
//! Every widget here is a thin adapter over GPUI Kit 0.9.1: the official
//! component owns layout, rendering, focus and keyboard behaviour; this crate
//! only injects Osserein design tokens (spacing, radius, density, semantic colour)
//! and the approved interaction states.

pub mod alert;
pub mod badge;
pub mod breadcrumb;
pub mod button;
pub mod card;
pub mod checkbox;
pub mod chrome;
pub mod dialog;
pub mod dropdown;
pub mod empty_state;
pub mod hover_card;
pub mod input;
pub mod kbd;
pub mod link;
pub mod menu_bar;
pub mod pagination;
pub mod progress;
pub mod radio;
pub mod resizable;
pub mod select;
pub mod separator;
pub mod sheet;
pub mod sidebar;
pub mod skeleton;
pub mod slider;
pub mod spinner;
pub mod table;
pub mod tabs;
pub mod tag;
pub mod text;
pub mod toast;
pub mod toolbar;
pub mod tooltip;

pub use osserein_core as core;

use std::rc::Rc;

/// Callback shape shared by the adapters that forward a click to GPUI Kit.
///
/// Named once here so the wrappers stay readable and clippy's
/// `type_complexity` never fires on their struct fields.
pub type ClickHandler =
    Rc<dyn Fn(&gpui_kit::ClickEvent, &mut gpui_kit::Window, &mut gpui_kit::App)>;

/// Callback shape for the adapters that report a value (page index, option
/// index) instead of a click event.
pub type ValueHandler<T> = Rc<dyn Fn(&T, &mut gpui_kit::Window, &mut gpui_kit::App)>;

pub use alert::{AlertTone, OssereinAlert};
pub use badge::{BadgeTone, OssereinBadge};
pub use breadcrumb::OssereinBreadcrumb;
pub use button::{ButtonTone, OssereinButton};
pub use card::OssereinCard;
pub use checkbox::{OssereinCheckbox, OssereinSwitch};
pub use chrome::{OssereinTopBar, status_bar};
pub use dialog::{ConfirmSpec, confirm, info as info_dialog};
pub use dropdown::{MenuEntry, dropdown_button};
pub use empty_state::OssereinEmptyState;
pub use hover_card::hover_card;
pub use input::{OssereinInput, OssereinTextarea, area_state, text_state};
pub use kbd::{OssereinKbd, kbd_combo};
pub use link::OssereinLink;
pub use menu_bar::{menu_bar, with_context_menu};
pub use pagination::OssereinPagination;
pub use progress::{OssereinProgress, ring as progress_ring};
pub use radio::{OssereinRadio, OssereinRadioGroup};
pub use resizable::{
    HandleEdge, ResizablePanel, ResizablePanelEvent, ResizablePanelGroup, ResizableState,
    ResizeHandle, h_resizable, resizable_panel, v_resizable,
};
pub use select::{OssereinSelect, select_state};
pub use separator::{
    horizontal as separator, labelled as labelled_separator, vertical as vertical_separator,
};
pub use sheet::{Sheet, side_sheet};
pub use sidebar::{
    NavEntry, OssereinSidebar, item as sidebar_item, item_with_icon as sidebar_item_with_icon,
};
pub use skeleton::{OssereinSkeleton, skeleton_list_row, skeleton_text_lines};
pub use slider::{OssereinSlider, SliderState};
pub use spinner::OssereinSpinner;
pub use table::{OssereinColumn, OssereinTable, cell, cell_mono, cell_muted};
pub use tabs::{OssereinTabs, TabsVariant};
pub use tag::OssereinTag;
pub use text::{OssereinText, TextTone};
pub use toast::{ToastKind, configure_toast_layer, toast};
pub use toolbar::OssereinToolbar;
pub use tooltip::tooltip;
