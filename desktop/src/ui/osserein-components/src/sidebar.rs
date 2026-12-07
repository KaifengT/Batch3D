//! Application sidebar built on GPUI Kit's Sidebar, with grouped navigation.

use gpui_kit::component::sidebar::{Sidebar, SidebarCollapsible, SidebarItem, SidebarMenuItem};
use gpui_kit::component::{ActiveTheme, Collapsible, Icon, h_flex, v_flex};
use gpui_kit::prelude::*;
use gpui_kit::*;
use osserein_core::{Layout, Space};

/// Build a navigation item.
pub fn item(label: impl Into<SharedString>) -> SidebarMenuItem {
    SidebarMenuItem::new(label)
}

/// Build a navigation item with a leading icon.
pub fn item_with_icon(label: impl Into<SharedString>, icon: impl Into<Icon>) -> SidebarMenuItem {
    SidebarMenuItem::new(label).icon(icon)
}

/// A labelled group of navigation items.
///
/// The upstream `SidebarGroup` stacks its children in a plain `div()`, which
/// GPUI lays out as a block (`display: block` is the `Style` default,
/// `gpui-pre/src/style.rs:774`). `gap` only applies to flex containers, so the
/// intended 8 px rhythm was dropped and the fills of adjacent rows touched.
/// Rendering the group ourselves with `v_flex()` makes the rhythm explicit and
/// keeps every application on the same spacing token.
#[derive(Clone)]
struct NavGroup {
    label: SharedString,
    items: Vec<SidebarMenuItem>,
}

impl NavGroup {
    fn new(
        label: impl Into<SharedString>,
        items: impl IntoIterator<Item = SidebarMenuItem>,
    ) -> Self {
        Self {
            label: label.into(),
            items: items.into_iter().collect(),
        }
    }
}

impl Collapsible for NavGroup {
    fn is_collapsed(&self) -> bool {
        self.items.iter().all(|item| item.is_collapsed())
    }

    fn collapsed(mut self, collapsed: bool) -> Self {
        self.items = self
            .items
            .into_iter()
            .map(|item| item.collapsed(collapsed))
            .collect();
        self
    }
}

impl NavGroup {
    fn render_group(self, id: ElementId, window: &mut Window, cx: &mut App) -> AnyElement {
        let collapsed = self.is_collapsed();
        let mut group = v_flex().relative().w_full().gap(Space::SM);
        if !collapsed {
            group = group.child(
                h_flex()
                    .w_full()
                    .flex_shrink_0()
                    .px(Space::SM)
                    .rounded(cx.theme().radius)
                    .text_xs()
                    .text_color(cx.theme().sidebar_foreground.opacity(0.7))
                    .h_6()
                    .child(self.label),
            );
        }
        group
            .child(v_flex().w_full().gap(Layout::NAV_ROW_GAP).children(
                self.items.into_iter().enumerate().map(|(ix, item)| {
                    div()
                        .w_full()
                        .child(item.render(format!("{}-{}", id, ix), window, cx))
                }),
            ))
            .into_any_element()
    }
}

/// One entry in the navigation column: a plain item or a labelled group.
///
/// The group variant carries only public data — the rendering wrapper stays
/// private, so callers cannot reach into the group's internals and the layout
/// rules stay in this module.
#[derive(Clone)]
pub enum NavEntry {
    Item(Box<SidebarMenuItem>),
    Group {
        label: SharedString,
        items: Vec<SidebarMenuItem>,
    },
}

impl From<SidebarMenuItem> for NavEntry {
    fn from(item: SidebarMenuItem) -> Self {
        NavEntry::Item(Box::new(item))
    }
}

impl Collapsible for NavEntry {
    fn is_collapsed(&self) -> bool {
        match self {
            NavEntry::Item(item) => item.is_collapsed(),
            NavEntry::Group { items, .. } => items.iter().all(|item| item.is_collapsed()),
        }
    }

    fn collapsed(self, collapsed: bool) -> Self {
        match self {
            NavEntry::Item(item) => NavEntry::Item(Box::new((*item).collapsed(collapsed))),
            NavEntry::Group { label, items } => NavEntry::Group {
                label,
                items: items
                    .into_iter()
                    .map(|item| item.collapsed(collapsed))
                    .collect(),
            },
        }
    }
}

/// Gap the upstream sidebar already inserts between two top-level entries
/// (`gap_y_3` on the `inner` column in `gpui-component/src/sidebar/mod.rs`).
const UPSTREAM_ENTRY_GAP: Pixels = px(12.);

/// One slot in the top-level navigation list.
///
/// Every entry has to stay a *separate* child of the upstream sidebar: that
/// list is virtualised and only scrolls while it holds more than one item, so a
/// single wrapper around all entries clips the tail of the column on short
/// windows. The slot therefore adds the remainder of the group rhythm as bottom
/// padding on each entry, which keeps `Layout::NAV_GROUP_GAP` authoritative
/// (upstream gap + padding) without collapsing the list into one item.
#[derive(Clone)]
struct NavSlot(NavEntry);

impl Collapsible for NavSlot {
    fn is_collapsed(&self) -> bool {
        self.0.is_collapsed()
    }

    fn collapsed(self, collapsed: bool) -> Self {
        Self(self.0.collapsed(collapsed))
    }
}

impl SidebarItem for NavSlot {
    fn render(
        self,
        id: impl Into<ElementId>,
        window: &mut Window,
        cx: &mut App,
    ) -> impl IntoElement {
        let id = id.into();
        div()
            .w_full()
            .pb(Layout::NAV_GROUP_GAP - UPSTREAM_ENTRY_GAP)
            .child(self.0.render(id, window, cx))
    }
}

impl SidebarItem for NavEntry {
    fn render(
        self,
        id: impl Into<ElementId>,
        window: &mut Window,
        cx: &mut App,
    ) -> impl IntoElement {
        let id = id.into();
        match self {
            NavEntry::Item(item) => (*item).render(id, window, cx).into_any_element(),
            NavEntry::Group { label, items } => {
                NavGroup::new(label, items).render_group(id, window, cx)
            }
        }
    }
}

/// A fixed or collapsible application sidebar.
#[derive(IntoElement)]
pub struct OssereinSidebar {
    id: ElementId,
    collapsed: bool,
    collapsible: SidebarCollapsible,
    header: Option<AnyElement>,
    footer: Option<AnyElement>,
    items: Vec<NavEntry>,
}

impl OssereinSidebar {
    pub fn new(id: impl Into<ElementId>) -> Self {
        Self {
            id: id.into(),
            collapsed: false,
            collapsible: SidebarCollapsible::None,
            header: None,
            footer: None,
            items: Vec::new(),
        }
    }

    /// Collapse to the icon rail.
    ///
    /// Collapsing only has a visible effect when the sidebar is actually
    /// collapsible, so turning it on implies `SidebarCollapsible::Icon`;
    /// otherwise the rail would keep its labels and clip them.
    pub fn collapsed(mut self, collapsed: bool) -> Self {
        self.collapsed = collapsed;
        if collapsed && self.collapsible == SidebarCollapsible::None {
            self.collapsible = SidebarCollapsible::Icon;
        }
        self
    }

    pub fn collapsible(mut self, collapsible: SidebarCollapsible) -> Self {
        self.collapsible = collapsible;
        self
    }

    pub fn header(mut self, header: impl IntoElement) -> Self {
        self.header = Some(header.into_any_element());
        self
    }

    pub fn footer(mut self, footer: impl IntoElement) -> Self {
        self.footer = Some(footer.into_any_element());
        self
    }

    pub fn item(mut self, item: impl Into<NavEntry>) -> Self {
        self.items.push(item.into());
        self
    }

    pub fn items(mut self, items: impl IntoIterator<Item = impl Into<NavEntry>>) -> Self {
        self.items.extend(items.into_iter().map(Into::into));
        self
    }

    /// Add a labelled group. The label is hidden while the sidebar is collapsed.
    pub fn group(
        mut self,
        label: impl Into<SharedString>,
        items: impl IntoIterator<Item = SidebarMenuItem>,
    ) -> Self {
        self.items.push(NavEntry::Group {
            label: label.into(),
            items: items.into_iter().collect(),
        });
        self
    }
}

impl RenderOnce for OssereinSidebar {
    fn render(self, _window: &mut Window, _cx: &mut App) -> impl IntoElement {
        let width = if self.collapsed {
            Layout::SIDEBAR_COLLAPSED_WIDTH
        } else {
            Layout::SIDEBAR_WIDTH
        };
        let mut sidebar: Sidebar<NavSlot> = Sidebar::new(self.id)
            .collapsible(self.collapsible)
            .collapsed(self.collapsed)
            .children(self.items.into_iter().map(NavSlot));
        if let Some(header) = self.header {
            sidebar = sidebar.header(header);
        }
        if let Some(footer) = self.footer {
            sidebar = sidebar.footer(footer);
        }
        sidebar.w(width).h_full()
    }
}
