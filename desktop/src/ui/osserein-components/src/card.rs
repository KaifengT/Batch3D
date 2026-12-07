//! Card / panel surfaces built on GroupBox.
//!
//! A card is a *grouping*, not a decoration. It earns a surface fill and one
//! hairline; it never earns a second border, a nested card, or a shadow.

use gpui_kit::component::group_box::{GroupBox, GroupBoxVariants};
use gpui_kit::component::v_flex;
use gpui_kit::prelude::*;
use gpui_kit::*;
use osserein_core::{Radius, Space, active_palette};

use crate::text::OssereinText;

/// A titled content surface.
#[derive(IntoElement)]
pub struct OssereinCard {
    id: ElementId,
    title: Option<SharedString>,
    description: Option<SharedString>,
    footer: Option<AnyElement>,
    children: Vec<AnyElement>,
    filled: bool,
    framed: bool,
    raised: bool,
}

impl OssereinCard {
    pub fn new(id: impl Into<ElementId>) -> Self {
        Self {
            id: id.into(),
            title: None,
            description: None,
            footer: None,
            children: Vec::new(),
            filled: false,
            framed: true,
            raised: false,
        }
    }

    pub fn titled(id: impl Into<ElementId>, title: impl Into<SharedString>) -> Self {
        Self::new(id).title(title)
    }

    pub fn title(mut self, title: impl Into<SharedString>) -> Self {
        self.title = Some(title.into());
        self
    }

    pub fn description(mut self, description: impl Into<SharedString>) -> Self {
        self.description = Some(description.into());
        self
    }

    /// Use the recessed surface instead of the panel surface.
    pub fn filled(mut self) -> Self {
        self.filled = true;
        self
    }

    /// Lift the panel one tier (popovers, inline editors, highlighted blocks).
    pub fn raised(mut self) -> Self {
        self.raised = true;
        self
    }

    /// Drop the hairline. Use when the card sits on a surface that already
    /// separates it (inside a dialog or a raised panel).
    pub fn flush(mut self) -> Self {
        self.framed = false;
        self
    }

    pub fn footer(mut self, footer: impl IntoElement) -> Self {
        self.footer = Some(footer.into_any_element());
        self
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

impl RenderOnce for OssereinCard {
    fn render(self, _window: &mut Window, cx: &mut App) -> impl IntoElement {
        let palette = active_palette(cx);
        // A card is a visible grouping: outlined by default, filled on request.
        // Normal would render no surface at all and disappear on light themes.
        let mut group = GroupBox::new().id(self.id).outline();
        if self.filled {
            group = group.fill();
        }
        if let Some(title) = self.title {
            let header = v_flex()
                .gap_1()
                .child(OssereinText::subheading(title))
                .when_some(self.description, |this, description| {
                    this.child(OssereinText::secondary(description))
                });
            group = group.title(header);
        }
        if let Some(footer) = self.footer {
            group = group.footer(footer);
        }
        let surface = if self.raised {
            palette.surface_raised
        } else {
            palette.surface
        };
        let mut group = group
            .rounded(Radius::MD)
            .bg(surface)
            .child(v_flex().w_full().gap(Space::MD).children(self.children));
        if self.framed {
            group = group.border_color(palette.border_subtle);
        } else {
            group = group.border_color(gpui_kit::transparent_black());
        }
        group
    }
}
