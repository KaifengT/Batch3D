//! Tab bar with Osserein UI variants.

use std::rc::Rc;

use gpui_kit::component::h_flex;
use gpui_kit::component::tab::{Tab, TabBar};
use gpui_kit::prelude::*;
use gpui_kit::*;
use osserein_core::Radius;

mod segmented;

/// Tab visual style.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum TabsVariant {
    #[default]
    Underline,
    Pill,
    Segmented,
    Outline,
}

/// Selection callback. Aliased so the field type stays readable.
type SelectHandler = Rc<dyn Fn(&usize, &mut Window, &mut App)>;

/// A controlled tab bar. The caller owns the selected index.
#[derive(IntoElement)]
pub struct OssereinTabs {
    id: ElementId,
    labels: Vec<SharedString>,
    selected: Option<usize>,
    columns: Option<usize>,
    fill_width: bool,
    descriptions: Vec<SharedString>,
    variant: TabsVariant,
    disabled: Vec<usize>,
    on_select: Option<SelectHandler>,
}

impl OssereinTabs {
    pub fn new(id: impl Into<ElementId>) -> Self {
        Self {
            id: id.into(),
            labels: Vec::new(),
            selected: Some(0),
            columns: None,
            fill_width: false,
            descriptions: Vec::new(),
            variant: TabsVariant::Underline,
            disabled: Vec::new(),
            on_select: None,
        }
    }

    pub fn labels(mut self, labels: impl IntoIterator<Item = impl Into<SharedString>>) -> Self {
        self.labels = labels.into_iter().map(Into::into).collect();
        self
    }

    pub fn selected(mut self, index: usize) -> Self {
        self.selected = Some(index);
        self
    }

    /// For segmented controls, `None` leaves the track without a selected thumb.
    pub fn selection(mut self, index: Option<usize>) -> Self {
        self.selected = index;
        self
    }

    /// Lay out segmented options in row-major order, with at most this many per row.
    pub fn columns(mut self, columns: usize) -> Self {
        self.columns = Some(columns.max(1));
        self
    }

    /// Extend a segmented track across the available panel width.
    pub fn fill_width(mut self) -> Self {
        self.fill_width = true;
        self
    }

    /// Full names for abbreviated segmented labels, for tooltips and accessibility.
    pub fn descriptions(
        mut self,
        descriptions: impl IntoIterator<Item = impl Into<SharedString>>,
    ) -> Self {
        self.descriptions = descriptions.into_iter().map(Into::into).collect();
        self
    }

    pub fn variant(mut self, variant: TabsVariant) -> Self {
        self.variant = variant;
        self
    }

    /// Mark one tab as unavailable. It stays visible at reduced contrast and
    /// cannot be clicked or selected, matching the disabled state of other
    /// controls.
    pub fn disabled_at(mut self, index: usize) -> Self {
        self.disabled.push(index);
        self
    }

    /// Called with the activated tab index. A segmented pointer gesture commits
    /// once on release, including when the same option is activated again.
    pub fn on_select(mut self, handler: impl Fn(&usize, &mut Window, &mut App) + 'static) -> Self {
        self.on_select = Some(Rc::new(handler));
        self
    }
}

impl RenderOnce for OssereinTabs {
    fn render(self, window: &mut Window, cx: &mut App) -> impl IntoElement {
        if self.variant == TabsVariant::Segmented {
            let fill_width = self.fill_width;
            let track = segmented::render(self, window, cx);
            return if fill_width {
                track
            } else {
                h_flex().child(track).into_any_element()
            };
        }
        let variant = self.variant;
        let mut bar = TabBar::new(self.id);
        if let Some(index) = self.selected {
            bar = bar.selected_index(index);
        }
        bar = match variant {
            TabsVariant::Underline => bar.underline(),
            TabsVariant::Pill => bar.pill(),
            TabsVariant::Segmented => unreachable!(),
            TabsVariant::Outline => bar.outline(),
        };
        if let Some(handler) = self.on_select {
            bar = bar.on_click(move |index, window, cx| handler(index, window, cx));
        }
        // The bar's corner follows the control height it is laid out at, so a
        // compact gallery and a comfortable one differ by the same rule as the
        // buttons next to them.
        let radius =
            Radius::for_height(osserein_core::OssereinDensity::current(cx).control_height());
        let bar = bar
            .rounded(radius)
            .children(self.labels.into_iter().enumerate().map(|(index, label)| {
                Tab::new()
                    .label(label)
                    .disabled(self.disabled.contains(&index))
            }));
        bar.into_any_element()
    }
}
