//! Radio and radio groups built on GPUI Kit's Radio.

use std::rc::Rc;

use gpui_kit::component::radio::{Radio, RadioGroup};
use gpui_kit::prelude::*;
use gpui_kit::*;

type ChangeHandler = Rc<dyn Fn(&bool, &mut Window, &mut App)>;
type GroupHandler = Rc<dyn Fn(&usize, &mut Window, &mut App)>;

/// One radio button. Selected state is owned by the caller.
#[derive(IntoElement)]
pub struct OssereinRadio {
    id: ElementId,
    label: SharedString,
    checked: bool,
    disabled: bool,
    on_change: Option<ChangeHandler>,
}

impl OssereinRadio {
    pub fn new(id: impl Into<ElementId>, label: impl Into<SharedString>) -> Self {
        Self {
            id: id.into(),
            label: label.into(),
            checked: false,
            disabled: false,
            on_change: None,
        }
    }

    pub fn checked(mut self, checked: bool) -> Self {
        self.checked = checked;
        self
    }

    pub fn disabled(mut self, disabled: bool) -> Self {
        self.disabled = disabled;
        self
    }

    pub fn on_change(mut self, handler: impl Fn(&bool, &mut Window, &mut App) + 'static) -> Self {
        self.on_change = Some(Rc::new(handler));
        self
    }
}

impl RenderOnce for OssereinRadio {
    fn render(self, _window: &mut Window, _cx: &mut App) -> impl IntoElement {
        let mut radio = Radio::new(self.id)
            .label(self.label)
            .checked(self.checked)
            .disabled(self.disabled);
        if let Some(handler) = self.on_change {
            radio = radio.on_change(move |checked, window, cx| handler(checked, window, cx));
        }
        radio
    }
}

/// A group that owns the selection and emits the chosen index.
#[derive(IntoElement)]
pub struct OssereinRadioGroup {
    id: SharedString,
    options: Vec<SharedString>,
    selected: Option<usize>,
    horizontal: bool,
    disabled: bool,
    on_change: Option<GroupHandler>,
}

impl OssereinRadioGroup {
    pub fn new(id: impl Into<SharedString>, options: Vec<SharedString>) -> Self {
        Self {
            id: id.into(),
            options,
            selected: None,
            horizontal: true,
            disabled: false,
            on_change: None,
        }
    }

    pub fn selected(mut self, selected: Option<usize>) -> Self {
        self.selected = selected;
        self
    }

    /// Stack the options vertically instead of in one row.
    pub fn vertical(mut self) -> Self {
        self.horizontal = false;
        self
    }

    pub fn disabled(mut self, disabled: bool) -> Self {
        self.disabled = disabled;
        self
    }

    pub fn on_change(mut self, handler: impl Fn(&usize, &mut Window, &mut App) + 'static) -> Self {
        self.on_change = Some(Rc::new(handler));
        self
    }
}

impl RenderOnce for OssereinRadioGroup {
    fn render(self, _window: &mut Window, _cx: &mut App) -> impl IntoElement {
        let id = self.id.clone();
        let mut group = if self.horizontal {
            RadioGroup::horizontal(self.id)
        } else {
            RadioGroup::vertical(self.id)
        }
        .selected_index(self.selected)
        .disabled(self.disabled)
        .children(
            self.options
                .into_iter()
                .enumerate()
                .map(move |(index, label)| {
                    Radio::new(ElementId::Name(format!("{id}-{index}").into())).label(label)
                }),
        );
        if let Some(handler) = self.on_change {
            group = group.on_click(move |index, window, cx| handler(index, window, cx));
        }
        group
    }
}
