use gpui_kit::component::button::{Button, ButtonVariants};
use gpui_kit::component::input::InputState;
use gpui_kit::component::{Disableable as _, Icon, IconName, Sizable as _, h_flex};
use gpui_kit::prelude::*;
use gpui_kit::*;
use osserein_components::{OssereinCheckbox, OssereinInput};
use osserein_core::{Radius, Space};

pub(crate) fn icon_button(
    id: impl Into<ElementId>,
    icon: impl Into<Icon>,
    label: impl Into<SharedString>,
) -> Button {
    let label = label.into();
    Button::new(id)
        .small()
        .ghost()
        .rounded(Radius::SM)
        .icon(icon)
        .accessibility_label(label.clone())
        .tooltip(label)
}

pub(crate) fn toolbar(
    filter: &Entity<InputState>,
    can_refresh: bool,
    refresh: impl Fn(&ClickEvent, &mut Window, &mut App) + 'static,
    recursive: OssereinCheckbox,
) -> AnyElement {
    let refresh = icon_button("file-refresh", IconName::RefreshCw, "Refresh file list")
        .disabled(!can_refresh)
        .on_click(refresh);
    h_flex()
        .w_full()
        .gap(Space::XS)
        .child(
            div()
                .flex_1()
                .min_w_0()
                .child(OssereinInput::new(filter).prefix(Icon::new(IconName::Search).small())),
        )
        .child(refresh)
        .child(div().flex_shrink_0().child(recursive))
        .into_any_element()
}

pub(crate) fn recursive_checkbox(
    checked: bool,
    enabled: bool,
    on_change: impl Fn(&bool, &mut Window, &mut App) + 'static,
) -> OssereinCheckbox {
    OssereinCheckbox::new("file-recursive", "Recursive")
        .checked(checked)
        .disabled(!enabled)
        .tooltip("Include files in subfolders")
        .on_change(on_change)
}
