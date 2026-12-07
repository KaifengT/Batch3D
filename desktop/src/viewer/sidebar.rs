use super::{Tool, Viewer};
use gpui_kit::Window;
use gpui_kit::assets::IconName;
use gpui_kit::component::Sizable as _;
use gpui_kit::component::button::{Button, ButtonVariants};
use gpui_kit::component::sidebar::{SidebarCollapsible, SidebarItem};
use gpui_kit::prelude::*;
use osserein_components::{OssereinSidebar, sidebar_item_with_icon};

impl Tool {
    pub(super) fn icon(self) -> IconName {
        match self {
            Self::Files => IconName::Folder,
            Self::FileDetails => IconName::FileSearch,
            Self::Elements => IconName::Network,
            Self::Materials => IconName::SwatchBook,
            Self::BatchSlicer => IconName::Layers,
            Self::Camera => IconName::Video,
            Self::Render => IconName::Settings2,
            Self::Console => IconName::SquareTerminal,
            Self::Scripts => IconName::FileText,
            Self::Settings => IconName::Settings,
        }
    }
}

impl Viewer {
    pub(super) fn workspace_sidebar(
        &self,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> impl IntoElement {
        let launcher = |tool: Tool, label: &'static str| {
            sidebar_item_with_icon(label, tool.icon())
                .active(self.active_tool == Some(tool))
                .on_click(
                    cx.listener(move |viewer, _, window, cx| viewer.open_tool(tool, window, cx)),
                )
        };
        let no_frame = self.frame.is_none();
        let export = sidebar_item_with_icon("Export image", IconName::ImageDown)
            .disable(no_frame)
            .on_click(cx.listener(|viewer, _, _, cx| viewer.screenshot(cx)));
        let export_depth = sidebar_item_with_icon("Export depth", IconName::ScanLine)
            .disable(no_frame || self.loading)
            .on_click(cx.listener(|viewer, _, _, cx| viewer.save_depth(cx)));
        let copy_image = sidebar_item_with_icon("Copy image", IconName::ClipboardCopy)
            .disable(no_frame)
            .on_click(cx.listener(|viewer, _, window, cx| viewer.copy_frame(window, cx)));
        let (toggle_icon, toggle_label) = if self.sidebar_collapsed {
            (IconName::PanelLeftOpen, "Expand sidebar")
        } else {
            (IconName::PanelLeftClose, "Collapse sidebar")
        };
        let toggle = Button::new("toggle-workspace-sidebar")
            .small()
            .ghost()
            .icon(toggle_icon)
            .accessibility_label(toggle_label)
            .tooltip(toggle_label)
            .on_click(cx.listener(|viewer, _, _, cx| {
                viewer.sidebar_collapsed = !viewer.sidebar_collapsed;
                cx.notify();
            }));
        OssereinSidebar::new("workspace-navigation")
            .collapsible(SidebarCollapsible::Icon)
            .collapsed(self.sidebar_collapsed)
            .header(toggle)
            .group(
                "Scene",
                [
                    launcher(Tool::Files, "Files"),
                    launcher(Tool::FileDetails, "File details"),
                    launcher(Tool::Elements, "Objects"),
                    launcher(Tool::Materials, "Materials"),
                    launcher(Tool::BatchSlicer, "Batch slicer"),
                ],
            )
            .group(
                "Viewport",
                [
                    launcher(Tool::Camera, "Camera"),
                    launcher(Tool::Render, "Render"),
                    export,
                    export_depth,
                    copy_image,
                ],
            )
            .group(
                "Advance",
                [
                    launcher(Tool::Console, "Console"),
                    launcher(Tool::Scripts, "Scripts"),
                ],
            )
            .footer(
                launcher(Tool::Settings, "Settings")
                    .collapsed(self.sidebar_collapsed)
                    .render("workspace-settings", window, cx),
            )
    }
}
