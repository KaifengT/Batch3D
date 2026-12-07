//! Resizable splits, re-exported from GPUI Kit.
//!
//! `h_resizable` / `v_resizable` come with the correct handle appearance
//! already applied, so product code only supplies the panels.

pub use gpui_kit::component::resizable::{
    HandleEdge, ResizablePanel, ResizablePanelEvent, ResizablePanelGroup, ResizableState,
    ResizeHandle, h_resizable, resizable_panel, v_resizable,
};
