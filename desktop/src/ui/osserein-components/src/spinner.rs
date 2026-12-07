//! Loading spinner and inline busy indicator.

use gpui_kit::component::spinner::Spinner;
use gpui_kit::component::{ActiveTheme, Sizable};
use gpui_kit::prelude::*;
use gpui_kit::*;
use osserein_core::{Density, IconSize};

/// A themed spinner.
#[derive(IntoElement)]
pub struct OssereinSpinner {
    density: Option<Density>,
    large: bool,
}

impl OssereinSpinner {
    pub fn new() -> Self {
        Self {
            density: None,
            large: false,
        }
    }

    /// Pin a density instead of following the application density global.
    pub fn density(mut self, density: Density) -> Self {
        self.density = Some(density);
        self
    }

    pub fn large(mut self) -> Self {
        self.large = true;
        self
    }
}

impl Default for OssereinSpinner {
    fn default() -> Self {
        Self::new()
    }
}

impl RenderOnce for OssereinSpinner {
    fn render(self, _window: &mut Window, cx: &mut App) -> impl IntoElement {
        let size = if self.large {
            IconSize::LG
        } else {
            self.density
                .unwrap_or_else(|| osserein_core::OssereinDensity::current(cx))
                .icon_size()
        };
        Spinner::new().with_size(size).color(cx.theme().primary)
    }
}
