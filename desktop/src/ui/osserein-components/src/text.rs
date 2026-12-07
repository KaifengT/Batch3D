//! Typography primitives. Pages use these instead of raw font sizes.

use gpui_kit::component::ActiveTheme;
use gpui_kit::prelude::*;
use gpui_kit::*;
use osserein_core::{TextRole, role_line_height, role_size, role_weight, typography};

/// Semantic colour of a text run.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum TextTone {
    #[default]
    Primary,
    Secondary,
    Tertiary,
    Accent,
    Success,
    Warning,
    Danger,
}

/// A single styled text run.
#[derive(IntoElement)]
pub struct OssereinText {
    role: TextRole,
    tone: TextTone,
    content: SharedString,
    mono: bool,
}

impl OssereinText {
    pub fn new(role: TextRole, content: impl Into<SharedString>) -> Self {
        Self {
            role,
            tone: TextTone::Primary,
            content: content.into(),
            mono: matches!(role, TextRole::Mono),
        }
    }

    pub fn heading(content: impl Into<SharedString>) -> Self {
        Self::new(TextRole::Heading, content)
    }

    pub fn subheading(content: impl Into<SharedString>) -> Self {
        Self::new(TextRole::Subheading, content)
    }

    pub fn body(content: impl Into<SharedString>) -> Self {
        Self::new(TextRole::Body, content)
    }

    pub fn secondary(content: impl Into<SharedString>) -> Self {
        Self::new(TextRole::Secondary, content).tone(TextTone::Secondary)
    }

    pub fn caption(content: impl Into<SharedString>) -> Self {
        Self::new(TextRole::Caption, content).tone(TextTone::Tertiary)
    }

    pub fn mono(content: impl Into<SharedString>) -> Self {
        Self::new(TextRole::Mono, content)
    }

    pub fn tone(mut self, tone: TextTone) -> Self {
        self.tone = tone;
        self
    }
}

impl RenderOnce for OssereinText {
    fn render(self, _window: &mut Window, cx: &mut App) -> impl IntoElement {
        let theme = cx.theme();
        let color = match self.tone {
            TextTone::Primary => theme.foreground,
            TextTone::Secondary => theme.secondary_foreground,
            TextTone::Tertiary => theme.muted_foreground,
            TextTone::Accent => theme.link,
            TextTone::Success => theme.success,
            TextTone::Warning => theme.warning,
            TextTone::Danger => theme.danger,
        };
        let role = self.role;
        div()
            .text_size(role_size(role))
            .line_height(role_line_height(role))
            .font_weight(role_weight(role))
            .text_color(color)
            .when(self.mono, |this| {
                this.font_family(theme.mono_font_family.clone())
            })
            .child(self.content)
    }
}

/// Unstyled line-height helper for mixed runs inside a row.
pub fn body_line_height() -> Pixels {
    typography::role_line_height(TextRole::Body)
}
