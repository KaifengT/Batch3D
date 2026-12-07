//! Status and category badges built on GPUI Kit's Tag.

use gpui_kit::component::ActiveTheme as _;
use gpui_kit::component::Sizable;
use gpui_kit::component::tag::Tag;
use gpui_kit::prelude::*;
use gpui_kit::*;
use osserein_core::Radius;

/// Semantic badge tones.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum BadgeTone {
    #[default]
    Neutral,
    Accent,
    Success,
    Warning,
    Danger,
    Info,
}

/// A compact status label.
#[derive(IntoElement)]
pub struct OssereinBadge {
    tone: BadgeTone,
    text: SharedString,
    /// `None` follows the tone rule: neutral badges are outlined, semantic
    /// badges are filled.
    outlined: Option<bool>,
}

impl OssereinBadge {
    pub fn new(text: impl Into<SharedString>) -> Self {
        Self {
            tone: BadgeTone::Neutral,
            text: text.into(),
            outlined: None,
        }
    }

    pub fn tone(mut self, tone: BadgeTone) -> Self {
        self.tone = tone;
        self
    }

    /// Force the hairline treatment (no fill).
    pub fn outline(mut self) -> Self {
        self.outlined = Some(true);
        self
    }

    /// Force a filled chip even for the neutral tone.
    pub fn filled(mut self) -> Self {
        self.outlined = Some(false);
        self
    }
}

impl RenderOnce for OssereinBadge {
    fn render(self, _window: &mut Window, _cx: &mut App) -> impl IntoElement {
        let mut tag = match self.tone {
            BadgeTone::Neutral => Tag::secondary(),
            BadgeTone::Accent => Tag::primary(),
            BadgeTone::Success => Tag::success(),
            BadgeTone::Warning => Tag::warning(),
            BadgeTone::Danger => Tag::danger(),
            BadgeTone::Info => Tag::info(),
        }
        .small()
        .rounded(Radius::for_height(px(20.)));
        let outlined = self.outlined.unwrap_or(self.tone == BadgeTone::Neutral);
        if outlined {
            tag = tag.outline();
        }
        tag.child(self.text)
    }
}

/// A small status dot used in queues and lists.
pub fn status_dot(tone: BadgeTone, cx: &App) -> Div {
    let theme = cx.theme();
    let color = match tone {
        BadgeTone::Neutral => theme.muted_foreground,
        BadgeTone::Accent => theme.primary,
        BadgeTone::Success => theme.success,
        BadgeTone::Warning => theme.warning,
        BadgeTone::Danger => theme.danger,
        BadgeTone::Info => theme.info,
    };
    div()
        .size(osserein_core::Layout::DOT_SIZE)
        .rounded_full()
        .bg(color)
}
