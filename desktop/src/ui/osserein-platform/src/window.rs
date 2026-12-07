//! Window construction and the Osserein title bar.
//!
//! GPUI Kit's `TitleBar` already draws its own controls and implements native
//! hit-testing (window_control_area on Windows, traffic lights on macOS), so the
//! Osserein title bar composes it instead of drawing buttons by hand.

use gpui_kit::component::{ActiveTheme, TitleBar, h_flex, v_flex};
use gpui_kit::prelude::*;
use gpui_kit::*;
use osserein_core::{Layout, Radius, Space, TextRole, role_size};

/// The desktop platform this build targets.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Platform {
    MacOs,
    Windows,
    Linux,
}

impl Platform {
    pub fn current() -> Self {
        if cfg!(target_os = "macos") {
            Platform::MacOs
        } else if cfg!(target_os = "windows") {
            Platform::Windows
        } else {
            Platform::Linux
        }
    }

    pub fn is_macos(self) -> bool {
        matches!(self, Platform::MacOs)
    }

    pub fn is_windows(self) -> bool {
        matches!(self, Platform::Windows)
    }

    pub fn name(self) -> &'static str {
        match self {
            Platform::MacOs => "macOS",
            Platform::Windows => "Windows",
            Platform::Linux => "Linux",
        }
    }

    /// macOS keeps native traffic lights, so content must clear them.
    pub fn title_bar_left_inset(self) -> Pixels {
        if self.is_macos() { px(78.) } else { px(0.) }
    }

    pub fn uses_native_window_controls(self) -> bool {
        self.is_macos()
    }
}

/// Build window options for a Osserein application window.
///
/// The title bar is transparent and app-owned on both platforms: the custom bar
/// draws itself, moves the window, and the platform module supplies the insets.
pub fn app_window_options(
    title: impl Into<SharedString>,
    width: f32,
    height: f32,
    cx: &App,
) -> WindowOptions {
    let platform = Platform::current();
    let traffic_light_position = if platform.is_macos() {
        Some(point(px(14.), px(14.)))
    } else {
        None
    };

    WindowOptions {
        window_bounds: Some(WindowBounds::centered(size(px(width), px(height)), cx)),
        window_min_size: Some(size(px(960.), px(640.))),
        titlebar: Some(TitlebarOptions {
            title: Some(title.into()),
            appears_transparent: true,
            traffic_light_position,
        }),
        app_owns_titlebar_drag: true,
        ..Default::default()
    }
}

/// Makes the window's own backdrop the glass sheet's underlay.
///
/// `Blurred` asks the compositor to blur whatever is behind the window and
/// hand it to us; GPUI then clears the swap chain to transparent instead of
/// opaque, so every pixel the application leaves unpainted shows the blurred
/// backdrop. Only the chrome uses that: the document paints an opaque sheet
/// on top. Without compositor support the window still renders — the
/// backdrop just comes through unblurred.
pub fn with_glass(options: WindowOptions) -> WindowOptions {
    WindowOptions {
        window_background: WindowBackgroundAppearance::Blurred,
        ..options
    }
}

/// Removes the opaque surface GPUI Kit paints across the whole window.
///
/// GPUI Kit's window plugin styles the root surface with the theme
/// background. For a glass window that fill has to go: it would cover the
/// backdrop before any application element is drawn. Plugins style the
/// surface in registration order and refinements win, so registering this
/// one after `gpui_kit::init` replaces the fill without editing the library.
pub struct GlassSurface;

impl Render for GlassSurface {
    fn render(&mut self, _window: &mut Window, _cx: &mut Context<Self>) -> impl IntoElement {
        div()
    }
}

impl gpui_kit::base::RootPlugin for GlassSurface {
    fn style(&self, surface: &mut Stateful<Div>, _window: &mut Window, _cx: &mut App) {
        use Refineable as _;
        // Alpha 0, not a dark fill: the window is cleared to transparent and
        // the chrome sheet is painted by the application root.
        surface
            .style()
            .refine(&StyleRefinement::default().bg(gpui::transparent_black()));
    }
}

/// Install the transparent root surface. Call once, after `gpui_kit::init`.
pub fn install_glass(cx: &mut App) {
    gpui_kit::base::Root::register_plugin::<GlassSurface>(cx, |_, _| GlassSurface);
}

/// True when the OS asks for the dark appearance.
pub fn window_appearance_is_dark(window: &Window) -> bool {
    matches!(
        window.appearance(),
        WindowAppearance::Dark | WindowAppearance::VibrantDark
    )
}

/// Run `on_change` whenever the OS appearance flips.
pub fn watch_appearance(
    window: &mut Window,
    callback: impl FnMut(&mut Window, &mut App) + 'static,
) -> Subscription {
    window.observe_window_appearance(callback)
}

/// The Osserein application title bar.
#[derive(IntoElement)]
pub struct OssereinTitleBar {
    title: SharedString,
    subtitle: Option<SharedString>,
    leading: Vec<AnyElement>,
    trailing: Vec<AnyElement>,
}

impl OssereinTitleBar {
    pub fn new(title: impl Into<SharedString>) -> Self {
        Self {
            title: title.into(),
            subtitle: None,
            leading: Vec::new(),
            trailing: Vec::new(),
        }
    }

    pub fn subtitle(mut self, subtitle: impl Into<SharedString>) -> Self {
        self.subtitle = Some(subtitle.into());
        self
    }

    pub fn leading(mut self, element: impl IntoElement) -> Self {
        self.leading.push(element.into_any_element());
        self
    }

    pub fn trailing(mut self, element: impl IntoElement) -> Self {
        self.trailing.push(element.into_any_element());
        self
    }
}

impl RenderOnce for OssereinTitleBar {
    fn render(self, _window: &mut Window, cx: &mut App) -> impl IntoElement {
        let platform = Platform::current();
        let theme = cx.theme();
        let title_color = theme.foreground;
        let muted = theme.muted_foreground;

        let mut title_block = h_flex()
            .flex_1()
            .min_w_0()
            .items_center()
            .gap(Space::SM)
            .pl(platform.title_bar_left_inset())
            .children(self.leading);

        title_block = title_block.child(
            div()
                .text_size(role_size(TextRole::Subheading))
                .line_height(px(20.))
                .font_weight(FontWeight::SEMIBOLD)
                .text_color(title_color)
                .child(self.title),
        );

        if let Some(subtitle) = self.subtitle {
            title_block = title_block.child(
                div()
                    .text_size(role_size(TextRole::Secondary))
                    .text_color(muted)
                    .child(subtitle),
            );
        }

        TitleBar::new().h(Layout::TITLE_BAR_HEIGHT).child(
            h_flex()
                .flex_1()
                .items_center()
                .justify_between()
                .child(title_block)
                .child(
                    h_flex()
                        .items_center()
                        .gap(Space::SM)
                        .children(self.trailing),
                ),
        )
    }
}

/// A small Osserein wordmark used by the title bar and sidebar.
pub fn wordmark(cx: &mut App) -> impl IntoElement {
    let accent = cx.theme().primary;
    let fg = cx.theme().primary_foreground;
    h_flex()
        .items_center()
        .gap(Space::SM)
        .child(
            div()
                .size(px(22.))
                .rounded(Radius::SM)
                .bg(accent)
                .flex()
                .items_center()
                .justify_center()
                .text_color(fg)
                .text_size(px(13.))
                .font_weight(FontWeight::SEMIBOLD)
                .child("R"),
        )
        .child(
            v_flex()
                .gap(px(1.))
                .child(
                    div()
                        .text_size(role_size(TextRole::Body))
                        .font_weight(FontWeight::SEMIBOLD)
                        .child("Osserein UI"),
                )
                .child(
                    div()
                        .text_size(role_size(TextRole::Caption))
                        .text_color(cx.theme().muted_foreground)
                        .child("Design System"),
                ),
        )
}
