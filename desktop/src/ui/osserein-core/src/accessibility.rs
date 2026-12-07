//! Accessibility helpers: target sizes, focus ring metrics and WCAG contrast.
//!
//! Contrast is checked by unit tests against the shipped palettes, so a future
//! palette edit that makes body text unreadable fails the build.

use gpui_kit::{Hsla, Pixels, Rgba, px};

use crate::colors::{OssereinPalette, dark_palette, light_palette};

/// Minimum pointer target for compact controls. Desktop mice tolerate 24 px;
/// touch and accessibility switches need more, so primary actions use 32 px.
pub const MIN_TARGET: Pixels = px(24.);

/// Focus ring width drawn outside the control border.
pub const FOCUS_RING_WIDTH: Pixels = px(2.);

/// Minimum body-text contrast (WCAG AA for normal text).
pub const MIN_BODY_CONTRAST: f32 = 4.5;

/// Minimum large-text / UI-chrome contrast (WCAG AA for large text).
pub const MIN_LARGE_CONTRAST: f32 = 3.0;

/// WCAG relative luminance of an opaque colour.
pub fn relative_luminance(color: Hsla) -> f32 {
    let (r, g, b) = hsl_to_srgb(color.h, color.s, color.l);
    let lin = |channel: f32| {
        if channel <= 0.03928 {
            channel / 12.92
        } else {
            ((channel + 0.055) / 1.055).powf(2.4)
        }
    };
    0.2126 * lin(r) + 0.7152 * lin(g) + 0.0722 * lin(b)
}

/// Flattens a translucent colour over an opaque one.
///
/// Composited chrome is not a token colour: once the tint sits over a blurred
/// backdrop the visible pixels are the blend, so that is what has to be
/// measured.
pub fn over(front: Hsla, back: Hsla) -> Hsla {
    let front: Rgba = front.into();
    let back: Rgba = back.into();
    let a = front.a;
    let mix = |f: f32, b: f32| f * a + b * (1. - a);
    Rgba {
        r: mix(front.r, back.r),
        g: mix(front.g, back.g),
        b: mix(front.b, back.b),
        a: 1.,
    }
    .into()
}

/// WCAG contrast ratio between two colours (1.0 – 21.0).
pub fn contrast_ratio(a: Hsla, b: Hsla) -> f32 {
    let la = relative_luminance(a);
    let lb = relative_luminance(b);
    let (light, dark) = if la >= lb { (la, lb) } else { (lb, la) };
    (light + 0.05) / (dark + 0.05)
}

/// Check the shipped palettes: every text token against every surface it may
/// sit on. Returns a list of human-readable failures (empty means pass).
pub fn palette_contrast_failures() -> Vec<String> {
    let mut failures = Vec::new();
    for (mode, palette) in [("dark", dark_palette()), ("light", light_palette())] {
        check(&mut failures, mode, &palette);
    }
    failures
}

fn check(failures: &mut Vec<String>, mode: &str, p: &OssereinPalette) {
    let surfaces = [
        ("background", p.background),
        ("sidebar", p.sidebar),
        ("surface", p.surface),
        ("surface-secondary", p.surface_secondary),
        ("surface-selected", p.surface_selected),
    ];
    let text = [
        ("text-primary", p.text_primary, MIN_BODY_CONTRAST),
        ("text-secondary", p.text_secondary, MIN_BODY_CONTRAST),
        ("text-tertiary", p.text_tertiary, MIN_LARGE_CONTRAST),
        ("accent-text", p.accent_text, MIN_BODY_CONTRAST),
    ];
    for (surface_name, surface) in surfaces {
        for (text_name, color, min) in text {
            let ratio = contrast_ratio(color, surface);
            if ratio < min {
                failures.push(format!(
                    "{mode}: {text_name} on {surface_name} = {ratio:.2} (< {min})"
                ));
            }
        }
    }
    // Text and icons drawn on top of a solid accent fill.
    let on_accent = contrast_ratio(p.accent_foreground, p.accent);
    if on_accent < MIN_BODY_CONTRAST {
        failures.push(format!(
            "{mode}: accent-foreground on accent = {on_accent:.2} (< {MIN_BODY_CONTRAST})"
        ));
    }
    for (name, color, min) in [
        ("success", p.success, MIN_LARGE_CONTRAST),
        ("warning", p.warning, MIN_LARGE_CONTRAST),
        ("danger", p.danger, MIN_LARGE_CONTRAST),
        ("info", p.info, MIN_LARGE_CONTRAST),
    ] {
        let ratio = contrast_ratio(color, p.surface);
        if ratio < min {
            failures.push(format!("{mode}: {name} on surface = {ratio:.2} (< {min})"));
        }
    }
}

/// HSL (all components 0–1) to sRGB (0–1).
fn hsl_to_srgb(h: f32, s: f32, l: f32) -> (f32, f32, f32) {
    if s <= f32::EPSILON {
        return (l, l, l);
    }
    let q = if l < 0.5 {
        l * (1.0 + s)
    } else {
        l + s - l * s
    };
    let p = 2.0 * l - q;
    (
        hue_to_rgb(p, q, h + 1.0 / 3.0),
        hue_to_rgb(p, q, h),
        hue_to_rgb(p, q, h - 1.0 / 3.0),
    )
}

fn hue_to_rgb(p: f32, q: f32, mut t: f32) -> f32 {
    if t < 0.0 {
        t += 1.0;
    }
    if t > 1.0 {
        t -= 1.0;
    }
    if t < 1.0 / 6.0 {
        p + (q - p) * 6.0 * t
    } else if t < 0.5 {
        q
    } else if t < 2.0 / 3.0 {
        p + (q - p) * (2.0 / 3.0 - t) * 6.0
    } else {
        p
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shipped_palettes_meet_wcag() {
        let failures = palette_contrast_failures();
        assert!(failures.is_empty(), "contrast failures: {failures:#?}");
    }

    #[test]
    fn contrast_of_black_and_white_is_21() {
        let black: Hsla = gpui_kit::rgb(0x000000).into();
        let white: Hsla = gpui_kit::rgb(0xFFFFFF).into();
        assert!((contrast_ratio(black, white) - 21.0).abs() < 0.01);
    }
}
