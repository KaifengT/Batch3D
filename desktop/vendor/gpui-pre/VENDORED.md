# Vendored: gpui-pre 0.3.12 (Zed's GPUI)

This directory is **not our code**. It is an unmodified copy of the `gpui-pre`
crate except for two patches that add continuous (superellipse) corners.

| | |
|---|---|
| Upstream project | GPUI, the UI framework from Zed |
| Upstream repository | https://github.com/zed-industries/zed |
| Upstream crate | `gpui-pre` (published snapshot of Zed's `gpui`) |
| Snapshot commit | `zed@d2a4fb6` (recorded in the crate description) |
| Version vendored | `0.3.12` |
| Crate license | Apache-2.0 — see `LICENSE-APACHE` in this directory |
| Local modifications | `src/gpui.rs`, `src/window.rs`, new `src/squircle.rs` |
| Patches | `../../patches/gpui-pre/0001-add-squircle-path.patch`, `0002-paint-continuous-quad.patch` |

Everything else in this tree — all 162 other files — is byte-identical to the
crate as published on crates.io, including its CRLF line endings and its
normalized `Cargo.toml`.

## Why it is vendored

GPUI Kit 0.9.1 pins `gpui-pre = 0.3.12` and paints every rounded quad with a
circular arc. At UI radii (6–12 px) a circular arc meets the straight edge with a
visible curvature discontinuity: the corner reads as "snipped off" rather than
smooth. The design system wants a superellipse (the "squircle" of iOS / macOS
window corners).

GPUI offers no hook for this, so `vendor/gpui-pre` carries the smallest change
that adds it:

1. `src/squircle.rs` — a pure path builder. `push_corner` walks
   `p = center + (r·cos^(2/n), r·sin^(2/n))`, `push_contour` stitches four corners
   plus four straight edges, `squircle_path` returns the fill contour and
   `squircle_ring_path` returns an EvenOdd ring for borders (so a border can be a
   pure outline on a transparent background, with per-edge widths).
   `CORNER_EXPONENT = 2.5`, `SEGMENTS_PER_CORNER = 10`.
2. `src/gpui.rs` — one line, `mod squircle;`.
3. `src/window.rs` — `Window::paint_quad` routes solid, rounded, non-pill quads
   through `paint_continuous_quad`, which snaps the bounds and the border widths to
   device pixels before painting the path.
   **Pills and circles are excluded**: if the radius is at least half the short
   side the original quad path is used, otherwise switch tracks, progress bars and
   avatars would get square end caps.

Why 2.5 rather than 2.0 or 4.0: 2.0 is the ellipse (what upstream already draws),
4.0 reads as a chamfer at UI sizes. 2.5 keeps the corner round while driving the
curvature at the tangent point to zero, which is what removes the visible seam.

## How to upgrade gpui-pre (when GPUI Kit moves to a newer upstream)

1. Download the new registry source into a scratch directory.
2. Compare it with this tree: `diff -r` should report only the three files above.
3. Convert those three files to CRLF (upstream ships CRLF) if your editor rewrote them.
4. Apply the patches with `git apply -p1` from the crate root, fix rejects by hand,
   delete `Cargo.lock` if the download included one.
5. Run `cargo build --release -p batch3d-desktop` from `desktop`.
6. Re-take the corner evidence: the 8× crops of a primary button, a navigation row
   and a progress-bar cap must show one continuous curve and half-round caps.
7. Update the table above.

If upstream ever grows native squircle support, drop the vendor directory, the
`[patch.crates-io]` entry and these patches together.

## Verifying the patches reproduce this tree

```powershell
$reg = "<cargo-registry>/src/.../gpui-pre-0.3.12"
robocopy $reg D:/tmp/precheck /E
cd D:/tmp/precheck
git apply -p1 <repo>/desktop/patches/gpui-pre/0001-add-squircle-path.patch
git apply -p1 <repo>/desktop/patches/gpui-pre/0002-paint-continuous-quad.patch
# src/gpui.rs, src/window.rs, src/squircle.rs must now be byte-identical to
# vendor/gpui-pre/src/{gpui.rs,window.rs,squircle.rs}
```
