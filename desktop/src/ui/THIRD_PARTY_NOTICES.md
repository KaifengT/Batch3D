# Third-party notices

Osserein UI itself is dual-licensed under **MIT OR Apache-2.0** (see
`LICENSE-MIT` and `LICENSE-APACHE`). Batch3D includes its core, components and
platform crates in `desktop/src/ui`. This notice preserves the licensing record
from the Osserein UI workspace, including its upstream dependency inventory.

Last verified: 2026-11-19, against the exact versions in `Cargo.lock`.

---

## 1. Runtime dependencies

The table lists the direct and notable transitive dependencies of the imported
UI crates. Run `cargo metadata` from `desktop` for Batch3D's complete resolved graph.

| Crate | Version | License | Notes |
| --- | --- | --- | --- |
| `gpui-kit` | 0.9.1 | Apache-2.0 | UI framework: `gpui_kit::{base, component, assets}` |
| `gpui-component` | 0.9.1 | Apache-2.0 | Component library behind `gpui_kit::component` |
| `gpui-component-macros` | 0.9.1 | Apache-2.0 | Derive macros |
| `gpui-base` | 0.9.1 | Apache-2.0 | Base layer (`gpui_kit::base`) |
| `gpui-kit-assets` | 0.9.1 | Apache-2.0 + ISC (icons) | Bundles the Lucide icon set, see §3 |
| `gpui-pre` (+ `gpui-pre-*` sub-crates) | 0.3.12 | Apache-2.0 | Rendering engine, vendored here, see §2 |
| `zed-*` helpers (`zed-scap`, `zed-xim`, `zed-font-kit`) | as pinned | MIT / MIT OR Apache-2.0 | Screen capture, XIM, font enumeration |

### License inventory of the whole dependency graph

The original Osserein UI workspace reported the following inventory by declared
`license` field:

| Declared license | Packages |
| --- | --- |
| `MIT OR Apache-2.0` (and `Apache-2.0 OR MIT`, `MIT/Apache-2.0`, `Apache-2.0/MIT`) | 643 |
| `MIT` | 179 |
| `Apache-2.0` | 48 |
| `Unicode-3.0` (ICU data) | 22 |
| `Zlib` combinations | 20 + 3 |
| `BSD-3-Clause` / `BSD-2-Clause` | 9 / 4 |
| `Unlicense OR MIT` | 8 |
| `ISC` / `0BSD` | 5 / 2 |
| `Apache-2.0 WITH LLVM-exception` | 5 |
| `MPL-2.0` | 3 — `cbindgen`, `dwrote`, `option-ext` (file-level copyleft, build/Windows-only helpers) |

**No copyleft-only dependency is linked.** Three crates offer a copyleft branch
*alongside* a permissive one — `r-efi` (MIT OR Apache-2.0 OR LGPL-2.1-or-later,
twice in the graph) and `self_cell` (Apache-2.0 OR GPL-2.0-only). We take the
MIT/Apache branch, which is what the dual-license grant allows.

## 2. Vendored code: `vendor/gpui-pre`

`desktop/vendor/gpui-pre` is a copy of `gpui-pre 0.3.12` from the Zed GPUI project
(upstream: <https://github.com/zed-industries/zed>), © Zed Industries, Inc.,
licensed **Apache-2.0**. The upstream license text ships in the vendored tree as
`desktop/vendor/gpui-pre/LICENSE-APACHE`.

Our modifications are exactly three files, published as patches in
`desktop/patches/gpui-pre/`:

- `src/squircle.rs` — new file, superellipse path construction (`n = 2.5`);
- `src/gpui.rs` — one added `mod squircle;` line;
- `src/window.rs` — `paint_quad` routes solid rounded quads through the new path.

Rationale, upgrade procedure and the CRLF/line-ending constraint are documented in
`desktop/vendor/gpui-pre/VENDORED.md`.

**Not bundled:** the upstream test helpers in `src/svg_renderer.rs` reference the
fonts *IBM Plex Sans* and *Lilex* through `include_bytes!` paths that assume the
upstream repository layout. Those font files are **not** shipped here, so the
vendored crate's own unit tests cannot run (they compile fine as a dependency).
Both fonts are licensed under the SIL Open Font License 1.1 and would need their
`OFL.txt` added if ever bundled.

## 3. Icon set: Lucide

Icons come from <https://lucide.dev>, delivered through `gpui-kit-assets`.

- License: **ISC** (see `LICENSE-LUCIDE`).
- Copyright © 2026 Lucide Icons and Contributors.
- The icon geometry is used unmodified through the framework's `Icon` component;
  this repository does not redistribute a separate copy of the icon font or SVGs.

## 4. Fonts

The application renders with system fonts only. The Windows build uses **Segoe UI**
and **Consolas** (both installed by the operating system; not redistributed).
No font file is included in this repository or in the release binaries.

## 5. Images and screenshots

`desktop/vendor/gpui-pre/examples/image/exif-orientation-rotate-180.jpg` is an
upstream sample image from the Apache-2.0 licensed Zed repository. It is used by
upstream examples.

## 6. Documentation and design references

Design-system documentation is original work of this project. Fluent Design,
Windows, macOS, and Acrylic/Mica are trademarks or design languages of Microsoft
and Apple; they are referenced descriptively (what we deviate from and why) and no
Microsoft or Apple asset is redistributed.

---

## Checklist for future dependency changes

1. Run `cargo tree -e normal > /tmp/tree.txt` and diff against the previous
   release when adding a dependency.
2. Check the new crate's `license` field; anything not in
   {MIT, Apache-2.0, MIT OR Apache-2.0, BSD-2-Clause, BSD-3-Clause, ISC, Zlib,
   Unicode-3.0, MPL-2.0} needs a review before it is merged.
3. If a dependency is vendored (not fetched from crates.io), copy its license file
   into the vendored directory and add a section here.
4. Never commit a binary, font, icon font, or wallpaper under `assets/` without
   recording its license in this file.
