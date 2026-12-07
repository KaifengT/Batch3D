# osserein-core

Design tokens, palettes, typography and theme wiring for **Osserein UI**, a desktop design system built on
[GPUI Kit](https://crates.io/crates/gpui-kit) 0.9.1.

Everything a surface is allowed to use lives here: spacing, radius, motion, layout metrics, the two density
tiers, the dark/light palettes and the semantic colour roles that GPUI Kit components read through
`cx.theme()`.

```rust
use osserein_core::{Radius, Space, active_palette, init_theme};

init_theme(cx);                     // install the palette + radii into the GPUI Kit theme
let gap = Space::SM;                // 8 px
let radius = Radius::for_height(px(32.)); // 8 px, derived from the control height
let palette = active_palette(cx);   // semantic colours for the current mode
```

## Design rules

- No raw hex in application code: colours come from `active_palette(cx)` or `cx.theme()`.
- Radius is computed with `Radius::for_height` (controls) and `Radius::for_surface` (panels), never hand-picked.
- Continuous corners need the `gpui-pre` patch shipped in the repository; see `vendor/gpui-pre/VENDORED.md`.

Full documentation: [design-system/foundations](https://github.com/osserein/osserein-ui/tree/main/design-system/foundations).

Licensed under MIT OR Apache-2.0.
