# osserein-components

The component layer of **Osserein UI**: thin, opinionated wrappers over GPUI Kit 0.9.1 controls so that an
application gets one consistent API, one set of states and one visual language.

```rust
use osserein_components::{OssereinButton, OssereinCard, OssereinInput};

OssereinCard::new().titled("导出任务")
    .child(OssereinInput::new(&input_state))
    .footer(OssereinButton::new("go", "开始导出").primary());
```

36 modules: button, input, textarea, checkbox/switch, radio, select, slider, badge, tag, card,
separator, table, pagination, breadcrumb, link, tabs, toolbar, menu bar, context menu, sidebar,
dialog, sheet, toast, alert, progress (bar + ring), spinner, skeleton, empty state, kbd, hover card,
dropdown, tooltip, top bar, status bar and resizable panes.

## What it does not do

- It never re-implements a control that GPUI Kit already ships — it configures it.
- It never owns application state; every control is driven by the caller's data.
- It never invents colours: all styling comes from `osserein-core`.

Full specification: [design-system/components](https://github.com/osserein/osserein-ui/tree/main/design-system/components).

Licensed under MIT OR Apache-2.0.
