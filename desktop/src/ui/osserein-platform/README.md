# osserein-platform

Windows and macOS adaptation for **Osserein UI**: window options, glass (acrylic) backdrop, title bar,
appearance watching and keyboard shortcuts.

```rust
use osserein_platform::{app_window_options, install_glass, with_glass};

let options = with_glass(app_window_options("Osserein UI", size(1360., 900.)));
cx.open_window(options, |window, cx| {
    install_glass(cx);              // root surface becomes transparent
    cx.new(|cx| MyApp::new(window, cx))
});
```

Platform facts are exposed instead of guessed: `Platform::current()`, `windows::is_windows_11()`,
`windows::supports_mica()`, `macos::traffic_light_position()`.

**macOS support is compile-checked only** — the crate has never been built or run on a Mac. That is stated
in [design-system/platforms](https://github.com/osserein/osserein-ui/tree/main/design-system/platforms) and
repeated in every release note until it changes.

Licensed under MIT OR Apache-2.0.
