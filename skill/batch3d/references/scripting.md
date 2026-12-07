# Python scripts in Batch3D Desktop

Run a local `.py` file from **Scripts → Open script → Run script**. The viewer supplies `from b3d import app, b3d, ui` inside its Python process. Use top-level code or an `if __name__ == "__script__":` guard. A standalone data generator can use ordinary Python and the scene file formats. For runtime method signatures, see [b3d.pyi](b3d.pyi).

## Scene data and object identity

- `b3d.add(data)` and `addObj` merge top-level keys into the script layer. A replacement group supplies **all** of its children. To edit one child while retaining siblings, copy the group from `b3d.getWorkspaceObj()`, change it, and submit the whole group. This getter gives a shallow copy of script data. Call `add` or `updateObj` to publish changes.
- `b3d.updateObj(data)` and `loadObj(data)` replace the script layer. These methods and `add` accept a scene dictionary, a supported file path, or a list/tuple of file paths. `b3d.rm("name")` removes a top-level key, and `b3d.rm(["a", "b"])` removes both keys. `b3d.clear()` empties the script layer. To open a file as the viewer's main scene, use `app.command("app.open", path)`. `app.command("app.clear_scene")` clears both layers.
- For visibility and point size or line width, use `b3d.setObjectProps(("survey", "points"), {"visible": True, "size": 4})`. For a transform, use `b3d.setObjTransform(name, matrix)` with a finite 4×4 matrix. These commands also resolve group names to their descendants. With duplicate names across layers or literal slashes in keys, use the exact `id` from `app.state["objects"]`. The list/tuple shorthand joins names with `/`.

## A script with a native panel

```python
import numpy as np
from b3d import b3d, ui

def show_cloud():
    points = np.random.default_rng(7).normal(size=(200, 3)).astype("float32")
    panel = ui.panel("Cloud preview", id="cloud-preview")

    def show_count(count):
        b3d.add({"preview_points": points[:count]})
        b3d.setObjectProps("preview_points", {"size": 4})

    count = panel.slider("Points", 20, 200, step=20, value=100, on_change=show_count)
    panel.button("Fit scene", b3d.fit)
    show_count(count.value)
    b3d.fit()

show_cloud()
```

Buttons call `on_click()`. Selectors, checkboxes, sliders, number and text inputs call `on_change(value)`. Assigning `handle.value` updates the control without invoking its callback. Use `handle.label` for label text, `panel.row()` or `panel.column()` for layout, and `panel.close()` to remove the panel.

## Events and session lifetime

```python
from b3d import app, ui

def show_probe():
    panel = ui.panel("Surface probe", id="surface-probe")
    result = panel.label("Middle-click a surface")

    def picked(event):
        if event["button"] == "middle":
            x, y, z = event["position"]
            result.label = f"World XYZ: {x:.3f}, {y:.3f}, {z:.3f}"

    return app.on("viewport.pick", picked)

stop_probe = show_probe()
```

`viewport.pick` fires on a left or middle click that hits a surface. Its payload includes world-space `position`, viewport-pixel `uv`, and `button`. Call `stop_probe()` to unsubscribe. `scene.loaded` delivers a host state snapshot on successful non-script scene loads. Script-layer updates deliberately skip this event.

Scripts, callbacks and Console share one namespace. File scripts and their callbacks resolve relative paths from the script's directory. Console uses the most recently run file's directory. Rerunning the same file refreshes its panels and subscriptions while retaining Python variables and the script layer. **Reset session** clears variables, panels, subscriptions and script geometry. Use explicit file output for anything that must survive a restart.

## Host commands and legacy migrations

`app.state` is a snapshot refreshed **before** a script, console submission or callback runs. It includes `file`, `objects`, `selected_ids`, `batch`, `max_batch`, `camera`, `renderer`, and `ui`. Scene snapshots and queued commands reach the desktop after the current call returns. Read back the resulting state in a later callback or Console submission. `app.command(name, value)` accepts finite JSON-compatible values and queues a desktop action.

| Task in an older script | Current desktop interface |
| --- | --- |
| Build Qt widgets, connect signals, or run a GUI event loop | Build controls with `ui.panel` or `ui.show`. Use widget callbacks and `app.on` for host events. |
| Construct GL object instances or edit properties on objects from `GL.getObjectList()` | Submit NumPy, trimesh, or mesh dictionaries with `b3d.add`. Use IDs from `app.state["objects"]` and `setObjectProps`. The visibility key is `visible`; the legacy `isShow` key has no effect. |
| Set camera pose or projection | `b3d.camera.set(center=[0, 0, 0], yaw=45, pitch=30, distance=5)` uses degrees. Use `b3d.camera.projection("orthographic")` or `b3d.camera.observe(camera_id)` for an imported calibrated camera. |
| Set display mode, sampling or lights | `app.command("renderer.mode", "shaded")`, `app.command("renderer.settings", {"max_samples": 128, "denoise": True})`, and `app.command("renderer.lighting", {"environment_intensity": 0.55})`. The `"rt"` mode uses the OptiX backend on supported Windows systems. |
| Style arrows or RT materials | **Render → Line arrows** controls all lines. Arrows have no script command. Supply a mesh dictionary's `rt_material` or a trimesh mesh's `metadata["b3d_rt_material"]` to author RT overrides. The sidebar's **Materials** panel edits them interactively. |
| Read a framebuffer, call `saveRGBAMap` / `saveDepthMap`, or compile a shader | The current Python bridge exposes no framebuffer capture or shader API. Use **Export image** or **Export depth** in the sidebar for viewport output. A script can save its own data with pickle or NumPy. |

The compatibility object `b3d.GL` forwards a small set of camera, rendering and signal calls used by older examples. `getObjectList()` maps names to `None`. `b3d.GL.middleMouseClickSignal.connect(fn)` passes `fn(uv, position)`, and `b3d.workspaceUpdatedSignal.connect(fn)` passes the script workspace when `scene.loaded` fires. Consult [b3d.pyi](b3d.pyi) before porting further calls.

## Testing callbacks from a source checkout

For a headless check, start `python -I -B desktop/data_service/script_service.py <existing-temp-directory>` from the Batch3D project with its Python environment. The service accepts one JSON object per input line. Send `{"op":"run_file","path":"/absolute/path/to/script.py"}`, then read through the `done` event. The `panel` reply gives the current widget IDs. Send a `widget_event` with that widget's `id` and new `value` to exercise a control, or a `host_event` with `name` and `value` to exercise a subscription. Check the emitted scene, panel, command, and error output. This exercises the Python callback and its outgoing requests. Rendering and actual pointer picking require the desktop host.
