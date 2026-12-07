---
name: batch3d
description: Create or validate scenes for the Batch3D desktop viewer, and write or migrate its in-app Python scripts, panels, and callbacks. Use when the user explicitly requests Batch3D or b3d visualization, saved workspaces, or scripting, including requests in Chinese.
---

# Batch3D visualization

## Choose the deliverable

- **Saved visualization** — Write a workspace dictionary to `.pkl` by default. A Python script whose purpose is to **save a viewable file** can run under ordinary Python with the data dependencies installed.
- **Interactive Batch3D script** — Write a `.py` file to run in **Scripts → Open script → Run script**. The viewer supplies `b3d` for the script scene layer, `ui` for native panels, and `app` for desktop state, events, and commands. The module also supports `from b3d import b3d, ui, app` inside that session.
- Match the requested output. Both routes accept the same geometry dictionary, so a script can share its scene-building code with a file writer when both are requested.

## Saved scenes

Preserve the user's nested groups and meaningful leaf names. For point positions use a numeric NumPy array with XYZ in the last dimension. A line leaf needs lowercase `line` in its key and two endpoints per segment. Geometry arrays, vertex/face meshes, trimesh materials, cameras, coordinate conventions, and batch axes are described in the [scene format reference](references/scene-format.md).

```python
import pickle
import numpy as np

points = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0]], dtype=np.float32)
scene = {"survey": {"samples": points, "path_line": np.stack((points[:-1], points[1:]), axis=1)}}
with open("survey.pkl", "wb") as stream:
    pickle.dump(scene, stream, protocol=pickle.HIGHEST_PROTOCOL)
```

Check generated pickle or NumPy workspaces with the [bundled validator](scripts/validate_batch3d_input.py). Run the following from the skill directory, passing the saved file's path. Use a Python environment with NumPy and the dependencies needed to deserialize that file (such as trimesh for a pickled mesh). Load pickle and object-array inputs from trusted sources.

```shell
python scripts/validate_batch3d_input.py /path/to/survey.pkl
```

`INVALID` identifies errors to correct. For `OK_WITH_WARNINGS`, review any named leaves against the geometry the user expects to see. The viewer can display valid siblings when it skips a malformed object.

## In-app scripts and migration

Use [Desktop scripting](references/scripting.md) for runnable examples, scene-layer ownership, callbacks, and migration from Qt scripts. Consult the [Python API signatures](references/b3d.pyi) for method names, keyword arguments, event data, and supported desktop commands. The stub is an editor reference for the module injected by Batch3D.

Keep the distinction between the loaded file and the script layer explicit. `b3d.add(data)` replaces named top-level entries in the script layer. `b3d.updateObj(data)` replaces that layer, and `b3d.clear()` clears it. Use `app.state` to inspect the desktop's last reported scene. Create interactive controls with `ui.panel(...)`, and subscribe to viewer events with `app.on(...)`. Validate interactive behavior in the Batch3D script runtime, including the callbacks the task uses.
