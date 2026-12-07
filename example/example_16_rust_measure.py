"""Batch3D desktop: measure distances on a mesh using middle mouse clicks."""

import numpy as np
from b3d import app, b3d, ui


def measure():
    endpoints = []
    summary = ui.label("Middle-click two points on a mesh.")

    def clear():
        endpoints.clear()
        b3d.rm(["measure_points_#FFA04D", "measure_line_#FFA04D"])
        summary.label = "Middle-click two points on a mesh."

    def pick(event):
        if event["button"] != "middle":
            return
        if len(endpoints) == 2:
            clear()
        endpoints.append(event["position"])
        b3d.add({"measure_points_#FFA04D": np.asarray(endpoints, dtype=np.float32)})
        b3d.setObjectProps("measure_points_#FFA04D", {"size": 9})
        if len(endpoints) == 1:
            summary.label = "Choose the second point."
        else:
            line = np.asarray(endpoints, dtype=np.float32)
            b3d.add({"measure_line_#FFA04D": line[None, :, :]})
            b3d.setObjectProps("measure_line_#FFA04D", {"size": 3})
            summary.label = f"Distance: {np.linalg.norm(line[0] - line[1]):.4f}"

    panel = ui.show(
        "Measure distance",
        ui.column(summary, ui.row(
            ui.button("Clear measurement", clear),
            ui.button("Fit scene", b3d.fit),
        )),
        id="distance",
    )
    app.on("viewport.pick", pick)
    return panel


measure()
