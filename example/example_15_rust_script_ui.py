"""Batch3D desktop: a native panel with six controls and a live point cloud."""

import numpy as np
from b3d import app, b3d, ui


def show_demo():
    rng = np.random.default_rng(15)
    points = rng.normal(size=(2400, 3)).astype(np.float32)
    palette = {"Blue": [0.23, 0.60, 1.0], "Amber": [1.0, 0.59, 0.24]}
    panel = ui.panel("Point cloud controls", id="point-cloud")
    summary = panel.label("")

    def update(_=None):
        length = int(count.value)
        xyz = points[:length] * scale.value
        colors = np.broadcast_to(palette[color.value], xyz.shape)
        b3d.add({"demo points": np.column_stack((xyz, colors))})
        app.command("scene.props", {
            "name": "demo points",
            "props": {"visible": visible.value, "size": 4},
        })
        summary.label = f"{name.value} · {length:,} points"

    name = panel.text("Name", value="Gaussian points", on_change=update)
    color = panel.select("Color", list(palette), on_change=update)
    count = panel.slider("Point count", 100, 2400, value=800, step=100, on_change=update)
    scale = panel.number("Scale", min=0.1, max=5.0, value=0.65, step=0.05, on_change=update)
    visible = panel.checkbox("Show points", value=True, on_change=update)
    with panel.row():
        ui.button("Focus", b3d.fit)
        ui.button("Reset camera", b3d.camera.reset)
    update()
    b3d.fit()


show_demo()
