"""Batch3D 的 Liquid Glass 图标场景。在 Scripts 中打开此文件并运行。

与 batch3d-windows.svg 放在同一目录。Windows 的 OptiX 模式用于渲染玻璃折射。
"""

from math import ceil
from pathlib import Path
import re
import sys
from xml.etree import ElementTree

import numpy as np
import trimesh


SVG_NS = "{http://www.w3.org/2000/svg}"
SVG_TOKENS = re.compile(r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?|[A-Za-z]")
PLATE_SIDE = 2.40
PLATE_HEIGHT = 0.16
PLATE_RADIUS = 0.51
PLATE_COLOR = (231 / 255, 238 / 255, 227 / 255)
CAMERA_CENTER = (0.0, 0.0, 0.04)
CAMERA_DISTANCE = 2.86
ICON_PITCH = 74.0

# X runs right, Y up the artwork, and +Z out of the front of the tile.
# D sits on a separate level where its lower left overlays the upper bowl of B.
GLYPHS = (
    ("stem", "I 竖干", 0.126, 0.055, 0.024, (0.69, 0.92, 0.85)),
    ("three", "3 双弧", 0.126, 0.055, 0.024, (0.76, 0.94, 0.89)),
    ("superscript-d", "D 上标", 0.230, 0.043, 0.024, (0.85, 0.97, 0.93)),
)
LIGHT_RIG = (
    ("主光", (-1.65, 1.70, 2.60), (1.0, 0.95, 0.88), 4.2, 2.10, 1.45, -16.0),
    ("补光", (1.55, -1.55, 2.25), (0.83, 0.93, 1.0), 1.8, 1.85, 1.25, 18.0),
    ("轮廓光", (1.70, 1.65, 1.20), (0.95, 1.0, 0.97), 4.0, 1.65, 0.55, 34.0),
)


def svg_contours(path_data):
    """Sample the absolute line and Bézier commands in the approved icon."""
    tokens = iter(SVG_TOKENS.findall(path_data))
    contours = []

    def point():
        return np.array([float(next(tokens)), float(next(tokens))])

    for command in tokens:
        if command == "M":
            current = point()
            contour = [current]
        elif command in ("H", "V"):
            current = current.copy()
            current[0 if command == "H" else 1] = float(next(tokens))
            contour.append(current)
        elif command in ("Q", "C"):
            controls = [current, point(), point()]
            if command == "C":
                controls.append(point())
            controls = np.asarray(controls)
            length = np.linalg.norm(np.diff(controls, axis=0), axis=1).sum()
            count = max(5, ceil(length / 3.0))
            t = np.linspace(0, 1, count + 1)[1:, None]
            u = 1 - t
            if command == "Q":
                samples = u * u * controls[0] + 2 * u * t * controls[1] + t * t * controls[2]
            else:
                samples = (u**3 * controls[0] + 3 * u**2 * t * controls[1]
                           + 3 * u * t**2 * controls[2] + t**3 * controls[3])
            contour.extend(samples)
            current = controls[-1]
        elif command == "Z":
            if np.array_equal(contour[0], contour[-1]):
                contour.pop()
            contours.append(np.asarray(contour))
        else:
            raise ValueError(f"Unsupported icon path command {command!r}")
    return contours


def cross2(a, b):
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def ccw_loop(points):
    points = np.asarray(points, dtype=np.float64)
    keep = np.linalg.norm(points - np.roll(points, 1, axis=0), axis=1) > 1e-9
    points = points[keep]
    return points if cross2(points, np.roll(points, -1, axis=0)).sum() > 0 else points[::-1]


def cap_triangles(points):
    """Ear clipping for one counterclockwise loop."""
    triangles = []
    remaining = list(range(len(points)))
    while len(remaining) > 3:
        for index, current in enumerate(remaining):
            previous = remaining[index - 1]
            following = remaining[(index + 1) % len(remaining)]
            a, b, c = points[[previous, current, following]]
            if cross2(b - a, c - a) <= 1e-12:
                continue
            other = points[[i for i in remaining if i not in (previous, current, following)]]
            inside = (
                (cross2(b - a, other - a) >= -1e-12)
                & (cross2(c - b, other - b) >= -1e-12)
                & (cross2(a - c, other - c) >= -1e-12)
            )
            if not inside.any():
                triangles.append((previous, current, following))
                remaining.pop(index)
                break
        else:
            raise ValueError("The inset glyph contour could not be triangulated.")
    return np.asarray(triangles + [tuple(remaining)], dtype=np.int64)


def align_annulus(outer, hole):
    """Match samples by angle for two convex contours sharing an interior."""
    center = hole.mean(axis=0)
    vectors = np.vstack((outer, hole)) - center
    angles = np.unique(np.round(np.arctan2(vectors[:, 1], vectors[:, 0]), 10))
    rays = np.column_stack((np.cos(angles), np.sin(angles)))
    aligned = []
    for loop in (outer, hole):
        start = loop - center
        edge = np.roll(loop, -1, axis=0) - loop
        denominator = cross2(rays[:, None], edge)
        with np.errstate(divide="ignore", invalid="ignore"):
            fraction = cross2(start, rays[:, None]) / denominator
            distance = cross2(start, edge) / denominator
        hits = (distance > 0) & (fraction >= -1e-8) & (fraction <= 1 + 1e-8)
        distance = np.min(np.where(hits, distance, np.inf), axis=1)
        if not np.isfinite(distance).all():
            raise ValueError("The glass letter counter could not be sampled.")
        aligned.append(center + rays * distance[:, None])
    return aligned, rays


def inward_miters(loop):
    edges = np.roll(loop, -1, axis=0) - loop
    edges /= np.linalg.norm(edges, axis=1, keepdims=True)
    left = np.column_stack((-edges[:, 1], edges[:, 0]))
    previous = np.roll(left, 1, axis=0)
    return (left + previous) / (1 + (left * previous).sum(axis=1, keepdims=True))


def glass_mesh(contours, center_z, half_thickness, rim):
    """Loft an elliptical rounded rim around a closed, thin glass letter."""
    loops = [ccw_loop(loop) for loop in contours]
    if len(loops) == 2:
        loops, rays = align_annulus(*loops)
    sizes = [len(loop) for loop in loops]
    layer_size = sum(sizes)
    miters = [-rays, rays] if len(loops) == 2 else [inward_miters(loops[0])]

    angle = np.linspace(0, np.pi / 2, 7)
    edge_half_thickness = 0.0065
    inset = rim * (1 - np.cos(angle))
    height = edge_half_thickness + (half_thickness - edge_half_thickness) * np.sin(angle)
    levels = list(zip(-height[::-1], inset[::-1])) + list(zip(height, inset))
    rings = [np.vstack([loop + depth * miter for loop, miter in zip(loops, miters)])
             for _, depth in levels]
    vertices = np.vstack([np.column_stack((ring, np.full(layer_size, center_z + z)))
                          for ring, (z, _) in zip(rings, levels)])

    faces = []
    start = 0
    for loop_number, size in enumerate(sizes):
        first = np.arange(start, start + size)
        second = np.roll(first, -1)
        for layer in range(len(levels) - 1):
            a, b = first + layer * layer_size, second + layer * layer_size
            shell = np.vstack((np.column_stack((a, b, b + layer_size)),
                               np.column_stack((a, b + layer_size, a + layer_size))))
            faces.append(shell if loop_number == 0 else shell[:, ::-1])
        start += size

    if len(loops) == 1:
        cap = cap_triangles(rings[-1])
    else:
        a = np.arange(sizes[0])
        b = np.roll(a, -1)
        cap = np.vstack((np.column_stack((a, b, b + sizes[0])),
                         np.column_stack((a, b + sizes[0], a + sizes[0]))))
    faces.extend((cap[:, ::-1], cap + (len(levels) - 1) * layer_size))
    return trimesh.Trimesh(vertices=vertices, faces=np.vstack(faces), process=False)


def material(mesh, color, roughness, *, glass=False):
    rgba = np.rint(np.r_[color, 1.0] * 255).astype(np.uint8)
    mesh.visual = trimesh.visual.TextureVisuals(material=trimesh.visual.material.PBRMaterial(
        baseColorFactor=rgba, metallicFactor=0.0, roughnessFactor=roughness, alphaMode="OPAQUE",
    ))
    if glass:
        mesh.metadata["b3d_rt_material"] = {
            "base_color": list(color), "roughness": roughness, "metallic": 0.0,
            "transmission": 1.0, "ior": 1.46,
        }
    return mesh


def plate_mesh():
    """Build a solid rounded square with a radiused front and rear edge."""
    radius = PLATE_RADIUS
    half_side = PLATE_SIDE / 2
    bevel = 0.058
    theta = np.linspace(0, np.pi / 2, 9)
    inset = bevel * (1 - np.sin(theta))
    bottom = -PLATE_HEIGHT + bevel * (1 - np.cos(theta))
    profile = [*zip(inset, bottom), *zip(inset[::-1], -PLATE_HEIGHT - bottom[::-1])]
    quadrant = np.linspace(0, np.pi / 2, 24)

    def outline(offset, height):
        corner = half_side - radius
        centers = [(corner, corner), (-corner, corner), (-corner, -corner), (corner, -corner)]
        xy = np.concatenate([
            np.asarray(center) + (radius - offset)
            * np.column_stack((np.cos(quadrant + i * np.pi / 2), np.sin(quadrant + i * np.pi / 2)))
            for i, center in enumerate(centers)
        ])
        return np.column_stack((xy, np.full(len(xy), height)))

    rings = [outline(offset, height) for offset, height in profile]
    width = len(rings[0])
    vertices = np.vstack([*rings, (0, 0, -PLATE_HEIGHT), (0, 0, 0)])
    rim = np.arange(width)
    following = np.roll(rim, -1)
    cap_start = width * (len(rings) - 1)
    back_center, front_center = len(vertices) - 2, len(vertices) - 1
    faces = [
        np.column_stack((np.full(width, back_center), following, rim)),
        np.column_stack((np.full(width, front_center), cap_start + rim, cap_start + following)),
    ]
    for layer in range(len(rings) - 1):
        lower = layer * width
        upper = lower + width
        faces.extend((
            np.column_stack((lower + rim, lower + following, upper + following)),
            np.column_stack((lower + rim, upper + following, upper + rim)),
        ))
    mesh = trimesh.Trimesh(vertices=vertices, faces=np.vstack(faces), process=False)
    return material(mesh, PLATE_COLOR, 0.47)


def build_scene():
    artwork = ElementTree.parse(Path(__file__).with_name("batch3d-windows.svg")).getroot()
    left, top, width, height = (float(value) for value in artwork.get("viewBox").split())
    origin = np.array([left + width / 2, top + height / 2])
    scale = 2.16 / width * np.array([1.0, -1.0])
    paths = {node.get("id"): node.get("d") for node in artwork.findall(SVG_NS + "path")}
    letters = {}
    for key, name, z, half_thickness, rim, color in GLYPHS:
        contours = [(contour - origin) * scale for contour in svg_contours(paths[key])]
        mesh = glass_mesh(contours, z, half_thickness, rim)
        letters[name] = material(mesh, color, 0.075, glass=True)
    return {"Batch3D Liquid Glass": {"浅鼠尾草绿圆角底板": plate_mesh(), "玻璃字形": letters}}


def lighting(positions=None):
    lights = []
    for name, default, color, intensity, width, height, roll in LIGHT_RIG:
        position = default if positions is None else positions[name]
        direction = np.array([0.0, 0.0, 0.04]) - position
        lights.append({
            "type": "area", "name": name, "position": list(position),
            "direction": (direction / np.linalg.norm(direction)).tolist(),
            "color": list(color), "intensity": intensity, "width": width,
            "height": height, "roll": roll,
        })
    return {
        "environment_color": [0.92, 0.96, 1.0], "environment_intensity": 0.43,
        "studio_enabled": False, "preview_enabled": False, "lights": lights,
    }


def show_scene():
    from b3d import app, b3d, ui

    positions = {name: list(position) for name, position, *_ in LIGHT_RIG}
    panel = ui.panel("Liquid Glass 灯光", id="batch3d-liquid-glass")
    controls = []

    def apply_lighting():
        app.command("renderer.lighting", lighting(positions))

    def select_light(name):
        for control, value in zip(controls, positions[name], strict=True):
            control.value = value

    def move_light(axis, value):
        positions[selection.value][axis] = float(value)
        apply_lighting()

    def reset_lights():
        for name, position, *_ in LIGHT_RIG:
            positions[name][:] = position
        select_light(selection.value)
        apply_lighting()

    def set_view(pitch):
        b3d.camera.projection("orthographic")
        b3d.camera.set(center=CAMERA_CENTER, yaw=0, pitch=pitch, distance=CAMERA_DISTANCE)

    selection = panel.select("灯光", list(positions), value=LIGHT_RIG[0][0], on_change=select_light)
    for axis, label, low, high in (
        (0, "X 左右", -4.0, 4.0), (1, "Y 上下", -4.0, 4.0), (2, "Z 离底板", 0.5, 5.0),
    ):
        controls.append(panel.slider(
            label, low, high, step=0.05, value=positions[selection.value][axis],
            on_change=lambda value, axis=axis: move_light(axis, value),
        ))
    panel.button("复位灯光", reset_lights)
    with panel.row():
        ui.button("图标视角", lambda: set_view(ICON_PITCH))
        ui.button("查看间隙", lambda: set_view(58.0))

    b3d.add(build_scene())
    app.command("camera.lens", [60.0, 0.01, 100.0])
    set_view(ICON_PITCH)
    app.command("renderer.settings", {
        "grid": False, "axis": False, "flat_shading": False, "double_sided": False,
        "max_samples": 192, "max_bounces": 10, "denoise": True, "exposure": 0.0,
    })
    apply_lighting()
    app.command("renderer.mode", "rt" if sys.platform == "win32" else "shaded")


if __name__ == "__script__":
    show_scene()
