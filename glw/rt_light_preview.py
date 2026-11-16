"""Small wireframe light guides, independent of Qt, OpenGL and renderer state."""
from collections.abc import Mapping
import math

import numpy as np


_CIRCLE_SEGMENTS = 24
_ANGLES = np.arange(_CIRCLE_SEGMENTS, dtype=np.float64) * (2.0 * math.pi / _CIRCLE_SEGMENTS)
_AXES = np.eye(3, dtype=np.float64)
_FLOAT32_MAX = np.finfo(np.float32).max


def _vector(value):
    vector = np.asarray(value, dtype=np.float64)
    if vector.shape != (3,) or not np.isfinite(vector).all():
        raise ValueError("Expected three finite coordinates")
    return vector


def _unit(value):
    vector = _vector(value)
    length = math.hypot(*vector)
    if not math.isfinite(length) or length <= 0:
        raise ValueError("A direction must have nonzero length")
    return vector / length


def _positive(value):
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise ValueError("Expected a positive finite size")
    return number


def _preview_color(value):
    linear = np.clip(_vector(value), 0.0, 1.0)
    srgb = np.where(linear <= 0.0031308, 12.92 * linear,
                    1.055 * np.power(linear, 1.0 / 2.4) - 0.055)
    # The guide identifies a source even when its illumination is very dim.
    peak = float(srgb.max())
    if 0 < peak < 0.4:
        srgb *= 0.4 / peak
    return srgb


def _basis(direction):
    reference = _AXES[int(np.argmin(np.abs(direction)))]
    u = _unit(np.cross(direction, reference))
    return u, np.cross(direction, u)


def _circle(center, u, v, radius):
    points = center + radius * (np.cos(_ANGLES)[:, None] * u + np.sin(_ANGLES)[:, None] * v)
    return np.stack((points, np.roll(points, -1, axis=0)), axis=1)


def _cross(center, size):
    offsets = _AXES * size
    return np.stack((center - offsets, center + offsets), axis=1)


def _arrow(center, direction, side, length):
    tip = center + direction * length
    back = tip - direction * length * 0.3
    wing = side * length * 0.18
    return np.asarray(((center, tip), (tip, back + wing), (tip, back - wing)))


def build_light_preview(lights, scene_radius=1.0):
    """Return line endpoints and RGBA colors for resolved native light dictionaries.

    Arrays have shapes (N, 2, 3) and (N, 2, 4), respectively, and dtype float32.
    Geometry is in world coordinates, with no scene or input mutation.
    Point radii are capped at a quarter of the scene radius for legibility.
    Spot guides preserve the exact half-angle while fitting a scene-sized
    envelope; their length is illustrative, not a physical falloff distance.
    Area rectangles retain their actual width, height and supplied world axes.
    Invalid individual lights are ignored so one bad guide cannot break drawing.
    """
    try:
        scene_radius = min(_positive(scene_radius), _FLOAT32_MAX / 16.0)
    except (TypeError, ValueError, OverflowError):
        scene_radius = 1.0
    glyph_size = scene_radius * 0.025
    vertices, colors = [], []
    for light in (() if lights is None else lights):
        if not isinstance(light, Mapping):
            continue
        try:
            position = _vector(light["position"])
            rgb = _preview_color(light.get("color", (1.0, 1.0, 1.0)))
            kind = light.get("type", "point")
            parts, opacity = [], []

            def add(lines, alpha=1.0):
                parts.append(lines)
                opacity.extend([alpha] * len(lines))

            with np.errstate(over="ignore", invalid="ignore"):
                if kind == "point":
                    radius = float(light.get("radius", 0.0))
                    if not math.isfinite(radius) or radius < 0:
                        continue
                    radius = min(radius, scene_radius * 0.25) if radius > 0 else glyph_size
                    add(_cross(position, glyph_size))
                    for u, v in ((_AXES[0], _AXES[1]), (_AXES[0], _AXES[2]), (_AXES[1], _AXES[2])):
                        add(_circle(position, u, v, radius))
                elif kind == "spot":
                    direction = _unit(light["direction"])
                    outer = float(light["outer_angle"])
                    inner = float(light.get("inner_angle", 0.0))
                    if not (math.isfinite(outer) and math.isfinite(inner) and 0 < outer < 90
                            and 0 <= inner <= outer):
                        continue
                    u, v = _basis(direction)
                    slope = math.tan(math.radians(outer))
                    depth = scene_radius * 0.35 / max(1.0, slope)
                    base = position + direction * depth
                    radius = depth * slope
                    add(_cross(position, glyph_size))
                    add(_circle(base, u, v, radius))
                    tips = base + radius * np.asarray((u, v, -u, -v))
                    add(np.stack((np.repeat(position[None], 4, axis=0), tips), axis=1))
                    if 0 < inner < outer:
                        inner_radius = depth * math.tan(math.radians(inner))
                        add(_circle(base, u, v, inner_radius)[::2], alpha=0.35)
                elif kind == "area":
                    direction = _unit(light["direction"])
                    u, v = _unit(light["axis_u"]), _unit(light["axis_v"])
                    if max(abs(np.dot(u, v)), abs(np.dot(u, direction)),
                           abs(np.dot(v, direction))) > 1e-4:
                        continue
                    width, height = _positive(light["width"]), _positive(light["height"])
                    corners = position + np.asarray((-u * width / 2 - v * height / 2,
                                                      u * width / 2 - v * height / 2,
                                                      u * width / 2 + v * height / 2,
                                                      -u * width / 2 + v * height / 2))
                    add(np.stack((corners, np.roll(corners, -1, axis=0)), axis=1))
                    length = scene_radius * 0.12
                    add(_arrow(position, direction, u, length))
                    if light.get("two_sided", False):
                        add(_arrow(position, -direction, u, length))
                else:
                    continue
            points = np.concatenate(parts, axis=0)
            if not np.isfinite(points).all() or np.any(np.abs(points) > _FLOAT32_MAX):
                continue
            rgba = np.empty((len(points), 2, 4), dtype=np.float32)
            rgba[:, :, :3] = rgb
            rgba[:, :, 3] = np.asarray(opacity, dtype=np.float32)[:, None]
            vertices.append(points.astype(np.float32))
            colors.append(rgba)
        except (KeyError, TypeError, ValueError, OverflowError):
            continue
    if not vertices:
        return np.empty((0, 2, 3), dtype=np.float32), np.empty((0, 2, 4), dtype=np.float32)
    return np.concatenate(vertices), np.concatenate(colors)
