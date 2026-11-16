"""Scene-aware lighting configuration for the optional path tracer.

Colors in user configuration are sRGB. Resolved colors are linear RGB; light
positions and sizes use scene units. Point/spot intensity follows I / distance²;
rectangular area-light intensity is emitted radiance.
This module does not depend on Qt, OpenGL, or the native renderer.
"""
from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
import math
import numbers
import weakref

import numpy as np

from .raytracing import srgb_to_linear


DEFAULT_LIGHT_COLOR = (1.0, 247 / 255, 230 / 255)  # sRGB #FFF7E6

DEFAULT_LIGHTING = {
    "environment_enabled": True,
    "environment_color": list(DEFAULT_LIGHT_COLOR),
    "environment_intensity": 0.55,
    "studio_enabled": True,
    "preview_enabled": False,
    "lights": [],
}
_CONFIG_FIELDS = frozenset(DEFAULT_LIGHTING) | {"point_lights"}
_LIGHT_FIELDS = frozenset(("name", "type", "position", "color", "intensity", "radius", "enabled",
                           "direction", "inner_angle", "outer_angle", "width", "height", "roll",
                           "two_sided"))

# Offsets/radii are fractions of the world-space bounding-sphere radius.
# Intensity is multiplied by radius², preserving illumination when a model is
# uniformly rescaled. Batch3D scenes use +Z as the vertical axis.
_STUDIO_LIGHTS = (
    {"position": (-2.5, -3.5, 4.0), "color": DEFAULT_LIGHT_COLOR,
     "intensity": 28.0, "radius": 0.8},
    {"position": (3.0, -1.5, 2.0), "color": DEFAULT_LIGHT_COLOR,
     "intensity": 12.0, "radius": 1.25},
    {"position": (0.5, 3.0, 3.5), "color": DEFAULT_LIGHT_COLOR,
     "intensity": 22.0, "radius": 0.65},
)


def _mapping(value, name, fields):
    if not isinstance(value, Mapping):
        raise TypeError(f"{name} must be a mapping")
    unknown = set(value) - fields
    if unknown:
        raise ValueError(f"Unknown {name} fields: " + ", ".join(sorted(map(str, unknown))))


def _number(value, name, minimum=None, maximum=None):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Real):
        raise TypeError(f"{name} must be a finite number")
    try:
        result = float(value)
    except (ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be finite") from exc
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    if minimum is not None and result < minimum:
        raise ValueError(f"{name} must be at least {minimum:g}")
    if maximum is not None and result > maximum:
        raise ValueError(f"{name} must be at most {maximum:g}")
    return result


def _boolean(value, name):
    if not isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{name} must be a boolean")
    return bool(value)


def _vector(value, name, color=False):
    if not isinstance(value, (list, tuple, np.ndarray)):
        raise TypeError(f"{name} must contain three numbers")
    array = np.asarray(value, dtype=object)
    if array.shape != (3,):
        raise ValueError(f"{name} must contain exactly three numbers")
    return [_number(item, f"{name}[{index}]", 0.0 if color else None, 1.0 if color else None)
            for index, item in enumerate(array)]


def _direction(value, name):
    direction = np.asarray(_vector(value, name), dtype=np.float64)
    scale = float(np.max(np.abs(direction)))
    if scale == 0:
        raise ValueError(f"{name} must be nonzero")
    scaled = direction / scale
    length = float(np.linalg.norm(scaled))
    # Keep normalized configurations exactly stable across validation, save/load,
    # and draft previews; tiny roundoff must not change the sampling signature.
    if math.isclose(scale * length, 1.0, rel_tol=1e-12):
        return direction.tolist()
    direction = scaled / length
    return direction.tolist()


def light_frame(direction, roll=0.0):
    """Return a right-handed unit frame shared by rectangular lights and previews."""
    normal = np.asarray(_direction(direction, "direction"), dtype=np.float64)
    reference = np.array([0., 0., 1.]) if abs(normal[2]) < 0.999 else np.array([0., 1., 0.])
    u = np.cross(reference, normal)
    u /= np.linalg.norm(u)
    v = np.cross(normal, u)
    angle = math.radians(_number(roll, "roll"))
    return (math.cos(angle) * u + math.sin(angle) * v,
            -math.sin(angle) * u + math.cos(angle) * v)


def _canonical_config(value):
    _mapping(value, "lighting", _CONFIG_FIELDS)
    value = deepcopy(dict(value))
    if "point_lights" in value:
        legacy = value.pop("point_lights")
        if "lights" in value:
            raise ValueError("Use either lights or point_lights, not both")
        value["lights"] = legacy
    return value


def validate_lighting(changes, current=None):
    """Merge a partial update and return a fully normalized independent config.

    Passing lights replaces the list. Legacy point_lights input is accepted.
    Unspecified types default to point so existing settings keep their meaning.
    """
    merged = deepcopy(DEFAULT_LIGHTING)
    if current is not None:
        merged.update(_canonical_config(current))
    merged.update(_canonical_config(changes))
    environment_enabled = _boolean(merged["environment_enabled"], "environment_enabled")
    environment_color = _vector(merged["environment_color"], "environment_color", color=True)
    environment_intensity = _number(merged["environment_intensity"],
                                    "environment_intensity", minimum=0)
    studio_enabled = _boolean(merged["studio_enabled"], "studio_enabled")
    preview_enabled = _boolean(merged["preview_enabled"], "preview_enabled")
    input_lights = merged["lights"]
    if not isinstance(input_lights, (list, tuple)):
        raise TypeError("lights must be a list of light mappings")
    lights = []
    for index, source in enumerate(input_lights):
        name = f"lights[{index}]"
        _mapping(source, name, _LIGHT_FIELDS)
        if "position" not in source:
            raise ValueError(f"{name}.position is required")
        label = source.get("name", f"Light {index + 1}")
        if not isinstance(label, str):
            raise TypeError(f"{name}.name must be a string")
        kind = source.get("type", "point")
        if kind not in ("point", "spot", "area"):
            raise ValueError(f"{name}.type must be point, spot, or area")
        light = {
            "name": label,
            "type": kind,
            "position": _vector(source["position"], f"{name}.position"),
            "color": _vector(source.get("color", DEFAULT_LIGHT_COLOR), f"{name}.color", color=True),
            "intensity": _number(source.get("intensity", 1), f"{name}.intensity", minimum=0),
            "enabled": _boolean(source.get("enabled", True), f"{name}.enabled"),
        }
        if kind == "point":
            light["radius"] = _number(source.get("radius", 0), f"{name}.radius", minimum=0)
        else:
            light["direction"] = _direction(source.get("direction", [0, 0, -1]), f"{name}.direction")
        if kind == "spot":
            inner = _number(source.get("inner_angle", 20), f"{name}.inner_angle", minimum=0)
            outer = _number(source.get("outer_angle", 30), f"{name}.outer_angle", minimum=0)
            if not 0 < outer < 90 or inner > outer:
                raise ValueError(f"{name} requires 0 <= inner_angle <= outer_angle < 90 and outer_angle > 0")
            light.update(inner_angle=inner, outer_angle=outer)
        elif kind == "area":
            for dimension in ("width", "height"):
                size = _number(source.get(dimension, 1), f"{name}.{dimension}", minimum=0)
                if size == 0:
                    raise ValueError(f"{name}.{dimension} must be positive")
                light[dimension] = size
            light["roll"] = _number(source.get("roll", 0), f"{name}.roll")
            light["two_sided"] = _boolean(source.get("two_sided", False), f"{name}.two_sided")
        lights.append(light)
    return {
        "environment_enabled": environment_enabled,
        "environment_color": environment_color,
        "environment_intensity": environment_intensity,
        "studio_enabled": studio_enabled,
        "preview_enabled": preview_enabled,
        "lights": lights,
    }


class LightingResolver:
    """Resolve linear lights and cache geometry bounds between paint events.

    The cache keeps bounds and weak references to NumPy vertex arrays, without
    retaining large snapshots after rendering ends. As with SceneAdapter, edits
    in place require a geometry revision change. Small transforms are included
    directly in the world signature.
    """

    def __init__(self):
        self._local_bounds = {}
        self._world_signature = None
        self._bounds_generation = 0
        self._bounds = None

    @staticmethod
    def _source_ref(source):
        try:
            return weakref.ref(source)
        except TypeError:
            # Array-like lists are accepted too; normal snapshots use ndarrays.
            return lambda: source

    @staticmethod
    def _scan_bounds(vertices):
        array = np.asarray(vertices)
        if array.ndim != 2 or array.shape[1] != 3:
            raise ValueError("Scene vertices must have shape (N, 3)")
        if not len(array):
            return None
        try:
            lower = np.asarray(np.min(array, axis=0), dtype=np.float64)
            upper = np.asarray(np.max(array, axis=0), dtype=np.float64)
        except (TypeError, ValueError) as exc:
            raise ValueError("Scene vertices must contain finite numbers") from exc
        if not np.isfinite(lower).all() or not np.isfinite(upper).all():
            raise ValueError("Scene vertices must contain finite numbers")
        return lower, upper

    @staticmethod
    def _transform_bounds(local_bounds, transform):
        lower, upper = local_bounds
        corners = np.array([[x, y, z] for x in (lower[0], upper[0])
                            for y in (lower[1], upper[1])
                            for z in (lower[2], upper[2])], dtype=np.float64)
        # Mesh snapshots contain final leaf transforms. Union transforms have
        # already been forwarded to leaves, and must not be applied a second time.
        with np.errstate(over="raise", invalid="raise"):
            try:
                corners = corners @ transform[:3, :3].T + transform[:3, 3]
            except FloatingPointError as exc:
                raise ValueError("Transformed scene bounds must be finite") from exc
        if not np.isfinite(corners).all():
            raise ValueError("Transformed scene bounds must be finite")
        return corners.min(axis=0), corners.max(axis=0)

    def _resolve_bounds(self, scene):
        meshes = scene.meshes
        world_signature = []
        instances = []
        alive = set()
        for mesh in meshes:
            key = mesh["id"]
            alive.add(key)
            source = mesh["vertices"]
            array = np.asarray(source)
            geometry_signature = (mesh.get("geometry_revision", 0), array.shape, array.dtype.str)
            cached = self._local_bounds.get(key)
            if (cached is None or cached["source"]() is not source
                    or cached["signature"] != geometry_signature):
                self._bounds_generation += 1
                cached = {
                    "generation": self._bounds_generation,
                    "source": self._source_ref(source),
                    "signature": geometry_signature,
                    "bounds": self._scan_bounds(source),
                }
                self._local_bounds[key] = cached
            transform = np.asarray(mesh["transform"], dtype=np.float64)
            if transform.shape != (4, 4) or not np.isfinite(transform).all():
                raise ValueError("Scene transforms must be finite 4 x 4 matrices")
            world_signature.append((key, geometry_signature, cached["generation"],
                                    mesh.get("instance_revision", 0), transform.tobytes()))
            if cached["bounds"] is not None:
                instances.append((cached["bounds"], transform))
        self._local_bounds = {key: value for key, value in self._local_bounds.items() if key in alive}
        world_signature = tuple(world_signature)
        if world_signature == self._world_signature and self._bounds is not None:
            return self._bounds
        if instances:
            world = [self._transform_bounds(bounds, transform) for bounds, transform in instances]
            lower = np.minimum.reduce([pair[0] for pair in world])
            upper = np.maximum.reduce([pair[1] for pair in world])
            center = lower * 0.5 + upper * 0.5
            radius = max(1e-3, math.hypot(*(upper * 0.5 - lower * 0.5)))
            if not math.isfinite(radius) or not np.isfinite(center).all():
                raise ValueError("Scene bounds must be finite")
            bounds = {"min": lower.tolist(), "max": upper.tolist(),
                      "center": center.tolist(), "radius": radius, "empty": False}
        else:
            bounds = {"min": [0.0, 0.0, 0.0], "max": [0.0, 0.0, 0.0],
                      "center": [0.0, 0.0, 0.0], "radius": 1.0, "empty": True}
        self._world_signature = world_signature
        self._bounds = bounds
        return bounds

    @property
    def bounds(self):
        """Last resolved world bounds, copied so callers cannot mutate the cache."""
        return deepcopy(self._bounds)

    @staticmethod
    def _native_light(position, color, intensity, radius):
        return {"type": "point", "position": [float(item) for item in position],
                "color": srgb_to_linear(color).astype(float).tolist(),
                "intensity": float(intensity), "radius": float(radius)}

    def resolve(self, config, scene):
        """Return native lights, linear environment, and scene-aware studio bounds."""
        config = validate_lighting(config)
        bounds = self._resolve_bounds(scene)
        center = np.asarray(bounds["center"], dtype=np.float64)
        radius = bounds["radius"]
        studio_lights = []
        if config["studio_enabled"]:
            for preset in _STUDIO_LIGHTS:
                studio_lights.append(self._native_light(
                    center + np.asarray(preset["position"], dtype=np.float64) * radius,
                    preset["color"], preset["intensity"] * radius * radius,
                    preset["radius"] * radius))
        lights = deepcopy(studio_lights)
        for source in config["lights"]:
            if not source["enabled"]:
                continue
            light = {key: deepcopy(value) for key, value in source.items()
                     if key not in ("name", "enabled", "roll")}
            light["color"] = srgb_to_linear(source["color"]).astype(float).tolist()
            if source["type"] == "area":
                u, v = light_frame(source["direction"], source["roll"])
                light.update(axis_u=u.tolist(), axis_v=v.tolist())
            lights.append(light)
        environment = (srgb_to_linear(config["environment_color"]).astype(np.float64)
                       * config["environment_intensity"] if config["environment_enabled"]
                       else np.zeros(3, dtype=np.float64))
        return {"environment_color": environment.tolist(), "lights": lights,
                "studio_lights": studio_lights, "bounds": deepcopy(bounds)}
