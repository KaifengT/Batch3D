"""Optional OptiX integration without importing Qt, OpenGL, or CUDA.

Scene snapshots own their CPU buffers. The UI thread calls tick() and present()
with its GL context current; a single worker owns scene uploads and launches.
A completed launch is not overwritten until the UI has presented it.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import importlib
import math
from pathlib import Path
import time
from typing import Any, Mapping

import numpy as np


DEFAULT_SETTINGS = {
    "max_samples": 256, "max_bounces": 8, "denoise": True, "exposure": 0.0,
}
GLASS_MATERIAL = {
    "transmission": 1.0, "ior": 1.5, "roughness": 0.05, "metallic": 0.0,
}
_MATERIAL_RANGES = {
    "transmission": (0.0, 1.0), "ior": (1.0, 3.0),
    "roughness": (0.0, 1.0), "metallic": (0.0, 1.0),
    "emission_strength": (0.0, float(np.finfo(np.float32).max)),
}


def validate_material(value):
    """Validate RT-only overrides; both color fields use sRGB RGB in [0, 1]."""
    if value is None:
        return None
    if not isinstance(value, Mapping):
        raise TypeError("rt_material must be a mapping or None")
    unknown = set(value) - (set(_MATERIAL_RANGES) | {"base_color", "emission_color"})
    if unknown:
        raise ValueError("Unknown rt_material fields: " + ", ".join(sorted(unknown)))
    result = {}
    for key, item in value.items():
        if key in ("base_color", "emission_color"):
            if isinstance(item, (str, bytes)):
                raise TypeError(f"rt_material.{key} must contain three numeric sRGB values")
            color = np.asarray(item, dtype=object)
            if color.ndim != 1 or len(color) != 3:
                raise ValueError(f"rt_material.{key} must contain three sRGB values")
            channels = []
            for channel in color:
                if isinstance(channel, (bool, np.bool_, str, bytes)) or not np.isscalar(channel):
                    raise TypeError(f"rt_material.{key} channels must be numbers")
                number = float(channel)
                if not math.isfinite(number) or not 0.0 <= number <= 1.0:
                    raise ValueError(f"rt_material.{key} channels must be between 0 and 1")
                channels.append(number)
            result[key] = channels
            continue
        if isinstance(item, (bool, np.bool_, str, bytes)) or not np.isscalar(item):
            raise TypeError(f"rt_material.{key} must be a number")
        number = float(item)
        low, high = _MATERIAL_RANGES[key]
        if not math.isfinite(number) or not low <= number <= high:
            raise ValueError(f"rt_material.{key} must be between {low:g} and {high:g}")
        result[key] = number
    return result


def validate_settings(changes, current=None):
    if not isinstance(changes, Mapping):
        raise TypeError("Path tracing settings must be a mapping")
    result = dict(DEFAULT_SETTINGS if current is None else current)
    unknown = set(changes) - set(DEFAULT_SETTINGS)
    if unknown:
        raise ValueError("Unknown path tracing settings: " + ", ".join(sorted(unknown)))
    for key, value in changes.items():
        if key in ("max_samples", "max_bounces"):
            limit = 16384 if key == "max_samples" else 32
            if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
                raise TypeError(f"{key} must be an integer")
            if not 1 <= value <= limit:
                raise ValueError(f"{key} must be between 1 and {limit}")
            result[key] = int(value)
        elif key == "denoise":
            if not isinstance(value, (bool, np.bool_)):
                raise TypeError("denoise must be a boolean")
            result[key] = bool(value)
        else:
            if isinstance(value, (bool, str)) or not np.isscalar(value):
                raise TypeError("exposure must be a finite number")
            number = float(value)
            if not math.isfinite(number) or not -10.0 <= number <= 10.0:
                raise ValueError("exposure must be between -10 and 10 EV")
            result[key] = number
    return result


def _freeze(value):
    """Small-data equality signature, never applied to mesh vertex buffers."""
    if isinstance(value, np.ndarray):
        return value.shape, value.dtype.str, value.tobytes()
    if isinstance(value, Mapping):
        return tuple((str(k), _freeze(v)) for k, v in sorted(value.items()))
    if isinstance(value, (tuple, list)):
        return tuple(_freeze(v) for v in value)
    if isinstance(value, np.generic):
        return value.item()
    return value


def _prop(obj, name, default=None):
    getter = getattr(obj, "getProp", None)
    return getter(name, default) if getter else getattr(obj, name, default)


def _array_identity(value):
    if value is None:
        return None
    return id(value), getattr(value, "shape", None), str(getattr(value, "dtype", ""))


def _owned(value, dtype, shape=None):
    array = np.array(value, dtype=dtype, order="C", copy=True)
    if shape is not None:
        array = array.reshape(shape)
    if not np.all(np.isfinite(array)):
        raise ValueError("Mesh data contains non-finite values")
    array.setflags(write=False)
    return array


def srgb_to_linear(value):
    value = np.clip(np.asarray(value, dtype=np.float32), 0.0, 1.0)
    return np.where(value <= 0.04045, value / 12.92,
                    ((value + 0.055) / 1.055) ** 2.4).astype(np.float32)


def _rgba(value, default=(1, 1, 1, 1)):
    if value is None:
        value = np.asarray(default, dtype=np.float32)
    original = np.asarray(value)
    array = np.asarray(value, dtype=np.float32).reshape(-1)
    if len(array) not in (3, 4) or not np.all(np.isfinite(array)):
        raise ValueError("Material color must contain three or four finite values")
    # Trimesh stores canonical glTF factors as uint8. Keep the factor in its
    # original linear space rather than using the raster display conversion.
    if np.issubdtype(original.dtype, np.integer) or np.max(array) > 1:
        array = array / 255.0
    if len(array) == 3:
        array = np.append(array, 1.0)
    return np.clip(array, 0.0, 1.0).astype(np.float32)


def _texture(image):
    if image is None:
        return None
    if hasattr(image, "convert"):
        data = np.asarray(image.convert("RGBA"), dtype=np.uint8)
    else:
        data = np.asarray(image)
        if data.ndim == 2:
            data = np.repeat(data[..., None], 3, axis=2)
        if data.ndim != 3 or data.shape[-1] not in (1, 2, 3, 4):
            raise ValueError("Texture must be an H x W x 1/2/3/4 image")
        if data.dtype != np.uint8:
            data = np.clip(data * (255 if np.max(data, initial=0) <= 1 else 1),
                           0, 255).astype(np.uint8)
        if data.shape[-1] == 1:
            data = np.repeat(data, 3, axis=2)
        elif data.shape[-1] == 2:
            data = np.concatenate((np.repeat(data[..., :1], 3, axis=2),
                                   data[..., 1:2]), axis=2)
        if data.shape[-1] == 3:
            data = np.concatenate((data, np.full((*data.shape[:2], 1), 255,
                                                  dtype=np.uint8)), axis=2)
    # GLMesh already changes UV.y to match image rows. Do not flip again.
    return _owned(data, np.uint8)


def _material_overrides(mesh):
    values = validate_material(_prop(mesh, "rt_material_source", None)) or {}
    values.update(validate_material(_prop(mesh, "rt_material", None)) or {})
    return values


def material_for_mesh(mesh):
    """Read canonical CPU materials, independently of GL materialParameter."""
    source = getattr(mesh, "material", None)
    is_pbr = source is not None and hasattr(source, "baseColorFactor")
    base = np.ones(4, dtype=np.float32)
    metallic, roughness = 0.0, 0.5
    base_texture = mr_texture = None
    emission_color = np.zeros(3, dtype=np.float32)
    emission_strength = 1.0
    emission_texture = None
    double_sided = False
    alpha_mode = None
    cutoff = 0.5
    if is_pbr:
        base = _rgba(getattr(source, "baseColorFactor", None))
        # glTF emissiveFactor is linear, unlike its sRGB emissiveTexture.
        # Keep strength separate so HDR emission is never clipped as a color.
        factor = getattr(source, "emissiveFactor", None)
        if factor is not None:
            emission_color = np.asarray(factor, dtype=np.float32).reshape(-1)
            if (len(emission_color) != 3 or not np.all(np.isfinite(emission_color))
                    or np.any(emission_color < 0) or np.any(emission_color > 1)):
                raise ValueError("emissiveFactor must contain three linear values between 0 and 1")
            emission_color = emission_color.copy()
        strength = getattr(source, "emissiveStrength", None)
        if strength is not None:
            emission_strength = validate_material({"emission_strength": strength})["emission_strength"]
        double_sided = bool(getattr(source, "doubleSided", False))
        metallic_value = getattr(source, "metallicFactor", None)
        roughness_value = getattr(source, "roughnessFactor", None)
        metallic = float(1.0 if metallic_value is None else metallic_value)
        roughness = float(1.0 if roughness_value is None else roughness_value)
        if getattr(mesh, "texcoord", None) is not None:
            base_texture = _texture(getattr(source, "baseColorTexture", None))
            mr_texture = _texture(getattr(source, "metallicRoughnessTexture", None))
            emission_texture = _texture(getattr(source, "emissiveTexture", None))
        alpha_mode = getattr(source, "alphaMode", None)
        cutoff_value = getattr(source, "alphaCutoff", None)
        cutoff = float(0.5 if cutoff_value is None else cutoff_value)
    elif source is not None:
        base = _rgba(getattr(source, "diffuse", None))
        base[:3] = srgb_to_linear(base[:3])
        if getattr(mesh, "texcoord", None) is not None:
            base_texture = _texture(getattr(source, "image", None))
        glossiness = getattr(source, "glossiness", None)
        if glossiness is not None:
            roughness = float(np.clip(math.sqrt(2.0 / (float(glossiness) + 2.0)),
                                      0.0, 1.0))
    overrides = _material_overrides(mesh)
    color_override = overrides.pop("base_color", None)
    emission_override = overrides.pop("emission_color", None)
    if emission_override is not None:
        emission_color = srgb_to_linear(emission_override)
        emission_texture = None
    if color_override is not None:
        # Replace source RGB, retaining coverage from every original alpha channel.
        base = base.copy()
        base[:3] = srgb_to_linear(color_override)
        if base_texture is not None:
            color_texture = np.array(base_texture, copy=True)
            color_texture[..., :3] = 255
            base_texture = _owned(color_texture, np.uint8)
    result = {
        "base_color": base,
        "metallic": float(np.clip(metallic, 0.0, 1.0)),
        "roughness": float(np.clip(roughness, 0.0, 1.0)),
        "transmission": 0.0,
        "ior": 1.5,
        "cutoff": float(np.clip(cutoff, 0.0, 1.0)),
        "alpha_cutoff": float(np.clip(cutoff, 0.0, 1.0)),
        "base_color_texture": base_texture,
        "metallic_roughness_texture": mr_texture,
        "emission_color": emission_color,
        "emission_strength": emission_strength,
        "emission_texture": emission_texture,
        "double_sided": double_sided,
    }
    result.update(overrides)
    colors = getattr(mesh, "rt_source_color", getattr(mesh, "color", None))
    vertex_transparent = (colors is not None and np.asarray(colors).shape[-1] == 4
                          and np.any(np.asarray(colors)[..., 3] < 1.0))
    image_transparent = (base_texture is not None
                         and np.any(base_texture[..., 3] < 255))
    if alpha_mode is None:
        alpha_mode = "BLEND" if (base[3] < 1.0 or vertex_transparent
                                or image_transparent) else "OPAQUE"
    result["alpha_mode"] = str(alpha_mode).upper()
    if result["alpha_mode"] not in ("OPAQUE", "MASK", "BLEND"):
        raise ValueError("Unsupported alpha mode: " + result["alpha_mode"])
    return result


def _material_signature(mesh):
    material = getattr(mesh, "material", None)
    scalar_names = ("baseColorFactor", "metallicFactor", "roughnessFactor",
                    "alphaMode", "alphaCutoff", "diffuse", "glossiness",
                    "emissiveFactor", "emissiveStrength", "doubleSided")
    texture_names = ("baseColorTexture", "metallicRoughnessTexture", "image",
                     "emissiveTexture")
    return (
        id(material),
        tuple((name, _freeze(getattr(material, name, None))) for name in scalar_names),
        tuple((name, id(getattr(material, name, None))) for name in texture_names),
        _freeze(_prop(mesh, "rt_material_source", None)),
        _freeze(_prop(mesh, "rt_material", None)),
    )


@dataclass(frozen=True)
class SceneSnapshot:
    meshes: list
    revisions: dict
    signature: tuple


class SceneAdapter:
    """Cache mesh buffers; compare only transforms and small material inputs.

    Mesh arrays are immutable by convention. Replacing an array is detected;
    call mesh.markRTGeometryDirty() after editing an existing buffer in place.
    """

    def __init__(self, mesh_type=None):
        self._mesh_type = mesh_type
        self._cache = {}
        self._revisions = {"geometry": 0, "instance": 0, "material": 0}
        self._membership = ()
        self._serial = 0
        self._snapshot = SceneSnapshot([], dict(self._revisions), ())

    def _is_mesh(self, obj):
        if self._mesh_type is None:
            # Lazy import lets CPU tests and raster-only installations use the
            # controller without initializing Qt/OpenGL or its font resources.
            from .GLMesh import Mesh
            self._mesh_type = Mesh
        return isinstance(obj, self._mesh_type)

    def _walk(self, objects):
        values = objects.values() if isinstance(objects, Mapping) else objects
        for obj in values:
            if obj is None or not getattr(obj, "isShow", True):
                continue
            if _prop(obj, "canvas2dAutoHidden", False):
                continue
            children = getattr(obj, "objs", None)
            if children is not None:
                yield from self._walk(children)
            elif self._is_mesh(obj):
                yield obj

    def snapshot(self, objects):
        meshes = []
        changed = set()
        alive = set()
        for mesh in self._walk(objects):
            key = id(mesh)
            alive.add(key)
            revision = tuple(getattr(mesh, "rt_revision", (0, 0, 0)))
            colors = getattr(mesh, "rt_source_color", getattr(mesh, "color", None))
            color_override = "base_color" in _material_overrides(mesh)
            geometry_sig = (revision[0], color_override) + tuple(_array_identity(value) for value in (
                mesh.vertex, mesh.indices, mesh.norm, colors, getattr(mesh, "texcoord", None)))
            transform = np.asarray(mesh.transform, dtype=np.float32)
            instance_sig = (revision[1], _freeze(transform))
            material_sig = (revision[2], _material_signature(mesh))
            cached = self._cache.get(key)
            if cached is None:
                cached = {"object": mesh, "geometry_sig": None, "instance_sig": None,
                          "material_sig": None, "payload": {"id": key,
                              "geometry_revision": 0, "instance_revision": 0,
                              "material_revision": 0}}
            payload = dict(cached["payload"])
            if cached["geometry_sig"] != geometry_sig:
                vertices = _owned(mesh.vertex, np.float32, (-1, 3))
                indices = _owned(mesh.indices, np.int32, (-1, 3))
                if len(indices) and (indices.min() < 0 or indices.max() >= len(vertices)):
                    raise ValueError("Mesh contains an out-of-range triangle index")
                normals = _owned(mesh.norm, np.float32, (-1, 3))
                if len(normals) != len(vertices):
                    raise ValueError("Mesh normal count differs from vertex count")
                vertex_colors = np.ones((len(vertices), 4), dtype=np.float32)
                if colors is not None:
                    raw = np.asarray(colors)
                    values = np.asarray(colors, dtype=np.float32).reshape(-1, raw.shape[-1])
                    if len(values) not in (1, len(vertices)) or values.shape[1] not in (3, 4):
                        raise ValueError("Mesh colors must be per vertex RGB or RGBA")
                    if np.issubdtype(raw.dtype, np.integer) or np.max(values, initial=0) > 1:
                        values = values / 255.0
                    vertex_colors[:, :values.shape[1]] = values
                vertex_colors[:, :3] = (1.0 if color_override
                                         else srgb_to_linear(vertex_colors[:, :3]))
                uv = getattr(mesh, "texcoord", None)
                uv = (np.zeros((len(vertices), 2), dtype=np.float32) if uv is None
                      else _owned(uv, np.float32, (-1, 2)))
                if len(uv) != len(vertices):
                    raise ValueError("Mesh texture-coordinate count differs from vertex count")
                payload.update(vertices=vertices, indices=indices, normals=normals,
                               colors=_owned(vertex_colors, np.float32),
                               uv=_owned(uv, np.float32))
                self._serial += 1
                payload["geometry_revision"] = self._serial
                changed.add("geometry")
            if cached["instance_sig"] != instance_sig:
                if transform.shape != (4, 4):
                    raise ValueError("Mesh transform must be a 4 x 4 matrix")
                # UnionObject.setTransform forwards to children; applying a
                # parent matrix here would incorrectly transform each leaf twice.
                payload["transform"] = _owned(transform, np.float32, (4, 4))
                self._serial += 1
                payload["instance_revision"] = self._serial
                changed.add("instance")
            if cached["material_sig"] != material_sig or cached["geometry_sig"] != geometry_sig:
                payload["material"] = material_for_mesh(mesh)
                self._serial += 1
                payload["material_revision"] = self._serial
                changed.add("material")
            cached.update(geometry_sig=geometry_sig, instance_sig=instance_sig,
                          material_sig=material_sig, payload=payload)
            self._cache[key] = cached
            if len(payload["vertices"]) and len(payload["indices"]):
                meshes.append(payload)
        membership = tuple(item["id"] for item in meshes)
        if membership != self._membership:
            changed.add("instance")
        self._membership = membership
        # Release CPU data for removed/hidden meshes rather than retaining whole
        # previously loaded scenes indefinitely.
        self._cache = {key: value for key, value in self._cache.items() if key in alive}
        for name in changed:
            self._revisions[name] += 1
        signature = tuple(self._revisions[name] for name in ("geometry", "instance", "material"))
        self._snapshot = SceneSnapshot(meshes, dict(self._revisions), signature)
        return self._snapshot

    def is_overlay_occluder(self, mesh):
        if not self._is_mesh(mesh):
            return False
        cached = self._cache.get(id(mesh))
        material = cached["payload"]["material"] if cached else material_for_mesh(mesh)
        return material["transmission"] <= 0.0 and material["alpha_mode"] in ("OPAQUE", "MASK")

    def material_for(self, mesh):
        cached = self._cache.get(id(mesh))
        return cached["payload"]["material"] if cached else material_for_mesh(mesh)


    material = material_for


class PathTraceController:
    """Asynchronous progressive renderer. Public calls belong to the UI thread."""

    def __init__(self, renderer_factory=None, clock=None, executor=None, stable_delay=0.2):
        self._factory = renderer_factory
        self._clock = clock or time.monotonic
        self._executor = executor
        self._own_executor = executor is None
        self._delay = float(stable_delay)
        self._settings = dict(DEFAULT_SETTINGS)
        self._requested = "raster"
        self._effective = "raster"
        self._state = "raster"
        self._reason = ""
        self._capabilities = {}
        self._native = None
        self._future = None
        self._future_token = None
        self._pending = None
        self._token = 0
        self._scene_signature = None
        self._camera_signature = None
        self._scene = None
        self._camera = None
        self._last_change = self._clock()
        self._reset = True
        self._samples = 0
        self._has_frame = False
        self._present_dirty = False
        self._closed = False
        self._failed = False
        self._uploaded_signature = None

    @property
    def settings(self):
        return dict(self._settings)

    @property
    def has_frame(self):
        return self._has_frame and self._effective == "pathtrace" and not self._failed

    @property
    def frame_ready(self):
        return (not self._closed and not self._failed and self._future is None
                and (self._pending is not None or self._present_dirty))

    @property
    def pending(self):
        return self.frame_ready

    @property
    def needs_update(self):
        if self._closed:
            return False
        if self._requested == "raster" or self._failed:
            return self._native is not None or self._future is not None
        return (not self._failed
                and (self._native is None or self._future is not None or self._pending is not None
                     or self._present_dirty or self._samples < self._settings["max_samples"]))

    def status(self):
        return {
            "requested_engine": self._requested, "effective_engine": self._effective,
            "engine": self._effective, "state": self._state, "samples": self._samples,
            "max_samples": self._settings["max_samples"], "reason": self._reason,
            "capabilities": dict(self._capabilities),
        }

    def _invalidate(self, now=None):
        self._token += 1
        self._last_change = self._clock() if now is None else now
        self._reset = True
        self._samples = 0
        self._has_frame = False
        self._pending = None
        self._present_dirty = False
        if self._native is not None and self._future is not None:
            self._native.cancel()
        if self._requested == "pathtrace" and not self._failed:
            self._state = "preview"

    def set_engine(self, engine):
        if engine not in ("raster", "pathtrace"):
            raise ValueError("Render engine must be 'raster' or 'pathtrace'")
        if self._closed:
            raise RuntimeError("Path trace controller is closed")
        if engine == self._requested and not self._failed:
            return
        self._requested = engine
        retry = self._failed
        self._failed = False
        self._reason = ""
        self._invalidate()
        self._effective = "raster" if engine == "raster" else "pathtrace"
        self._state = "raster" if engine == "raster" else "initializing"
        if retry:
            # Retire a failed context when tick next runs with GL current.
            self._effective = "raster"
            self._retire_on_tick = True

    def set_settings(self, settings=None, **kwargs):
        values = {} if settings is None else dict(settings)
        values.update(kwargs)
        updated = validate_settings(values, self._settings)
        bounce_changed = updated["max_bounces"] != self._settings["max_bounces"]
        denoise_changed = updated["denoise"] != self._settings["denoise"]
        self._settings = updated
        if bounce_changed:
            self._invalidate()
        elif denoise_changed and (self._has_frame or self._samples):
            self._present_dirty = True
        if self._has_frame:
            self._state = ("converged" if self._samples >= updated["max_samples"]
                           else "rendering")
        return self.settings

    def fail(self, reason):
        self._failed = True
        self._effective = "raster"
        self._state = "error"
        self._reason = str(reason)
        self._token += 1
        self._has_frame = False
        self._pending = None
        self._samples = 0
        if self._native is not None:
            try:
                self._native.cancel()
            except Exception:
                pass

    def _initialize(self):
        if getattr(self, "_retire_on_tick", False):
            self._retire()
            self._retire_on_tick = False
        if self._native is not None:
            return
        factory = self._factory
        if factory is None:
            try:
                module = importlib.import_module("glw._optix")
            except ImportError as exc:
                raise RuntimeError(
                    "OptiX extension is unavailable; build the optional RTX renderer "
                    "(see docs/raytracing.md). " + str(exc)) from exc
            self._capabilities = dict(module.probe())
            if self._capabilities.get("supported") is False or self._capabilities.get("available") is False:
                raise RuntimeError(self._capabilities.get("reason", "Hardware ray tracing is unavailable"))
            factory = module.Renderer
        ptx = Path(__file__).resolve().parent / "optix" / "pathtracer.ptx"
        self._native = factory(str(ptx))
        if self._executor is None:
            self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="Batch3D-OptiX")
        self._effective = "pathtrace"

    def _harvest(self):
        if self._future is None or not self._future.done():
            return
        future, token = self._future, self._future_token
        self._future = None
        self._future_token = None
        result = future.result()
        if token == self._token and not result.get("cancelled", False):
            self._pending = result
            self._samples = int(result["samples"])
            self._state = "rendering"
            self._reset = False

    def tick(self, scene, camera, now=None):
        """Poll, invalidate changed inputs, and submit at most one 1-spp launch.

        Call present() after tick() in the same GL paint. A pending output blocks
        another launch, so the worker can never mutate buffers during present.
        """
        if self._closed or self._failed or self._requested != "pathtrace":
            return False
        now = self._clock() if now is None else float(now)
        try:
            self._initialize()
            camera_signature = _freeze(camera)
            if scene.signature != self._scene_signature or camera_signature != self._camera_signature:
                self._scene_signature = scene.signature
                self._camera_signature = camera_signature
                self._scene = scene
                self._camera = {
                    key: np.array(value, copy=True) if isinstance(value, np.ndarray) else value
                    for key, value in camera.items()
                }
                self._invalidate(now)
            self._harvest()
            if self._future is not None or self._pending is not None:
                return self.has_frame
            if now - self._last_change < self._delay:
                self._state = "preview"
                return False
            if self._present_dirty:
                return self.has_frame
            if self._samples >= self._settings["max_samples"]:
                self._state = "converged"
                return self.has_frame
            settings = self.settings
            for name in ("lights", "environment_color", "flat_shading"):
                if name in self._camera:
                    settings[name] = self._camera[name]
            token = self._token
            scene_to_upload = self._scene if self._uploaded_signature != self._scene.signature else None
            self._future_token = token
            self._future = self._executor.submit(
                self._render_one, scene_to_upload, self._camera, settings, self._reset)
            # Work is serial and this signature describes queued uploads too.
            self._uploaded_signature = self._scene.signature
            self._state = "rendering"
            return self.has_frame
        except Exception as exc:
            self.fail(exc)
            return False

    def _render_one(self, scene, camera, settings, reset):
        if scene is not None:
            self._native.sync_scene(scene.meshes, scene.revisions)
        return self._native.render(camera, settings, bool(reset))

    def present(self, pbo, width, height):
        """Copy current linear HDR to an OpenGL PBO, never concurrently with a launch."""
        if self._closed or self._failed or self._native is None or self._future is not None:
            return False
        if self._pending is None and not self._present_dirty:
            return False
        if self._camera is None or (int(width), int(height)) != (
                int(self._camera["width"]), int(self._camera["height"])):
            return False
        try:
            self._native.present(int(pbo), int(width), int(height), self._settings["denoise"])
            self._pending = None
            self._present_dirty = False
            self._has_frame = True
            self._state = ("converged" if self._samples >= self._settings["max_samples"]
                           else "rendering")
            return True
        except Exception as exc:
            self.fail(exc)
            return False

    def unregister_output(self):
        """Call with GL current before deleting/reallocating the output PBO."""
        if self._native is None:
            return
        if self._future is not None:
            self._native.cancel()
            try:
                self._future.result()
            except Exception:
                pass
            self._future = None
            self._future_token = None
            self._invalidate()
        # Registration belongs to presentation, not path accumulation. In
        # particular, allocating the first PBO must retain the completed frame.
        self._native.unregister_output()

    def release_inactive(self):
        """Poll raster/error shutdown with GL current, without waiting for work.

        Returns False while a cancelled launch is in flight. The UI keeps its
        normal raster preview and polls again on the next timer tick. Error
        status and the requested engine are preserved until an explicit retry.
        """
        if self._requested != "raster" and not self._failed:
            return False
        if self._native is None:
            return True
        if self._future is not None and not self._future.done():
            self._native.cancel()
            return False
        self._retire()
        self._pending = None
        self._present_dirty = False
        self._has_frame = False
        self._samples = 0
        self._reset = True
        # A new SceneAdapter may restart its counters. Discard these signatures
        # so a later enable cannot accidentally reuse the previous CPU scene.
        self._scene_signature = None
        self._camera_signature = None
        self._scene = None
        self._camera = None
        return True

    def _retire(self):
        if self._native is None:
            return
        self._native.cancel()
        if self._future is not None:
            try:
                self._future.result()
            except Exception:
                pass
            self._future = None
            self._future_token = None
        try:
            self._native.unregister_output()
        finally:
            try:
                self._native.close()
            finally:
                self._native = None
                self._uploaded_signature = None

    def close(self):
        """Stop launches, drain work, then release shared and device resources."""
        if self._closed:
            return
        try:
            self._retire()
        finally:
            if self._own_executor and self._executor is not None:
                self._executor.shutdown(wait=True, cancel_futures=True)
            self._closed = True
            self._has_frame = False
            self._state = "closed"
            self._effective = "raster"
