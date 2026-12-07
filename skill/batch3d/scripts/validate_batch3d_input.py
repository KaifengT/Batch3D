#!/usr/bin/env python
"""Validate trusted Batch3D pickle and NumPy workspaces for the desktop viewer."""

from __future__ import annotations

import argparse
import pickle
import sys
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

try:
    import trimesh  # type: ignore
except Exception:
    trimesh = None  # type: ignore


PICKLE_EXTENSIONS = {".pkl", ".pickle", ".cug"}
SUPPORTED_EXTENSIONS = PICKLE_EXTENSIONS | {".npz", ".npy"}
ARRAY_TAIL_DIMS = (3, 6, 7)
MESH_VERTEX_DIMS = (3, 6, 7, 9, 10)


def install_numpy_pickle_aliases() -> None:
    """Allow NumPy 2 pickles to load in NumPy 1.x environments when possible."""
    if np.__version__.split(".", 1)[0] != "1":
        return
    try:
        import numpy.core as numpy_core
    except Exception:
        return

    sys.modules.setdefault("numpy._core", numpy_core)
    for name in ("multiarray", "numeric", "fromnumeric", "umath", "_multiarray_umath"):
        try:
            module = __import__(f"numpy.core.{name}", fromlist=[name])
        except Exception:
            continue
        sys.modules.setdefault(f"numpy._core.{name}", module)


@dataclass
class Issue:
    level: str
    key: str | None
    reason: str


@dataclass
class ValidationResult:
    errors: list[Issue]
    warnings: list[Issue]
    checked_keys: int = 0
    ignored_keys: int = 0

    def add_error(self, key: str | None, reason: str) -> None:
        self.errors.append(Issue("ERROR", key, reason))

    def add_warning(self, key: str | None, reason: str) -> None:
        self.warnings.append(Issue("WARNING", key, reason))


def unwrap_numpy_dict(value: Any, seen: dict[int, dict]) -> Any:
    """Restore dictionaries wrapped by np.save/np.savez as scalar arrays."""
    if isinstance(value, np.ndarray) and value.shape == () and value.dtype == object:
        item = value.item()
        if isinstance(item, dict):
            value = item
    if isinstance(value, dict):
        if id(value) not in seen:
            seen[id(value)] = {}
            seen[id(value)].update((key, unwrap_numpy_dict(child, seen)) for key, child in value.items())
        return seen[id(value)]
    return value


def load_batch3d_file(path: Path) -> dict[Any, Any]:
    ext = path.suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"this workspace validator accepts {', '.join(sorted(SUPPORTED_EXTENSIONS))}"
        )

    if ext in PICKLE_EXTENSIONS:
        install_numpy_pickle_aliases()
        with path.open("rb") as f:
            obj = pickle.load(f)
    else:
        obj = np.load(path, allow_pickle=True)
        if isinstance(obj, np.lib.npyio.NpzFile):
            archive = obj
            try:
                obj = {key: unwrap_numpy_dict(archive[key], {}) for key in archive.files}
            finally:
                # Keep the archive reference while constructing the scene.
                archive.close()
        else:
            obj = unwrap_numpy_dict(obj, {})
            if isinstance(obj, np.ndarray):
                obj = {"numpy file": obj}

    if not isinstance(obj, dict):
        raise ValueError(f"top-level object must be a dict, got {type(obj).__name__}")
    return obj


def is_trimesh_value(value: Any) -> bool:
    if trimesh is None:
        return False

    classes: list[type] = []
    parent = getattr(trimesh, "parent", None)
    geometry3d = getattr(parent, "Geometry3D", None)
    for cls in (
        geometry3d,
        getattr(trimesh, "Scene", None),
        getattr(trimesh, "Trimesh", None),
        getattr(trimesh, "PointCloud", None),
    ):
        if isinstance(cls, type):
            classes.append(cls)
    return bool(classes) and isinstance(value, tuple(classes))


def float32_geometry(
    key: str,
    arr: np.ndarray,
    result: ValidationResult,
    context: str = "ndarray",
) -> np.ndarray | None:
    try:
        with np.errstate(over="ignore", invalid="ignore"):
            values = arr.astype(np.float32, copy=False)
    except (TypeError, ValueError, OverflowError):
        result.add_error(key, f"{context} dtype {arr.dtype} cannot be converted to float32 geometry data")
        return None
    if arr.dtype.kind not in "biuf":
        result.add_warning(
            key,
            f"{context} dtype {arr.dtype} is cast to float32 for display",
        )
    return values


def validate_array_key_suffixes(
    key: str, result: ValidationResult, *, name: str | None = None
) -> None:
    name = key if name is None else name
    if "#" in name:
        hex_part = name.partition("#")[2].partition("_")[0]
        if len(hex_part) in (6, 8):
            try:
                int(hex_part, 16)
            except ValueError:
                result.add_error(
                    key,
                    f"color suffix '#{hex_part}' is not valid hexadecimal; Batch3D will fail while decoding it",
                )
        else:
            result.add_warning(
                key,
                f"color suffix '#{hex_part}' is ignored because it is not #RRGGBB or #RRGGBBAA",
            )

    if "&" in name:
        size_part = name.partition("&")[2]
        try:
            size = float(size_part)
        except ValueError:
            size = 0
        if not np.isfinite(size) or size <= 0:
            result.add_warning(key, f"size suffix '&{size_part}' must be positive and finite; using the default size")


def validate_array(
    key: str, value: Any, result: ValidationResult, *, name: str | None = None
) -> None:
    arr = np.asarray(value)
    shape = arr.shape

    name = key if name is None else name

    is_line_shape = len(shape) >= 2 and shape[-2] == 2 and shape[-1] in ARRAY_TAIL_DIMS
    is_bbox_shape = len(shape) >= 2 and shape[-2] == 8 and shape[-1] in ARRAY_TAIL_DIMS
    is_axis_shape = len(shape) >= 2 and shape[-2] == 4 and shape[-1] == 4
    is_point_shape = len(shape) >= 2 and shape[-1] in ARRAY_TAIL_DIMS

    has_line = "line" in name
    has_bbox = "bbox" in name
    has_line_casefold = "line" in name.lower()
    has_bbox_casefold = "bbox" in name.lower()

    if not is_point_shape and not is_axis_shape:
        result.ignored_keys += 1
        if has_line or has_bbox:
            result.add_warning(key, f"shape {shape} does not describe displayable line or bbox geometry")
        return
    result.checked_keys += 1
    validate_array_key_suffixes(key, result, name=name)
    values = float32_geometry(key, arr, result)
    if values is not None and not np.isfinite(values).all():
        result.add_warning(key, "ndarray contains non-finite float32 values; the viewer applies np.nan_to_num")

    if is_line_shape and not has_line:
        if has_line_casefold:
            result.add_warning(
                key,
                f"shape {shape} looks like line segments, but Batch3D requires lowercase 'line' in the key",
            )
        else:
            result.add_warning(
                key,
                f"shape {shape} looks like line segments, but the key does not contain lowercase 'line'; Batch3D will display it as a point cloud",
            )

    if is_bbox_shape and not has_bbox:
        if has_bbox_casefold:
            result.add_warning(
                key,
                f"shape {shape} looks like bounding boxes, but Batch3D requires lowercase 'bbox' in the key",
            )
        else:
            result.add_warning(
                key,
                f"shape {shape} looks like bounding boxes, but the key does not contain lowercase 'bbox'; Batch3D will display it as a point cloud",
            )

    if has_line and not is_line_shape:
        result.add_warning(
            key,
            f"key contains 'line' but shape {shape} is not (..., 2, 3/6/7); Batch3D will not display it as line segments",
        )

    if has_bbox and not is_bbox_shape:
        result.add_warning(
            key,
            f"key contains 'bbox' but shape {shape} is not (..., 8, 3/6/7); Batch3D will not display it as bounding boxes",
        )


def match_camera_key(key: Any) -> str | None:
    label = str(key).lower()
    for field in ("intrinsic", "extrinsic", "resolution", "depth"):
        if field in label:
            return field
    return "image" if label == "image" else None


def validate_camera_dict(key: str, value: dict[Any, Any], result: ValidationResult) -> None:
    result.checked_keys += 1
    fields = {mode: data for name, data in value.items() if (mode := match_camera_key(name))}
    try:
        intrinsic = np.asarray(fields["intrinsic"], dtype=float)
        extrinsic = np.asarray(fields.get("extrinsic", np.eye(4)), dtype=float)
        if (intrinsic.shape != (3, 3) or not np.isfinite(intrinsic).all()
                or not np.allclose(intrinsic[2], [0, 0, 1])
                or not np.allclose([intrinsic[0, 1], intrinsic[1, 0]], 0)
                or min(intrinsic[0, 0], intrinsic[1, 1]) <= 0):
            result.add_error(key, "intrinsic must be a finite 3×3 calibration matrix with positive fx and fy")
        if (extrinsic.shape != (4, 4) or not np.isfinite(extrinsic).all()
                or not np.allclose(extrinsic[3], [0, 0, 0, 1])
                or not np.allclose(extrinsic[:3, :3].T @ extrinsic[:3, :3], np.eye(3), atol=1e-4)
                or not np.isclose(np.linalg.det(extrinsic[:3, :3]), 1, atol=1e-4)):
            result.add_error(key, "extrinsic must be a finite rigid 4×4 world-to-camera matrix")
        if "resolution" in fields:
            height, width = map(round, fields["resolution"])
            if min(height, width) < 1:
                result.add_error(key, "camera height and width must round to positive pixel counts")
        depth = float(fields.get("depth", 2))
        if not np.isfinite(depth) or depth <= 0:
            result.add_error(key, "camera depth must be finite and positive")
        if fields.get("image") is not None:
            pixels = np.asarray(fields["image"])
            if pixels.ndim < 2 or min(pixels.shape[:2]) == 0:
                result.add_error(key, "camera image must have nonempty height and width")
            else:
                try:
                    from PIL import Image
                except ImportError:
                    result.add_warning(key, "Pillow is required to check camera image dtype and channels")
                else:
                    Image.fromarray(pixels).convert("RGBA")
    except (ValueError, TypeError, IndexError, OverflowError) as exc:
        result.add_error(key, f"invalid camera data: {exc}")


def validate_material(key: str, material: Any, result: ValidationResult) -> None:
    if material is None:
        return
    if not isinstance(material, Mapping):
        result.add_error(key, "rt_material must be a mapping or None")
        return
    for field, value in material.items():
        low, high = 0.0, 1.0
        if field in ("base_color", "emission_color"):
            channels = np.asarray(value, dtype=object)
            if channels.shape != (3,):
                result.add_error(key, f"rt_material.{field} requires three sRGB channels")
                continue
        else:
            channels = [value]
            if field == "ior":
                low, high = 1.0, 3.0
            elif field == "emission_strength":
                high = float(np.finfo(np.float32).max)
            elif field not in ("transmission", "metallic", "roughness", "glossiness"):
                result.add_error(key, f"unknown rt_material field {field!r}")
                continue
        for channel in channels:
            try:
                if isinstance(channel, (bool, np.bool_, str, bytes)) or not np.isscalar(channel):
                    raise TypeError
                number = float(channel)
                if not low <= number <= high:
                    raise ValueError
            except (TypeError, ValueError, OverflowError):
                result.add_error(key, f"rt_material.{field} requires finite numeric values in [{low:g}, {high:g}]")
                break


def validate_mesh_dict(key: str, value: dict[Any, Any], result: ValidationResult) -> None:
    result.checked_keys += 1
    validate_material(key, value.get("rt_material"), result)
    try:
        vertices = np.asarray(value["vertex"])
        faces = np.asarray(value["face"])
    except (TypeError, ValueError) as exc:
        result.add_error(key, f"mesh vertex and face must be rectangular arrays: {exc}")
        return
    if vertices.ndim < 2 or vertices.shape[-1] not in MESH_VERTEX_DIMS:
        result.add_error(key, f"mesh vertex requires shape (..., N, 3/6/7/9/10), got {vertices.shape}")
        return
    width = vertices.shape[-1]
    values = float32_geometry(key, vertices, result, "mesh vertex")
    if values is not None:
        if not np.isfinite(values[..., :3]).all():
            result.add_error(key, "mesh XYZ requires finite float32 values")
        has_normals = width in (9, 10)
        if has_normals and not np.isfinite(values[..., -3:]).all():
            result.add_error(key, "mesh normals require finite float32 values")
        if width > 3 and not np.isfinite(values[..., 3:width - 3 if has_normals else width]).all():
            result.add_warning(key, "mesh vertex colors contain non-finite float32 values")
    # Batch3D expands shared faces and rebases local per-batch faces. Meshes
    # that cannot be sliced independently can still use the flattened XYZ array.
    vertex_count = vertices.size // width
    if not np.issubdtype(faces.dtype, np.integer) or faces.size % 3:
        result.add_error(key, "mesh face requires integer triangle indices in groups of three")
    elif faces.size and (faces.min() < 0 or faces.max() >= vertex_count):
        result.add_error(key, f"mesh face indices must be in [0, {vertex_count})")


def validate_trimesh_value(key: str, value: Any, result: ValidationResult) -> None:
    result.checked_keys += 1
    if trimesh is None:
        result.add_warning(key, "trimesh is not installed; trimesh object validation was skipped")
        return

    scene_cls = getattr(trimesh, "Scene", None)
    mesh_cls = getattr(trimesh, "Trimesh", None)
    pointcloud_cls = getattr(trimesh, "PointCloud", None)

    if isinstance(scene_cls, type) and isinstance(value, scene_cls):
        if not getattr(value, "geometry", None):
            result.add_warning(key, "trimesh.Scene contains no geometry")
        for name, geometry in value.geometry.items():
            member = str(name).replace("~", "~0").replace("/", "~1")
            validate_trimesh_value(f"{key}/{member}", geometry, result)
        return

    if isinstance(mesh_cls, type) and isinstance(value, mesh_cls):
        validate_material(key, value.metadata.get("b3d_rt_material"), result)
        vertices = np.asarray(value.vertices)
        faces = np.asarray(value.faces)
        if vertices.ndim != 2 or vertices.shape[-1] != 3:
            result.add_error(key, f"trimesh vertices must be shape (N, 3), got {vertices.shape}")
        if faces.ndim != 2 or faces.shape[-1] != 3:
            result.add_error(key, f"trimesh faces must be shape (M, 3), got {faces.shape}")
        if vertices.size == 0:
            result.add_warning(key, "trimesh has no vertices")
        if faces.size == 0:
            result.add_warning(key, "trimesh has no faces")
        return

    if isinstance(pointcloud_cls, type) and isinstance(value, pointcloud_cls):
        vertices = np.asarray(value.vertices)
        if vertices.ndim != 2 or vertices.shape[-1] != 3:
            result.add_error(key, f"trimesh.PointCloud vertices must be shape (N, 3), got {vertices.shape}")
        return

    result.add_error(
        key,
        f"unsupported trimesh geometry type {value.__class__.__name__}; expected Trimesh, Scene, or PointCloud",
    )


def validate_object(data: dict[Any, Any]) -> ValidationResult:
    result = ValidationResult(errors=[], warnings=[])

    def walk(mapping: dict[Any, Any], prefix: tuple[str, ...], ancestors: set[int]) -> None:
        for raw_key, value in mapping.items():
            name = str(raw_key)
            path = prefix + (name.replace("~", "~0").replace("/", "~1"),)
            key = "/".join(path)
            if isinstance(value, dict):
                if "vertex" in value and "face" in value:
                    validate_mesh_dict(key, value, result)
                elif "camera" in name.lower() and any(
                    match_camera_key(child) == "intrinsic" for child in value
                ):
                    validate_camera_dict(key, value, result)
                elif not value or id(value) in ancestors:
                    result.ignored_keys += 1
                else:
                    walk(value, path, ancestors | {id(value)})
            elif is_trimesh_value(value):
                validate_trimesh_value(key, value, result)
            elif isinstance(value, np.ndarray):
                # Display rules come from the leaf name, not its parent groups.
                validate_array(key, value, result, name=name)
            else:
                result.ignored_keys += 1

    walk(data, (), {id(data)})
    if result.checked_keys == 0:
        result.add_warning(None, "workspace has no recognized displayable geometry")
    return result


def print_report(path: Path, result: ValidationResult) -> None:
    if result.errors:
        status = "INVALID"
    elif result.warnings:
        status = "OK_WITH_WARNINGS"
    else:
        status = "OK"

    print(
        f"{status}: {path} checked_keys={result.checked_keys} ignored_keys={result.ignored_keys} "
        f"errors={len(result.errors)} warnings={len(result.warnings)}"
    )

    for issue in result.errors + result.warnings:
        if issue.key is None:
            print(f"{issue.level}: {issue.reason}")
        else:
            print(f"{issue.level} key={issue.key!r}: {issue.reason}")


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__
    )
    parser.add_argument("input", type=Path, help="Path to a trusted .pkl, .pickle, .cug, .npz, or .npy file")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(sys.argv[1:] if argv is None else argv)
    path = args.input

    try:
        data = load_batch3d_file(path)
    except Exception as exc:
        result = ValidationResult(errors=[Issue("ERROR", None, f"failed to load input: {exc}")], warnings=[])
        print_report(path, result)
        return 2

    result = validate_object(data)
    if path.suffix.lower() in {".pickle", ".cug"}:
        result.add_warning(None, "the data service can read this pickle alias; use .pkl for the desktop file list")
    print_report(path, result)
    return 1 if result.errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
