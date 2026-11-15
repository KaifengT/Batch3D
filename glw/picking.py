"""CPU mesh picking for context menus, independent of the displayed renderer."""
from __future__ import annotations

from collections.abc import Mapping

import numpy as np

from .raytracing import material_for_mesh


_TRIANGLES_PER_CHUNK = 32768


def _visible_meshes(objects):
    from .GLMesh import Mesh, UnionObject

    def walk(object_id, obj, ancestors):
        if obj is None or not getattr(obj, "isShow", True):
            return
        getter = getattr(obj, "getProp", None)
        if getter is not None and getter("canvas2dAutoHidden", False):
            return
        if isinstance(obj, Mesh):
            yield object_id, obj
        elif isinstance(obj, UnionObject) and id(obj) not in ancestors:
            # UnionObject forwards transforms to its leaves; they are already
            # world transforms, so never multiply by a parent transform here.
            for child in obj.objs:
                yield from walk(object_id, child, ancestors | {id(obj)})

    for object_id, obj in objects.items():
        yield from walk(object_id, obj, set())


def _intersects_bounds(origin, direction, low, high, maximum):
    near, far = 0.0, maximum
    for axis in range(3):
        if direction[axis] == 0.0:
            if origin[axis] < low[axis] or origin[axis] > high[axis]:
                return False
            continue
        with np.errstate(over="ignore", divide="ignore"):
            first = (low[axis] - origin[axis]) / direction[axis]
            second = (high[axis] - origin[axis]) / direction[axis]
        near = max(near, min(first, second))
        far = min(far, max(first, second))
        if near > far:
            return False
    return True


def _texture_alpha(texture, uv):
    """Match the path tracer's bilinear, repeat-wrapped image sampling."""
    height, width = texture.shape[:2]
    if not height or not width or not np.all(np.isfinite(uv)):
        raise ValueError("Invalid picking texture or UV coordinates")
    # Mesh already converts UV.y to image-row coordinates. Do not flip it again.
    xy = np.remainder(uv, 1.0) * [width, height] - 0.5
    cell = np.floor(xy).astype(np.int64)
    fraction = xy - cell
    x, y = cell[:, 0] % width, cell[:, 1] % height
    next_x, next_y = (x + 1) % width, (y + 1) % height
    fx, fy = fraction[:, 0], fraction[:, 1]
    alpha = texture[..., 3]
    top = alpha[y, x] * (1.0 - fx) + alpha[y, next_x] * fx
    bottom = alpha[next_y, x] * (1.0 - fx) + alpha[next_y, next_x] * fx
    return (top * (1.0 - fy) + bottom * fy) / 255.0


def _covered(mesh, material, indices, u, v, vertex_count):
    # OPAQUE ignores alpha, as the renderer does. Transmission is independent
    # of alpha coverage: a clear glass surface must remain selectable.
    mode = material["alpha_mode"]
    if mode == "OPAQUE":
        return np.ones(len(indices), dtype=bool)
    weights = np.column_stack((1.0 - u - v, u, v))
    alpha = np.full(len(indices), float(material["base_color"][3]))
    colors = getattr(mesh, "rt_source_color", getattr(mesh, "color", None))
    if colors is not None:
        colors = np.asarray(colors)
        if colors.ndim == 1:
            colors = colors[None, :]
        if colors.ndim != 2 or colors.shape[1] not in (3, 4) or len(colors) not in (1, vertex_count):
            raise ValueError("Invalid picking vertex colors")
        if colors.shape[1] == 4:
            divisor = 255.0 if (np.issubdtype(colors.dtype, np.integer)
                                or np.max(colors, initial=0) > 1.0) else 1.0
            values = np.asarray(colors[:, 3], dtype=np.float64) / divisor
            alpha *= values[0] if len(values) == 1 else np.sum(values[indices] * weights, axis=1)
    texture = material["base_color_texture"]
    if texture is not None:
        uv = np.asarray(mesh.texcoord, dtype=np.float64)
        if uv.shape != (vertex_count, 2):
            raise ValueError("Invalid picking texture coordinates")
        sampled_uv = np.sum(uv[indices] * weights[:, :, None], axis=1)
        alpha *= _texture_alpha(texture, sampled_uv)
    if mode == "MASK":
        return np.isfinite(alpha) & (alpha >= material["alpha_cutoff"])
    # Picking is deterministic: partially covered BLEND surfaces are editable;
    # fully transparent fragments let the ray continue to the object behind.
    return np.isfinite(alpha) & (alpha > 0.0)


def _mesh_hit(mesh, start, end, maximum):
    vertices = np.asarray(mesh.vertex)
    indices = np.asarray(mesh.indices)
    if (vertices.ndim != 2 or vertices.shape[1] != 3 or not len(vertices)
            or indices.size % 3 or not np.issubdtype(indices.dtype, np.integer)
            or not np.all(np.isfinite(vertices))):
        return None
    indices = indices.reshape(-1, 3)
    if not len(indices):
        return None
    transform = np.asarray(mesh.transform, dtype=np.float64)
    if (transform.shape != (4, 4) or not np.all(np.isfinite(transform))
            or not np.allclose(transform[3], [0.0, 0.0, 0.0, 1.0])):
        return None
    inverse = np.linalg.inv(transform)
    origin = (inverse @ np.append(start, 1.0))[:3]
    direction = (inverse @ np.append(end - start, 0.0))[:3]
    direction_length = np.linalg.norm(direction)
    if not np.isfinite(direction_length) or direction_length == 0.0:
        return None
    if not _intersects_bounds(origin, direction, vertices.min(axis=0), vertices.max(axis=0), maximum):
        return None

    nearest = None
    material = None
    for offset in range(0, len(indices), _TRIANGLES_PER_CHUNK):
        ids = indices[offset:offset + _TRIANGLES_PER_CHUNK]
        valid_indices = np.all((ids >= 0) & (ids < len(vertices)), axis=1)
        ids = ids[valid_indices]
        if not len(ids):
            continue
        triangle = np.asarray(vertices[ids], dtype=np.float64)
        edge1 = triangle[:, 1] - triangle[:, 0]
        edge2 = triangle[:, 2] - triangle[:, 0]
        cross = np.cross(direction, edge2)
        determinant = np.einsum("ij,ij->i", edge1, cross)
        tolerance = (1e-12 * np.linalg.norm(edge1, axis=1)
                     * np.linalg.norm(edge2, axis=1) * direction_length)
        usable = np.isfinite(determinant) & (np.abs(determinant) > tolerance)
        if not np.any(usable):
            continue
        ids, triangle = ids[usable], triangle[usable]
        edge1, edge2, cross = edge1[usable], edge2[usable], cross[usable]
        determinant = determinant[usable]
        delta = origin - triangle[:, 0]
        u = np.einsum("ij,ij->i", delta, cross) / determinant
        cross2 = np.cross(delta, edge1)
        v = np.einsum("j,ij->i", direction, cross2) / determinant
        distance = np.einsum("ij,ij->i", edge2, cross2) / determinant
        hit = ((u >= -1e-10) & (v >= -1e-10) & (u + v <= 1.0 + 1e-10)
               & (distance >= 0.0) & (distance <= maximum) & np.isfinite(distance))
        if not np.any(hit):
            continue
        if material is None:
            material = material_for_mesh(mesh)
        covered = _covered(mesh, material, ids[hit], u[hit], v[hit], len(vertices))
        distances = distance[hit][covered]
        if len(distances):
            maximum = float(np.min(distances))
            nearest = maximum
    return nearest


def pick_mesh(objects: Mapping, ray_start, ray_end):
    """Return (mapping key, mesh leaf, world point) for the nearest covered hit.

    The endpoints delimit the visible near-to-far world-space segment. Hidden
    meshes and groups, non-mesh overlays, singular transforms, and malformed
    geometry are skipped. Double-sided surfaces can be selected in either
    renderer. Union leaves use their own world transforms exactly once.
    """
    try:
        start = np.asarray(ray_start, dtype=np.float64).reshape(3)
        end = np.asarray(ray_end, dtype=np.float64).reshape(3)
    except (TypeError, ValueError):
        return None
    if not np.all(np.isfinite(start)) or not np.all(np.isfinite(end)) or np.array_equal(start, end):
        return None
    nearest, result = 1.0, None
    for object_id, mesh in _visible_meshes(objects):
        try:
            distance = _mesh_hit(mesh, start, end, nearest)
        except (ValueError, TypeError, IndexError, np.linalg.LinAlgError):
            # An invalid object must not prevent editing another valid object.
            continue
        if distance is not None and (result is None or distance < nearest):
            nearest = distance
            result = object_id, mesh, start + distance * (end - start)
    return result
