"""Index sliceable geometry in an original workspace, independently of rendered frames."""
import re
from collections import defaultdict
from dataclasses import dataclass

import numpy as np
import trimesh

from tools.objectTree import is_mesh_dict, iter_object_entries, object_key


def camera_leaf(name, value):
    return 'camera' in name.lower() and any('intrinsic' in str(key).lower() for key in value)


def array_geometry(name, shape):
    """Return the primitive kind and the number of trailing dimensions it requires."""
    if len(shape) < 2:
        return None, 0
    if shape[-1] in (3, 6, 7):
        if 'bbox' in name and shape[-2] == 8:
            return 'boxes', 2
        if 'line' in name and shape[-2] == 2:
            return 'lines', 2
        return 'points', 1
    if shape[-2:] == (4, 4):
        return 'transforms', 2
    return None, 0


@dataclass
class MeshBatch:
    vertices: np.ndarray
    faces: np.ndarray

    @classmethod
    def from_mesh(cls, mesh):
        try:
            vertices = np.asarray(mesh['vertex'])
            faces = np.asarray(mesh['face'])
        except (TypeError, ValueError):
            return None
        if (vertices.ndim < 3 or vertices.shape[-1] not in (3, 6, 7, 9, 10)
                or not vertices.size or vertices.dtype.kind not in 'uifb'
                or faces.ndim < 2 or faces.shape[-1] != 3 or not faces.size
                or faces.dtype.kind not in 'ui' or faces.min() < 0):
            return None
        count = vertices.shape[-2]
        if faces.ndim != 2 and faces.shape[:-2] != vertices.shape[:-2]:
            return None
        if faces.max() >= count:
            # Some files already store global indices. Only independently
            # indexed blocks can survive removal of a batch.
            if faces.ndim == 2 or faces.max() >= vertices.size // vertices.shape[-1]:
                return None
            offsets = np.arange(vertices.size // vertices.shape[-1] // count) * count
            offsets = offsets.reshape(*vertices.shape[:-2], 1, 1)
            faces = faces.astype(np.int64, copy=False) - offsets
            if faces.min() < 0 or faces.max() >= count:
                return None
        return cls(vertices, faces)

    def geometry(self, selected):
        vertices, faces = self.vertices, self.faces
        if selected:
            vertices = vertices[selected]
            if faces.ndim > 2:
                faces = faces[selected]
        n_vertices = vertices.shape[-2]
        n_batches = vertices.size // vertices.shape[-1] // n_vertices
        offsets = (np.arange(n_batches) * n_vertices).reshape(-1, 1, 1)
        faces = faces.reshape(-1, faces.shape[-2], 3).astype(np.int64, copy=False)
        return vertices, (faces + offsets).reshape(-1, 3)


# Preserve file extensions on dictionary keys such as scan012.glb.
NUMBERED = re.compile(r'(.*?)([0-9]+)(\.[a-zA-Z][a-zA-Z0-9]*)?\Z')


def numbered_key(key):
    if not isinstance(key, str):
        return None
    # Batch3D's optional name-based color and size are styling, not indices.
    name = re.split(r'_?[#&]', key, maxsplit=1)[0]
    match = NUMBERED.fullmatch(name)
    if not match or not match[1]:
        return None
    digits = match[2].lstrip('0') or '0'
    if len(digits) > 20:
        return None
    number = int(digits)
    if number >= 2**64:
        return None
    return match[1] + '*' + (match[3] or ''), number


class SliceSelection:
    def __init__(self):
        self.slices = {}
        self.excluded = set()

    def includes(self, path):
        return not self.excluded or all(path[:i] not in self.excluded for i in range(1, len(path) + 1))

    def select_axis(self, path, axis, index, ndim):
        # Use original axis positions and keep each selected dimension at length one.
        axes = self.slices.setdefault(path, [slice(None)] * ndim)
        axes[axis] = slice(index, index + 1)

    def indices(self, path):
        return tuple(self.slices.get(path, ()))

    def array(self, path, value):
        selected = self.indices(path)
        return value[selected] if selected else value


class SliceCatalog:
    def __init__(self, workspace):
        self.candidates = {}
        self.arrays = {}
        self.groups = {}
        self.meshes = {}
        numbered = defaultdict(lambda: defaultdict(set))
        visited = set()
        for path, value in iter_object_entries(workspace, is_leaf_dict=camera_leaf):
            name = str(path[-1])
            axes = []
            if isinstance(value, np.ndarray):
                kind, intrinsic = array_geometry(name, value.shape)
                if not kind or not value.size or value.dtype.kind not in 'uifb':
                    continue
                axes = list(range(value.ndim - intrinsic))
                shape = value.shape
            elif is_mesh_dict(value):
                batch = MeshBatch.from_mesh(value)
                if batch is not None:
                    self.meshes[path] = batch
                    shape = batch.vertices.shape
                    axes = list(range(len(shape) - 2))
            elif isinstance(value, trimesh.PointCloud):
                if not len(value.vertices):
                    continue
                shape = value.vertices.shape
                axes = [0]
            elif not (isinstance(value, (trimesh.Trimesh, trimesh.Scene))
                      or isinstance(value, dict) and camera_leaf(name, value)):
                continue
            if axes:
                cid = 'array:' + object_key(path)
                self.candidates[cid] = dict(id=cid, label=' / '.join(map(str, path)), shape=list(shape), axes=axes)
                self.arrays[cid] = path
            # Siblings can themselves be subtrees, e.g. frame7/{cloud,camera}.
            for i, key in enumerate(path):
                member = path[:i + 1]
                if member in visited:
                    continue
                visited.add(member)
                parsed = numbered_key(key)
                if parsed is not None:
                    pattern, number = parsed
                    numbered[(*path[:i], pattern)][number].add(member)

        for path, members in numbered.items():
            if len(members) < 2:
                continue
            cid = 'group:' + object_key(path)
            self.candidates[cid] = dict(id=cid, label=' / '.join(map(str, path)), shape=[len(members)],
                                        axes=[0], suffixes=sorted(members))
            self.groups[cid] = members

    def select(self, plan):
        extra_bars = plan.get('extra_bars', [])
        if not isinstance(extra_bars, list) or len(extra_bars) > 4:
            raise ValueError('A slice plan supports at most five bars')
        selection = SliceSelection()
        used_axes = set()
        for bar in (plan, *extra_bars):
            self._select_bar(bar, selection, used_axes)
        return selection

    def _select_bar(self, bar, selection, used_axes):
        if not isinstance(bar, dict):
            raise ValueError('Expected a slice bar with an index and targets')
        index = bar.get('index')
        targets = bar.get('targets')
        if type(index) is not int or not 0 <= index < 2**64:
            raise ValueError('Slice index must be a nonnegative integer')
        if not isinstance(targets, list):
            raise ValueError('Expected a list of slice targets')
        seen = set()
        group_ranges = []
        for target in targets:
            cid, axis = target['id'], target['axis']
            candidate = self.candidates.get(cid)
            if not candidate or cid in seen:
                raise ValueError(f'Unknown or duplicate slice target: {cid}')
            seen.add(cid)
            if type(axis) is not int or axis not in candidate['axes']:
                raise ValueError(f'Unavailable slice axis for {candidate["label"]}')
            if (cid, axis) in used_axes:
                raise ValueError(f'{candidate["label"]} axis {axis + 1} belongs to more than one bar')
            used_axes.add((cid, axis))
            if cid in self.groups:
                members = self.groups[cid]
                suffixes = candidate['suffixes']
                group_ranges.append((suffixes[0], suffixes[-1]))
                # A missing frame hides this group's members; other targets
                # still contribute their own geometry at the requested index.
                for suffix, paths in members.items():
                    if suffix != index:
                        selection.excluded.update(paths)
            else:
                if index >= candidate['shape'][axis]:
                    raise ValueError(f'Slice index {index} exceeds {candidate["label"]} axis {axis + 1}')
                selection.select_axis(self.arrays[cid], axis, index, len(candidate['shape']))
        if group_ranges:
            first = min(lo for lo, _ in group_ranges)
            last = max(hi for _, hi in group_ranges)
            if not first <= index <= last:
                raise ValueError(f'Slice index {index} is outside detected suffix range {first}–{last}')
