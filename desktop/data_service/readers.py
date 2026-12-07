"""Local file adapters. The original objects stay in the worker for batch slicing."""
import pickle
import struct
from pathlib import Path

import numpy as np
import trimesh

from tools.trimesh_gltf import load_gltf_scene


Y_UP_TO_Z_UP = np.array([[1, 0, 0, 0], [0, 0, -1, 0],
                          [0, 1, 0, 0], [0, 0, 0, 1]], dtype=np.float32)


def unwrap(value, seen):
    if isinstance(value, np.ndarray) and value.shape == () and value.dtype == object:
        item = value.item()
        if isinstance(item, dict):
            return unwrap(item, seen)
    if not isinstance(value, dict):
        return value
    if id(value) not in seen:
        result = {}
        seen[id(value)] = result
        result.update((key, unwrap(item, seen)) for key, item in value.items())
    return seen[id(value)]


def mesh_scene(scene, z_up=False):
    objects = {}
    for key, mesh in scene.geometry.items():
        nodes = scene.graph.geometry_nodes[key]
        for index, node in enumerate(nodes):
            transform, _ = scene.graph.get(node)
            item = mesh.copy()
            item.apply_transform(Y_UP_TO_Z_UP @ transform if z_up else transform)
            # Keep the historical geometry key for the first instance.
            name = key if index == 0 else f'{key}@{node}'
            while name in objects:
                name += '_'
            objects[name] = item
    return objects


def decode_lzf(data, expected):
    """Decode PCL's field-major LZF payload, checking its declared output size."""
    dest = bytearray()
    i = 0
    while i < len(data):
        control = data[i]
        i += 1
        if control < 32:
            length = control + 1
            if i + length > len(data) or len(dest) + length > expected:
                raise ValueError('Invalid PCD literal length')
            dest.extend(data[i:i + length])
            i += length
        else:
            length = control >> 5
            if length == 7:
                length += data[i]
                i += 1
            ref = len(dest) - ((control & 31) << 8) - 1 - data[i]
            i += 1
            length += 2
            if ref < 0 or len(dest) + length > expected:
                raise ValueError('Invalid PCD back reference')
            for _ in range(length):
                dest.append(dest[ref])
                ref += 1
    if len(dest) != expected:
        raise ValueError('Truncated PCD payload')
    return dest


def read_pcd(path):
    with path.open('rb') as file:
        header = {}
        for raw in file:
            words = raw.decode('ascii').split()
            if not words or words[0].startswith('#'):
                continue
            key = words[0].upper()
            header[key] = words[1:]
            if key == 'DATA':
                break
        names = header['FIELDS']
        columns = []
        counts = header.get('COUNT', ['1'] * len(names))
        for name, size, kind, count in zip(names, header['SIZE'], header['TYPE'], counts, strict=True):
            scalar = np.dtype('<' + {'F': 'f', 'I': 'i', 'U': 'u'}[kind.upper()] + size)
            columns.append((name, scalar, int(count)))
        record = np.dtype([(name, scalar, (count,)) for name, scalar, count in columns])
        count = (int(header['POINTS'][0]) if 'POINTS' in header
                 else int(header['WIDTH'][0]) * int(header.get('HEIGHT', ['1'])[0]))
        payload = header['DATA'][0].lower()
        if count < 0:
            raise ValueError('Invalid PCD point count')
        if payload == 'ascii':
            values = np.loadtxt(file, ndmin=2)
            if values.shape != (count, sum(size for _, _, size in columns)):
                raise ValueError('PCD row count or width mismatch')
            fields = {}
            cursor = 0
            for name, scalar, size in columns:
                fields[name] = values[:, cursor:cursor + size].astype(scalar)
                cursor += size
        elif payload == 'binary':
            rows = np.fromfile(file, dtype=record, count=count)
            if len(rows) != count:
                raise ValueError('Truncated PCD binary')
            fields = {name: rows[name] for name in names}
        elif payload == 'binary_compressed':
            compressed, expanded = struct.unpack('<II', file.read(8))
            if expanded != record.itemsize * count:
                raise ValueError('PCD uncompressed size mismatch')
            data = file.read(compressed)
            if len(data) != compressed:
                raise ValueError('Truncated PCD compressed payload')
            data = decode_lzf(data, expanded)
            fields = {}
            cursor = 0
            for name, scalar, size in columns:
                fields[name] = np.frombuffer(data, scalar, size * count, cursor).reshape(count, size)
                cursor += size * count * scalar.itemsize
        else:
            raise ValueError('Unknown PCD DATA encoding: ' + payload)
    points = np.column_stack([fields[key][:, 0] for key in ('x', 'y', 'z')])
    packed_key = next((key for key in ('rgba', 'rgb') if key in fields), None)
    if packed_key is not None:
        packed = np.ascontiguousarray(fields[packed_key][:, 0])
        packed = packed.view('<u4') if packed.dtype == '<f4' else packed.astype('<u4')
        shifts = (16, 8, 0, 24) if packed_key == 'rgba' else (16, 8, 0)
        colors = np.column_stack([(packed >> shift) & 255 for shift in shifts])
        points = np.column_stack((points, colors / 255.0))
    elif all(key in fields for key in ('r', 'g', 'b')):
        keys = ('r', 'g', 'b', 'a') if 'a' in fields else ('r', 'g', 'b')
        points = np.column_stack((points, *[fields[k][:, 0] / 255.0 for k in keys]))
    return points


def read_workspace(filename):
    path = Path(filename)
    ext = path.suffix.lower()
    if ext in ('.pkl', '.cug', '.pickle'):
        with path.open('rb') as file:
            value = pickle.load(file)
        if not isinstance(value, dict):
            raise ValueError('Batch3D pickle must contain a dictionary')
        return value
    if ext in ('.npz', '.npy'):
        value = np.load(path, allow_pickle=True)
        if isinstance(value, np.lib.npyio.NpzFile):
            with value:
                return {key: unwrap(value[key], {}) for key in value.files}
        value = unwrap(value, {})
        return value if isinstance(value, dict) else {'numpy file': value}
    if ext in ('.gltf', '.glb'):
        return mesh_scene(load_gltf_scene(path, process=False), z_up=True)
    if ext == '.pcd':
        return {path.stem: read_pcd(path)}
    if ext in ('.ply', '.obj', '.stl', '.xyz'):
        value = trimesh.load(path, process=False)
        return mesh_scene(value) if isinstance(value, trimesh.Scene) else {path.stem: value}
    raise ValueError(f'Unsupported file extension: {ext}')
