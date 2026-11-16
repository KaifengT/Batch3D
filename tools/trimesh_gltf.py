"""glTF loading with emissive-strength preservation for trimesh 4.x.

Only the JSON material names are temporarily tagged. Public trimesh loaders
still decode geometry, images and scene transforms; no global parser is changed.
"""
import copy
import io
import json
import math
import os
import struct
from uuid import uuid4

import trimesh
from trimesh.resolvers import FilePathResolver
from trimesh.visual.material import MultiMaterial, PBRMaterial


class EmissivePBRMaterial(PBRMaterial):
    """PBR material retaining the independent glTF linear emission multiplier."""

    def __init__(self, *args, emissiveStrength=1.0, **kwargs):
        super().__init__(*args, **kwargs)
        self.emissiveStrength = emissiveStrength

    @property
    def emissiveStrength(self):
        return self._data.get('emissiveStrength', 1.0)

    @emissiveStrength.setter
    def emissiveStrength(self, value):
        strength = float(value)
        if not math.isfinite(strength) or strength < 0:
            raise ValueError('emissiveStrength must be finite and nonnegative')
        # The base material hash includes _data, so materials that differ only
        # in strength remain distinct during scene/material deduplication.
        self._data['emissiveStrength'] = strength

    def copy(self):
        return type(self)(**copy.deepcopy(self._data))


class _HeaderStream:
    """Read a replacement GLB header followed by the original binary stream."""

    def __init__(self, header, source):
        self._header = io.BytesIO(header)
        self._source = source
        self._position = 0

    def read(self, size=-1):
        head = self._header.read(size)
        if size is None or size < 0:
            tail = self._source.read()
        elif len(head) < size:
            tail = self._source.read(size - len(head))
        else:
            tail = b''
        self._position += len(head) + len(tail)
        return head + tail

    def tell(self):
        return self._position


def _tag_materials(header):
    prefix = '__batch3d_material_' + uuid4().hex + '_'
    tagged = {}
    for index, material in enumerate(header.get('materials', [])):
        tag = prefix + str(index)
        extension = material.get('extensions', {}).get('KHR_materials_emissive_strength', {})
        tagged[tag] = (material.get('name'), extension.get('emissiveStrength', 1.0))
        material['name'] = tag
    return tagged


def _prepare_stream(source, file_type):
    if file_type == 'gltf':
        header = json.load(source)
        tagged = _tag_materials(header)
        return io.BytesIO(json.dumps(header).encode('utf8')), tagged

    raw = source.read(20)
    if len(raw) != 20:
        raise ValueError('incomplete GLB header')
    magic, version, length, json_length, chunk_type = struct.unpack('<5I', raw)
    if magic != 0x46546C67 or version != 2 or chunk_type != 0x4E4F534A:
        raise ValueError('expected a glTF 2 GLB with an initial JSON chunk')
    original_json = source.read(json_length)
    if len(original_json) != json_length:
        raise ValueError('incomplete GLB JSON chunk')
    header = json.loads(original_json)
    tagged = _tag_materials(header)
    encoded = json.dumps(header, separators=(',', ':'), ensure_ascii=True).encode('utf8')
    encoded += b' ' * (-len(encoded) % 4)
    rewritten = struct.pack('<5I', magic, version, length - json_length + len(encoded),
                            len(encoded), chunk_type) + encoded
    return _HeaderStream(rewritten, source), tagged


def _restore_material(material, tagged, restored):
    if id(material) in restored:
        return restored[id(material)]
    if isinstance(material, MultiMaterial):
        material.materials = [_restore_material(m, tagged, restored) for m in material.materials]
        restored[id(material)] = material
        return material
    source = tagged.get(getattr(material, 'name', None))
    if not isinstance(material, PBRMaterial) or source is None:
        return material
    name, strength = source
    values = dict(material._data)
    values['name'] = name
    values['emissiveStrength'] = strength
    result = EmissivePBRMaterial(**values)
    restored[id(material)] = result
    return result


def load_gltf_scene(file_obj, file_type=None, resolver=None, **kwargs):
    """Load a local GLB/glTF path, bytes or stream into a trimesh.Scene.

    Streams/bytes require file_type; an explicit resolver can supply external
    buffers and textures. File paths automatically resolve relative resources.
    Caller-owned streams stay open. Emissive factors remain linear RGB in [0, 1]
    and emissiveStrength remains a separate nonnegative scalar, defaulting to 1.
    """
    owned = False
    if isinstance(file_obj, (str, os.PathLike)):
        path = os.fspath(file_obj)
        if file_type is None:
            file_type = os.path.splitext(path)[1].lstrip('.')
        if resolver is None:
            resolver = FilePathResolver(path)
        source = open(path, 'rb')
        owned = True
    elif isinstance(file_obj, (bytes, bytearray, memoryview)):
        source = io.BytesIO(bytes(file_obj))
        owned = True
    else:
        source = file_obj
        name = getattr(source, 'name', None)
        if resolver is None and isinstance(name, str) and name:
            resolver = FilePathResolver(name)
    try:
        file_type = str(file_type).lower().lstrip('.')
        if file_type not in ('glb', 'gltf'):
            raise ValueError('file_type must be glb or gltf')
        stream, tagged = _prepare_stream(source, file_type)
        scene = trimesh.load_scene(stream, file_type=file_type, resolver=resolver, **kwargs)
        restored = {}
        for geometry in scene.geometry.values():
            visual = getattr(geometry, 'visual', None)
            material = getattr(visual, 'material', None)
            if material is not None:
                visual.material = _restore_material(material, tagged, restored)
        return scene
    finally:
        if owned:
            source.close()
