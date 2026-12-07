"""Convert the Batch3D workspace to CPU primitives and typed binary views."""
from itertools import cycle

import numpy as np
import trimesh
from PIL import Image

from materials import material_for_mesh, srgb_to_linear, validate_material
from slicing import MeshBatch, array_geometry, camera_leaf
from tools.objectTree import is_mesh_dict, iter_object_entries, object_key


PALETTE = np.array([
    (248, 104, 104), (65, 157, 129), (156, 201, 226), (228, 177, 240),
    (252, 205, 42), (240, 90, 126), (33, 155, 157), (114, 191, 120),
    (199, 91, 122), (129, 180, 227), (115, 154, 228), (119, 228, 200),
    (243, 231, 155), (248, 160, 126), (206, 102, 147),
], dtype='f') / 255
AXES = np.array([[176, 48, 82, 200], [136, 194, 115, 200], [2, 76, 170, 200]], dtype='f') / 255
BOX_EDGES = [0, 1, 1, 2, 2, 3, 3, 0, 4, 5, 5, 6, 6, 7, 7, 4, 0, 4, 1, 5, 2, 6, 3, 7]
DTYPES = {'f32': '<f4', 'u32': '<u4', 'u8': 'u1'}
DEFAULT_MESH_RGB = srgb_to_linear(np.array([255, 247, 230]) / 255)


def rgba(color):
    color = np.asarray(color, dtype='f')
    if color.shape[-1] == 3:
        return np.concatenate((color, np.ones((*color.shape[:-1], 1), dtype='f')), axis=-1)
    if color.shape[-1] != 4:
        raise ValueError('Color must have three or four channels')
    return color


def name_style(name, palette):
    hex_color = name.partition('#')[2].partition('_')[0]
    color = ([int(hex_color[i:i + 2], 16) / 255 for i in range(0, len(hex_color), 2)]
             if len(hex_color) in (6, 8) else next(palette))
    try:
        size = float(name.partition('&')[2])
    except ValueError:
        size = 3.0
    return rgba(color), size if np.isfinite(size) and size > 0 else 3.0


class SceneWriter:
    def __init__(self, stream):
        self.stream = stream
        self.objects = []
        self.cameras = []
        self.warnings = []
        self.palette = cycle(PALETTE)

    def skip_palette(self, path, value):
        # Filtered frames retain the default colors of the complete workspace.
        # Only arrays and Trimesh point clouds consume an entry in the cycle.
        if isinstance(value, trimesh.PointCloud) or (isinstance(value, np.ndarray) and value.ndim >= 2):
            name_style(str(path[-1]), self.palette)
        elif isinstance(value, trimesh.Scene) and any(isinstance(g, trimesh.PointCloud)
                                                       for g in value.geometry.values()):
            from readers import mesh_scene
            for key, geometry in mesh_scene(value).items():
                self.skip_palette((*path, key), geometry)

    def view(self, value, dtype):
        array = np.ascontiguousarray(value, dtype=DTYPES[dtype])
        offset = (self.stream.tell() + 7) & ~7
        self.stream.write(bytes(offset - self.stream.tell()))
        if array.size:
            self.stream.write(memoryview(array).cast('B'))
        return dict(offset=offset, nbytes=array.nbytes, dtype=dtype, shape=list(array.shape))

    def primitive(self, path, kind, positions, color=None, size=3,
                  faces=None, normals=None, uv=None, source=None, rt=None, texture_filter=None):
        positions = np.asarray(positions, dtype='f').reshape(-1, 3)
        if not len(positions):
            return
        if not np.isfinite(positions).all():
            raise ValueError('Positions must be finite')
        plain_mesh = kind == 'mesh' and source is None
        if color is None:
            color = DEFAULT_MESH_RGB if plain_mesh else (1, 1, 1, 1)
        color = rgba(color)
        uniform = color.ndim == 1
        if not uniform:
            color = color.reshape(-1, 4)
            if len(color) != len(positions):
                raise ValueError('Color and vertex counts differ')
        obj = dict(id=object_key(path), path=list(map(str, path)), kind=kind, size=float(size))
        obj['positions'] = self.view(positions, 'f32')
        if faces is not None:
            faces = np.asarray(faces)
            if (not np.issubdtype(faces.dtype, np.integer) or faces.size % 3 or
                    np.any(faces < 0) or np.any(faces >= len(positions))):
                raise ValueError('Mesh contains invalid triangle indices')
            faces = faces.reshape(-1, 3)
            obj['indices'] = self.view(faces, 'u32')
            if normals is None:
                triangles = positions[faces]
                face_normal = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
                normals = np.zeros_like(positions)
                for indices in faces.T:
                    np.add.at(normals, indices, face_normal)
                normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
        if normals is not None:
            normals = np.asarray(normals, dtype='f').reshape(-1, 3)
            if normals.shape != positions.shape or not np.isfinite(normals).all():
                raise ValueError('Invalid vertex normals')
            obj['normals'] = self.view(normals, 'f32')
        if uv is not None:
            uv = np.asarray(uv, dtype='f').reshape(-1, 2)
            if len(uv) != len(positions) or not np.isfinite(uv).all():
                raise ValueError('Invalid vertex UVs')
            obj['uv'] = self.view(uv, 'f32')
        overrides = validate_material(rt) or {}
        material = material_for_mesh(source, uv, color)
        if kind == 'mesh':
            material['glossiness'] = 0.1 if plain_mesh else 1.0
        if plain_mesh:
            material.update(roughness=1.0, emission_strength=0.0)
            # Older files could enable emission with just an RT color.
            if 'emission_color' in overrides:
                overrides.setdefault('emission_strength', 1.0)
        # Raster source factors and RT-only edits must remain independently editable.
        material['rt_material'] = overrides
        if uniform:
            material['base_color'] = material['base_color'] * color
            if color[3] < 1 and source is None:
                material['alpha_mode'] = 'BLEND'
        else:
            obj['colors'] = self.view(color, 'f32')
        if texture_filter is not None:
            material['texture_filter'] = str(texture_filter)
        if uv is not None and source is not None:
            for attr, field in [('normalTexture', 'normal_texture'), ('occlusionTexture', 'occlusion_texture')]:
                image = getattr(source, attr, None)
                if image is not None:
                    material[field] = np.asarray(image.convert('RGBA'), dtype='u1')
        for key, value in list(material.items()):
            if value is None:
                del material[key]
            elif key.endswith('_texture'):
                material[key] = self.view(value, 'u8')
            elif isinstance(value, np.ndarray):
                material[key] = value.tolist()
        obj['material'] = material
        self.objects.append(obj)

    def array(self, path, value, arrows=False, arrow_size=0.05, relative=True):
        if value.ndim < 2:
            return
        name = str(path[-1])
        color, size = name_style(name, self.palette)
        geometry, _ = array_geometry(name, value.shape)
        if geometry is None:
            return
        data = np.nan_to_num(np.asarray(value, dtype='f'))
        width = data.shape[-1]
        if geometry == 'transforms':
            transforms = data.reshape(-1, 4, 4)
            origin = transforms[:, None, :3, 3]
            endpoints = transforms[:, :3, :3].transpose(0, 2, 1) + origin
            points = np.stack((np.broadcast_to(origin, endpoints.shape), endpoints), axis=2)
            colors = np.tile(np.repeat(AXES, 2, axis=0), (len(transforms), 1))
            self.primitive(path, 'lines', points, colors, size)
            return
        if geometry == 'boxes':
            data = data.reshape(-1, 8, width)[:, BOX_EDGES]
            kind = 'lines'
        elif geometry == 'lines':
            kind = 'lines'
            if arrows:
                data = data.reshape(-1, 2, width).copy()
                self.arrowheads(path, data, color, arrow_size, relative)
        else:
            kind = 'points'
        data = data.reshape(-1, width)
        self.primitive(path, kind, data[:, :3], data[:, 3:] if width > 3 else color, size)

    def arrowheads(self, path, data, color, size, relative):
        direction = data[:, 1, :3] - data[:, 0, :3]
        length = np.linalg.norm(direction, axis=1, keepdims=True)
        forward = direction / np.maximum(length, 1e-12)
        up = np.tile([0, 0, 1], (len(data), 1))
        up[np.abs(forward[:, 2]) > 0.99] = [0, 1, 0]
        right = np.cross(forward, up)
        right /= np.maximum(np.linalg.norm(right, axis=1, keepdims=True), 1e-12)
        up = np.cross(right, forward)
        height = size * length if relative else size
        tip = data[:, 1, :3].copy()
        base = tip - forward * height
        data[:, 1, :3] = base
        angle = np.arange(12) * np.pi / 6
        radius = np.asarray(height).reshape(-1, 1, 1) * 0.5
        ring = base[:, None] + radius * (np.cos(angle)[None, :, None] * right[:, None] +
                                          np.sin(angle)[None, :, None] * up[:, None])
        verts = np.concatenate((tip[:, None], ring, base[:, None]), axis=1)
        j = np.arange(12) + 1
        k = j % 12 + 1
        faces = np.concatenate((np.column_stack((np.zeros(12, dtype=int), j, k)),
                                np.column_stack((np.full(12, 13), k, j))))
        faces = faces[None] + np.arange(len(data))[:, None, None] * 14
        if data.shape[-1] > 3:
            color = np.repeat(data[:, 1, 3:], 14, axis=0)
        self.primitive((*path, 'arrowheads'), 'mesh', verts, color, faces=faces)

    def mesh_dict(self, path, value, batch=None, selection=None):
        if batch is None:
            vertices, faces = np.asarray(value['vertex']), value['face']
        else:
            vertices, faces = batch.geometry(selection.indices(path) if selection is not None else ())
        if vertices.ndim < 2 or vertices.shape[-1] not in (3, 6, 7, 9, 10):
            raise ValueError('Mesh vertex must contain XYZ, optional RGB(A), optional normals')
        w = vertices.shape[-1]
        vertices = vertices.reshape(-1, w)
        normals = vertices[:, -3:] if w in (9, 10) else None
        color = vertices[:, 3:w - 3 if normals is not None else w] if w > 3 else None
        self.primitive(path, 'mesh', vertices[:, :3], color, faces=faces,
                       normals=normals, rt=value.get('rt_material'))

    def trimesh_object(self, path, mesh, selection=None):
        if isinstance(mesh, trimesh.PointCloud):
            colors = mesh.colors
            data = mesh.vertices
            has_colors = colors is not None and len(colors) == len(data)
            if selection is not None:
                data = selection.array(path, data)
                if has_colors:
                    colors = selection.array(path, colors)
            if has_colors:
                data = np.column_stack((data, np.asarray(colors, dtype='f') / 255))
            self.array(path, data)
            return
        if isinstance(mesh, trimesh.Scene):
            from readers import mesh_scene
            for key, value in mesh_scene(mesh).items():
                self.trimesh_object((*path, key), value)
            return
        if not isinstance(mesh, trimesh.Trimesh):
            return
        visual = mesh.visual
        material = getattr(visual, 'material', None)
        # glTF primitives can carry separate materials per triangle.
        if isinstance(material, trimesh.visual.material.MultiMaterial):
            assignment = np.asarray(visual.face_materials)
            for slot in np.unique(assignment):
                face_indices = np.flatnonzero(assignment == slot)
                segment = mesh.submesh([face_indices], append=True, repair=False)
                segment.visual.material = material.get(int(slot))
                self.trimesh_object((*path, f'material-{slot}'), segment)
            return
        colors = None
        if isinstance(visual, trimesh.visual.color.ColorVisuals) and visual.defined:
            colors = np.asarray(visual.vertex_colors, dtype='f') / 255
        self.primitive(path, 'mesh', mesh.vertices, colors, faces=mesh.faces, normals=mesh.vertex_normals,
                       uv=getattr(visual, 'uv', None), source=material,
                       rt=mesh.metadata.get('b3d_rt_material'), texture_filter=mesh.metadata.get('b3d_texture_filter'))

    def camera(self, path, value):
        fields = {}
        for key, item in value.items():
            label = str(key).lower()
            for field in ('intrinsic', 'extrinsic', 'resolution', 'depth'):
                if field in label:
                    fields[field] = item
                    break
            if label == 'image':
                fields['image'] = item
        intrinsic = np.asarray(fields['intrinsic'], dtype=float)
        extrinsic = np.asarray(fields.get('extrinsic', np.eye(4)), dtype=float)
        if (intrinsic.shape != (3, 3) or not np.isfinite(intrinsic).all() or
                min(intrinsic[0, 0], intrinsic[1, 1]) <= 0 or not np.allclose(intrinsic[2], [0, 0, 1])
                or not np.allclose([intrinsic[0, 1], intrinsic[1, 0]], 0)):
            raise ValueError('Invalid 3×3 camera intrinsic matrix')
        if (extrinsic.shape != (4, 4) or not np.isfinite(extrinsic).all() or
                not np.allclose(extrinsic[3], [0, 0, 0, 1]) or
                not np.allclose(extrinsic[:3, :3].T @ extrinsic[:3, :3], np.eye(3), atol=1e-4) or
                not np.isclose(np.linalg.det(extrinsic[:3, :3]), 1, atol=1e-4)):
            raise ValueError('Invalid world-to-camera extrinsic matrix')
        image = fields.get('image')
        cx, cy = intrinsic[:2, 2]
        default_res = np.asarray(image).shape[:2] if image is not None else (max(1, cy*2), max(1, cx*2))
        height, width = map(round, fields.get('resolution', default_res))
        if min(width, height) < 1:
            raise ValueError('Camera resolution must be positive')
        depth = float(fields.get('depth', 2))
        if not np.isfinite(depth) or depth <= 0:
            raise ValueError('Camera depth must be finite and positive')
        world = np.linalg.inv(extrinsic)

        def at_depth(w, h, z):
            pixels = np.array([[0, 0], [w, 0], [w, h], [0, h]])
            xy = (pixels - [cx, cy]) * [z / intrinsic[0, 0], -z / intrinsic[1, 1]]
            return np.column_stack((xy, np.full(4, -z)))

        def transform(points):
            return points @ world[:3, :3].T + world[:3, 3]

        corners = at_depth(width, height, depth / 10)
        extent = min(corners[1, 0] - corners[0, 0], corners[0, 1] - corners[3, 1])
        top = (corners[0] + corners[1]) / 2 + [0, extent * .1, 0]
        left, right, apex = top + [-.18*extent, 0, 0], top + [.18*extent, 0, 0], top + [0, .24*extent, 0]
        axes = np.stack((np.zeros((3, 3)), np.eye(3)*extent*.3), axis=1).reshape(-1, 3)
        lines = np.concatenate((np.stack((np.zeros((4, 3)), corners), axis=1).reshape(-1, 3),
                                corners[[0, 1, 1, 2, 2, 3, 3, 0]], [left, right, right, apex, apex, left], axes))
        colors = np.tile([0, .75, 1, 1], (len(lines), 1))
        colors[-6:, :3] = np.repeat(AXES[:, :3], 2, axis=0)
        self.primitive(path, 'lines', transform(lines), colors)
        camera = dict(id=object_key(path), intrinsic=intrinsic.tolist(), extrinsic=extrinsic.tolist(),
                      resolution=[height, width])
        self.cameras.append(camera)
        if image is not None:
            image = Image.fromarray(np.asarray(image)).convert('RGBA')
            img_width, img_height = image.size
            source = trimesh.visual.material.SimpleMaterial(image=image, diffuse=[255]*4)
            background = (*path[:-1], f'{path[-1]}_bg')
            self.primitive(background, 'mesh', transform(at_depth(img_width, img_height, depth)),
                           faces=[[0, 2, 1], [0, 3, 2]], uv=[[0, 1], [1, 1], [1, 0], [0, 0]],
                           source=source, texture_filter='nearest')
            camera['background_id'] = object_key(background)

    def write_workspace(self, workspace, index=-1, options=None, selection=None, catalog=None):
        options = options or {}
        max_slice = -1
        for path, value in iter_object_entries(workspace, is_leaf_dict=camera_leaf):
            try:
                legacy_batch = isinstance(value, np.ndarray) and value.ndim > 2 and len(value)
                if legacy_batch:
                    max_slice = max(max_slice, len(value) - 1)
                if selection is not None and not selection.includes(path):
                    self.skip_palette(path, value)
                    continue
                if is_mesh_dict(value):
                    batch = catalog.meshes.get(path) if catalog is not None else MeshBatch.from_mesh(value)
                    self.mesh_dict(path, value, batch, selection)
                elif isinstance(value, dict) and camera_leaf(str(path[-1]), value):
                    self.camera(path, value)
                elif isinstance(value, np.ndarray):
                    if selection is not None:
                        value = selection.array(path, value)
                    elif legacy_batch and index >= 0:
                        i = min(len(value) - 1, index)
                        value = value[i:i + 1]
                    self.array(path, value, options.get('arrows', False), options.get('arrow_size', 0.05),
                               options.get('arrow_size_bind_line_length', True))
                else:
                    self.trimesh_object(path, value, selection)
            except (ValueError, TypeError, IndexError, KeyError, np.linalg.LinAlgError) as error:
                self.warnings.append(f'{object_key(path)}: {error}')
        # Windows cannot map a zero-length file. A valid empty scene has no views.
        if self.stream.tell() == 0:
            self.stream.write(b'\x00')
        return dict(version=1, objects=self.objects, cameras=self.cameras, warnings=self.warnings,
                    slice=index, max_slice=max_slice)
