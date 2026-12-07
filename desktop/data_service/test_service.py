"""Run with the same interpreter used to launch service.py."""
import io
import json
import pickle
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image
import trimesh

from service import DataService
from readers import read_workspace
from scene import DTYPES, SceneWriter


def read_view(buffer, view):
    data = buffer[view['offset']:view['offset'] + view['nbytes']]
    return np.frombuffer(data, DTYPES[view['dtype']]).reshape(view['shape'])


class SceneTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.directory = Path(self.temp.name)
        self.worker = DataService(self.directory)

    def test_targeted_axes_leave_other_geometry_whole(self):
        clouds = np.arange(2*4*5*6).reshape(2, 4, 5, 6) / 240
        poses = np.stack([np.eye(4)] * 4)
        lines = np.arange(4*2*3).reshape(4, 2, 3)
        fixed = np.arange(18).reshape(2, 3, 3)
        path = self.directory / 'axes.npz'
        np.savez(path, clouds=clouds, transforms=poses, lines=lines, fixed=fixed,
                 plain=np.eye(3), bbox=np.zeros((4, 8, 3)), metadata=np.ones((2, 4, 5)))
        initial = self.worker.request(dict(op='open', path=str(path)))['scene']
        candidates = {c['label']: c for c in initial['slice_candidates']}
        self.assertEqual({name: c['axes'] for name, c in candidates.items()},
                         dict(clouds=[0, 1, 2], transforms=[0], lines=[0], fixed=[0, 1],
                              plain=[0], bbox=[0]))
        self.assertEqual(candidates['clouds']['shape'], [2, 4, 5, 6])
        targets = [dict(id=candidates[key]['id'], axis=axis)
                   for key, axis in [('clouds', 1), ('lines', 0), ('transforms', 0)]]
        scene = self.worker.request(dict(op='slice_plan', targets=targets, index=3))['scene']
        objects = {o['id']: o for o in scene['objects']}
        buffer = Path(scene['buffer']).read_bytes()
        self.assertEqual(scene['slice_plan'], dict(targets=targets, index=3))
        self.assertEqual(scene['slice'], -1)
        self.assertEqual(scene['slice_candidates'], initial['slice_candidates'])
        np.testing.assert_allclose(read_view(buffer, objects['clouds']['positions']),
                                   clouds[:, 3, :, :3].reshape(-1, 3))
        np.testing.assert_allclose(read_view(buffer, objects['clouds']['colors'])[:, :3],
                                   clouds[:, 3, :, 3:].reshape(-1, 3))
        np.testing.assert_array_equal(read_view(buffer, objects['fixed']['positions']), fixed.reshape(-1, 3))
        np.testing.assert_array_equal(read_view(buffer, objects['lines']['positions']), lines[3])
        self.assertEqual(objects['lines']['kind'], 'lines')
        self.assertEqual(objects['transforms']['positions']['shape'], [6, 3])
        target = dict(id=candidates['plain']['id'], axis=0)
        single = self.worker.request(dict(op='slice_plan', targets=[target], index=2))['scene']
        obj = next(o for o in single['objects'] if o['id'] == 'plain')
        self.assertEqual((obj['kind'], obj['positions']['shape']), ('points', [1, 3]))
        restored = self.worker.request(dict(op='slice_plan', targets=[], index=0))['scene']
        self.assertIsNone(restored['slice_plan'])
        self.assertEqual(restored['objects'], initial['objects'])

    def test_script_only_point_cloud_slices_positions_and_vertex_colors(self):
        path = self.directory / 'overlay.pkl'
        points = np.arange(15).reshape(5, 3)
        colors = np.arange(20).reshape(5, 4).astype('uint8')
        path.write_bytes(pickle.dumps({'cloud': trimesh.PointCloud(points, colors=colors)}))
        initial = self.worker.request(dict(op='script', path=str(path)))['scene']
        candidate, = initial['slice_candidates']
        self.assertEqual((candidate['shape'], candidate['axes']), ([5, 3], [0]))
        plan = dict(index=3, targets=[dict(id=candidate['id'], axis=0)])
        sliced = self.worker.request(dict(op='slice_plan', **plan))['scene']
        obj, = sliced['objects']
        self.assertEqual(obj['id'], '~script/cloud')
        buf = Path(sliced['buffer']).read_bytes()
        np.testing.assert_array_equal(read_view(buf, obj['positions']), points[3:4])
        np.testing.assert_allclose(read_view(buf, obj['colors']), colors[3:4] / 255.)
        path.write_bytes(pickle.dumps({'cloud': points[:2]}))
        changed = self.worker.request(dict(op='script', path=str(path)))['scene']
        self.assertIsNone(changed['slice_plan'])
        self.assertEqual(changed['objects'][0]['positions']['shape'], [2, 3])

    def test_five_bars_slice_original_axes_and_validate_each_key_range_independently(self):
        cloud = np.arange(2*3*4*5*6*3).reshape(2, 3, 4, 5, 6, 3)
        fixed = np.eye(3)
        path = self.directory / 'multi.npz'
        np.savez(path, cloud=cloud, fixed=fixed, scan2=fixed, scan5=fixed,
                 pose0=fixed, pose1=fixed)
        full = self.worker.request(dict(op='open', path=str(path)))['scene']
        ids = {c['label']: c['id'] for c in full['slice_candidates']}

        def bar(index, axis, *groups):
            targets = [dict(id=ids['cloud'], axis=axis)]
            targets.extend(dict(id=ids[g], axis=0) for g in groups)
            return dict(index=index, targets=targets)

        extras = [bar(1, 0, 'pose*'), bar(2, 2), bar(1, 1), bar(0, 3)]
        for index in (5, 4):
            plan = dict(**bar(index, 4, 'scan*'), extra_bars=extras)
            sliced = self.worker.request(dict(op='slice_plan', **plan))['scene']
            objects = {o['id']: o for o in sliced['objects']}
            expected = {'fixed', 'cloud', 'pose1'}
            if index == 5:
                expected.add('scan5')
            self.assertEqual(set(objects), expected)
            self.assertEqual(sliced['warnings'], [])
            self.assertEqual(sliced['slice_plan'], plan)
            buf = Path(sliced['buffer']).read_bytes()
            np.testing.assert_array_equal(read_view(buf, objects['cloud']['positions']),
                                          cloud[1, 1, 2, 0, index:index+1])
            np.testing.assert_array_equal(read_view(buf, objects['fixed']['positions']), fixed)

        for bad in (dict(**bar(0, 4, 'scan*'), extra_bars=extras),  # Outside this bar's suffix range
                    dict(**bar(1, 2), extra_bars=[bar(2, 2)]),     # Same axis on two bars
                    dict(**bar(0, 4), extra_bars=extras + [bar(0, 0)])):  # Sixth bar
            with self.assertRaises(ValueError):
                self.worker.request(dict(op='slice_plan', **bad))
        staged = self.worker.request(dict(op='slice_plan', **bar(2, 1), stage=True))['scene']
        self.assertEqual(staged['slice_plan'], bar(2, 1))
        self.worker.request(dict(op='settle', commit=False))
        self.assertEqual(self.worker.request(dict(op='script', path=None))['scene']['slice_plan'], plan)
        restored = self.worker.request(dict(op='slice_plan', targets=[], index=0))['scene']
        self.assertEqual(restored['objects'], full['objects'])

    def test_mesh_batch_rebases_shared_local_and_global_topology(self):
        vertices = np.arange(2*3*4*3).reshape(2, 3, 4, 3)
        faces = np.array([[0, 2, 1], [0, 3, 2]], dtype=np.uint32)
        local_faces = np.tile(faces, (2, 3, 1, 1))
        local_faces[:, 1] = faces[::-1]
        offsets = np.arange(6).reshape(2, 3, 1, 1) * 4
        path = self.directory / 'meshes.pkl'
        path.write_bytes(pickle.dumps({
            'shared': dict(vertex=vertices, face=faces),
            'local': dict(vertex=vertices, face=local_faces),
            'global': dict(vertex=vertices, face=local_faces + offsets),
            'cross': dict(vertex=vertices, face=[[0, 1, 9]]),
        }))
        initial = self.worker.request(dict(op='open', path=str(path)))['scene']
        self.assertEqual(initial['warnings'], [])
        buf = Path(initial['buffer']).read_bytes()
        for obj in initial['objects'][:3]:
            expected = faces if obj['id'] == 'shared' else local_faces
            np.testing.assert_array_equal(read_view(buf, obj['indices']), (expected + offsets).reshape(-1, 3))
        self.assertEqual({c['label'] for c in initial['slice_candidates']}, {'shared', 'local', 'global'})
        targets = []
        for c in initial['slice_candidates']:
            self.assertEqual(c['axes'], [0, 1])
            targets.append(dict(id=c['id'], axis=1))
        scene = self.worker.request(dict(op='slice_plan', targets=targets, index=1))['scene']
        self.assertEqual(scene['warnings'], [])
        buf = Path(scene['buffer']).read_bytes()
        for obj in scene['objects'][:3]:
            expected = faces if obj['id'] == 'shared' else faces[::-1]
            np.testing.assert_array_equal(read_view(buf, obj['positions']), vertices[:, 1].reshape(-1, 3))
            np.testing.assert_array_equal(read_view(buf, obj['indices']), np.concatenate([expected, expected+4]))
        cross = scene['objects'][3]
        self.assertEqual(cross['positions']['shape'], [24, 3])
        np.testing.assert_array_equal(read_view(buf, cross['indices']), [[0, 1, 9]])
        second_bar = dict(index=0, targets=[dict(id=t['id'], axis=0) for t in targets])
        scene = self.worker.request(dict(op='slice_plan', index=1, targets=targets,
                                         extra_bars=[second_bar]))['scene']
        self.assertEqual(scene['warnings'], [])
        buf = Path(scene['buffer']).read_bytes()
        for obj in scene['objects'][:3]:
            expected = faces if obj['id'] == 'shared' else faces[::-1]
            np.testing.assert_array_equal(read_view(buf, obj['positions']), vertices[0, 1])
            np.testing.assert_array_equal(read_view(buf, obj['indices']), expected)

    def test_sparse_prefix_groups_align_by_suffix_and_preserve_colors_and_transactions(self):
        path = self.directory / 'named.pkl'
        points = np.arange(36).reshape(4, 3, 3)
        workspace = {'other': {'tglb10': np.eye(3), 'tglb2': np.eye(3)},
                     'tglb10': {'part': np.eye(3)}, 'tglb02': np.eye(3),
                     'tglb2': trimesh.creation.box(), 'a/b': points, 'fixed': points + 2}
        path.write_bytes(pickle.dumps(workspace))
        initial = self.worker.request(dict(op='open', path=str(path)))['scene']
        candidates = {c['label']: c for c in initial['slice_candidates']}
        for key in ['tglb*', 'other / tglb*']:
            self.assertEqual(candidates[key]['suffixes'], [2, 10])
        targets = [dict(id=candidates[key]['id'], axis=0) for key in ['tglb*', 'a/b']]
        plan = dict(targets=targets, index=2)
        staged = self.worker.request(dict(op='slice_plan', stage=True, **plan))['scene']
        self.worker.request(dict(op='settle', commit=False))
        self.assertIsNone(self.worker.plan)
        old = {o['id']: o for o in initial['objects']}
        objs = {o['id']: o for o in staged['objects']}
        self.assertEqual(set(objs), set(old) - {'tglb10/part'})
        for key in objs:
            self.assertEqual(objs[key]['material'], old[key]['material'])
        buf = Path(staged['buffer']).read_bytes()
        np.testing.assert_array_equal(read_view(buf, objs['a~1b']['positions']), points[2])
        np.testing.assert_array_equal(read_view(buf, objs['fixed']['positions']), (points+2).reshape(-1, 3))
        self.worker.request(dict(op='slice_plan', stage=True, **plan))
        self.worker.request(dict(op='settle', commit=True))
        for index, bad in [(1, targets), (10, targets), (2, [dict(id='gone', axis=0)]),
                           (2, [dict(id=candidates['a/b']['id'], axis=2)]), (2, targets*2)]:
            with self.assertRaises(ValueError):
                self.worker.request(dict(op='slice_plan', index=index, targets=bad))
        overlay = self.directory / 'overlay.pkl'
        overlay.write_bytes(pickle.dumps({'marker': points}))
        scripted = self.worker.request(dict(op='script', path=str(overlay)))['scene']
        self.assertEqual(scripted['slice_plan'], plan)
        self.assertEqual(scripted['objects'][-1]['positions']['shape'], [12, 3])
        merged = self.worker.request(dict(op='merge', paths=[str(overlay)]))['scene']
        self.assertEqual(merged['slice_plan'], plan)
        legacy = self.worker.request(dict(op='slice', index=1))['scene']
        self.assertIsNone(legacy['slice_plan'])
        self.assertTrue(any(o['id'] == 'tglb10/part' for o in legacy['objects']))

    def test_missing_suffix_hides_only_its_group_and_preserves_requested_index(self):
        points = np.arange(10 * 2 * 3).reshape(10, 2, 3)
        marker = np.eye(3)
        path = self.directory / 'gaps.npz'
        np.savez(path, cloud=points, scan2=marker, scan6=marker, pose4=marker,
                 pose9=marker, fixed=marker)
        initial = self.worker.request(dict(op='open', path=str(path)))['scene']
        ids = {c['label']: c['id'] for c in initial['slice_candidates']}
        targets = [dict(id=ids[label], axis=0) for label in ('scan*', 'pose*', 'cloud')]
        for index, visible in [(2, {'scan2'}), (3, set()), (4, {'pose4'}),
                               (6, {'scan6'}), (8, set()), (9, {'pose9'}), (4, {'pose4'})]:
            with self.subTest(index=index):
                plan = dict(targets=targets, index=index)
                scene = self.worker.request(dict(op='slice_plan', **plan))['scene']
                self.assertEqual(scene['slice_plan'], plan)
                self.assertEqual(scene['warnings'], [])
                objs = {o['id']: o for o in scene['objects']}
                self.assertEqual(set(objs), visible | {'cloud', 'fixed'})
                buf = Path(scene['buffer']).read_bytes()
                np.testing.assert_array_equal(read_view(buf, objs['cloud']['positions']), points[index])
                np.testing.assert_array_equal(read_view(buf, objs['fixed']['positions']), marker)
        for index in (1, 10):
            with self.assertRaises(ValueError):
                self.worker.request(dict(op='slice_plan', index=index, targets=targets[:2]))
        np.savez(path, scan2=marker, scan6=marker)
        self.worker.request(dict(op='open', path=str(path)))
        empty = self.worker.request(dict(op='slice_plan', index=3, targets=targets[:1]))['scene']
        self.assertEqual(empty['objects'], [])
        self.assertEqual(empty['warnings'], [])
        present = self.worker.request(dict(op='slice_plan', index=6, targets=targets[:1]))['scene']
        self.assertEqual([obj['id'] for obj in present['objects']], ['scan6'])

    def test_nested_protocol_and_slice_preserve_previous_workspace_on_failure(self):
        points = np.arange(27).reshape(3, 3, 3)
        workspace = {'a/b': points, 'a': {'b': points[:1]}, '~': np.eye(4),
                     'group': {'bbox_#FF000080_&7': np.zeros((2, 8, 3)), 'note': 'ignore'}}
        path = self.directory / '切片.npz'
        np.savez(path, **workspace)
        scene = self.worker.request(dict(op='open', path=str(path)))['scene']
        self.assertEqual(scene['warnings'], [])
        self.assertEqual(scene['max_slice'], 2)
        objs = {obj['id']: obj for obj in scene['objects']}
        self.assertEqual(set(objs), {'a~1b', 'a/b', '~0', 'group/bbox_#FF000080_&7'})
        bbox = objs['group/bbox_#FF000080_&7']
        self.assertEqual(bbox['kind'], 'lines')
        self.assertEqual(bbox['positions']['shape'], [48, 3])
        self.assertEqual(bbox['size'], 7)
        np.testing.assert_allclose(bbox['material']['base_color'], [1, 0, 0, 128/255])
        self.assertEqual(objs['~0']['colors']['shape'], [6, 4])
        with self.assertRaises(FileNotFoundError):
            self.worker.request(dict(op='open', path=str(self.directory / 'missing.npy')))
        sliced = self.worker.request(dict(op='slice', index=2))['scene']
        self.assertEqual(sliced['slice'], 2)
        buffer = Path(sliced['buffer']).read_bytes()
        np.testing.assert_array_equal(read_view(buffer, sliced['objects'][0]['positions']), points[2])
        np.testing.assert_array_equal(read_view(buffer, sliced['objects'][1]['positions']), points[0])
        self.worker.request(dict(op='release', lease=scene['lease']))
        self.worker.request(dict(op='release', lease=scene['lease']))
        self.assertFalse(Path(scene['buffer']).exists())
        self.assertTrue(Path(sliced['buffer']).is_file())

    def test_calibration_and_materials(self):
        mesh = trimesh.creation.box()
        texture = np.array([[[255, 0, 0, 64], [0, 255, 0, 255]]], dtype='u1')
        material = trimesh.visual.material.PBRMaterial(
            baseColorFactor=[255, 128, 0, 170], baseColorTexture=Image.fromarray(texture),
            metallicFactor=.42, roughnessFactor=.87, emissiveFactor=[0, .4, 1], alphaMode='MASK')
        mesh.visual = trimesh.visual.TextureVisuals(uv=np.zeros((len(mesh.vertices), 2)), material=material)
        mesh.metadata['b3d_rt_material'] = {'transmission': .6, 'ior': 1.7, 'glossiness': .35}
        camera = dict(intrinsic=np.diag([2., 3., 1.]), image=np.zeros((3, 4, 3), dtype='u1'))
        camera['extrinsic'] = np.eye(4)
        camera['extrinsic'][0, 3] = -2
        file = io.BytesIO()
        scene = SceneWriter(file).write_workspace({'camera': camera, 'm': mesh})
        self.assertEqual(scene['warnings'], [])
        self.assertEqual(scene['cameras'][0]['resolution'], [3, 4])
        self.assertEqual([o['id'] for o in scene['objects']], ['camera', 'camera_bg', 'm'])
        frustum, background, obj = scene['objects']
        self.assertEqual(scene['cameras'][0]['background_id'], background['id'])
        np.testing.assert_allclose(read_view(file.getvalue(), frustum['positions'])[0], [2, 0, 0])
        self.assertEqual(background['material']['base_color_texture']['shape'], [3, 4, 4])
        m = obj['material']
        self.assertEqual(m['rt_material'], {'transmission': .6, 'ior': 1.7, 'glossiness': .35})
        self.assertEqual(m['alpha_mode'], 'MASK')
        self.assertAlmostEqual(m['roughness'], .87)
        self.assertEqual(m['glossiness'], 1.)
        np.testing.assert_allclose(m['base_color'], [1., 128/255, 0., 170/255])
        np.testing.assert_allclose(m['emission_color'], [0, .4, 1])
        self.assertEqual(m['emission_strength'], 1.)
        np.testing.assert_array_equal(read_view(file.getvalue(), m['base_color_texture']), texture)

    def test_mesh_defaults_and_authored_vertex_colors(self):
        positions = np.eye(3)
        faces = [[0, 1, 2]]
        colors = np.array([[1., 0., 0., 1.], [0., 1., 0., .4], [0., 0., 1., 1.]])
        workspace = {
            'plain': dict(vertex=positions, face=faces),
            'plain_trimesh': trimesh.Trimesh(vertices=positions, faces=faces),
            'colored': dict(vertex=np.column_stack((positions, colors)), face=faces),
        }
        file = io.BytesIO()
        scene = SceneWriter(file).write_workspace(workspace)
        self.assertEqual(scene['warnings'], [])
        for obj in scene['objects']:
            m = obj['material']
            self.assertEqual((m['roughness'], m['glossiness'], m['emission_strength']), (1., .1, 0.))
            np.testing.assert_array_equal(m['emission_color'], [0., 0., 0.])
            if obj['id'] == 'colored':
                np.testing.assert_array_equal(m['base_color'], [1., 1., 1., 1.])
                np.testing.assert_allclose(read_view(file.getvalue(), obj['colors']), colors)
                self.assertEqual(m['alpha_mode'], 'BLEND')
            else:
                np.testing.assert_allclose(m['base_color'], [1., .93011086, .79129794, 1.], atol=1e-6)

    def test_historical_emissive_material_pickle(self):
        # Older scene files refer to this class by its fully qualified Python name.
        material_class = pickle.loads(b'ctools.trimesh_gltf\nEmissivePBRMaterial\n.')
        mesh = trimesh.creation.box()
        mesh.visual = trimesh.visual.TextureVisuals(material=material_class(
            emissiveFactor=[.25, .5, 1.], emissiveStrength=4.5, roughnessFactor=.23))
        source = self.directory / 'emissive.pkl'
        source.write_bytes(pickle.dumps({'light': mesh}, protocol=4))
        scene = self.worker.request(dict(op='open', path=str(source)))['scene']
        self.assertEqual(scene['warnings'], [])
        material = scene['objects'][0]['material']
        np.testing.assert_allclose(material['emission_color'], [.25, .5, 1.])
        self.assertEqual(material['emission_strength'], 4.5)
        self.assertAlmostEqual(material['roughness'], .23)

    def test_rt_emission_and_gloss_overrides(self):
        mesh = dict(vertex=np.eye(3), face=[[0, 1, 2]])
        color = [1., .5, 0.]
        writer = SceneWriter(io.BytesIO())
        scene = writer.write_workspace({
            'emitter': dict(mesh, rt_material=dict(emission_color=color, glossiness=.8)),
            'off': dict(mesh, rt_material=dict(emission_color=color, emission_strength=0.)),
            'invalid': dict(mesh, rt_material=dict(glossiness=1.1)),
        })
        emitter, off = [obj['material'] for obj in scene['objects']]
        self.assertEqual(emitter['rt_material'],
                         dict(emission_color=color, emission_strength=1., glossiness=.8))
        self.assertEqual(off['rt_material']['emission_strength'], 0.)
        self.assertEqual(emitter['emission_strength'], 0.)
        self.assertEqual(len(scene['warnings']), 1)
        self.assertIn('rt_material.glossiness', scene['warnings'][0])

    def test_inspection_pages_original_values_after_batch_jump(self):
        path = self.directory / 'details.pkl'
        values = np.arange(72, dtype=np.int16).reshape(6, 4, 3)
        group = {'points': values, 'notes': (None, np.float32(np.nan)),
                 'voxel samples': np.zeros((2,) * 18, dtype=np.uint8)}
        workspace = {f'field {i}': i for i in range(40)}
        workspace['nested / group'] = group
        path.write_bytes(pickle.dumps(workspace))

        self.worker.request(dict(op='open', path=str(path)))
        self.worker.request(dict(op='slice', index=5))

        root = self.worker.request(dict(op='inspect', path=[], page=1))['details']
        self.assertEqual(root['start'], 32)
        self.assertEqual(root['page_count'], 2)
        self.assertEqual(root['entries'][-1]['name'], 'nested / group')
        details = self.worker.request(dict(op='inspect', path=[40], page=0))['details']
        self.assertEqual(details['trail'], ['File contents', 'nested / group'])
        points, notes, samples = details['entries']
        self.assertEqual((points['shape'], points['dtype']), ('(6, 4, 3)', 'int16'))
        self.assertIn('71', points['preview'])
        self.assertEqual(notes['child_count'], 2)
        self.assertLess(len(samples['preview']), 500)
        scalar = self.worker.request(dict(op='inspect', path=[40, 1], page=0))['details']['entries'][1]
        self.assertEqual((scalar['dtype'], scalar['preview']), ('float32', 'nan'))
        with self.assertRaises(ValueError):
            self.worker.request(dict(op='inspect', path=[41], page=0))
        with self.assertRaises(ValueError):
            self.worker.request(dict(op='inspect', path=[], page=2))

    def test_file_formats_and_position_validation(self):
        triangle = trimesh.Trimesh(vertices=[[0, 0, 0], [1, 0, 0], [0, 1, 0]], faces=[[0, 1, 2]])
        for ext in ('ply', 'obj', 'stl', 'glb', 'gltf'):
            with self.subTest(ext=ext):
                path = self.directory / ('tri.' + ext)
                trimesh.Scene(triangle).export(path) if ext in ('glb', 'gltf') else triangle.export(path)
                scene = self.worker.request(dict(op='open', path=str(path)))['scene']
                self.assertEqual(scene['warnings'], [])
                self.assertEqual(scene['objects'][0]['indices']['shape'], [1, 3])
                if ext == 'glb':
                    pts = read_view(Path(scene['buffer']).read_bytes(), scene['objects'][0]['positions'])
                    self.assertEqual(pts[:, 2].max(), 1.)
        np.savetxt(self.directory / 'cloud.xyz', [[4, 5, 6], [7, 8, 9]])
        np.save(self.directory / 'cloud.npy', np.ones((2, 3)))
        for ext in ('npy', 'xyz'):
            scene = self.worker.request(dict(op='open', path=str(self.directory / ('cloud.'+ext))))['scene']
            self.assertEqual(scene['objects'][0]['kind'], 'points')
            self.assertEqual(scene['objects'][0]['positions']['shape'], [2, 3])
        file = io.BytesIO()
        scene = SceneWriter(file).write_workspace({'bad': {'vertex': np.ones((3, 3)), 'face': [[0, -1, 2]]},
                                                   'good': np.zeros((2, 3))})
        self.assertEqual([obj['id'] for obj in scene['objects']], ['good'])
        self.assertTrue(scene['warnings'][0].startswith('bad:'))

    def test_pcd_encodings(self):
        prefix = b'FIELDS x y z rgb\nSIZE 4 4 4 4\nTYPE F F F U\nWIDTH 1\nHEIGHT 1\nPOINTS 1\nDATA '
        path = self.directory / 'cloud.pcd'
        raw = struct.pack('<fffI', 1., 2., 3., 0xff8000)
        compressed = bytes([len(raw) - 1]) + raw
        modes = [(b'ascii', b'1 2 3 16744448\n'), (b'binary', raw),
                 (b'binary_compressed', struct.pack('<II', len(compressed), len(raw)) + compressed)]
        for mode, payload in modes:
            with self.subTest(mode=mode):
                path.write_bytes(prefix + mode + b'\n' + payload)
                np.testing.assert_allclose(read_workspace(path)['cloud'], [[1, 2, 3, 1, 128/255, 0]])

    def test_ndjson_lifecycle_and_no_qt_import(self):
        path = self.directory / 'bad.pkl'
        path.write_bytes(pickle.dumps('bad'))
        inp = ['not json', json.dumps(dict(id=1, op='open', path=str(path))),
               json.dumps(dict(id=2, op='shutdown'))]
        process = subprocess.run([sys.executable, str(Path(__file__).with_name('service.py'))],
                                 input='\n'.join(inp), capture_output=True, text=True, check=True)
        replies = [json.loads(line) for line in process.stdout.splitlines()]
        self.assertEqual([r['ok'] for r in replies], [False, False, True])
        self.assertEqual([r['id'] for r in replies], [None, 1, 2])
        self.assertFalse(any(m.startswith(('PySide6.', 'PyQt', 'qfluentwidgets', 'OpenGL.'))
                             for m in sys.modules))

    def test_staged_multi_file_merge_and_clear(self):
        original = self.directory / 'base.npz'
        np.savez(original, cloud=np.zeros((2, 2, 3)))
        additional = []
        for number in (1, 2):
            folder = self.directory / str(number)
            folder.mkdir()
            path = folder / 'scan.npz'
            np.savez(path, cloud=np.full((3, 2, 3), number))
            additional.append(str(path))

        self.worker.request(dict(op='open', path=str(original)))
        with self.assertRaises(FileNotFoundError):
            self.worker.request(dict(op='merge', paths=[additional[0], 'missing.npz']))
        self.assertEqual(list(self.worker.workspace), ['cloud'])
        scene = self.worker.request(dict(op='merge', paths=additional, stage=True))['scene']
        self.assertEqual([o['id'] for o in scene['objects']],
                         ['cloud', 'scan/cloud', 'scan (2)/cloud'])
        self.assertEqual(list(self.worker.workspace), ['cloud'])
        self.worker.request(dict(op='settle', commit=True))
        slices = self.worker.request(dict(op='slice', index=2))['scene']
        self.assertEqual(slices['slice'], 2)
        self.assertEqual(len(slices['objects']), 3)
        empty = self.worker.request(dict(op='clear', stage=True))['scene']
        self.assertEqual((empty['objects'], empty['max_slice']), ([], -1))
        self.worker.request(dict(op='settle', commit=False))
        self.assertEqual(len(self.worker.workspace), 3)
        self.worker.request(dict(op='clear'))
        self.assertIsNone(self.worker.workspace)

    def test_script_layer_keeps_file_slice_source_ids_and_inspection(self):
        source = self.directory / 'file.npz'
        points = np.arange(18).reshape(3, 2, 3)
        np.savez(source, Script=points, **{'~script': {'cube': np.eye(3)}})
        self.worker.request(dict(op='open', path=str(source)))
        self.worker.request(dict(op='slice', index=2))
        overlay = self.directory / 'session.pkl'
        overlay.write_bytes(pickle.dumps({'cube': trimesh.creation.box(), 'rig/a': {'camera': {
            'intrinsic': np.eye(3), 'image': np.zeros((3, 4, 3), dtype='u1')}}}))
        scene = self.worker.request(dict(op='script', path=str(overlay), stage=True))['scene']
        overlay.unlink()
        self.worker.request(dict(op='settle', commit=True))
        self.assertEqual((scene['slice'], scene['max_slice']), (2, 2))
        objs = {o['id']: o for o in scene['objects']}
        self.assertEqual(set(objs), {'Script', '~0script/cube', '~script/cube',
                                     '~script/rig~1a/camera', '~script/rig~1a/camera_bg'})
        np.testing.assert_array_equal(read_view(Path(scene['buffer']).read_bytes(),
                                                objs['Script']['positions']), points[2])
        self.assertEqual(objs['~script/cube']['path'], ['Script (2)', 'cube'])
        self.assertEqual(objs['~script/cube']['kind'], 'mesh')
        self.assertEqual(scene['cameras'][0]['id'], '~script/rig~1a/camera')
        self.assertEqual(scene['cameras'][0]['background_id'], '~script/rig~1a/camera_bg')
        details = self.worker.request(dict(op='inspect', path=[], page=0))['details']
        self.assertEqual([item['name'] for item in details['entries']], ['Script', '~script'])
        cleared = self.worker.request(dict(op='script', path=None, stage=True))['scene']
        self.assertEqual([o['id'] for o in cleared['objects']], ['Script', '~0script/cube'])
        self.worker.request(dict(op='settle', commit=False))
        with self.assertRaises(FileNotFoundError):
            self.worker.request(dict(op='script', path=str(overlay)))
        previous = self.worker.request(dict(op='slice', index=1))['scene']
        self.assertEqual([o['id'] for o in previous['objects']], list(objs))
        cleared = self.worker.request(dict(op='script', path=None))['scene']
        self.assertEqual(cleared['slice'], 1)
        self.assertIsNone(self.worker.script_workspace)

    def test_script_only_batch_replacement_and_clear(self):
        overlay = self.directory / 'session.pkl'
        overlay.write_bytes(pickle.dumps({'batch': np.arange(36).reshape(4, 3, 3)}))
        self.worker.request(dict(op='script', path=str(overlay)))
        self.worker.request(dict(op='slice', index=3))
        overlay.write_bytes(pickle.dumps({'dots': np.arange(12).reshape(2, 2, 3)}))
        scene = self.worker.request(dict(op='script', path=str(overlay)))['scene']
        self.assertEqual((scene['slice'], scene['max_slice']), (1, 1))
        self.assertEqual([o['id'] for o in scene['objects']], ['~script/dots'])
        source = self.directory / 'main.npy'
        np.save(source, np.zeros((1, 3)))
        opened = self.worker.request(dict(op='open', path=str(source)))['scene']
        self.assertEqual([o['id'] for o in opened['objects']], ['numpy file', '~script/dots'])
        self.assertEqual(self.worker.request(dict(op='clear'))['scene']['objects'], [])


if __name__ == '__main__':
    unittest.main()
