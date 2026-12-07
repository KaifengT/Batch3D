"""Batch3D desktop worker. One UTF-8 JSON request and reply per line."""
import contextlib
import json
from pathlib import Path
import sys
import tempfile
from uuid import uuid4

# Legacy pickle modules (notably tools.trimesh_gltf.EmissivePBRMaterial)
# must be importable by their historical names.
SERVICE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SERVICE_DIR))

from inspector import inspect_workspace
from readers import read_workspace
from scene import SceneWriter
from slicing import SliceCatalog


class DataService:
    def __init__(self, directory):
        self.directory = Path(directory)
        self.workspace = None
        self.script_workspace = None
        self.index = -1
        self.options = {}
        self.catalog = SliceCatalog({})
        self.plan = None
        self.pending = None
        self.leases = {}

    def export(self, workspace, script, index, options, catalog, selection, *, script_update):
        if isinstance(index, bool) or not isinstance(index, int) or index < -1:
            raise ValueError('Batch index must be -1 or a nonnegative integer')
        lease = uuid4().hex
        path = self.directory / f'{lease}.bin'
        try:
            with path.open('xb') as stream:
                scene = SceneWriter(stream).write_workspace(workspace or {}, index, options,
                                                            selection if workspace is not None else None,
                                                            catalog if workspace is not None else None)
                if script is not None:
                    # Keep file batch selection independent of auxiliary script arrays.
                    script_index = index if workspace is None else -1
                    overlay = SceneWriter(stream).write_workspace(script, script_index, options,
                                                                  selection if workspace is None else None,
                                                                  catalog if workspace is None else None)
                    branch = 'Script'
                    roots = {obj['path'][0] for obj in scene['objects']}
                    suffix = 2
                    while branch in roots:
                        branch = f'Script ({suffix})'
                        suffix += 1
                    # File IDs escape every literal '~' as '~0', so '~script/' is reserved.
                    for obj in overlay['objects']:
                        obj['id'] = '~script/' + obj['id']
                        obj['path'].insert(0, branch)
                    for camera in overlay['cameras']:
                        camera['id'] = '~script/' + camera['id']
                        if 'background_id' in camera:
                            camera['background_id'] = '~script/' + camera['background_id']
                    scene['objects'].extend(overlay['objects'])
                    scene['cameras'].extend(overlay['cameras'])
                    scene['warnings'].extend(f'{branch}: {w}' for w in overlay['warnings'])
                    if workspace is None:
                        scene['max_slice'] = overlay['max_slice']
            if script_update and workspace is None:
                # SceneWriter already clamps each leaf to its last available slice.
                index = min(index, scene['max_slice'])
                scene['slice'] = index
            if index > scene['max_slice']:
                raise ValueError(f"Batch index {index} exceeds maximum {scene['max_slice']}")
            scene.update(buffer=str(path.resolve()), lease=lease)
            self.leases[lease] = path
            return scene
        except BaseException:
            path.unlink(missing_ok=True)
            raise

    def settle(self, commit):
        if self.pending is not None and commit:
            self.workspace, self.script_workspace, self.index, self.options, self.catalog, self.plan = self.pending
        self.pending = None

    def request(self, request):
        op = request['op']
        if op in ('open', 'merge', 'slice', 'slice_plan', 'clear', 'script'):
            self.pending = None
            workspace = self.workspace
            script = self.script_workspace
            index = -1
            plan = None
            if op == 'open':
                workspace = read_workspace(request['path'])
            elif op == 'merge':
                if workspace is not None:
                    plan = self.plan
                workspace = dict(workspace or {})
                # Put each source in a stable, distinct tree branch. Existing
                # workspace keys and their display overrides retain their IDs.
                for path in request['paths']:
                    data = read_workspace(path)
                    stem = Path(path).stem
                    key = stem
                    n = 2
                    while key in workspace:
                        key = f'{stem} ({n})'
                        n += 1
                    workspace[key] = data
            elif op == 'slice':
                if workspace is None and script is None:
                    raise ValueError('Open a scene before selecting a batch')
                index = request['index']
            elif op == 'slice_plan':
                plan = dict(index=request['index'], targets=request['targets'])
                if request.get('extra_bars', []) != []:
                    plan['extra_bars'] = request['extra_bars']
            elif op == 'script':
                path = request.get('path')
                script = read_workspace(path) if path is not None else None
                index = self.index
                plan = self.plan
            else:
                workspace = None
                script = None
            original = self.workspace if self.workspace is not None else self.script_workspace
            source = workspace if workspace is not None else script
            catalog = self.catalog if source is original else SliceCatalog(source or {})
            selection = None
            if plan is not None:
                try:
                    selection = catalog.select(plan)
                except ValueError:
                    if op != 'script' or workspace is not None:
                        raise
                    # An updated script may replace its datasets or shrink an axis.
                    plan = None
                if (plan is not None and not plan['targets']
                        and not any(bar['targets'] for bar in plan.get('extra_bars', []))):
                    plan = selection = None
            options = request.get('options', self.options if op in ('merge', 'slice', 'slice_plan', 'script') else {})
            scene = self.export(workspace, script, index, options, catalog, selection, script_update=op == 'script')
            scene.update(slice_candidates=list(catalog.candidates.values()), slice_plan=plan)
            self.pending = workspace, script, scene['slice'], options, catalog, plan
            if not request.get('stage'):
                self.settle(True)
            return {'scene': scene}
        if op == 'settle':
            self.settle(request.get('commit'))
            return {}
        if op == 'release':
            lease = request['lease']
            path = self.leases.get(lease)
            if path is not None:
                path.unlink(missing_ok=True)
                del self.leases[lease]
            return {}
        if op == 'inspect':
            if self.workspace is None:
                raise ValueError('Open a file before inspecting its contents')
            return {'details': inspect_workspace(self.workspace, request['path'], request['page'])}
        if op == 'shutdown':
            return {}
        raise ValueError(f'Unknown data-service operation: {op}')


def main():
    output = sys.stdout
    output.reconfigure(encoding='utf-8', newline='\n')
    sys.stdin.reconfigure(encoding='utf-8')
    with tempfile.TemporaryDirectory(prefix='batch3d-scenes-') as directory:
        service = DataService(directory)
        with contextlib.redirect_stdout(sys.stderr):
            for line in sys.stdin:
                request_id = None
                stop = False
                try:
                    request = json.loads(line)
                    request_id = request.get('id')
                    reply = {'id': request_id, 'ok': True, **service.request(request)}
                    message = json.dumps(reply, allow_nan=False, separators=(',', ':'))
                    stop = request['op'] == 'shutdown'
                except Exception as error:
                    message = json.dumps({'id': request_id, 'ok': False, 'error': str(error)})
                print(message, file=output, flush=True)
                if stop:
                    break


if __name__ == '__main__':
    main()
