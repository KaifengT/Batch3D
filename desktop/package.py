"""Build a relocatable desktop distribution using the current platform's Python.

Windows: desktop/.venv/Scripts/python desktop/package.py --output dist/Batch3D [--with-optix]
macOS: python3 desktop/package.py --output dist/Batch3D.app --python-runtime PATH

On macOS supply an extracted relocatable CPython install (for example a
python-build-standalone install_only archive) matching the packaging interpreter's
architecture and Python ABI. The data and SFTP dependencies must be installed in the
packaging interpreter. All package assembly and tests run in private staging.
"""
import argparse
import importlib.metadata
import json
import os
from pathlib import Path
import plistlib
import re
import shutil
import subprocess
import sys
import tempfile
import time

DESKTOP = Path(__file__).resolve().parent
ROOT = DESKTOP.parent
WHEELS = ('numpy', 'scipy', 'pillow', 'trimesh',
          'paramiko', 'bcrypt', 'cryptography', 'PyNaCl', 'cffi', 'pycparser', 'invoke')
EXCLUDE = shutil.ignore_patterns('__pycache__', '*.pyc', 'site-packages', 'test', 'tests',
                                 'ensurepip', 'idlelib', 'tkinter', 'turtledemo')


def copy_dependencies(site):
    for name in WHEELS:
        dist = importlib.metadata.distribution(name)
        if not dist.files:
            raise ValueError(f'{name} must be installed from a wheel with file metadata')
        for relative in dist.files:
            if (relative.is_absolute() or '..' in relative.parts or
                    '__pycache__' in relative.parts or
                    relative.suffix in ('.pyc', '.whl') or relative.name == 'direct_url.json'):
                continue
            target = site / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(dist.locate_file(relative), target)


def copy_worker(folder, runtime):
    dest = folder / 'python'
    if sys.platform == 'win32':
        runtime = runtime or Path(sys.base_prefix)
        scripts = dest / 'Scripts'
        scripts.mkdir(parents=True)
        for file in [runtime / 'python.exe', *runtime.glob('python*.dll'), *runtime.glob('vcruntime*.dll')]:
            shutil.copy2(file, scripts)
        shutil.copy2(runtime / 'LICENSE.txt', dest)
        shutil.copytree(runtime / 'Lib', dest / 'Lib', ignore=EXCLUDE)
        shutil.copytree(runtime / 'DLLs', dest / 'DLLs',
                        ignore=shutil.ignore_patterns('_tkinter.pyd', 'tcl*.dll', 'tk*.dll', '*.ico', '*.cat'))
        version = f'{sys.version_info.major}{sys.version_info.minor}'
        # An embedded path configuration disables registry, user-site, and PYTHONPATH.
        (scripts / f'python{version}._pth').write_text(
            '.\n../DLLs\n../Lib\n../Lib/site-packages\n', encoding='ascii')
        interpreter = scripts / 'python.exe'
        site = dest / 'Lib/site-packages'
    elif sys.platform == 'darwin':
        if runtime is None:
            raise ValueError('--python-runtime must name a relocatable macOS Python install')
        shutil.copytree(runtime, dest, symlinks=True, ignore=EXCLUDE)
        for link in (p for p in dest.rglob('*') if p.is_symlink()):
            if not link.resolve().is_relative_to(dest.resolve()):
                raise ValueError(f'Python runtime has an external symbolic link: {link}')
        site = dest / f'lib/python{sys.version_info.major}.{sys.version_info.minor}/site-packages'
        interpreter = dest / 'bin/python3'
    else:
        raise ValueError('Build the desktop package on Windows or macOS')
    copy_dependencies(site)
    copy_data_service(folder)
    return interpreter


def copy_data_service(folder):
    shutil.copytree(DESKTOP / 'data_service', folder / 'data_service',
                    ignore=shutil.ignore_patterns('__pycache__', '*.pyc', 'test_*.py', 'requirements.txt'))


def verify_worker(folder, python):
    blocked = ('pyside', 'pyqt', 'qt6', 'qt5', 'qfluentwidgets', 'shiboken', 'libqcocoa', 'qwindows.dll')
    for entry in folder.rglob('*'):
        if entry.name.lower().startswith(blocked):
            raise ValueError(f'Unexpected Qt component in bundle: {entry}')
    env = os.environ.copy()
    for key in ('PYTHONHOME', 'PYTHONPATH', 'VIRTUAL_ENV', 'CONDA_PREFIX'):
        env.pop(key, None)
    env.update(PYTHONDONTWRITEBYTECODE='1', PYTHONNOUSERSITE='1', PYTHONUTF8='1')
    code = """
import importlib.util, json, os, pathlib, sys
import numpy, scipy, PIL, trimesh, paramiko
import scipy.sparse
assert scipy.sparse.eye(3).nnz == 3
root = pathlib.Path(sys.argv[1]).resolve()
for module in (numpy, scipy, PIL, trimesh, paramiko, os):
    assert pathlib.Path(module.__file__).resolve().is_relative_to(root), module.__file__
assert all(importlib.util.find_spec(n) is None for n in ('PySide6','PyQt6','qfluentwidgets'))
print(json.dumps([sys.implementation.cache_tag, __import__('platform').machine()]))
"""
    with tempfile.TemporaryDirectory(prefix='batch3d-package-check-') as workdir:
        command = [str(python), '-I', '-B', '-c', code, str(python.parent.parent)]
        actual = json.loads(subprocess.check_output(command, cwd=workdir, env=env, text=True))
        import platform
        if actual != [sys.implementation.cache_tag, platform.machine()]:
            raise ValueError(f'Packaged interpreter ABI/architecture mismatch: {actual}')
        # Verify real scene import, service wire framing and lease cleanup after relocation.
        import numpy as np
        path = Path(workdir) / 'smoke.npy'
        np.save(path, {'nested': {'points': np.ones((4, 3), dtype='f')}})
        mesh = Path(workdir) / 'triangle.obj'
        mesh.write_text('v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n', encoding='ascii')
        requests = [dict(id=1, op='open', path=str(path)),
                    dict(id=2, op='inspect', path=[0], page=0),
                    dict(id=3, op='open', path=str(mesh)), dict(id=4, op='shutdown')]
        wire = subprocess.run([str(python), '-I', '-B', str(folder / 'data_service/service.py')],
                              input=''.join(json.dumps(req) + '\n' for req in requests),
                              cwd=workdir, env=env, capture_output=True, text=True, check=True)
        replies = [json.loads(line) for line in wire.stdout.splitlines()]
        if len(replies) != len(requests) or not all(r.get('ok') for r in replies):
            raise ValueError(f'Packaged worker failed its protocol smoke check: {replies}')
        scene = replies[0]['scene']
        if scene['warnings'] or scene['objects'][0]['id'] != 'nested/points' or Path(scene['buffer']).exists():
            raise ValueError('Packaged worker did not parse and release a scene correctly')
        points = replies[1]['details']['entries'][0]
        if (points['name'], points['shape'], points['dtype']) != ('points', '(4, 3)', 'float32'):
            raise ValueError('Packaged worker could not inspect nested array metadata')
        scene = replies[2]['scene']
        if scene['warnings'] or scene['objects'][0]['indices']['shape'] != [1, 3] or Path(scene['buffer']).exists():
            raise ValueError('Packaged worker could not import and release a triangle mesh')

        script = Path(workdir) / 'smoke.py'
        script.write_text(
            'from b3d import b3d, ui\n'
            'import numpy as np\n'
            'panel = ui.panel("Package check")\n'
            'panel.button("Check", lambda: print(answer))\n'
            'answer = base + 2\n'
            'b3d.add({"points": np.ones((3, 3), dtype="f")})\n',
            encoding='utf-8',
        )
        requests = [dict(op='console', code='base = 40'),
                    dict(op='run_file', path=str(script)),
                    dict(op='console', code='answer')]
        wire = subprocess.run(
            [str(python), '-I', '-B', str(folder / 'data_service/script_service.py'), workdir],
            input=''.join(json.dumps(req) + '\n' for req in requests), cwd=workdir,
            env=env, capture_output=True, text=True, check=True,
        )
        replies = [json.loads(line) for line in wire.stdout.splitlines()]
        events = {reply['event'] for reply in replies}
        if not {'ready', 'panel', 'scene', 'done'}.issubset(events) or not any(
                reply.get('stream') == 'stdout' and reply.get('text', '').strip() == '42'
                for reply in replies):
            raise ValueError(f'Packaged Python scripts or console failed: {replies}')


def build_desktop():
    command = ['cargo', 'build', '--locked', '--release', '--package', 'batch3d-desktop',
               '--message-format=json-render-diagnostics']
    output = subprocess.check_output(command, cwd=DESKTOP, text=True, encoding='utf-8')
    for line in output.splitlines():
        event = json.loads(line)
        if (event.get('reason') == 'compiler-artifact' and event.get('executable') and
                event['target']['name'] == 'batch3d-desktop'):
            return Path(event['executable'])
    raise ValueError('Cargo did not report the desktop executable')


def copy_windows_crt(folder, directory, optix):
    """Install release MSVC dependencies beside the executable for DLL lookup."""
    needed = ['vcruntime140.dll']
    if optix:
        needed += ['vcruntime140_1.dll', 'msvcp140.dll']
    if directory is None:
        locator = Path(os.environ.get('ProgramFiles(x86)', '')) / 'Microsoft Visual Studio/Installer/vswhere.exe'
        if locator.is_file():
            installed = subprocess.check_output([str(locator), '-latest', '-products', '*',
                '-requires', 'Microsoft.VisualStudio.Component.VC.Tools.x86.x64',
                '-property', 'installationPath', '-utf8'], encoding='utf-8').strip()
            if installed:
                candidates = (Path(installed) / 'VC/Redist/MSVC').glob('*/x64/Microsoft.VC*.CRT')
                directory = next((p for p in sorted(candidates, reverse=True)
                                  if all((p / n).is_file() for n in needed)), None)
    if directory is None:
        raise ValueError('Pass --vc-runtime with the x64 Microsoft.VC*.CRT redistributable folder.')
    for name in needed:
        shutil.copy2(directory / name, folder / name)


def copy_optix(folder, build):
    if sys.platform != 'win32':
        raise ValueError('The native OptiX backend requires Windows')
    dest = folder / 'optix'
    dest.mkdir()
    dll = build / 'Release/batch3d_optix.dll'
    if not dll.exists():
        dll = build / 'batch3d_optix.dll'
    for file in (dll, build / 'pathtracer.ptx', ROOT / 'native/optix/THIRD_PARTY_NOTICES.md'):
        shutil.copy2(file, dest)


def update_windows(output, executable):
    app = output / 'batch3d-desktop.exe'
    service = output / 'data_service'
    python = output / 'python/Scripts/python.exe'
    if not (app.is_file() and service.is_dir() and python.is_file()):
        raise ValueError(f'Existing output is missing files from a Windows distribution: {output}')

    stage = Path(tempfile.mkdtemp(dir=output.parent, prefix='.batch3d-update-'))
    moves = []
    keep_backup = False
    try:
        new = stage / 'new'
        new.mkdir()
        backup = stage / 'backup'
        backup.mkdir()
        copy_data_service(new)
        verify_worker(new, python)
        shutil.copy2(executable, new / app.name)

        # Move the old executable first so a running viewer blocks the update.
        for source, target in ((app, backup / app.name), (service, backup / service.name),
                               (new / service.name, service), (new / app.name, app)):
            source.rename(target)
            moves.append((source, target))
    except BaseException:
        try:
            for source, target in reversed(moves):
                target.rename(source)
        except OSError as error:
            keep_backup = True
            raise RuntimeError(f'Could not restore the previous build. Backup files: {stage}') from error
        raise
    finally:
        if not keep_backup:
            shutil.rmtree(stage)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, help='New distribution folder or macOS .app')
    parser.add_argument('--executable', type=Path, help='Use an already built desktop executable')
    parser.add_argument('--update', action='store_true', help='Refresh an existing Windows distribution in place')
    parser.add_argument('--python-runtime', type=Path, help='Relocatable donor CPython install prefix')
    parser.add_argument('--vc-runtime', type=Path, help='Windows x64 MSVC redistributable DLL directory')
    parser.add_argument('--with-optix', action='store_true', help='Include native OptiX DLL and PTX on Windows')
    parser.add_argument('--optix-build', type=Path, default=ROOT / 'native/optix/build/rust-only')
    parser.add_argument('--check-worker', action='store_true', help='Test the isolated worker bundle without a GUI build')
    args = parser.parse_args()
    if args.check_worker:
        with tempfile.TemporaryDirectory(prefix='batch3d-worker-build-') as stage:
            folder = Path(stage)
            python = copy_worker(folder, args.python_runtime)
            verify_worker(folder, python)
        print('Packaged worker passed isolated dependency and data service checks.')
        return
    if args.output is None:
        parser.error('--output is required')
    output = args.output.resolve()
    if args.update and sys.platform != 'win32':
        parser.error('--update is supported on Windows only')
    if output.exists() and not args.update:
        parser.error(f'Output already exists: {output}')
    if sys.platform == 'darwin' and output.suffix != '.app':
        parser.error('Use an output name ending in .app on macOS')
    executable = (args.executable or build_desktop()).resolve(strict=True)
    if output.exists():
        update_windows(output, executable)
        print(output)
        return
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent, prefix='.batch3d-package-') as stage:
        bundle = Path(stage) / output.name
        folder = bundle / 'Contents/MacOS' if sys.platform == 'darwin' else bundle
        folder.mkdir(parents=True)
        if sys.platform == 'darwin':
            from PIL import Image
            resources = bundle / 'Contents/Resources'
            resources.mkdir()
            with Image.open(ROOT / 'icon.ico') as icon:
                icon.save(resources / 'Batch3D.icns')
            manifest = (DESKTOP / 'Cargo.toml').read_text(encoding='utf-8')
            package = manifest.partition('[package]')[2].split('\n[', 1)[0]
            version = re.search(r'^version\s*=\s*"([0-9]+\.[0-9]+\.[0-9]+)', package, re.M)
            if version is None:
                raise ValueError('Cargo package version is missing from Cargo.toml')
            with (bundle / 'Contents/Info.plist').open('wb') as file:
                plistlib.dump(dict(CFBundleExecutable='batch3d-desktop', CFBundleName='Batch3D',
                                   CFBundleIdentifier='app.batch3d.desktop', CFBundlePackageType='APPL',
                                   CFBundleIconFile='Batch3D.icns',
                                   CFBundleVersion=version[1], CFBundleShortVersionString=version[1],
                                   NSHighResolutionCapable=True), file)
        app = folder / ('batch3d-desktop.exe' if sys.platform == 'win32' else 'batch3d-desktop')
        shutil.copy2(executable, app)
        if sys.platform == 'win32':
            copy_windows_crt(folder, args.vc_runtime, args.with_optix)
        shutil.copy2(ROOT / 'LICENSE', folder)
        notices = folder / 'licenses/OssereinUI'
        notices.mkdir(parents=True)
        for name in ('LICENSE-APACHE', 'LICENSE-MIT', 'LICENSE-LUCIDE', 'THIRD_PARTY_NOTICES.md'):
            shutil.copy2(DESKTOP / 'src/ui' / name, notices)
        gpui_notice = notices / 'gpui-pre'
        gpui_notice.mkdir()
        shutil.copy2(DESKTOP / 'vendor/gpui-pre/LICENSE-APACHE', gpui_notice)
        python = copy_worker(folder, args.python_runtime)
        if args.with_optix:
            copy_optix(folder, args.optix_build)
        verify_worker(folder, python)
        # Windows can keep freshly launched executables mapped during scanning.
        # Retry the atomic publication first. If a child is still locked, copy
        # the already verified bundle into a newly reserved output directory.
        for attempt in range(4):
            try:
                bundle.rename(output)
                break
            except PermissionError:
                if sys.platform != 'win32' or output.exists():
                    raise
                if attempt < 3:
                    time.sleep(0.4 * (attempt + 1))
                    continue
                output.mkdir(exist_ok=False)
                try:
                    shutil.copytree(bundle, output, dirs_exist_ok=True, symlinks=True)
                except BaseException:
                    shutil.rmtree(output)
                    raise
    print(output)


if __name__ == '__main__':
    main()
