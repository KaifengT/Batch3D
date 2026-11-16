"""Build the optional Windows x64 OptiX backend without modifying the base install.

python -m pip install pybind11==2.13.6
python tools/build_optix.py --optix-root "C:/ProgramData/NVIDIA Corporation/OptiX SDK 9.0.0"
The SDK and CUDA compiler are build dependencies only. CUDA's driver DLL is supplied by NVIDIA.
"""
from __future__ import annotations
import argparse
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--optix-root', type=Path, default=os.environ.get('OPTIX_ROOT', 'C:/ProgramData/NVIDIA Corporation/OptiX SDK 9.0.0'))
    parser.add_argument('--cuda-root', type=Path, default=os.environ.get('CUDA_PATH'))
    parser.add_argument('--build-dir', type=Path)
    parser.add_argument('--pybind11-dir', type=Path, help='Directory containing pybind11Config.cmake')
    parser.add_argument('--cmake', default=shutil.which('cmake') or 'C:/Program Files/CMake/bin/cmake.exe')
    parser.add_argument('--no-install', action='store_true', help='Build only; do not copy the extension and PTX into glw')
    parser.add_argument('--config', choices=('Release', 'RelWithDebInfo'), default='Release')
    args = parser.parse_args()
    if platform.system() != 'Windows' or platform.architecture()[0] != '64bit' or sys.version_info[:2] != (3, 10):
        parser.error('Use the Windows x64 Python 3.10 interpreter used by Batch3D')
    repo = Path(__file__).resolve().parents[1]
    # Resolve user paths against the invoking shell's cwd before CMake treats
    # package/SDK paths as cache entries relative to its own directories.
    build = (args.build_dir or repo / 'native' / 'optix' / 'build').expanduser().resolve()
    args.optix_root = args.optix_root.expanduser().resolve()
    if args.cuda_root is not None:
        args.cuda_root = args.cuda_root.expanduser().resolve()
    if not (args.optix_root / 'include' / 'optix.h').is_file():
        parser.error('OptiX 9.0 SDK was not found; specify --optix-root')
    pybind_dir = args.pybind11_dir
    if pybind_dir is None:
        try:
            import pybind11
            pybind_dir = Path(pybind11.get_cmake_dir())
        except ImportError:
            local = build / 'python' / 'pybind11' / 'share' / 'cmake' / 'pybind11'
            if local.is_dir():
                pybind_dir = local
            else:
                parser.error('Install pybind11==2.13.6 into this interpreter, or supply --pybind11-dir')
    pybind_dir = pybind_dir.expanduser().resolve()
    if not any((pybind_dir / name).is_file() for name in ('pybind11Config.cmake', 'pybind11-config.cmake')):
        parser.error(f'pybind11 CMake configuration was not found in {pybind_dir}; '
                     'supply --pybind11-dir pointing to the directory containing pybind11Config.cmake')
    configure = [str(args.cmake), '-S', str(repo / 'native' / 'optix'), '-B', str(build),
                 '-G', 'Visual Studio 17 2022', '-A', 'x64',
                 f'-DPython_EXECUTABLE={sys.executable}', f'-DOPTIX_ROOT={args.optix_root}',
                 f'-Dpybind11_DIR={pybind_dir}', f'-DCMAKE_INSTALL_PREFIX={repo}']
    if args.cuda_root:
        configure.append(f'-DCUDAToolkit_ROOT={args.cuda_root}')
    subprocess.run(configure, check=True)
    subprocess.run([str(args.cmake), '--build', str(build), '--config', args.config, '--parallel'], check=True)
    if not args.no_install:
        subprocess.run([str(args.cmake), '--install', str(build), '--config', args.config], check=True)
        print('Installed glw._optix and glw/optix/pathtracer.ptx. Run the hardware smoke test before shipping.')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
