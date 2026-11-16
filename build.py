# build.py
import os
import subprocess
import sys
import shutil
import argparse
from pathlib import Path

def validate_optix_artifacts():
    """Require the extension built for this interpreter before an RTX package."""
    import importlib.machinery
    glw = Path(__file__).resolve().parent / 'glw'
    binaries = [glw / ('_optix' + suffix)
                for suffix in importlib.machinery.EXTENSION_SUFFIXES]
    binary = next((file for file in binaries if file.is_file()), None)
    if binary is None or not (glw / 'optix' / 'pathtracer.ptx').is_file():
        raise RuntimeError('Build the optional renderer first: python tools/build_optix.py')
    return binary


def checked_output_path(path, dist_root):
    """Keep staging and cleanup inside the real distribution directory."""
    target = path.resolve()
    if not target.is_relative_to(dist_root) or target == dist_root or path.is_symlink():
        raise RuntimeError(f'Unsafe build output directory: {path}')
    return path


def compile_app(with_optix=False):
    if with_optix:
        validate_optix_artifacts()
    print(sys.executable)
    cmd = [
        sys.executable,
        "-m" ,
        "nuitka",
        "--standalone",
        "--show-progress",
        "--windows-console-mode=attach",

        "--nofollow-import-to=PySide6.QtPdf",
        "--nofollow-import-to=PySide6.QtNetwork",

        "--include-module=PySide6.QtWidgets",
        "--include-module=PySide6.QtCore",
        "--include-module=PySide6.QtGui",
        "--include-module=numpy.core",
        "--include-package=OpenGL_accelerate",

        "--follow-import-to=OpenGL_accelerate",

        "--enable-plugin=pyside6",

        "--windows-icon-from-ico=icon.ico",
        "Batch3D.py"
    ]
    # The extension is loaded lazily at runtime; include it explicitly so
    # Nuitka also discovers its non-driver runtime dependencies.
    if with_optix:
        cmd.insert(-1, '--include-module=glw._optix')
    return subprocess.run(cmd)
    

def post_build_copy(with_optix=False):
    optix_binary = validate_optix_artifacts() if with_optix else None
    dist_dir = "Batch3D.dist"
    if not os.path.exists(dist_dir):
        print(f"Warning: Output directory '{dist_dir}' not found. Build might have skipped or failed.")
        return

    # Never follow a redirected output directory when replacing staged files.
    workspace = Path.cwd().resolve()
    dist_root = Path(dist_dir).resolve()
    if dist_root != workspace / dist_dir or Path(dist_dir).is_symlink():
        raise RuntimeError('Build output must be Batch3D.dist directly inside the workspace')

    files_to_copy = [
        "ui",
        "example",
        "glw",
        "trimesh",
        "README.md",
        "icon.ico",
        "b3d.pyi",
    ]
    
    print(f"\n[Post-Build] Copying additional files to {dist_dir}...")
    for item in files_to_copy:
        src = os.path.abspath(item)
        dst = os.path.join(os.path.abspath(dist_dir), item)
        
        if not os.path.exists(src):
            print(f"  [Skip] Source not found: {item}")
            continue
            
        try:
            if os.path.isdir(src):
                if os.path.exists(dst):
                    checked_output_path(Path(dst), dist_root)
                    if item == 'glw':
                        # Merge resources without deleting Nuitka's extension
                        # modules and dependency DLLs. Reject redirected children
                        # before copytree can follow them while overwriting files.
                        for child in Path(dst).rglob('*'):
                            checked_output_path(child, dist_root)
                    else:
                        shutil.rmtree(dst)
                ignored = ['__pycache__']
                if item == 'glw' and not with_optix:
                    ignored.extend(['_optix*.pyd', 'optix'])
                    for binary in Path(dst).glob('_optix*.pyd'):
                        checked_output_path(binary, dist_root).unlink()
                    optix_dir = Path(dst) / 'optix'
                    if optix_dir.exists():
                        shutil.rmtree(checked_output_path(optix_dir, dist_root))
                shutil.copytree(src, dst, ignore=shutil.ignore_patterns(*ignored),
                                dirs_exist_ok=(item == 'glw'))
                if item == 'glw' and with_optix:
                    # CPython accepts ABI suffixes, but Nuitka's Windows loader
                    # looks for this exact filename. Keep it paired with the PTX
                    # copied above, including when repairing an existing dist.
                    binary_dst = checked_output_path(Path(dst) / '_optix.pyd', dist_root)
                    shutil.copy2(optix_binary, binary_dst)
                print(f"  [Dir ] Copied {item}")
            else:
                dst_folder = os.path.dirname(dst)
                if not os.path.exists(dst_folder):
                    os.makedirs(dst_folder)
                shutil.copy2(src, dst)
                print(f"  [File] Copied {item}")
        except Exception as e:
            print(f"  [Error] Failed to copy {item}: {e}")
            raise
    print("[Post-Build] Finished.\n")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Build Batch3D, optionally including its RTX renderer.')
    parser.add_argument('--with-optix', action='store_true', help='Include the prebuilt optional OptiX backend')
    args = parser.parse_args()
    result = compile_app(with_optix=args.with_optix)
    if result.returncode:
        raise SystemExit(result.returncode)
    post_build_copy(with_optix=args.with_optix)
