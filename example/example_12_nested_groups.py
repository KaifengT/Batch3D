"""Nested groups, dictionary meshes, and visibility regression scene.

Open this script in Batch3D and run it. In the object tree:
1. Hide group1, then show pcd1 alone: pcd2 must remain hidden.
2. Show group1: both pcd1 and pcd2 must become visible.
3. Hide group2: its mesh and every nested point cloud must disappear.
4. Change one child: only that child changes; parent checkboxes show a mixed state.
5. The two pcd1 entries are independent, and metadata produces no warnings.

Or save a file for the file browser without starting the GUI:
    python example/example_12_nested_groups.py --save example/nested_groups.pkl

Requires NumPy; the saved scene has no trimesh or GUI dependency.
"""

import argparse
import pickle
from pathlib import Path

import numpy as np


def build_scene():
    """Return deterministic geometry with three levels of dictionary groups."""
    rng = np.random.default_rng(12)
    left = rng.normal(0.0, 0.18, size=(600, 3)).astype(np.float32)
    left += np.array([-1.2, 0.0, 0.0], dtype=np.float32)
    right = rng.normal(0.0, 0.18, size=(600, 3)).astype(np.float32)
    right += np.array([1.2, 0.0, 0.0], dtype=np.float32)
    left_colors = np.broadcast_to([0.25, 0.65, 1.0], left.shape)
    right_colors = np.broadcast_to([1.0, 0.55, 0.2], right.shape)

    vertices = np.array([
        [-0.4, -0.4, 0.0],
        [0.4, -0.4, 0.0],
        [0.0, 0.4, 0.0],
        [0.0, 0.0, 0.8],
    ], dtype=np.float32)
    faces = np.array([
        [0, 2, 1], [0, 1, 3], [1, 2, 3], [2, 0, 3],
    ], dtype=np.int32)

    return {
        "group1": {
            "pcd1": np.concatenate([left, left_colors], axis=1).astype(np.float32),
            "pcd2": np.concatenate([right, right_colors], axis=1).astype(np.float32),
        },
        "group2": {
            # Both exact keys are present: this dictionary is ONE mesh object.
            "mesh1": {"vertex": vertices, "face": faces},
            "nested": {
                # Reusing a local object name in another group is supported.
                "pcd1": left + np.array([0.0, 0.0, 1.0], dtype=np.float32),
                # Only vertex is present: this is a GROUP, not a malformed mesh.
                "vertex_only_group": {
                    "vertex": right[::20] + np.array([0.0, 0.0, 1.0], dtype=np.float32),
                    "note": "Missing face is intentional and must not produce a warning.",
                },
            },
        },
        # Non-geometry leaves and empty groups should be ignored quietly.
        "metadata": {"description": "Nested dictionary demo", "version": 1},
        "partial_mesh_metadata": {"face": "No vertex, so this is metadata."},
        "empty_group": {},
    }


def save_scene(destination):
    destination = Path(destination)
    with destination.open("wb") as stream:
        pickle.dump(build_scene(), stream, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"Saved nested groups to {destination.resolve()}")


if __name__ == "__script__":
    # Batch3D supplies b3d in its script namespace.
    b3d.updateObj(build_scene())
    b3d.GL.camera.setCamera(distance=5.0)
elif __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save", type=Path, default=Path("nested_groups.pkl"),
                        help="Output file (default: nested_groups.pkl)")
    save_scene(parser.parse_args().save)
