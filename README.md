**[English](README.md), [Chinese](README_zh.md)**

# Batch3D
A tool for batch viewing local or remote 3D data.

![image](asset/cover1.png)

## Launch
### Install Dependencies
First, ensure all required dependencies are installed:
```bash
pip install -r requirements.txt
```

### Start the Program
There are two methods to launch Batch3D:
- Double-click the run.bat file;
- Run python Batch3D.py in the command line.

### Open Directory and File Loading
1. Click the "Local Folder" button or drag a folder/file into the window. Filenames will appear in the right-side list.
2. Click list items or use the keyboard's up/down arrows to switch files quickly.
3. Double-click a list item to reload the file.

### View Remote Server Files
1. Click the "Remote Folder" button and enter the server’s IP address, username, password, and other information.
2. Batch3D will connect to the server and download files for viewing.

After a successful SSH/SFTP connection, Batch3D automatically encrypts and saves the password. For the same host, port and username, leave the password field blank and click **Connect Server** next time. A manually entered replacement is saved only after a successful connection. **Forget Password** removes only the selected account's password. Rejected saved passwords prompt for manual entry; network errors keep them intact.

Portable storage uses Fernet from `cryptography` with an automatically generated random key, without an OS credential manager or manual SSH key generation. The encryption key `ssh.key` lives in the application root, beside `Batch3D.py` when running from source or beside the packaged executable, independently of the working directory. The encrypted passwords `ssh-passwords.enc` and server public keys `known_hosts` remain under `~/.batch3d/`. An existing `~/.batch3d/ssh.key` is copied to the application root on first use; the previous copy is retained and an existing root key is never overwritten. The regular `ssh.config` contains no password. `~` refers to the user's home directory on Windows, macOS and Linux.

The first successful manual password login trusts and records the server's identity. Later connections verify it before sending a password. A changed host key blocks the connection: verify the change with the administrator before updating `~/.batch3d/known_hosts` or your SSH `known_hosts` file.

Anyone who obtains both the key and the encrypted vault can decrypt the passwords. Keep these files out of repositories and installation packages. New directories/files use 0700/0600 permissions on POSIX. If the key is lost, restore the original `ssh.key` to the application root; to intentionally reset all saved passwords, remove `~/.batch3d/ssh-passwords.enc` and reconnect. Missing keys or damaged ciphertext never trigger an automatic overwrite.

## How to Save Viewable Data

### File Formats and Organization

Batch3D supports the following formats: `.pkl`, `.npy`, `.npz`, `.ply`, `.obj`, `.stl` etc.

1. `.pkl`, `.npy`, `.npz` files should store dictionary-type data in binary format. Values should use `numpy.ndarray` or `dict` classes. Example:

```Python
import pickle
import numpy as np
save_dt = {
    'pcd1_#00FF00': np.random.rand(100, 3),  # Point cloud
    'pcd2_#888888': np.random.rand(5, 100, 3),  # Batched point cloud
    'pcd3': np.random.rand(5, 100, 6), # Batched point cloud with point-wise rgb color
    'pcd4': np.random.rand(5, 1, 4, 100, 7), # High-dim batched point cloud with point-wise rgba color
    'line1_#123456': np.random.rand(5, 100, 2, 3),  # Line segments. NOTE: for data visualization as lines, 'line' must be in the keys.
    'bbox1_#123456': np.array([
        [[0, 0, 1],
        [0, 1, 1],
        [1, 1, 1],
        [1, 0, 1],
        
        [0, 0, 0],
        [0, 1, 0],
        [1, 1, 0],
        [1, 0, 0],]
        ]),  # Bounding box, NOTE: for data visualization as bounding boxes, 'bbox' must be in the keys.
        # Vertex order:
        #      Z
        #      |
        #      0-----1
        #     /|    /|
        #    3-----2 |
        #    | |   | |
        #    | 4---|-5 ---> Y
        #    |/    |/
        #    7-----6
        #   /
        #  X 
    'mesh': {
        'vertex': np.random.rand(233, 3), # or (N, 6), (N, 7)
        'face':   np.random.randint(0, 233, size=(514, 3)),
    }
}
with open("test.pkl", 'wb') as f:
    pickle.dump(save_dt, f)
```
Batch3D can then parse the `test.pkl` file.


### Data Dimensions
#### Dimension and Type Recognition

For `.pkl`, `.npy`, `.npz` files, Batch3D automatically determines display methods based on array dimensions and key identifiers:

- Point Cloud: ndarray with shape `(..., N, 3)`, `(..., N, 6)` or `(..., N, 7)`，where $N > 2$；;

- Line: ndarray with keys containing `line` and shape `(..., 2, 3)`, `(..., 2, 6)` or `(..., 2, 7)`;

- Bounding Box: ndarray with keys containing `bbox` and shape `(..., 8, 3)`, `(..., 8, 6)` or `(..., 8, 7)`;

- Homogeneous Transformation: ndarray with shape `(..., 4, 4)`;

- Mesh: dict containing two keys:

    1. vertex: ndarray with shape `(N, 3)`, `(N, 6)`, or `(N, 7)` (mesh vertex xyz, xyzrgb, or xyzrgba);

    2. face: ndarray with shape `(M, 3)` (mesh vertex indices, integer type).

Other data types are currently unsupported.

#### Nested Groups

Flat scenes and nested dictionaries are both supported in `.pkl`, `.npy`, `.npz`, and the `b3d` API. Related objects can be grouped at any depth, and names may repeat in different groups:

```python
import pickle
import numpy as np

rng = np.random.default_rng(12)
points1 = rng.random((100, 3), dtype=np.float32)
points2 = rng.random((100, 3), dtype=np.float32) + [2, 0, 0]
vertices = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=np.float32)
faces = np.array([[0, 1, 2]], dtype=np.int32)
scene = {
    'group1': {'pcd1': points1, 'pcd2': points2},
    'group2': {
        'mesh1': {'vertex': vertices, 'face': faces},
        'nested': {'pcd1': points1 + [0, 0, 2]},
    },
    'metadata': {'description': 'Ignored by the viewer'},
    'empty_group': {},
}
with open('nested_groups.pkl', 'wb') as stream:
    pickle.dump(scene, stream)

# Alternatives: np.save('nested_groups.npy', scene)
#               np.savez('nested_groups.npz', **scene)
```

Dictionary recognition follows these rules:

- Both exact keys `vertex` and `face` make one mesh object. The mesh schema is unchanged; `v`/`f` are not aliases, and mesh arrays are not separate tree members.
- Camera entries retain their schema: their own name contains `camera` and they include an intrinsic field. A group named `cameras` without an intrinsic field is traversed as a group.
- Other dictionaries are traversed recursively. Missing `vertex` or `face` does not trigger a mesh warning. Supported children can still be displayed, while empty groups and non-geometry metadata are ignored quietly.

The object panel shows an expandable tree. Clicking a group's eye overwrites the visibility of all descendants. Members can then be toggled independently; an orange dot marks mixed visibility. Showing the group again shows every member, including ones hidden individually. Geometry type tags (`line`, `bbox`), color suffixes and size suffixes apply to the leaf key only; group names do not affect descendants.

Inside a Batch3D script, use a tuple of original dictionary keys to address a nested object or subgroup:

```python
from b3d import b3d

b3d.updateObj(scene)
b3d.setObjectProps('group1', {'isShow': False})
b3d.setObjectProps(('group1', 'pcd1'), {'isShow': True})
b3d.setObjectProps('group1', {'isShow': True})
b3d.setObjectProps(('group2', 'nested'), {'isShow': False})
b3d.setObjTransform(('group2', 'mesh1'), np.eye(4, dtype=np.float32))
```

`b3d.add`/`addObj` merge top-level entries: submitting `{'group1': new_group}` replaces all of `group1`, including removal of old children not in `new_group`. To retain siblings, copy the existing group and submit the full edited group. `updateObj` replaces the entire scene; `b3d.rm('group1')` removes a top-level group and all its descendants. `rm` does not accept tuple paths for removing a nested member.

See the [nested group demo](example/example_12_nested_groups.py), runnable inside Batch3D, or generate its file from the repository root:

```powershell
.\b3d2\Scripts\python.exe example/example_12_nested_groups.py --save example/nested_groups.pkl
.\b3d2\Scripts\python.exe skill/batch3d/scripts/validate_batch3d_input.py example/nested_groups.pkl
.\b3d2\Scripts\python.exe -m unittest discover -s example -p test_nested_groups.py -v
```

Use your Python interpreter in place of `.\b3d2\Scripts\python.exe` when using another environment.

#### Batch Processing

- For `.pkl`, `.npy`, `.npz` files: Higher-dimensional data is treated as batch data for sliced display. When the slice index is set to `-1`, Batch3D merges all dimensions for display. For other slice values, Batch3D slices the first dimension while merging the remaining dimensions.

Batch slicing also traverses nested groups and preserves their hierarchy. Shorter non-empty array leaves use their last batch when the selected index is out of range. Mesh and camera dictionaries remain atomic; their internal arrays are not sliced as independent objects.

#### Color Specification
For `.pkl`, `.npy`, `.npz` files, append `#HHHHHH` or `#HHHHHHHH` hexadecimal color codes to keys to specify colors for point clouds, lines, or bounding boxes. If unspecified, colors are automatically assigned.

For point clouds, lines, bounding boxes and mesh vertices, colors can also be embedded as `(x, y, z, r, g, b)` or `(x, y, z, r, g, b, a)` .

### Custom Camera Parameters and Image Projection

Camera calibration can be stored at any group depth as a dictionary whose own key contains `camera` and whose fields include `intrinsic`/`intrinsics`. The camera entry supports:

- `intrinsic`: required 3x3 camera intrinsic matrix `K`.
- `extrinsic`: optional 4x4 OpenGL-style world-to-camera matrix. The camera looks along local `-Z`.
- `resolution`: optional `(height, width)` array. This is used for the camera mask/output region.
- `image`: optional `(H, W, 3)` RGB image. If provided, it is projected into the 3D scene as a textured background plane.
- `depth`: optional image projection depth. Defaults to `2.0`.

Camera matrices are validated strictly. Batch-like camera intrinsics/extrinsics/resolution are not supported; use exactly `(3, 3)`, `(4, 4)`, and `(2,)`.

Simple reference file:

```Python
import pickle
import numpy as np

height, width = 720, 1280

K = np.array([
    [900.0, 0.0, width / 2.0],
    [0.0, 900.0, height / 2.0],
    [0.0, 0.0, 1.0],
], dtype=np.float32)

# OpenGL-style world-to-camera extrinsic.
# Identity means the camera is at the world origin and looks toward -Z.
T_world_to_camera = np.eye(4, dtype=np.float32)

points = np.random.rand(2000, 3).astype(np.float32)
points[:, :2] = points[:, :2] * 2.0 - 1.0
points[:, 2] = -np.random.uniform(1.0, 4.0, size=points.shape[0])

image = np.zeros((height, width, 3), dtype=np.uint8)
image[..., 0] = np.linspace(0, 255, width, dtype=np.uint8)[None, :]
image[..., 1] = np.linspace(0, 255, height, dtype=np.uint8)[:, None]
image[..., 2] = 128

save_dt = {
    "points_#00A2FFDD_&3": points,
    "camera_demo": {
        "intrinsic": K,
        "extrinsic": T_world_to_camera,
        "resolution": np.array([height, width], dtype=np.float32),
        "image": image,
        "depth": 4.0,
    },
}

with open("camera_projection_demo.pkl", "wb") as f:
    pickle.dump(save_dt, f)
```

## Run Scripts

Refer to example scripts in [example1](example\example_01_random_pcd.py), [example2](example\example_02_trimesh_obj.py), [example3](example\example_04_customize_ui.py), and [camera calibration example](example\example_09_camera_calibration_template.py).
