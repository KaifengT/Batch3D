# Batch3D workspace format

## Files, groups and geometry

A pickle workspace has a dictionary at its root. Use `.pkl` so it appears in the desktop file list. The Python reader also accepts the legacy `.pickle` and `.cug` extensions. Use `np.save("scene.npy", scene)` for a dictionary or a single array, or `np.savez("scene.npz", **scene)` for named entries. Give segments and boxes explicit leaf names in a dictionary or archive, since a standalone NPY array gets the name `numpy file`. The desktop can also open PLY, OBJ, STL, XYZ, PCD, glTF, and GLB directly.

Preserve the user's object hierarchy. A dictionary with both exact keys `vertex` and `face` is a mesh. A dictionary whose own key contains `camera` (case-insensitive) and which has an intrinsic field is a camera. Other dictionaries are groups. A group can contain more groups and non-geometry metadata.

| Geometry | Representation |
| --- | --- |
| Point cloud | A numeric array of shape `(N, C)` or `(..., N, C)`, with `C` equal to 3 (XYZ), 6 (XYZ+RGB), or 7 (XYZ+RGBA). A `trimesh.PointCloud` also carries positions and vertex colors. |
| Independent segments | A leaf name containing lowercase `line` and an array ending in `(2, C)`. The two rows are the start and end. To draw a connected path, pair successive points as in the skill's saved scene example. |
| Bounding boxes | A leaf name containing lowercase `bbox` and an array ending in `(8, C)`. Order corners cyclically around one face, then in the same order on the opposite face. Corners 0–3 connect respectively to 4–7. |
| Coordinate axes | An array ending in `(4, 4)`. Each transform's translation column locates its origin and the three basis columns give its axes. Scale the upper-left 3×3 block to change axis length. |
| Mesh | A `trimesh.Trimesh`, a `trimesh.Scene`, or a dictionary with `vertex` and `face`. Use trimesh for UVs, textures, or PBR source materials. |

Use finite coordinates and float RGB(A) channels in [0, 1] for embedded geometry colors. Use a plain key by default. For a requested uniform array color append `#RRGGBB` or `#RRGGBBAA`. Append `&` and a positive number for point size or line width, e.g. `path_line_#20A0FF_&3`. Styling comes from the leaf key, and per-vertex colors take precedence. The desktop's **Render → Line arrows** switch controls arrowheads for all line objects.

## Mesh attributes and materials

For a vertex/face dictionary use integer triangle indices and one row per vertex. The accepted row layouts are XYZ (3 columns), XYZ+RGB (6), XYZ+RGBA (7), XYZ+RGB+normal (9), and XYZ+RGBA+normal (10). Indices address the corresponding vertex array.

An optional `rt_material` dictionary on the mesh supplies ray-tracing overrides. For trimesh, put the same dictionary in `mesh.metadata["b3d_rt_material"]`. Omit a field to inherit the source material. Explicit zero is meaningful.

| RT field | Accepted values |
| --- | --- |
| `base_color`, `emission_color` | Three sRGB channels, each in [0, 1] |
| `roughness`, `metallic`, `glossiness`, `transmission` | [0, 1] |
| `ior` | [1, 3] |
| `emission_strength` | Nonnegative finite float32 |

For example, use `{"vertex": vertices, "face": faces, "rt_material": {"emission_color": [1, 0.4, 0], "emission_strength": 3}}` for an emissive triangle mesh. For source PBR transparency use a `trimesh.visual.material.PBRMaterial` on the mesh visual with `alphaMode="BLEND"` and an RGBA `baseColorFactor`. For textures, supply UVs alongside the material. Users can edit mesh overrides from the sidebar's **Materials** panel.

## Calibrated cameras

Each calibrated camera has its own dictionary, e.g. `scene["camera_main"]`.

| Field | Value |
| --- | --- |
| `intrinsic` or `intrinsics` | 3×3 pixel calibration matrix with rows `[fx, 0, cx]`, `[0, fy, cy]`, `[0, 0, 1]` and positive focal lengths. |
| `extrinsic` or `extrinsics` | 4×4 OpenGL world-to-camera matrix, identity by default. Use an orthonormal rotation with determinant +1 and final row `[0, 0, 0, 1]`. |
| `resolution` | `[height, width]` in pixels. Supply it when the principal point is off-center, especially if no image is provided. |
| `image` | Optional background image. An H×W×3 RGB or H×W×4 RGBA uint8 array is a portable choice. |
| `depth` | Positive finite distance of the image plane in scene units, default 2. For an overlaid model, place the image plane behind the geometry you want to see. |

Batch3D camera-local axes are +X right, +Y up, looking along −Z. With world coordinates held fixed, first express the source extrinsic as a 4×4 **world-to-camera, column-vector** matrix. Invert a camera-to-world pose first. Transpose a row-vector transform such as a PyTorch3D world-to-view matrix before applying the matching conversion below.

| Source camera axes | Batch3D world-to-camera matrix |
| --- | --- |
| OpenGL (+X right, +Y up, −Z forward) | `world_to_camera` |
| OpenCV (+X right, +Y down, +Z forward) | `np.diag([1, -1, -1, 1]) @ world_to_camera` |
| PyTorch3D (+X left, +Y up, +Z forward) | `np.diag([-1, 1, -1, 1]) @ world_to_camera` |

## Batch axes

The **Batch slicer** can select axes of individual objects. For a point array shaped `(T, N, 3)`, either the time or point axis can be selected. For segments shaped `(T, L, 2, 3)`, the time and segment axes are selectable, while endpoint pairs stay together. Boxes keep their eight corners, and transforms keep their 4×4 matrices. Numbered siblings such as `frame001`, `frame002` can also be selected together by suffix.

For a sliceable mesh use vertices shaped `(..., N, C)` and shared faces shaped `(M, 3)`, or matching per-batch faces shaped `(..., M, 3)`. Use local indices from 0 to N−1 for each mesh. Store multiple calibrated cameras under distinct keys. The script command `scene.slice` addresses the legacy first-axis batch index, with −1 for the full scene. Use the Batch slicer for selective multi-axis slicing.
