"""普通渲染 / OptiX 路径追踪对照场景。

在 Batch3D 中运行，设置菜单可随时切换普通 / 光线追踪。
也可保存场景：python example/example_13_raytracing.py --save raytracing.pkl
玻璃是闭合实体，alpha=1；点、线、轴作为光栅辅助层叠加。
"""

import argparse
import pickle
from pathlib import Path

import numpy as np
from PIL import Image
import trimesh


GLASS = {"transmission": 1.0, "ior": 1.5, "roughness": 0.05, "metallic": 0.0}


def material(color, metallic=0.0, roughness=0.55):
    return trimesh.visual.material.PBRMaterial(
        baseColorFactor=np.array(color, dtype=np.uint8),
        metallicFactor=metallic, roughnessFactor=roughness, alphaMode="OPAQUE")


def ball(center, color, metallic=0.0, roughness=0.55, rt_material=None):
    mesh = trimesh.creation.icosphere(subdivisions=3, radius=0.65)
    mesh.apply_translation(center)
    mesh.visual.material = material(color, metallic, roughness)
    if rt_material is not None:
        mesh.metadata["b3d_rt_material"] = dict(rt_material)
    return mesh


def textured_box():
    box = trimesh.creation.box(extents=(1.15, 1.15, 1.3))
    # Separate face vertices so every side has independent UV coordinates.
    vertices = box.vertices[box.faces].reshape(-1, 3)
    faces = np.arange(len(vertices)).reshape(-1, 3)
    mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
    uv = np.tile(np.array([[0, 0], [1, 0], [1, 1],
                          [0, 0], [1, 1], [0, 1]], dtype=np.float32), (6, 1))
    y, x = np.indices((128, 128))
    checks = ((x // 16 + y // 16) % 2).astype(bool)
    pixels = np.empty((128, 128, 3), dtype=np.uint8)
    pixels[checks] = [235, 120, 48]
    pixels[~checks] = [238, 235, 220]
    pbr = material([255, 255, 255, 255], roughness=0.65)
    pbr.baseColorTexture = Image.fromarray(pixels)
    mesh.visual = trimesh.visual.TextureVisuals(uv=uv, material=pbr)
    mesh.apply_translation((2.4, 0.0, 0.65))
    return mesh


def build_scene():
    ground = trimesh.creation.box(extents=(9.0, 5.5, 0.16))
    ground.apply_translation((0.0, 0.0, -0.08))
    ground.visual.material = material([190, 193, 198, 255], roughness=0.8)
    # This colored mesh also demonstrates the dictionary rt_material route.
    marker = trimesh.creation.box(extents=(0.35, 0.35, 0.8))
    marker.apply_translation((0.8, 0.95, 0.4))
    marker_vertices = np.column_stack((marker.vertices,
                        np.tile([0.15, 0.35, 0.95], (len(marker.vertices), 1))))
    rng = np.random.default_rng(13)
    points = rng.uniform([-3.1, -1.25, 0.15], [3.1, -0.85, 0.4], (120, 3))
    return {
        "materials": {
            "diffuse": ball((-2.4, 0.0, 0.65), [200, 75, 60, 255], roughness=0.8),
            "metal": ball((-0.8, 0.0, 0.65), [225, 177, 80, 255], metallic=1.0, roughness=0.16),
            "glass": ball((0.8, 0.0, 0.65), [245, 252, 255, 255], rt_material=GLASS),
            "textured_box": textured_box(),
            "marker_behind_glass": {"vertex": marker_vertices, "face": marker.faces.copy(),
                                    "rt_material": {"roughness": 0.4}},
            "ground": ground,
        },
        "raster_helpers": {
            "line_#30B5FF": np.array([[[-3.3, 0.0, 0.7], [3.3, 0.0, 0.7]],
                                      [[-3.3, -1.6, 0.02], [3.3, -1.6, 0.02]]], dtype=np.float32),
            "points_#FFE040": points.astype(np.float32),
        },
    }


def show_scene(viewer):
    viewer.add(build_scene())
    viewer.GL.camera.setCamera(azimuth=90, elevation=-24, distance=9.5,
                               lookatPoint=np.array([0.0, 0.0, 0.5]))
    viewer.GL.setPathTraceSettings(max_samples=256, max_bounces=8, denoise=True, exposure=0.0)
    viewer.GL.setPathTraceLighting(
        environment_color=[1.0, 247 / 255, 230 / 255], environment_intensity=0.55,
        studio_enabled=True,
        point_lights=[{
            "name": "暖色补光", "position": [-1.5, -3.0, 3.8],
            "color": [1.0, 0.78, 0.55], "intensity": 18.0,
            "radius": 0.35, "enabled": True,
        }],
    )
    viewer.GL.setRenderEngine("pathtrace")
    print("光线追踪请求已提交；设置菜单和画面状态显示实际引擎、进度及回退原因。")


if __name__ == "__script__":
    show_scene(b3d)  # Batch3D injects its active viewer into the script namespace.
elif __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save", type=Path, default=Path("raytracing.pkl"))
    destination = parser.parse_args().save
    with destination.open("wb") as stream:
        pickle.dump(build_scene(), stream, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"Saved ray tracing scene to {destination.resolve()}")
