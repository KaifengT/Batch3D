"""暗室心形投影仪：在 Batch3D 的 Script 面板选择此文件并点击 Run。

心形网格是唯一光源；白幕没有贴图或自发光。光沿 +X 穿过闭合双凸
玻璃透镜。物片倒放，幕布上得到正立的放大心形。场景单位可视作米。
当前路径追踪没有专用焦散采样，需等待较多样本。此处仅使用网格光源，
光源直接采样被玻璃阻挡，投影由折射路径形成；不用于精密光学仿真。

脚本会替换当前场景和视图照明。顶部参数可修改；控制窗支持调焦、
切换视角、关闭光源和把透镜折射率改为空气以对比成像。
"""

import numpy as np
import trimesh


# 光轴为 +X，Z 向上。保持 alpha=1，玻璃由 transmission 控制。
AXIS_HEIGHT = 1.15
CURVATURE_RADIUS = 0.90
LENS_RADIUS = 0.34
CLEAR_RADIUS = 0.30
EDGE_THICKNESS = 0.025
IOR = 1.50
OBJECT_DISTANCE = 1.45  # 心形平面到前表面顶点，不是到透镜中心
FOCUS_OFFSET = -0.45  # 相对近轴像面前移，实测减轻默认球面透镜的球差
HEART_WIDTH = 0.40
EMISSION_STRENGTH = 70.0
EMISSION_COLOR = [1.0, 0.30, 0.48]
SCREEN_WIDTH = 1.65
SCREEN_HEIGHT = 1.65
MAX_SAMPLES = 8192


def optical_layout():
    """两球面厚透镜的近轴 ABCD 矩阵，以约化角 n*theta 为第二坐标。

    参考：https://web.mit.edu/2.710/Fall06/2.710-wk3-b-ho.pdf
    再从后表面传播 v，使整个物面到像面的矩阵 B=0。
    """
    thickness = 2 * (CURVATURE_RADIUS - np.sqrt(
        CURVATURE_RADIUS ** 2 - LENS_RADIUS ** 2)) + EDGE_THICKNESS
    power = (IOR - 1.0) / CURVATURE_RADIUS
    surface = np.array([[1.0, 0.0], [-power, 1.0]])
    inside = np.array([[1.0, thickness / IOR], [0.0, 1.0]])
    lens = surface @ inside @ surface
    to_back = lens @ np.array([[1.0, OBJECT_DISTANCE], [0.0, 1.0]])
    image_distance = -to_back[0, 1] / to_back[1, 1]
    if image_distance <= 0:
        raise ValueError("物距过短：请把心形移到透镜焦点之外。")
    magnification = to_back[0, 0] + image_distance * to_back[1, 0]
    return dict(thickness=float(thickness), focal_length=float(-1 / lens[1, 0]),
                source_x=float(-thickness / 2 - OBJECT_DISTANCE),
                paraxial_screen_x=float(thickness / 2 + image_distance),
                screen_x=float(thickness / 2 + image_distance + FOCUS_OFFSET),
                magnification=float(magnification))


def finish(mesh, color, roughness=0.8, metallic=0.0, **rt):
    mesh.visual.material = trimesh.visual.material.PBRMaterial(
        baseColorFactor=np.array([*color, 255], dtype=np.uint8),
        roughnessFactor=roughness, metallicFactor=metallic,
        alphaMode="OPAQUE", doubleSided=False)
    mesh.metadata["b3d_rt_material"] = dict(
        roughness=roughness, metallic=metallic, **rt)
    return mesh


def box(center, extents, color=(12, 14, 18), **kwargs):
    mesh = trimesh.creation.box(extents=extents)
    mesh.apply_translation(center)
    return finish(mesh, color, **kwargs)


def tube(x0, x1, inner, outer, color=(15, 17, 21)):
    """沿 X 的闭合环形遮光筒，不依赖额外三角剖分包。"""
    count = 192
    angle = np.arange(count) * (2 * np.pi / count)
    rings = [(x0, inner), (x0, outer), (x1, outer), (x1, inner)]
    vertices = [[x, r * np.cos(t), AXIS_HEIGHT + r * np.sin(t)]
                for x, r in rings for t in angle]
    faces = []
    for ring in range(4):
        for j in range(count):
            a, b = ring * count + j, ring * count + (j + 1) % count
            c = ((ring + 1) % 4) * count + (j + 1) % count
            d = ((ring + 1) % 4) * count + j
            faces.extend(((a, b, c), (a, c, d)))
    mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
    return finish(mesh, color)


def heart_source(x):
    # 该轮廓关于原点星形，用扇形剖分可保留上方凹口。
    t = np.linspace(0, 2 * np.pi, 256, endpoint=False)
    y = 16 * np.sin(t) ** 3
    z = 13 * np.cos(t) - 5 * np.cos(2*t) - 2 * np.cos(3*t) - np.cos(4*t)
    z -= (z.min() + z.max()) / 2
    scale = HEART_WIDTH / 32
    # 两横向坐标反转：让实像心形朝上。
    contour = np.column_stack((np.full_like(y, x), -scale*y,
                               AXIS_HEIGHT - scale*z))
    vertices = np.vstack(([x, 0, AXIS_HEIGHT], contour))
    faces = np.array([[0, j + 1, (j + 1) % len(t) + 1] for j in range(len(t))])
    mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
    if mesh.face_normals[:, 0].mean() < 0:
        mesh.faces = mesh.faces[:, ::-1].copy()
    return finish(mesh, (255, 70, 115), emission_color=EMISSION_COLOR,
                  emission_strength=EMISSION_STRENGTH)


def glass_lens(thickness):
    """闭合双凸球面实体；加密曲面，边缘由光阑遮住，避免边缘法线干扰。"""
    segments, radial_steps = 192, 48
    vertices, faces = [], []
    angle = np.arange(segments) * 2 * np.pi / segments
    for sign in (-1, 1):
        offset = len(vertices)
        first_face = len(faces)
        vertices.append([sign * thickness / 2, 0, AXIS_HEIGHT])
        for r in np.linspace(LENS_RADIUS / radial_steps, LENS_RADIUS, radial_steps):
            sag = CURVATURE_RADIUS - np.sqrt(CURVATURE_RADIUS**2 - r*r)
            vertices.extend([[sign * (thickness/2 - sag), r*np.cos(t),
                              AXIS_HEIGHT + r*np.sin(t)] for t in angle])
        for j in range(segments):
            faces.append([offset, offset+1+j, offset+1+(j+1) % segments])
        for ring in range(radial_steps - 1):
            start = offset + 1 + ring * segments
            for j in range(segments):
                a, b = start+j, start+(j+1) % segments
                faces.extend(((a, a+segments, b+segments), (a, b+segments, b)))
        if sign < 0:
            faces[first_face:] = [tuple(reversed(face)) for face in faces[first_face:]]
    surface_count = 1 + segments * radial_steps
    rim = 1 + segments * (radial_steps - 1)
    for j in range(segments):
        a, b = rim+j, rim+(j+1) % segments
        faces.extend(((a, b, b+surface_count), (a, b+surface_count, a+surface_count)))
    mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
    return finish(mesh, (255, 255, 255), roughness=0.0,
                  transmission=1.0, ior=IOR)


def build_scene():
    layout = optical_layout()
    sx, back, half = layout["screen_x"], layout["source_x"], layout["thickness"] / 2
    screen = box((sx + .025, 0, AXIS_HEIGHT), (.05, SCREEN_WIDTH, SCREEN_HEIGHT),
                 (235, 235, 235), roughness=1.0)
    scene = {
        "projector": {
            "heart_emitter": heart_source(back),
            "glass_lens": glass_lens(layout["thickness"]),
            "lens_mount": tube(-half-.015, half+.015, CLEAR_RADIUS, .40),
            "barrel": tube(back-.025, -half-.016, .36, .40),
            "back_cover": box((back-.045, 0, AXIS_HEIGHT), (.035, .80, .80)),
            "pedestal": box(((back-half)/2, 0, .34), (.8, .62, .68)),
        },
        "screen": {
            "diffuse_cloth": screen,
            "frame": box((sx+.07, 0, AXIS_HEIGHT), (.06, SCREEN_WIDTH+.12, SCREEN_HEIGHT+.12)),
            "left_leg": box((sx+.08, -.66, .30), (.10, .07, .60)),
            "right_leg": box((sx+.08, .66, .30), (.10, .07, .60)),
        },
        "darkroom": {
            "floor": box(((back+sx)/2, 0, -.06), (sx-back+2, 5, .12), (18, 19, 23)),
            "back_wall": box((sx+1.2, 0, 1.7), (.10, 5, 3.4), (9, 10, 13)),
            "far_wall": box(((back+sx)/2, 2.5, 1.7), (sx-back+2, .10, 3.4), (9, 10, 13)),
        },
    }
    return scene


def view_transform(eye, target):
    """OpenGL 世界到相机变换，相机局部 -Z 为前方。"""
    eye, target = np.asarray(eye, float), np.asarray(target, float)
    backward = eye - target
    backward /= np.linalg.norm(backward)
    right = np.cross([0, 0, 1], backward)
    right /= np.linalg.norm(right)
    rotation = np.stack((right, np.cross(backward, right), backward))
    transform = np.eye(4)
    transform[:3, :3], transform[:3, 3] = rotation, -rotation @ eye
    return transform


def set_view(viewer, screen_only=False, source_only=False):
    sx = optical_layout()["screen_x"]
    eye = (sx-1.6, -.12, AXIS_HEIGHT+.06) if screen_only else (sx-1.2, -5.2, 3.0)
    target = (sx, 0, AXIS_HEIGHT) if screen_only else ((sx-1.2)/2, 0, .95)
    if source_only:
        source_x = optical_layout()["source_x"]
        eye, target = (source_x+.70, 0, AXIS_HEIGHT), (source_x, 0, AXIS_HEIGHT)
    viewer.GL.camera.setCameraTransform(view_transform(eye, target), isAnimated=False)
    viewer.GL.camera.setFOV(60 if screen_only else 45)
    viewer.GL.camera.setNear(.02)
    viewer.GL.camera.setFar(30)


def show_scene(viewer):
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QWidget, QVBoxLayout, QLabel, QPushButton, QSlider, QCheckBox

    viewer.updateObj(build_scene())
    viewer.GL.setFlatShading(False)
    viewer.GL.setCameraPerspMode(0)
    viewer.GL.setAxisVisibility(False)
    viewer.GL.setGridVisibility(False)
    viewer.GL.setBackgroundColor((0, 0, 0, 1))
    viewer.GL.setPathTraceLighting(environment_enabled=False, environment_intensity=0.0,
        studio_enabled=False, preview_enabled=False, lights=[])
    viewer.GL.setPathTraceSettings(max_samples=MAX_SAMPLES, max_bounces=12,
                                   denoise=True, exposure=0.0)
    set_view(viewer, screen_only=True)
    viewer.GL.setRenderEngine("pathtrace")

    panel = QWidget()
    panel.setWindowTitle("心形投影仪 / Heart projector")
    panel.setMinimumWidth(330)
    ui = QVBoxLayout(panel)
    layout = optical_layout()
    info = QLabel(f"唯一光源：心形发光片\n厚透镜焦距 ≈ {layout['focal_length']:.3f}，"
                  f"幕布已向前校焦 {abs(FOCUS_OFFSET):.2f}\n"
                  "等待采样收敛；移动幕布可以观察离焦。\n"
                  "光路：心形物片 → 双凸透镜 → 白色幕布。")
    ui.addWidget(info)
    for text, closeup in (("全景", False), ("查看幕布", True)):
        button = QPushButton(text)
        button.clicked.connect(lambda checked=False, closeup=closeup: set_view(viewer, closeup))
        ui.addWidget(button)
    source_button = QPushButton("查看心形光源（倒置物片）")
    source_button.clicked.connect(lambda: set_view(viewer, source_only=True))
    ui.addWidget(source_button)
    focus_label = QLabel("幕布偏移（相对默认焦点）：0.00")
    ui.addWidget(focus_label)
    focus = QSlider(Qt.Horizontal)
    focus.setRange(-70, 70)
    focus.setValue(0)
    # 仅松开时重置累积，避免拖动期间不断重建。
    focus.setTracking(False)
    def move_screen(value):
        offset = value / 100
        matrix = np.eye(4)
        matrix[0, 3] = offset
        for name in ("diffuse_cloth", "frame", "left_leg", "right_leg"):
            viewer.setObjTransform(("screen", name), matrix)
        focus_label.setText(f"幕布偏移（相对默认焦点）：{offset:+.2f}")
    focus.valueChanged.connect(move_screen)
    ui.addWidget(focus)
    reset = QPushButton("恢复默认焦点")
    reset.clicked.connect(lambda: focus.setValue(0))
    ui.addWidget(reset)
    light = QCheckBox("心形光源")
    light.setChecked(True)
    light.toggled.connect(lambda on: viewer.setObjectProps(("projector", "heart_emitter"),
        {"rt_material": {"emission_strength": EMISSION_STRENGTH if on else 0.0}}))
    ui.addWidget(light)
    lens = QCheckBox("透镜折射（取消后 IOR=1，观察失去聚焦）")
    lens.setChecked(True)
    lens.toggled.connect(lambda on: viewer.setObjectProps(("projector", "glass_lens"),
        {"rt_material": {"ior": IOR if on else 1.0}}))
    ui.addWidget(lens)
    panel.show()
    print("Heart projector:", layout)
    print("RTX 状态:", viewer.GL.getRenderEngineStatus())
    return panel  # 脚本顶层持有引用，避免 Qt 窗口被回收。


if __name__ == "__script__":
    projector_panel = show_scene(b3d)  # Batch3D 注入当前实例，无需另开应用。
elif __name__ == "__main__":
    print("请在 Batch3D 的 Script 面板运行此脚本。")
    print("Optical layout:", optical_layout())
