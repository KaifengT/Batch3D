**[Englich](README.md), [Chinese](README_zh.md)**

# Batch3D
一款用于批量查看本地或远程3D数据的工具。

![image](asset/cover1.png)

## 启动
### 安装依赖
首先，请确保安装了所有必需的依赖项：
```bash
pip install -r requirements.txt
```
### 启动程序
启动 Batch3D 的方法有以下两种：
1. 双击 `run.bat` 文件；
2. 在命令行中运行 `python Batch3D.py`。
### 打开目录及文件载入
1. 点击“打开本地文件夹”按钮或拖入文件夹/文件至窗口，文件名将会显示在右侧列表中。
2. 单击列表项或使用键盘的上下箭头快速切换文件。
3. 双击列表项可重新载入该文件。
### 远程服务器文件查看
1. 点击“打开远程文件夹”按钮，输入服务器的IP地址、用户名和密码等信息。
2. Batch3D 将连接到服务器并下载文件以供查看。

首次成功连接 SSH/SFTP 后，程序自动加密保存密码。下次选择相同的服务器、端口和用户名，留空密码框并点击「Connect Server」即可连接。输入新密码时，只有连接成功才会替换已保存的密码；「Forget Password」只删除当前账号的已存密码。保存的密码失效时会提示重新输入，网络中断不会删除密码。

密码通过 `cryptography` 的 Fernet 加密，程序自动生成独立随机密钥，不调用系统凭据管理器，也不需要手动生成 SSH 密钥。密钥 `ssh.key` 保存在程序根目录（源码运行时与 `Batch3D.py` 同目录，编译后与可执行文件同目录），不受启动时工作目录影响。密码密文 `ssh-passwords.enc` 和服务器公钥 `known_hosts` 保存在用户主目录的 `~/.batch3d/`。若旧的 `~/.batch3d/ssh.key` 存在，首次读取时自动复制到程序根目录，保留旧副本且不覆盖根目录已有密钥。普通 `ssh.config` 不保存密码。Windows 下 `~` 通常是 `C:\Users\你的用户名`；macOS/Linux 下是用户主目录。

首次成功的手动密码连接会信任并保存服务器身份；后续连接在发送密码前校验身份。服务器公钥变化会阻止连接，请先向管理员核实，再更新 `~/.batch3d/known_hosts` 或 SSH 的 `known_hosts`。不要随意删除身份记录后重新信任。

此方案用于避免配置文件直接暴露密码，无法防止同时取得密钥和密文的人解密。不要把这些文件提交到仓库或随安装包分发；POSIX 系统中新建目录/文件使用 0700/0600 权限。密钥丢失时需将原 `ssh.key` 恢复到程序根目录；若决定清空所有已存密码，可删除 `~/.batch3d/ssh-passwords.enc` 后重新连接。程序遇到密钥丢失或密文损坏不会自动覆盖原文件。

## 如何保存需要查看的数据
### 文件格式与组织
Batch3D 支持以下文件格式：`.pkl`, `.npy`, `.npz`, `.ply`, `.obj`, `.stl`等。

1. `.pkl`, `.npy`, `.npz` 文件应采用二进制形式保存字典类型数据，字典值建议使用 `numpy.ndarray` 或`dict`类。以下是一个示例：
```python
import pickle
import numpy as np
save_dt = {
    'pcd1_#00FF00': np.random.rand(100, 3),  # 点云
    'pcd2_#888888': np.random.rand(5, 100, 3),  # 点云
    'line1_#123456': np.random.rand(5, 100, 2, 3),  # 线段
    'bbox1_#123456': np.array([
        [[0, 0, 1],
        [0, 1, 1],
        [1, 1, 1],
        [1, 0, 1],
        
        [0, 0, 0],
        [0, 1, 0],
        [1, 1, 0],
        [1, 0, 0],]
        ]),  # 包围框
    'mesh': {
        'vertex': np.random.rand(233, 3), # 或(N, 6) (N, 7)
        'face':   np.random.randint(0, 233, size=(514, 3)),
    }
}
with open("test.pkl", 'wb') as f:
    pickle.dump(save_dt, f)
```
保存后，Batch3D 即可解析 `test.pkl` 文件。


### 数据维度
#### 维度与类型识别
对于 `.pkl`, `.npy`, `.npz` 文件，Batch3D 会自动根据数组的维度以及key中是否存在指定的标识符来确定如何显示：
1. 点云：`ndarray`，形状为 `(..., N, 3)`, `(..., N, 6)` 或 `(..., N, 7)`，其中 $N > 2$；
2. 线条：`ndarray`，键中需包含`line`字符串，形状为 `(..., 2, 3)`；
3. 包围框：`ndarray`，键中需包含`bbox`字符串形状为 `(..., 8, 3)`；
4. 齐次变换：`ndarray`，形状为 `(..., 4, 4)`；
5. 网格：`dict`，必须包含两个键：
    1. `vertex`，值为`ndarray`，形状为 `(N, 3)`, `(N, 6)` 或 `(N, 7)`，网格顶点xyz，xyzrgb或xyzrgba，
    2. `face`，值为`ndarray`，形状为 `(M, 3)`，网格顶点索引，整形。


其他类型的数据暂不支持。
#### 嵌套分组

`.pkl`、`.npy`、`.npz` 和 `b3d` API 均支持平铺字典与任意层级的嵌套字典。可以把相关对象放入同一组，不同组内允许使用相同的对象名：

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
    'metadata': {'description': '仅作说明，不参与显示'},
    'empty_group': {},
}
with open('nested_groups.pkl', 'wb') as stream:
    pickle.dump(scene, stream)

# 也可保存为：np.save('nested_groups.npy', scene)
#             np.savez('nested_groups.npz', **scene)
```

字典按以下规则识别：

- 同时包含精确键名 `vertex` 和 `face` 时，整个字典识别为一个 mesh。mesh 格式不变，`v` / `f` 不是别名，顶点和面数组也不会成为单独的树节点。
- 相机字典保留原有格式：其自身名称包含 `camera`，并提供内参字段。名为 `cameras`、但没有内参字段的字典仍作为组递归处理。
- 其他字典按组递归处理，缺少 `vertex` 或 `face` 不会触发 mesh 缺键警告。其中可显示的子对象仍会加载，空组和无意义内容会被静默忽略。

对象面板以可展开的树显示分组。点击组的眼睛按钮会覆盖所有后代的显隐状态；之后可以单独切换成员，父组会用橙色小圆点表示混合可见状态。再次显示整组时，之前单独隐藏的成员也会显示。`line`、`bbox`、颜色后缀及尺寸后缀只根据叶节点自身的键名识别，组名不会影响成员。

在 Batch3D 内运行的脚本中，使用原始字典键组成的 tuple 定位嵌套对象或子组：

```python
from b3d import b3d

b3d.updateObj(scene)
b3d.setObjectProps('group1', {'isShow': False})
b3d.setObjectProps(('group1', 'pcd1'), {'isShow': True})
b3d.setObjectProps('group1', {'isShow': True})
b3d.setObjectProps(('group2', 'nested'), {'isShow': False})
b3d.setObjTransform(('group2', 'mesh1'), np.eye(4, dtype=np.float32))
```

`b3d.add` / `addObj` 按顶层键合并：传入 `{'group1': new_group}` 会替换整个 `group1`，旧组中未包含在 `new_group` 的成员也会移除。若要保留其他成员，应复制原组并提交完整的修改后分组。`updateObj` 替换整个场景；`b3d.rm('group1')` 删除顶层组及其所有后代。`rm` 不接受用于删除嵌套成员的 tuple 路径。

参见 [嵌套分组演示脚本](example/example_12_nested_groups.py)，可直接在 Batch3D 内打开运行，也可在仓库根目录生成文件、校验和执行回归检查：

```powershell
.\b3d2\Scripts\python.exe example/example_12_nested_groups.py --save example/nested_groups.pkl
.\b3d2\Scripts\python.exe skill/batch3d/scripts/validate_batch3d_input.py example/nested_groups.pkl
.\b3d2\Scripts\python.exe -m unittest discover -s example -p test_nested_groups.py -v
```

使用其他环境时，将 `.\b3d2\Scripts\python.exe` 替换为对应的 Python 解释器即可。

#### 批次处理
对于 `.pkl`, `.npy`, `.npz` 文件，高维数据将被识别为批次数据，可进行切片分别显示。当切片选项设置为-1时，Batch3D 会将高维数据进行合并显示。若切片选项为其他值，Batch3D 将按第一个维度进行切片显示，其余维度合并显示。

切片会递归处理嵌套组中的数组叶节点，并保留分组结构。若某个非空数组的批次数较少，超出其范围时显示该数组的最后一批。mesh 和相机字典作为完整对象保留，不会单独切片其内部数组。

#### 颜色指定
对于 `.pkl`, `.npy`, `.npz`文件，可以通过在键名后添加 `'#HHHHHH'` 或 `'#HHHHHHHH'` 的16进制颜色代码来指定点云、线条、包围框的颜色。若未指定，系统将自动分配颜色。
对于点云和网格的顶点，还可以将每个点的颜色属性拼接为 `(x, y, z, r, g, b)` 或 `(x, y, z, r, g, b, a)`，即维度为 `(..., N, 6)` 或 `(..., N, 7)`。

### 用户自定义相机参数与图片投影

可以在 `.pkl`、`.npy`、`.npz` 的任意分组层级中保存相机标定参数。相机字典自身的 key 需包含 `camera`，且提供 `intrinsic` / `intrinsics` 内参字段。相机配置支持以下字段：

- `intrinsic`：必填，形状为 `(3, 3)` 的相机内参矩阵 `K`。
- `extrinsic`：可选，形状为 `(4, 4)` 的 OpenGL 风格 world-to-camera 外参矩阵。相机局部坐标系沿 `-Z` 方向观察。
- `resolution`：可选，形状为 `(height, width)` 的数组，用于设置相机输出区域和遮罩。
- `image`：可选，形状为 `(H, W, 3)` 的 RGB 图片。提供该字段后，图片会按照相机内外参投影到 3D 场景中，作为带纹理的背景平面。
- `depth`：可选，图片投影平面距离，默认值为 `2.0`。

相机矩阵会进行严格合法性检查。相机内参、外参和 resolution 不支持 batch-like 形式，必须分别使用精确的 `(3, 3)`、`(4, 4)` 和 `(2,)` 形状。

简单参考文件保存示例：

```python
import pickle
import numpy as np

height, width = 720, 1280

K = np.array([
    [900.0, 0.0, width / 2.0],
    [0.0, 900.0, height / 2.0],
    [0.0, 0.0, 1.0],
], dtype=np.float32)

# OpenGL 风格 world-to-camera 外参。
# 单位矩阵表示相机位于世界坐标原点，并朝 -Z 方向观察。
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

## 运行脚本
请参考 [example1](example\example_01_random_pcd.py)、[example2](example\example_02_trimesh_obj.py)、[example3](example\example_04_customize_ui.py) 和 [相机标定示例](example\example_09_camera_calibration_template.py) 等示例脚本。
