# Batch3D 本地桌面查看器

Rust 实现桌面界面、场景、相机和 OpenGL 4.1 视口。界面组件和平台适配代码位于 `desktop/src/ui`。Python 子进程保留 NumPy、trimesh 与 Batch3D 的文件解析规则。Windows NVIDIA 机器可切换到 OptiX 路径追踪。macOS 使用 CGL 光栅后端。

## 运行

Windows 分发目录内双击 `batch3d-desktop.exe`。也可将文件或目录作为命令行参数传入。分发包携带独立的 Python 运行时。

从源码运行时，安装 Rust stable、系统 C/C++ 工具链（Windows 使用 Visual Studio C++ 与 Windows SDK，Mac 使用 Xcode 命令行工具）以及 Python 3.10 或 3.11。以下命令从 `Batch3D` 目录执行。

~~~powershell
python -m venv desktop/.venv
desktop/.venv/Scripts/python -m pip install -r desktop/data_service/requirements.txt
$env:BATCH3D_PYTHON = (Resolve-Path desktop/.venv/Scripts/python.exe).Path
cargo run --locked --release --manifest-path desktop/Cargo.toml -- example/mano_mesh.pkl
~~~

~~~sh
python3 -m venv desktop/.venv
desktop/.venv/bin/python -m pip install -r desktop/data_service/requirements.txt
BATCH3D_PYTHON="$PWD/desktop/.venv/bin/python" cargo run --locked --release --manifest-path desktop/Cargo.toml -- "example/Common fangtooth.glb"
~~~

## 查看和操作

- 第一次更改设置后，Batch3D 会在可执行文件旁创建 `settings.json`，之后自动保存并在启动时读取。配置包含相机投影、旋转模式、预设视图和镜头参数，以及显示模式、抗锯齿、光追和灯光等渲染选项。
- **Open file** 和 **Open folder** 会从上次使用的本地位置开始浏览。**Files → Remote** 会记住服务器、用户名、端口、远程目录、认证方式和私钥路径。密码和私钥口令输入框均使用掩码。私钥口令仅在本次运行中保留。开启 **Settings → Save SFTP password (plain text)** 后，密码会以明文写入 `settings.json`。该设置默认关闭，关闭后会移除文件中的密码，下次启动时密码框留空。
- 左侧栏分为 **Scene**、**Viewport** 和 **Advance**，右侧为 3D 视口。点击侧栏的 **Files**、**Objects**、**Render** 等工具可切换同一浮窗的内容。拖动标题栏可移动浮窗，拖动右下角可调整大小。关闭后从侧栏重新打开，会保留本次会话中的位置和大小。
- 侧栏底部的 **Settings** 可切换浅色、深色或跟随系统的界面模式，选择主题色，并调节 3D 视口的毛玻璃透明度。滑条越靠右，透出的背景越明显。外观设置即时生效并自动保存到 `settings.json`。
- **Settings → Behavior** 的 **Fit scene when opening a file** 默认开启，打开场景文件时将可见元素纳入画面。关闭后会保留当前相机位置。独立的 **Automatically snap to scene cameras** 默认开启，加载带标定相机的场景时会自动进入第一个相机视角。**Load first file when opening a folder** 默认关闭，打开本地文件夹时先列出文件供选择。开启后会按当前列表排序加载第一个支持的文件。开关设置会保存到 `settings.json`。
- **Settings** 底部依次显示 Batch3D 标志、当前版本和 GitHub 图标。点击 GitHub 图标可打开项目主页。每次启动会在后台检查 GitHub 的最新正式版。发现更新时，提示会保留到手动关闭，点 **View release** 可打开发布页。
- 3D 视口在日间模式下使用白色毛玻璃底色，夜间模式下使用压暗的场景背景色。降低毛玻璃透明度可让底色更实，设为 0% 时日间视口为纯白。PNG 导出与复制图像使用场景设置的背景色和透明度。
- **Files**、**Camera** 和 **Render** 中的分段选择器使用半透明轨道和实色高亮滑块。可直接点击选项，也可按住滑块拖动，松开后应用。文本输入框使用半透明底色，操作按钮使用透明底色。带文字的操作按钮在可用时显示圆角细边框，禁用时隐藏边框。
- 在 **Files → Local** 中点击 **Open file** 或 **Open folder**，也可直接拖入文件或目录。单独打开文件时，**Files → Local** 会列出同目录中可查看的文件，并选中指定文件。用上下方向键切换，点击当前文件可重新加载。
- 本地和 SFTP 文件列表均显示文件名、修改日期和大小。点击列标题排序，再次点击同一列可反转顺序。搜索框支持用 `*` 和 `?` 按名称筛选，旁边的环形箭头用于刷新目录。文件列表和视口的右键菜单使用半透明毛玻璃背景，菜单项没有边框。右键点击本地文件可复制路径、在文件管理器中定位或合并到当前场景。
- **Files → Remote** 支持通过 SFTP 使用 **Password** 或 **SSH Key** 登录。切换到 **SSH Key** 会扫描 `~/.ssh`，路径留空时自动尝试找到的私钥。点击 **Detected keys** 可选择扫描到的私钥，也可输入路径或点击 **Browse** 选择文件。在非根目录中，点击列表首行的 `..` 文件夹或工具栏的向上箭头即可返回上一级。首次连接时应核对显示的 SHA-256 主机指纹。下载模型及其引用资源时，服务器名称所在行切换为进度条、实时速度和红色取消图标。传输结束后，该行恢复显示服务器名称和断开按钮。
- 左键拖动旋转，中键、右键或 Shift + 左键拖动平移，滚轮缩放。单击对象可拾取。在 **Camera** 中，**Fit scene** 将整个场景纳入画面，有选区时按钮变为 **Focus selection**，将选中的对象一起纳入画面。
- 在 **Objects** 中，拖动点云或线段名称右侧的滑条可调节点大小或线宽，行末复选框控制对象或整组的可见性。点击组名可展开或折叠。
- 切换文件时，本次运行中调整过的点大小、线宽、可见性和已应用的 RT 材质会自动用于相同键路径的对象。例如，两个文件都含有 `Survey/Landmarks` 时，只需调一次点大小。退出软件后，这些对象设置即清除。
- 在对象树或视口中，**Ctrl + 单击** 加选，**Shift + 单击** 减选，**Ctrl+A** 全选。多选后可以一起切换可见性、调整所选点云的点大小或所选线段的线宽。**空格** 将旋转中心移到选中对象的包围盒中心，**F** 将选中对象一起纳入画面。
- **Files → Remote** 中，填写登录信息后按 **Enter** 连接。在地址框输入路径后按 **Enter** 跳转。列表获得焦点时，用 **↑ / ↓** 选择条目，**Home / End** 跳到首项或末项。选中文件会自动下载并打开，选中文件夹后按 **Enter** 进入，**Backspace** 返回上一级。
- **Ctrl+C** 将当前视口的 RGBA 图像复制到剪贴板，**Ctrl+O** 打开本地文件，**Ctrl+Shift+O** 打开文件夹，**Esc** 收起当前菜单或工具浮窗。文本框保留文字编辑快捷键。macOS 使用 **⌘** 作为对应的快捷键修饰键。
- 从侧栏打开 **Camera** 浮窗，可切换透视和正交投影，选择 **Orbit** 或 **Arcball** 旋转。选择 **±X、±Y、±Z** 会平滑转到以世界原点为中心的正交轴向视图，保持观察距离，允许平移和缩放。选择 **Free** 会恢复透视和自由旋转。双击视口或点击 **Reset camera** 可回到原版默认视角。
- 在网格模型表面单击右键可选择 **Set rotation center**。**Camera → Lens** 可拖动滑条实时调整垂直视场角，或输入精确的视场角和近远裁剪面后点击 **Apply lens**。**Render → Raster** 可设置显示模式、多重采样抗锯齿、平面着色和环境光遮蔽。滑条可直接拖动，数值框支持精确输入。近远裁剪面默认为 `0.01` 和 `1000`，加载场景、聚焦和切换相机时会保留当前值。光栅模式默认启用 **Double-sided faces**，关闭后按模型材质设置渲染。
- 网格随轴向视图切换平面。细网格先随距离淡出，粗网格延伸得更远，贴近网格平面观察时两者都会变淡。
- 开启自动吸附时，打开带标定信息的场景会进入第一台相机。**Camera** 浮窗中的 **Scene camera** 可手动切换相机，重复点击同一台可恢复原始构图。取景框按相机的原始像素尺寸显示，附带的参考照片可用于核对模型投影。
- 在相机画面上左键或中键拖动可二维平移，滚轮围绕光标缩放。相机外参保留，取景框及框外黑幕随画面移动和缩放。右键拖动退出观察并继续三维平移，**Default 3D** 恢复默认视角。
- 侧栏 **Viewport → Export image** 将当前视口保存为 PNG，**Copy image** 将含透明通道的图像复制到剪贴板。**Export depth** 导出 16 位灰度 PNG，每个像素保存以场景单位计的相机空间线性深度，背景为远裁剪距离。相机 2D 模式下，三种操作都取图像在视口内的可见区域。**Objects** 顶部的 **Clear scene** 可清空当前场景。
- 点击侧栏的 **File details**，可在浮窗中逐层查看当前文件的字段、数组形状、数据类型和数值预览。向上箭头返回上一级，左右箭头用于翻页。
- 打开侧栏的 **Batch slicer**，在顶部搜索框中选择数组或一组数字结尾的同前缀键，每次选择会添加一条轨道。组中有元素时显示切片条与索引滑条。拖动彩色编号手柄可以移动切片条，拖动维度块可以移动整条轨道，松手后吸附到列。对齐的可切维度参与切片，其余元素完整显示。
- 用索引旁的 **＋** 添加切片条，最多可设 5 条。点击手柄后，底部滑条控制对应编号和颜色的切片条；其他条保留各自的索引并同时生效。例如将两条分别对齐 **D1** 和 **D2**，即可查看点云的 `cloud[i, j, :, :]`。**−** 删除当前条并解除它的切片条件。当前条没有对齐可切维度时，底部滑条置灰。
- 例如，点云形状为 `B1 × B2 × N × 3` 时，点击 **D2** 可在 `0` 到 `B2−1` 之间切换。**D3** 可取同一编号的点，末尾的 XYZ 坐标需一起保留。把 `tglb*` 的 **Keys** 拖到 **D2** 下方，即可同步浏览两者。
- 滑条覆盖所选键组中检测到的最小至最大数字后缀。与数组对齐时，范围同时受数组维度限制。例如 `tglb2`、`tglb4` 可以从 2 逐步滑到 4。滑到 3 时会弹出警告，场景暂时隐藏这个键组，点云仍显示第 3 号切片。移除轨道会恢复对应元素，清空轨道会恢复完整场景。
- **Render → Line arrows** 统一控制所有线段的箭头。打开后可调整箭头大小，或让箭头随各自的线长缩放。
- 打开侧栏的 **Render**，点击 **Ray tracing** 切换到光追。拖动相机时使用光栅预览，停止后开始渐进采样。视口右上角的小圆环随采样进度填充，开始时淡入，完成后淡出。若回退到光栅模式，**Render** 面板会显示原因。光追和光栅共用 **Flat shading** 开关。**Sampling** 中可拖动滑条或直接输入采样数和反弹次数。点击 **Lighting** 在同一浮窗中编辑环境光，逐灯命名、启停并预览位置与方向，点击 **Apply lights** 提交。
- 点击左侧栏的 **Materials** 打开 **RT materials**，可编辑单个网格或批量编辑所选网格。空输入框会提示参数范围。清空已有值并点击 **Apply** 可恢复继承。多选时，标有 **Mixed** 的字段会保留各网格原有的值，直到你编辑该字段。**Base color** 和 **Emission color** 可输入三个 0 到 1 的 sRGB 分量，也可点击输入框右侧的调色盘选色，再点 **Apply** 应用。
- **Lighting** 中的环境光默认为 `#FFF7E6`（sRGB），强度为 `0.55`，可分别调整。无原始材质的网格默认使用暖白 `#FFF7E6`、粗糙度 `1.0`、光泽度 `0.1`、零发光强度和黑色发光值。光泽度控制介电高光强度，粗糙度控制高光扩散范围。

## Python 脚本和控制台

在侧栏选择 **Scripts → Open script** 后，本地 `.py` 文件会自动运行一次，脚本创建的控件会出现在同一浮窗中。点击 **Run script** 可以再次运行。点击 **Console** 可查看脚本和回调的 `print()` 输出、表达式结果及异常回溯。用 Enter 提交，方向键可查看命令历史。输入函数或循环时，按提示输入缩进的代码行，再提交一个空行结束代码块。

控制台和脚本共享变量、函数与导入。相同变量名以最后一次赋值为准。脚本执行和控件回调期间可用相对路径读取脚本同目录的文件。控制台以最近运行的脚本所在目录解析相对路径，`__file__` 指向该脚本。重新运行同一文件会刷新它的面板和事件订阅。**Reset session** 可停止正在运行的 Python 代码，并清空会话中的变量、脚本面板和脚本图元。脚本使用运行时所带的 Python 及已安装的依赖，应从可信来源运行。

可在 `example/example_15_rust_script_ui.py` 试用六类控件，在 `example/example_16_rust_measure.py` 试用视口拾取与距离测量。

### 用面板方法添加控件

运行脚本和打开控制台后都可直接使用内置的 `b3d`、`ui`、`app`。

~~~python
import numpy as np

panel = ui.panel("点云演示", id="points")
status = panel.label("等待生成")

def redraw():
    rng = np.random.default_rng(seed.value)
    b3d.add({"points_demo": rng.random((count.value, 3)) * scale.value})
    status.label = f"{note.value} · {count.value} 点"

panel.button("重新生成", redraw)
count = panel.slider("点数", 50, 500, value=250, step=50, on_change=lambda _: redraw())
scale = panel.number("缩放", min=0.1, max=10, value=1.0, step=0.1, on_change=lambda _: redraw())
seed = panel.number("随机种子", min=0, max=999, value=42)
note = panel.text("备注", value="示例")
panel.select("投影", ["perspective", "orthographic"], on_change=b3d.camera.projection)
panel.checkbox("显示网格", value=True,
               on_change=lambda on: app.command("renderer.settings", {"grid": on}))
redraw()
b3d.fit()
~~~

`button` 的回调无需参数。`select`、`checkbox`、`slider`、`number`、`text` 的回调接收一个新值。文本框与数值框可按 Enter 提交，也会在失去焦点时提交。控件句柄可修改 `label`、`value` 和 `enabled`，下拉框还可修改 `options`。在代码中赋值会更新界面，回调由用户操作触发。用句柄的 `remove()` 拆除控件，或通过 `panel.close()` 关闭面板。

`b3d.add({...})` 支持原有的 NumPy 点云、线段、包围盒、嵌套字典网格及 trimesh 模型。它向脚本图层添加或更新同名对象。用 `b3d.rm(name)` 删除对象，`b3d.updateObj(data)` 替换脚本图层，`b3d.clear()` 清空脚本图层。`b3d.getWorkspaceObj()` 可读回 Python 脚本图层中的原始数据。

### 组合布局，读取和控制桌面状态

用 `row`、`column` 将控件组合、嵌套，或先构建布局树，再通过 `ui.show()` 交给桌面渲染。

~~~python
controls = ui.row(
    ui.widget("button", "聚焦", on_click=b3d.fit),
    ui.widget("button", "俯视", on_click=lambda: app.command("camera.preset", "+Z")),
)
hint = ui.widget("label", "在视口中单击模型表面")
panel = ui.show("拾取工具", ui.column(controls, hint), id="pick")

def picked(event):
    x, y, z = event["position"]
    hint.label = f"{x:.3f}, {y:.3f}, {z:.3f}"

unsubscribe = app.on("viewport.pick", picked)
~~~

`app.state` 提供最新的文件路径、对象列表、选择项、批次、相机、渲染和面板状态。对象项包含 `id`、`name`、`path`、`visible`。`app.on()` 可订阅 `viewport.pick` 和 `scene.loaded`，返回的函数可取消订阅。拾取事件携带 `position` 三维世界坐标、`uv` 视口像素坐标和 `button` 鼠标按键。

用 `app.command(name, value)` 调用桌面开放的命令。

| 命令 | 参数 |
| --- | --- |
| `app.open`、`app.clear_scene` | 文件路径，或无参数清空场景 |
| `app.settings`、`app.console` | `True` 打开 Render 或 Console 浮窗，`False` 关闭对应浮窗 |
| `app.status` | 临时提示文本，传空字符串可清除当前脚本提示 |
| `camera.reset`、`camera.fit` | 无参数，聚焦也可传对象名 |
| `camera.projection`、`camera.preset` | `perspective` / `orthographic`，或预设 `+X`、`-X`、`+Y`、`-Y`、`+Z`、`-Z`、`free` |
| `camera.center`、`camera.set` | `[x, y, z]`，或含 `center`、`yaw`、`pitch`、`distance` 的字典，角度用度 |
| `camera.lens`、`camera.observe` | `[fov, near, far]`，或标定相机 ID |
| `scene.select`、`scene.visible` | 对象名，或 `{"name": ..., "visible": ...}` |
| `scene.slice` | 从 `0` 开始的批次下标，`-1` 显示全部 |
| `renderer.mode` | `raster`、`rt`、`color`、`shaded`、`normals`、`textured`、`ao`、`wireframe` |
| `renderer.settings` | 选项字典，如 `{"grid": False, "ssao": True}` 或 `{"max_samples": 128, "max_bounces": 8}` |
| `renderer.lighting` | 光追灯光字典，支持环境光颜色及强度、摄影棚补光和逐灯设置 |

`b3d.camera` 提供常用相机命令的快捷方法，`b3d.setObjTransform(name, matrix)` 接收 NumPy 4×4 矩阵，`b3d.setObjectProps(name, {"size": 8})` 可调整点大小或线宽。

原来用 `from b3d import b3d` 添加几何体的样例可继续使用，`if __name__ == "__script__":` 也仍可作为脚本入口。光追样例 `example_13_raytracing.py` 的 RT 渲染需在支持 OptiX 的 Windows 机器上运行。带 PySide 或 qfluentwidgets 的脚本需要把 Qt 控件及其信号连接改为这里的面板和回调。高级接口通过布局、状态、事件和命令操作主界面，当前覆盖上表中的功能。控制台可用脚本文本框收集输入。

## 数据与渲染接口

Python 支持 PKL、NPY、NPZ、PLY、OBJ、STL、PCD、XYZ、glTF 和 GLB。PKL 和带 Python 对象的 NumPy 文件采用原有反序列化行为，适用于可信来源的输入。服务保留原始工作区供切片，输入输出协议由 `data_service/service.py` 与 `src/scene.rs` 实现。请求经 UTF-8 JSON 行传输，几何和纹理写入带租期的二进制文件。Rust 验证形状及索引，读取映射并释放租期后，才提交场景。

Rust 的 `RenderBackend` 定义场景更新、绘制、拾取及状态接口。OpenGL 和可选的 OptiX 在专用渲染线程上工作。窗口读取最终 BGRA8 帧并交给 GPUI 合成。新的后端可以沿用 Python 协议、数据结构与上层窗口。

## 构建与分发

普通光栅构建只需要 Cargo。Windows 的可选 RT 插件需要 x64 MSVC、CMake、CUDA Toolkit 12.8 或更高兼容版本、OptiX SDK 9.0。可通过 `OPTIX_ROOT` 指定 SDK。以下命令构建并测试独立插件，然后打包带 RTX 的 Windows 版本。

~~~powershell
cmake -S native/optix -B native/optix/build/rust-only -A x64 -DB3D_BUILD_DESKTOP_SMOKE=ON
cmake --build native/optix/build/rust-only --config Release
ctest --test-dir native/optix/build/rust-only -C Release --output-on-failure
desktop/.venv/Scripts/python desktop/package.py --output dist/Batch3D --with-optix
~~~

打包仅光栅版本时可直接执行最后一条命令并省略 `--with-optix`。源码调试时，`BATCH3D_OPTIX_DIR` 可指向同时含有 `batch3d_optix.dll` 和 `pathtracer.ptx` 的目录。macOS 需在本机执行打包，并提供与打包解释器版本和架构一致的可重定位 CPython 安装目录。

~~~sh
desktop/.venv/bin/python desktop/package.py --output dist/Batch3D.app --python-runtime /path/to/relocatable-python
~~~

## 验证

~~~powershell
desktop/.venv/Scripts/python -m unittest discover -s desktop/data_service -p test_service.py -v
cargo test --locked --manifest-path desktop/Cargo.toml --workspace
~~~

设置 `BATCH3D_PYTHON` 后可运行真实文件的跨进程测试。Windows RTX 机器在设置 `BATCH3D_OPTIX_DIR` 后可运行带 CUDA / OpenGL 合成的测试。

~~~powershell
cargo test --locked --manifest-path desktop/Cargo.toml -p batch3d-desktop scene::tests -- --ignored
cargo test --locked --manifest-path desktop/Cargo.toml -p batch3d-renderer real_optix_composited_frame -- --ignored
~~~

Mac 真机验收包括在 Retina 屏幕打开带纹理 GLB、旋转与缩放、切片、拾取、透明合成及 PNG 导出。
