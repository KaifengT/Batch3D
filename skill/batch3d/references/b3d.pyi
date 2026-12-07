"""Batch3D desktop script API. Use 'from b3d import b3d, ui, app' in Scripts or Console."""

from collections.abc import Callable, Iterable, Sequence
from pathlib import Path
from typing import Any, Generic, Literal, TypeVar, TypedDict, overload

from numpy.typing import ArrayLike

__all__ = ("b3d", "app", "ui")

_Path = str | Path
_Workspace = dict[str, Any]
_PathT = TypeVar("_PathT", bound=_Path)
_SceneInput = _Workspace | _Path | list[_PathT] | tuple[_Path, ...]
_ObjectName = str | list[Any] | tuple[Any, ...]
_Projection = Literal["perspective", "orthographic", "ortho"] | bool
_Preset = Literal["+x", "-x", "+y", "-y", "+z", "-z", "+X", "-X", "+Y", "-Y", "+Z", "-Z", "free"]
_RenderMode = Literal["raster", "rt", "raytracing", "color", "shaded", "normals", "textured", "ao", "wireframe"]
_WidgetKind = Literal["label", "button", "select", "check", "slider", "number", "text"]
_EventName = Literal["viewport.pick", "scene.loaded"]
_Unsubscribe = Callable[[], None]
_T = TypeVar("_T")
_Number = TypeVar("_Number", int, float)

# app.state and the scene.loaded callback contain a snapshot from the native host.
class _ObjectState(TypedDict):
    id: str
    name: str
    path: list[str]
    visible: bool

class _CameraState(TypedDict):
    orthographic: bool
    lens: list[float]  # [vertical FOV in degrees, near, far]
    observing: str | None

class _RenderState(TypedDict):
    raytracing: bool
    grid: bool
    axis: bool
    ssao: bool

class _UIState(TypedDict):
    settings: bool  # Render panel
    console: bool

class _HostState(TypedDict):
    api_version: Literal[1]
    file: str | None
    objects: list[_ObjectState]
    selected: str | None
    selected_ids: list[str]
    batch: int | None
    max_batch: int | None
    camera: _CameraState
    renderer: _RenderState
    ui: _UIState

class _Pick(TypedDict):
    uv: list[int]          # [x, y] in viewport pixels
    position: list[float]  # [x, y, z] in world coordinates, for a surface hit
    button: Literal["left", "middle"]

# Command payloads are JSON-serializable. Use Python lists/tuples for numeric vectors.
_Vector3 = list[float] | tuple[float, float, float]

class _CameraSet(TypedDict, total=False):
    center: _Vector3
    yaw: float    # degrees
    pitch: float  # degrees
    distance: float

class _ObjectProps(TypedDict, total=False):
    visible: bool
    size: float  # positive point size or line width

class _SceneProps(TypedDict):
    name: str
    props: _ObjectProps

class _Visible(TypedDict):
    name: str
    visible: bool

class _Transform(TypedDict):
    name: str
    transform: Sequence[float]  # 16 column-major values; b3d.setObjTransform accepts a 4x4 matrix

class _RenderSettings(TypedDict, total=False):
    grid: bool
    axis: bool
    ssao: bool
    flat_shading: bool
    double_sided: bool
    denoise: bool
    max_samples: int  # 1 to 16384
    max_bounces: int  # 1 to 32
    exposure: float

class _LightPosition(TypedDict):
    position: _Vector3

class _Light(_LightPosition, total=False):
    type: Literal["point", "spot", "area"]  # defaults to point
    name: str
    enabled: bool
    color: _Vector3  # sRGB, each channel in [0, 1]
    intensity: float
    radius: float  # point
    direction: _Vector3  # spot and area
    inner_angle: float   # spot; degrees
    outer_angle: float
    width: float  # area
    height: float
    roll: float   # degrees
    two_sided: bool

class _Lighting(TypedDict, total=False):
    environment_color: _Vector3  # sRGB, each channel in [0, 1]
    environment_intensity: float
    studio_enabled: bool
    preview_enabled: bool
    lights: list[_Light]         # replaces the light list
    point_lights: list[_Light]   # alias for lights

class _Listen(TypedDict):
    name: _EventName
    enabled: bool

class _App:
    @property
    def state(self) -> _HostState: ...
    @overload
    def on(self, name: Literal["viewport.pick"], callback: Callable[[_Pick], object]) -> _Unsubscribe: ...
    @overload
    def on(self, name: Literal["scene.loaded"], callback: Callable[[_HostState], object]) -> _Unsubscribe: ...

    @overload
    def command(self, name: Literal["app.open"], value: _Path) -> None: ...
    @overload
    def command(self, name: Literal["app.status", "camera.observe", "scene.select"], value: str) -> None: ...
    @overload
    def command(self, name: Literal["app.settings", "app.console"], value: bool) -> None: ...
    @overload
    def command(self, name: Literal["app.clear_scene", "camera.reset"], value: None = None) -> None: ...
    @overload
    def command(self, name: Literal["camera.fit"], value: str | None = None) -> None: ...
    @overload
    def command(self, name: Literal["camera.center", "camera.lens"], value: _Vector3) -> None: ...
    @overload
    def command(self, name: Literal["camera.projection"], value: _Projection) -> None: ...
    @overload
    def command(self, name: Literal["camera.preset"], value: _Preset) -> None: ...
    @overload
    def command(self, name: Literal["camera.set"], value: _CameraSet) -> None: ...
    @overload
    def command(self, name: Literal["scene.slice"], value: int) -> None: ...
    @overload
    def command(self, name: Literal["scene.visible"], value: _Visible) -> None: ...
    @overload
    def command(self, name: Literal["scene.props"], value: _SceneProps) -> None: ...
    @overload
    def command(self, name: Literal["scene.transform"], value: _Transform) -> None: ...
    @overload
    def command(self, name: Literal["renderer.mode"], value: _RenderMode) -> None: ...
    @overload
    def command(self, name: Literal["renderer.settings"], value: _RenderSettings) -> None: ...
    @overload
    def command(self, name: Literal["renderer.lighting"], value: _Lighting) -> None: ...
    @overload
    def command(self, name: Literal["app.listen"], value: _Listen) -> None: ...  # used by on()

class _Camera:
    def reset(self) -> None: ...
    def fit(self) -> None: ...
    def projection(self, mode: _Projection) -> None: ...
    def preset(self, name: _Preset) -> None: ...
    def observe(self, name: str) -> None: ...  # calibrated camera ID
    def center(self, point: Iterable[float]) -> None: ...
    def set(self, *, distance: float | None = None, yaw: float | None = None,
            pitch: float | None = None, center: Iterable[float] | None = None) -> None: ...
    # Legacy angles use pitch = 90 + elevation. translateTo forwards only x, y and z.
    def setCamera(self, azimuth: float = 135, elevation: float = -55, distance: float = 10,
                  lookatPoint: Iterable[float] = (0, 0, 0)) -> None: ...
    def translateTo(self, x: float = 0, y: float = 0, z: float = 0,
                    isAnimated: bool = False, isEmit: bool = True) -> None: ...

class _LegacySignal(Generic[_T]):
    def connect(self, callback: _T) -> _Unsubscribe: ...

class _LegacyGL:
    camera: _Camera
    middleMouseClickSignal: _LegacySignal[Callable[[list[int], list[float]], object]]
    def resetCamera(self) -> None: ...
    def getObjectList(self) -> dict[str, None]: ...
    def setRenderEngine(self, mode: _RenderMode | Literal["pathtrace"]) -> None: ...
    def setPathTraceSettings(self, **settings: Any) -> None: ...  # keys of _RenderSettings
    def setPathTraceLighting(self, **lighting: Any) -> None: ...  # keys of _Lighting

class _Batch3D:
    app: _App
    camera: _Camera
    GL: _LegacyGL
    workspaceUpdatedSignal: _LegacySignal[Callable[[_Workspace], object]]
    # These operations edit the Python script layer. Dictionary values of None remove keys.
    def add(self, data: _SceneInput[_PathT]) -> None: ...
    addObj = add
    def updateObj(self, data: _SceneInput[_PathT]) -> None: ...  # replace the layer
    loadObj = updateObj
    def rm(self, names: str | Iterable[str]) -> None: ...  # top-level script keys
    rmObj = rm
    def clear(self) -> None: ...
    def getWorkspaceObj(self) -> _Workspace: ...  # shallow copy of the script layer
    def objects(self) -> list[str]: ...  # host IDs plus script workspace keys
    def fit(self) -> None: ...
    def reset(self) -> None: ...
    def setObjTransform(self, name: _ObjectName, transform: ArrayLike | None = None) -> None: ...
    def setObjectProps(self, name: _ObjectName, props: _ObjectProps) -> None: ...
    def popMessage(self, title: str = "", message: str = "", **_: Any) -> None: ...

# Create these handles with ui, panel or layout methods. A programmatic value change updates the UI.
class _Widget(Generic[_T]):
    kind: _WidgetKind
    label: str
    enabled: bool
    value: _T
    on_click: Callable[[], object] | None
    on_change: Callable[[_T], object] | None
    def remove(self) -> None: ...
    # Assigning options is supported on select controls.
    @property
    def options(self) -> tuple[str, ...]: ...
    @options.setter
    def options(self, options: Iterable[str]) -> None: ...

_Node = TypeVar("_Node", bound="_Layout | _Widget[Any]")

class _Controls:
    def add(self, child: _Node) -> _Node: ...
    def row(self, *children: _Layout | _Widget[Any]) -> _Layout: ...
    def column(self, *children: _Layout | _Widget[Any]) -> _Layout: ...
    def widget(self, kind: _WidgetKind, label: str, **options: Any) -> _Widget[Any]: ...
    def label(self, text: str) -> _Widget[None]: ...
    def button(self, label: str, on_click: Callable[[], object] | None = None, *,
               enabled: bool = True) -> _Widget[None]: ...
    def select(self, label: str, options: Iterable[str], *, value: str | None = None,
               on_change: Callable[[str], object] | None = None, enabled: bool = True) -> _Widget[str | None]: ...
    def checkbox(self, label: str, *, value: bool = False,
                 on_change: Callable[[bool], object] | None = None, enabled: bool = True) -> _Widget[bool]: ...
    check = checkbox
    def slider(self, label: str, min: _Number, max: _Number, *, value: float | None = None,
               step: _Number = ..., on_change: Callable[[_Number], object] | None = None,
               enabled: bool = True) -> _Widget[_Number]: ...
    # A number field returns integers when value, both explicit bounds, and step are integers.
    @overload
    def number(self, label: str, *, value: _Number = ..., min: _Number, max: _Number, step: _Number = ...,
               on_change: Callable[[_Number], object] | None = None, enabled: bool = True) -> _Widget[_Number]: ...
    @overload
    def number(self, label: str, *, value: float = 0, min: None = None, max: float | None = None,
               step: float = 1, on_change: Callable[[float], object] | None = None,
               enabled: bool = True) -> _Widget[float]: ...
    @overload
    def number(self, label: str, *, value: float = 0, min: float | None = None, max: None = None,
               step: float = 1, on_change: Callable[[float], object] | None = None,
               enabled: bool = True) -> _Widget[float]: ...
    def text(self, label: str, *, value: str = "", on_change: Callable[[str], object] | None = None,
             enabled: bool = True) -> _Widget[str]: ...

class _Layout(_Controls):
    def remove(self, child: _Layout | _Widget[Any]) -> None: ...
    def __enter__(self) -> _Layout: ...
    def __exit__(self, *args: Any) -> None: ...

class _Panel(_Controls):
    id: str
    title: str
    layout: _Layout
    def remove(self, child: _Layout | _Widget[Any]) -> None: ...
    def __enter__(self) -> _Panel: ...
    def __exit__(self, *args: Any) -> None: ...
    def close(self) -> None: ...

class _UI(_Controls):
    # ui.row/column create detached layouts. ui.widget attaches to the active layout inside a with block.
    def panel(self, title: str, *, id: str | None = None) -> _Panel: ...
    def show(self, title: str, layout: _Layout, *, id: str | None = None) -> _Panel: ...

b3d: _Batch3D
app: _App
ui: _UI
