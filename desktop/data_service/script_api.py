"""Python controls and host APIs for the native Batch3D desktop."""

import json
import math
from pathlib import Path


class Widget:
    def __init__(self, kind, label, *, value=None, options=(), min=None, max=None,
                 step=None, enabled=True, on_click=None, on_change=None):
        if kind not in ('label', 'button', 'select', 'check', 'slider', 'number', 'text'):
            raise ValueError(f'Unknown widget type: {kind}')
        self.kind = kind
        self._label = str(label)
        self._enabled = bool(enabled)
        self._options = self._choices(options)
        self.id = None
        self.parent = None
        self.on_click = on_click
        self.on_change = on_change
        if kind in ('slider', 'number'):
            self._minimum = -1_000_000_000 if min is None else min
            self._maximum = 1_000_000_000 if max is None else max
            self._step = 1 if step is None else step
            if not all(math.isfinite(n) for n in (self._minimum, self._maximum, self._step)):
                raise ValueError('Numeric bounds and step must be finite')
            if self._maximum <= self._minimum or self._step <= 0:
                raise ValueError('Expected min < max and a positive step')
            integer_range = all(type(n) is int for n in (self._minimum, self._maximum, self._step))
            integer_field = min is not None and max is not None and type(value) is int
            self._integer = integer_range and (kind == 'slider' or integer_field)
        if value is None:
            value = {'check': False, 'number': 0, 'text': ''}.get(kind)
            if kind == 'slider':
                value = self._minimum
            if kind == 'select' and self._options:
                value = self._options[0]
        self._value = self._coerce(value)

    @staticmethod
    def _choices(options):
        return tuple(dict.fromkeys(map(str, options)))

    def _coerce(self, value):
        if self.kind == 'select':
            if value is None and not self._options:
                return None
            value = str(value)
            if value not in self._options:
                raise ValueError(f'{value!r} is not a selection option')
            return value
        if self.kind == 'check':
            if not isinstance(value, bool):
                raise TypeError('Checkbox value must be a boolean')
            return value
        if self.kind in ('slider', 'number'):
            value = float(value)
            if not math.isfinite(value):
                raise ValueError('Value must be finite')
            value = min(self._maximum, max(self._minimum, value))
            if self.kind == 'slider' or self._integer:
                value = self._minimum + round((value - self._minimum) / self._step) * self._step
                value = min(self._maximum, max(self._minimum, value))
            return int(value) if self._integer else value
        if self.kind == 'text':
            return str(value)
        return None

    def _changed(self):
        if self.parent is not None:
            self.parent._changed()

    @property
    def value(self):
        return self._value

    @value.setter
    def value(self, value):
        value = self._coerce(value)
        if self._value != value:
            self._value = value
            self._changed()

    @property
    def label(self):
        return self._label

    @label.setter
    def label(self, value):
        self._label = str(value)
        self._changed()

    @property
    def enabled(self):
        return self._enabled

    @enabled.setter
    def enabled(self, value):
        self._enabled = bool(value)
        self._changed()

    @property
    def options(self):
        return self._options

    @options.setter
    def options(self, options):
        if self.kind != 'select':
            raise TypeError('Only a select widget accepts options')
        self._options = self._choices(options)
        if self._value not in self._options:
            self._value = next(iter(self._options), None)
        self._changed()

    def remove(self):
        if self.parent is not None:
            self.parent.remove(self)

    def wire(self):
        result = dict(kind=self.kind, id=self.id, label=self.label, enabled=self.enabled)
        if self.kind not in ('label', 'button'):
            result['value'] = self._value
        if self.kind == 'select':
            result['options'] = self._options
        if self.kind in ('slider', 'number'):
            result.update(min=self._minimum, max=self._maximum, step=self._step)
        return result

    def trigger(self, value):
        if not self.enabled:
            return
        if self.kind == 'button':
            if self.on_click:
                self.on_click()
        elif self.kind != 'label':
            # The native control already reflects this input. Programmatic writes
            # in the callback still republish the panel via the property setters.
            new_value = self._coerce(value)
            changed = new_value != self._value
            self._value = new_value
            if self.kind == 'number' and new_value != value:
                self._changed()
            if changed and self.on_change:
                self.on_change(new_value)


class Controls:
    def widget(self, kind, label, **options):
        return self.add(Widget(kind, label, **options))

    def label(self, text):
        return self.widget('label', text)

    def button(self, label, on_click=None, *, enabled=True):
        return self.widget('button', label, on_click=on_click, enabled=enabled)

    def select(self, label, options, *, value=None, on_change=None, enabled=True):
        return self.widget('select', label, options=options, value=value,
                           on_change=on_change, enabled=enabled)

    def checkbox(self, label, *, value=False, on_change=None, enabled=True):
        return self.widget('check', label, value=value, on_change=on_change, enabled=enabled)

    check = checkbox

    def slider(self, label, min, max, *, value=None, step=1, on_change=None, enabled=True):
        return self.widget('slider', label, min=min, max=max, value=value, step=step,
                           on_change=on_change, enabled=enabled)

    def number(self, label, *, value=0, min=None, max=None, step=1, on_change=None, enabled=True):
        return self.widget('number', label, min=min, max=max, value=value, step=step,
                           on_change=on_change, enabled=enabled)

    def text(self, label, *, value='', on_change=None, enabled=True):
        return self.widget('text', label, value=value, on_change=on_change, enabled=enabled)


class Layout(Controls):
    def __init__(self, runtime, kind, children):
        self.runtime = runtime
        self.kind = kind
        self.children = []
        self.parent = None
        self.panel = None
        for child in children:
            self.add(child)

    def add(self, child):
        if not isinstance(child, (Layout, Widget)):
            raise TypeError('A layout child must be a widget or layout')
        if child.parent is not None or (isinstance(child, Layout) and child.panel is not None):
            raise ValueError('This widget or layout already belongs to a panel or layout')
        parent = self
        while parent is not None:
            if parent is child:
                raise ValueError('A layout cannot contain itself')
            parent = parent.parent
        child.parent = self
        self.children.append(child)
        if self.panel is not None:
            self._attach(child, self.panel)
        self._changed()
        return child

    def remove(self, child):
        self.children.remove(child)
        child.parent = None
        if self.panel is not None:
            self._attach(child, None)
        self._changed()

    def _attach(self, child, panel):
        if isinstance(child, Widget):
            if child.id is not None:
                self.runtime.widgets.pop(child.id, None)
            child.id = None
            if panel is not None:
                child.id = self.runtime.next_id('widget')
                self.runtime.widgets[child.id] = (panel, child)
        else:
            child.panel = panel
            for node in child.children:
                self._attach(node, panel)

    def _changed(self):
        if self.panel is not None:
            self.runtime.dirty_panels[self.panel.id] = self.panel

    def wire(self):
        return dict(kind=self.kind, children=[child.wire() for child in self.children])

    def row(self, *children):
        return self.add(Layout(self.runtime, 'row', children))

    def column(self, *children):
        return self.add(Layout(self.runtime, 'column', children))

    def __enter__(self):
        self.runtime.layouts.append(self)
        return self

    def __exit__(self, *_):
        self.runtime.layouts.pop()


class Panel:
    def __init__(self, runtime, identifier, title, layout):
        self.runtime = runtime
        self.scope = runtime.scope
        self.id = identifier
        self._title = str(title)
        self.layout = layout
        layout.panel = self
        for child in layout.children:
            layout._attach(child, self)

    def __getattr__(self, name):
        return getattr(self.layout, name)

    @property
    def title(self):
        return self._title

    @title.setter
    def title(self, value):
        self._title = str(value)
        self.layout._changed()

    def __enter__(self):
        self.layout.__enter__()
        return self

    def __exit__(self, *args):
        return self.layout.__exit__(*args)

    def close(self):
        if self.runtime.panels.get(self.id) is self:
            self.layout._attach(self.layout, None)
            del self.runtime.panels[self.id]
            self.runtime.dirty_panels[self.id] = None


class UI(Controls):
    def __init__(self, runtime):
        self.runtime = runtime

    def panel(self, title, *, id=None):
        return self.show(title, self.column(), id=id)

    def show(self, title, layout, *, id=None):
        if not isinstance(layout, Layout) or layout.panel is not None or layout.parent is not None:
            raise ValueError('Show a new row or column that does not already belong to a layout')
        scope = self.runtime.scope
        identifier = f'{scope.id}:{title if id is None else id}'
        old = self.runtime.panels.get(identifier)
        if old is not None:
            old.close()
        panel = Panel(self.runtime, identifier, title, layout)
        self.runtime.panels[identifier] = panel
        layout._changed()
        return panel

    def row(self, *children):
        return Layout(self.runtime, 'row', children)

    def column(self, *children):
        return Layout(self.runtime, 'column', children)

    def add(self, child):
        if self.runtime.layouts:
            return self.runtime.layouts[-1].add(child)
        return child


class App:
    def __init__(self, runtime):
        self.runtime = runtime

    @property
    def state(self):
        """The latest native host snapshot, refreshed before callbacks."""
        return self.runtime.state

    def command(self, name, value=None):
        """Dispatch a supported native desktop command."""
        if name == 'app.open':
            value = str(Path(value).expanduser().resolve())
        event = dict(event='command', command=str(name), value=value)
        json.dumps(event, allow_nan=False)  # Reject unencodable values at the call site.
        self.runtime.commands.append(event)

    def on(self, name, callback):
        """Subscribe to a named host event and return its unsubscribe function."""
        if not callable(callback):
            raise TypeError('Expected an event callback')
        listeners = self.runtime.listeners.setdefault(name, [])
        entry = (self.runtime.scope, callback)
        if not listeners:
            self.command('app.listen', dict(name=name, enabled=True))
        listeners.append(entry)

        def unsubscribe():
            self.runtime.unsubscribe(name, entry)

        return unsubscribe


class Camera:
    def __init__(self, app):
        self.app = app

    def reset(self):
        self.app.command('camera.reset')

    def fit(self):
        self.app.command('camera.fit')

    def projection(self, mode):
        self.app.command('camera.projection', mode)

    def preset(self, name):
        self.app.command('camera.preset', name)

    def observe(self, name):
        self.app.command('camera.observe', name)

    def center(self, point):
        self.app.command('camera.center', _point(point))

    def set(self, *, distance=None, yaw=None, pitch=None, center=None):
        options = {k: float(v) for k, v in (('distance', distance), ('yaw', yaw), ('pitch', pitch))
                   if v is not None}
        if center is not None:
            options['center'] = _point(center)
        self.app.command('camera.set', options)

    def setCamera(self, azimuth=135, elevation=-55, distance=10, lookatPoint=(0, 0, 0)):
        self.set(yaw=azimuth, pitch=90.0 + elevation,
                 distance=distance, center=lookatPoint)

    def translateTo(self, x=0, y=0, z=0, isAnimated=False, isEmit=True):
        self.center([x, y, z])


def _point(value):
    point = [float(coordinate) for coordinate in value]
    if len(point) != 3:
        raise ValueError('Expected a 3D point')
    return point


class LegacySignal:
    def __init__(self, app, name, adapt):
        self.app = app
        self.name = name
        self.adapt = adapt

    def connect(self, callback):
        return self.app.on(self.name, lambda value: self.adapt(callback, value))


def _call_middle_click(callback, value):
    if value.get('button') == 'middle':
        callback(value['uv'], value['position'])


class LegacyGL:
    def __init__(self, b3d):
        self.b3d = b3d
        self.camera = b3d.camera
        self.middleMouseClickSignal = LegacySignal(b3d.app, 'viewport.pick', _call_middle_click)

    def resetCamera(self):
        self.camera.reset()

    def getObjectList(self):
        return dict.fromkeys(self.b3d.objects())

    def setRenderEngine(self, mode):
        self.b3d.app.command('renderer.mode', 'rt' if mode == 'pathtrace' else mode)

    def setPathTraceSettings(self, **settings):
        self.b3d.app.command('renderer.settings', settings)

    def setPathTraceLighting(self, **lighting):
        self.b3d.app.command('renderer.lighting', lighting)


class Batch3D:
    def __init__(self, runtime, app):
        self.runtime = runtime
        self.app = app
        self.camera = Camera(app)
        self.GL = LegacyGL(self)
        self.workspaceUpdatedSignal = LegacySignal(
            app, 'scene.loaded', lambda callback, value: callback(self.getWorkspaceObj()))

    @staticmethod
    def _workspace(data):
        if isinstance(data, dict):
            return dict(data)
        from readers import read_workspace
        if isinstance(data, (str, Path)):
            return read_workspace(data)
        if not isinstance(data, (tuple, list)):
            raise TypeError('Expected a workspace dictionary, file path, or sequence of paths')
        return {key: obj for path in data for key, obj in read_workspace(path).items()}

    def add(self, data):
        """Add or replace named objects in the script scene layer."""
        updates = self._workspace(data)
        for name, obj in updates.items():
            if obj is None:
                self.runtime.workspace.pop(name, None)
            else:
                self.runtime.workspace[name] = obj
        self.runtime.dirty_scene = True

    addObj = add

    def updateObj(self, data):
        """Replace the script scene layer with a new workspace."""
        self.runtime.workspace = {k: v for k, v in self._workspace(data).items() if v is not None}
        self.runtime.dirty_scene = True

    loadObj = updateObj

    def rm(self, names):
        if isinstance(names, str):
            names = [names]
        self.add(dict.fromkeys(names))

    rmObj = rm

    def clear(self):
        self.updateObj({})

    def getWorkspaceObj(self):
        """Return a shallow copy of the Python-owned workspace."""
        return self.runtime.workspace.copy()

    def objects(self):
        names = []
        for item in self.app.state.get('objects', []):
            name = item.get('id') or item.get('name') if isinstance(item, dict) else item
            if isinstance(name, str):
                names.append(name)
        return list(dict.fromkeys([*names, *self.runtime.workspace]))

    def fit(self):
        self.camera.fit()

    def reset(self):
        self.camera.reset()

    def setObjTransform(self, name, transform=None):
        import numpy as np
        matrix = np.eye(4) if transform is None else np.asarray(transform, dtype=float)
        if matrix.shape != (4, 4) or not np.isfinite(matrix).all():
            raise ValueError('Expected a finite 4×4 transform matrix')
        self.app.command('scene.transform', dict(name=self._object_name(name),
                                                transform=matrix.ravel(order='F').tolist()))

    def setObjectProps(self, name, props):
        self.app.command('scene.props', dict(name=self._object_name(name), props=props))

    @staticmethod
    def _object_name(name):
        if isinstance(name, (list, tuple)):
            return '/'.join(map(str, name))
        return str(name)

    def popMessage(self, title='', message='', **_):
        self.app.command('app.status', f'{title} — {message}' if title and message else title or message)
