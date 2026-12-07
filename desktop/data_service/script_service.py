"""Persistent Python script and console process for the native desktop."""

import code
import contextlib
import io
import json
import os
import pickle
from pathlib import Path
import sys
from threading import Lock
import tokenize
import traceback
from types import ModuleType
from uuid import uuid4

# Windows embedded Python and '-I' omit the entrypoint directory from sys.path.
SERVICE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SERVICE_DIR))

from script_api import App, Batch3D, UI


class ConsoleOutput(io.TextIOBase):
    encoding = 'utf-8'
    errors = 'replace'

    def __init__(self, emit, stream):
        self.emit = emit
        self.stream = stream
        self.pending = ''
        self.lock = Lock()

    def writable(self):
        return True

    def write(self, text):
        with self.lock:
            self.pending += text
            split = self.pending.rfind('\n') + 1
            # Send complete lines together. Bound no-newline messages too.
            if split == 0 and len(self.pending) >= 4096:
                split = len(self.pending)
            if split:
                message, self.pending = self.pending[:split], self.pending[split:]
                self.emit('output', stream=self.stream, text=message)
        return len(text)

    def flush(self):
        with self.lock:
            if self.pending:
                self.emit('output', stream=self.stream, text=self.pending)
                self.pending = ''


class Scope:
    def __init__(self, identifier, filename=None, folder=None):
        self.id = identifier
        self.filename = filename
        self.folder = folder


class Session:
    def __init__(self, directory, wire):
        self.directory = directory
        self.wire = wire
        self.output_lock = Lock()
        self.sequence = 0
        self.layouts = []
        self.panels = {}
        self.widgets = {}
        self.listeners = {}
        self.scopes = {}
        self.commands = []
        self.state = {}
        self.workspace = {}
        self.dirty_panels = {}
        self.dirty_scene = False
        self.console_scope = Scope(self.next_id('scope'))
        self.scope = self.console_scope
        self.app = App(self)
        self.b3d = Batch3D(self, self.app)
        self.ui = UI(self)
        bindings = dict(b3d=self.b3d, app=self.app, ui=self.ui)
        self.console = code.InteractiveConsole(
            dict(bindings, __name__='__console__', __doc__=None), filename='<Batch3D console>')
        self.stdout = ConsoleOutput(self.emit, 'stdout')
        self.stderr = ConsoleOutput(self.emit, 'stderr')
        # Keep the common original example import working without loading Qt.
        shim = ModuleType('b3d')
        shim.__dict__.update(bindings, __all__=tuple(bindings))
        sys.modules['b3d'] = shim

    def next_id(self, prefix):
        self.sequence += 1
        return f'{prefix}-{self.sequence}'

    def emit(self, event, **fields):
        # ensure_ascii also handles stray surrogates from inspected filenames.
        line = json.dumps(dict(event=event, **fields), allow_nan=False, separators=(',', ':'))
        with self.output_lock:
            self.wire.write(line + '\n')
            self.wire.flush()

    @contextlib.contextmanager
    def activate(self, scope):
        previous_scope = self.scope
        self.scope = scope
        folder = scope.folder
        if scope is self.console_scope and folder is not None and not folder.is_dir():
            folder = None
        if folder is not None:
            previous_cwd, previous_path = os.getcwd(), sys.path[:]
        namespace = self.console.locals
        active = {}
        if scope.filename is not None:
            active['__file__'] = scope.filename
        if scope is not self.console_scope:
            active['__name__'] = '__script__'
        previous = {key: namespace[key] for key in active if key in namespace}
        try:
            namespace.update(active)
            if folder is not None:
                os.chdir(folder)
                sys.path.insert(0, str(folder))
            yield
        finally:
            self.scope = previous_scope
            for key in active:
                namespace.pop(key, None)
            namespace.update(previous)
            if folder is not None:
                os.chdir(previous_cwd)
                sys.path[:] = previous_path

    def unsubscribe(self, name, entry):
        entries = self.listeners.get(name, [])
        if entry in entries:
            entries.remove(entry)
            if not entries:
                del self.listeners[name]
                self.app.command('app.listen', dict(name=name, enabled=False))

    def script(self, source, filename, path):
        program = compile(source, filename, 'exec')
        if path is not None:
            self.console_scope.filename = str(path)
            self.console_scope.folder = path.parent
        # Preserve panel IDs for the same script but discard its previous callbacks.
        scope = self.scopes.get(filename)
        if scope is None:
            scope = Scope(self.next_id('scope'), filename, path.parent if path else None)
            self.scopes[filename] = scope
        for panel in list(self.panels.values()):
            if panel.scope is scope:
                panel.close()
        for name, entries in list(self.listeners.items()):
            for entry in entries[:]:
                if entry[0] is scope:
                    self.unsubscribe(name, entry)
        with self.activate(scope):
            exec(program, self.console.locals)

    def script_file(self, filename):
        path = Path(filename).expanduser().resolve(strict=True)
        with tokenize.open(path) as script:
            self.script(script.read(), str(path), path)

    def widget_event(self, identifier, value):
        binding = self.widgets.get(identifier)
        if binding is not None:
            panel, widget = binding
            with self.activate(panel.scope):
                widget.trigger(value)

    def host_event(self, name, value):
        for entry in list(self.listeners.get(name, [])):
            if entry in self.listeners.get(name, []):
                scope, callback = entry
                try:
                    with self.activate(scope):
                        callback(value)
                except (Exception, KeyboardInterrupt, SystemExit):
                    traceback.print_exc()

    def snapshot(self):
        path = self.directory / f'{uuid4().hex}.pkl'
        try:
            with path.open('xb') as file:
                pickle.dump(self.workspace, file, protocol=pickle.HIGHEST_PROTOCOL)
        except BaseException:
            path.unlink(missing_ok=True)
            raise
        self.emit('scene', path=str(path))

    def publish(self):
        if self.dirty_scene:
            self.dirty_scene = False
            try:
                self.snapshot()
            except Exception:
                traceback.print_exc()
        for identifier, panel in self.dirty_panels.items():
            if panel is None:
                self.emit('panel', id=identifier, removed=True)
            else:
                self.emit('panel', id=identifier, title=panel.title, layout=panel.layout.wire())
        self.dirty_panels.clear()
        for command in self.commands:
            self.emit(**command)
        self.commands.clear()

    def handle(self, request):
        op = request['op']
        if op == 'state':
            self.state = request['state']
            return
        if op == 'clear_scene':
            self.workspace.clear()
            return

        try:
            if op == 'run_file':
                self.script_file(request['path'])
            elif op == 'run':
                filename = request.get('filename', '<Batch3D script>')
                path = None if filename.startswith('<') else Path(filename).resolve()
                self.script(request['code'], str(path) if path else filename, path)
            elif op == 'console':
                with self.activate(self.console_scope):
                    for line in request['code'].replace('\r\n', '\n').split('\n'):
                        self.console.push(line)
            elif op == 'widget_event':
                self.widget_event(request['id'], request.get('value'))
            elif op == 'host_event':
                self.host_event(request['name'], request.get('value'))
            else:
                raise ValueError(f'Unknown script operation: {op}')
        except (Exception, KeyboardInterrupt, SystemExit):
            traceback.print_exc()
            if op == 'console':
                self.console.resetbuffer()
        try:
            self.publish()
        except Exception:
            traceback.print_exc()
        self.stdout.flush()
        self.stderr.flush()
        self.emit('done', more=bool(self.console.buffer))


def main():
    # Keep native libraries and subprocesses writing to stdout from corrupting
    # the protocol. Python sys.stdout/stderr themselves route to the console.
    wire = os.fdopen(os.dup(sys.stdout.fileno()), 'w', encoding='utf-8', newline='\n')
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
    incoming = os.fdopen(os.dup(sys.stdin.fileno()), 'r', encoding='utf-8')
    # A helper process must not inherit the protocol as its standard input.
    with open(os.devnull, 'rb') as empty:
        os.dup2(empty.fileno(), sys.stdin.fileno())
    sys.stdin = sys.__stdin__ = io.StringIO()
    directory = Path(sys.argv[1]).resolve(strict=True)
    session = Session(directory, wire)
    sys.stdout = sys.__stdout__ = session.stdout
    sys.stderr = sys.__stderr__ = session.stderr
    session.emit('ready')
    for line in incoming:
        try:
            session.handle(json.loads(line))
        except Exception:
            traceback.print_exc()


if __name__ == '__main__':
    main()
