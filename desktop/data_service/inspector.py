"""Bounded, paged descriptions of the original workspace objects."""
from itertools import islice
import reprlib

import numpy as np
from trimesh.parent import Geometry3D


PAGE_SIZE = 32
PREVIEW_LIMIT = 2048


def limited(text, limit=PREVIEW_LIMIT):
    if len(text) > limit:
        text = text[:limit].rstrip() + ' …'
    return text.encode('utf-8', errors='replace').decode('utf-8')


class Preview(reprlib.Repr):
    def repr_instance(self, value, level):
        if isinstance(value, np.ndarray):
            return f'<array shape={value.shape} dtype={value.dtype}>'
        return super().repr_instance(value, level)


preview = Preview()
preview.maxlevel = 3
preview.maxlist = preview.maxtuple = preview.maxdict = 8
preview.maxother = preview.maxstring = PREVIEW_LIMIT


def value_preview(value):
    try:
        if isinstance(value, np.ndarray):
            if value.size <= 32 and value.ndim <= 4 and not value.dtype.hasobject:
                text = np.array2string(value, max_line_width=72)
            else:
                # ndarray.flat slices take a bounded sample, including for strided views.
                # Unlike array2string's per-axis edge items this also stays bounded for
                # arrays with many short axes.
                head = [preview.repr(v) for v in value.flat[:min(value.size, 16)]]
                if value.size > 24:
                    tail = [preview.repr(v) for v in value.flat[-8:]]
                    head += ['…', *tail]
                elif value.size > 16:
                    head += [preview.repr(v) for v in value.flat[16:]]
                text = '[' + ', '.join(head) + ']'
        elif isinstance(value, np.generic):
            text = str(value)
        elif isinstance(value, (set, frozenset)):
            values = ', '.join(preview.repr(v) for v in islice(value, 8))
            text = '{' + values + (', …' if len(value) > 8 else '') + '}'
        else:
            text = preview.repr(value)
    except Exception as error:
        text = f'<preview unavailable: {error}>'
    return limited(text)


def children(value):
    if isinstance(value, Geometry3D):
        # Avoid accessing cached/computed normals merely to describe a mesh.
        return {name: getattr(value, name) for name in ('vertices', 'faces', 'colors', 'metadata')
                if hasattr(value, name)}
    if isinstance(value, (dict, list, tuple)):
        return value
    return ()


def entries(items, start, end):
    if isinstance(items, dict):
        for key, value in islice(items.items(), start, end):
            yield limited(key, 512) if isinstance(key, str) else value_preview(key), value
    else:
        for index in range(start, min(end, len(items))):
            yield f'[{index}]', items[index]


def describe(name, value, child_count):
    if isinstance(value, np.ndarray):
        shape = str(value.shape)
    elif isinstance(value, np.generic):
        shape = '()'
    elif isinstance(value, (dict, Geometry3D)):
        shape = f'{child_count} fields'
    elif isinstance(value, (list, tuple, set, frozenset)):
        shape = f'len={len(value)}'
    else:
        shape = ''
    return {
        'name': name,
        'type_name': limited(type(value).__name__, 128),
        'shape': shape,
        'dtype': limited(str(value.dtype), 512) if isinstance(value, (np.ndarray, np.generic)) else '',
        'preview': '' if child_count else value_preview(value),
        'child_count': child_count,
    }


def inspect_workspace(workspace, path, page):
    if (not isinstance(path, list) or len(path) > 64
            or any(type(index) is not int or index < 0 for index in path)
            or type(page) is not int or page < 0):
        raise ValueError('Invalid inspection path or page')
    trail = ['File contents']
    value = workspace
    items = children(value)
    for index in path:
        if index >= len(items):
            raise ValueError('Inspection field no longer exists')
        name, value = next(entries(items, index, index + 1))
        trail.append(name)
        items = children(value)
    count = len(items)
    page_count = max(1, (count + PAGE_SIZE - 1) // PAGE_SIZE)
    if page >= page_count:
        raise ValueError('Inspection page no longer exists')
    start = page * PAGE_SIZE
    return {
        'trail': trail,
        'node': describe(trail[-1], value, count),
        'entries': [describe(name, item, len(children(item)))
                    for name, item in entries(items, start, start + PAGE_SIZE)],
        'start': start,
        'page': page,
        'page_count': page_count,
    }
