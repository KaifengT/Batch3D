"""Traverse scene dictionaries without confusing object groups with mesh data.

Mesh dictionaries are atomic only when both ``vertex`` and ``face`` are
present.  Other dictionaries are groups unless the caller identifies another
atomic dictionary format (for example camera calibration data).
"""

from dataclasses import dataclass
from typing import Any, Callable, Iterator, Optional, Tuple


ObjectPath = Tuple[Any, ...]
LeafPredicate = Optional[Callable[[str, dict], bool]]


def is_mesh_dict(value: Any) -> bool:
    """Return whether *value* has the two required mesh dictionary keys."""
    return isinstance(value, dict) and 'vertex' in value and 'face' in value


def object_key(path: ObjectPath) -> str:
    """Build a stable scene ID while retaining ordinary flat object names.

    Escaping each component distinguishes a key such as ``a/b`` from a child
    ``b`` within group ``a``.  Display names should use the original path.
    """
    return '/'.join(str(key).replace('~', '~0').replace('/', '~1') for key in path)


# Both names describe the same key used by the renderer.
object_id = object_key


@dataclass(frozen=True)
class ObjectTreeEntry:
    path: ObjectPath
    value: Any
    is_group: bool

    @property
    def name(self) -> str:
        return str(self.path[-1]) if self.path else ''

    @property
    def parent_path(self) -> ObjectPath:
        return self.path[:-1]


def _is_atomic_dict(name: str, value: dict, is_leaf: LeafPredicate) -> bool:
    return is_mesh_dict(value) or (is_leaf is not None and is_leaf(name, value))


def iter_object_tree(
    data: dict,
    *,
    prefix: ObjectPath = (),
    is_leaf: LeafPredicate = None,
) -> Iterator[ObjectTreeEntry]:
    """Yield groups and leaves in dictionary order, with their original paths.

    Empty and non-renderable groups are included so callers can decide whether
    to show them.  Scalars are leaves and can be ignored by the geometry parser.
    A cyclic reference is yielded as a group but is not traversed again.
    """
    if not isinstance(data, dict):
        raise TypeError('object tree must be a dictionary')

    def walk(mapping, path, ancestors):
        for key, value in mapping.items():
            child_path = path + (key,)
            is_group = isinstance(value, dict) and not _is_atomic_dict(str(key), value, is_leaf)
            yield ObjectTreeEntry(child_path, value, is_group)
            if is_group and id(value) not in ancestors:
                yield from walk(value, child_path, ancestors | {id(value)})

    yield from walk(data, tuple(prefix), {id(data)})


def iter_object_entries(
    data: dict,
    prefix: ObjectPath = (),
    is_leaf_dict: LeafPredicate = None,
) -> Iterator[Tuple[ObjectPath, Any]]:
    """Yield only atomic objects and scalar leaves as ``(path, value)`` pairs."""
    for entry in iter_object_tree(data, prefix=prefix, is_leaf=is_leaf_dict):
        if not entry.is_group:
            yield entry.path, entry.value


def map_object_tree(
    data: dict,
    fn: Callable[[ObjectPath, Any], Any],
    *,
    is_leaf: LeafPredicate = None,
) -> dict:
    """Copy groups, applying ``fn(path, value)`` to each atomic leaf.

    Mesh and caller-defined dictionary leaves are passed intact.  Original
    dictionary keys and cyclic group references are retained in the copy.
    """
    if not isinstance(data, dict):
        raise TypeError('object tree must be a dictionary')

    def visit(mapping, path, ancestors):
        result = {}
        ancestors[id(mapping)] = result
        for key, value in mapping.items():
            child_path = path + (key,)
            if isinstance(value, dict) and not _is_atomic_dict(str(key), value, is_leaf):
                if id(value) in ancestors:
                    result[key] = ancestors[id(value)]
                else:
                    result[key] = visit(value, child_path, ancestors.copy())
            else:
                result[key] = fn(child_path, value)
        return result

    return visit(data, (), {})
