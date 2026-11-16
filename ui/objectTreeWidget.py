"""Object controls that preserve the dictionary hierarchy of a scene."""

import copy

from PySide6.QtCore import Qt, Signal, QSize, QRectF
from PySide6.QtGui import QFont, QColor, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import (
    QAbstractItemView,
    QHeaderView,
    QTreeWidget,
    QLabel,
    QTreeWidgetItem,
)
from qfluentwidgets import FluentIcon as FIF
from qfluentwidgets import Slider, ToggleToolButton, TreeWidget, isDarkTheme, setCustomStyleSheet
from .rtMaterialDialog import RayTracingMaterialDialog, edit_raytracing_material


class VisibilityButton(ToggleToolButton):
    """Keep the eye fully opaque; mark partially visible groups with a dot."""

    def __init__(self, icon, parent=None):
        self._mixed = False
        super().__init__(parent)
        self.setIcon(icon)

    def setMixed(self, mixed):
        self._mixed = bool(mixed)
        self.update()

    def isMixed(self):
        return self._mixed

    def paintEvent(self, event):
        super().paintEvent(event)
        if self._mixed:
            painter = QPainter(self)
            painter.setRenderHint(QPainter.RenderHint.Antialiasing)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor('#fbbf24' if isDarkTheme() else '#b45309'))
            painter.drawEllipse(QRectF(self.width() - 9, 3, 6, 6))


class ObjectTreeWidget(TreeWidget):
    """A collapsible scene tree with independent leaf and recursive group controls.

    Paths contain the original dictionary keys; displayed labels are never used
    as identifiers. A group reflects the visibility of its descendants, rather
    than imposing an additional visibility mask on them.
    """

    objectPropsChanged = Signal(str, dict)
    DEFAULT_SIZE = 3

    def __init__(self, parent=None):
        super().__init__(parent)
        self._objects = {}
        self._items = {}
        self._buttons = {}
        self._object_ids_by_path = {}
        self._members_by_path = {}
        self._visible_by_path = {}
        self._pending_widgets = {}
        self._updates_were_enabled = True
        self._stale = set()
        self._updating = False
        self._removed_during_update = []

        self.setColumnCount(3)
        self.setHeaderLabels(['Show', 'Object', 'Size'])
        self.setTreePosition(1)
        self.setColumnWidth(0, 52)
        self.header().setSectionResizeMode(0, QHeaderView.ResizeMode.Fixed)
        self.setColumnWidth(1, 200)
        self.header().setMinimumSectionSize(30)
        self.header().setStretchLastSection(True)
        self.setRootIsDecorated(True)
        self.setItemsExpandable(True)
        self.setIndentation(24)
        self.setIconSize(QSize(20, 20))
        self.setUniformRowHeights(True)
        self.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.setSortingEnabled(False)
        self.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        # Fluent's default 20px left padding clips controls in narrow columns.
        cell_style = 'QTreeView::item { padding: 4px; padding-left: 4px; }'
        setCustomStyleSheet(self, cell_style, cell_style)

    def material_target_at(self, position):
        """Resolve the right-clicked leaf, never a previously selected row."""
        item = self.itemAt(position)
        object_id = next((key for key, record in self._objects.items()
                          if record['item'] is item), None)
        if object_id is None:
            return None
        from glw.GLMesh import Mesh
        mesh = self._objects[object_id].get('obj')
        if not isinstance(mesh, Mesh):
            return None
        self.setCurrentItem(item)
        return object_id, mesh

    def edit_raytracing_material(self, object_id, expected_obj=None, *, is_current=None):
        record = self._objects.get(object_id)
        if record is None:
            return False
        from glw.GLMesh import Mesh
        mesh = record.get('obj')
        if not isinstance(mesh, Mesh) or (expected_obj is not None and mesh is not expected_obj):
            return False
        if is_current is not None and not is_current():
            return False
        applied = False

        def apply_material(value):
            nonlocal applied
            current = self._objects.get(object_id)
            if (current is not None and current.get('obj') is mesh
                    and (is_current is None or is_current())):
                applied = self.set_object_props(object_id, {'rt_material': value})

        accepted = edit_raytracing_material(
            mesh, self, overrides=record.get('rt_material'), apply=apply_material)
        return accepted and applied

    def viewportEvent(self, event):
        # Fluent assumes the branches are in column 0. Use Qt's hit testing for
        # the actual tree column so eye clicks and expansion cannot overlap.
        return QTreeWidget.viewportEvent(self, event)

    def drawBranches(self, painter, rect, index):
        if not self.model().hasChildren(index):
            return
        # Draw in the native branch rectangle, alongside the object name.
        rtl = self.layoutDirection() == Qt.LayoutDirection.RightToLeft
        x = rect.left() + self.indentation() / 2 if rtl else rect.right() - self.indentation() / 2 + 1
        y = rect.center().y()
        path = QPainterPath()
        if self.isExpanded(index):
            path.moveTo(x - 6, y - 3)
            path.lineTo(x, y + 3)
            path.lineTo(x + 6, y - 3)
        else:
            direction = -1 if rtl else 1
            path.moveTo(x - 3 * direction, y - 6)
            path.lineTo(x + 3 * direction, y)
            path.lineTo(x - 3 * direction, y + 6)
        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        pen = QPen(QColor('#f3f4f6' if isDarkTheme() else '#374151'), 2.2)
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
        painter.setPen(pen)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawPath(path)
        painter.restore()

    @staticmethod
    def _set_checked(button, checked):
        blocked = button.blockSignals(True)
        button.setChecked(checked)
        button.blockSignals(blocked)

    def updateEditorGeometries(self):
        # Qt revisits every index widget after each inserted row. During a
        # scene transaction the final layout is sufficient, including old rows.
        if not getattr(self, '_updating', False):
            super().updateEditorGeometries()

    def _set_item_widget(self, path, column, widget):
        if self._updating:
            previous = self._pending_widgets.get((path, column))
            if previous is not None and previous is not widget:
                previous.deleteLater()
            self._pending_widgets[path, column] = widget
        else:
            self.setItemWidget(self._items[path], column, widget)

    def _remove_item_widget(self, path, column):
        widget = self._pending_widgets.pop((path, column), None)
        if widget is not None:
            widget.deleteLater()
        self.removeItemWidget(self._items[path], column)

    def _flush_item_widgets(self):
        pending, self._pending_widgets = self._pending_widgets, {}
        for (path, column), widget in pending.items():
            item = self._items.get(path)
            if item is not None:
                self.setItemWidget(item, column, widget)
            else:
                widget.deleteLater()

    def _index_object(self, object_id, record, remove=False):
        path = record['path']
        visible = int(record['isShow'])
        for length in range(len(path) + 1):
            prefix = path[:length]
            if remove:
                members = self._members_by_path[prefix]
                members.pop(object_id, None)
                self._visible_by_path[prefix] -= visible
                if not members:
                    self._members_by_path.pop(prefix)
                    self._visible_by_path.pop(prefix)
            else:
                self._members_by_path.setdefault(prefix, {})[object_id] = None
                self._visible_by_path[prefix] = self._visible_by_path.get(prefix, 0) + visible

    def _new_item(self, path, parent=None):
        item = QTreeWidgetItem()
        item.setText(1, str(path[-1]))
        item.setToolTip(1, ' / '.join(str(key) for key in path))
        # Qt also measures the name and slider columns when index widgets are
        # present. Hinting only the eye column lets flat rows shrink to the
        # label/slider size and overlap the 32px visibility controls.
        for column in (0, 1, 2):
            item.setSizeHint(column, self._row_size())
        if parent is None:
            self.addTopLevelItem(item)
        else:
            parent.addChild(item)
        self._items[path] = item

        button = VisibilityButton(FIF.VIEW, self)
        button.setMinimumSize(32, 32)
        button.setMaximumHeight(32)
        button.setIconSize(QSize(20, 20))
        button.setChecked(True)
        button.toggled.connect(
            lambda checked, item_path=path: self._on_button_toggled(item_path, checked)
        )
        self._buttons[path] = button
        self._set_item_widget(path, 0, button)
        return item

    @staticmethod
    def _row_size():
        from PySide6.QtCore import QSize
        return QSize(0, 44)

    def _ensure_group(self, path):
        if path in self._object_ids_by_path:
            self.remove_objects([self._object_ids_by_path[path]])
        if path not in self._items:
            parent = self._ensure_group(path[:-1]) if len(path) > 1 else None
            item = self._new_item(path, parent)
            item.setIcon(1, FIF.FOLDER.qicon())
            font = QFont(item.font(1))
            font.setBold(True)
            item.setFont(1, font)
            item.setExpanded(True)
        return self._items[path]

    @staticmethod
    def _label_style(colors):
        if colors is None or len(colors) == 0:
            return 'border-radius: 6px; padding: 2px; margin: 4px;'
        stops = []
        total = max(len(colors) - 1, 1)
        for i, color in enumerate(colors):
            rgb = [max(0, min(255, int(float(c) * 255))) for c in color[:3]]
            stops.append(f'stop:{i / total:.3f} rgb({rgb[0]}, {rgb[1]}, {rgb[2]})')
        first = colors[0]
        luminance = (0.2126 * first[0] + 0.7152 * first[1] + 0.0722 * first[2]) * 255
        foreground = 'black' if luminance > 135 else 'white'
        gradient = 'qlineargradient(x1:0, y1:0, x2:1, y2:0, ' + ', '.join(stops) + ')'
        return (
            f'background-color: {gradient}; color: {foreground}; '
            'border-radius: 6px; padding: 2px; margin: 4px;'
        )

    def upsert_object(self, path, object_id, obj, colors=None, adjustable=False,
                      source_path=None):
        """Insert or refresh a leaf, retaining its visibility and size controls.

        ``source_path`` associates synthetic siblings (such as camera image
        planes) with their source object for selective reloads.
        """
        path = tuple(path)
        if not path:
            raise ValueError('An object path must contain at least one key')
        record = self._objects.get(object_id)
        old_props = self.get_object_props(object_id) if record is not None else None
        if record is not None and record['path'] != path:
            self.remove_objects([object_id])
            record = None

        if record is None:
            # The same source path can change from a group to one geometry.
            conflicts = self.object_ids(path)
            if conflicts:
                self.remove_objects(conflicts)
            parent = self._ensure_group(path[:-1]) if len(path) > 1 else None
            siblings = self._members_by_path.get(path[:-1]) if parent is not None else None
            visible = not siblings or self._visible_by_path[path[:-1]] > 0
            item = self._new_item(path, parent)
            record = {
                'path': path,
                'source_path': tuple(source_path) if source_path is not None else path,
                'item': item,
                'button': self._buttons[path],
                'slider': None,
                'isShow': old_props['isShow'] if old_props is not None else visible,
                'size': old_props['size'] if old_props is not None else self.DEFAULT_SIZE,
            }
            if old_props is not None and 'rt_material' in old_props:
                record['rt_material'] = old_props['rt_material']
            elif getattr(obj, 'getProp', lambda *args: None)('rt_material') is not None:
                from glw.raytracing import validate_material
                record['rt_material'] = validate_material(obj.getProp('rt_material'))
            if old_props is None and adjustable:
                record['size'] = int(getattr(obj, 'size', self.DEFAULT_SIZE))
            self._objects[object_id] = record
            self._object_ids_by_path[path] = object_id
            self._index_object(object_id, record)
            label = QLabel(str(path[-1]), self)
            label.setToolTip(item.toolTip(1))
            record['label'] = label
            self._set_item_widget(path, 1, label)
        else:
            record['source_path'] = tuple(source_path) if source_path is not None else path
            if adjustable and record['slider'] is None:
                record['size'] = int(getattr(obj, 'size', self.DEFAULT_SIZE))

        record['obj'] = obj
        item = record['item']
        record['label'].setStyleSheet(self._label_style(colors))
        if adjustable and record['slider'] is None:
            slider = Slider(Qt.Orientation.Horizontal, self)
            slider.setMaximumHeight(24)
            slider.setRange(1, 20)
            slider.setSingleStep(2)
            slider.setValue(record['size'])
            record['size'] = slider.value()
            slider.setFocusPolicy(Qt.FocusPolicy.ClickFocus)
            slider.valueChanged.connect(
                lambda value, key=object_id: self._on_size_changed(key, value)
            )
            record['slider'] = slider
            self._set_item_widget(path, 2, slider)
        elif not adjustable and record['slider'] is not None:
            self._remove_item_widget(path, 2)
            record['slider'] = None
            record['size'] = self.DEFAULT_SIZE

        self._set_leaf_button(record)
        self._stale.discard(object_id)
        if not self._updating:
            self._refresh_group_states()
        return item

    def object_ids(self, path=None):
        if path is None:
            return list(self._objects)
        path = tuple(path)
        return list(self._members_by_path.get(path, ()))

    def object_path(self, object_id):
        record = self._objects.get(object_id)
        return record['path'] if record is not None else None

    def get_object_props(self, object_id):
        record = self._objects[object_id]
        props = {'isShow': record['isShow'], 'size': record['size']}
        if 'rt_material' in record:
            props['rt_material'] = (copy.deepcopy(record['rt_material'])
                                    if record['rt_material'] is not None else None)
        return props

    def _set_leaf_button(self, record):
        button = record['button']
        self._set_checked(button, record['isShow'])
        button.setIcon(FIF.VIEW if record['isShow'] else FIF.HIDE)
        button.setToolTip('Hide object' if record['isShow'] else 'Show object')

    def _refresh_group_states(self):
        for path in self._items:
            if path in self._object_ids_by_path:
                continue
            count = len(self._members_by_path.get(path, ()))
            visible = self._visible_by_path.get(path, 0)
            mixed = 0 < visible < count
            button = self._buttons[path]
            self._set_checked(button, visible == count)
            button.setIcon(FIF.VIEW if visible or not count else FIF.HIDE)
            button.setMixed(mixed)
            button.setToolTip(
                'Mixed visibility; show entire group' if mixed else
                ('Hide entire group' if visible or not count else 'Show entire group')
            )

    def _on_button_toggled(self, path, checked):
        self.set_path_props(path, {'isShow': checked})

    def _on_size_changed(self, object_id, value):
        record = self._objects.get(object_id)
        if record is not None:
            record['size'] = value
            self.objectPropsChanged.emit(object_id, self.get_object_props(object_id))

    def _update_object_props(self, object_id, props):
        record = self._objects[object_id]
        if 'rt_material' in props:
            from glw.raytracing import validate_material
            record['rt_material'] = validate_material(props['rt_material'])
        if 'isShow' in props:
            visible = bool(props['isShow'])
            difference = int(visible) - int(record['isShow'])
            if difference:
                for length in range(len(record['path']) + 1):
                    self._visible_by_path[record['path'][:length]] += difference
            record['isShow'] = visible
            self._set_leaf_button(record)
        if 'size' in props and record['slider'] is not None:
            slider = record['slider']
            blocked = slider.blockSignals(True)
            slider.setValue(int(props['size']))
            slider.blockSignals(blocked)
            record['size'] = slider.value()
        merged_props = dict(props)
        merged_props.update(self.get_object_props(object_id))
        self.objectPropsChanged.emit(object_id, merged_props)

    def set_object_props(self, object_id, props):
        if object_id not in self._objects:
            return False
        self._update_object_props(object_id, props)
        self._refresh_group_states()
        return True

    def set_path_props(self, path, props):
        ids = self.object_ids(path)
        for object_id in ids:
            self._update_object_props(object_id, props)
        self._refresh_group_states()
        return bool(ids)

    def apply_properties(self):
        """Apply the preserved controls after renderer objects have been rebuilt."""
        for object_id in self._objects:
            self.objectPropsChanged.emit(object_id, self.get_object_props(object_id))

    def begin_update(self, keys=None):
        """Mark leaves stale, optionally only under selected top-level raw keys."""
        if not self._updating:
            self._updates_were_enabled = self.updatesEnabled()
            self.setUpdatesEnabled(False)
        self._updating = True
        self._removed_during_update = []
        if keys is None:
            self._stale = set(self._objects)
        else:
            keys = set(keys) if isinstance(keys, (list, tuple, set)) else {keys}
            self._stale = {
                key for key, record in self._objects.items()
                if record['source_path'] and record['source_path'][0] in keys
            }

    def end_update(self):
        try:
            self.remove_objects(list(self._stale))
            removed = list(dict.fromkeys(
                key for key in self._removed_during_update if key not in self._objects
            ))
            self._stale.clear()
            self._removed_during_update = []
            self._flush_item_widgets()
            self._refresh_group_states()
            return removed
        finally:
            self._updating = False
            self.updateEditorGeometries()
            self.setUpdatesEnabled(self._updates_were_enabled)

    def _detach_item(self, path):
        for column in range(self.columnCount()):
            widget = self._pending_widgets.pop((path, column), None)
            if widget is not None:
                widget.deleteLater()
        item = self._items.pop(path)
        self._buttons.pop(path, None)
        parent = item.parent()
        if parent is None:
            self.takeTopLevelItem(self.indexOfTopLevelItem(item))
        else:
            parent.takeChild(parent.indexOfChild(item))

    def remove_objects(self, object_ids):
        removed = []
        for object_id in object_ids:
            record = self._objects.pop(object_id, None)
            if record is None:
                continue
            path = record['path']
            self._index_object(object_id, record, remove=True)
            self._object_ids_by_path.pop(path, None)
            self._detach_item(path)
            self._stale.discard(object_id)
            removed.append(object_id)
        # Remove newly empty groups from the bottom up.
        for path in sorted(self._items, key=len, reverse=True):
            if path not in self._object_ids_by_path and self._items[path].childCount() == 0:
                self._detach_item(path)
        if self._updating:
            self._removed_during_update.extend(removed)
        else:
            self._refresh_group_states()
        return removed

    def clear(self):
        for widget in self._pending_widgets.values():
            widget.deleteLater()
        self._pending_widgets.clear()
        super().clear()
        self._objects.clear()
        self._items.clear()
        self._buttons.clear()
        self._object_ids_by_path.clear()
        self._members_by_path.clear()
        self._visible_by_path.clear()
        self._stale.clear()
        self._removed_during_update = []
        if self._updating:
            self.setUpdatesEnabled(self._updates_were_enabled)
        self._updating = False
