from PySide6.QtCore import Qt, QObject, Signal, QSize
from PySide6.QtWidgets import (QFrame, QVBoxLayout, QHBoxLayout, QSizePolicy,
                               QSpacerItem, QDialog, QFormLayout, QListWidgetItem, QWidget)
from PySide6.QtGui import QKeySequence, QColor, QIcon, QPainter, QPixmap
import copy
import webbrowser
from qfluentwidgets import (Action, BodyLabel, DropDownToolButton, SegmentedWidget, RoundMenu, \
                            SpinBox, DoubleSpinBox, CompactDoubleSpinBox, SwitchButton, Slider, ComboBox,
                            PushButton, PrimaryPushButton, CheckBox, LineEdit, ListWidget,
                            SimpleCardWidget, SubtitleLabel, ColorDialog, ScrollArea)
from qfluentwidgets import FluentIcon as FIF
from qfluentwidgets.common.style_sheet import CustomStyleSheet
from ui.renderProgress import RenderProgressRing
from .rt_lighting import DEFAULT_LIGHT_COLOR


def getCameraComboBox(parent):
    box = ComboBox(parent)
    box.setMinimumWidth(120)
    box.setSizePolicy(QSizePolicy.MinimumExpanding, QSizePolicy.Minimum)
    box.adjustSize()
    # box.setIcon(FIF.CAMERA)
    return box


class GLViewContextMenu(QObject):
    def __init__(self, parent=None, look_at_callback=None, material_callback=None):
        super().__init__(parent)

        self.look_at_callback = look_at_callback
        self.material_callback = material_callback
        self._lookAtPoint = None
        self._materialTarget = None

        self.menu = RoundMenu(parent=parent)
        self.lookAtAction = Action(text='Focus', parent=self)
        self.lookAtAction.triggered.connect(self._onLookAtTriggered)
        self.menu.addAction(self.lookAtAction)
        self.materialAction = Action(text='Material…', parent=self)
        self.materialAction.triggered.connect(self._onMaterialTriggered)
        self.menu.addAction(self.materialAction)

    def popupLookAtPoint(self, globalPos, point, material_target=None):
        self._lookAtPoint = point.copy() if hasattr(point, 'copy') else point
        self._materialTarget = material_target
        self.lookAtAction.setEnabled(point is not None)
        self.materialAction.setEnabled(material_target is not None)
        self.menu.popup(globalPos)

    def clearLookAtPoint(self):
        self._lookAtPoint = None
        self._materialTarget = None

    def _onMaterialTriggered(self):
        target = self._materialTarget
        self._materialTarget = None
        if target is not None and self.material_callback is not None:
            self.material_callback(target)

    def _onLookAtTriggered(self):
        if self._lookAtPoint is None or self.look_at_callback is None:
            return

        point = self._lookAtPoint
        self._lookAtPoint = None
        self.look_at_callback(point)


class LightingColorButton(PushButton):
    """A color swatch that keeps sRGB values independent of background color."""

    colorChanged = Signal()

    def __init__(self, color, parent=None):
        super().__init__(parent)
        self.setMinimumWidth(130)
        self.setColor(color)
        self.clicked.connect(self._choose_color)

    def color(self):
        return list(self._color)

    def setColor(self, color):
        self._color = [float(value) for value in color]
        swatch = QColor.fromRgbF(*self._color)
        self.setText(swatch.name().upper())
        icon = QPixmap(36, 36)
        icon.setDevicePixelRatio(2)
        icon.fill(Qt.GlobalColor.transparent)
        painter = QPainter(icon)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(QColor(128, 128, 128, 160))
        painter.setBrush(swatch)
        painter.drawRoundedRect(1, 1, 16, 16, 3, 3)
        painter.end()
        self.setIcon(QIcon(icon))
        self.setIconSize(QSize(18, 18))

    def _choose_color(self):
        dialog = ColorDialog(QColor.fromRgbF(*self._color), "Choose color", self.window())
        for field, text in ((dialog.yesButton, "OK"), (dialog.cancelButton, "Cancel"),
                            (dialog.editLabel, "Edit color"), (dialog.redLabel, "Red"),
                            (dialog.greenLabel, "Green"), (dialog.blueLabel, "Blue")):
            field.setText(text)
        dialog.colorChanged.connect(self._apply_color)
        dialog.exec()
        dialog.deleteLater()

    def _apply_color(self, chosen):
        self.setColor([chosen.redF(), chosen.greenF(), chosen.blueF()])
        self.colorChanged.emit()


class PathTraceLightingDialog(QDialog):
    """Edit a local lighting draft; only Apply/OK emits a validated copy."""

    lightingApplied = Signal(dict)
    lightingPreviewChanged = Signal(object)

    def __init__(self, lighting, parent=None):
        super().__init__(parent)
        from .rt_lighting import validate_lighting
        self.setWindowTitle("Ray Tracing Lighting")
        self.setObjectName("pathTraceLightingDialog")
        style = CustomStyleSheet(self)
        style.setCustomStyleSheet(
            "QDialog#pathTraceLightingDialog { background: #f3f3f3; }",
            "QDialog#pathTraceLightingDialog { background: #202020; }")
        style.apply(self)
        self.setMinimumSize(860, 540)
        self.resize(900, 720)
        self._loading = False
        self._lights = []
        self._selected = -1
        self._initial = validate_lighting(lighting)
        self._last_valid_preview = copy.deepcopy(self._initial)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 18, 20, 18)
        layout.setSpacing(16)
        environment = SimpleCardWidget(self)
        environment_layout = QVBoxLayout(environment)
        environment_layout.setContentsMargins(16, 14, 16, 16)
        environment_layout.setSpacing(14)
        environment_header = QHBoxLayout()
        environment_header.addWidget(SubtitleLabel("Environment", environment))
        self.environment_enabled = SwitchButton(environment)
        self.environment_enabled.setOnText("On")
        self.environment_enabled.setOffText("Off")
        self.environment_enabled.setAccessibleName("Environment lighting")
        environment_header.addWidget(self.environment_enabled)
        environment_header.addStretch()
        self.studio_enabled = CheckBox("Studio lighting", environment)
        environment_header.addWidget(self.studio_enabled)
        environment_layout.addLayout(environment_header)
        environment_row = QHBoxLayout()
        environment_row.setSpacing(12)
        environment_row.addWidget(BodyLabel("Color", environment))
        self.environment_color = LightingColorButton(DEFAULT_LIGHT_COLOR, environment)
        environment_row.addWidget(self.environment_color)
        environment_row.addStretch()
        environment_row.addWidget(BodyLabel("Intensity", environment))
        self.environment_intensity = self._number(0.0, 1000000.0, .05)
        self.environment_intensity.valueChanged.connect(self._edit_environment_intensity)
        environment_row.addWidget(self.environment_intensity)
        environment_layout.addLayout(environment_row)
        self.environment_enabled.checkedChanged.connect(self._toggle_environment)
        layout.addWidget(environment)

        content = QHBoxLayout()
        content.setSpacing(16)
        lights = SimpleCardWidget(self)
        left = QVBoxLayout(lights)
        left.setContentsMargins(14, 14, 14, 14)
        left.setSpacing(12)
        left.addWidget(SubtitleLabel("Lights", lights))
        self.preview_enabled = SwitchButton(lights)
        self.preview_enabled.setOnText("Preview lights")
        self.preview_enabled.setOffText("Preview lights")
        self.preview_enabled.setAccessibleName("Preview lights")
        self.preview_enabled.checkedChanged.connect(self._emit_preview)
        left.addWidget(self.preview_enabled)
        self.light_list = ListWidget(lights)
        self.light_list.setMinimumWidth(190)
        self.light_list.currentRowChanged.connect(self._select_light)
        self.light_list.itemChanged.connect(self._list_enabled_changed)
        left.addWidget(self.light_list, 1)
        light_buttons = QHBoxLayout()
        self.add_button = PushButton(FIF.ADD, "Add", lights)
        self.remove_button = PushButton(FIF.DELETE, "Remove", lights)
        self.add_button.clicked.connect(self.addLight)
        self.remove_button.clicked.connect(self.removeLight)
        light_buttons.addWidget(self.add_button)
        light_buttons.addWidget(self.remove_button)
        left.addLayout(light_buttons)
        content.addWidget(lights, 2)

        self.light_editor = SimpleCardWidget(self)
        card_layout = QVBoxLayout(self.light_editor)
        card_layout.setContentsMargins(4, 4, 4, 4)
        self.editor_scroll = ScrollArea(self.light_editor)
        self.editor_scroll.setWidgetResizable(True)
        self.editor_scroll.setStyleSheet("QScrollArea { background: transparent; border: 0; }")
        editor_content = QWidget()
        editor_content.setObjectName("lightingEditorContent")
        editor_content.setStyleSheet("QWidget#lightingEditorContent { background: transparent; }")
        self.editor_scroll.setWidget(editor_content)
        card_layout.addWidget(self.editor_scroll)
        editor_layout = QVBoxLayout(editor_content)
        editor_layout.setContentsMargins(12, 10, 12, 12)
        editor_layout.setSpacing(16)
        editor_header = QHBoxLayout()
        editor_header.addWidget(SubtitleLabel("Light", self.light_editor))
        editor_header.addStretch()
        self.light_enabled = CheckBox("Enabled", self.light_editor)
        editor_header.addWidget(self.light_enabled)
        editor_layout.addLayout(editor_header)
        form = QFormLayout()
        form.setVerticalSpacing(12)
        form.setHorizontalSpacing(12)
        form.setLabelAlignment(Qt.AlignmentFlag.AlignVCenter)
        form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        self.light_name = LineEdit(self.light_editor)
        self.light_name.setPlaceholderText("Light name")
        form.addRow(BodyLabel("Name", self.light_editor), self.light_name)
        self.light_type = ComboBox(self.light_editor)
        self.light_type.addItems(["Point", "Spot", "Area"])
        self.light_type.currentIndexChanged.connect(self._change_light_type)
        form.addRow(BodyLabel("Type", self.light_editor), self.light_type)
        self.position = []
        position_row = QHBoxLayout()
        position_row.setSpacing(8)
        for axis in "XYZ":
            value = self._number(-1000000.0, 1000000.0, .1, compact=True)
            value.setMinimumWidth(105)
            value.setPrefix(axis + " ")
            self.position.append(value)
            position_row.addWidget(value, 1)
        form.addRow(BodyLabel("Position", self.light_editor), position_row)
        self.light_color = LightingColorButton(DEFAULT_LIGHT_COLOR, self.light_editor)
        form.addRow(BodyLabel("Color", self.light_editor), self.light_color)
        self.light_intensity = self._number(0.0, 1000000.0, .25)
        form.addRow(BodyLabel("Intensity", self.light_editor), self.light_intensity)
        self.light_radius = self._number(0.0, 1000000.0, .05)
        self._type_rows = []

        def type_row(label, field, kinds):
            title = BodyLabel(label, self.light_editor)
            form.addRow(title, field)
            self._type_rows.append((title, field, kinds))

        type_row("Radius", self.light_radius, {"point"})
        self.direction = []
        direction_widget = QWidget(self.light_editor)
        direction_layout = QHBoxLayout(direction_widget)
        direction_layout.setContentsMargins(0, 0, 0, 0)
        direction_layout.setSpacing(8)
        for axis in "XYZ":
            value = self._number(-1000000.0, 1000000.0, .1, compact=True)
            value.setMinimumWidth(105)
            value.setPrefix(axis + " ")
            self.direction.append(value)
            direction_layout.addWidget(value, 1)
        type_row("Direction", direction_widget, {"spot", "area"})
        self.spot_inner_angle = self._number(0.0, 89.9999, 1.0)
        self.spot_outer_angle = self._number(.0001, 89.9999, 1.0)
        self.spot_inner_angle.setSuffix("°")
        self.spot_outer_angle.setSuffix("°")
        self.spot_inner_angle.setToolTip("Half cone angle in degrees")
        self.spot_outer_angle.setToolTip("Half cone angle in degrees")
        type_row("Inner angle", self.spot_inner_angle, {"spot"})
        type_row("Outer angle", self.spot_outer_angle, {"spot"})
        self.area_width = self._number(.0001, 1000000.0, .1)
        self.area_height = self._number(.0001, 1000000.0, .1)
        self.area_roll = self._number(-360000.0, 360000.0, 1.0)
        self.area_roll.setSuffix("°")
        self.area_roll.setToolTip("Rotation around direction")
        self.area_two_sided = SwitchButton(self.light_editor)
        self.area_two_sided.setOnText("On")
        self.area_two_sided.setOffText("Off")
        type_row("Width", self.area_width, {"area"})
        type_row("Height", self.area_height, {"area"})
        type_row("Roll", self.area_roll, {"area"})
        type_row("Two-sided", self.area_two_sided, {"area"})
        editor_layout.addLayout(form)
        editor_layout.addStretch()
        content.addWidget(self.light_editor, 4)
        layout.addLayout(content, 1)

        self.light_name.textEdited.connect(self._edit_light)
        self.light_enabled.toggled.connect(self._edit_light)
        self.light_color.colorChanged.connect(self._edit_light)
        self.area_two_sided.checkedChanged.connect(self._edit_light)
        for field in (*self.position, *self.direction, self.light_intensity, self.light_radius,
                      self.spot_inner_angle, self.spot_outer_angle, self.area_width,
                      self.area_height, self.area_roll):
            field.valueChanged.connect(self._edit_light)
        self.environment_color.colorChanged.connect(self._emit_preview)
        self.studio_enabled.toggled.connect(self._emit_preview)
        self.error_label = BodyLabel("", self)
        self.error_label.setWordWrap(True)
        self.error_label.setTextColor(QColor("#c42b1c"), QColor("#ff9999"))
        self.error_label.hide()
        layout.addWidget(self.error_label)
        footer = QHBoxLayout()
        footer.setSpacing(8)
        self.restore_button = PushButton("Restore defaults", self)
        self.restore_button.clicked.connect(self.restoreDefaults)
        footer.addWidget(self.restore_button)
        footer.addStretch()
        self.ok_button = PrimaryPushButton("OK", self)
        self.apply_button = PushButton("Apply", self)
        self.cancel_button = PushButton("Cancel", self)
        self.ok_button.clicked.connect(self._accept)
        self.apply_button.clicked.connect(self.apply)
        self.cancel_button.clicked.connect(self.reject)
        for button in (self.ok_button, self.apply_button, self.cancel_button):
            button.setMinimumWidth(88)
            footer.addWidget(button)
        for button in (self.add_button, self.remove_button, self.restore_button,
                       self.environment_color, self.light_color,
                       self.ok_button, self.apply_button, self.cancel_button):
            button.setAutoDefault(False)
        self.ok_button.setDefault(True)
        layout.addLayout(footer)
        self.setLighting(self._initial)

    def _number(self, minimum, maximum, step, compact=False):
        value = (CompactDoubleSpinBox if compact else DoubleSpinBox)(self)
        value.setRange(minimum, maximum)
        value.setDecimals(4)
        value.setSingleStep(step)
        value.setKeyboardTracking(False)
        value.setMinimumWidth(145)
        return value

    @staticmethod
    def _set_number(widget, value):
        # Keep API-provided finite values even outside normal interactive ranges.
        widget.setRange(min(widget.minimum(), value), max(widget.maximum(), value))
        widget.setValue(value)

    def setLighting(self, lighting):
        from .rt_lighting import validate_lighting
        values = validate_lighting(lighting)
        self._loading = True
        try:
            self.environment_color.setColor(values["environment_color"])
            self._environment_intensity = values["environment_intensity"]
            self._set_number(self.environment_intensity, self._environment_intensity)
            self.environment_enabled.setChecked(values["environment_enabled"])
            self._toggle_environment()
            self.studio_enabled.setChecked(values["studio_enabled"])
            self.preview_enabled.setChecked(values["preview_enabled"])
            self._lights = values["lights"]
            self._selected = -1
            self.light_list.clear()
            for index in range(len(self._lights)):
                self._append_item(index)
        finally:
            self._loading = False
        if self._lights:
            self.light_list.setCurrentRow(0)
        else:
            self._select_light(-1)
        self._emit_preview()

    def _append_item(self, index):
        light = self._lights[index]
        item = QListWidgetItem(light.get("name") or f"Light {index + 1}")
        item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
        item.setCheckState(Qt.CheckState.Checked if light["enabled"] else Qt.CheckState.Unchecked)
        self.light_list.addItem(item)

    def _select_light(self, index):
        if self._loading:
            return
        self._selected = index
        valid = 0 <= index < len(self._lights)
        self.light_editor.setEnabled(valid)
        self.remove_button.setEnabled(valid)
        if not valid:
            self.light_name.clear()
            return
        light = self._lights[index]
        self._loading = True
        try:
            self.light_name.setText(light.get("name", ""))
            self.light_enabled.setChecked(light["enabled"])
            for field, number in zip(self.position, light["position"]):
                self._set_number(field, number)
            self.light_color.setColor(light["color"])
            self._set_number(self.light_intensity, light["intensity"])
            kind = light["type"]
            self.light_type.setCurrentIndex(("point", "spot", "area").index(kind))
            self._set_number(self.light_radius, light.get("radius", .15))
            for field, number in zip(self.direction, light.get("direction", [0., 0., -1.])):
                self._set_number(field, number)
            self._set_number(self.spot_inner_angle, light.get("inner_angle", 20.))
            self._set_number(self.spot_outer_angle, light.get("outer_angle", 30.))
            self._set_number(self.area_width, light.get("width", 1.))
            self._set_number(self.area_height, light.get("height", 1.))
            self._set_number(self.area_roll, light.get("roll", 0.))
            self.area_two_sided.setChecked(light.get("two_sided", False))
            for title, field, kinds in self._type_rows:
                title.setVisible(kind in kinds)
                field.setVisible(kind in kinds)
        finally:
            self._loading = False

    def _change_light_type(self, index):
        if self._loading or not 0 <= self._selected < len(self._lights):
            return
        kind = ("point", "spot", "area")[index]
        previous = self._lights[self._selected]
        light = {key: copy.deepcopy(previous[key]) for key in
                 ("name", "enabled", "position", "color", "intensity")}
        light["type"] = kind
        if kind == "point":
            light["radius"] = .15
        else:
            light["direction"] = copy.deepcopy(previous.get("direction", [0., 0., -1.]))
            if kind == "spot":
                light.update(inner_angle=20., outer_angle=30.)
            else:
                light.update(width=1., height=1., roll=0., two_sided=False)
        self._lights[self._selected] = light
        self._select_light(self._selected)
        self._emit_preview()

    def _edit_light(self, *args):
        if self._loading or not 0 <= self._selected < len(self._lights):
            return
        light = self._lights[self._selected]
        source = self.sender()
        if source is self.light_name:
            light["name"] = self.light_name.text()
        elif source is self.light_enabled:
            light["enabled"] = self.light_enabled.isChecked()
        elif source is self.light_color:
            light["color"] = self.light_color.color()
        elif source is self.light_intensity:
            light["intensity"] = self.light_intensity.value()
        elif source is self.light_radius:
            light["radius"] = self.light_radius.value()
        elif source in self.position:
            light["position"][self.position.index(source)] = source.value()
        elif source in self.direction and light["type"] != "point":
            light["direction"][self.direction.index(source)] = source.value()
        else:
            fields = {self.spot_inner_angle: "inner_angle", self.spot_outer_angle: "outer_angle",
                      self.area_width: "width", self.area_height: "height", self.area_roll: "roll"}
            if source in fields and fields[source] in light:
                light[fields[source]] = source.value()
            elif source is self.area_two_sided and light["type"] == "area":
                light["two_sided"] = source.isChecked()
        self._loading = True
        try:
            item = self.light_list.item(self._selected)
            item.setText(self.light_name.text() or f"Light {self._selected + 1}")
            item.setCheckState(Qt.CheckState.Checked if self.light_enabled.isChecked()
                              else Qt.CheckState.Unchecked)
        finally:
            self._loading = False
        self._emit_preview()

    def _toggle_environment(self, enabled=None):
        enabled = self.environment_enabled.isChecked()
        self.environment_color.setEnabled(enabled)
        self.environment_intensity.setEnabled(enabled)
        self._emit_preview()

    def _edit_environment_intensity(self, value):
        if not self._loading:
            self._environment_intensity = value
            self._emit_preview()

    def _list_enabled_changed(self, item):
        if self._loading:
            return
        index = self.light_list.row(item)
        if not 0 <= index < len(self._lights):
            return
        enabled = item.checkState() == Qt.CheckState.Checked
        self._lights[index]["enabled"] = enabled
        if index == self._selected:
            self._loading = True
            self.light_enabled.setChecked(enabled)
            self._loading = False
        self._emit_preview()

    def addLight(self):
        names = {light.get("name") for light in self._lights}
        number = len(self._lights) + 1
        while f"Light {number}" in names:
            number += 1
        self._lights.append({"name": f"Light {number}", "type": "point", "position": [2., -2., 3.],
                             "color": list(DEFAULT_LIGHT_COLOR), "intensity": 10.,
                             "radius": .15, "enabled": True})
        self._loading = True
        self._append_item(len(self._lights) - 1)
        self._loading = False
        self.light_list.setCurrentRow(len(self._lights) - 1)
        self._emit_preview()

    def removeLight(self):
        if not 0 <= self._selected < len(self._lights):
            return
        index = self._selected
        self._loading = True
        try:
            self._lights.pop(index)
            self.light_list.takeItem(index)
            self._selected = -1
        finally:
            self._loading = False
        next_index = min(index, len(self._lights) - 1)
        self.light_list.setCurrentRow(next_index)
        self._select_light(next_index)
        self._emit_preview()

    def restoreDefaults(self):
        from .rt_lighting import DEFAULT_LIGHTING
        self.setLighting(DEFAULT_LIGHTING)

    def lighting(self):
        from .rt_lighting import validate_lighting
        return validate_lighting({
            "environment_enabled": self.environment_enabled.isChecked(),
            "environment_color": self.environment_color.color(),
            "environment_intensity": self._environment_intensity,
            "studio_enabled": self.studio_enabled.isChecked(),
            "preview_enabled": self.preview_enabled.isChecked(),
            "lights": self._lights,
        })

    def _emit_preview(self, *args):
        if self._loading:
            return False
        try:
            lighting = self.lighting()
        except (TypeError, ValueError):
            # Turning the overlay off must work even while another field is
            # temporarily invalid. Keep that draft untouched for correction.
            if self.sender() is not self.preview_enabled or self.preview_enabled.isChecked():
                return False
            lighting = copy.deepcopy(self._last_valid_preview)
            lighting["preview_enabled"] = False
        else:
            self.error_label.hide()
        self._last_valid_preview = copy.deepcopy(lighting)
        self.lightingPreviewChanged.emit(lighting)
        return True

    def apply(self):
        try:
            lighting = self.lighting()
        except (TypeError, ValueError) as exc:
            message = str(exc)
            if "direction" in message and "nonzero" in message:
                message = "Direction must be nonzero."
            elif "inner_angle" in message or "outer_angle" in message:
                message = "Use 0° ≤ Inner angle ≤ Outer angle < 90°, with Outer angle above 0°."
            self.error_label.setText(message)
            self.error_label.show()
            return False
        self.error_label.hide()
        self.lightingApplied.emit(lighting)
        return True

    def _accept(self):
        if self.apply():
            self.accept()


class GLSettingWidget(QObject):


    def __init__(self, parent=None, 
                 render_mode_callback=None,
                 flat_shading_callback=None, 
                 camera_control_callback=None, 
                 camera_persp_callback=None,
                 camera_view_callback=None,
                 reset_camera_callback=None, 
                 fov_callback=None,
                 far_callback=None,
                 near_callback=None,
                 grid_vis_callback=None,
                 axis_vis_callback=None,
                 axis_length_callback=None,
                 save_depth_callback=None,
                 save_rgba_callback=None,
                 copy_rgba_callback=None,
                 enable_ssao_callback=None,
                 ssao_kernel_size_callback=None,
                 ssao_strength_callback=None,
                 enable_msaa_callback=None,
                 msaa_samples_callback=None,
                 render_engine_callback=None,
                 pathtrace_settings_callback=None,
                 pathtrace_lighting_callback=None,
                 pathtrace_lighting_preview_callback=None):
        super().__init__()
        
        self.parent = parent
        self.render_mode_callback = render_mode_callback
        self.render_engine_callback = render_engine_callback
        self.pathtrace_settings_callback = pathtrace_settings_callback
        self.pathtrace_lighting_callback = pathtrace_lighting_callback
        self.pathtrace_lighting_preview_callback = pathtrace_lighting_preview_callback
        from .rt_lighting import validate_lighting
        self._lighting_config = validate_lighting({})
        self._renderer_status = {"engine": "raster", "requested_engine": "raster"}
        self._raster_menu_rows = []
        self._pathtrace_menu_rows = []
        self.flat_shading_callback = flat_shading_callback
        self.camera_control_callback = camera_control_callback
        self.camera_persp_callback = camera_persp_callback
        self.camera_view_callback = camera_view_callback
        self.reset_camera_callback = reset_camera_callback
        self.fov_callback = fov_callback
        self.far_callback = far_callback
        self.near_callback = near_callback
        self.grid_vis_callback = grid_vis_callback
        self.axis_vis_callback = axis_vis_callback
        self.axis_length_callback = axis_length_callback
        self.save_depth_callback = save_depth_callback
        self.save_rgba_callback = save_rgba_callback
        self.copy_rgba_callback = copy_rgba_callback
        self.enable_ssao_callback = enable_ssao_callback
        self.ssao_kernel_size_callback = ssao_kernel_size_callback
        self.ssao_strength_callback = ssao_strength_callback
        self.enable_msaa_callback = enable_msaa_callback
        self.msaa_samples_callback = msaa_samples_callback

        self._setup_ui()
        
    def _setup_ui(self):
        
        self.gl_setting_button = DropDownToolButton(FIF.SETTING, self.parent)
        self.gl_setting_button.setToolTip("Render settings")
        self.render_progress = RenderProgressRing(self.parent)
        
        self.gl_setting_Menu = RoundMenu(parent=self.parent)
        
        frame = QFrame()
        frame.setLayout(QVBoxLayout())
        frame.layout().setContentsMargins(0, 8, 0, 4)
        frame.layout().setSpacing(6)

        self.render_engine_toggle = SegmentedWidget(parent=self.gl_setting_Menu)
        self.render_engine_toggle.addItem("raster", "Raster")
        self.render_engine_toggle.addItem("pathtrace", "Ray Tracing")
        self.render_engine_toggle.setCurrentItem("raster")
        self.render_engine_toggle.setSizePolicy(QSizePolicy.MinimumExpanding, QSizePolicy.Minimum)
        self.render_engine_toggle.currentItemChanged.connect(self._on_render_engine_changed)
        frame.layout().addWidget(BodyLabel("Render Engine", parent=self.gl_setting_Menu))
        frame.layout().addWidget(self.render_engine_toggle)
        frame.adjustSize()
        self.gl_setting_Menu.addWidget(frame, selectable=False)
        self._setup_pathtrace_menu()

        frame = QFrame()
        frame.setLayout(QVBoxLayout())
        frame.layout().setContentsMargins(0, 4, 0, 4)
        frame.layout().setSpacing(6)
        self.gl_render_mode_combobox = SegmentedWidget(parent=self.gl_setting_Menu)
        self.gl_render_mode_combobox.addItem('0', ' Line ', lambda: self._on_render_mode_changed(0))
        self.gl_render_mode_combobox.addItem('1', 'Simple', lambda: self._on_render_mode_changed(1))
        self.gl_render_mode_combobox.addItem('2', 'Normal', lambda: self._on_render_mode_changed(2))
        self.gl_render_mode_combobox.addItem('3', 'Texture', lambda: self._on_render_mode_changed(3))
        self.gl_render_mode_combobox.addItem('4', 'AO', lambda: self._on_render_mode_changed(4))
        self.gl_render_mode_combobox.setCurrentItem('3')
        self.gl_render_mode_combobox.setSizePolicy(QSizePolicy.MinimumExpanding, QSizePolicy.Minimum)
        frame.layout().addWidget(BodyLabel("Render Mode", parent=self.gl_setting_Menu))
        frame.layout().addWidget(self.gl_render_mode_combobox)
        frame.adjustSize()
        self.gl_setting_Menu.addWidget(frame, selectable=False)
        self._remember_menu_row(self._raster_menu_rows)

        frame = QFrame()
        frame.setLayout(QVBoxLayout())
        frame.layout().setContentsMargins(0, 4, 0, 8)
        frame.layout().setSpacing(6)
        
        self.gl_camera_control_combobox = SegmentedWidget(parent=self.gl_setting_Menu)
        self.gl_camera_control_combobox.addItem('0', 'Arcball', lambda: self._on_camera_control_changed(0))
        self.gl_camera_control_combobox.addItem('1', ' Orbit ', lambda: self._on_camera_control_changed(1))
        self.gl_camera_control_combobox.setCurrentItem('1')
        self.gl_camera_control_combobox.setSizePolicy(QSizePolicy.MinimumExpanding, QSizePolicy.Minimum)
        
        self.gl_camera_perp_combobox = SegmentedWidget(parent=self.gl_setting_Menu)
        self.gl_camera_perp_combobox.addItem('0', 'Perspective', lambda: self._on_camera_persp_changed(0))
        self.gl_camera_perp_combobox.addItem('1', 'Orthographic', lambda: self._on_camera_persp_changed(1))
        self.gl_camera_perp_combobox.setCurrentItem('0')    
        self.gl_camera_perp_combobox.setSizePolicy(QSizePolicy.MinimumExpanding, QSizePolicy.Minimum)
        
        
        self.gl_camera_view_combobox = SegmentedWidget(parent=self.gl_setting_Menu)
        self.gl_camera_view_combobox.addItem('0', '+X', lambda: self._on_camera_view_changed(0))
        self.gl_camera_view_combobox.addItem('1', '-X', lambda: self._on_camera_view_changed(1))
        self.gl_camera_view_combobox.addItem('2', '+Y', lambda: self._on_camera_view_changed(2))
        self.gl_camera_view_combobox.addItem('3', '-Y', lambda: self._on_camera_view_changed(3))
        self.gl_camera_view_combobox.addItem('4', '+Z', lambda: self._on_camera_view_changed(4))
        self.gl_camera_view_combobox.addItem('5', '-Z', lambda: self._on_camera_view_changed(5))
        self.gl_camera_view_combobox.addItem('6', 'Free', lambda: self._on_camera_view_changed(6))
        self.gl_camera_view_combobox.setCurrentItem('6')    
        self.gl_camera_view_combobox.setSizePolicy(QSizePolicy.MinimumExpanding, QSizePolicy.Minimum)
        
        
        
        frame.layout().addWidget(BodyLabel("Camera Control", parent=self.gl_setting_Menu))
        frame.layout().addWidget(self.gl_camera_control_combobox)
        frame.layout().addWidget(BodyLabel("Camera Projection", parent=self.gl_setting_Menu))
        frame.layout().addWidget(self.gl_camera_perp_combobox)
        frame.layout().addWidget(BodyLabel("Camera View", parent=self.gl_setting_Menu))
        frame.layout().addWidget(self.gl_camera_view_combobox)
        frame.adjustSize()

        self.gl_setting_Menu.addWidget(frame, selectable=False)
        self.gl_setting_Menu.addSeparator()
        
        frame = QFrame()
        frame.setLayout(QHBoxLayout())
        frame.layout().setContentsMargins(0, 6, 0, 6)
        frame.layout().setSpacing(20)
        self.fov_spinbox = SpinBox(parent=self.gl_setting_Menu)
        self.fov_spinbox.setSizePolicy(QSizePolicy.MinimumExpanding, QSizePolicy.Minimum)
        self.fov_spinbox.setRange(1, 180)
        self.fov_spinbox.setValue(60)
        self.fov_spinbox.setSuffix('°')
        self.fov_spinbox.valueChanged.connect(self._on_fov_changed)
        fov_label = BodyLabel("FOV", parent=self.gl_setting_Menu)
        fov_label.setSizePolicy(QSizePolicy.Minimum, QSizePolicy.Minimum)
        frame.layout().addWidget(fov_label)
        frame.layout().addWidget(self.fov_spinbox)
        frame.adjustSize()
        
        self.gl_setting_Menu.addWidget(frame, selectable=False)
        
        frame = QFrame()
        frame.setLayout(QHBoxLayout())
        frame.layout().setContentsMargins(0, 6, 0, 6)
        frame.layout().setSpacing(20)
        self.far_spinbox = SpinBox(parent=self.gl_setting_Menu)
        self.far_spinbox.setSizePolicy(QSizePolicy.MinimumExpanding, QSizePolicy.Minimum)
        self.far_spinbox.setRange(1, 100000)
        self.far_spinbox.setValue(1000)
        self.far_spinbox.setSuffix('m')
        self.far_spinbox.valueChanged.connect(self._on_far_changed)
        far_label = BodyLabel("Far", parent=self.gl_setting_Menu)
        far_label.setSizePolicy(QSizePolicy.Minimum, QSizePolicy.Minimum)

        self.near_spinbox = DoubleSpinBox(parent=self.gl_setting_Menu)
        self.near_spinbox.setSizePolicy(QSizePolicy.MinimumExpanding, QSizePolicy.Minimum)
        self.near_spinbox.setRange(0.0001, 10)
        self.near_spinbox.setValue(0.100)
        self.near_spinbox.setSingleStep(0.001)
        self.near_spinbox.setSuffix('m')
        self.near_spinbox.valueChanged.connect(self._on_near_changed)
        near_label = BodyLabel("Near", parent=self.gl_setting_Menu)
        near_label.setSizePolicy(QSizePolicy.Minimum, QSizePolicy.Minimum)
        frame.layout().addWidget(near_label)
        frame.layout().addWidget(self.near_spinbox)
        
        frame.layout().addWidget(far_label)
        frame.layout().addWidget(self.far_spinbox)
        frame.adjustSize()
        
        self.gl_setting_Menu.addWidget(frame, selectable=False)
        
        self.gl_setting_Menu.addSeparator()
        

        
        
        self.flat_shading_toggle = SwitchButton(parent=self.gl_setting_Menu)
        self.flat_shading_toggle.setChecked(False)
        self.flat_shading_toggle.checkedChanged.connect(self._on_flat_shading_changed)

        frame = QFrame()
        fs_layout = QHBoxLayout()
        fs_layout.setContentsMargins(0, 6, 0, 6)
        fs_layout.addWidget(BodyLabel("Flat Shading", parent=self.gl_setting_Menu))
        fs_layout.addItem(QSpacerItem(40, 20, QSizePolicy.Expanding, QSizePolicy.Minimum))
        fs_layout.addWidget(self.flat_shading_toggle)
        frame.setLayout(fs_layout)
        frame.adjustSize()
        self.gl_setting_Menu.addWidget(frame, selectable=False)

        frame = QFrame()
        frame.setLayout(QHBoxLayout())
        frame.layout().setContentsMargins(0, 6, 0, 6)
        frame.layout().setSpacing(20)
        self.enable_msaa_toggle = SwitchButton(parent=self.gl_setting_Menu)
        self.enable_msaa_toggle.setChecked(True)
        self.enable_msaa_toggle.checkedChanged.connect(self._on_msaa_visibility_changed)
        frame.layout().addWidget(BodyLabel("MSAA", parent=self.gl_setting_Menu))
        frame.layout().addItem(QSpacerItem(40, 20, QSizePolicy.Expanding, QSizePolicy.Minimum))
        frame.layout().addWidget(self.enable_msaa_toggle)
        frame.adjustSize()
        self.gl_setting_Menu.addWidget(frame, selectable=False)

        frame = QFrame()
        frame.setLayout(QHBoxLayout())
        frame.layout().setContentsMargins(0, 6, 0, 6)
        frame.layout().setSpacing(20)
        frame.layout().addWidget(BodyLabel("MSAA Samples", parent=self.gl_setting_Menu))
        self.msaa_samples_spinbox = SpinBox(parent=self.gl_setting_Menu)
        self.msaa_samples_spinbox.setRange(2, 32)
        self.msaa_samples_spinbox.setValue(4)
        self.msaa_samples_spinbox.setSingleStep(2)
        self.msaa_samples_spinbox.setSuffix('x')
        self.msaa_samples_spinbox.valueChanged.connect(self._on_msaa_samples_changed)
        frame.layout().addWidget(self.msaa_samples_spinbox)
        frame.adjustSize()
        self.gl_setting_Menu.addWidget(frame, selectable=False)
        
        
        frame = QFrame()
        frame.setLayout(QHBoxLayout())
        frame.layout().setContentsMargins(0, 6, 0, 6)
        frame.layout().setSpacing(20)
        self.enable_ssao_toggle = SwitchButton(parent=self.gl_setting_Menu)
        self.enable_ssao_toggle.setChecked(True)
        self.enable_ssao_toggle.checkedChanged.connect(self._on_ssao_visibility_changed)
        enable_ssao_label = BodyLabel("SSAO", parent=self.gl_setting_Menu)
        frame.layout().addWidget(enable_ssao_label)
        frame.layout().addItem(QSpacerItem(40, 20, QSizePolicy.Expanding, QSizePolicy.Minimum))
        frame.layout().addWidget(self.enable_ssao_toggle)
        frame.adjustSize()
        self.gl_setting_Menu.addWidget(frame, selectable=False)
        self._remember_menu_row(self._raster_menu_rows)

        frame = QFrame()
        frame.setLayout(QHBoxLayout())
        frame.layout().setContentsMargins(0, 6, 0, 6)
        frame.layout().setSpacing(20)
        ssao_kernel_label = BodyLabel("AO Kernel", parent=self.gl_setting_Menu)
        frame.layout().addWidget(ssao_kernel_label)
        self.ssao_kernel_size_spinbox = SpinBox(parent=self.gl_setting_Menu)
        self.ssao_kernel_size_spinbox.setRange(8, 128)
        self.ssao_kernel_size_spinbox.setValue(64)
        self.ssao_kernel_size_spinbox.setSingleStep(8)
        self.ssao_kernel_size_spinbox.valueChanged.connect(self._on_ssao_kernel_size_changed)
        frame.layout().addWidget(self.ssao_kernel_size_spinbox)

        ssao_strength_label = BodyLabel("AO Mag.", parent=self.gl_setting_Menu)
        frame.layout().addWidget(ssao_strength_label)
        self.ssao_strength_spinbox = SpinBox(parent=self.gl_setting_Menu)
        self.ssao_strength_spinbox.setRange(1, 1000)
        self.ssao_strength_spinbox.setValue(60)
        self.ssao_strength_spinbox.setSingleStep(1)
        self.ssao_strength_spinbox.valueChanged.connect(self._on_ssao_strength_changed)
        frame.layout().addWidget(self.ssao_strength_spinbox)

        frame.adjustSize()
        self.gl_setting_Menu.addWidget(frame, selectable=False)
        self._remember_menu_row(self._raster_menu_rows)

        self.gl_setting_Menu.addSeparator()

        frame = QFrame()
        frame.setLayout(QHBoxLayout())
        frame.layout().setContentsMargins(0, 6, 0, 6)
        frame.layout().setSpacing(20)
        self.grid_control_toggle = SwitchButton(parent=self.gl_setting_Menu)
        self.grid_control_toggle.setChecked(True)
        self.grid_control_toggle.checkedChanged.connect(self._on_grid_visibility_changed)
        grid_control_label = BodyLabel("Grid Visibility", parent=self.gl_setting_Menu)
        frame.layout().addWidget(grid_control_label)
        frame.layout().addItem(QSpacerItem(40, 20, QSizePolicy.Expanding, QSizePolicy.Minimum))
        frame.layout().addWidget(self.grid_control_toggle)
        frame.adjustSize()
        self.gl_setting_Menu.addWidget(frame, selectable=False)
        
        
        frame = QFrame()
        frame.setLayout(QHBoxLayout())
        frame.layout().setContentsMargins(0, 6, 0, 6)
        frame.layout().setSpacing(20)
        self.axis_control_toggle = SwitchButton(parent=self.gl_setting_Menu)
        self.axis_control_toggle.setChecked(True)
        self.axis_control_toggle.checkedChanged.connect(self._on_axis_visibility_changed)
        axis_control_label = BodyLabel("Axis Visibility", parent=self.gl_setting_Menu)
        frame.layout().addWidget(axis_control_label)
        frame.layout().addItem(QSpacerItem(40, 20, QSizePolicy.Expanding, QSizePolicy.Minimum))
        frame.layout().addWidget(self.axis_control_toggle)
        frame.adjustSize()
        self.gl_setting_Menu.addWidget(frame, selectable=False)

        frame = QFrame()
        frame.setLayout(QHBoxLayout())
        frame.layout().setContentsMargins(0, 6, 0, 6)
        frame.layout().setSpacing(20)
        self.axis_size_slider = Slider(parent=self.gl_setting_Menu)
        self.axis_size_slider.setOrientation(Qt.Horizontal)
        self.axis_size_slider.setRange(1, 100)
        self.axis_size_slider.setValue(1)
        self.axis_size_slider.valueChanged.connect(self._on_axis_length_changed)
        axis_size_label = BodyLabel("Axis Size", parent=self.gl_setting_Menu)
        frame.layout().addWidget(axis_size_label)
        frame.layout().addWidget(self.axis_size_slider)
        frame.adjustSize()
        self.gl_setting_Menu.addWidget(frame, selectable=False)


        self.gl_setting_Menu.addSeparator()

        action_resetCamera = Action(FIF.CANCEL, 'Reset Camera')
        action_resetCamera.triggered.connect(self._on_reset_camera)
        # action_resetCamera.setShortcut(QKeySequence("DoubleClick"))
        
        self.gl_setting_Menu.addActions([
            action_resetCamera,
        ])
        
        self.gl_setting_Menu.addSeparator()
        
        
        action_saveDepth = Action(FIF.SAVE, 'Save Depth Maps')
        action_saveDepth.triggered.connect(self._on_save_depth)

        action_saveRGBA = Action(FIF.SAVE, 'Save RGBA Maps')
        action_saveRGBA.triggered.connect(self._on_save_rgba)

        action_copyRGBA = Action(FIF.COPY, 'Copy RGBA Image')
        action_copyRGBA.triggered.connect(self._on_copy_rgba)

        self.gl_setting_Menu.addActions([
            action_saveDepth,
            action_saveRGBA,
            action_copyRGBA,
        ])
        
        self.gl_setting_Menu.addSeparator()
        
        self.action_github = Action(FIF.GITHUB, 'GitHub')
        self.action_github.triggered.connect(lambda: webbrowser.open('https://github.com/KaifengT/Batch3D'))

        self.gl_setting_Menu.addActions([
            self.action_github,
        ])

        self.gl_setting_button.setMenu(self.gl_setting_Menu)
        self.gl_setting_button.adjustSize()
        self._sync_raster_controls()
    
    def _setup_pathtrace_menu(self):
        self.pathtrace_menu = RoundMenu("Ray Tracing Settings", parent=self.gl_setting_Menu)
        frame = QFrame()
        frame.setLayout(QVBoxLayout())
        frame.layout().setContentsMargins(12, 10, 12, 10)
        self.pathtrace_samples_spinbox = SpinBox(parent=frame)
        self.pathtrace_samples_spinbox.setMinimumWidth(160)
        self.pathtrace_samples_spinbox.setRange(1, 16384)
        self.pathtrace_samples_spinbox.setValue(256)
        self.pathtrace_bounces_spinbox = SpinBox(parent=frame)
        self.pathtrace_bounces_spinbox.setMinimumWidth(160)
        self.pathtrace_bounces_spinbox.setRange(1, 32)
        self.pathtrace_bounces_spinbox.setValue(8)
        self.pathtrace_denoise_toggle = SwitchButton(parent=frame)
        self.pathtrace_denoise_toggle.setChecked(True)
        self.pathtrace_exposure_spinbox = DoubleSpinBox(parent=frame)
        self.pathtrace_exposure_spinbox.setMinimumWidth(160)
        self.pathtrace_exposure_spinbox.setRange(-10.0, 10.0)
        self.pathtrace_exposure_spinbox.setDecimals(2)
        self.pathtrace_exposure_spinbox.setSingleStep(0.25)
        self.pathtrace_exposure_spinbox.setValue(0.0)
        self.pathtrace_exposure_spinbox.setSuffix(" EV")
        for label, widget in (
                ("Max samples", self.pathtrace_samples_spinbox),
                ("Max bounces", self.pathtrace_bounces_spinbox),
                ("Denoise", self.pathtrace_denoise_toggle),
                ("Exposure", self.pathtrace_exposure_spinbox)):
            row = QHBoxLayout()
            row.addWidget(BodyLabel(label, parent=frame))
            row.addStretch()
            row.addWidget(widget)
            frame.layout().addLayout(row)
        for widget in (self.pathtrace_samples_spinbox, self.pathtrace_bounces_spinbox,
                       self.pathtrace_exposure_spinbox):
            widget.valueChanged.connect(self._on_pathtrace_settings_changed)
        self.pathtrace_denoise_toggle.checkedChanged.connect(self._on_pathtrace_settings_changed)
        frame.adjustSize()
        # RoundMenu reserves an item inset; leave room without forcing the
        # embedded frame wider than its viewport.
        frame.resize(max(300, frame.width() + 24), frame.height())
        self.pathtrace_menu.addWidget(frame, selectable=False)
        self.gl_setting_Menu.addMenu(self.pathtrace_menu)
        self._remember_menu_row(self._pathtrace_menu_rows)
        self.pathtrace_lighting_action = Action(text="Ray Tracing Lighting…", parent=self)
        self.pathtrace_lighting_action.triggered.connect(self._open_lighting_dialog)
        self.gl_setting_Menu.addAction(self.pathtrace_lighting_action)
        self._remember_menu_row(self._pathtrace_menu_rows)

    def _remember_menu_row(self, rows):
        item = self.gl_setting_Menu.view.item(self.gl_setting_Menu.view.count() - 1)
        rows.append((item, QSize(item.sizeHint())))

    def _set_menu_rows_visible(self, rows, visible):
        changed = False
        for item, size in rows:
            if item.isHidden() == (not visible):
                continue
            # RoundMenu counts every item's sizeHint, including hidden rows.
            # Collapse the hint as well so the popup actually becomes smaller.
            item.setHidden(not visible)
            item.setSizeHint(size if visible else QSize(0, 0))
            widget = self.gl_setting_Menu.view.itemWidget(item)
            if widget is not None:
                widget.setVisible(visible)
            changed = True
        return changed

    def _pathtrace_lighting(self):
        return copy.deepcopy(self._lighting_config)

    def setPathTraceLighting(self, settings, notify=False):
        from .rt_lighting import validate_lighting
        self._lighting_config = validate_lighting(settings, self._lighting_config)
        if notify and self.pathtrace_lighting_callback:
            self.pathtrace_lighting_callback(self._pathtrace_lighting())

    def _open_lighting_dialog(self):
        self.gl_setting_Menu.hide()
        dialog = PathTraceLightingDialog(self._pathtrace_lighting(), self.parent)
        dialog.lightingApplied.connect(lambda lighting: self.setPathTraceLighting(lighting, notify=True))
        preview_callback = self.pathtrace_lighting_preview_callback
        if preview_callback:
            dialog.lightingPreviewChanged.connect(preview_callback)
            dialog._emit_preview()
        try:
            dialog.exec()
        finally:
            if preview_callback:
                preview_callback(None)
            dialog.deleteLater()

    def _pathtrace_settings(self):
        return {
            "max_samples": self.pathtrace_samples_spinbox.value(),
            "max_bounces": self.pathtrace_bounces_spinbox.value(),
            "denoise": self.pathtrace_denoise_toggle.isChecked(),
            "exposure": self.pathtrace_exposure_spinbox.value(),
        }

    def setPathTraceSettings(self, settings, notify=False):
        from .raytracing import validate_settings
        values = validate_settings(settings, self._pathtrace_settings())
        for key, widget in (
                ("max_samples", self.pathtrace_samples_spinbox),
                ("max_bounces", self.pathtrace_bounces_spinbox),
                ("denoise", self.pathtrace_denoise_toggle),
                ("exposure", self.pathtrace_exposure_spinbox)):
            blocked = widget.blockSignals(True)
            try:
                if key == "denoise":
                    widget.setChecked(values[key])
                else:
                    widget.setValue(values[key])
            finally:
                widget.blockSignals(blocked)
        if notify:
            self._on_pathtrace_settings_changed()

    def _on_render_engine_changed(self, engine):
        self._renderer_status.update(
            requested_engine=engine, engine=engine,
            state="initializing" if engine == "pathtrace" else "raster")
        self._sync_raster_controls()
        if self.render_engine_callback:
            self.render_engine_callback(engine)

    def _on_pathtrace_settings_changed(self, *args):
        if self.pathtrace_settings_callback:
            self.pathtrace_settings_callback(self._pathtrace_settings())

    def _sync_raster_controls(self):
        requested = self._renderer_status.get("requested_engine", self._renderer_status.get("engine"))
        # Camera movement temporarily uses raster preview; keep the menu stable.
        active = requested == "pathtrace" and self._renderer_status.get("state") not in ("error", "closed")
        self.gl_render_mode_combobox.setEnabled(not active)
        self.enable_ssao_toggle.setEnabled(not active)
        ssao = self.enable_ssao_toggle.isChecked() and not active
        self.ssao_kernel_size_spinbox.setEnabled(ssao)
        self.ssao_strength_spinbox.setEnabled(ssao)
        changed = self._set_menu_rows_visible(self._raster_menu_rows, not active)
        changed = self._set_menu_rows_visible(self._pathtrace_menu_rows, active) or changed
        if not active:
            menu = self.gl_setting_Menu
            if menu.lastHoverSubMenuItem is self.pathtrace_menu.menuItem:
                menu.timer.stop()
                menu.lastHoverItem = None
                menu.lastHoverSubMenuItem = None
            if self.pathtrace_menu.isVisible():
                self.pathtrace_menu.isHideBySystem = False
                self.pathtrace_menu.hide()
        if changed:
            self.gl_setting_Menu.view.doItemsLayout()
            self.gl_setting_Menu.view.adjustSize()
            self.gl_setting_Menu.adjustSize()
            menu = self.gl_setting_Menu
            if menu.isVisible() and menu.screen() is not None:
                bounds = menu.screen().availableGeometry()
                menu.move(max(bounds.left(), min(menu.x(), bounds.right() - menu.width() + 1)),
                          max(bounds.top(), min(menu.y(), bounds.bottom() - menu.height() + 1)))

    def setRendererStatus(self, status):
        """Reflect requested/effective engines without firing renderer callbacks."""
        self._renderer_status = dict(status)
        requested = status.get("requested_engine", status.get("engine", "raster"))
        blocked = self.render_engine_toggle.blockSignals(True)
        self.render_engine_toggle.setCurrentItem(requested)
        self.render_engine_toggle.blockSignals(blocked)
        reason = str(status.get("reason") or "")
        self.gl_setting_button.setToolTip(f"Ray tracing unavailable: {reason}" if reason else "Render settings")
        self.render_progress.setRendererStatus(status)
        self._sync_raster_controls()

    def _on_render_mode_changed(self, mode):
        if self.render_mode_callback:
            self.render_mode_callback(mode)
    
    def _on_flat_shading_changed(self, checked):
        if self.flat_shading_callback:
            self.flat_shading_callback(checked)

    def _on_camera_control_changed(self, index):
        if self.camera_control_callback:
            self.camera_control_callback(index)
    
    def _on_camera_persp_changed(self, index):
        if self.camera_persp_callback:
            self.camera_persp_callback(index)
            
    def _on_camera_view_changed(self, index):
        if self.camera_view_callback:
            self.camera_view_callback(index)
            
    def _on_fov_changed(self, value):
        if self.fov_callback:
            self.fov_callback(value)
            
    def _on_far_changed(self, value):
        if self.far_callback:
            self.far_callback(value)
            
    def _on_near_changed(self, value):
        if self.near_callback:
            self.near_callback(value)
            
    def _on_grid_visibility_changed(self, state):
        if self.grid_vis_callback:
            self.grid_vis_callback(state)

    def _on_axis_visibility_changed(self, state):
        if self.axis_vis_callback:
            self.axis_vis_callback(state)
            
    def _on_axis_length_changed(self, length):
        if self.axis_length_callback:
            self.axis_length_callback(length)
            
    def _on_reset_camera(self):
        if self.reset_camera_callback:
            self.reset_camera_callback()
    
    def _on_save_depth(self):
        if self.save_depth_callback:
            self.save_depth_callback()
    
    def _on_save_rgba(self):
        if self.save_rgba_callback:
            self.save_rgba_callback()

    def _on_copy_rgba(self):
        if self.copy_rgba_callback:
            self.copy_rgba_callback()
            
    def _on_ssao_visibility_changed(self, state):
        if self.enable_ssao_callback:
            self.enable_ssao_callback(state)
            

        self._sync_raster_controls()
        
    def _on_ssao_kernel_size_changed(self, size):
        if self.ssao_kernel_size_callback:
            self.ssao_kernel_size_callback(size)

    def _on_ssao_strength_changed(self, strength):
        if self.ssao_strength_callback:
            self.ssao_strength_callback(strength)

    def _on_msaa_visibility_changed(self, state):
        if self.enable_msaa_callback:
            self.enable_msaa_callback(state)

        self.msaa_samples_spinbox.setEnabled(state)

    def _on_msaa_samples_changed(self, samples):
        if self.msaa_samples_callback:
            self.msaa_samples_callback(samples)

    def move(self, x, y):
        self.gl_setting_button.move(x, y)
        self.render_progress.move(x - self.render_progress.width() - 8,
                                  y + (self.gl_setting_button.height() - self.render_progress.height()) // 2)
        self.render_progress.raise_()
    
    def get_button(self):
        return self.gl_setting_button
    
    def get_menu(self):
        return self.gl_setting_Menu

    def getSettings(self) -> dict:
        
        return {
            'render_engine': self.render_engine_toggle.currentRouteKey(),
            'pathtrace_settings': self._pathtrace_settings(),
            'pathtrace_lighting': self._pathtrace_lighting(),
            'render_mode': self.gl_render_mode_combobox.currentRouteKey(),
            'camera_control': self.gl_camera_control_combobox.currentRouteKey(),
            'camera_persp': self.gl_camera_perp_combobox.currentRouteKey(),
            'camera_view': self.gl_camera_view_combobox.currentRouteKey(),
            'fov': self.fov_spinbox.value(),
            'far': self.far_spinbox.value(),
            'near': self.near_spinbox.value(),
            'grid_visible': self.grid_control_toggle.isChecked(),
            'axis_visible': self.axis_control_toggle.isChecked(),
            'axis_length': self.axis_size_slider.value(),
            'flat_shading': self.flat_shading_toggle.isChecked(),
            'msaa_enabled': self.enable_msaa_toggle.isChecked(),
            'msaa_samples': self.msaa_samples_spinbox.value(),
            'ssao_enabled': self.enable_ssao_toggle.isChecked(),
            'ssao_kernel_size': self.ssao_kernel_size_spinbox.value(),
            'ssao_strength': self.ssao_strength_spinbox.value()
        }
        
    def setSettings(self, settings: dict):

        # SegmentedWidget manually trigger
        render_mode = settings.get('render_mode', self.gl_render_mode_combobox.currentRouteKey())
        self.gl_render_mode_combobox.setCurrentItem(render_mode)
        self._on_render_mode_changed(int(render_mode))
        
        camera_control = settings.get('camera_control', self.gl_camera_control_combobox.currentRouteKey())
        self.gl_camera_control_combobox.setCurrentItem(camera_control)
        self._on_camera_control_changed(int(camera_control))
        
        camera_persp = settings.get('camera_persp', self.gl_camera_perp_combobox.currentRouteKey())
        self.gl_camera_perp_combobox.setCurrentItem(camera_persp)
        self._on_camera_persp_changed(int(camera_persp))
        
        camera_view = settings.get('camera_view', self.gl_camera_view_combobox.currentRouteKey())
        self.gl_camera_view_combobox.setCurrentItem(camera_view)
        self._on_camera_view_changed(int(camera_view))
        
        # auto signal
        self.fov_spinbox.setValue(settings.get('fov', self.fov_spinbox.value()))
        self.far_spinbox.setValue(settings.get('far', self.far_spinbox.value()))
        self.near_spinbox.setValue(settings.get('near', self.near_spinbox.value()))
        self.grid_control_toggle.setChecked(settings.get('grid_visible', self.grid_control_toggle.isChecked()))
        self.axis_control_toggle.setChecked(settings.get('axis_visible', self.axis_control_toggle.isChecked()))
        self.axis_size_slider.setValue(settings.get('axis_length', self.axis_size_slider.value()))
        self.enable_msaa_toggle.setChecked(settings.get('msaa_enabled', self.enable_msaa_toggle.isChecked()))
        self.msaa_samples_spinbox.setValue(settings.get('msaa_samples', self.msaa_samples_spinbox.value()))
        self.msaa_samples_spinbox.setEnabled(self.enable_msaa_toggle.isChecked())
        self.enable_ssao_toggle.setChecked(settings.get('ssao_enabled', self.enable_ssao_toggle.isChecked()))
        self.flat_shading_toggle.setChecked(settings.get('flat_shading', self.flat_shading_toggle.isChecked()))
        self.ssao_kernel_size_spinbox.setValue(settings.get('ssao_kernel_size', self.ssao_kernel_size_spinbox.value()))
        self.ssao_strength_spinbox.setValue(settings.get('ssao_strength', self.ssao_strength_spinbox.value()))

        if 'pathtrace_settings' in settings:
            self.setPathTraceSettings(settings['pathtrace_settings'], notify=True)
        if 'pathtrace_lighting' in settings:
            self.setPathTraceLighting(settings['pathtrace_lighting'], notify=True)
        if 'render_engine' in settings:
            engine = settings['render_engine']
            if engine not in ('raster', 'pathtrace'):
                raise ValueError("render_engine must be 'raster' or 'pathtrace'")
            blocked = self.render_engine_toggle.blockSignals(True)
            self.render_engine_toggle.setCurrentItem(engine)
            self.render_engine_toggle.blockSignals(blocked)
            self._on_render_engine_changed(engine)
        self._sync_raster_controls()
