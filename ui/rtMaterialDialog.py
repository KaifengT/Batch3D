"""Fluent editor for partial ray-tracing material overrides."""
from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QDialog, QFormLayout, QHBoxLayout, QVBoxLayout
from qfluentwidgets import (CheckBox, DoubleSpinBox, PushButton,
                            PrimaryPushButton, SimpleCardWidget, SubtitleLabel)
from qfluentwidgets.common.style_sheet import CustomStyleSheet

from glw.raytracing import GLASS_MATERIAL, material_for_mesh, validate_material


_FROM_MESH = object()


class RayTracingMaterialDialog(QDialog):
    """Edit a draft; unchecked fields inherit the mesh's source material."""

    FIELDS = (("transmission", "Transmission", 0.0, 1.0),
              ("ior", "IOR", 1.0, 3.0),
              ("roughness", "Roughness", 0.0, 1.0),
              ("metallic", "Metallic", 0.0, 1.0))

    def __init__(self, obj, overrides=_FROM_MESH, parent=None):
        super().__init__(parent)
        # Import only when opening the editor, so both GL menus and the tree
        # can use this dialog without a module-level import cycle.
        from glw.GLMenu import LightingColorButton

        self.setWindowTitle("Ray Tracing Material")
        self.setObjectName("rayTracingMaterialDialog")
        style = CustomStyleSheet(self)
        style.setCustomStyleSheet(
            "QDialog#rayTracingMaterialDialog { background: #f3f3f3; }",
            "QDialog#rayTracingMaterialDialog { background: #202020; }")
        style.apply(self)
        self.setMinimumWidth(400)
        self.resize(460, 500)
        if overrides is _FROM_MESH:
            overrides = obj.getProp("rt_material", None)
        self._overrides = validate_material(overrides) or {}
        self._draft_values = {}
        self.fields = {}

        class InheritedMaterial:
            def __getattr__(self, name):
                return getattr(obj, name)

            def getProp(self, key, default=None):
                return None if key == "rt_material" else obj.getProp(key, default)

        self._inherited = material_for_mesh(InheritedMaterial())
        self._inherited_color = self._srgb_color(self._inherited["base_color"][:3])
        self._inherited_emission_color = self._srgb_color(
            self._inherited.get("emission_color", [0., 0., 0.]))
        self._inherited.setdefault("emission_strength", 1.0)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 18, 20, 18)
        layout.setSpacing(16)
        card = SimpleCardWidget(self)
        card_layout = QVBoxLayout(card)
        card_layout.setContentsMargins(16, 14, 16, 16)
        card_layout.setSpacing(14)
        card_layout.addWidget(SubtitleLabel("Material", card))
        form = QFormLayout()
        form.setHorizontalSpacing(20)
        form.setVerticalSpacing(12)
        form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        form.setLabelAlignment(Qt.AlignmentFlag.AlignVCenter)

        self.color_enabled = CheckBox("Color", card)
        self.color_enabled.setToolTip("Override source color")
        self.color_enabled.setChecked("base_color" in self._overrides)
        self.color_button = LightingColorButton(
            self._overrides.get("base_color", self._inherited_color), card)
        self.color_button.setEnabled(self.color_enabled.isChecked())
        self.color_enabled.toggled.connect(self.color_button.setEnabled)
        form.addRow(self.color_enabled, self.color_button)

        def number_row(key, label, low, high):
            enabled = CheckBox(label, card)
            enabled.setToolTip("Override source material")
            enabled.setChecked(key in self._overrides)
            value = DoubleSpinBox(card)
            value.setDecimals(4)
            value.setSingleStep(.25 if key == "emission_strength" else .05)
            value.setKeyboardTracking(False)
            source_value = float(self._inherited[key])
            number = self._overrides.get(key, source_value)
            value.setRange(low, max(high, source_value, float(number)))
            self._draft_values[key] = number
            value.setValue(number)
            value.setEnabled(enabled.isChecked())
            value.setToolTip(f"Inherited: {source_value:g}")
            enabled.toggled.connect(value.setEnabled)
            value.valueChanged.connect(lambda number, field=key: self._draft_values.__setitem__(field, number))
            form.addRow(enabled, value)
            self.fields[key] = (enabled, value)

        for field in self.FIELDS:
            number_row(*field)
        self.emission_color_enabled = CheckBox("Emission color", card)
        self.emission_color_enabled.setToolTip("Override source emission color and texture")
        self.emission_color_enabled.setChecked("emission_color" in self._overrides)
        self.emission_color_button = LightingColorButton(
            self._overrides.get("emission_color", self._inherited_emission_color), card)
        self.emission_color_button.setEnabled(self.emission_color_enabled.isChecked())
        self.emission_color_enabled.toggled.connect(self.emission_color_button.setEnabled)
        form.addRow(self.emission_color_enabled, self.emission_color_button)
        number_row("emission_strength", "Emission strength", 0.0, 1e9)
        card_layout.addLayout(form)
        layout.addWidget(card)

        presets = QHBoxLayout()
        self.glass_button = PushButton("Glass preset", self)
        self.glass_button.clicked.connect(self._glass_preset)
        self.clear_button = PushButton("Clear overrides", self)
        self.clear_button.clicked.connect(self._clear_overrides)
        presets.addWidget(self.glass_button)
        presets.addWidget(self.clear_button)
        layout.addLayout(presets)
        footer = QHBoxLayout()
        footer.addStretch()
        self.ok_button = PrimaryPushButton("OK", self)
        self.cancel_button = PushButton("Cancel", self)
        self.ok_button.clicked.connect(self.accept)
        self.cancel_button.clicked.connect(self.reject)
        for button in (self.ok_button, self.cancel_button):
            button.setMinimumWidth(88)
            footer.addWidget(button)
        for button in (self.color_button, self.emission_color_button,
                       self.glass_button, self.clear_button,
                       self.ok_button, self.cancel_button):
            button.setAutoDefault(False)
        self.ok_button.setDefault(True)
        layout.addLayout(footer)

    @staticmethod
    def _srgb_color(linear):
        return [float(12.92 * c if c <= .0031308
                      else 1.055 * c ** (1.0 / 2.4) - .055) for c in linear]

    def _glass_preset(self):
        # Keep optional tint/emission while replacing only the glass BSDF fields.
        for key, number in GLASS_MATERIAL.items():
            enabled, value = self.fields[key]
            enabled.setChecked(True)
            value.setValue(number)
            self._draft_values[key] = number

    def _clear_overrides(self):
        # Clearing is part of the draft, so Cancel can still discard it.
        self.color_enabled.setChecked(False)
        self.color_button.setColor(self._inherited_color)
        self.emission_color_enabled.setChecked(False)
        self.emission_color_button.setColor(self._inherited_emission_color)
        for key, (enabled, value) in self.fields.items():
            enabled.setChecked(False)
            value.setValue(self._inherited[key])
            self._draft_values[key] = float(self._inherited[key])

    def material(self):
        values = {key: self._draft_values[key]
                  for key, (enabled, _) in self.fields.items() if enabled.isChecked()}
        if self.color_enabled.isChecked():
            values["base_color"] = self.color_button.color()
        if self.emission_color_enabled.isChecked():
            values["emission_color"] = self.emission_color_button.color()
        return validate_material(values) or None


def edit_raytracing_material(mesh, parent=None, *, overrides=_FROM_MESH, apply=None):
    """Open one mesh's editor and return whether the draft was accepted.

    An optional apply(value) receives the complete partial override or None
    exactly once. Without it, the mesh's rt_material property is updated.
    """
    dialog = RayTracingMaterialDialog(mesh, overrides, parent)
    try:
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return False
        value = dialog.material()
        if apply is None:
            mesh.setProp("rt_material", value)
        else:
            apply(value)
        return True
    finally:
        dialog.deleteLater()
