"""Compact, animated progress indicator for progressive ray tracing."""
from __future__ import annotations

from PySide6.QtCore import Property, QEasingCurve, QPropertyAnimation, QRectF, Qt
from PySide6.QtGui import QColor, QPainter, QPen
from PySide6.QtWidgets import QSizePolicy, QWidget
from qfluentwidgets import isDarkTheme, themeColor


class RenderProgressRing(QWidget):
    """Show sample progress while the requested path tracer is working.

    The painter owns opacity so this widget can sit beside a QOpenGLWidget
    without the framebuffer side effects of a graphics opacity effect.
    """

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedSize(24, 24)
        self.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.setAccessibleName("Ray tracing progress")
        self._progress = 0.0
        self._fadeOpacity = 0.0
        self._fadeTarget = 0.0
        self._fadeAnimation = QPropertyAnimation(self, b"fadeOpacity", self)
        self._fadeAnimation.setDuration(200)
        self._fadeAnimation.setEasingCurve(QEasingCurve.Type.InOutCubic)
        self._fadeAnimation.finished.connect(self._onFadeFinished)
        self.hide()

    def _getFadeOpacity(self):
        return self._fadeOpacity

    def _setFadeOpacity(self, value):
        self._fadeOpacity = max(0.0, min(1.0, float(value)))
        self.update()

    fadeOpacity = Property(float, _getFadeOpacity, _setFadeOpacity)

    @staticmethod
    def _sampleCount(value):
        try:
            return max(0, int(value))
        except (TypeError, ValueError, OverflowError):
            return 0

    def setRendererStatus(self, status):
        """Update from GLWidget.getRenderEngineStatus() or its status signal."""
        samples = self._sampleCount(status.get("samples", 0))
        maximum = self._sampleCount(status.get("max_samples", 0))
        self._progress = min(1.0, samples / maximum) if maximum else 0.0
        state = status.get("state", "")
        active = status.get("requested_engine") == "pathtrace" and (
            state == "initializing" or (state == "rendering" and samples < maximum)
        )
        label = "Initializing ray tracing" if state == "initializing" else "Ray tracing"
        self.setToolTip(f"{label}: {samples}/{maximum} samples ({self._progress:.0%})")
        self._fadeTo(1.0 if active else 0.0)
        self.update()

    def _fadeTo(self, target):
        # Repeated per-frame status signals must not restart the current fade.
        if target == self._fadeTarget:
            return
        self._fadeAnimation.stop()
        self._fadeTarget = target
        if target:
            self.show()
        if abs(self._fadeOpacity - target) < 1e-6:
            self._setFadeOpacity(target)
            self._onFadeFinished()
            return
        self._fadeAnimation.setStartValue(self._fadeOpacity)
        self._fadeAnimation.setEndValue(target)
        self._fadeAnimation.start()

    def _onFadeFinished(self):
        if self._fadeTarget == 0.0:
            self.hide()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setOpacity(self._fadeOpacity)
        bounds = QRectF(self.rect()).adjusted(3, 3, -3, -3)
        track = QColor("white" if isDarkTheme() else "black")
        track.setAlpha(36 if isDarkTheme() else 24)
        painter.setPen(QPen(track, 2.5, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawEllipse(bounds)
        if self._progress > 0:
            painter.setPen(QPen(themeColor(), 2.5, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
            painter.drawArc(bounds, 90 * 16, -round(self._progress * 360 * 16))
