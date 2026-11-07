"""Resizable controls for the file/object panel."""

from PySide6.QtCore import Qt, Signal, QRectF, QObject, QEvent, QAbstractAnimation, QSize
from PySide6.QtGui import QColor, QPainter
from PySide6.QtWidgets import QSplitter, QSplitterHandle, QWidget, QHBoxLayout
from qfluentwidgets import isDarkTheme, LineEdit, ToolButton
from qfluentwidgets import FluentIcon as FIF


class FileFilterBar(QWidget):
    """Filename query with a clear/disable action that stays visible."""

    filterChanged = Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)
        self.lineEdit = LineEdit(self)
        self.lineEdit.setClearButtonEnabled(False)
        self.lineEdit.setPlaceholderText('Contains text; * ? wildcards')
        self.lineEdit.setToolTip(
            'Filter filenames (case-insensitive).\n'
            'Plain text matches part of the name; wildcard patterns match the whole name.\n'
            '* = any text; ? = one character; [abc] = a listed character; '
            '[!abc] = any other character.\n'
            'Examples: scan, *.pkl, scan_??.ply.\n'
            'Leave empty or click X to show all files.')
        self.clearButton = ToolButton(FIF.CLOSE, self)
        self.clearButton.setFixedSize(32, 32)
        self.clearButton.setIconSize(QSize(16, 16))
        self.clearButton.setToolTip('Clear filter')
        self.clearButton.setAccessibleName('Clear and disable file filter')
        self.clearButton.setEnabled(False)
        self.clearButton.clicked.connect(self.clear)
        self.lineEdit.textChanged.connect(self._onTextChanged)
        layout.addWidget(self.lineEdit, 1)
        layout.addWidget(self.clearButton)
        self.setFixedHeight(34)

    def text(self):
        return self.lineEdit.text()

    def clear(self):
        self.lineEdit.clear()
        self.lineEdit.setFocus()

    def _onTextChanged(self, text):
        self.clearButton.setEnabled(bool(text))
        self.filterChanged.emit(text)


def _paint_grip(widget, vertical):
    painter = QPainter(widget)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    active = widget.underMouse() or getattr(widget, '_dragging', False)
    color = '#d1d5db' if isDarkTheme() else '#6b7280'
    if active:
        color = '#67c8ff' if isDarkTheme() else '#0078d4'
    painter.setPen(Qt.PenStyle.NoPen)
    painter.setBrush(QColor(color))
    if vertical:
        length = min(64, max(0, widget.height() - 12))
        rect = QRectF((widget.width() - 3) / 2, (widget.height() - length) / 2, 3, length)
    else:
        length = min(64, max(0, widget.width() - 12))
        rect = QRectF((widget.width() - length) / 2, (widget.height() - 3) / 2, length, 3)
    painter.drawRoundedRect(rect, 1.5, 1.5)


class PanelSplitterHandle(QSplitterHandle):
    def __init__(self, orientation, parent):
        super().__init__(orientation, parent)
        self.setCursor(Qt.CursorShape.SplitVCursor)
        self.setToolTip('Drag to resize the file and object lists')
        self.setMouseTracking(True)

    def paintEvent(self, event):
        _paint_grip(self, vertical=False)

    def enterEvent(self, event):
        self.update()
        super().enterEvent(event)

    def leaveEvent(self, event):
        self.update()
        super().leaveEvent(event)


class PanelSplitter(QSplitter):
    def __init__(self, parent=None):
        super().__init__(Qt.Orientation.Vertical, parent)
        self.setChildrenCollapsible(False)
        self.setHandleWidth(12)

    def createHandle(self):
        return PanelSplitterHandle(self.orientation(), self)


class PanelWidthHandle(QWidget):
    widthRequested = Signal(int)

    def __init__(self, panel):
        super().__init__(panel)
        self._dragging = False
        self.setCursor(Qt.CursorShape.SplitHCursor)
        self.setToolTip('Drag to resize the panel (20% - 60% of the window)')
        self.setMouseTracking(True)

    def paintEvent(self, event):
        _paint_grip(self, vertical=True)

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self._dragging = True
            self._start_x = event.globalPosition().x()
            self._start_width = self.parentWidget().width()
            self.update()
            event.accept()
        else:
            super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        if self._dragging:
            width = self._start_width + event.globalPosition().x() - self._start_x
            self.widthRequested.emit(round(width))
            event.accept()
        else:
            super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton and self._dragging:
            self._dragging = False
            self.update()
            event.accept()
        else:
            super().mouseReleaseEvent(event)

    def enterEvent(self, event):
        self.update()
        super().enterEvent(event)

    def leaveEvent(self, event):
        self.update()
        super().leaveEvent(event)


class PanelWheelFilter(QObject):
    """Scroll one short pixel distance per notch, retaining smooth animation."""

    PIXELS_PER_NOTCH = 36

    def eventFilter(self, watched, event):
        if event.type() != QEvent.Type.Wheel:
            return super().eventFilter(watched, event)
        pixel = event.pixelDelta()
        angle = event.angleDelta()
        delta = pixel if not pixel.isNull() else angle
        if delta.isNull():
            return False
        horizontal = delta.y() == 0 or bool(event.modifiers() & Qt.KeyboardModifier.ShiftModifier)
        amount = delta.x() if delta.y() == 0 else delta.y()
        view = self.parent()
        bar = view.horizontalScrollBar() if horizontal else view.verticalScrollBar()
        smooth = view.scrollDelagate.hScrollBar if horizontal else view.scrollDelagate.vScrollBar
        distance = amount if not pixel.isNull() else amount / 120 * self.PIXELS_PER_NOTCH
        if not pixel.isNull():
            # Trackpad pixel deltas already describe the user's exact movement.
            target = bar.value() - distance
        else:
            running = smooth.ani.state() == QAbstractAnimation.State.Running
            start = smooth.ani.endValue() if running else bar.value()
            target = start - distance
        target = max(bar.minimum(), min(bar.maximum(), round(target)))
        smooth.scrollTo(target, useAni=pixel.isNull())
        event.accept()
        return True


def configure_panel_scrolling(view):
    view.verticalScrollBar().setSingleStep(24)
    view.horizontalScrollBar().setSingleStep(24)
    view.scrollDelagate.vScrollBar.setScrollAnimation(160)
    view.scrollDelagate.hScrollBar.setScrollAnimation(160)
    view._panelWheelFilter = PanelWheelFilter(view)
    view.viewport().installEventFilter(view._panelWheelFilter)
