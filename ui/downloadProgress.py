"""Download progress painted in file icons without changing table item data."""
from __future__ import annotations

from dataclasses import dataclass

from PySide6.QtCore import (QEasingCurve, QElapsedTimer, QModelIndex, QObject,
                            Property, QPersistentModelIndex, QPropertyAnimation,
                            QRectF, QTimer, Qt)
from PySide6.QtGui import QIcon, QPixmap
from PySide6.QtWidgets import QStyle, QStyleOptionViewItem, QToolTip
from qfluentwidgets import TableItemDelegate

from .renderProgress import paintProgressRing


@dataclass
class _DownloadTask:
    row: object
    downloaded: int = 0
    total: int = 0
    active: bool = False
    order: int = 0


class _DownloadRow(QObject):
    def __init__(self, delegate, index):
        super().__init__(delegate)
        self.delegate = delegate
        self.index = QPersistentModelIndex(index)
        item_from_index = getattr(delegate.parent(), "itemFromIndex", None)
        self.item = item_from_index(index) if item_from_index else None
        self.tasks = {}
        self.progress = 0.0
        self.busy = False
        self.current = None
        self._fadeOpacity = 0.0
        self._fadeTarget = 0.0
        self._fadeAnimation = QPropertyAnimation(self, b"fadeOpacity", self)
        self._fadeAnimation.setDuration(200)
        self._fadeAnimation.setEasingCurve(QEasingCurve.Type.InOutCubic)
        self._fadeAnimation.finished.connect(self._finished)

    def _getOpacity(self):
        return self._fadeOpacity

    def _setOpacity(self, value):
        self._fadeOpacity = max(0.0, min(1.0, float(value)))
        self.delegate._updateRow(self)

    fadeOpacity = Property(float, _getOpacity, _setOpacity)

    def isCurrent(self):
        table = self.delegate.parent()
        if not self.index.isValid() or self.index.model() is not table.model():
            return False
        item_from_index = getattr(table, "itemFromIndex", None)
        return not item_from_index or item_from_index(QModelIndex(self.index)) is self.item

    def visible(self):
        return self._fadeTarget > 0 or self._fadeOpacity > 0

    def refresh(self):
        active = [task for task in self.tasks.values() if task.active]
        if active:
            self.current = max(active, key=lambda task: task.order)
            self.busy = self.current.total <= 0
            self.progress = (min(1.0, self.current.downloaded / self.current.total)
                             if not self.busy else 0.0)
            self.fadeTo(1.0)
        else:
            # Keep the last ring's progress while it fades out.
            self.fadeTo(0.0)
        self.delegate._updateRow(self)
        self.delegate._updateBusyTimer()

    def fadeTo(self, target):
        if target == self._fadeTarget:
            return
        self._fadeAnimation.stop()
        self._fadeTarget = target
        if abs(self._fadeOpacity - target) < 1e-6:
            self._setOpacity(target)
            self._finished()
            return
        self._fadeAnimation.setStartValue(self._fadeOpacity)
        self._fadeAnimation.setEndValue(target)
        self._fadeAnimation.start()

    def _finished(self):
        self.delegate._rowFadeFinished(self)


class FileDownloadDelegate(TableItemDelegate):
    """Replace a file's icon with a progress ring while its download is active.

    Install with table.setItemDelegate(delegate). Register each unique download
    ID on the GUI thread before enqueueing work. Progress/visibility callbacks
    must also arrive on the GUI thread. A registered task remains invisible
    until setProgressHidden(download_id, False) marks its actual start.
    """

    def __init__(self, table):
        super().__init__(table)
        self._downloads = {}
        self._rows = []
        self._serial = 0
        self._model = None
        self._modelConnections = []
        blank = QPixmap(32, 32)
        blank.fill(Qt.GlobalColor.transparent)
        self._blankIcon = QIcon(blank)
        self._clock = QElapsedTimer()
        self._clock.start()
        self._busyTimer = QTimer(self)
        self._busyTimer.setInterval(33)
        self._busyTimer.timeout.connect(self._tickBusy)
        self._watchModel()

    @staticmethod
    def _byteCount(value):
        try:
            return max(0, int(value))
        except (TypeError, ValueError, OverflowError):
            return 0

    def _watchModel(self):
        model = self.parent().model()
        if model is self._model:
            return
        for signal, slot in self._modelConnections:
            try:
                signal.disconnect(slot)
            except (RuntimeError, TypeError):
                pass
        self._modelConnections.clear()
        self._clearRows()
        self._model = model
        if model is not None:
            for signal, slot in ((model.modelReset, self._clearRows),
                                 (model.rowsRemoved, self._pruneRows),
                                 (model.layoutChanged, self._pruneRows),
                                 (model.dataChanged, self._pruneRows)):
                signal.connect(slot)
                self._modelConnections.append((signal, slot))

    def registerDownload(self, download_id, index):
        """Bind a queued task to this exact item; return False for invalid/duplicate IDs."""
        self._watchModel()
        self._pruneRows()
        if download_id in self._downloads or not index.isValid() or index.model() is not self._model:
            return False
        row = next((row for row in self._rows if row.index == index), None)
        if row is None:
            row = _DownloadRow(self, index)
            self._rows.append(row)
        task = _DownloadTask(row)
        row.tasks[download_id] = task
        self._downloads[download_id] = task
        return True

    def _task(self, download_id):
        task = self._downloads.get(download_id)
        if task is not None and not task.row.isCurrent():
            self._discardRow(task.row)
            return None
        return task

    def setProgress(self, download_id, dbytes, totalbytes):
        task = self._task(download_id)
        if task is None:
            return
        task.downloaded = self._byteCount(dbytes)
        task.total = self._byteCount(totalbytes)
        task.row.refresh()

    def setProgressHidden(self, download_id, hidden):
        task = self._task(download_id)
        if task is None:
            return
        if hidden:
            task.active = False
            self._downloads.pop(download_id, None)
            task.row.tasks.pop(download_id, None)
        elif not task.active:
            self._serial += 1
            task.active = True
            task.order = self._serial
        task.row.refresh()
        if hidden and not task.row.visible() and not task.row.tasks:
            self._discardRow(task.row)

    def _rowAt(self, index):
        return next((row for row in self._rows
                     if row.index == index and row.isCurrent() and row.visible()), None)

    def _updateRow(self, row):
        if row.isCurrent():
            self.parent().viewport().update(self.parent().visualRect(QModelIndex(row.index)))

    def _rowFadeFinished(self, row):
        self._updateRow(row)
        if not row.visible() and not row.tasks:
            self._discardRow(row)
        self._updateBusyTimer()

    def _discardRow(self, row):
        if row not in self._rows:
            return
        row._fadeAnimation.stop()
        self._rows.remove(row)
        for download_id in tuple(row.tasks):
            self._downloads.pop(download_id, None)
        row.tasks.clear()
        self._updateRow(row)
        row.deleteLater()
        self._updateBusyTimer()

    def _clearRows(self, *args):
        for row in tuple(self._rows):
            self._discardRow(row)
        self._downloads.clear()
        self._busyTimer.stop()

    def _pruneRows(self, *args):
        for row in tuple(self._rows):
            if not row.isCurrent():
                self._discardRow(row)

    def _updateBusyTimer(self):
        busy = any(row.visible() and row.busy and row.isCurrent() for row in self._rows)
        if busy and not self._busyTimer.isActive():
            self._busyTimer.start()
        elif not busy:
            self._busyTimer.stop()

    def _tickBusy(self):
        self._pruneRows()
        for row in self._rows:
            if row.visible() and row.busy:
                self._updateRow(row)

    def initStyleOption(self, option, index):
        super().initStyleOption(option, index)
        if self._rowAt(index) is not None and not option.icon.isNull():
            # Preserve the original decoration size and text placement.
            option.icon = self._blankIcon

    def paint(self, painter, option, index):
        # Fluent's delegate adjusts rect in place. Never mutate the view's option.
        super().paint(painter, QStyleOptionViewItem(option), index)
        row = self._rowAt(index)
        if row is None:
            return
        icon_option = QStyleOptionViewItem(option)
        TableItemDelegate.initStyleOption(self, icon_option, index)
        if icon_option.icon.isNull():
            return
        icon_option.rect.adjust(0, self.margin, 0, -self.margin)
        rectangle = self.parent().style().subElementRect(
            QStyle.SubElement.SE_ItemViewItemDecoration, icon_option, self.parent())
        if rectangle.isEmpty():
            return
        painter.save()
        painter.setClipRect(option.rect)
        # Keep the icon fully absent until the ring finishes fading out.
        # Fluent's selected/disabled icon engines override painter opacity,
        # so cross-fading the original icon would leave it beneath the ring.
        stroke = min(2.5, rectangle.width() / 8)
        inset = stroke / 2 + .5
        bounds = QRectF(rectangle).adjusted(inset, inset, -inset, -inset)
        paintProgressRing(painter, bounds, row.progress, row.fadeOpacity,
                          busy=row.busy, phase=(self._clock.elapsed() % 1200) / 1200,
                          line_width=stroke)
        painter.restore()

    def helpEvent(self, event, view, option, index):
        row = self._rowAt(index)
        if row is None or row.current is None:
            return super().helpEvent(event, view, option, index)
        task = row.current
        if task.total > 0:
            text = f"Downloading: {task.downloaded:,} / {task.total:,} bytes ({row.progress:.0%})"
        else:
            text = f"Downloading: {task.downloaded:,} bytes"
        QToolTip.showText(event.globalPos(), text, view)
        return True
