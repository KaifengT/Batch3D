'''
copyright: (c) 2025 by KaifengTang
'''
import sys, os, time
wdir = os.path.abspath(os.path.dirname(__file__))
sys.path.append(wdir)
import numpy as np
import numpy.linalg as linalg
from enum import Enum
import copy
from uuid import uuid4
from typing import List, Tuple, Union, TextIO
from types import ModuleType
import webbrowser
from PySide6.QtWidgets import ( QApplication, QMainWindow, QTableWidgetItem, QWidget, QFileDialog, QDialog, QTextEdit, QGraphicsDropShadowEffect, QHBoxLayout, QVBoxLayout, QLabel, QAbstractItemView)
from PySide6.QtCore import  QSize, QThread, Signal, Qt, QPropertyAnimation, QEasingCurve, QPoint, QRect, QObject, QTimer, QEvent, QEventLoop, QVariantAnimation, Slot
from PySide6.QtGui import QCloseEvent, QIcon, QFont, QAction, QColor, QSurfaceFormat, QTextCursor, QCursor, QDropEvent
import multiprocessing
import io
import html
import reprlib
from itertools import islice
from ui.ui_main_ui import Ui_MainWindow
from ui.ui_remote_ui import Ui_RemoteWidget
from ui.dragDropWidget import DragDropWidget
from ui.downloadProgress import FileDownloadDelegate
import pickle
from backend import backendCheckVersion, backendSFTP, normalize_endpoint
import datetime
import traceback
from ui.windowBlocker import windowBlocker
import json
import natsort
from glw.GLMesh import *
import trimesh
from trimesh.visual.material import SimpleMaterial, PBRMaterial
from trimesh.visual.texture import TextureVisuals
from trimesh.visual.color import ColorVisuals
from trimesh.scene.transforms import SceneGraph
from concurrent.futures import ThreadPoolExecutor
from tools.getTime import humanTimeDiff
from tools.objectTree import is_mesh_dict, iter_object_entries, map_object_tree, object_key
from tools.trimesh_gltf import load_gltf_scene
from tools.fileFilter import compile_filename_filter
from ui.objectTreeWidget import ObjectTreeWidget
from ui.panelControls import PanelSplitter, PanelWidthHandle, FileFilterBar, configure_panel_scrolling
import importlib
# This is to avoid the error: "ImportError: numpy.core.multiarray failed to import"
import numpy.core.multiarray
from ui.backdrop import (
    BackdropController,
    DWM_SYSTEMBACKDROP_TYPE,
    configure_translucent_window,
    supports_backdrop_styles,
)


import warnings
warnings.filterwarnings("ignore", message="Failed to disconnect*", category=RuntimeWarning)
import gc

from qfluentwidgets import (setTheme, Theme, setThemeColor, themeColor, qconfig, RoundMenu, widgets, ToggleToolButton, CheckableMenu, MenuIndicatorType,
                            Slider, BodyLabel, PushButton, FluentIconBase, LineEdit, Flyout, InfoBarIcon, InfoBar, Action, InfoBarPosition)
from qfluentwidgets import FluentIcon as FIF, isDarkTheme

########################################################################

DEFAULT_WORKSPACE = os.getcwd()
TOOL_UI_WIDTH = 390
CONSOLE_HEIGHT = 250

DEFAULT_SIZE = 3
CONTENT_INFO_PAGE_SIZE = 8

B3D_VERSION = '1.10.3'
B3D_VERSION_SUFFIX = ''
B3D_BUILD = '2611'


class MyFluentIcon(FluentIconBase, Enum):
    """ Custom icons """

    Folder = "Folder"
    File = "File"


    def path(self, theme=Theme.AUTO):
        # getIconColor() return "white" or "black" according to current theme
        return os.path.join(DEFAULT_WORKSPACE, 'ui', 'icons', f'{self.value}.svg')


class cellWidget(QTableWidgetItem):
    def __init__(self, text: str, fullpath='', isRemote=False, isdir=False) -> None:

        self.fullpath = fullpath
        self.isRemote = isRemote
        self.isdir = isdir
        super().__init__(text,)


class sortableCellWidget(cellWidget):
    def __init__(self, text: str, **kwargs) -> None:
        self.sortData = None
        super().__init__(text, **kwargs)

    def setSortData(self, data):
        self.sortData = data

        self.setToolTip(str(data))

    def __lt__(self, other):

        if self.sortData is not None and hasattr(other, 'sortData') and other.sortData is not None:


            if other.sortData == '##ALWAYS_TOP##':
                return False
            if self.sortData == '##ALWAYS_TOP##':
                return False


            if self.isdir != other.isdir:
                return False  # directories always on top

            idx = natsort.index_natsorted([self.sortData, other.sortData])
            return idx[0] == 0

        else:
            print('sortableCellWidget: sortData is None, fallback to text comparison')
            return super().__lt__(other)


class cellWidget_toggle(QTableWidgetItem):
    def __init__(self, icon=None) -> None:

        self.button = ToggleToolButton(icon)
        return super().__init__()


class RemoteUI(QDialog):

    closedSignal = Signal()
    showSiganl = Signal()
    executeSignal = Signal(str, dict)

    def __init__(self, parent:QWidget=None) -> None:
        super().__init__(parent,)
        self.ui = Ui_RemoteWidget()
        self.ui.setupUi(self)
        configure_translucent_window(self)
        # self.setWindowFlags(Qt.FramelessWindowHint)

        self.ui.pushButton_go.setIcon(FIF.RIGHT_ARROW)
        self.ui.pushButton_refresh.setIcon(FIF.SYNC)

        self.ui.pushButton_connect.clicked.connect(self.connectSFTP)
        self.ui.pushButton_openfolder.clicked.connect(self.openFolder)

        self.ui.pushButton_cancel.clicked.connect(self.close)

        self.ui.tableWidget.cellDoubleClicked.connect(self.chdirSFTP)
        self.ui.tableWidget.setSortingEnabled(True)

        self.ui.pushButton_go.clicked.connect(lambda: self.chdirSFTP_path(self.ui.lineEdit_dir.text()))
        self.ui.pushButton_refresh.clicked.connect(lambda: self.chdirSFTP_path(self.ui.lineEdit_dir.text()))

        self.ui.tableWidget.setColumnWidth(0, 270)
        self.ui.tableWidget.setColumnWidth(1, 160)
        self.ui.tableWidget.setColumnWidth(2, 120)

        self.ui.tableWidget.setBorderVisible(True)
        self.ui.tableWidget.setBorderRadius(6)

        self.ui.pushButton_openfolder.setDisabled(True)
        self.ui.pushButton_go.setDisabled(True)
        self.ui.pushButton_refresh.setDisabled(True)

        self.configPath = os.path.join(DEFAULT_WORKSPACE, 'ssh.config')
        self._connecting = False
        for field in (self.ui.lineEdit_host, self.ui.lineEdit_port, self.ui.lineEdit_username):
            field.textEdited.connect(lambda _text: self.ui.lineEdit_passwd.clear())

    def setConnectionPending(self, pending):
        self._connecting = pending
        for field in (self.ui.lineEdit_host, self.ui.lineEdit_port, self.ui.lineEdit_username,
                      self.ui.lineEdit_passwd, self.ui.pushButton_connect):
            field.setEnabled(not pending)
        self.ui.pushButton_connect.setText('Connecting...' if pending else 'Connect Server')

    @Slot()
    def connectionFinished(self):
        self.setConnectionPending(False)

    def bytestoReadable(self, n):
        symbols = ('K', 'M', 'G', 'T', 'P', 'E', 'Z', 'Y')
        prefix = {}
        for i, s in enumerate(symbols):
            prefix[s] = 1 << (i + 1) * 10
        for s in reversed(symbols):
            if n >= prefix[s]:
                value = float(n) / prefix[s]
                return '%.1f%s' % (value, s)
        return "%sB" % n


    def serverConnected(self, ):
        self.ui.pushButton_openfolder.setDisabled(False)
        self.ui.pushButton_go.setDisabled(False)
        self.ui.pushButton_refresh.setDisabled(False)


    def loadSettings(self, ):

        try:
            with open(self.configPath, 'r') as f:
                settings = json.load(f)

            self.ui.lineEdit_host.setText(settings['host'])
            self.ui.lineEdit_port.setText(settings['port'])
            self.ui.lineEdit_username.setText(settings['username'])
            self.ui.lineEdit_dir.setText(settings['dir'])
        except:
            print('loadSettings error, using default settings')
            traceback.print_exc()
        self.ui.lineEdit_passwd.clear()

    def saveSettings(self, ):


        try:
            settings = {
                'host':self.ui.lineEdit_host.text(),
                'port':self.ui.lineEdit_port.text(),
                'username':self.ui.lineEdit_username.text(),
                'dir':self.ui.lineEdit_dir.text(),
            }

            with open(self.configPath, 'w') as f:
                # pickle.dump(settings, f)
                json.dump(settings, f, indent=4)
        except:
            print('saveSettings error')
            traceback.print_exc()

    def connectSFTP(self, ):
        if self._connecting:
            return
        try:
            host, port, username = normalize_endpoint(self.ui.lineEdit_host.text(),
                                                      self.ui.lineEdit_port.text(),
                                                      self.ui.lineEdit_username.text())
        except ValueError:
            self.showInfo({'title': 'SSH Connection', 'message': 'Enter a host, a port between 1 and 65535, and a username.', 'mtype': 'warning'})
            return
        if not self.ui.lineEdit_passwd.text():
            self.showInfo({'title': 'SSH Connection', 'message': 'Enter the SSH password for this server and username.', 'mtype': 'warning'})
            return
        self.saveSettings()
        self.setConnectionPending(True)
        self.executeSignal.emit('connectSFTP', {
            'host': host,
            'port': port,
            'username': username,
            'passwd': self.ui.lineEdit_passwd.text(),
            'dir': self.ui.lineEdit_dir.text()})
        self.ui.lineEdit_passwd.clear()

    def chdirSFTP(self, row, col):
        if self.ui.tableWidget.item(row, 0).isdir:
            fullpath = self.ui.tableWidget.item(row, 0).fullpath
            self.executeSignal.emit('sftpListDir', {'dir':fullpath, 'isSet':False, 'onlydir':False})


    def chdirSFTP_path(self, path):
        self.executeSignal.emit('sftpListDir', {'dir':path, 'isSet':False, 'onlydir':False})


    def openFolder(self, ):
        self.executeSignal.emit('sftpListDir', {'dir':self.ui.lineEdit_dir.text(), 'recursive':(False, True)[self.ui.comboBox.currentIndex()]})
        self.saveSettings()
        self.close()

    def openFolder_background(self, ):
        print('openFolder_background')
        self.executeSignal.emit('sftpListDir', {'dir':self.ui.lineEdit_dir.text(), 'recursive':(False, True)[self.ui.comboBox.currentIndex()]})

    @Slot(dict, str)
    def setFolderContents(self, files_dict:dict, dirname:str):
        self.ui.tableWidget.setRowCount(0)
        self.ui.tableWidget.scrollToTop()
        self.ui.tableWidget.setSortingEnabled(False)
        # self.ui.tableWidget.setHorizontalHeaderLabels([dirname])
        self.ui.lineEdit_dir.setText(dirname)

        files_dict = natsort.natsorted(
            files_dict.items(),
            key=lambda x: str(int(not x[1]['isdir'])) + x[0],
            # alg=natsort.ns.REAL
        )
        files_dict.reverse()
        files_dict = dict(files_dict)


        for k, v in files_dict.items():
            self.ui.tableWidget.insertRow(0)


            event_widget = sortableCellWidget(k, fullpath=dirname.rstrip('/') + '/' + k, isRemote=True, isdir=v['isdir'])
            event_widget.setSortData(k)

            if v['isdir']:
                event_widget.setIcon(MyFluentIcon.Folder.qicon())
                _size = '--'
                size_weight = sortableCellWidget(_size, isRemote=True, isdir=True)
                size_weight.setSortData(-1)

            else:
                event_widget.setIcon(MyFluentIcon.File.qicon())
                _size = self.bytestoReadable(v['size'])
                size_weight = sortableCellWidget(_size, isRemote=True, isdir=False)
                size_weight.setSortData(v['size'])

            event_widget.setToolTip('Remote Path:' + '\n' + event_widget.fullpath)

            size_weight.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
            readabletime = humanTimeDiff(v['mtime'])
            strtime = v['mtime'].strftime('%Y-%m-%d %H:%M')


            mtime_weight = sortableCellWidget(readabletime, isRemote=True, isdir=v['isdir'])
            mtime_weight.setSortData(strtime)

            self.ui.tableWidget.setItem(0, 0, event_widget)
            self.ui.tableWidget.setItem(0, 1, mtime_weight)
            self.ui.tableWidget.setItem(0, 2, size_weight)

            # print(k, 't', mtime_weight.text(), 's', size_weight.text(), 'dir', v['isdir'])


        self.ui.tableWidget.insertRow(0)
        event_widget = sortableCellWidget('..', fullpath=os.path.dirname(dirname), isRemote=True, isdir=True)
        event_widget.setSortData('##ALWAYS_TOP##')
        mtime_weight = sortableCellWidget('', fullpath=os.path.dirname(dirname), isRemote=True, isdir=True)
        mtime_weight.setSortData('##ALWAYS_TOP##')
        size_weight = sortableCellWidget('', fullpath=os.path.dirname(dirname), isRemote=True, isdir=True)
        size_weight.setSortData('##ALWAYS_TOP##')

        self.ui.tableWidget.setItem(0, 0, event_widget)
        self.ui.tableWidget.setItem(0, 1, mtime_weight)
        self.ui.tableWidget.setItem(0, 2, size_weight)

        self.ui.tableWidget.setSortingEnabled(True)

    def showInfo(self, data:dict):


        '''
        INFORMATION = "Info"
        SUCCESS = "Success"
        WARNING = "Warning"
        ERROR = "Error"
        '''
        map = {
            'error': InfoBarIcon.ERROR,
            'warning': InfoBarIcon.WARNING,
            'complete': InfoBarIcon.SUCCESS,
            'msg': InfoBarIcon.INFORMATION
        }

        Flyout.create(
            icon=map.get(data.get('mtype', 'error'), InfoBarIcon.ERROR),
            title=data.get('title', 'UNKNOWN'),
            content=data.get('message', 'UNKNOWN'),
            target=self,
            parent=self,
            isClosable=True
        )


    def closeEvent(self, event: QCloseEvent) -> None:
        self.ui.lineEdit_passwd.clear()
        self.closedSignal.emit()
        return super().closeEvent(event)

    def showEvent(self, event: QCloseEvent) -> None:
        self.showSiganl.emit()

        self.loadSettings()
        return super().showEvent(event)


class fileDetailInfoUI(QDialog):

    def __init__(self, parent:QWidget=None) -> None:
        super().__init__(parent,)
        configure_translucent_window(self)
        self.resize(720, 800)
        self.setWindowTitle('File Contents')

        self.verticalLayout = QVBoxLayout(self)


class stdoutRedirector:

    def __init__(self, texio: TextIO):
        self._cache = ''
        self.texio = texio

    def write(self, info:str):
        self._cache += info
        self.texio.write(info)

    def flush(self):
        self.texio.flush()

    def getCache(self):
        return self._cache

    def clear(self):
        self._cache = ''

class consoleUI(QWidget):

    def __init__(self, parent:QWidget=None) -> None:
        super().__init__(parent,)

        # self.resize(500, 700)
        # self.setWindowTitle('Console')

        self.verticalLayout = QVBoxLayout(self)
        self.verticalLayout.setContentsMargins(0, 0, 0, 0)

        self.dragArea = QWidget(self)
        self.dragArea.setFixedHeight(6)
        self.dragArea.setMaximumWidth(100)
        self.dragArea.setCursor(Qt.SizeVerCursor)
        self.dragArea.setStyleSheet("""
            QWidget {
                background-color: rgba(128, 128, 128, 100);
                border-radius: 3px;

            }
        """)
        self.dragLayout = QHBoxLayout()
        self.dragLayout.setContentsMargins(0, 0, 0, 0)
        self.dragLayout.setSpacing(0)

        self.dragging = False
        self.drag_start_y = 0
        self.original_height = 0

        self.textbox = widgets.TextBrowser(self)
        self.textbox.setLineWrapMode(QTextEdit.LineWrapMode.NoWrap)
        self.commandBox = LineEdit(self)

        self.dragLayout.addWidget(self.dragArea)
        self.verticalLayout.addLayout(self.dragLayout)
        self.verticalLayout.addWidget(self.textbox)
        self.verticalLayout.addWidget(self.commandBox)

        self.commandBox.returnPressed.connect(self._onEnterPressed)
        self.commandBox.setPlaceholderText('Enter command here and press Enter to execute')
        self.commandBox.textChanged.connect(self._onType)
        self._commandBoxLastText = ''

        self._cache = ''
        self._globals = {}

        self.original_stdout = sys.stdout
        self.original_stderr = sys.stderr

        self.stdout = stdoutRedirector(self.original_stdout)
        self.stderr = stdoutRedirector(self.original_stderr)

        sys.stdout = self.stdout
        sys.stderr = self.stderr

        self.flush_timer = QTimer(self)
        self.flush_timer.timeout.connect(self.flush)

        configure_translucent_window(self)
        font = self.textbox.font()

        if sys.platform == 'win32':
            font = QFont(['Consolas', 'Microsoft Yahei UI'], 10, QFont.Weight.Medium)

        elif sys.platform == 'darwin':
            font = QFont(['SF Mono', 'SF Pro Display'], 10, QFont.Weight.Medium)

        else:
            font = QFont(['Consolas', 'Ubuntu Mono'], 10, QFont.Weight.Medium)

        self.textbox.setFont(font)
        self.commandBox.setFont(font)

        self.dragArea.installEventFilter(self)

        self.command_history = []
        self.history_index = -1

    def eventFilter(self, obj, event:QEvent):
        if obj == self.dragArea:
            if event.type() == event.Type.MouseButtonPress:
                if event.button() == Qt.LeftButton:
                    self.dragging = True
                    self.drag_start_y = event.globalPosition().y()
                    self.original_height = self.height()
                    return True
            elif event.type() == event.Type.MouseMove:
                if self.dragging:
                    # calculate height change
                    delta_y = event.globalPosition().y() - self.drag_start_y
                    new_height = max(100, self.original_height - delta_y)  # min height 100px

                    # get current position
                    current_x = self.x()
                    current_y = self.y()
                    current_width = self.width()

                    # only change height, keep position and width unchanged
                    # since dragging from the top, adjust y position to keep bottom position unchanged
                    new_y = current_y + (self.height() - new_height)

                    self.setGeometry(current_x, new_y, current_width, new_height)

                    return True
            elif event.type() == event.Type.MouseButtonRelease:
                if event.button() == Qt.LeftButton:
                    self.dragging = False
                    return True
        return super().eventFilter(obj, event)


    def restore(self, ):
        sys.stdout = self.original_stdout
        sys.stderr = self.original_stderr


    def flush(self):
        self.flushRedirectorOUT()
        self.flushRedirectorERR()

    def flushRedirectorOUT(self):
        out = self.stdout.getCache()
        if len(out):
            if out[-1] in ('\n'):
                out = out[:-1]  # Remove leading newline if exists
            self.textbox.append(out)
        self.stdout.clear()

    def flushRedirectorERR(self):
        out = self.stderr.getCache()
        if len(out):
            if out[-1] in ('\n'):
                out = out[:-1]  # Remove leading newline if exists
            self.textbox.append(out)
        self.stderr.clear()


    def setGlobals(self, globals: dict):
        self._globals = globals

    def showEvent(self, arg__1):
        self.flush_timer.start(100)  # Flush every 100 ms
        return super().showEvent(arg__1)

    def closeEvent(self, arg__1):
        self.flush_timer.stop()
        return super().closeEvent(arg__1)

    def execCommand(self, command: str):
        try:
            code = compile(command, '<console>', 'eval')
            result = eval(code, self._globals)
            if result is not None:
                print(result)
        except SyntaxError:
            try:
                code = compile(command, '<console>', 'exec')
                exec(code, self._globals)

            except Exception as e:
                traceback.print_exc()
        except Exception as e:
            traceback.print_exc()

    def _onEnterPressed(self):
        command = self.commandBox.text()
        if command.strip():
            self.add2History(command)
            print('→ ', command)
            self.commandBox.clear()
            self.execCommand(command)

    def keyPressEvent(self, event):
        if event.key() == Qt.Key_Up:
            self.showPreviousCommand()
        elif event.key() == Qt.Key_Down:
            self.showNextCommand()
        else:
            super().keyPressEvent(event)

    def showPreviousCommand(self):
        if self.command_history and self.history_index < len(self.command_history) - 1:
            self.history_index += 1
            self.commandBox.setText(self.command_history[-(self.history_index + 1)])

    def showNextCommand(self):
        if self.command_history and self.history_index > 0:
            self.history_index -= 1
            self.commandBox.setText(self.command_history[-(self.history_index + 1)])
        elif self.history_index == 0:
            self.history_index = -1
            self.commandBox.clear()

    def add2History(self, command):
        if command and (not self.command_history or command != self.command_history[-1]):
            self.command_history.append(command)
        self.history_index = -1

    def hideEvent(self, event):
        self.flush_timer.stop()
        return super().hideEvent(event)

    def _onType(self, text: str):

        pairs = {'(': ')', '[': ']', '{': '}', '<': '>', '\'': '\'', '\"': '\"'}
        cursor_pos = self.commandBox.cursorPosition()

        if cursor_pos > 0 and text[cursor_pos - 1] in pairs and len(text) > len(self._commandBoxLastText):
            last_char = text[cursor_pos - 1]
            closing_char = pairs[last_char]
            self.commandBox.blockSignals(True)
            self.commandBox.insert(closing_char)
            self.commandBox.setCursorPosition(cursor_pos)
            self.commandBox.blockSignals(False)

        self._commandBoxLastText = text


class dataParser:

    R_YUP_TO_ZUP = np.array([
                                    [1, 0,  0, 0],
                                    [0, 0, -1, 0],
                                    [0, 1,  0, 0],
                                    [0, 0,  0, 1],
                                ], dtype=np.float32)


    SUPPORT_EXT = ('.npz', '.npy', '.obj', '.ply', '.stl', '.pcd', '.glb', '.xyz', '.gltf', '.pkl')
    DEFAULT_ARROW_SIZE_BIND_LINE_LENGTH = True
    DEFAULT_ARROW_SIZE = 0.05

    @staticmethod
    def _isHexColorinName(name) -> str:
        if '#' in name:
            name = name.split('#', 2)[1]
            name = name.split('_', 2)[0]
            if len(name) == 6 or len(name) == 8:
                return name
            else:
                return None
        else:
            return None

    @staticmethod
    def _isSizeinName(name:str) -> float:
        if '&' in name:
            size = name.split('&', 2)[1]
            try:
                size = float(size)
                return size
            except:
                return DEFAULT_SIZE
        else:
            return DEFAULT_SIZE

    @staticmethod
    def _decode_HexColor_to_RGB(hexcolor):
        if hexcolor is None:
            return None
        if len(hexcolor) == 6:
            return tuple(int(hexcolor[i:i+2], 16) / 255. for i in (0, 2, 4))
        elif len(hexcolor) == 8:
            return tuple(int(hexcolor[i:i+2], 16) / 255. for i in (0, 2, 4, 6))
        else:
            return (0.9, 0.9, 0.9, 0.9)

    @staticmethod
    def _get_R_between_two_vec(src, dst):
        """ src: (B, 3)
            dst: (B, 3)

            dst = R @ src.T
        """
        src = src / (linalg.norm(src, axis=-1, keepdims=True) + 1e-7)
        dst = dst / (linalg.norm(dst, axis=-1, keepdims=True) + 1e-7)
        y_ax = np.cross(src, dst, )
        y_ax = y_ax / (linalg.norm(y_ax, axis=-1, keepdims=True) + 1e-7)
        y_ax = np.where(linalg.norm(y_ax, axis=-1, keepdims=True) < 1e-7, np.array([0, 1, 0]), y_ax)


        x_src_ax = np.cross(y_ax, src, )
        x_src_ax = x_src_ax / (linalg.norm(x_src_ax, axis=-1, keepdims=True) + 1e-7)
        x_dst_ax = np.cross(y_ax, dst, )
        x_dst_ax = x_dst_ax / (linalg.norm(x_dst_ax, axis=-1, keepdims=True) + 1e-7)
        f_src = np.concatenate([x_src_ax[..., None], y_ax[..., None], src[..., None]], axis=-1) # (B, 3, 3)
        f_dst = np.concatenate([x_dst_ax[..., None], y_ax[..., None], dst[..., None]], axis=-1) # (B, 3, 3)
        f_src = np.transpose(f_src, [0, 2, 1])
        r = f_dst @ f_src # (B, 3, 3)
        return r

    @staticmethod
    def _getArrowfromLine(
            v:np.ndarray,
            color:np.ndarray,
            arrow_size_bind_line_length:bool=DEFAULT_ARROW_SIZE_BIND_LINE_LENGTH,
            arrow_size:float=DEFAULT_ARROW_SIZE):



        verctor_line = v[:, 1] - v[:, 0]

        nline = np.linalg.norm(verctor_line, axis=-1, keepdims=True)
        try:
            arrowSize = float(arrow_size)
        except:
            arrowSize = dataParser.DEFAULT_ARROW_SIZE
        if not np.isfinite(arrowSize) or arrowSize <= 0:
            arrowSize = dataParser.DEFAULT_ARROW_SIZE
        B = len(verctor_line)
        BR = dataParser._get_R_between_two_vec(np.array([[0, 0, 1]]).repeat(len(verctor_line), axis=0), verctor_line) # (B, 3, 3)
        temp, normal, indices = Arrow.getTemplate(size=arrowSize) # (12, 3)
        numV = temp.shape[0]
        numI = indices.shape[0]
        temp = temp[None, ...].repeat(len(verctor_line), axis=0) # (B, 12, 3)
        normal = normal[None, ...].repeat(len(verctor_line), axis=0) # (B, 12, 3)
        if arrow_size_bind_line_length:
            temp *= nline[:, None]

        BR = BR[:, None, ...].repeat(numV, axis=1)
        BR = BR.reshape(-1, 3, 3) # (B*12, 3, 3)
        temp = temp.reshape(-1, 1, 3)
        temp = BR @ temp.transpose(0, 2, 1)
        T = v[:, 1, :][:,None,:]
        T = T.repeat(numV, axis=1).reshape(-1, 3)
        vertex = temp.transpose(0, 2, 1).reshape(-1, 3)
        vertex = vertex + T

        normal = normal.reshape(-1, 1, 3)
        normal = (BR @ normal.transpose(0, 2, 1)).transpose(0, 2, 1).reshape(-1, 3)

        indices = indices[None, ...].repeat(len(verctor_line), axis=0).reshape(-1, 3)

        offsets = np.arange(0, len(verctor_line), 1, dtype=np.uint32).repeat(numI, axis=0)
        offsets *= numV

        if arrow_size_bind_line_length:
            arrowHeight = arrowSize * nline
        else:
            arrowHeight = np.full_like(nline, arrowSize)

        if hasattr(color, 'ndim') and color.ndim > 1:
            color = color[..., 1, :]
            color = color.repeat(numV, axis=0).reshape(-1, color.shape[-1])

        return Arrow(vertex=vertex, indices=indices+offsets[:, None], normal=normal, color=color), arrowHeight

    @staticmethod
    def _rmnan(v):
        v = np.array(v, dtype=np.float32)
        nan_mask = np.logical_not(np.isnan(v))
        rows_with_nan = np.all(nan_mask, axis=1)
        indices = np.where(rows_with_nan)[0]
        return v[indices]

    @staticmethod
    def parseArray(
            k:str,
            v:np.ndarray,
            cm:colorManager,
            arrow=False,
            arrow_size_bind_line_length:bool=DEFAULT_ARROW_SIZE_BIND_LINE_LENGTH,
            arrow_size:float=DEFAULT_ARROW_SIZE):

        v = np.nan_to_num(v)
        v = np.float32(v)



        # print(k, ':', v.nbytes, 'bytes')
        # assert v.nbytes < 1e8, 'array too large, must slice to show'

        n_color = dataParser._decode_HexColor_to_RGB(dataParser._isHexColorinName(k))
        user_color = n_color if n_color is not None else cm.get_next_color()

        # -------- lines with arrows
        if (len(v.shape) >= 2 and v.shape[-2] == 2 and v.shape[-1] in (3, 6, 7) and 'line' in k): # (..., 2, 3)

            if v.shape[-1] in (6, 7):
                user_color = v[..., 3:].reshape(-1, 2, v.shape[-1]-3)
                v = v[..., :3]


            v = v.reshape(-1, 2, 3)

            #-----# Arrow
            if arrow:
                arrow, height = dataParser._getArrowfromLine(
                    v,
                    user_color,
                    arrow_size_bind_line_length=arrow_size_bind_line_length,
                    arrow_size=arrow_size,
                )
                lineNormal = np.linalg.norm(v[:, 1] - v[:, 0], axis=-1, keepdims=True)
                lineNormal = (v[:, 1] - v[:, 0]) / (lineNormal + 1e-7)
                vSubArrow = v[:, 1] - lineNormal * height
                vSubArrow = np.stack((v[:, 0], vSubArrow), axis=1)
                lines = Lines(vertex=vSubArrow, color=user_color, size=dataParser._isSizeinName(k))
                obj = UnionObject()
                obj.add(arrow)
                obj.add(lines)

            else:
                obj = Lines(vertex=v, color=user_color, size=dataParser._isSizeinName(k))


        # -------- bounding box
        elif (len(v.shape) >= 2 and v.shape[-2] == 8 and v.shape[-1] in (3, 6, 7) and 'bbox' in k): # (..., 8, 3)

            if v.shape[-1] in (6, 7):
                user_color = v[..., 3:].reshape(-1, 8, v.shape[-1]-3)
                v = v[..., :3]

            v = v.reshape(-1, 8, 3)
            obj = BoundingBox(vertex=v, color=user_color, size=dataParser._isSizeinName(k))


        # -------- pointcloud
        elif len(v.shape) >= 2 and v.shape[-1] == 3: # (..., 3)
            v = v.reshape(-1, 3)
            obj = PointCloud(vertex=v, color=user_color, size=dataParser._isSizeinName(k))


        # -------- pointcloud with point-wise color
        elif len(v.shape) >= 2 and v.shape[-1] in (6, 7): # (..., 6)
            vertex = v[..., :3].reshape(-1, 3)
            if v.shape[-1] == 6:
                color = v[..., 3:6].reshape(-1, 3)
            else:
                color = v[..., 3:7].reshape(-1, 4)

            obj = PointCloud(vertex=vertex, color=color, size=dataParser._isSizeinName(k))


        # -------- coordinate axis
        elif len(v.shape) >= 2 and v.shape[-1] == 4 and v.shape[-2] == 4: # (..., 4, 4)
            v = v.reshape(-1, 4, 4)
            B = len(v)
            length = 1.0
            mat = v.repeat(3, axis=0)
            line_base = np.array([[length, 0, 0],
                    [0, length, 0],
                    [0, 0, length],
                    ], dtype=np.float32) # (3, 3)
            line_base = np.tile(line_base, (B, 1))[..., None] # (3, 3) -> (N3, 3, 1)
            # print(line_base.shape)
            # print(v.shape)
            line_trans = np.einsum('bij,bjk->bik', mat[:, :3, :3], line_base)[..., 0] # B 3
            # line_trans += mat[:, :3, 3]
            line_trans = np.concatenate((np.zeros_like(line_trans) + mat[:, :3, 3], line_trans + mat[:, :3, 3]), axis=1)

            color = np.array(
                [
                    [176, 48, 82, 200],
                    [176, 48, 82, 200],
                    [136, 194, 115, 200],
                    [136, 194, 115, 200],
                    [2, 76, 170, 200],
                    [2, 76, 170, 200],
                ]
            ) / 255.

            color = np.tile(color, (B, 1)).reshape(-1, 4)
            line_trans = line_trans.reshape(-1, 3)
            obj = Lines(vertex=line_trans, color=color, size=dataParser._isSizeinName(k))

        else:
            return None, k, ((0.9, 0.9, 0.9),), False

        return obj, k, obj.mainColors, True

    @staticmethod
    def parseDict(k:str, v:dict):
        if not is_mesh_dict(v):
            return None, k, ((0.9, 0.9, 0.9),), False
        assert hasattr(v['vertex'], 'shape'), 'mesh vertex must be numpy array'
        assert hasattr(v['face'], 'shape'), 'mesh face must be numpy array'
        if v['vertex'].shape[-1] == 3:
            obj = Mesh(v['vertex'], v['face'])
        elif v['vertex'].shape[-1] in (6, 7):
            obj = Mesh(v['vertex'][..., :3], v['face'], color=v['vertex'][..., 3:])
        elif v['vertex'].shape[-1] == 9:
            obj = Mesh(v['vertex'][..., :3], v['face'], color=v['vertex'][..., 3:6], norm=v['vertex'][..., 6:])
        elif v['vertex'].shape[-1] == 10:
            obj = Mesh(v['vertex'][..., :3], v['face'], color=v['vertex'][..., 3:7], norm=v['vertex'][..., 7:10])
        else:
            errShape = v['vertex'].shape
            raise ValueError(f'Vertex format error: vertex shape must be (N, 3), (N, 6), (N, 7), (N, 9) or (N, 10) but got {errShape}')

        if 'rt_material' in v:
            from glw.raytracing import validate_material
            obj.setProp('rt_material_source', validate_material(v['rt_material']))

        return obj, k, obj.mainColors, False

    @staticmethod
    def parseTrimesh(k:str, v:trimesh.parent.Geometry3D, cm:colorManager):

        if isinstance(v, trimesh.Scene):
            print(f'parse Trimesh.Scene, {len(v.geometry)} meshes found')
            _meshlist = []
            for _k, mesh in v.geometry.items():
                _meshlist.append(mesh)
            v = trimesh.util.concatenate(_meshlist)



        if isinstance(v, (trimesh.Trimesh)):

            # if hasattr(v, 'scale') and v.scale > 100:
            #     v.apply_scale(1 / v.scale * 10)



            if hasattr(v, 'visual') and hasattr(v.visual, 'material'):

                if isinstance(v.visual.material, (SimpleMaterial, PBRMaterial)):
                    tex = v.visual.material
                else:
                    tex = None
            else:
                tex = None

            # vertex_color = v.visual.vertex_colors /255. if isinstance(v.visual, ColorVisuals) else None
            texcoord = v.visual.uv.view(np.ndarray).astype(np.float32) if isinstance(v.visual, TextureVisuals) and hasattr(v.visual, 'uv') and hasattr(v.visual.uv, 'view') else None

            texture_filter = None
            if isinstance(getattr(v, 'metadata', None), dict):
                texture_filter = v.metadata.get('b3d_texture_filter')

            obj = Mesh(v.vertices.view(np.ndarray).astype(np.float32),
                    v.faces.view(np.ndarray).astype(np.uint32),
                    # norm=v.face_normals.view(np.ndarray).astype(np.float32),
                    norm=v.vertex_normals.view(np.ndarray).astype(np.float32),
                    color=None,
                    texture=tex,
                    texcoord=texcoord,
                    texture_filter=texture_filter,
                    faceNorm=False
                    )


            if isinstance(getattr(v, 'metadata', None), dict) and 'b3d_rt_material' in v.metadata:
                from glw.raytracing import validate_material
                obj.setProp('rt_material_source', validate_material(v.metadata['b3d_rt_material']))

            main_colors = obj.mainColors
            return obj, k, main_colors, False



        elif isinstance(v, trimesh.PointCloud):
            if hasattr(v, 'colors') and hasattr(v, 'vertices') and len(v.colors.shape) > 1 and v.colors.shape[0] == v.vertices.shape[0]:
                if np.max(v.colors) > 1:
                    colors = v.colors / 255.
                else:
                    colors = v.colors
                array = np.concatenate((v.vertices, colors), axis=-1)
                return dataParser.parseArray(k, array, cm)
            else:
                return dataParser.parseArray(k, np.array(v.vertices), cm)

            # self.add2ObjPropsTable(v, k, adjustable=True)

        else:
            raise ValueError(f'unsupported Trimesh object, {v.__class__.__name__}')

    @staticmethod
    def loadNpFile(file) -> dict:
        def unwrap(value):
            # np.save/np.savez wrap dictionaries in scalar object arrays.
            if isinstance(value, np.ndarray) and value.shape == () and value.dtype == object:
                item = value.item()
                if isinstance(item, dict):
                    return {key: unwrap(child) for key, child in item.items()}
            if isinstance(value, dict):
                return {key: unwrap(child) for key, child in value.items()}
            return value

        obj = np.load(file, allow_pickle=True)
        if isinstance(obj, np.lib.npyio.NpzFile):
            try:
                obj_dict = {key: unwrap(obj[key]) for key in obj.files}
            finally:
                obj.close()
            return obj_dict
        obj = unwrap(obj)
        if isinstance(obj, dict):
            return obj
        if isinstance(obj, np.ndarray):
            return {'numpy file': obj}
        raise ValueError(f'Unknown numpy file type: {type(obj)}')

    @staticmethod
    def loadFromAny(fullpath, extName):



        def _trimeshGetTransformChain(graph:SceneGraph, nodeName:str, ptransform=np.eye(4).astype(np.float32)):
            transform, parent = graph.get(nodeName)
            transform = transform @ ptransform
            if parent is None:
                return transform
            else:
                return _trimeshGetTransformChain(graph, parent, transform)


        if isinstance(fullpath, str) and os.path.isfile(fullpath):
            _extName = os.path.splitext(fullpath)[-1][1:]

            if _extName.lower() in ('npz', 'npy'):
                obj = dataParser.loadNpFile(fullpath)
            elif _extName.lower() in ('obj', 'ply', 'stl', 'pcd', 'glb', 'xyz', 'gltf'):
                baseName = os.path.basename(fullpath)
                fileName = os.path.splitext(baseName)[0]
                if _extName.lower() in ('glb', 'gltf'):
                    tobj = load_gltf_scene(fullpath, process=False)
                else:
                    tobj = trimesh.load(fullpath, process=False)
                obj = {}
                if isinstance(tobj, trimesh.Scene):
                    # for _k, mesh in tobj.geometry.items():
                    #     if isinstance(mesh, trimesh.parent.Geometry3D):
                    #         obj[f'{_k}'] = mesh
                    for key, mesh in tobj.geometry.items():
                        if isinstance(mesh, trimesh.parent.Geometry3D):
                            nodeName = tobj.graph.geometry_nodes[key][0]
                            transform = tobj.graph.get(nodeName)[0]
                            if _extName.lower() in ('glb', 'gltf'):
                                transform =dataParser.R_YUP_TO_ZUP @ transform
                            mesh.apply_transform(transform)
                            obj[f'{key}'] = mesh

                elif isinstance(tobj, trimesh.parent.Geometry3D):
                    obj[fileName] = tobj

            elif _extName in ['h5', 'H5']:
                # obj = h5py.File(fullpath, 'r', track_order=True)
                raise NotImplementedError('HDF5 file loading is not supported')
            else:
                obj = pickle.load(open(fullpath, 'rb'))

        # load file from API or slice
        elif isinstance(fullpath, (dict)):
            obj = fullpath

        # load file from remote
        elif isinstance(fullpath, (io.BytesIO, io.BufferedReader, io.BufferedWriter)):
            if extName.lower() in ('npz', 'npy'):
                obj = dataParser.loadNpFile(fullpath)
            else:
                obj = pickle.load(fullpath)

        else:
            raise ValueError(f'Unknown file type: {type(fullpath)}')


        if not isinstance(obj, dict):
            raise RuntimeError('data must be a dict')

        return obj




class App(QMainWindow):
    # ----------------------------------------------------------------------
    sendCodeSignal = Signal(str, str)
    sftpSignal = Signal(str, dict)
    quitBackendSignal = Signal()
    sftpDownloadCancelSignal = Signal()
    sftpShutdownSignal = Signal()
    checkSignal = Signal(str)

    # NOTE: this signal should not be used for internal
    workspaceUpdatedSignal = Signal(dict)

    def __init__(self, glMajorVersion:int=4, glMinorVersion:int=6) -> None:
        """"""
        super().__init__()

        self.glMajorVersion = glMajorVersion
        self.glMinorVersion = glMinorVersion

        self.ui = Ui_MainWindow()
        self.ui.setupUi(self)
        self.tgtTheme = Theme.AUTO
        self.tgtMicaStyle = DWM_SYSTEMBACKDROP_TYPE.DWMSBT_TABBEDWINDOW
        self.backdropController = BackdropController(
            theme=self.tgtTheme,
            style=self.tgtMicaStyle,
            auto_is_dark=isDarkTheme,
        )
        configure_translucent_window(self)
        configure_translucent_window(self.ui.centralwidget)
        self.backdropController.bind(
            windows=(self,),
            background_widgets=(self.ui.centralwidget,),
            opengl_widgets=(self.ui.openGLWidget,),
        )
        self._systemBackdropActive = self.backdropController.active
        self.ui.openGLWidget.setThemeColor(themeColor())
        self.checkUpdateOnStartup = True
        self.arrowSizeBindLineLength = dataParser.DEFAULT_ARROW_SIZE_BIND_LINE_LENGTH
        self.arrowSize = dataParser.DEFAULT_ARROW_SIZE

        self._panelWidthRatio = TOOL_UI_WIDTH / 1600
        self._panelReveal = 1.0
        self.ui.tool.setFixedWidth(TOOL_UI_WIDTH)
        self.ui.tool.setParent(self)
        self.ui.tool.move(15, 10)
        # add shadow
        self.shadow = QGraphicsDropShadowEffect()
        self.shadow.setBlurRadius(30)
        self.shadow.setColor(QColor(80, 80, 80))
        self.shadow.setOffset(0, 0)

        self.ui.tool.setGraphicsEffect(self.shadow)


        self.tool_anim = QVariantAnimation(self)
        self.tool_anim.setDuration(200)
        self.tool_anim.setEasingCurve(QEasingCurve.InOutQuart)
        self.tool_anim.valueChanged.connect(self._setPanelReveal)

        self.tool_anim_button = ToggleToolButton(FIF.PIN, self)
        self.tool_anim_button.move(TOOL_UI_WIDTH+30, 15)
        self.tool_anim_button.setFixedSize(30, 30)
        self.tool_anim_button.toggle()
        self.tool_anim_button.toggled.connect(self.moveToolWidget)


        # self.windowBlocker = windowBlocker(self)

        self.colormanager = colorManager()

        self.dragWidget1 = DragDropWidget(self, acceptedExtensions=dataParser.SUPPORT_EXT, message='Drag a file here to reset and load')
        self.dragWidget1.setThemeColor(themeColor())
        self.dragWidget1.setTheme(self.tgtTheme)
        self.dragWidget1.hide()
        self.dragWidget2 = DragDropWidget(self, acceptedExtensions=dataParser.SUPPORT_EXT, message='Drag files here to merge')
        self.dragWidget2.setThemeColor(themeColor())
        self.dragWidget2.setTheme(self.tgtTheme)
        self.dragWidget2.hide()
        self.dragWidget3 = DragDropWidget(self, acceptedExtensions=['.py', '.txt'], message='Drag a script here to run')
        self.dragWidget3.setThemeColor(themeColor())
        self.dragWidget3.setTheme(self.tgtTheme)
        self.dragWidget3.hide()


        self.resize(1600,900)

        self.currentPath = './'

        self.isNolyBw = True

        self.currentScriptPath = ''

        self._workspace_obj = {}

        self.obj_properties = {}

        old_object_table = self.ui.tableWidget_obj
        self.ui.tableWidget_obj = ObjectTreeWidget(self.ui.tool)
        self.ui.verticalLayout.replaceWidget(old_object_table, self.ui.tableWidget_obj)
        old_object_table.hide()
        old_object_table.deleteLater()
        self.ui.tableWidget_obj.objectPropsChanged.connect(self.ui.openGLWidget.setObjectProps)
        self.ui.openGLWidget.setMaterialEditor(self._editViewportMaterial)
        self._setupResizablePanel()

        self.ui.tableWidget.setBorderVisible(True)
        self.ui.tableWidget.setBorderRadius(6)

        self.fileDownloadDelegate = FileDownloadDelegate(self.ui.tableWidget)
        self.ui.tableWidget.setItemDelegate(self.fileDownloadDelegate)

        self.ui.pushButton_openfolder.clicked.connect(self.openFolder)
        self.ui.pushButton_openfolder.setIcon(FIF.FOLDER)
        self.ui.pushButton_openremotefolder.setIcon(FIF.CLOUD_DOWNLOAD)
        self.ui.tableWidget.currentCellChanged.connect(self.cellClickedCallback)
        self.ui.tableWidget.cellDoubleClicked.connect(self.cellClickedCallback)
        self.ui.tableWidget.setSortingEnabled(True)
        self.ui.tableWidget.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.ui.tableWidget.setSelectionMode(QAbstractItemView.SingleSelection)
        self.ui.tableWidget.setColumnWidth(0, 240)

        self.tableWidgetMenu = RoundMenu(parent=self)
        self.tableWidgetRefreshAction = Action(FIF.SYNC, 'Refresh', self)
        self.tableWidgetRefreshAction.triggered.connect(self.refreshFileList)
        self.tableWidgetOpeninFileBrowserAction = Action(FIF.LINK, 'Open in File Browser', self)
        self.tableWidgetOpeninFileBrowserAction.triggered.connect(self._openInFileBrowser)
        self.tableWidgetCopyPathAction = Action(FIF.COPY, 'Copy file path', self)
        self.tableWidgetCopyPathAction.triggered.connect(self._copyFilePath)
        self.tableWidgetMergeAction = Action(FIF.ADD, 'Merge', self)
        self.tableWidgetMergeAction.triggered.connect(self._mergeFiletoScene)
        self.tableWidgetMenu.addActions([self.tableWidgetRefreshAction, self.tableWidgetOpeninFileBrowserAction,
                                         self.tableWidgetCopyPathAction, self.tableWidgetMergeAction])

        self.tableCurrentHoverItem = None

        self.tableObjectWidgetMenu = RoundMenu(parent=self)
        self._contextMaterialTarget = None
        self.tableObjectWidgetMaterialAction = Action(text='Material…', parent=self)
        self.tableObjectWidgetMaterialAction.triggered.connect(self._editObjectMenuMaterial)
        self.tableObjectWidgetDeleteAction = Action(FIF.BROOM, 'Clear all', self)
        self.tableObjectWidgetDeleteAction.triggered.connect(self.clear)
        self.tableObjectWidgetMenu.addActions([
            self.tableObjectWidgetMaterialAction, self.tableObjectWidgetDeleteAction])
        self.ui.tableWidget_obj.setContextMenuPolicy(Qt.CustomContextMenu)
        self.ui.tableWidget_obj.customContextMenuRequested.connect(self._popObjectTableMenu)

        self.ui.tableWidget.setContextMenuPolicy(Qt.CustomContextMenu)
        self.ui.tableWidget.customContextMenuRequested.connect(self._popFileTableMenu)

        self.ui.pushButton_openscript.clicked.connect(self.openScript)
        self.ui.pushButton_openscript.setIcon(FIF.CODE)
        self.ui.pushButton_runscript.clicked.connect(self.runScript)



        self.backendSFTP = backendSFTP(cacheDir=os.path.join(DEFAULT_WORKSPACE, 'cache'))
        self.backendSFTPThread = QThread(self, )
        self.backendSFTP.moveToThread(self.backendSFTPThread)
        self.backendSFTP.executeSignal.connect(self.backendExeUICallback)


        self.sftpDownloadCancelSignal.connect(self.backendSFTP.cancelDownload, Qt.DirectConnection)
        self.sftpShutdownSignal.connect(self.backendSFTP.shutdown, Qt.QueuedConnection)
        self.backendSFTP.shutdownFinished.connect(self.backendSFTPThread.quit, Qt.DirectConnection)

        self.remoteUI = RemoteUI()
        self.remoteUI.executeSignal.connect(self.backendSFTP.run, Qt.QueuedConnection)
        self.backendSFTP.connectionFinishedSignal.connect(self.remoteUI.connectionFinished)
        self.sftpSignal.connect(self.backendSFTP.run, Qt.QueuedConnection)
        self.backendSFTP.infoSignal.connect(self.popMessage)

        self.fileDetailUI = fileDetailInfoUI()
        self._detailObj = None
        self._detailPage = 0
        self._detailDirty = False
        self.ui.label_info.setParent(self.fileDetailUI)
        self.fileDetailUI.verticalLayout.addWidget(self.ui.label_info)
        self.ui.label_info.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.ui.label_info.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.ui.label_info.setLineWrapMode(QTextEdit.LineWrapMode.WidgetWidth)
        self.ui.label_info.setFont(QFont(['Segoe UI', 'Microsoft YaHei UI', 'Arial'], 10, QFont.Weight.Medium))
        self.ui.label_info.setOpenLinks(False)
        self.ui.label_info.anchorClicked.connect(self._openContentInfoPage)
        self.ui.pushButton_opendetail.clicked.connect(self.openDetailUI)
        self.ui.pushButton_opendetail.setIcon(FIF.INFO)
        self.backdropController.bind(
            windows=(self, self.remoteUI, self.fileDetailUI),
            background_widgets=(self.ui.centralwidget, self.remoteUI, self.fileDetailUI),
            opengl_widgets=(self.ui.openGLWidget,),
        )

        self.backendSFTPThread.start()

        self.ui.pushButton_openconsole.clicked.connect(self.showConsole)
        self.ui.pushButton_openconsole.setIcon(FIF.COMMAND_PROMPT)
        self.console = consoleUI(self)
        self.console.setHidden(True)
        self.console.setGeometry(350, 600, 800, 200)

        self.ui.checkBox_arrow.setOnText('On')
        self.ui.checkBox_arrow.setOffText('Off')

        self.center_all = None

        self.ui.pushButton_openremotefolder.clicked.connect(self.openRemoteUI)

        # self.remoteUI.closedSignal.connect(lambda:self.windowBlocker.setHidden(True))
        # self.remoteUI.showSiganl.connect(lambda:self.windowBlocker.setHidden(False))
        self.backendSFTP.listFolderContextSignal.connect(self.remoteUI.setFolderContents)

        self.ui.pushButton_runscript.setIcon(FIF.SEND)
        self.ui.pushButton_runscript.setEnabled(False)

        # self.themeToolButtonMenu = RoundMenu(parent=self)
        self.themeToolButtonMenu = CheckableMenu(parent=self, indicatorType=MenuIndicatorType.RADIO)
        self.themeLIGHTAction = Action(FIF.BRIGHTNESS, 'Light   ', self, checkable=True)
        self.themeDARKAction = Action(FIF.QUIET_HOURS, 'Dark   ', self, checkable=True)
        self.themeAUTOAction = Action(FIF.CONSTRACT, 'Auto   ', self, checkable=True)
        self.themeToolButtonMenu.addActions([self.themeLIGHTAction, self.themeDARKAction, self.themeAUTOAction])


        self.themeMicaStyleMenu = CheckableMenu('Mica', parent=self, indicatorType=MenuIndicatorType.RADIO)
        self.themeMicaStyleMenu.setIcon(FIF.TRANSPARENT)
        self.themeMicaStyleNONEAction = Action(text='None', parent=self, checkable=True)
        self.themeMicaStyleMAINWINDOWAction = Action(text='Main Window', parent=self, checkable=True)
        self.themeMicaStyleTRANSIENTWINDOWAction = Action(text='Transient Window', parent=self, checkable=True)
        self.themeMicaStyleTABBEDWINDOWAction = Action(text='Tabbed Window', parent=self, checkable=True)
        self.themeMicaStyleMenu.addActions([self.themeMicaStyleNONEAction, self.themeMicaStyleMAINWINDOWAction, self.themeMicaStyleTRANSIENTWINDOWAction, self.themeMicaStyleTABBEDWINDOWAction])
        self.themeToolButtonMenu.addMenu(self.themeMicaStyleMenu)

        self.ui.toolButton_theme.setMenu(self.themeToolButtonMenu)
        self.ui.toolButton_theme.setIcon(FIF.PALETTE)

        self.themeLIGHTAction.triggered.connect(lambda:self.changeTheme(Theme.LIGHT))
        self.themeDARKAction.triggered.connect(lambda:self.changeTheme(Theme.DARK))
        self.themeAUTOAction.triggered.connect(lambda:self.changeTheme(Theme.AUTO))

        if supports_backdrop_styles():
            self.themeMicaStyleNONEAction.triggered.connect(lambda:self.changeMicaStyle(DWM_SYSTEMBACKDROP_TYPE.DWMSBT_NONE))
            self.themeMicaStyleMAINWINDOWAction.triggered.connect(lambda:self.changeMicaStyle(DWM_SYSTEMBACKDROP_TYPE.DWMSBT_MAINWINDOW))
            self.themeMicaStyleTRANSIENTWINDOWAction.triggered.connect(lambda:self.changeMicaStyle(DWM_SYSTEMBACKDROP_TYPE.DWMSBT_TRANSIENTWINDOW))
            self.themeMicaStyleTABBEDWINDOWAction.triggered.connect(lambda:self.changeMicaStyle(DWM_SYSTEMBACKDROP_TYPE.DWMSBT_TABBEDWINDOW))
        else:
            self.themeMicaStyleMenu.setEnabled(False)

        self.ui.spinBox.valueChanged.connect(self.slicefromBatch)


        self.configPath = os.path.join(DEFAULT_WORKSPACE, 'user.config')
        self.loadSettings()


        self.changeTheme(self.tgtTheme)
        self.changeMicaStyle(self.tgtMicaStyle)

        self.ui.openGLWidget.infoSignal.connect(self.popMessage)
        self.ui.openGLWidget.cameraSelectedSignal.connect(self._onCameraSelectedFromWidget)

        if self.checkUpdateOnStartup:
            self.backendCheckVersion = backendCheckVersion()
            self.backendCheckVersionThread = QThread(self, )
            self.backendCheckVersion.moveToThread(self.backendCheckVersionThread)
            self.backendCheckVersion.infoSignal.connect(self.versionCheckedCallback)
            self.checkSignal.connect(self.backendCheckVersion.run)
            self.backendCheckVersionThread.start()
            self.checkSignal.emit(B3D_VERSION)


        self.setupScriptEnv()
        self._layoutToolPanel()





    def setupScriptEnv(self, ):
        # rename
        self.GL = self.ui.openGLWidget
        self.resetScriptNamespace()
        self.scriptModules = set()

        self.lastScriptPaths = ''

        stubsModule = ModuleType('b3d')
        stubsModule.b3d = self
        sys.modules['b3d'] = stubsModule


    def resetScriptNamespace(self, ):
        # delete objects in script namespace
        try:
            if hasattr(self, 'script_namespace'):
                for k, v in self.script_namespace.items():
                    if k in ('Batch3D', 'b3d'):
                        continue
                    if isinstance(v, QThread):
                        v.quit()
                        v.wait()
                    elif isinstance(v, QObject):
                        if hasattr(v, 'isWindow') and v.isWindow():
                            v.close()
                        if hasattr(v, 'deleteLater'):
                            v.deleteLater()
                    else:
                        del v

            self.workspaceUpdatedSignal.disconnect()
            self.GL.leftMouseClickSignal.disconnect()
            self.GL.rightMouseClickSignal.disconnect()
            self.GL.middleMouseClickSignal.disconnect()
            self.GL.mouseReleaseSignal.disconnect()
            self.GL.mouseMoveSignal.disconnect()


        except:
            # traceback.print_exc()
            ...


        finally:
            self.script_namespace = {'Batch3D':self, 'b3d':self, '__name__':'__script__', '__builtins__': __builtins__,}
            self.console.setGlobals(self.script_namespace)
            # self.script_namespace = {'Batch3D':self, 'b3d':self}

    def _setupResizablePanel(self):
        layout = self.ui.verticalLayout
        index = layout.indexOf(self.ui.tableWidget)
        layout.removeWidget(self.ui.tableWidget)
        layout.removeWidget(self.ui.tableWidget_obj)
        layout.removeItem(self.ui.horizontalLayout_9)
        layout.removeItem(self.ui.horizontalLayout_10)

        self.ui.panelSplitter = PanelSplitter(self.ui.tool)
        self.ui.tableWidget.setMinimumHeight(80)
        self.ui.tableWidget_obj.setMinimumHeight(80)
        file_section = QWidget(self.ui.panelSplitter)
        file_layout = QVBoxLayout(file_section)
        file_layout.setContentsMargins(0, 0, 0, 0)
        file_layout.setSpacing(6)
        self._fileFilterMatcher = compile_filename_filter('')
        self.ui.fileFilterBar = FileFilterBar(file_section)
        self.ui.fileFilterBar.filterChanged.connect(self._applyFileFilter)
        file_layout.addWidget(self.ui.fileFilterBar)
        file_layout.addWidget(self.ui.tableWidget, 1)
        file_section.setMinimumHeight(120)
        self.ui.panelSplitter.addWidget(file_section)

        object_section = QWidget(self.ui.panelSplitter)
        object_layout = QVBoxLayout(object_section)
        object_layout.setContentsMargins(0, 0, 0, 0)
        object_layout.addLayout(self.ui.horizontalLayout_9)
        object_layout.addLayout(self.ui.horizontalLayout_10)
        object_layout.addWidget(self.ui.tableWidget_obj, 1)
        object_section.setMinimumHeight(160)
        self.ui.panelSplitter.addWidget(object_section)
        self.ui.panelSplitter.setSizes([300, 400])
        layout.insertWidget(index, self.ui.panelSplitter, 1)
        margins = layout.contentsMargins()
        layout.setContentsMargins(margins.left(), margins.top(), max(12, margins.right()), margins.bottom())

        self.panelWidthHandle = PanelWidthHandle(self.ui.tool)
        self.panelWidthHandle.widthRequested.connect(self._setPanelWidth)
        configure_panel_scrolling(self.ui.tableWidget)
        configure_panel_scrolling(self.ui.tableWidget_obj)

    def _applyFileFilter(self, query=None):
        if query is not None:
            self._fileFilterMatcher = compile_filename_filter(query)
        table = self.ui.tableWidget
        blocked = table.blockSignals(True)
        updates_enabled = table.updatesEnabled()
        table.setUpdatesEnabled(False)
        try:
            for row in range(table.rowCount()):
                item = table.item(row, 0)
                table.setRowHidden(row, item is not None and not self._fileFilterMatcher(item.text()))
            if table.currentRow() >= 0 and table.isRowHidden(table.currentRow()):
                table.clearSelection()
                table.setCurrentCell(-1, -1)
        finally:
            table.setUpdatesEnabled(updates_enabled)
            table.blockSignals(blocked)

    def _panelWidthBounds(self):
        # Round inward so the actual pixel width stays inside 20% .. 60%.
        return (self.width() + 4) // 5, 3 * self.width() // 5

    def _setPanelWidth(self, width):
        minimum, maximum = self._panelWidthBounds()
        width = max(minimum, min(maximum, int(width)))
        self._panelWidthRatio = width / max(1, self.width())
        self._layoutToolPanel()

    def _setPanelReveal(self, value):
        self._panelReveal = max(0.0, min(1.0, float(value)))
        self._layoutToolPanel()

    def _layoutToolPanel(self):
        if not hasattr(self, '_panelWidthRatio'):
            return
        minimum, maximum = self._panelWidthBounds()
        width = max(minimum, min(maximum, round(self.width() * self._panelWidthRatio)))
        panel = self.ui.tool
        panel.setFixedWidth(width)
        panel.setFixedHeight(max(1, self.height() - 20))
        hidden_x = -width - 20
        panel.move(round(hidden_x + (15 - hidden_x) * self._panelReveal), 10)
        pin_x = round(15 + (width + 15) * self._panelReveal)
        if hasattr(self, 'tool_anim_button'):
            self.tool_anim_button.move(pin_x, 15)
        if hasattr(self, 'panelWidthHandle'):
            self.panelWidthHandle.setGeometry(width - 10, 12, 10, max(0, panel.height() - 24))
            self.panelWidthHandle.setEnabled(self._panelReveal == 1.0)
            self.panelWidthHandle.raise_()
        if hasattr(self, 'console'):
            height = min(self.console.height(), max(1, self.height() - 30))
            self.console.setGeometry(pin_x, self.height() - height - 15,
                                     max(1, self.width() - pin_x - 15), height)

    def moveToolWidget(self, show=True):
        self.tool_anim.stop()
        self.tool_anim.setStartValue(self._panelReveal)
        self.tool_anim.setEndValue(1.0 if show else 0.0)
        self.tool_anim.start()

    def openFolder(self, path=None):

        if path is not None and isinstance(path, str):
            self.currentPath = path
        else:
            if os.path.exists(self.currentPath) and os.path.isdir(self.currentPath):
                self.currentPath = QFileDialog.getExistingDirectory(self,"Select Folder",self.currentPath) # 起始路径
            else:
                self.currentPath = QFileDialog.getExistingDirectory(self,"Select Folder",'./') # 起始路径

        self.ui.tableWidget.setSortingEnabled(False)
        if len(self.currentPath) and os.path.exists(self.currentPath):
            filelist = os.listdir(self.currentPath)
            filelist = natsort.natsorted(filelist, )
            filelist = filelist[::-1]
            self.ui.tableWidget.setRowCount(0)
            for f in filelist:
                fp = os.path.join(self.currentPath, f)
                stat_info = os.stat(fp)
                dt = datetime.datetime.fromtimestamp(stat_info.st_mtime) # .strftime('%Y-%m-%d %H:%M')
                self.addFiletoTable(f, fp, mtime=dt)

        self.ui.tableWidget.setSortingEnabled(True)
        self._applyFileFilter()

        if self.ui.tableWidget.rowCount() > 0:
            self.ui.tableWidget.blockSignals(True)
            self.ui.tableWidget.setCurrentCell(-1, -1)
            self.ui.tableWidget.blockSignals(False)

    def openRemoteFolder(self, filelist:dict[str, dict], dirname:str):

        filelist = natsort.natsorted(
            filelist.items(),
            key=lambda x: x[0],
        )
        filelist.reverse()
        filelist = dict(filelist)


        self.ui.tableWidget.setRowCount(0)
        self.ui.tableWidget.setSortingEnabled(False)
        for k, v in filelist.items():
            self.addFiletoTable(k, dirname + '/' + k, isRemote=True, mtime=v.get('mtime', datetime.datetime.fromtimestamp(0)))
        self.ui.tableWidget.setSortingEnabled(True)
        self._applyFileFilter()
        self.currentPath = DEFAULT_WORKSPACE

        if self.ui.tableWidget.rowCount() > 0:
            self.ui.tableWidget.blockSignals(True)
            self.ui.tableWidget.setCurrentCell(-1, -1)
            self.ui.tableWidget.blockSignals(False)

    def refreshFileList(self):

        if self.ui.tableWidget.rowCount() and isinstance(self.ui.tableWidget.item(0, 0), cellWidget):
            isRemote = self.ui.tableWidget.item(0, 0).isRemote
            if not isRemote:
                self.openFolder(self.currentPath)
                self.popMessage('Info', 'File list refreshed', 'complete')
            else:
                self.remoteUI.openFolder()

                self.popMessage('Info', 'Refreshing file list ...', 'msg')
        else:
            self.popMessage('Info', 'No files to refresh', 'complete')

    def _popFileTableMenu(self, pos):
        table = self.ui.tableWidget
        clicked = table.itemAt(pos)
        # Both columns refer to the filename item, which owns the source path.
        self.tableCurrentHoverItem = table.item(clicked.row(), 0) if clicked is not None else None
        has_file = self.tableCurrentHoverItem is not None and bool(self.tableCurrentHoverItem.fullpath)
        self.tableWidgetCopyPathAction.setEnabled(has_file)
        self.tableWidgetMergeAction.setEnabled(has_file)

        if table.rowCount() > 0:
            self.tableWidgetRefreshAction.setEnabled(True)
            first = table.item(0, 0)
            self.tableWidgetOpeninFileBrowserAction.setEnabled(isinstance(first, cellWidget) and not first.isRemote)
        else:
            self.tableWidgetRefreshAction.setEnabled(False)
            self.tableWidgetOpeninFileBrowserAction.setEnabled(False)
        self.tableWidgetMenu.popup(table.viewport().mapToGlobal(pos))

    def _copyFilePath(self):
        item = self.tableCurrentHoverItem
        if item is None or not item.fullpath:
            return
        path = item.fullpath
        if not item.isRemote:
            path = os.path.normpath(os.path.abspath(path))
        QApplication.clipboard().setText(path)

    def _openInFileBrowser(self, ):
        if os.path.exists(self.currentPath) and os.path.isdir(self.currentPath):
            if sys.platform == 'win32':
                os.startfile(self.currentPath)
            elif sys.platform == 'darwin':
                subprocess.Popen(['open', self.currentPath])
            else:
                subprocess.Popen(['xdg-open', self.currentPath])
        else:
            self.popMessage('Error', 'Current path does not exist or is not a directory', 'error')

    def addFiletoTable(self, text:str, filepath:str, isRemote=False, **kwargs):
        extName = os.path.splitext(filepath)[-1]

        if extName.lower() in dataParser.SUPPORT_EXT and not filepath.startswith('.'):

            self.ui.tableWidget.insertRow(0)

            event_widget = sortableCellWidget(text, fullpath=filepath, isRemote=isRemote)
            event_widget.setIcon(MyFluentIcon.File.qicon())
            event_widget.setSortData(text)
            event_widget.setToolTip('Double click to Reload' + '\n' + filepath)
            self.ui.tableWidget.setItem(0, 0, event_widget)

            mtime = kwargs.get('mtime', None)
            if mtime is not None:

                mtime_weight = sortableCellWidget(humanTimeDiff(mtime))
                mtime_weight.setSortData(mtime.strftime('%Y-%m-%d %H:%M'))
                self.ui.tableWidget.setItem(0, 1, mtime_weight)
            self.ui.tableWidget.setRowHidden(
                self.ui.tableWidget.row(event_widget), not self._fileFilterMatcher(text))

    def _popObjectTableMenu(self, position):
        table = self.ui.tableWidget_obj
        self._contextMaterialTarget = table.material_target_at(position)
        self.tableObjectWidgetMaterialAction.setEnabled(self._contextMaterialTarget is not None)
        self.tableObjectWidgetMenu.popup(table.viewport().mapToGlobal(position))

    def _editObjectMenuMaterial(self):
        target = self._contextMaterialTarget
        self._contextMaterialTarget = None
        if target is not None:
            view = self.ui.openGLWidget
            self.ui.tableWidget_obj.edit_raytracing_material(
                *target, is_current=lambda: view._hasMaterialTarget(*target))

    def _editViewportMaterial(self, object_id, mesh):
        table = self.ui.tableWidget_obj
        record = table._objects.get(object_id)
        if record is not None and record.get('obj') is mesh:
            table.setCurrentItem(record['item'])
            table.scrollToItem(record['item'])
            table.edit_raytracing_material(
                object_id, mesh, is_current=lambda:
                self.ui.openGLWidget._hasMaterialTarget(object_id, mesh))
            return
        # Direct GL objects and individual UnionObject leaves have no tree row.
        from ui.rtMaterialDialog import edit_raytracing_material
        view = self.ui.openGLWidget
        edit_raytracing_material(mesh, view, apply=lambda material:
                                view._applyPickedMaterial(object_id, mesh, material))

    def resetObjPropsTable(self, keys=None):
        self.ui.tableWidget_obj.begin_update(keys)

    def clearObjPropsTable(self):
        for object_id in self.ui.tableWidget_obj.end_update():
            self.ui.openGLWidget.updateObject(ID=object_id, obj=None)

    def changeObjectProps(self):
        self.ui.tableWidget_obj.apply_properties()

    def setObjectProps(self, key, props:dict):
        """Set properties on an object or every member of a group.

        Nested objects can be addressed by a tuple of dictionary keys or an
        escaped slash-separated ID, for example ('group1', 'pcd1').
        """
        try:
            if isinstance(key, tuple):
                return self.ui.tableWidget_obj.set_path_props(key, props)
            if key in self._workspace_obj:
                return self.ui.tableWidget_obj.set_path_props((key,), props)
            if self.ui.tableWidget_obj.set_object_props(str(key), props):
                return True
            path = tuple(part.replace('~1', '/').replace('~0', '~') for part in str(key).split('/'))
            return self.ui.tableWidget_obj.set_path_props(path, props)
        except Exception as exc:
            self.popMessage(f'Error setting object properties for {key}', str(exc), 'error')

    def add2ObjPropsTable(self, obj:BaseObject, name:str, colors=None, adjustable=False, path=None, source_path=None):
        return self.ui.tableWidget_obj.upsert_object(
            path=(name,) if path is None else path,
            object_id=name,
            obj=obj,
            colors=colors,
            adjustable=adjustable,
            source_path=source_path,
        )

    def _setContentInfo(self, obj):
        # Retain the displayed slice, but don't lay out a hidden QTextDocument.
        self._detailObj = obj
        self._detailPage = 0
        self._detailDirty = True
        if self.fileDetailUI.isVisible():
            self._refreshContentInfo()

    def _refreshContentInfo(self):
        if not self._detailDirty:
            return
        self.ui.label_info.setHtml(self.formatContentInfo(self._detailObj, self._detailPage))
        self._detailDirty = False

    def _openContentInfoPage(self, url):
        if url.scheme() != 'b3d-detail' or not isinstance(self._detailObj, dict):
            return
        try:
            page = int(url.path())
        except ValueError:
            return
        pages = max(1, (len(self._detailObj) + CONTENT_INFO_PAGE_SIZE - 1) // CONTENT_INFO_PAGE_SIZE)
        if 0 <= page < pages:
            self._detailPage = page
            self._detailDirty = True
            self._refreshContentInfo()
            self.ui.label_info.verticalScrollBar().setValue(0)

    def formatContentInfo(self, obj, page=0):
        class ContentPreview(reprlib.Repr):
            def repr_instance(self, value, level):
                if isinstance(value, np.ndarray):
                    # This also covers arrays nested inside lists and tuples.
                    text = np.array2string(value, threshold=64, edgeitems=2, max_line_width=100)
                    if len(text) > self.maxother:
                        text = text[:self.maxother] + ' ...'
                    return text
                return super().repr_instance(value, level)

        preview = ContentPreview()
        preview.maxlevel = 4
        preview.maxlist = preview.maxtuple = preview.maxset = 12
        preview.maxdict = 12
        preview.maxstring = 2048
        preview.maxother = 2048

        def esc(value):
            return html.escape(str(value), quote=True)

        def repr_text(value, limit=2048):
            try:
                text = preview.repr(value)
            except Exception as exc:
                text = f'<unrepresentable: {exc}>'
            text = text.replace('\r\n', '\n')
            if limit is not None and len(text) > limit:
                text = text[:limit].rstrip() + ' ...'
            return text

        def type_text(value):
            return value.__class__.__name__

        def shape_text(value):
            if hasattr(value, 'shape'):
                return str(value.shape)
            if isinstance(value, dict):
                return f'{len(value)} keys'
            if isinstance(value, (list, tuple, set)):
                return f'len={len(value)}'
            return ''

        def dtype_text(value):
            if hasattr(value, 'dtype'):
                return str(value.dtype)
            return ''

        theme = getattr(self, 'tgtTheme', qconfig.theme)
        is_light_theme = theme == Theme.LIGHT
        colors = {
            'text': '#202124' if is_light_theme else '#F2F4F8',
            'muted': '#667085' if is_light_theme else '#AAB2C0',
            'panel': '#F7F9FC' if is_light_theme else '#242A32',
            'nested_panel': '#FFFFFF' if is_light_theme else '#1D2229',
            'table_header': '#E8EEF6' if is_light_theme else '#303946',
            'table_row': '#FFFFFF' if is_light_theme else '#20262E',
            'table_row_nested': '#F8FAFD' if is_light_theme else '#252C35',
            'border': '#D7DEE8' if is_light_theme else '#3A4452',
            'code_bg': '#F2F4F7' if is_light_theme else '#151A20',
            'code_text': '#111827' if is_light_theme else '#E6EAF0',
        }

        def badge(text, bg, fg='#FFFFFF'):
            if not text:
                return ''
            return (
                f'<span style="background-color: {bg}; color: {fg}; '
                'font-size: 8.5pt; font-weight: 700;">'
                f'&nbsp;{esc(text)}&nbsp;</span>&nbsp;'
            )

        def value_badges(value):
            badges = [badge(type_text(value), '#2F6FED')]
            shape = shape_text(value)
            if shape:
                label = f'shape {shape}' if hasattr(value, 'shape') else shape
                badges.append(badge(label, '#0F766E'))
            dtype = dtype_text(value)
            if dtype:
                badges.append(badge(dtype, '#7C3AED'))
            return ''.join(badges)

        def accent_color(value):
            if isinstance(value, dict):
                return '#7C3AED'
            if isinstance(value, np.ndarray):
                return '#0F766E'
            if isinstance(value, trimesh.parent.Geometry3D):
                return '#2F6FED'
            return '#B45309'

        def summary_text(value):
            if isinstance(value, dict):
                return f'{len(value)} keys'
            if isinstance(value, np.ndarray):
                return f'ndim={value.ndim}, size={value.size}'
            if isinstance(value, (list, tuple, set)):
                return f'len={len(value)}'
            if isinstance(value, trimesh.parent.Geometry3D):
                parts = []
                if hasattr(value, 'vertices'):
                    parts.append(f'vertices {value.vertices.shape}')
                if hasattr(value, 'faces'):
                    parts.append(f'faces {value.faces.shape}')
                return ', '.join(parts)
            return repr_text(value, 160)

        def structure_rows(d: dict, depth=0, prefix='', budget=None, preserve_roots=False):
            if budget is None:
                budget = [256]
            rows = []
            for i, (k, v) in enumerate(d.items(), 1):
                if (budget[0] <= 0 and not (preserve_roots and depth == 0)) or depth >= 8:
                    rows.append('<tr><td colspan="6"><span class="muted">Preview limited.</span></td></tr>')
                    break
                budget[0] -= 1
                row_id = f'{prefix}.{i}' if prefix else str(i)
                indent = '&nbsp;' * (depth * 4)
                branch = '|- ' if depth else ''
                key = f'<span class="key">{indent}{branch}{esc(k)}</span>'
                row_bg = colors['table_row_nested'] if depth else colors['table_row']
                rows.append(
                    f'<tr bgcolor="{row_bg}">'
                    f'<td>{esc(row_id)}</td>'
                    f'<td>{key}</td>'
                    f'<td>{esc(type_text(v))}</td>'
                    f'<td>{esc(shape_text(v))}</td>'
                    f'<td>{esc(dtype_text(v))}</td>'
                    f'<td>{esc(summary_text(v))}</td>'
                    '</tr>'
                )
                if isinstance(v, dict):
                    rows.extend(structure_rows(v, depth + 1, row_id, budget, preserve_roots))
            return rows

        def structure_table(d: dict, preserve_roots=False):
            rows = structure_rows(d, preserve_roots=preserve_roots)
            if len(rows) == 0:
                rows = [f'<tr bgcolor="{colors["table_row"]}"><td colspan="6"><span class="muted">empty dict</span></td></tr>']
            return (
                f'<table cellspacing="1" cellpadding="6" border="0" width="100%" bgcolor="{colors["border"]}">'
                f'<tr bgcolor="{colors["table_header"]}">'
                '<th align="left">#</th>'
                '<th align="left">key</th>'
                '<th align="left">type</th>'
                '<th align="left">shape / size</th>'
                '<th align="left">dtype</th>'
                '<th align="left">preview</th>'
                '</tr>'
                + ''.join(rows) +
                '</table>'
            )

        def code_block(value):
            return (
                f'<table cellspacing="0" cellpadding="8" border="0" width="100%" bgcolor="{colors["code_bg"]}">'
                '<tr><td>'
                f'<pre>{esc(value)}</pre>'
                '</td></tr></table>'
            )

        def geometry_details(value):
            rows = []
            # Reading computed normal properties here can build mesh caches just
            # to describe an object. The raw arrays already describe its size.
            for name in ('vertices', 'faces', 'colors'):
                if hasattr(value, name):
                    attr = getattr(value, name)
                    rows.append(
                        f'<tr bgcolor="{colors["table_row"]}">'
                        f'<td><span class="key">{esc(name)}</span></td>'
                        f'<td>{esc(type_text(attr))}</td>'
                        f'<td>{esc(shape_text(attr))}</td>'
                        f'<td>{esc(dtype_text(attr))}</td>'
                        '</tr>'
                    )
            text = ''
            if rows:
                text += (
                    f'<table cellspacing="1" cellpadding="6" border="0" width="100%" bgcolor="{colors["border"]}">'
                    f'<tr bgcolor="{colors["table_header"]}"><th align="left">name</th><th align="left">type</th>'
                    '<th align="left">shape / size</th><th align="left">dtype</th></tr>'
                    + ''.join(rows) +
                    '</table>'
                )
            metadata = getattr(value, 'metadata', None)
            if isinstance(metadata, dict) and len(metadata):
                text += '<h3>metadata</h3>' + structure_table(metadata)
            return text

        detail_budget = [64]

        def value_details(key, value, depth=0):
            if detail_budget[0] <= 0 or depth >= 8:
                return '<p><span class="muted">Preview limited.</span></p>'
            detail_budget[0] -= 1
            margin = min(depth * 10, 50)
            panel_bg = colors['panel'] if depth == 0 else colors['nested_panel']

            def section(content):
                return (
                    f'<table cellspacing="0" cellpadding="0" border="0" width="100%" bgcolor="{colors["border"]}" '
                    f'style="margin-left: {margin}px; margin-top: 8px; margin-bottom: 12px;">'
                    '<tr>'
                    f'<td width="5" bgcolor="{accent_color(value)}">&nbsp;</td>'
                    f'<td bgcolor="{panel_bg}" style="padding: 9px 10px;">'
                    '<div class="section-title">'
                    f'<span class="key">{esc(key)}</span>&nbsp;&nbsp;{value_badges(value)}'
                    '</div>'
                    + content +
                    '</td></tr></table>'
                )

            if isinstance(value, dict):
                content = []
                if len(value) == 0:
                    content.append('<p><span class="muted">empty dict</span></p>')
                else:
                    for kk, vv in value.items():
                        content.append(value_details(kk, vv, depth + 1))
                        if detail_budget[0] <= 0 or depth + 1 >= 8:
                            break
                return section(''.join(content))

            if isinstance(value, np.ndarray):
                return section(code_block(repr_text(value)))

            if isinstance(value, trimesh.parent.Geometry3D):
                return section(geometry_details(value))

            return section(code_block(repr_text(value)))

        def html_page(body):
            return (
                '<!DOCTYPE html><html><head><meta charset="utf-8">'
                '<style>'
                f'body {{ color: {colors["text"]}; font-family: "Segoe UI", "Microsoft YaHei UI", Arial, sans-serif; '
                'font-size: 10pt; line-height: 1.38; }'
                'h2 { font-size: 14pt; font-weight: 700; margin: 6px 0 10px 0; }'
                'h3 { font-size: 10.5pt; font-weight: 700; margin: 12px 0 6px 0; }'
                'table { margin: 6px 0 14px 0; }'
                'th, td { padding: 4px 6px; vertical-align: top; }'
                'pre { font-family: Consolas, "Cascadia Mono", "Microsoft YaHei UI", monospace; '
                f'font-size: 9.5pt; font-weight: 400; white-space: pre-wrap; margin: 0; color: {colors["code_text"]}; }}'
                '.section-title { font-size: 11pt; font-weight: 700; margin-bottom: 6px; }'
                '.key { font-family: Consolas, "Cascadia Mono", "Microsoft YaHei UI", monospace; font-weight: 600; }'
                f'.muted {{ color: {colors["muted"]}; font-size: 9pt; font-weight: 400; }}'
                '</style></head><body>'
                + body +
                '</body></html>'
            )

        try:
            body = ['<h2>FILE CONTENT</h2>']
            if isinstance(obj, dict):
                body.append(f'<p><span class="muted">{len(obj)} top-level keys</span></p>')
                pages = max(1, (len(obj) + CONTENT_INFO_PAGE_SIZE - 1) // CONTENT_INFO_PAGE_SIZE)
                page = min(max(0, page), pages - 1)
                start = page * CONTENT_INFO_PAGE_SIZE
                entries = dict(islice(obj.items(), start, start + CONTENT_INFO_PAGE_SIZE))
                navigation = ''
                if pages > 1:
                    links = []
                    if page > 0:
                        links.append(f'<a href="b3d-detail:{page - 1}">Previous</a>')
                    links.append(f'Page {page + 1} / {pages}')
                    if page + 1 < pages:
                        links.append(f'<a href="b3d-detail:{page + 1}">Next</a>')
                    navigation = '<p>' + ' &nbsp; | &nbsp; '.join(links) + '</p>'
                    body.append(navigation)
                body.append(structure_table(entries, preserve_roots=True))
                body.append('<h2>DETAILS</h2>')
                for k, v in entries.items():
                    detail_budget[0] = 64
                    body.append(value_details(k, v))
                body.append(navigation)
            elif isinstance(obj, trimesh.parent.Geometry3D):
                body.append(f'<h3>{esc(obj.__class__.__name__)}</h3>')
                body.append(geometry_details(obj))
            else:
                body.append(f'<h3>{esc(obj.__class__.__name__)}</h3>')
                body.append(code_block(repr_text(obj)))
            return html_page(''.join(body))
        except:
            return html_page('<h2>FILE CONTENT</h2>' + code_block('ERROR'))


    def cellClickedCallback(self, row, col, prow=None, pcol=None):
        if row < 0 or self.ui.tableWidget.isRowHidden(row):
            return
        try:
            fullpath = self.ui.tableWidget.item(row, 0).fullpath
        except:
            return
        isRemote = self.ui.tableWidget.item(row, 0).isRemote
        if isRemote:
            self._downloadRemoteFile(self.ui.tableWidget.item(row, 0))

        else:
            self.loadObj(fullpath)

    def _downloadRemoteFile(self, item, merge=False):
        # Bind the request before queuing it; selection and row order can change
        # while the worker is downloading a different file.
        index = self.ui.tableWidget.indexFromItem(item)
        if not index.isValid():
            return
        download_id = uuid4().hex
        self.fileDownloadDelegate.registerDownload(download_id, index)
        self.sftpSignal.emit('downloadFile', {
            'filename': item.text(), 'remote_path': item.fullpath,
            'download_id': download_id, 'merge': merge,
        })

    def sftpDownloadCancel(self, ):
        self.sftpDownloadCancelSignal.emit()


    def setWorkspaceObj(self, obj):
        if not isinstance(obj, dict):
            raise RuntimeError('setWorkspaceObj(obj): obj must be a dict')
        self._workspace_obj = obj
        maxBatch = max((v.shape[0] for _, v in iter_object_entries(
            obj, is_leaf_dict=self._isCameraDictionary) if self.isSliceable(v)), default=0)
        self.ui.spinBox.setDisabled(maxBatch == 0)
        self.ui.spinBox.setMaximum(maxBatch - 1)
        self.workspaceUpdatedSignal.emit(obj)

    def isSliceable(self, obj):
        return hasattr(obj, 'shape') and len(obj.shape) > 2

    def slicefromBatch(self, batch):
        try:
            if self._workspace_obj is None:
                return
            if not isinstance(self._workspace_obj, dict):
                raise RuntimeError('slicefromBatch(batch): _workspace_obj must be a dict')
            if batch < 0:
                sliced = self._workspace_obj
            else:
                def slice_object(path, value):
                    if self.isSliceable(value) and value.shape[0] > 0:
                        index = min(batch, value.shape[0] - 1)
                        return value[index:index + 1]
                    return value
                sliced = map_object_tree(
                    self._workspace_obj, slice_object, is_leaf=self._isCameraDictionary)
            self.loadObj(sliced, setWorkspace=False)
        except Exception as exc:
            traceback.print_exc()
            self.popMessage('slice error occurred', str(exc), 'error')

    def resetSliceFunc(self, ):
        self.ui.spinBox.valueChanged.disconnect(self.slicefromBatch)
        self.ui.spinBox.setValue(-1)
        self.ui.spinBox.setDisabled(True)
        self.ui.spinBox.setMaximum(-1)
        self.ui.spinBox.setMinimum(-1)
        self.ui.spinBox.valueChanged.connect(self.slicefromBatch)


    def addObj(self, data:dict[str, Optional[trimesh.parent.Geometry3D|np.ndarray|dict]]|list[str]|tuple[str]|str):
        '''
        Add object to current scene

        Args:
            data (dict|list|tuple|str): dictionary of objects to add or path(s). If data is a dict, it should be in the format of {key: value}, where
                - key (str): object name
                - value (trimesh.parent.Geometry3D, np.ndarray, dict, None): object data
                if value is None, the object named <key> will be removed from the scene
        Example:
        ```
            data = {
                'pointcloud_#FF0000DD_&10': np.random.rand(100, 1000, 3),
                'lines_#00FF00': np.random.rand(100, 3),
                'box_#0000FF': np.random.rand(100, 8, 3),
                'axis': np.eye(4),
                'mesh': trimesh.load('path/to/mesh.obj'),
                'mesh_2': {'vertex': np.random.rand(100, 3), 'face': np.random.randint(0, 100, (200, 3))},
            }
            b3d.addObj(data)
        ```
        or
        ```
            b3d.addObj('path/to/mesh.obj')
        ```
        '''
        self.mergeObj(data)

    def add(self, data:dict[str, Optional[trimesh.parent.Geometry3D|np.ndarray|dict]]|list[str]|tuple[str]|str):
        '''
        This is an alias of addObj()
        Add object to current scene
        '''
        self.addObj(data)


    def updateObj(self, data:dict[str, Optional[trimesh.parent.Geometry3D|np.ndarray|dict]]|list[str]|tuple[str]|str):
        '''
        Reset objects in current scene
        Args:
            data: same as addObj()
        '''
        self.loadObj(data)


    def rmObj(self, key:str|list[str]):
        '''
        Remove object named <key> from current scene
        Args:
            key (str or list of str): object name(s) to remove
        '''
        if isinstance(key, str):
            key = [key, ]

        obj = self.getWorkspaceObj()
        for k in key:
            if k in obj.keys():
                obj[k] = None

        self._loadObjUpdate(obj, keys=key)

    def rm(self, key:str|list[str]):
        '''
        This is an alias of rmObj()
        '''
        self.rmObj(key=key)

    def getWorkspaceObj(self) -> dict:
        '''
        Get a copy of the current workspace object dictionary
        Returns:
            workspace_obj (dict): A copy of the current workspace object dictionary
        '''
        return copy.copy(self._workspace_obj)


    def clear(self, ):
        self.ui.openGLWidget.reset()
        self.resetObjPropsTable()
        self.clearObjPropsTable()
        self.resetSliceFunc()
        self._workspace_obj = {}
        self._detailObj = None
        self._detailPage = 0
        self._detailDirty = False
        self.ui.label_info.setText('')
        self.colormanager.reset()

    @staticmethod
    def _unproject_pixel_to_camera(u, v, depth, cam_intr):
        """Unproject one image-space coordinate into OpenGL camera coordinates."""
        fx = float(cam_intr[0, 0])
        fy = float(cam_intr[1, 1])
        cx = float(cam_intr[0, 2])
        cy = float(cam_intr[1, 2])

        x = (float(u) - cx) * depth / fx
        y = -(float(v) - cy) * depth / fy
        z = -float(depth)
        return np.array([x, y, z], dtype=np.float32)


    @staticmethod
    def _build_textured_background_quad(image_rgb, cam_intr, bg_depth):
        """Build a textured quad whose projection exactly covers the input image."""
        height, width = image_rgb.shape[:2]
        vertices = np.stack(
            [
                App._unproject_pixel_to_camera(0, 0, bg_depth, cam_intr),
                App._unproject_pixel_to_camera(width, 0, bg_depth, cam_intr),
                App._unproject_pixel_to_camera(width, height, bg_depth, cam_intr),
                App._unproject_pixel_to_camera(0, height, bg_depth, cam_intr),
            ],
            axis=0,
        )

        faces = np.array([[0, 2, 1], [0, 3, 2]], dtype=np.int64)
        uv = np.array([[0.0, 1.0], [1.0, 1.0], [1.0, 0.0], [0.0, 0.0]], dtype=np.float32)

        texture_image = Image.fromarray(np.ascontiguousarray(image_rgb), )#mode="RGB"
        material = trimesh.visual.material.SimpleMaterial(image=texture_image)
        visual = trimesh.visual.texture.TextureVisuals(uv=uv, material=material)
        quad_mesh = trimesh.Trimesh(vertices=vertices, faces=faces, visual=visual, process=False)
        quad_mesh.metadata['b3d_texture_filter'] = 'nearest'
        return quad_mesh

    @staticmethod
    def _resolve_camera_model_size(intrinsic, resolution=None, image=None):
        if resolution is not None:
            res = App._normalizeCalibrationMatrix(resolution, 'resolution')
            width = int(np.round(res[1]))
            height = int(np.round(res[0]))
        elif image is not None and hasattr(image, 'shape') and len(image.shape) >= 2:
            height, width = image.shape[:2]
            width = int(width)
            height = int(height)
        else:
            intr_mat = App._normalizeCalibrationMatrix(intrinsic, 'intrinsic')
            width = int(np.round(float(intr_mat[0, 2]) * 2.0))
            height = int(np.round(float(intr_mat[1, 2]) * 2.0))

        return max(width, 1), max(height, 1)

    @staticmethod
    def _cameraExtrinsicToWorldTransform(extrinsic=None):
        """Convert a world-to-camera extrinsic matrix to a scene object transform."""
        if extrinsic is None:
            return np.eye(4, dtype=np.float32)
        extr = App._normalizeCalibrationMatrix(extrinsic, 'extrinsic')
        return np.linalg.inv(extr).astype(np.float32)

    @staticmethod
    def _normalizeColor4(color):
        if isinstance(color, QColor):
            return np.array([color.redF(), color.greenF(), color.blueF(), color.alphaF()], dtype=np.float32)

        color = np.asarray(color, dtype=np.float32).flatten()
        if color.size < 3:
            raise ValueError('Color must contain at least 3 channels')
        if color.size == 3:
            color = np.concatenate([color, np.array([1.0], dtype=np.float32)])
        color = color[:4]
        if np.max(color) > 1.0:
            color = color / 255.0
        return np.clip(color, 0.0, 1.0).astype(np.float32)

    @staticmethod
    def _build_camera_model(intrinsic, resolution=None, image=None, extrinsic=None, bg_depth=2.0, color=None):
        intr_mat = App._normalizeCalibrationMatrix(intrinsic, 'intrinsic')
        width, height = App._resolve_camera_model_size(intr_mat, resolution=resolution, image=image)
        transform = App._cameraExtrinsicToWorldTransform(extrinsic)
        if color is None:
            color = themeColor()

        return CameraFrustum(
            intrinsic=intr_mat,
            width=width,
            height=height,
            depth=bg_depth,
            color=App._normalizeColor4(color),
            size=3,
            transform=transform)

    def _addCameraModelObject(self, name, intrinsic, resolution=None, image=None, extrinsic=None, bg_depth=2.0, path=None):
        camera_model = App._build_camera_model(
            intrinsic=intrinsic,
            resolution=resolution,
            image=image,
            extrinsic=extrinsic,
            bg_depth=bg_depth,
            color=themeColor())
        model_key = str(name) if path is None else object_key(path)
        self.ui.openGLWidget.updateObject(ID=model_key, obj=camera_model)
        self.add2ObjPropsTable(camera_model, model_key, camera_model.mainColors, adjustable=True, path=path)


    @staticmethod
    def _matchCameraCalibrationKey(key: str) -> str | None:
        norm_key = str(key).strip().lower().replace('-', '_').replace(' ', '_')
        if 'intrinsic' in norm_key:
            return 'intrinsic'
        if 'extrinsic' in norm_key:
            return 'extrinsic'
        if 'resolution' in norm_key:
            return 'resolution'
        if 'depth' in norm_key:
            return 'depth'
        return None

    @staticmethod
    def _normalizeCalibrationMatrix(value, mode: str) -> np.ndarray:
        arr = np.asarray(value)

        if mode not in ('intrinsic', 'extrinsic', 'resolution'):
            raise ValueError(f'Unknown camera calibration mode: {mode}')

        if mode == 'resolution':
            if arr.shape != (2,):
                raise ValueError(f'camera_resolution must be shape (2,), got {arr.shape}')
            res = arr.astype(np.float64)

            if not np.isfinite(res).all():
                raise ValueError('camera_resolution contains non-finite values')
            if np.any(res <= 0):
                raise ValueError(f'camera_resolution must be positive, got {res.tolist()}')
            return res

        expected = (3, 3) if mode == 'intrinsic' else (4, 4)
        if arr.shape != expected:
            raise ValueError(f'{mode} matrix must be shape {expected}, got {arr.shape}')

        mat = arr.astype(np.float64)
        if not np.isfinite(mat).all():
            raise ValueError(f'{mode} matrix contains non-finite values')

        if mode == 'intrinsic':
            if not np.isclose(mat[2, 2], 1.0, atol=1e-6):
                raise ValueError('intrinsic matrix K[2,2] must be 1.0')
            zero_entries = [mat[0, 1], mat[1, 0], mat[2, 0], mat[2, 1]]
            if not np.allclose(zero_entries, 0.0, atol=1e-8):
                raise ValueError('intrinsic matrix must be [[fx, 0, cx], [0, fy, cy], [0, 0, 1]]')
            if mat[0, 0] <= 0 or mat[1, 1] <= 0:
                raise ValueError('intrinsic matrix fx and fy must be positive')
        else:
            if not np.allclose(mat[3], np.array([0.0, 0.0, 0.0, 1.0]), atol=1e-6):
                raise ValueError('extrinsic matrix last row must be [0, 0, 0, 1]')

            rot = mat[:3, :3]
            if not np.allclose(rot.T @ rot, np.eye(3), atol=1e-4):
                raise ValueError('extrinsic rotation must be orthonormal')
            det = float(np.linalg.det(rot))
            if not np.isclose(det, 1.0, atol=1e-4):
                raise ValueError(f'extrinsic rotation determinant must be 1.0, got {det:.6g}')

        return mat

    def _normalizeCameraCalibrationEntry(self, name: str, entry: dict) -> dict | None:
        intrinsic = None
        extrinsic = None
        resolution = None
        image = None
        bg_depth = 2.0

        for sub_key, sub_val in entry.items():
            calib_mode = self._matchCameraCalibrationKey(sub_key)
            if calib_mode == 'intrinsic':
                intrinsic = sub_val
            elif calib_mode == 'extrinsic':
                extrinsic = sub_val
            elif calib_mode == 'resolution':
                resolution = sub_val
            elif str(sub_key).lower() == 'image':
                image = sub_val
            elif calib_mode == 'depth':
                if isinstance(sub_val, (int, float)):
                    bg_depth = float(sub_val)
                else:
                    self.popMessage(f'Invalid camera calibration entry for {name} -> {sub_key}', 'bg_depth must be a single number representing the depth of the background quad, default to 2.0', 'warning')

        if intrinsic is None:
            self.popMessage(f'Camera parameter missing in {name}', 'Camera intrinsic is required. Camera skipped.', 'warning')
            return None

        try:
            intrinsic = self._normalizeCalibrationMatrix(intrinsic, 'intrinsic')
            if extrinsic is not None:
                extrinsic = self._normalizeCalibrationMatrix(extrinsic, 'extrinsic')
            if resolution is not None:
                resolution = self._normalizeCalibrationMatrix(resolution, 'resolution')
            else:
                if image is not None and hasattr(image, 'shape') and len(image.shape) >= 2:
                    resolution = np.asarray(image.shape[:2], dtype=np.float64)
                else:
                    width, height = self._resolve_camera_model_size(intrinsic)
                    resolution = np.asarray([height, width], dtype=np.float64)
                resolution = self._normalizeCalibrationMatrix(resolution, 'resolution')
        except (TypeError, ValueError) as exc:
            self.popMessage(f'Invalid camera calibration in {name}', f'{exc}. Camera skipped.', 'warning')
            return None

        config = {'intrinsic': intrinsic, 'extrinsic': extrinsic, 'resolution': resolution}

        return {
            'intrinsic': intrinsic,
            'extrinsic': extrinsic,
            'resolution': resolution,
            'image': image,
            'bg_depth': bg_depth,
            'config': config,
        }

    def _loadCameraCalibrationObject(self, name: str, entry: dict, path=None):
        camera_entry = self._normalizeCameraCalibrationEntry(name, entry)
        if camera_entry is None:
            return

        intrinsic = camera_entry['intrinsic']
        extrinsic = camera_entry['extrinsic']
        resolution = camera_entry['resolution']
        image = camera_entry['image']
        bg_depth = camera_entry['bg_depth']

        camera_key = name if path is None else object_key(path)
        self.ui.openGLWidget.addCameraConfig(camera_key, camera_entry['config'])
        self._addCameraModelObject(
            name,
            intrinsic=intrinsic,
            resolution=resolution,
            image=image,
            extrinsic=extrinsic,
            bg_depth=bg_depth / 10.0, path=path)

        if image is not None:
            quad_mesh = App._build_textured_background_quad(image, intrinsic, bg_depth=bg_depth)
            quad_mesh.apply_transform(self._cameraExtrinsicToWorldTransform(extrinsic))
            _v, _k, _c, _isadj = dataParser.parseTrimesh(f'{name}_bg', quad_mesh, cm=self.colormanager)
            if _v:
                bg_path = (f'{name}_bg',) if path is None else path[:-1] + (f'{path[-1]}_bg',)
                bg_key = object_key(bg_path)
                self.ui.openGLWidget.updateObject(ID=bg_key, obj=_v)
                self.add2ObjPropsTable(_v, bg_key, _v.mainColors, _isadj, path=bg_path, source_path=path)

    def _applyCameraCalibrationEntry(self, mode: str, value, isAnimated=True):
        glw = self.ui.openGLWidget
        camera = glw.camera

        if mode == 'resolution':
            res = self._normalizeCalibrationMatrix(value, 'resolution')
            width = int(np.round(res[1]))
            height = int(np.round(res[0]))
            if width <= 0 or height <= 0:
                raise ValueError(f'camera_resolution must map to positive integers, got {res.tolist()} -> {width}x{height}')
            glw.setCameraOutputResolution(width, height)
            glw.setCameraMaskEnabled(True)
            glw._updateCameraIntrinsicPixelOffset()
            camera.updateIntr(glw._rawWindowH, glw._rawWindowW)
            camera.updateProjTransform(isAnimated=False, isEmit=False)
            glw.update()
            return

        if mode == 'intrinsic':
            intr = self._normalizeCalibrationMatrix(value, 'intrinsic')
            if camera.projection_mode != camera.projectionMode.perspective:
                camera.setProjectionMode(camera.projectionMode.perspective)
            camera.setIntrinsicMatrix(intr, isAnimated=isAnimated, isEmit=False)
            glw._updateCameraIntrinsicPixelOffset()
            camera.updateIntr(glw._rawWindowH, glw._rawWindowW)
            camera.updateProjTransform(isAnimated=False, isEmit=False)
            glw.update()
            return

        extr = self._normalizeCalibrationMatrix(value, 'extrinsic')
        if camera.projection_mode != camera.projectionMode.perspective:
            camera.setProjectionMode(camera.projectionMode.perspective)

        # glw.setCameraControl(0)
        camera.setCameraTransform(extr, isAnimated=isAnimated, isEmit=False)
        glw._updateCameraIntrinsicPixelOffset()
        camera.updateIntr(glw._rawWindowH, glw._rawWindowW)
        camera.updateProjTransform(isAnimated=False, isEmit=False)
        glw.update()

    def _onCameraSelectedFromWidget(self, config: dict):
        try:
            if 'resolution' in config and config['resolution'] is not None:
                self._applyCameraCalibrationEntry('resolution', config['resolution'], isAnimated=True)
            elif 'intrinsic' in config and config['intrinsic'] is not None:
                width, height = self._resolve_camera_model_size(config['intrinsic'])
                self._applyCameraCalibrationEntry('resolution', np.asarray([height, width], dtype=np.float64), isAnimated=True)
            if 'intrinsic' in config and config['intrinsic'] is not None:
                self._applyCameraCalibrationEntry('intrinsic', config['intrinsic'], isAnimated=True)
            if 'extrinsic' in config and config['extrinsic'] is not None:
                self._applyCameraCalibrationEntry('extrinsic', config['extrinsic'], isAnimated=True)
            else:
                self._applyCameraCalibrationEntry('extrinsic', np.eye(4), isAnimated=True)
        except (TypeError, ValueError) as exc:
            self.popMessage('Invalid camera calibration', str(exc), 'warning')


    @staticmethod
    def _isCameraDictionary(name, value):
        # A group whose name contains "camera" remains a normal group.
        return (isinstance(value, dict) and 'camera' in name.lower()
                and any(App._matchCameraCalibrationKey(key) == 'intrinsic' for key in value))

    def _loadObjectTree(self, obj, keys=None):
        if not isinstance(obj, dict):
            raise ValueError(f'Unsupported object type: {type(obj)}')
        selected = obj if keys is None else {k: v for k, v in obj.items() if k in keys}
        for path, value in iter_object_entries(selected, is_leaf_dict=self._isCameraDictionary):
            name = str(path[-1])
            object_id = object_key(path)
            try:
                if is_mesh_dict(value):
                    parsed, _, colors, adjustable = dataParser.parseDict(name, value)
                elif self._isCameraDictionary(name, value):
                    self._loadCameraCalibrationObject(name, value, path=path)
                    continue
                elif isinstance(value, trimesh.parent.Geometry3D):
                    parsed, _, colors, adjustable = dataParser.parseTrimesh(name, value, cm=self.colormanager)
                elif hasattr(value, 'shape'):
                    parsed, _, colors, adjustable = dataParser.parseArray(
                        name, value, cm=self.colormanager,
                        arrow=self.ui.checkBox_arrow.isChecked(),
                        **self._getArrowParseSettings(),
                    )
                else:
                    # Metadata, empty groups, and unsupported values are harmless.
                    continue
                if parsed is not None:
                    self.ui.openGLWidget.updateObject(ID=object_id, obj=parsed)
                    self.add2ObjPropsTable(parsed, object_id, colors, adjustable, path=path)
            except Exception as exc:
                traceback.print_exc()
                self.popMessage(f'object load error: {object_id}', str(exc), 'warning')

    def loadObj(self, data:str|dict|list[str]|tuple[str], extName='', setWorkspace=True, **kwargs):
        self.resetObjPropsTable()
        self.colormanager.reset()
        self.ui.openGLWidget.reset()
        try:
            obj = dataParser.loadFromAny(data, extName)
            if setWorkspace:
                self.resetSliceFunc()
                self.setWorkspaceObj(obj)
            self._loadObjectTree(obj)
            self._setContentInfo(obj)
        except Exception as exc:
            traceback.print_exc()
            self.popMessage('file load error', str(exc), 'error')
        finally:
            self.clearObjPropsTable()
            self.changeObjectProps()

    def mergeObj(self, data:str|dict|list[str]|tuple[str], extName='', setWorkspace=True, path=''):
        '''
        Merge objects from file or dict to current scene
        Args:
            data (str or dict): file path or dictionary of objects to merge
        '''
        rnnewobj = {}

        if isinstance(data, str):
            data = [data, ]

        if isinstance(data, (list, tuple)):
            for localfile in data:
                newobj = dataParser.loadFromAny(localfile, extName)
                baseName = os.path.basename(localfile)
                fileName, ext = os.path.splitext(baseName)
                for k, v in newobj.items():
                    rnnewobj[f'{fileName}.{k}'] = v

        elif isinstance(data, io.BytesIO):
            newobj = dataParser.loadFromAny(data, extName)
            baseName = os.path.basename(path)
            fileName, ext = os.path.splitext(baseName)
            if len(fileName):
                for k, v in newobj.items():
                    rnnewobj[f'{fileName}.{k}'] = v
            else:
                rnnewobj = newobj

        elif isinstance(data, dict):
            rnnewobj = data
        else:
            self.popMessage('Error', 'mergeObj(data): data must be a str, list of str or dict', 'error')
            return

        obj = self.getWorkspaceObj()
        obj.update(rnnewobj)
        self._loadObjUpdate(obj, keys=list(rnnewobj.keys()))

    # Deprecated: keep this entry point consistent with the recursive loader.
    def _loadObj_Thread(self, fullpath, extName='', setWorkspace=True):
        self.loadObj(fullpath, extName=extName, setWorkspace=setWorkspace)

    def _loadObjUpdate(self, fullpath:str|dict|list[str]|tuple[str], keys:list, extName='', setWorkspace=True):
        self.resetObjPropsTable(keys=keys)
        try:
            obj = dataParser.loadFromAny(fullpath, extName)
            # Replacing/removing a group also removes all of its old descendants.
            self._loadObjectTree(obj, keys=keys)
            obj = {k: v for k, v in obj.items() if v is not None or (keys is not None and k not in keys)}
            self._setContentInfo(obj)
            if setWorkspace:
                self.resetSliceFunc()
                self.setWorkspaceObj(obj)
        except Exception as exc:
            traceback.print_exc()
            self.popMessage('file load error', str(exc), 'error')
        finally:
            self.clearObjPropsTable()
            self.changeObjectProps()

    def _mergeFiletoScene(self,):

        if self.tableCurrentHoverItem is not None:
            fullpath = self.tableCurrentHoverItem.fullpath
            isRemote = self.tableCurrentHoverItem.isRemote
            if isRemote:
                self._downloadRemoteFile(self.tableCurrentHoverItem, merge=True)

            else:
                self.mergeObj(fullpath)

    def setObjTransform(self, ID, transform:np.ndarray=None):
        """
        Set the transformation matrix for an object in the OpenGL widget.

        Parameters:
        - ID: The identifier for the object.
        - transform: A 4x4 transformation matrix.
        """

        if isinstance(ID, tuple):
            ID = object_key(ID)
        elif ID in self._workspace_obj:
            ID = object_key((ID,))
        self.ui.openGLWidget.setObjTransform(ID, transform)
        self.ui.openGLWidget.update()


    def backendExeGLCallback(self, func, kwargs):
        getattr(self.ui.openGLWidget, func)(**kwargs)

    @Slot(str, dict)
    def backendExeUICallback(self, func, kwargs):
        if not getattr(self, '_closePending', False):
            getattr(self, func)(**kwargs)


    def openScript(self, fullpath=None):
        if fullpath:
            currentScriptPath = fullpath
        else:
            currentScriptPath = QFileDialog.getOpenFileName(self,
                                                            "Select Script",
                                                            os.path.dirname(self.currentScriptPath) if os.path.isfile(self.currentScriptPath) else os.path.join(DEFAULT_WORKSPACE, 'example'),
                                                            '*.py'
                                                            )[0]

        # print(self.currentScriptPath)

        if len(currentScriptPath) and os.path.isfile(currentScriptPath):
            self.ui.pushButton_runscript.setEnabled(True)
            self.currentScriptPath = currentScriptPath
            self.ui.pushButton_runscript.setText('Run [ ' + os.path.basename(self.currentScriptPath) + ' ]')

    def runScript(self, ):

        if not hasattr(self, 'sysModules'):
            # This should only be done once
            self.sysModules = set(sys.modules.keys())

        self.resetScriptNamespace()
        os.chdir(DEFAULT_WORKSPACE)
        gc.collect()
        # print(f'Current working directory: {os.getcwd()}')

        if self.lastScriptPaths in sys.path:
            print(f'Remove last script path: {self.lastScriptPaths}')
            sys.path.remove(self.lastScriptPaths)

        if os.path.isfile(self.currentScriptPath):

            fname = os.path.basename(self.currentScriptPath)
            scriptFolder = os.path.dirname(self.currentScriptPath)
            os.chdir(scriptFolder)
            sys.path.append(scriptFolder)
            self.lastScriptPaths = scriptFolder

            print(f'Current working directory: {os.getcwd()}')

            with open(self.currentScriptPath, encoding='utf-8') as f:

                code = f.read()
                # code = code.replace('import Batch3D', '') # Deprecated

            try:

                code = compile(code, fname, 'exec')
                # exec(code, self._globals)

                for scriptmodule in self.scriptModules:
                    if scriptmodule in sys.modules.keys():
                        if hasattr(sys.modules[scriptmodule], '__file__'):
                            modulePath = sys.modules[scriptmodule].__file__
                            if isinstance(modulePath, str):
                                if (DEFAULT_WORKSPACE in modulePath) or ('site-packages' in modulePath):
                                    print(f"Pass for sys module: {scriptmodule} from {modulePath}")
                                    ...
                                else:
                                    # print(f"Try to delete script module: {scriptmodule} from {modulePath}")
                                    del sys.modules[scriptmodule]
                                    # if os.path.exists(modulePath):
                                    #     importlib.reload(sys.modules[scriptmodule])
                                    # else:
                                    #     ...
                                    #     print(f"Try to reload Module {scriptmodule} from {modulePath} but it does not exist.")
                        else:
                            ...
                            # print(f"Try to sys module: {scriptmodule} but it does not have a file path: {sys.modules[scriptmodule]}")

                print(f" --- Executing script: {fname} .... --- ")
                exec(code, self.script_namespace)

                print(f" --- Executing script: {fname} done --- ")

                self.scriptModules = set(sys.modules.keys()) - self.sysModules


                for item_name, item_instance in self.script_namespace.items():
                    if isinstance(item_instance, QWidget) and item_instance.isWindow():
                        self.backdropController.style_window(item_instance, style=self.tgtMicaStyle)

            except Exception as e:
                exc_type, exc_value, exc_tb = sys.exc_info()

                error_details_list = traceback.format_exception(exc_type, exc_value, exc_tb)
                error_details_str = "".join(error_details_list)

                print(f" --- Error executing script: {fname} --- ")
                print(error_details_str)
                print(f" --- End of script error for: {fname} --- ")

                self.popMessage(f'Script <{fname}> exec error', str(exc_value), 'error')

                os.chdir(DEFAULT_WORKSPACE)



    def getFilePathFromList(self, row:int):

        item = self.ui.tableWidget.item(row, 0)

        if hasattr(item, 'fullpath') and hasattr(item, 'isRemote'):
            fullpath = item.fullpath
            isRemote = item.isRemote
        else:
            fullpath = None
            isRemote = False

        return fullpath, isRemote

    def getListLength(self, ):
        return self.ui.tableWidget.rowCount()


    def popMessage(self, title:str='', message:str='', mtype='msg', followMouse=False, duration=5000):

        map = {
            'error': InfoBarIcon.ERROR,
            'warning': InfoBarIcon.WARNING,
            'complete': InfoBarIcon.SUCCESS,
            'msg': InfoBarIcon.INFORMATION,
            'success': InfoBarIcon.SUCCESS
        }

        # Flyout.create(
        #     icon=map.get(mtype, InfoBarIcon.ERROR),
        #     title=title,
        #     content=message,
        #     target=QCursor.pos() if followMouse else self.statusbar,
        #     parent=self,
        #     isClosable=True
        # )
        w = InfoBar(
            icon=map.get(mtype, InfoBarIcon.ERROR),
            title=title,
            content=message,
            orient=Qt.Vertical,    # vertical layout
            isClosable=True,
            position=InfoBarPosition.BOTTOM,
            duration=duration,
            parent=self
        )
        w.setCustomBackgroundColor('#F0F0F0', '#202020')
        w.show()

    def closeEvent(self, event: QCloseEvent) -> None:
        if not getattr(self, '_closePending', False):
            self._closePending = True
            self.saveSettings()
            self.backendSFTP.requestStop()
            self.backendSFTPThread.requestInterruption()
            self.sftpShutdownSignal.emit()
            if hasattr(self, 'backendCheckVersionThread'):
                self.backendCheckVersionThread.quit()
            self.setEnabled(False)

        threads = [self.backendSFTPThread]
        if hasattr(self, 'backendCheckVersionThread'):
            threads.append(self.backendCheckVersionThread)
        if any(thread.isRunning() for thread in threads):
            # Keep the GUI alive while bounded network work exits normally.
            event.ignore()
            QTimer.singleShot(50, self.close)
            return

        self.resetScriptNamespace()
        self.fileDetailUI.close()
        self.remoteUI.close()

        self.console.restore()

        return super().closeEvent(event)

    def openRemoteUI(self, ):
        self.remoteUI.show()
        self.scheduleBackdropPresentationSync()

    def openDetailUI(self, ):

        if self.fileDetailUI.isVisible():
            self.fileDetailUI.close()
        else:
            self._refreshContentInfo()
            self.fileDetailUI.show()
            self.scheduleBackdropPresentationSync()

    def setDownloadProgress(self, dbytes:int, totalbytes:int, isBytes=True, download_id=None):
        self.fileDownloadDelegate.setProgress(download_id, dbytes, totalbytes)

    def setDownloadProgressHidden(self, hidden:bool, download_id=None):
        self.fileDownloadDelegate.setProgressHidden(download_id, hidden)

    def resizeEvent(self, event: QCloseEvent) -> None:
        self._layoutToolPanel()
        if hasattr(self, 'dragWidget1'):
            half = self.width() // 2
            self.dragWidget1.setGeometry(15, 15, half - 22, self.height() - 30)
            self.dragWidget2.setGeometry(half + 7, 15, half - 22, self.height() - 30)
            self.dragWidget3.setGeometry(15, 15, self.width() - 30, self.height() - 30)
        return super().resizeEvent(event)

    def serverConnected(self, ):
        self.remoteUI.serverConnected()

    def showEvent(self, event):
        result = super().showEvent(event)
        self.scheduleBackdropPresentationSync()
        return result

    def _effectiveTheme(self):
        if getattr(self, 'tgtTheme', qconfig.theme) == Theme.AUTO:
            return Theme.DARK if isDarkTheme() else Theme.LIGHT
        return self.tgtTheme

    def applyWindowBackdrop(self, widget_or_win_id, mica=None):
        if mica is None:
            mica = self.tgtMicaStyle
        return self.backdropController.apply_window(widget_or_win_id, mica)

    def refreshWindowBackdrop(self):
        return self.syncBackdropPresentation()

    def scheduleBackdropPresentationSync(self):
        self.backdropController.schedule_sync()

    def syncBackdropPresentation(self):
        self.backdropController.set_theme(self.tgtTheme)
        self.backdropController.set_style(self.tgtMicaStyle)
        applied = self.backdropController.sync()
        self._systemBackdropActive = applied
        return applied

    def _syncBackdropPresentation(self):
        return self.syncBackdropPresentation()

    def applyMicaTheme(self, winId, mica):
        return self.backdropController.apply_window(winId, mica)

    def changeTXTTheme(self, theme):

        if theme == Theme.LIGHT:
            label_info_color = '#202020'
            tool_color = '#FEFEFE'
            shadow_color = '#808080'
        else:
            label_info_color = '#FEFEFE'
            tool_color = '#201e1c'
            shadow_color = '#101010'
        bg = self.backdropController.background_css(
            theme=theme,
            transparent=self.backdropController.active,
        )

        self.ui.label_info.setStyleSheet(
            '''
            QTextBrowser
                {{
                    background-color: {0};

                    border-radius: 6px;
                    border: 0px;
                    font-family: "Segoe UI", "Microsoft YaHei UI", "Arial";
                    font-size: 10pt;
                    font-weight: 500;

                    color: {1};
                }}
            '''.format(bg, label_info_color)
        )

        try:
            if getattr(self, '_detailObj', None) is not None:
                self._detailDirty = True
                if self.fileDetailUI.isVisible():
                    self._refreshContentInfo()
        except:
            pass

        self.ui.tool.setStyleSheet(
            '''
            QWidget#tool
            {{
            background-color:{0};
            border-radius:10px;
            }}
            '''.format(tool_color)
        )

        self.shadow.setColor(QColor(shadow_color))
        self.ui.tool.setGraphicsEffect(self.shadow)
        self.update()

    def changeTheme(self, theme):

        if theme == Theme.LIGHT:
            self.themeLIGHTAction.setChecked(True)
            self.themeDARKAction.setChecked(False)
            self.themeAUTOAction.setChecked(False)
        elif theme == Theme.DARK:
            self.themeLIGHTAction.setChecked(False)
            self.themeDARKAction.setChecked(True)
            self.themeAUTOAction.setChecked(False)
        else:
            self.themeLIGHTAction.setChecked(False)
            self.themeDARKAction.setChecked(False)
            self.themeAUTOAction.setChecked(True)

        self.tgtTheme = theme
        qconfig.theme = theme
        self.backdropController.set_theme(theme)
        self.backdropController.set_style(self.tgtMicaStyle)

        if theme == Theme.AUTO:
            theme = self._effectiveTheme()
        else:
            theme = self.tgtTheme
        setTheme(theme)
        self.syncBackdropPresentation()
        self.changeTXTTheme(theme)
        self.saveSettings()



        self.dragWidget1.setTheme(theme)
        self.dragWidget2.setTheme(theme)
        self.dragWidget3.setTheme(theme)

    def changeMicaStyle(self, micaStyle):

        for action in self.themeMicaStyleMenu.actions():
            action.setChecked(False)

        if micaStyle == DWM_SYSTEMBACKDROP_TYPE.DWMSBT_NONE:
            self.themeMicaStyleNONEAction.setChecked(True)
        elif micaStyle == DWM_SYSTEMBACKDROP_TYPE.DWMSBT_TABBEDWINDOW:
            self.themeMicaStyleTABBEDWINDOWAction.setChecked(True)
        elif micaStyle == DWM_SYSTEMBACKDROP_TYPE.DWMSBT_TRANSIENTWINDOW:
            self.themeMicaStyleTRANSIENTWINDOWAction.setChecked(True)
        elif micaStyle == DWM_SYSTEMBACKDROP_TYPE.DWMSBT_MAINWINDOW:
            self.themeMicaStyleMAINWINDOWAction.setChecked(True)

        self.tgtMicaStyle = micaStyle
        self.backdropController.set_style(micaStyle)
        self.syncBackdropPresentation()

        if not supports_backdrop_styles():
            self.themeMicaStyleMenu.setDisabled(True)

    @staticmethod
    def _parseSettingsBool(value, default:bool) -> bool:
        if isinstance(value, bool):
            return value
        if isinstance(value, str):
            value = value.strip().lower()
            if value in ('1', 'true', 'yes', 'y', 'on'):
                return True
            if value in ('0', 'false', 'no', 'n', 'off'):
                return False
            return default
        try:
            return bool(value)
        except:
            return default

    @staticmethod
    def _parsePositiveFloat(value, default:float) -> float:
        try:
            value = float(value)
        except:
            return default
        if not np.isfinite(value) or value <= 0:
            return default
        return value

    def _getArrowParseSettings(self) -> dict:
        return {
            'arrow_size_bind_line_length': self.arrowSizeBindLineLength,
            'arrow_size': self.arrowSize,
        }

    def loadSettings(self, ):

        try:
            with open(self.configPath, 'r') as f:
                settings = json.load(f)

                m = {
                    'Light':Theme.LIGHT,
                    'Dark':Theme.DARK,
                    'Auto':Theme.AUTO
                }

                if not isinstance(settings, dict):
                    settings = {}

                self.tgtTheme = m[settings.get('theme', 'Auto')]
                self.tgtMicaStyle = settings.get(
                    'mica',
                    DWM_SYSTEMBACKDROP_TYPE.DWMSBT_TABBEDWINDOW,
                )
                self.ui.checkBox_arrow.setChecked(settings.get('arrow', False))
                self.arrowSizeBindLineLength = self._parseSettingsBool(
                    settings.get('arrow_size_bind_line_length', self.arrowSizeBindLineLength),
                    self.arrowSizeBindLineLength,
                )
                self.arrowSize = self._parsePositiveFloat(
                    settings.get('arrow_size', self.arrowSize),
                    self.arrowSize,
                )
                self.ui.openGLWidget.glSettings.setSettings(settings.get('gl_settings', {}))

                self.currentScriptPath = settings.get('lastScript', '')
                if len(self.currentScriptPath) and os.path.isfile(self.currentScriptPath):
                    self.ui.pushButton_runscript.setEnabled(True)
                    self.ui.pushButton_runscript.setText('Run [ ' + os.path.basename(self.currentScriptPath) + ' ]')

                self.openFolder(settings.get('localPath', DEFAULT_WORKSPACE))

                self.checkUpdateOnStartup = settings.get('checkUpdateOnStartup', True)

        except:
            # traceback.print_exc()
            ...

    def saveSettings(self, ):

        try:
            settings = {
                'theme':self.tgtTheme.value,
                'mica': self.tgtMicaStyle,
                'lastScript':self.currentScriptPath,
                'localPath': self.currentPath,
                'arrow': self.ui.checkBox_arrow.isChecked(),
                'arrow_size_bind_line_length': self.arrowSizeBindLineLength,
                'arrow_size': self.arrowSize,
                'checkUpdateOnStartup': self.checkUpdateOnStartup,
                'gl_major_version': self.glMajorVersion,
                'gl_minor_version': self.glMinorVersion,
                'gl_settings': self.ui.openGLWidget.glSettings.getSettings()
            }

            with open(self.configPath, 'w') as f:

                json.dump(settings, f, indent=4)
        except:
            traceback.print_exc()


    def dragEnterEvent(self, event:QDropEvent):

        file = event.mimeData().urls()[0].toLocalFile()
        if os.path.isfile(file):
            folderPath = os.path.dirname(file)
            baseName = os.path.basename(file)
            fileName, ext = os.path.splitext(baseName)


            if ext.lower() in dataParser.SUPPORT_EXT:
                self.dragWidget3.hide()
                self.dragWidget1.show()
                self.dragWidget2.show()
                event.accept()

            elif ext.lower() in ('.py', '.txt'):
                self.dragWidget3.show()
                self.dragWidget1.hide()
                self.dragWidget2.hide()
                event.accept()

            else:
                self.dragWidget1.hide()
                self.dragWidget2.hide()
                self.dragWidget3.hide()

        elif os.path.isdir(file):
            event.accept()

        return super().dragEnterEvent(event)

    def dragLeaveEvent(self, event:QDropEvent):
        self.dragWidget1.leaveAnimation()
        self.dragWidget2.leaveAnimation()
        self.dragWidget3.leaveAnimation()
        self.dragWidget1.hide()
        self.dragWidget2.hide()
        self.dragWidget3.hide()
        return super().dragLeaveEvent(event)

    def dragMoveEvent(self, event:QDropEvent):
        pos = event.position().toPoint()
        if self.dragWidget1.geometry().contains(pos):
            self.dragWidget1.enterAnimation()
            self.dragWidget2.leaveAnimation()

        elif self.dragWidget2.geometry().contains(pos):
            self.dragWidget2.enterAnimation()
            self.dragWidget1.leaveAnimation()
        else:
            self.dragWidget1.leaveAnimation()
            self.dragWidget2.leaveAnimation()

        if self.dragWidget3.geometry().contains(pos):
            self.dragWidget3.enterAnimation()
        else:
            self.dragWidget3.leaveAnimation()

        return super().dragMoveEvent(event)

    def dropEvent(self, event:QDropEvent):

        self.dragWidget1.hide()
        self.dragWidget2.hide()
        self.dragWidget3.hide()

        pos = event.position().toPoint()


        files = event.mimeData().urls()
        localFiles = [file.toLocalFile() for file in files]


        if os.path.isfile(localFiles[0]):
            folderPath = os.path.dirname(localFiles[0])
            baseName = os.path.basename(localFiles[0])
            fileName, ext = os.path.splitext(baseName)
            if ext.lower() in ('.py', '.txt'):
                self.openScript(localFiles[0])
                self.runScript()
            else:
                self.openFolder(folderPath)
                for i in range(self.ui.tableWidget.rowCount()):
                    item = self.ui.tableWidget.item(i, 0)
                    if os.path.basename(item.fullpath) == baseName:
                        self.ui.tableWidget.blockSignals(True)
                        self.ui.tableWidget.setCurrentItem(item)
                        self.ui.tableWidget.blockSignals(False)
                        break

                if self.dragWidget1.geometry().contains(pos):
                    self.loadObj(localFiles[0])
                elif self.dragWidget2.geometry().contains(pos):
                    self.mergeObj(localFiles)

        else:
            self.openFolder(localFiles[0])


    def showConsole(self):
        if self.console.isHidden():
            self.console.setHidden(False)
        else:
            self.console.setHidden(True)

    def versionCheckedCallback(self, data:dict):

        self.backendCheckVersionThread.quit()
        if getattr(self, '_closePending', False):
            return

        if "error" in data:
            print(f"Check Github failed: {data['error']}")
        elif data["has_update"]:

            def openUrl():
                webbrowser.open(data['download_url'])
                w.close()

            print(f"Find new version: {data['latest_version']}")
            print(f"Download URL: {data['download_url']}")
            latestVersion = data['latest_version']
            latestUrl = data['download_url']
            w = InfoBar(
                icon=InfoBarIcon.INFORMATION,
                title='New version released on Github:',
                content=f'{latestVersion}    ',
                orient=Qt.Horizontal,    # horizontal layout
                isClosable=True,
                position=InfoBarPosition.BOTTOM,
                duration=-1,
                parent=self
            )
            w.setCustomBackgroundColor('#F0F0F0', '#202020')
            btn = PushButton('Open URL', w, FIF.SHARE)
            btn.clicked.connect(openUrl)
            w.addWidget(btn, 50)
            w.show()
        else:
            print(f"Current version is up to date, latest version: {data['latest_version']}")



def enableNvidiaGPU():
    import platform
    """Try to force discrete GPU on Windows"""
    if sys.platform == "win32":
        try:
            ctypes.CDLL("nvcuda.dll")
            print("Enable NVIDIA GPU")

        except:
            pass
        try:
            ctypes.CDLL("nvapi64.dll")
        except:
            pass




def setOpenglFormat(major, minor, profile=QSurfaceFormat.CoreProfile, samples=4):
    fmt = QSurfaceFormat()
    fmt.setAlphaBufferSize(8)
    fmt.setDepthBufferSize(24)
    fmt.setStencilBufferSize(8)
    fmt.setSamples(max(0, int(samples)))
    fmt.setVersion(major, minor)
    fmt.setProfile(profile)
    QSurfaceFormat.setDefaultFormat(fmt)


if __name__ == "__main__":

    enableNvidiaGPU()

    try:
        from tools.getWinColor import get_windows_colorization_color
        win_colorization_color = get_windows_colorization_color()
        if win_colorization_color is not None:
            setThemeColor(f'#{win_colorization_color:06x}')
    except:
        ...


    try:
        with open(os.path.join(DEFAULT_WORKSPACE, 'user.config'), 'r') as f:
            settings = json.load(f)

        glMajorVersion = settings.get('gl_major_version', 4)
        glMinorVersion = settings.get('gl_minor_version', 6)
        glSettings = settings.get('gl_settings', {})
        glSamples = glSettings.get('msaa_samples', 4) if glSettings.get('msaa_enabled', True) else 0
        setOpenglFormat(glMajorVersion, glMinorVersion, samples=glSamples)
    except:
        glMajorVersion = 4
        glMinorVersion = 6
        setOpenglFormat(glMajorVersion, glMinorVersion)



    multiprocessing.freeze_support()
    app = QApplication(sys.argv)

    # setup_opengl_format()

    App = App(glMajorVersion, glMinorVersion)

    App.setWindowTitle(f'Batch3D {B3D_VERSION}{B3D_VERSION_SUFFIX} Build {B3D_BUILD}')
    App.setWindowIcon(QIcon('icon.ico'))


    App.remoteUI.setWindowIcon(QIcon('icon.ico'))
    App.fileDetailUI.setWindowIcon(QIcon('icon.ico'))

    if sys.platform == 'win32':
        import ctypes
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("Batch3D.Batch3D.1.0")
        try:
            font = QFont([u'Microsoft Yahei UI'], 10)
            app.setFont(font)

        except:
            traceback.print_exc()

    elif sys.platform == 'darwin':
        font = QFont(['SF Pro Display', 'Helvetica Neue', 'Arial'], 10, QFont.Weight.Normal)
        app.setFont(font)

    else:
        font = QFont(['Ubuntu', 'Arial'], 10, QFont.Weight.Normal)
        app.setFont(font)


    App.show()

    app.exec()
