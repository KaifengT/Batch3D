import pickle
import posixpath
import time, sys
import numpy as np
from PySide6.QtCore import QSize, Qt, QThread, QTime, Signal, Slot, QObject
from PySide6.QtWidgets import QApplication
import traceback
import os
import datetime
import io
import trimesh
import shutil
import threading
from pathlib import Path
from tools.checkRelease import checkReleaseonGithub


def normalize_endpoint(host, port, username):
    host = host.strip().lower()
    if host.startswith('[') and host.endswith(']'):
        host = host[1:-1]
    username = username.strip()
    port = int(port)
    if not host or not username or not 1 <= port <= 65535:
        raise ValueError('Enter a host, a port between 1 and 65535, and a username.')
    return host, port, username


def remove_left(s:str, sub:str):
    if s.startswith(sub):
        return s[len(sub):]
    return s



def delete_all_files_in_folder(folder_path):
    if os.path.exists(folder_path):
        for filename in os.listdir(folder_path):
            file_path = os.path.join(folder_path, filename)
            try:
                if os.path.isfile(file_path) or os.path.islink(file_path):
                    os.remove(file_path)
                elif os.path.isdir(file_path):
                    shutil.rmtree(file_path)
            except Exception as e:
                print('Failed to delete %s. Reason: %s' % (file_path, e))


class backendCheckVersion(QObject):

    infoSignal = Signal(dict)


    def __init__(self, parent = None) -> None:
        super().__init__(parent)

    def run(self, version):
        rt = checkReleaseonGithub("KaifengT", "Batch3D", version)
        self.infoSignal.emit(rt)

class _DownloadProgress:
    """Accumulate one request's bytes across its model and related resources."""
    def __init__(self, worker, paths, download_id):
        self.worker = worker
        self.download_id = download_id
        self.sizes = {}
        self.transferred = dict.fromkeys(paths, 0)
        self.completed = set()
        for path in paths:
            worker._checkDownloadCancel()
            try:
                size = worker.sftp.stat(path).st_size
                self.sizes[path] = max(0, int(size)) if size is not None else None
            except (OSError, AttributeError, TypeError, ValueError):
                # Metadata is optional; the transfer itself reports failures.
                self.sizes[path] = None
        self._emit(force=True)

    def _emit(self, force=False):
        downloaded = sum(self.transferred.values())
        total = (sum(self.sizes.values())
                 if all(size is not None for size in self.sizes.values()) else 0)
        self.worker._downloadProgress(downloaded, max(total, downloaded) if total else 0,
                                      self.download_id, force=force)

    def callback(self, path):
        def progress(downloaded, total):
            self.worker._checkDownloadCancel()
            downloaded, total = max(0, int(downloaded)), max(0, int(total))
            self.transferred[path] = max(self.transferred[path], downloaded)
            self.sizes[path] = total if total >= downloaded else None
            self._emit()
        return progress

    def complete(self, path, size):
        self.worker._checkDownloadCancel()
        self.transferred[path] = max(self.transferred[path], max(0, int(size)))
        self.sizes[path] = self.transferred[path]
        self.completed.add(path)
        self._emit(force=len(self.completed) == len(self.transferred))


class backendSFTP(QObject):
    executeSignal = Signal(str, dict)
    infoSignal = Signal(str, str, str)
    listFolderContextSignal = Signal(dict, str)

    started = Signal()
    finished = Signal()
    connectionFinishedSignal = Signal()
    shutdownFinished = Signal()

    def __init__(self, parent = None, cacheDir='./cache', ioTimeout=15) -> None:
        super().__init__(parent)

        self.quitFlag = False
        self.currentDir = '/'
        self.localCacheDir = cacheDir
        
        self._downloadCancelEvent = threading.Event()
        self._stopEvent = threading.Event()
        self.ioTimeout = ioTimeout
        self._lastProgressTime = 0.0

    def requestStop(self):
        # Called from the GUI; events do not wait for the worker or a file lock.
        self._stopEvent.set()
        self._downloadCancelEvent.set()

    def quitLoop(self):
        self.requestStop()

    @Slot()
    def shutdown(self):
        self.requestStop()
        try:
            client = getattr(self, 'sshClient', None)
            transport = getattr(self, 'transport', None)
            if client is not None:
                client.close()
            elif transport is not None:
                transport.close()
            sftp = getattr(self, 'sftp', None)
            if sftp is not None:
                sftp.close()
        finally:
            self.sshClient = self.transport = self.sftp = None
            self.shutdownFinished.emit()

    def _openSFTP(self, client):
        # Channel.settimeout alone does not bound the subsystem acknowledgement.
        expired = threading.Event()
        completed = threading.Event()
        guard = threading.Lock()
        def timeout():
            with guard:
                if completed.is_set():
                    return
                expired.set()
            client.close()
        deadline = threading.Timer(self.ioTimeout, timeout)
        deadline.daemon = True
        deadline.start()
        try:
            sftp = client.open_sftp()
            sftp.get_channel().settimeout(self.ioTimeout)
        except Exception:
            if expired.is_set():
                raise TimeoutError('SFTP setup timed out.') from None
            raise
        finally:
            with guard:
                completed.set()
            deadline.cancel()
        if expired.is_set():
            sftp.close()
            raise TimeoutError('SFTP setup timed out.')
        return sftp

    def connectSFTP(self, host, port, username, passwd, dir='/'):
        import paramiko

        client = None
        try:
            self._checkDownloadCancel()
            host, port, username = normalize_endpoint(host, port, username)
            if not passwd:
                raise ValueError('Enter the SSH password for this server and username.')

            client = paramiko.SSHClient()
            client.load_system_host_keys()
            known_hosts = Path.home() / '.batch3d' / 'known_hosts'
            if known_hosts.exists():
                client.load_host_keys(str(known_hosts))

            class RememberHostKey(paramiko.MissingHostKeyPolicy):
                learned = False

                def missing_host_key(policy, ssh_client, hostname, key):
                    ssh_client.get_host_keys().add(hostname, key.get_name(), key)
                    policy.learned = True

            policy = RememberHostKey()
            client.set_missing_host_key_policy(policy)
            try:
                client.connect(hostname=host, port=port, username=username, password=passwd,
                               allow_agent=False, look_for_keys=False,
                               timeout=10, banner_timeout=10, auth_timeout=15, channel_timeout=self.ioTimeout)
                self._checkDownloadCancel()
                sftp = self._openSFTP(client)
            except paramiko.BadHostKeyException:
                raise paramiko.SSHException(
                    'SSH server identity has changed. Connection blocked before sending the password. '
                    'Verify the server with its administrator and update ~/.batch3d/known_hosts or your SSH known_hosts file.') from None

            # Record the server's public key after a successful manual login.
            if policy.learned:
                try:
                    known_hosts.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
                    client.save_host_keys(str(known_hosts))
                except OSError:
                    self.infoSignal.emit('Server Identity Not Saved', 'Could not save the SSH server identity. Check the ~/.batch3d folder permissions.', 'warning')

            client.get_transport().set_keepalive(5)
            old_client = getattr(self, 'sshClient', None)
            old_transport = getattr(self, 'transport', None)
            old_sftp = getattr(self, 'sftp', None)
            self.sshClient = client
            self.transport = client.get_transport()
            self.sftp = sftp
            client = None  # Ownership transferred to this backend.
            if old_sftp is not None:
                old_sftp.close()
            if old_client is not None:
                old_client.close()
            elif old_transport is not None:
                old_transport.close()

            self.currentDir = dir
            self.infoSignal.emit('Server Connected', f'Remote Host:{host}', 'complete')
            self.executeSignal.emit('serverConnected', {})
            try:
                self.sftpListDir(dir, False)
            except Exception:
                self.currentDir = '/'
                self.sftpListDir('/', False)
        finally:
            passwd = None
            if client is not None:
                client.close()
            self.connectionFinishedSignal.emit()


    def sftpListDir(self, dir, isSet=True, onlydir=False, recursive=False):
        self._checkDownloadCancel()
        self.currentDir = dir
        files = self.sftp.listdir(dir)
        attr = self.sftp.listdir_attr(dir)
        
        
        size = [a.st_size for a in attr]
        mtime = [datetime.datetime.fromtimestamp(a.st_mtime) for a in attr]
        isdir = [a.st_mode & 0o170000 == 0o040000 for a in attr]

        files_dict= {}
        for i in range(len(files)):
            files_dict[files[i]] = {'size':size[i], 'mtime':mtime[i], 'isdir':isdir[i]}
        
        if onlydir:
            dirs = {}
            for k, v in files_dict.items():
                if v['isdir']:
                    dirs[k] = v

            
        elif recursive:
            files = self.recurrentListDir(dir)
            dirs = {}
            for k, v in files.items():
                dirs[remove_left(k, self.currentDir+'/')] = v            
            
        else:
            dirs = files_dict
            
        if isSet:
            return 'openRemoteFolder', {'filelist':dirs, 'dirname':self.currentDir}
        else:
            self.listFolderContextSignal.emit(dirs, self.currentDir)
            
           
    def recurrentListDir(self, path):
        files = {}
        for name, attr in zip(self.sftp.listdir(path), self.sftp.listdir_attr(path)):
            self._checkDownloadCancel()
            # full_path = os.path.join(path, name)
            fullpath = self._joinPathLinuxStyle(path, name)
            if attr.st_mode & 0o170000 != 0o040000:
                files[fullpath] = {'size':attr.st_size, 'mtime':datetime.datetime.fromtimestamp(attr.st_mtime), 'isdir':False}

            else:
                files.update(self.recurrentListDir(fullpath))
        return files                
        

    @Slot(str, dict)
    def run(self, callback, kwargs):
        if self._stopEvent.is_set():
            return
        self.started.emit()
        # print(kwargs)
        try:
            rt = getattr(self, callback)(**kwargs)
            if isinstance(rt, (tuple, list)) and len(rt) == 2:
                self.executeSignal.emit(rt[0], rt[1])
        except:
            traceback.print_exc()
            exc_type, exc_value, exc_traceback = sys.exc_info()
            self.infoSignal.emit('Remote Error', str(exc_value), 'error')
        finally:
            self.finished.emit()

    def _checkDownloadCancel(self):
        if self._stopEvent.is_set():
            raise InterruptedError('Remote worker is shutting down.')
        if self._downloadCancelEvent.is_set():
            self._downloadCancelEvent.clear()
            raise InterruptedError('Download cancelled.')

    def _downloadProgress(self, a, b, download_id=None, *, force=False):
        self._checkDownloadCancel()
        a, b = max(0, int(a)), max(0, int(b))
        now = time.monotonic()
        if force or (b > 0 and a == b) or now - self._lastProgressTime >= 0.05:
            self._lastProgressTime = now
            self.executeSignal.emit('setDownloadProgress',
                                    {'download_id': download_id, 'dbytes': a, 'totalbytes': b})

    @Slot()
    def cancelDownload(self):
        # DirectConnection is intentional: only this thread-safe event is touched.
        self._downloadCancelEvent.set()

    def _exist(self, filename):
        try:
            self.sftp.stat(filename)
            return True
        except:
            return False
        
    @staticmethod
    def _getExtname(filename):
        
        b, e = os.path.splitext(filename)
        return e[1:], b
    
    @staticmethod
    def _joinPathLinuxStyle(*args):
        return '/'.join(args)
        
    def _findAssetFile(self, *filefullpathList):
        assets = []
        seen = set()

        def add(path):
            path = posixpath.normpath(path)
            if path not in seen:
                seen.add(path)
                assets.append(path)
            return path

        for filefullpath in filefullpathList:
            self._checkDownloadCancel()
            filefullpath = add(filefullpath)
            if posixpath.splitext(filefullpath)[1].lower() != '.obj':
                continue
            # Preserve the existing same-name MTL discovery strategy. Reading
            # the complete OBJ here would transfer large models twice.
            library = posixpath.splitext(filefullpath)[0] + '.mtl'
            if not self._exist(library):
                continue
            add(library)
            with self.sftp.open(library, 'r') as source:
                for line in source:
                    self._checkDownloadCancel()
                    if isinstance(line, bytes):
                        line = line.decode('utf-8-sig', errors='replace')
                    fields = line.split()
                    if len(fields) >= 2 and fields[0] == 'map_Kd':
                        texture = fields[1].replace('\\', '/')
                        add(posixpath.join(posixpath.dirname(library), texture))
        return assets

    def _deleteCache(self):
        delete_all_files_in_folder(self.localCacheDir)
            
    def _downLoadtoLoacl(self, remoteName, relativePath, callback=None):
        self._checkDownloadCancel()
        cacheRoot = os.path.realpath(self.localCacheDir)
        tgtPath = os.path.realpath(os.path.join(cacheRoot, *relativePath.split('/')))
        try:
            inside_cache = os.path.normcase(os.path.commonpath([cacheRoot, tgtPath])) == os.path.normcase(cacheRoot)
        except ValueError:
            inside_cache = False
        if not inside_cache:
            raise ValueError('Remote resource path escapes the local cache.')
        os.makedirs(os.path.dirname(tgtPath), exist_ok=True)
        print('downloading', remoteName, '->', tgtPath)
        self.sftp.get(remoteName, tgtPath,
                      callback=callback if callback is not None else self._downloadProgress,
                      max_concurrent_prefetch_requests=64)
        self._checkDownloadCancel()
        return tgtPath

    def downloadFile(self, filename, download_id=None, remote_path=None, **kwargs):
        self._lastProgressTime = 0.0
        try:
            self._checkDownloadCancel()
            self.executeSignal.emit('setDownloadProgressHidden',
                                    {'download_id': download_id, 'hidden': False})
            self._downloadProgress(0, 0, download_id, force=True)
            # Resolve once, before remote I/O; subsequent navigation cannot retarget
            # this request or any relative OBJ/MTL resource.
            remoteName = posixpath.normpath(posixpath.join(
                self.currentDir, remote_path if remote_path is not None else filename))
            extName = posixpath.splitext(remoteName)[1][1:]
            func = 'mergeObj' if kwargs.get('merge', False) else 'loadObj'

            if extName.lower() in ('pkl', 'cug', 'npy', 'npz'):
                progress = _DownloadProgress(self, [remoteName], download_id)
                tmpfile = io.BytesIO()
                self.sftp.getfo(remoteName, tmpfile, callback=progress.callback(remoteName),
                                max_concurrent_prefetch_requests=64)
                progress.complete(remoteName, tmpfile.tell())
                tmpfile.seek(0)
                return func, {'data': tmpfile, 'extName': extName, 'path': remoteName}

            if extName.lower() == 'obj':
                assets = self._findAssetFile(remoteName)
                # Keep ../ references inside the cache by preserving the resource
                # tree below its common remote parent, independent of currentDir.
                parent = posixpath.commonpath([posixpath.dirname(path) for path in assets])
                relative = {path: posixpath.relpath(path, parent) for path in assets}
            elif extName.lower() in ('ply', 'txt', 'stl', 'pcd', 'glb', 'xyz'):
                assets = [remoteName]
                relative = {remoteName: posixpath.basename(remoteName)}
            else:
                raise ValueError('Unsupported remote file type: ' + extName)

            progress = _DownloadProgress(self, assets, download_id)
            self._deleteCache()
            for path in assets:
                target = self._downLoadtoLoacl(path, relative[path], progress.callback(path))
                progress.complete(path, os.path.getsize(target))
            target = os.path.join(self.localCacheDir, *relative[remoteName].split('/'))
            return func, {'data': target, 'extName': extName, 'path': remoteName}
        finally:
            self.executeSignal.emit('setDownloadProgressHidden',
                                    {'download_id': download_id, 'hidden': True})
