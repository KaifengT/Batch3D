import pickle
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
from tools.checkRelease import checkReleaseonGithub
from tools.sshCredentials import PasswordStoreError, SSHPasswordStore, normalize_endpoint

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

class backendSFTP(QObject):
    executeSignal = Signal(str, dict)
    infoSignal = Signal(str, str, str)
    listFolderContextSignal = Signal(dict, str)

    started = Signal()
    finished = Signal()
    connectionFinishedSignal = Signal()
    credentialStatusSignal = Signal(dict)
    shutdownFinished = Signal()

    def __init__(self, parent = None, cacheDir='./cache', passwordStore=None, ioTimeout=15) -> None:
        super().__init__(parent)

        self.quitFlag = False
        self.currentDir = '/'
        self.localCacheDir = cacheDir
        self.passwordStore = passwordStore if passwordStore is not None else SSHPasswordStore()
        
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

    @Slot(str, dict)
    def credentialsRequest(self, action, request):
        if self._stopEvent.is_set():
            return
        response = dict(request)
        response.update(action=action, saved=False, error='')
        try:
            endpoint = normalize_endpoint(request['host'], request['port'], request['username'])
            if action == 'forget':
                self.passwordStore.delete_password(*endpoint)
            response['saved'] = self.passwordStore.has_password(*endpoint)
        except (PasswordStoreError, ValueError) as error:
            response['error'] = str(error)
        self.credentialStatusSignal.emit(response)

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
        using_saved_password = False
        try:
            self._checkDownloadCancel()
            host, port, username = normalize_endpoint(host, port, username)
            if not passwd:
                passwd = self.passwordStore.load_password(host, port, username)
                using_saved_password = bool(passwd)
            if not passwd:
                raise ValueError('Enter the SSH password for this server and username.')

            client = paramiko.SSHClient()
            client.load_system_host_keys()
            known_hosts = self.passwordStore.known_hosts_path
            if known_hosts.exists():
                client.load_host_keys(str(known_hosts))

            class RememberHostKey(paramiko.MissingHostKeyPolicy):
                learned = False

                def missing_host_key(policy, ssh_client, hostname, key):
                    # A cached password must never be sent to an unknown server.
                    if using_saved_password:
                        raise paramiko.SSHException(
                            'Server identity is not saved. Enter the password manually to trust this server again.')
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
            except paramiko.AuthenticationException:
                if using_saved_password:
                    try:
                        self.passwordStore.delete_password(host, port, username)
                    except PasswordStoreError:
                        self.infoSignal.emit('Saved Password', 'Could not remove the expired password. Enter the current password manually.', 'warning')
                    self.infoSignal.emit('Saved Password Rejected', 'Enter the current password and connect again.', 'warning')
                raise
            except paramiko.BadHostKeyException:
                raise paramiko.SSHException(
                    'SSH server identity has changed. Connection blocked before sending the password. '
                    'Verify the server with its administrator and update ~/.batch3d/known_hosts or your SSH known_hosts file.') from None

            # Trust the first successful manual login; later logins verify this key
            # before password authentication. No SSH key generation is required.
            can_save_password = True
            if policy.learned:
                try:
                    known_hosts.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
                    client.save_host_keys(str(known_hosts))
                except OSError:
                    can_save_password = False
                    self.infoSignal.emit('Password Not Saved', 'Could not save the SSH server identity. Check the ~/.batch3d folder permissions.', 'warning')
            if can_save_password:
                try:
                    self.passwordStore.save_password(host, port, username, passwd)
                except PasswordStoreError as error:
                    self.infoSignal.emit('Password Not Saved', str(error), 'warning')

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
        # self.quitFlag = False
        finally:
            self.executeSignal.emit('setDownloadProgressHidden', {'hidden':True, })
        
        self.finished.emit()

    def _checkDownloadCancel(self):
        if self._stopEvent.is_set():
            raise InterruptedError('Remote worker is shutting down.')
        if self._downloadCancelEvent.is_set():
            self._downloadCancelEvent.clear()
            raise InterruptedError('Download cancelled.')

    def _downloadProgress(self, a, b):
        self._checkDownloadCancel()
        now = time.monotonic()
        if a == b or now - self._lastProgressTime >= 0.05:
            self._lastProgressTime = now
            self.executeSignal.emit('setDownloadProgress', {'dbytes': a, 'totalbytes': b})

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
        
        assetFilePath = []
        # assetFilePathRelative = []
        
        for filefullpath in filefullpathList:
            if not self._exist(filefullpath):
                continue
            #
        
            print('finding Asset file for', filefullpath)
            assetFilePath.append(filefullpath)
            dirName = os.path.dirname(filefullpath)
            baseName = os.path.basename(filefullpath)
            extName, fileName = self._getExtname(baseName)
            
            if extName in ['obj']:
                mtlFileFullPath = self._joinPathLinuxStyle(dirName, fileName+'.mtl')
                if self._exist(mtlFileFullPath):
                    assetFilePath.append(mtlFileFullPath)
                    
                    sftpfile = self.sftp.open(mtlFileFullPath)
                    for line in sftpfile:
                        if line.startswith('map_Kd'):
                            texturePath = line.split()[1]
                            if texturePath.startswith('./'):
                                texturePath = self._joinPathLinuxStyle(dirName, texturePath[2:])
                            else:
                                texturePath = self._joinPathLinuxStyle(dirName, texturePath)
                                
                            assetFilePath.append(texturePath)
                            
                            
        return assetFilePath
            
            
    def _deleteCache(self):
        delete_all_files_in_folder(self.localCacheDir)
            
    def _downLoadtoLoacl(self, remoteName, relativePath):
        tgtPath  = os.path.join(self.localCacheDir, relativePath)
        if not os.path.exists(os.path.dirname(tgtPath)):
            os.makedirs(os.path.dirname(tgtPath))
        
        
        baseName = os.path.basename(remoteName)
        try:
            print('downloading', remoteName, '->', tgtPath)
            self.sftp.get(remoteName, tgtPath, callback=self._downloadProgress, max_concurrent_prefetch_requests=64)
        except:
            traceback.print_exc()
            exc_type, exc_value, exc_traceback = sys.exc_info()
            self.infoSignal.emit('Remote Error', str(exc_value) + '\n' + remoteName + '->' + tgtPath, 'error')



    def downloadFile(self, filename, **kwargs):
        self._checkDownloadCancel()
        self._lastProgressTime = 0.0
        self.executeSignal.emit('setDownloadProgressHidden', {'hidden':False, })
        # print('download file', filename)
        # tempfile_path = './temp/temp.pkl'
        # if not os.path.exists('./temp'):
        #     os.mkdir('./temp')
        # if os.path.exists(tempfile_path):
        #     print('rm file start',)
        #     os.remove(tempfile_path)
        #     print('rm file done',)
        # trimesh.load()
        
        remoteName = self.currentDir + '/' + filename
        extName, _ = self._getExtname(filename)

        mergeObj = kwargs.get('merge', False)
        func = 'loadObj' if not mergeObj else 'mergeObj'

        if extName.lower() in ['pkl', 'cug', 'npy', 'npz']:
            # direct cache to memory
            # print(remoteName, '->', 'memory')
            tmpfile = io.BytesIO()
            self.sftp.getfo(remoteName, tmpfile, callback=self._downloadProgress, max_concurrent_prefetch_requests=64)
            tmpfile.seek(0)

            self.executeSignal.emit('setDownloadProgressHidden', {'hidden':True, })
                        
            return func, {'data':tmpfile, 'extName':extName, 'path':remoteName}

        elif extName.lower() in ['obj']:
            self._deleteCache()
            assetFileList = self._findAssetFile(remoteName)
            
            assetFileListRelative = [remove_left(f, self.currentDir+'/') for f in assetFileList]
            # print('find asset file', assetFileList)
            # print(assetFileListRelative)
            for file, rela in zip(assetFileList, assetFileListRelative):
                self._downLoadtoLoacl(file, rela)
                
            self.executeSignal.emit('setDownloadProgressHidden', {'hidden':True, })
                        
            return func, {'data':os.path.join(self.localCacheDir, assetFileListRelative[0]), 'extName':extName, 'path':remoteName}


        elif extName.lower() in ['ply', 'txt', 'stl', 'pcd', 'glb', 'xyz']:
            self._deleteCache()
            self._downLoadtoLoacl(remoteName, filename)

            self.executeSignal.emit('setDownloadProgressHidden', {'hidden':True, })
            return func, {'data':os.path.join(self.localCacheDir, filename), 'extName':extName, 'path':remoteName}

