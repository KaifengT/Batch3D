"""SFTP session for the Qt-free desktop. JSON command and event streams use stdin/stdout."""

import base64
from collections import deque
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import posixpath
import queue
import shutil
import stat
import struct
import sys
import tempfile
import threading
import time
from urllib.parse import unquote, urlsplit

from cryptography.exceptions import UnsupportedAlgorithm
import paramiko


SUFFIXES = {'.pkl', '.npy', '.npz', '.obj', '.ply', '.stl', '.pcd', '.xyz', '.glb', '.gltf'}
TIMEOUT = 15
KEY_NAMES = ('id_ed25519', 'id_ecdsa', 'id_rsa')
KEY_HEADERS = {
    b'-----BEGIN OPENSSH PRIVATE KEY-----',
    b'-----BEGIN EC PRIVATE KEY-----',
    b'-----BEGIN RSA PRIVATE KEY-----',
}


class UnknownHost(Exception):
    def __init__(self, host, fingerprint):
        self.host = host
        self.fingerprint = fingerprint


class Cancelled(Exception):
    pass


class Transfer:
    def __init__(self):
        self.cancelled = threading.Event()
        self.lock = threading.Lock()
        self.channel = None

    def check(self):
        if self.cancelled.is_set():
            raise Cancelled()

    def attach(self, channel):
        with self.lock:
            self.check()
            self.channel = channel

    def cancel(self):
        self.cancelled.set()
        with self.lock:
            channel = self.channel
        if channel is not None:
            # Abort a blocked read immediately. The browser uses another channel.
            channel.close()


def open_channel(client):
    # A subsystem acknowledgement can block before the channel timeout is set.
    expired = threading.Event()
    lock = threading.Lock()
    complete = False

    def timeout():
        with lock:
            if complete:
                return
            expired.set()
        client.close()

    timer = threading.Timer(TIMEOUT, timeout)
    timer.daemon = True
    timer.start()
    try:
        channel = client.open_sftp()
        channel.get_channel().settimeout(TIMEOUT)
        return channel
    except Exception:
        if expired.is_set():
            raise TimeoutError('SFTP setup timed out.') from None
        raise
    finally:
        with lock:
            complete = True
        timer.cancel()


def local_asset(root, remote):
    path = PurePosixPath(remote)
    parts = path.parts[1:]
    if not path.is_absolute() or not parts or any(p in ('.', '..') or '\\' in p or ':' in p for p in parts):
        raise ValueError(f'Unsupported remote resource path: {remote}')
    if os.name == 'nt':
        devices = {'CON', 'PRN', 'AUX', 'NUL',
                   *(kind + number for kind in ('COM', 'LPT') for number in '123456789¹²³')}
        if any(p.endswith((' ', '.')) or p.split('.')[0].rstrip().upper() in devices for p in parts):
            raise ValueError(f'Remote resource name is reserved on Windows: {remote}')
    result = root.joinpath(*parts)
    if not result.resolve().is_relative_to(root.resolve()):
        raise ValueError(f'Remote resource escapes the download folder: {remote}')
    return result


def dependency(parent, name):
    name = name.replace('\\', '/')
    if name.startswith('/') or ':' in name or '\0' in name:
        raise ValueError(f'External or absolute resource path: {name}')
    parts = list(PurePosixPath(parent).parts[1:-1])
    for part in PurePosixPath(name).parts:
        if part == '..':
            if not parts:
                raise ValueError(f'External resource escapes the server root: {name}')
            parts.pop()
        else:
            parts.append(part)
    return '/' + '/'.join(parts)


def dependencies(remote, local, transfer):
    ext = local.suffix.lower()
    if ext in ('.obj', '.mtl'):
        with local.open(encoding='utf-8-sig', errors='replace') as stream:
            for line in stream:
                transfer.check()
                fields = line.strip().split(maxsplit=1)
                if len(fields) != 2 or not fields[1]:
                    continue
                key, rest = fields
                # Trimesh reads the full mtllib argument and map_Kd path.
                if (ext == '.obj' and key == 'mtllib') or (ext == '.mtl' and key.lower() in {
                    'map_kd', 'map_ka', 'map_d', 'map_ks', 'map_bump', 'bump', 'norm',
                }):
                    yield dependency(remote, rest.strip("\"'")), True
    if ext in ('.gltf', '.glb'):
        with local.open('rb') as stream:
            if ext == '.glb':
                header = stream.read(20)
                if len(header) != 20 or header[:4] != b'glTF' or header[16:20] != b'JSON':
                    return  # The scene reader reports malformed GLB files.
                size = struct.unpack_from('<I', header, 12)[0]
                if size > local.stat().st_size - len(header):
                    raise ValueError('Truncated GLB JSON chunk.')
                scene = json.loads(stream.read(size))
            else:
                scene = json.load(stream)
        for item in scene.get('buffers', []) + scene.get('images', []):
            transfer.check()
            uri = item.get('uri')
            if not uri or uri.startswith('data:'):
                continue
            parsed = urlsplit(uri)
            if parsed.scheme or parsed.netloc:
                raise ValueError(f'External resource URI: {uri}')
            yield dependency(remote, unquote(parsed.path)), False


def discover_keys():
    try:
        candidates = list((Path.home() / '.ssh').iterdir())
    except OSError:
        return []

    keys = []
    for path in candidates:
        try:
            if path.is_file() and path.suffix.lower() != '.pub':
                with path.open('rb') as stream:
                    if stream.readline(128).strip() in KEY_HEADERS:
                        keys.append(path)
        except OSError:
            continue

    order = {name: index for index, name in enumerate(KEY_NAMES)}
    return sorted(keys, key=lambda path: (order.get(path.name, len(order)), path.name))


def load_key(path, passphrase):
    try:
        try:
            return paramiko.PKey.from_path(path)
        except (TypeError, paramiko.PasswordRequiredException):
            if not passphrase:
                raise paramiko.PasswordRequiredException(
                    f'Enter the passphrase for SSH key {path.name}.'
                ) from None
            return paramiko.PKey.from_path(path, passphrase=passphrase.encode('utf-8'))
    except paramiko.PasswordRequiredException:
        raise
    except OSError as error:
        raise ValueError(f'Cannot read SSH private key {path}.') from error
    except (ValueError, TypeError, UnsupportedAlgorithm, paramiko.SSHException,
            paramiko.UnknownKeyType) as error:
        raise ValueError(f'Cannot load SSH private key {path.name}. Check its format and passphrase.') from error


class KeyAuth(paramiko.AuthStrategy):
    def __init__(self, username, paths, passphrase):
        super().__init__(ssh_config=None)
        self.username = username
        self.paths = paths
        self.passphrase = passphrase

    def authenticate(self, transport):
        # SSHClient invokes the strategy after checking the server host key.
        errors = []
        for path in self.paths:
            try:
                key = load_key(path, self.passphrase)
                next_methods = transport.auth_publickey(self.username, key)
            except (ValueError, paramiko.AuthenticationException) as error:
                errors.append(error)
                continue
            if next_methods:
                raise paramiko.AuthenticationException('The SSH server requires additional authentication.')
            return
        raise next((error for error in errors if isinstance(error, paramiko.PasswordRequiredException)),
                   errors[-1])


class Session:
    def __init__(self, cache, emit):
        self.cache = cache
        self.emit = emit
        self.client = None
        self.sftp = None
        self.directory = None

    def disconnect(self):
        if self.client is not None:
            self.client.close()
        self.client = self.sftp = self.directory = None

    def connect(self, request):
        host = request['host'].strip().strip('[]')
        port = request['port']
        user = request['user'].strip()
        fingerprint = request.get('fingerprint')
        if not host or not user or not 1 <= port <= 65535:
            raise ValueError('Enter a host, valid port and username.')
        auth_method = request.get('auth_method', 'password')
        if auth_method == 'password':
            password = request.get('password')
            if not password:
                raise ValueError('Enter a password.')
            auth = dict(password=password, allow_agent=False, look_for_keys=False)
        elif auth_method == 'ssh_key':
            key_path = (request.get('key_path') or '').strip()
            if key_path:
                path = Path(key_path).expanduser()
                if not path.is_file():
                    raise ValueError(f'SSH private key file not found: {path}')
                keys = [path]
            else:
                keys = discover_keys()
                if not keys:
                    raise ValueError('No SSH private keys found in ~/.ssh. Choose a private key file.')
            auth = dict(auth_strategy=KeyAuth(user, keys, request.get('passphrase')))
        else:
            raise ValueError('Invalid SSH authentication method.')
        known_hosts = Path.home() / '.batch3d' / 'known_hosts'

        class MatchFingerprint(paramiko.MissingHostKeyPolicy):
            learned = False

            def missing_host_key(self, client, endpoint, key):
                digest = base64.b64encode(hashlib.sha256(key.asbytes()).digest()).decode('ascii')
                actual = 'SHA256:' + digest.rstrip('=')
                if fingerprint != actual:
                    raise UnknownHost(endpoint, actual)
                client.get_host_keys().add(endpoint, key.get_name(), key)
                self.learned = True

        client = paramiko.SSHClient()
        try:
            client.load_system_host_keys()
            if known_hosts.is_file():
                client.load_host_keys(str(known_hosts))
            trust = MatchFingerprint()
            client.set_missing_host_key_policy(trust)
            client.connect(host, port=port, username=user,
                           timeout=TIMEOUT, banner_timeout=TIMEOUT,
                           auth_timeout=TIMEOUT, channel_timeout=TIMEOUT, **auth)
            sftp = open_channel(client)
            directory = sftp.normalize(request.get('directory') or '.')
            recursive = request.get('recursive', False)
            entries = self.entries(sftp, directory, recursive)
            if trust.learned:
                known_hosts.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
                with tempfile.NamedTemporaryFile(dir=known_hosts.parent, delete=False) as file:
                    temp = Path(file.name)
                try:
                    client.save_host_keys(str(temp))
                    temp.replace(known_hosts)
                finally:
                    temp.unlink(missing_ok=True)
            client.get_transport().set_keepalive(5)
        except paramiko.BadHostKeyException:
            client.close()
            raise ValueError('SSH host key has changed. Verify the server and update its known_hosts entry.') from None
        except BaseException:
            client.close()
            raise
        self.disconnect()
        self.client, self.sftp, self.directory = client, sftp, directory
        return {'event': 'listing', 'directory': directory, 'entries': entries,
                'recursive': recursive}

    @staticmethod
    def entries(sftp, directory, recursive=False):
        entries = []
        pending = ['']
        while pending:
            relative = pending.pop()
            current = posixpath.join(directory, relative) if relative else directory
            try:
                items = sftp.listdir_attr(current)
            except (FileNotFoundError, NotADirectoryError, PermissionError):
                if relative:
                    continue
                raise
            for item in items:
                name = item.filename
                if not name or name in ('.', '..') or '/' in name:
                    continue
                path = posixpath.join(relative, name)
                mode = item.st_mode or 0
                link = stat.S_ISLNK(mode)
                supported = PurePosixPath(name).suffix.lower() in SUFFIXES
                if link:
                    if relative and not supported:
                        continue
                    try:
                        item = sftp.stat(posixpath.join(directory, path))
                        mode = item.st_mode or 0
                    except OSError:
                        continue
                folder = stat.S_ISDIR(mode)
                # Queue real directories and leave symlink folders available for manual navigation.
                if folder and recursive and not link:
                    pending.append(path)
                if (folder and not relative) or (stat.S_ISREG(mode) and supported):
                    entries.append(dict(name=path, folder=folder, modified=item.st_mtime,
                                        size=None if folder else item.st_size))
        return entries

    def listing(self, path, recursive=False):
        if self.sftp is None:
            raise ValueError('Connect to an SFTP server first.')
        absolute = self.sftp.normalize(posixpath.join(self.directory, path))
        entries = self.entries(self.sftp, absolute, recursive)
        self.directory = absolute
        return {'event': 'listing', 'directory': absolute, 'entries': entries,
                'recursive': recursive}

    def go(self, path, recursive=False):
        if self.sftp is None:
            raise ValueError('Connect to an SFTP server first.')
        candidate = posixpath.join(self.directory, path)
        mode = self.sftp.stat(candidate).st_mode or 0
        if stat.S_ISDIR(mode):
            return self.listing(candidate, recursive)
        if not stat.S_ISREG(mode):
            raise ValueError('Enter a remote directory or supported file path.')
        parent, name = posixpath.split(candidate)
        if PurePosixPath(name).suffix.lower() not in SUFFIXES:
            raise ValueError('Unsupported remote file type.')
        listing = self.listing(parent, recursive)
        # Keep the filename used by the directory row, including file aliases.
        listing['open_path'] = posixpath.join(listing['directory'], name)
        return listing

    def download(self, request, transfer):
        if self.sftp is None:
            raise ValueError('Connect to an SFTP server first.')
        path = posixpath.normpath(posixpath.join(self.directory, request['path']))
        if PurePosixPath(path).suffix.lower() not in SUFFIXES:
            raise ValueError('Unsupported remote file type.')
        folder = Path(tempfile.mkdtemp(dir=self.cache))
        completed = False
        updated = 0.
        transferred = 0
        seen = set()
        pending = deque([(path, False)])

        def report(size, total):
            nonlocal updated
            transfer.check()
            now = time.monotonic()
            if now - updated >= .05:
                self.emit(request['id'], {'event': 'progress', 'bytes': size, 'total': total})
                updated = now

        try:
            transfer.check()
            with open_channel(self.client) as sftp:
                transfer.attach(sftp.get_channel())
                while pending:
                    transfer.check()
                    remote, optional = pending.popleft()
                    if remote in seen:
                        continue
                    seen.add(remote)
                    target = local_asset(folder, remote)
                    target.parent.mkdir(parents=True, exist_ok=True)
                    try:
                        with target.open('xb') as dest:
                            sftp.getfo(remote, dest, callback=lambda size, total: report(
                                transferred + size, transferred + total if total is not None else 0),
                                       prefetch=False)
                        transferred += target.stat().st_size
                    except FileNotFoundError:
                        if not optional:
                            raise
                        target.unlink(missing_ok=True)
                        continue
                    discovered = list(dependencies(remote, target, transfer))
                    if not discovered and target.suffix.lower() == '.obj':
                        discovered.append((posixpath.splitext(remote)[0] + '.mtl', True))
                    pending.extend(discovered)
                transfer.check()
            completed = True
            return {'event': 'downloaded', 'path': str(local_asset(folder, path)),
                    'bytes': transferred}
        except BaseException:
            transfer.check()
            raise
        finally:
            if not completed:
                shutil.rmtree(folder)


def main():
    sys.stdin.reconfigure(encoding='utf-8')
    sys.stdout.reconfigure(encoding='utf-8', newline='\n')
    requests = queue.Queue()
    transfers = {}
    lock = threading.Lock()

    def emit(request_id, result):
        print(json.dumps({'id': request_id, **result}), flush=True)

    def process(cache):
        session = Session(cache, emit)
        try:
            while (item := requests.get()) is not None:
                request, transfer = item
                request_id = request['id']
                try:
                    match request['op']:
                        case 'connect':
                            result = session.connect(request)
                        case 'discover_keys':
                            result = {'event': 'keys', 'paths': [str(path) for path in discover_keys()]}
                        case 'list':
                            result = session.listing(request['path'], request.get('recursive', False))
                        case 'download':
                            result = session.download(request, transfer)
                        case 'go':
                            result = session.go(request['path'], request.get('recursive', False))
                        case 'disconnect':
                            session.disconnect()
                            result = {'event': 'disconnected'}
                        case _:
                            raise ValueError('Unknown SFTP operation.')
                except UnknownHost as error:
                    result = {'event': 'unknown_host', 'host': error.host,
                              'fingerprint': error.fingerprint}
                except Cancelled:
                    result = {'event': 'cancelled'}
                except Exception as error:
                    result = {'event': 'error', 'message': str(error) or type(error).__name__}
                finally:
                    if transfer is not None:
                        with lock:
                            transfers.pop(request_id, None)
                emit(request_id, result)
        finally:
            session.disconnect()

    with tempfile.TemporaryDirectory(prefix='batch3d-sftp-') as cache:
        worker = threading.Thread(target=process, args=(cache,))
        worker.start()
        try:
            for line in sys.stdin:
                request = json.loads(line)
                op = request['op']
                if op == 'cancel':
                    with lock:
                        transfer = transfers.get(request['id'])
                    if transfer is not None:
                        transfer.cancel()
                    continue
                transfer = None
                if op == 'download':
                    transfer = Transfer()
                    with lock:
                        transfers[request['id']] = transfer
                requests.put((request, transfer))
        finally:
            with lock:
                active = list(transfers.values())
            for transfer in active:
                transfer.cancel()
            requests.put(None)
            worker.join()


if __name__ == '__main__':
    main()
