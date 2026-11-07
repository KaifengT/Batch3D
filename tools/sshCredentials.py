"""Portable SSH password storage using an automatically generated Fernet key.

The key is separate from the encrypted vault and is never embedded in code.
Anyone able to read both files can decrypt the passwords; this does not replace
an OS credential store or protect a compromised user account.
"""

import json
import os
import sys
from pathlib import Path
import tempfile
import threading

from cryptography.fernet import Fernet, InvalidToken


_STORE_LOCK = threading.RLock()


class PasswordStoreError(RuntimeError):
    """Saved passwords are unavailable; manual SSH login can still work."""


def normalize_endpoint(host, port, username):
    host = host.strip().lower()
    if host.startswith('[') and host.endswith(']'):
        host = host[1:-1]
    username = username.strip()
    port = int(port)
    if not host or not username or not 1 <= port <= 65535:
        raise ValueError('Enter a host, a port between 1 and 65535, and a username.')
    return host, port, username


def credential_target(host, port, username):
    return json.dumps(normalize_endpoint(host, port, username), ensure_ascii=False, separators=(',', ':'))


def application_directory():
    if '__compiled__' in globals():  # Nuitka standalone / onefile
        return Path(sys.argv[0]).resolve().parent
    if getattr(sys, 'frozen', False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parents[1]


class SSHPasswordStore:
    def __init__(self, directory=None, key_path=None):
        self.directory = Path(directory) if directory is not None else Path.home() / '.batch3d'
        # Explicit stores remain self-contained (e.g. tests); the app's default
        # key lives beside Batch3D.py or the packaged executable, not in the CWD.
        key_directory = self.directory if directory is not None else application_directory()
        self.key_path = Path(key_path) if key_path is not None else key_directory / 'ssh.key'
        self.password_path = self.directory / 'ssh-passwords.enc'
        self.known_hosts_path = self.directory / 'known_hosts'

    def _ensure_directory(self):
        self.directory.mkdir(mode=0o700, parents=True, exist_ok=True)

    def _create_key(self, key):
        self.key_path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        try:
            descriptor = os.open(self.key_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        except FileExistsError:
            return
        try:
            with os.fdopen(descriptor, 'wb') as stream:
                stream.write(key)
                stream.flush()
                os.fsync(stream.fileno())
        except OSError:
            self.key_path.unlink(missing_ok=True)
            raise

    def _cipher(self, create=False):
        if not self.key_path.exists():
            legacy_key_path = self.directory / 'ssh.key'
            if legacy_key_path != self.key_path and legacy_key_path.exists():
                key = legacy_key_path.read_bytes()
                try:
                    Fernet(key)
                except ValueError:
                    raise PasswordStoreError('The previous SSH key file is invalid. Restore ssh.key before saving passwords.') from None
                # Keep the previous copy for compatibility; never overwrite an
                # existing key in the application root.
                self._create_key(key)
            elif create and not self.password_path.exists():
                self._create_key(Fernet.generate_key())
        try:
            key = self.key_path.read_bytes()
        except FileNotFoundError:
            raise PasswordStoreError(
                'SSH key file is missing. Restore ssh.key in the application root, or remove ssh-passwords.enc to start over.') from None
        try:
            return Fernet(key)
        except ValueError:
            raise PasswordStoreError('SSH key file is invalid. Restore ssh.key in the application root before saving passwords.') from None

    def _read(self):
        try:
            token = self.password_path.read_bytes()
        except FileNotFoundError:
            return {}
        try:
            data = json.loads(self._cipher().decrypt(token).decode('utf-8'))
        except (InvalidToken, UnicodeError, ValueError):
            raise PasswordStoreError(
                'Saved SSH passwords are damaged or use a different key. The existing files were left intact.') from None
        if (not isinstance(data, dict) or data.get('version') != 1
                or not isinstance(data.get('passwords'), dict)
                or not all(isinstance(key, str) and isinstance(value, str) and value
                           for key, value in data['passwords'].items())):
            raise PasswordStoreError('Saved SSH password data has an unsupported format.')
        return data['passwords']

    def _write(self, passwords):
        self._ensure_directory()
        plaintext = json.dumps({'version': 1, 'passwords': passwords}, ensure_ascii=False).encode('utf-8')
        token = self._cipher(create=True).encrypt(plaintext)
        descriptor, temporary = tempfile.mkstemp(prefix='.ssh-passwords-', suffix='.tmp', dir=self.directory)
        try:
            with os.fdopen(descriptor, 'wb') as stream:
                stream.write(token)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, self.password_path)
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)

    def load_password(self, host, port, username):
        target = credential_target(host, port, username)
        with _STORE_LOCK:
            try:
                return self._read().get(target)
            except OSError:
                raise PasswordStoreError('Could not read saved SSH passwords. Check permissions for ssh.key and ~/.batch3d.') from None

    def has_password(self, host, port, username):
        return self.load_password(host, port, username) is not None

    def save_password(self, host, port, username, password):
        """Call only after SSH authentication and SFTP setup have succeeded."""
        target = credential_target(host, port, username)
        if not password:
            return
        with _STORE_LOCK:
            try:
                passwords = self._read()
                passwords[target] = password
                self._write(passwords)
            except OSError:
                raise PasswordStoreError('Could not save the SSH password. Check permissions for the application root and ~/.batch3d folders.') from None

    def delete_password(self, host, port, username):
        target = credential_target(host, port, username)
        with _STORE_LOCK:
            try:
                passwords = self._read()
                if target in passwords:
                    del passwords[target]
                    self._write(passwords)
            except OSError:
                raise PasswordStoreError('Could not forget the SSH password. Check the ~/.batch3d folder permissions.') from None
