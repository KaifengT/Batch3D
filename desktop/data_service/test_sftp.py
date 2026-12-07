from pathlib import Path
import posixpath
import stat
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import paramiko

from sftp import KeyAuth, Session, discover_keys


class KeyAuthTests(unittest.TestCase):
    def test_discovery_prioritizes_default_names_and_ignores_other_files(self):
        with tempfile.TemporaryDirectory() as temp, patch('sftp.Path.home', return_value=Path(temp)):
            ssh = Path(temp) / '.ssh'
            self.assertEqual(discover_keys(), [])
            ssh.mkdir()
            (ssh / 'config').write_text('Host example')
            (ssh / 'folder').mkdir()
            for name in ('work key', 'id_rsa', 'id_ed25519', 'ignored.pub'):
                (ssh / name).write_text('-----BEGIN OPENSSH PRIVATE KEY-----\n')

            self.assertEqual([path.name for path in discover_keys()],
                             ['id_ed25519', 'id_rsa', 'work key'])

    def test_encrypted_key_requires_its_own_passphrase(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'work key'
            key = paramiko.RSAKey.generate(1024)
            key.write_private_key_file(path, password='key passphrase')
            transport = Mock()
            transport.auth_publickey.return_value = []

            with self.assertRaisesRegex(paramiko.PasswordRequiredException, 'Enter the passphrase'):
                KeyAuth('artist', [path], None).authenticate(transport)
            transport.auth_publickey.assert_not_called()

            KeyAuth('artist', [path], 'key passphrase').authenticate(transport)
            transport.auth_publickey.assert_called_once_with('artist', key)


    def test_connect_uses_only_the_selected_authentication_method(self):
        with (tempfile.TemporaryDirectory() as temp,
              patch('sftp.Path.home', return_value=Path(temp)),
              patch('sftp.paramiko.SSHClient') as client,
              patch('sftp.open_channel') as open_channel):
            path = Path(temp) / 'work key'
            path.touch()
            open_channel.return_value.normalize.return_value = '/'
            open_channel.return_value.listdir_attr.return_value = []
            session = Session(None, Mock())
            request = {'host': 'server', 'port': 22, 'user': 'artist', 'password': 'server password',
                       'passphrase': 'key passphrase', 'key_path': str(path)}

            session.connect(request)
            password_auth = client.return_value.connect.call_args.kwargs
            self.assertEqual(password_auth['password'], 'server password')
            self.assertFalse(password_auth['allow_agent'])
            self.assertFalse(password_auth['look_for_keys'])
            self.assertNotIn('auth_strategy', password_auth)

            session.connect(dict(request, auth_method='ssh_key'))
            key_auth = client.return_value.connect.call_args.kwargs
            self.assertNotIn('password', key_auth)
            self.assertEqual(key_auth['auth_strategy'].paths, [path])
            self.assertEqual(key_auth['auth_strategy'].passphrase, 'key passphrase')


class RemotePathTests(unittest.TestCase):
    def setUp(self):
        self.session = Session(None, Mock())
        self.session.directory = '/home/viewer'
        self.sftp = self.session.sftp = Mock()
        self.sftp.normalize.side_effect = posixpath.normpath
        self.sftp.listdir_attr.return_value = []

    def test_file_go_lists_the_parent_and_preserves_the_exact_filename(self):
        self.sftp.stat.return_value = SimpleNamespace(st_mode=stat.S_IFREG)
        path = '/data/runs/scene 12.GLB'
        listing = self.session.go(path)

        self.sftp.stat.assert_called_once_with(path)
        self.sftp.listdir_attr.assert_called_once_with('/data/runs')
        self.assertEqual(listing['open_path'], path)
        self.assertEqual(listing['directory'], '/data/runs')
        self.assertEqual(self.session.directory, '/data/runs')

    def test_directory_go_uses_the_same_relative_navigation_as_browse(self):
        self.sftp.stat.return_value = SimpleNamespace(st_mode=stat.S_IFDIR)
        listing = self.session.go('../models')

        self.sftp.listdir_attr.assert_called_once_with('/home/models')
        self.assertEqual(listing['directory'], '/home/models')
        self.assertNotIn('open_path', listing)

    def test_unsupported_file_go_keeps_the_current_directory(self):
        self.sftp.stat.return_value = SimpleNamespace(st_mode=stat.S_IFREG)
        with self.assertRaisesRegex(ValueError, 'Unsupported remote file type'):
            self.session.go('/data/notes.txt')

        self.sftp.listdir_attr.assert_not_called()
        self.assertEqual(self.session.directory, '/home/viewer')


class RecursiveListingTests(unittest.TestCase):
    def test_recursive_listing_preserves_relative_paths_and_navigation(self):
        def entry(name, mode=stat.S_IFREG):
            return SimpleNamespace(filename=name, st_mode=mode, st_mtime=10, st_size=20)

        tree = {
            '/models': [entry('a', stat.S_IFDIR), entry('b', stat.S_IFDIR),
                        entry('parent-link', stat.S_IFLNK), entry('scene.glb'), entry('notes.txt')],
            '/models/a': [entry('scene.glb'), entry('nested', stat.S_IFDIR)],
            '/models/a/nested': [entry('scan.PLY'), entry('notes.txt')],
            '/models/b': [entry('scene.glb'), entry('private', stat.S_IFDIR)],
        }
        sftp = Mock()
        sftp.stat.return_value = entry('parent-link', stat.S_IFDIR)

        def list_dir(path):
            if path == '/models/b/private':
                raise PermissionError(path)
            return tree[path]

        sftp.listdir_attr.side_effect = list_dir
        immediate = Session.entries(sftp, '/models')
        self.assertEqual({row['name'] for row in immediate}, {'a', 'b', 'parent-link', 'scene.glb'})
        sftp.listdir_attr.assert_called_once_with('/models')

        descendants = Session.entries(sftp, '/models', recursive=True)
        self.assertEqual({row['name'] for row in descendants if row['folder']},
                         {'a', 'b', 'parent-link'})
        self.assertEqual({row['name'] for row in descendants if not row['folder']},
                         {'scene.glb', 'a/scene.glb', 'b/scene.glb', 'a/nested/scan.PLY'})

    def test_failed_root_listing_keeps_the_previous_directory(self):
        session = Session(None, Mock())
        session.directory = '/home/viewer'
        session.sftp = Mock()
        session.sftp.normalize.side_effect = posixpath.normpath
        session.sftp.listdir_attr.side_effect = PermissionError('/data')

        with self.assertRaises(PermissionError):
            session.listing('/data', recursive=True)
        self.assertEqual(session.directory, '/home/viewer')
