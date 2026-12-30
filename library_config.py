"""Per-checkout, untracked library settings shared by all local clients."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile

PROJECT = Path(__file__).resolve().parent
CONFIG = PROJECT / '.semantic-cloud.json'


def default_folder():
    try:
        directory = subprocess.check_output(['xdg-user-dir', 'DOWNLOAD'], text=True).strip()
        if directory and Path(directory).is_absolute() and Path(directory) != Path.home():
            return Path(directory)
    except (OSError, subprocess.CalledProcessError):
        pass
    return Path.home() / 'Downloads'


def reserved(path):
    return any(path.is_relative_to(folder) for folder in (
        Path.home() / 'Semantic Cloud', Path.home() / 'Downloads' / 'Semantic Cloud',
        PROJECT / '.whatsapp'))


def selected_folder():
    if CONFIG.exists():
        return Path(json.loads(CONFIG.read_text())['folder'])
    return Path.home() / 'Downloads'


def database():
    folder = selected_folder()
    if folder == Path.home() / 'Downloads':
        return PROJECT / 'library.sqlite3'
    key = hashlib.sha256(os.fsencode(folder)).hexdigest()[:24]
    return PROJECT / f'library-{key}.sqlite3'


def configure(folder=None):
    if folder is None:
        default = selected_folder() if CONFIG.exists() else default_folder()
        print('Semantic Cloud will index supported documents in this folder and its subfolders.')
        folder = input(f'Folder to monitor [{default}]: ').strip() or default
    path = Path(folder).expanduser().resolve()
    if path == Path.home() or path == Path(path.anchor) or reserved(path):
        raise ValueError('Choose a document folder outside managed storage.')
    if not path.is_dir() or not os.access(path, os.R_OK | os.X_OK):
        raise ValueError('Choose an existing readable folder.')
    with tempfile.NamedTemporaryFile('w', dir=CONFIG.parent, delete=False) as temp:
        json.dump({'folder': str(path)},temp)
    Path(temp.name).replace(CONFIG)
    print('Monitoring',path)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--folder',help='Select a folder without prompting')
    parser.add_argument('--initial',action='store_true',help='Keep a previous selection')
    options = parser.parse_args()
    if options.folder or not (options.initial and CONFIG.exists()):
        try:
            configure(options.folder)
        except (ValueError,EOFError) as error:
            parser.error(str(error) or 'Supply a directory with --folder')
