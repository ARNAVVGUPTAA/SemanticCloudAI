"""Nautilus sidebar library and semantic search script."""
import argparse
import json
import os
from pathlib import Path
import library_config as config
import shlex
import sqlite3
import subprocess
import tempfile
import urllib.parse
import urllib.request

PROJECT = Path(__file__).resolve().parent
LABEL = 'Semantic Cloud'
SCRIPT = 'Search Semantic Cloud'
MARKER = '.semantic-cloud-project'


def library():
    return Path.home()/LABEL


def installed():
    marker = library()/MARKER
    return marker.is_file() and marker.read_text() == str(PROJECT)


def sync(folder, paths, ranked=False):
    """Manage only the symlinks recorded in our own manifest."""
    folder.mkdir(mode=0o700,exist_ok=True)
    if folder.is_symlink():
        raise ValueError('Refusing to manage a linked directory')
    manifest = folder/'.semantic-links.json'
    previous = json.loads(manifest.read_text()) if manifest.exists() else {}
    links = {}
    for rank, source in enumerate(paths,1):
        name = source.name
        prefix = f'{rank:04} · ' if ranked else ''
        if len(name.encode())>220:
            name = name.encode()[:180].decode(errors='ignore')+source.suffix
        candidate = prefix+name
        suffix = 1
        while True:
            link = folder/candidate
            if candidate not in links:
                if link.is_symlink():
                    if previous.get(candidate)==str(source) and link.readlink()==source:
                        break
                elif not link.exists():
                    link.symlink_to(source)
                    break
            suffix += 1
            candidate = f'{prefix}{Path(name).stem} ({suffix}){source.suffix}'
        links[candidate] = str(source)
    for name in previous.keys()-links.keys():
        if Path(name).name!=name:
            continue
        link = folder/name
        if link.is_symlink() and str(link.readlink())==previous[name]:
            link.unlink()
    with tempfile.NamedTemporaryFile(mode='w',dir=folder,delete=False) as stream:
        json.dump(links,stream)
    Path(stream.name).replace(manifest)


def sources(db, home, ids=None):
    rows = dict(db.execute('SELECT file_id,name FROM downloads WHERE file_id IS NOT NULL ORDER BY name'))
    root = config.selected_folder()
    for ident in rows if ids is None else ids:
        if ident not in rows:
            continue
        path = root.parent/rows[ident]
        if (path.is_file() and path.resolve()==path and path.is_relative_to(root)
                and not config.reserved(path) and not path.is_relative_to(root/LABEL)):
            yield path


def refresh(db):
    if installed():
        sync(library(),sources(db,Path.home()))


def install(db):
    home = Path.home()
    folder = library()
    if folder.is_symlink() or (folder.exists() and not installed()):
        raise ValueError(f'{folder} already exists and is unmanaged')
    folder.mkdir(mode=0o700,exist_ok=True)
    (folder/MARKER).write_text(str(PROJECT))
    refresh(db)
    config = Path(os.getenv('XDG_CONFIG_HOME',home/'.config'))
    data = Path(os.getenv('XDG_DATA_HOME',home/'.local/share'))
    extensions = data/'nautilus-python/extensions'
    extensions.mkdir(parents=True,exist_ok=True)
    extension = extensions/'semantic_cloud_search.py'
    target = PROJECT/'native_search.py'
    if extension.is_symlink() and extension.readlink()==target:
        pass
    elif extension.exists() or extension.is_symlink():
        raise ValueError(f'Existing extension at {extension}')
    else:
        extension.symlink_to(target)
    scripts = data/'nautilus/scripts'
    scripts.mkdir(parents=True,exist_ok=True)
    script = scripts/SCRIPT
    command = shlex.join([str(PROJECT/'.venv/bin/python'),str(PROJECT/'nautilus_cloud.py'),'search'])
    content = '#!/bin/sh\nexec '+command+'\n'
    if script.exists() and script.read_text()!=content:
        raise ValueError(f'Existing script at {script}')
    script.write_text(content)
    script.chmod(0o700)
    bookmarks = config/'gtk-3.0/bookmarks'
    bookmarks.parent.mkdir(parents=True,exist_ok=True)
    old = bookmarks.read_text() if bookmarks.exists() else ''
    if not any(line.split()[:1]==[folder.as_uri()] for line in old.splitlines()):
        with bookmarks.open('a') as stream:
            if old and not old.endswith('\n'):
                stream.write('\n')
            stream.write(folder.as_uri()+' '+LABEL+'\n')
    print('Installed',folder)


def search(db,query):
    port = int(os.getenv('PORT','8765'))
    url = f'http://127.0.0.1:{port}/api/search?'+urllib.parse.urlencode({'q':query})
    with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(url,timeout=30) as response:
        ids = [item['id'] for item in json.load(response)['results']]
    paths = list(sources(db,Path.home(),ids))
    folder = library()/'Search results'
    sync(folder,paths,ranked=True)
    return folder if paths else None


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser()
    parser.add_argument('action',choices=['install','search','lookup'])
    args = parser.parse_args()
    db = sqlite3.connect(config.database().as_uri()+'?mode=ro',uri=True)
    if args.action=='lookup':
        import sys
        from engine import Index
        query = sys.stdin.read(501).strip()
        with tempfile.TemporaryDirectory() as tmp:
            copy = Path(tmp)/'index.sqlite3'
            with sqlite3.connect(copy) as destination:
                db.backup(destination)
            index = Index(copy, PROJECT/'model')
            ids = [item['id'] for item in index.search(query)] if query else []
            print(json.dumps([str(p) for p in sources(index.db,Path.home(),ids)]))
            index.db.close()
        return
    if args.action=='install':
        install(db)
        return
    prompt = subprocess.run(['zenity','--entry','--title='+SCRIPT,'--text=Describe the document you want to find','--width=480'],
                            capture_output=True,text=True)
    if prompt.returncode or not prompt.stdout.strip():
        return
    try:
        result = search(db,prompt.stdout.strip())
    except OSError:
        subprocess.run(['zenity','--error','--text=Could not reach Semantic Cloud. Start server.py and try again.'])
        return
    if result:
        subprocess.run(['gio','open',str(result)],check=True)
    else:
        subprocess.run(['zenity','--info','--text=No matching files in the monitored folder.'])


if __name__=='__main__':
    main()
