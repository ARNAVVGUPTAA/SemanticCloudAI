"""Incremental synchronization of the laptop owner's Downloads directory."""
import hashlib
import logging
import os
import stat
import time
from pathlib import Path
import library_config as config

import nautilus_cloud
from extraction import EXTENSIONS, LIMIT, extract


class Downloads:
    def __init__(self,index,root,lock):
        self.index,self.root,self.lock = index,root,lock
        self.pending = {}
        self.sidebar_revision = -1
        self.revision = 0
        self.busy = False
        index.db.execute("""CREATE TABLE IF NOT EXISTS downloads(
            token INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT UNIQUE, file_id INTEGER,
            stamp TEXT, hash TEXT, error TEXT)""")

        index.db.execute("""CREATE TRIGGER IF NOT EXISTS unlink_download AFTER DELETE ON files
            BEGIN UPDATE downloads SET file_id=NULL WHERE file_id=OLD.id; END""")

    def status(self):
        count,failed = self.index.db.execute(
            'SELECT count(file_id),count(error) FROM downloads').fetchone()
        return dict(folder=self.root.name,linked=count,failed=failed,scanning=self.busy,revision=self.revision)

    def files(self):
        def fail(error):
            raise error
        for base,dirs,files in os.walk(self.root,onerror=fail):
            base = Path(base)
            dirs[:] = [d for d in dirs if not d.startswith('.') and not (base/d).is_symlink()
                       and not config.reserved(base/d) and (base/d)!=self.root/'Semantic Cloud']
            for filename in files:
                path = base/filename
                if filename.startswith('.') or path.suffix.lower() not in EXTENSIONS:
                    continue
                try:
                    info = path.lstat()
                except FileNotFoundError:
                    continue
                if stat.S_ISREG(info.st_mode):
                    yield str(path.relative_to(self.root.parent)), self.stamp(info)

    @staticmethod
    def stamp(info):
        return f'{info.st_dev}:{info.st_ino}:{info.st_size}:{info.st_mtime_ns}:{info.st_ctime_ns}'

    def read(self,name,stamp):
        path = self.root.parent/name
        if (not path.is_relative_to(self.root) or path.resolve()!=path or
                path.is_relative_to(self.root/'Semantic Cloud')):
            raise ValueError('Invalid source path')
        with path.open('rb') as stream:
            info = os.fstat(stream.fileno())
            if not stat.S_ISREG(info.st_mode) or not 0<info.st_size<=LIMIT:
                raise ValueError('Unsupported size')
            data = stream.read(LIMIT+1)
            if len(data)!=info.st_size or self.stamp(os.fstat(stream.fileno()))!=stamp:
                raise ValueError('File changed while reading')
        return data

    def scan(self):
        if not self.root.is_dir() or self.root.is_symlink():
            return
        current = dict(self.files())
        db = self.index.db
        with self.lock:
            known = {r['name']:r for r in db.execute('SELECT * FROM downloads')}
            for name in known.keys()-current.keys():
                self.update(name,None,None,None,None)
        for name,stamp in current.items():
            previous = known.get(name)
            if previous and previous['stamp']==stamp:
                continue
            # Require two consistent snapshots before opening a download.
            if self.pending.get(name)!=stamp:
                continue
            try:
                data = self.read(name,stamp)
                digest = hashlib.sha256(data).hexdigest()
                if previous and previous['hash']==digest and previous['file_id']:
                    with self.lock,db:
                        db.execute('UPDATE downloads SET stamp=? WHERE name=?',(stamp,name))
                    continue
                body = extract(name,data)
                error = None
            except Exception as exc:
                body,digest,error = None,None,type(exc).__name__
            with self.lock:
                self.update(name,stamp,digest,body,error)
        self.pending = current
        if (self.root == config.selected_folder() and self.sidebar_revision != self.revision
                and nautilus_cloud.installed()):
            with self.lock:
                nautilus_cloud.refresh(db)
                self.sidebar_revision = self.revision

    def update(self,name,stamp,digest,body,error):
        index = self.index
        db = index.db
        with db:
            old = db.execute('SELECT file_id FROM downloads WHERE name=?',(name,)).fetchone()
            ident = old[0] if old else None
            if body is not None:
                existing = db.execute('SELECT id FROM files WHERE name=? AND body=?',(name,body)).fetchone()
                if not old and not existing:
                    # A legacy folder import may predate a file edit or OCR upgrade.
                    # Adopt only an unambiguous path and refresh its contents in place.
                    candidates = db.execute('SELECT id FROM files WHERE name=? LIMIT 2',(name,)).fetchall()
                    if len(candidates)==1:
                        ident = candidates[0][0]
                if existing:
                    new_id = existing[0]
                elif ident:
                    index.replace_text(ident,name,body)
                    new_id = ident
                else:
                    new_id = index.add(name,body)
                if ident and ident!=new_id:
                    index.remove(ident)
                ident = new_id
            elif ident:
                index.remove(ident)
                ident = None
            db.execute('DELETE FROM downloads WHERE name=?',(name,))
            if stamp:
                db.execute('INSERT INTO downloads(name,file_id,stamp,hash,error) VALUES(?,?,?,?,?)',
                           (name,ident,stamp,digest,error))
        self.revision += 1

    def search(self,query):
        mapping = {row['file_id']:row for row in self.index.db.execute(
            'SELECT file_id,token,name FROM downloads WHERE file_id IS NOT NULL')}
        hits = []
        for row in self.index.search(query):
            source = mapping.get(row['id'])
            if source:
                hits.append(dict(row,id='d'+str(source['token']),name=Path(source['name']).name))
        return hits

    def original(self,token):
        row = self.index.db.execute('SELECT * FROM downloads WHERE token=? AND file_id IS NOT NULL',
                                    (token,)).fetchone()
        if row:
            try:
                data = self.read(row['name'],row['stamp'])
            except (OSError,ValueError):
                return None
            if hashlib.sha256(data).hexdigest()==row['hash']:
                return Path(row['name']).name,data

    def run(self):
        while True:
            self.busy = True
            try:
                self.scan()
            except Exception:
                logging.exception('Downloads scan failed')
            finally:
                self.busy = False
            time.sleep(5)
