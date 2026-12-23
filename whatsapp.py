"""Loopback bridge. Sender identity is supplied only by the authenticated bot."""
import hashlib
import re
import secrets

from engine import Index
from extraction import LIMIT, extract, read_upload


class WhatsAppStore:
    def __init__(self,state,downloads,model_folder,model=None):
        self.state,self.downloads = state,downloads
        self.model_folder,self.model = model_folder,model
        state.mkdir(mode=0o700,exist_ok=True)
        token = state/'token'
        if not token.exists():
            with token.open('x') as stream:
                token.chmod(0o600)
                stream.write(secrets.token_hex(32))
        self.token = token.read_text().strip()
        if len(self.token)!=64:
            raise ValueError('Invalid bridge token')
        self.indexes = {}
        self.watcher = None

    def handle(self,req,path,args):
        auth = req.headers.get('Authorization','')
        if not secrets.compare_digest(auth.encode(),('Bearer '+self.token).encode()):
            return req.send({'error':'Unauthorized'},401)
        sender = req.headers.get('X-Sender','')
        allow = self.state/'allowed'
        if not (re.fullmatch(r'[1-9][0-9]{6,14}',sender) and allow.is_file()
                and sender in allow.read_text().split()):
            return req.send({'error':'Sender not allowed'},403)
        # A separate route prevents shared commands from falling back to a private index.
        scope = sender
        if path.startswith('/api/whatsapp/groups/'):
            group = re.fullmatch(r'/api/whatsapp/groups/(meta-[a-f0-9]{64})/(download|search|files/[0-9]+)',path)
            if not group:
                return req.send({'error':'Invalid group route'},400)
            scope = 'group-'+group[1]
            path = '/api/whatsapp/'+group[2]
        if scope not in self.indexes:
            index = Index(self.state/(scope+'.sqlite3'),self.model_folder,self.model)
            index.db.execute('CREATE TABLE IF NOT EXISTS originals(id INTEGER PRIMARY KEY, hash TEXT)')
            self.indexes[scope] = index
        index = self.indexes[scope]
        folder = self.downloads/scope
        owner = self.state/'owner'
        personal = (scope==sender and self.watcher is not None and owner.is_file()
                    and owner.read_text().strip()==sender)
        if req.command=='POST' and path=='/api/whatsapp/download':
            name = args.get('name','')
            if (not name or len(name.encode())>200 or name.startswith('.') or
                    re.search(r'[/\\\x00-\x1f\x7f]',name)):
                raise ValueError('Invalid filename')
            data = read_upload(req)
            text = extract(name,data)
            digest = hashlib.sha256(data).hexdigest()
            target = folder/digest/name
            target.parent.mkdir(parents=True,mode=0o700,exist_ok=True)
            if any(p.is_symlink() for p in (self.downloads,folder,target.parent,target)):
                raise ValueError('Invalid storage location')
            if target.exists():
                if target.read_bytes()!=data:
                    raise ValueError('Stored copy has changed')
            else:
                with target.open('xb') as stream:
                    stream.write(data)
            ident = index.add(name,text,source_hash=digest)
            with index.db:
                index.db.execute('INSERT OR REPLACE INTO originals VALUES(?,?)',(ident,digest))
            return req.send({'id':ident,'name':name},201)
        if req.command=='GET' and path=='/api/whatsapp/search':
            query = args.get('q','').strip()
            if not query:
                raise ValueError('Enter a search')
            rows = index.search(query)
            if personal:
                rows.extend(self.watcher.search(query))
            return req.send({'results':rows[:5],'total':len(rows)})
        local = re.fullmatch(r'/api/whatsapp/files/d([0-9]{1,18})',path)
        if req.command=='GET' and personal and local:
            original = self.watcher.original(local[1])
            if original:
                name,data = original
                return req.send(data,mime='application/octet-stream',filename=name)
        match = re.fullmatch(r'/api/whatsapp/files/(\d+)',path)
        if req.command=='GET' and match:
            row = index.db.execute('SELECT name,hash FROM files JOIN originals USING(id) WHERE id=?',
                                   (match[1],)).fetchone()
            if row:
                name,digest = row
                target = folder/digest/name
                if target.is_file() and target.stat().st_size<=LIMIT:
                    data = target.read_bytes()
                    if hashlib.sha256(data).hexdigest()==digest:
                        return req.send(data,mime='application/octet-stream',filename=name)
        return req.send({'error':'Not found'},404)
