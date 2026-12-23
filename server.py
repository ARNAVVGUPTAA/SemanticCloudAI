import json
import mimetypes
import os
import re
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import library_config as config
from urllib.parse import parse_qs, urlsplit, quote

from engine import Index
from extraction import extract, read_upload
from whatsapp import WhatsAppStore
from downloads import Downloads

ROOT = Path(__file__).resolve().parent


class Handler(BaseHTTPRequestHandler):
    timeout = 30

    def log_request(self, code='-', size='-'):
        self.log_message('%s %s %s',self.command,urlsplit(self.path).path,code)

    lock = threading.RLock()

    def send(self, data, code=200, mime='application/json',filename=None):
        if isinstance(data, bytes):
            body = data
        else:
            body = json.dumps(data).encode()
        self.send_response(code)
        if filename:
            self.send_header('X-Filename',quote(filename,safe=''))
        self.send_header('Content-Type', mime)
        self.send_header('Content-Length', str(len(body)))
        self.send_header('Cache-Control', 'no-store')
        self.send_header('X-Content-Type-Options', 'nosniff')
        self.send_header('Content-Security-Policy', "default-src 'self'; frame-ancestors 'none'")
        self.end_headers()
        self.wfile.write(body)

    def handle_request(self):
        host = self.headers.get('Host')
        if host not in {f'{h}:{self.server.server_port}' for h in ('localhost','127.0.0.1')} or self.headers.get('Origin', 'http://'+host) != 'http://'+host:
            return self.send({'error':'Local requests only'},403)
        path, query = urlsplit(self.path).path, parse_qs(urlsplit(self.path).query)
        args = {k:v[0] for k,v in query.items()}
        method = self.command
        if path.startswith('/api/whatsapp/'):
            return self.server.whatsapp.handle(self,path,args)
        index = self.server.index
        if method == 'GET':
            if path in ('/', '/style.css', '/app.js'):
                file = ROOT/'web'/('index.html' if path=='/' else path[1:])
                return self.send(file.read_bytes(), mime=mimetypes.guess_type(file)[0])
            if path == '/api/status':
                result = index.status()
                if getattr(self.server,'watcher',None):
                    result['downloads'] = self.server.watcher.status()
                return self.send(result)
            if path == '/api/nautilus':
                from nautilus_cloud import sources
                query = args.get('q','').strip()
                results = index.search(query) if query else []
                ids = [item['id'] for item in results]
                files = list(sources(index.db,Path.home(),ids)) if ids and getattr(self.server,'watcher',None) else []
                return self.send({'results':[str(file) for file in files]})
            if path == '/api/search':
                start = time.perf_counter()
                results = index.search(args.get('q',''),args.get('type',''),args.get('starred')=='1')
                return self.send(dict(results=results,total=len(results),ms=round(1000*(time.perf_counter()-start),2)))
        if method == 'POST' and path == '/api/files':
            name = args.get('name','')
            # Browser folder uploads supply a relative display path, never a disk location.
            if any(part in ('', '.', '..') for part in name.split('/')) or '\x00' in name:
                raise ValueError('Invalid relative file name')
            body = extract(name,read_upload(self))
            return self.send({'id':index.add(name,body)},201)
        match = re.fullmatch(r'/api/files/(\d+)(/star)?', path)
        if match:
            action = {( 'GET',None):'get',('DELETE',None):'remove',('POST','/star'):'star'}.get((method,match[2]))
            if action:
                result = getattr(index,action)(int(match[1]))
                if result is not None:
                    return self.send(result)
        self.send({'error':'Not found'},404)

    def do_GET(self):
        try:
            with self.lock:
                self.handle_request()
        except (ValueError,UnicodeError) as exc:
            self.send({'error':str(exc)},400)
        except Exception as exc:
            self.send({'error':str(exc)},500)

    do_DELETE = do_POST = do_GET


if __name__ == '__main__':
    os.umask(0o077)
    if (not config.CONFIG.exists() and not config.database().exists()
            and os.getenv('WATCH_DOWNLOADS','1')!='0'):
        config.configure()
    server = ThreadingHTTPServer(('127.0.0.1',int(os.getenv('PORT',8765))),Handler)
    server.index = Index(config.database(),ROOT/'model')
    server.whatsapp = WhatsAppStore(ROOT/'.whatsapp',Path.home()/'Downloads'/'Semantic Cloud',
                                    ROOT/'model',server.index.model)
    if os.getenv('WATCH_DOWNLOADS','1')!='0':
        server.watcher = Downloads(server.index,config.selected_folder(),Handler.lock)
        server.whatsapp.watcher = server.watcher
        threading.Thread(target=server.watcher.run,name='downloads',daemon=True).start()
    print('http://127.0.0.1:%d'%server.server_port,server.index.status(),flush=True)
    server.serve_forever()
