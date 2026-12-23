"""GNOME Shell SearchProvider2 adapter for the local document index."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import library_config as config
import subprocess
import sys
import urllib.parse
import urllib.request

from gi.repository import GLib, Gio

ROOT = Path(__file__).resolve().parent
HOME = Path.home()
BUS = 'io.github.SemanticCloud.SearchProvider'
OBJECT = '/' + BUS.replace('.', '/')
INTERFACE = 'org.gnome.Shell.SearchProvider2'
XML = Path('/usr/share/dbus-1/interfaces/org.gnome.ShellSearchProvider2.xml')
TYPES = {'.pdf','.txt','.md','.png','.jpeg','.jpg'}


def permitted(path):
    base = config.selected_folder()
    return (not config.reserved(path) and path.is_relative_to(base) and not path.is_relative_to(base/'Semantic Cloud')
            and path.suffix.lower() in TYPES and path.is_file() and path.resolve()==path)


def lookup(query):
    if not 3 <= len(query) <= 500:
        return []
    port = int(os.getenv('PORT','8765'))
    url = f'http://127.0.0.1:{port}/api/nautilus?' + urllib.parse.urlencode({'q':query})
    try:
        with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(url,timeout=3) as response:
            names = json.load(response)['results']
    except OSError:
        # Short-lived fallback releases the model when the search completes.
        result = subprocess.run([ROOT/'.venv/bin/python',ROOT/'nautilus_cloud.py','lookup'],
                                input=query,text=True,capture_output=True,check=True,timeout=12)
        names = json.loads(result.stdout)
    return [p for p in map(Path,names) if permitted(p)]


def metadata(key,path):
    mime = Gio.content_type_guess(path.name,None)[0]
    icon = Gio.content_type_get_icon(mime)
    return {'id':GLib.Variant('s',key),'name':GLib.Variant('s',path.name),
            'description':GLib.Variant('s',str(path.parent.relative_to(config.selected_folder().parent))),
            'icon':icon.serialize()}


class Provider:
    def __init__(self):
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.paths = {}
        self.serial = 0
        self.timer = None
        self.last_job = None
        self.loop = GLib.MainLoop()
        self.idle = None

    def reset_idle(self):
        if self.idle:
            GLib.source_remove(self.idle)
        self.idle = GLib.timeout_add_seconds(60,self.loop.quit)

    def remember(self,paths):
        keys = []
        for path in paths[:10]:
            key = hashlib.sha256(os.fsencode(path)).hexdigest()
            self.paths.pop(key,None)
            self.paths[key] = path
            keys.append(key)
        while len(self.paths)>100:
            del self.paths[next(iter(self.paths))]
        return keys

    def call(self,connection,sender,object_path,interface,method,params,inv):
        self.reset_idle()
        args = params.unpack()
        if method=='GetResultMetas':
            metas = [metadata(k,self.paths[k]) for k in args[0] if k in self.paths]
            inv.return_value(GLib.Variant('(aa{sv})',(metas,)))
        elif method=='ActivateResult':
            path = self.paths.get(args[0])
            if path and permitted(path):
                Gio.AppInfo.launch_default_for_uri_async(path.as_uri(),None,None,None)
            inv.return_value(None)
        elif method=='LaunchSearch':
            self.run(' '.join(args[0]),None,None)
            inv.return_value(None)
        elif method in ('GetInitialResultSet','GetSubsearchResultSet'):
            self.serial += 1
            if self.last_job is not None:
                self.last_job.cancel()
            if self.timer:
                source,old = self.timer
                GLib.source_remove(source)
                old.return_value(GLib.Variant('(as)',([],)))
            query = ' '.join(args[-1]).strip()
            self.timer = (GLib.timeout_add(140,self.run,query,inv,self.serial),inv)
        else:
            inv.return_dbus_error(BUS+'.UnknownMethod','Unknown method')

    def run(self,query,inv,serial):
        if inv is not None:
            self.timer = None
        job = self.pool.submit(lookup,query)
        if inv is not None:
            self.last_job = job
        job.add_done_callback(lambda f:GLib.idle_add(self.finish,f,inv,serial))
        return False

    def finish(self,job,inv,serial):
        try:
            paths = job.result()
        except Exception as exc:
            print('Search failed',type(exc).__name__,file=sys.stderr)
            paths = []
        if inv is not None:
            keys = self.remember(paths) if serial==self.serial else []
            inv.return_value(GLib.Variant('(as)',(keys,)))
        elif paths:
            from nautilus_cloud import library, installed, sync
            if installed():
                folder = library()/'Search results'
                sync(folder,paths,ranked=True)
                Gio.AppInfo.launch_default_for_uri_async(folder.as_uri(),None,None,None)
        return False

    def serve(self):
        node = Gio.DBusNodeInfo.new_for_xml(XML.read_text())
        def acquired(bus,name):
            bus.register_object(OBJECT,node.lookup_interface(INTERFACE),self.call,None,None)
        Gio.bus_own_name(Gio.BusType.SESSION,BUS,Gio.BusNameOwnerFlags.NONE,
                         acquired,None,lambda *_:self.loop.quit())
        self.reset_idle()
        self.loop.run()


if __name__=='__main__':
    if sys.argv[1:]==['--check']:
        print('GNOME search interface:',Gio.DBusNodeInfo.new_for_xml(XML.read_text()).interfaces[0].name)
        print('Matches:',len(lookup(' '.join(input().split()))))
    else:
        Provider().serve()
