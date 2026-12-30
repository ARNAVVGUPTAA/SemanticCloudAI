"""Nautilus 4 extension. Read only the search editor inside Semantic Cloud."""
import concurrent.futures
import json
import os
import logging
import runpy
import subprocess
from pathlib import Path
import urllib.parse
import urllib.request

import gi
gi.require_version('Gtk', '4.0')
gi.require_version('Nautilus', '4.1')
from gi.repository import Gio, GLib, GObject, Gtk, Nautilus

CONFIG = runpy.run_path(str(Path(__file__).resolve().with_name('library_config.py')))
ROOT = Path.home() / 'Semantic Cloud'


def prop(obj, name):
    spec = obj.find_property(name) if isinstance(obj,GObject.Object) else None
    if spec and spec.flags & GObject.ParamFlags.READABLE:
        return obj.get_property(name)


def children(widget):
    child = widget.get_first_child()
    while child:
        if child.get_mapped() and not isinstance(child, Gtk.Popover):
            yield child
            yield from children(child)
        child = child.get_next_sibling()


def in_library(editor, slot, previous=False):
    query = prop(editor, 'query')
    for obj in (query, editor, slot):
        location = prop(obj, 'location')
        if isinstance(location, Gio.File) and location.get_path():
            return location.get_path() == str(ROOT)
    # A Nautilus search replaces the slot's physical location with a virtual URI.
    location = prop(slot,'location')
    return bool(previous and isinstance(location,Gio.File) and
                location.get_uri_scheme() in ('x-nautilus-search','search'))


def lookup(query):
    port = int(os.environ.get('PORT', '8765'))
    url = f'http://127.0.0.1:{port}/api/nautilus?' + urllib.parse.urlencode({'q':query})
    try:
        with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(url,timeout=8) as response:
            return json.load(response)['results']
    except OSError:
        # Keep model inference outside the Files process even without the HTTP server.
        project = Path(__file__).resolve().parent
        result = subprocess.run([project/'.venv/bin/python', project/'nautilus_cloud.py','lookup'],
                                input=query, capture_output=True, text=True, timeout=15, check=True)
        return json.loads(result.stdout)


class SemanticCloudSearch(GObject.GObject, Nautilus.MenuProvider):
    def __init__(self):
        super().__init__()
        self.worker = concurrent.futures.ThreadPoolExecutor(max_workers=1)
        self.anchor = self.popup = self.pending = None
        self.generation = 0
        self.text = ''
        GLib.timeout_add(180, self.poll)

    def get_background_items(self, current_folder):
        return []

    def get_file_items(self, files):
        return []

    def current(self):
        app = Gio.Application.get_default()
        window = app.get_active_window() if isinstance(app, Gtk.Application) else None
        if not window or not window.is_active():
            return None, ''
        focus = window.get_focus()
        editor = focus
        while editor and editor.__gtype__.name != 'NautilusQueryEditor':
            editor = editor.get_parent()
        slot = prop(window, 'active-slot')
        if not slot:
            slot = next((w for w in children(window)
                         if w.__gtype__.name=='NautilusWindowSlot' and prop(w,'active')), None)
        if not editor:
            if slot:
                location = prop(slot, 'location')
                if isinstance(location, Gio.File) and location.get_path():
                    slot._semantic_cloud_root = location.get_path() == str(ROOT)
            return None, ''
        previous = getattr(slot,'_semantic_cloud_root',False)
        if not in_library(editor,slot,previous):
            return None, ''
        if slot:
            slot._semantic_cloud_root = True
        field = focus if isinstance(focus,Gtk.Editable) else next(
            (w for w in children(editor) if isinstance(w,Gtk.Editable)), None)
        return (field,field.get_text().strip()) if field else (None,'')

    def clear(self):
        if self.popup:
            self.popup.popdown()
            self.popup.unparent()
            self.popup = None

    def poll(self):
        try:
            return self.check_entry()
        except Exception:
            if not getattr(self, 'reported', False):
                logging.exception('Semantic Cloud search field unavailable')
                self.reported = True
            return True

    def check_entry(self):
        anchor, text = self.current()
        if self.anchor == anchor and self.text == text:
            return True
        self.generation += 1
        self.clear()
        self.anchor,self.text = anchor,text
        if self.pending:
            self.pending.cancel()
        if text:
            generation = self.generation
            self.pending = self.worker.submit(lookup,text)
            self.pending.add_done_callback(lambda job:GLib.idle_add(self.display,generation,job))
        return True

    def display(self,generation,job):
        if generation!=self.generation or self.current()!=(self.anchor,self.text):
            return False
        try:
            paths = job.result()
            title = f'Semantic Cloud · {len(paths)} matches' if paths else 'No semantic matches'
        except Exception:
            paths,title = [],'Semantic Cloud unavailable · check server.py'
        popup = Gtk.Popover(autohide=False,has_arrow=False)
        popup.set_parent(self.anchor)
        box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL,spacing=4)
        box.append(Gtk.Label(label=title,xalign=0))
        if paths:
            scroll = Gtk.ScrolledWindow(min_content_width=350,max_content_height=310,
                                        propagate_natural_height=True)
            rows = Gtk.Box(orientation=Gtk.Orientation.VERTICAL)
            base = CONFIG['selected_folder']()
            for filename in paths:
                path = Path(filename)
                if not path.is_relative_to(base) or CONFIG['reserved'](path) or '..' in path.parts:
                    continue
                button = Gtk.Button(label=path.name,has_frame=False,focusable=False)
                button.set_tooltip_text(str(path))
                button.get_child().set_xalign(0)
                button.connect('clicked',self.open_file,path)
                rows.append(button)
            scroll.set_child(rows)
            box.append(scroll)
        popup.set_child(box)
        self.popup = popup
        popup.popup()
        return False

    def open_file(self,button,path):
        self.clear()
        if path.is_file() and path.resolve()==path:
            Gio.AppInfo.launch_default_for_uri_async(path.as_uri(),None,None,None)
