"""Run with system Python to exercise the installed GTK bindings."""
import unittest

try:
    import native_search as ns
except (ImportError, ValueError):
    ns = None


@unittest.skipUnless(ns, 'Requires GNOME Files and PyGObject')
class NativeSearchTests(unittest.TestCase):
    def test_write_only_location(self):
        class Editor(ns.GObject.Object):
            location = ns.GObject.Property(type=ns.Gio.File, flags=ns.GObject.ParamFlags.WRITABLE)

        class Slot(ns.GObject.Object):
            location = ns.GObject.Property(type=ns.Gio.File)

        editor = Editor()
        self.assertIsNone(ns.prop(editor,'location'))
        slot = Slot(location=ns.Gio.File.new_for_path(str(ns.ROOT)))
        self.assertTrue(ns.in_library(editor,slot))
        slot.props.location = ns.Gio.File.new_for_uri('x-nautilus-search:///example')
        self.assertTrue(ns.in_library(editor,slot,True))
        self.assertFalse(ns.in_library(editor,slot,False))
        slot.props.location = ns.Gio.File.new_for_path('/tmp')
        self.assertFalse(ns.in_library(editor,slot,True))
