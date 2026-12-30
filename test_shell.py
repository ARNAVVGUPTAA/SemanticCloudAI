import unittest
from unittest.mock import Mock,patch
try:
    import shell_search as s
except ImportError:
    s = None


@unittest.skipUnless(s,'Requires system PyGObject')
class ShellTests(unittest.TestCase):
    def test_search(self):
        p=s.Provider()
        path=s.config.selected_folder()/'example.pdf'
        inv=Mock()
        job=Mock()
        job.result.return_value=[path]
        p.finish(job,inv,0)
        keys=inv.return_value.call_args.args[0].unpack()[0]
        self.assertEqual(len(keys),1)
        p.call(None,None,None,None,'GetResultMetas',s.GLib.Variant('(as)',(keys,)),inv)
        value=inv.return_value.call_args.args[0]
        self.assertEqual(value.unpack()[0][0]['name'],'example.pdf')
        with patch.object(s,'permitted',return_value=True),patch.object(s.Gio.AppInfo,'launch_default_for_uri_async') as launch:
            params=s.GLib.Variant('(sasu)',(keys[0],['example'],0))
            p.call(None,None,None,None,'ActivateResult',params,inv)
            self.assertEqual(launch.call_args.args[0],path.as_uri())
        s.GLib.source_remove(p.idle)

    def test_refine(self):
        p=s.Provider()
        first,second=Mock(),Mock()
        with patch.object(s,'lookup',return_value=[]):
            p.call(None,None,None,None,'GetInitialResultSet',s.GLib.Variant('(as)',(['grade'],)),first)
            p.call(None,None,None,None,'GetSubsearchResultSet',s.GLib.Variant('(asas)',([],['grade','card'])),second)
            self.assertEqual(first.return_value.call_args.args[0].unpack(),([],))
            s.GLib.timeout_add(500,p.loop.quit)
            p.loop.run()
            self.assertEqual(second.return_value.call_args.args[0].unpack(),([],))
        s.GLib.source_remove(p.idle)
