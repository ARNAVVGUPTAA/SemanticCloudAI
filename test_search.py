import io
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from engine import Index
import numpy as np
from server import Handler


class Tests(unittest.TestCase):
    def setUp(self):
        self.index = Index(':memory:',Path('no-model'))
        self.addCleanup(self.index.db.close)

    def request(self,method,path,body=b'',expected=200,host='localhost:8765',headers=''):
        line = f'{method} {path} HTTP/1.0\r\nHost: {host}\r\n{headers}Content-Length: {len(body)}\r\n\r\n'
        handler = Handler.__new__(Handler)
        handler.server = SimpleNamespace(server_port=8765,index=self.index,watcher=getattr(self,"watcher",None),whatsapp=getattr(self,"store",None))
        handler.rfile = io.BytesIO(line.encode()+body)
        handler.wfile = io.BytesIO()
        handler.log_request = lambda *args:None
        handler.handle()
        headers,raw = handler.wfile.getvalue().split(b'\r\n\r\n',1)
        self.assertEqual(int(headers.split()[1]),expected,raw)
        return json.loads(raw) if b'application/json' in headers else raw

    def test_api(self):
        self.assertIn(b'Find your files',self.request('GET','/'))
        self.request('GET','/api/status',expected=403,host='outside.test')
        self.request('POST','/api/files?name=x.exe',b'abc',400)
        for _ in range(2):
            self.assertEqual(self.request('POST','/api/files?name=Grant.md',b'Funding for university research',201),{'id':1})
        self.assertEqual(self.request('GET','/api/status')['files'],1)
        self.assertEqual(self.request('GET','/api/search?q=university+funding')['total'],1)
        self.assertEqual(self.request('GET','/api/search?q=grant&type=PDF')['total'],0)
        self.assertIn('Funding',self.request('GET','/api/files/1')['body'])
        self.request('POST','/api/files/1/star')
        self.assertEqual(self.request('GET','/api/search?starred=1')['total'],1)
        self.request('DELETE','/api/files/1')
        self.request('GET','/api/files/1',expected=404)
        self.assertEqual(self.request('GET','/api/search?q=grant')['total'],0)

    def test_search(self):
        self.index.add('bill_2025.txt','Invoice code 534 for a car')
        self.index.add('other.txt','Invoice code 535 for flights')
        for query in ('invoice 536','flight 534','the','*','"','car insurance','bill 2026'):
            self.assertFalse(self.index.search(query))
        for query in ('invoices automobile','invoice 534','bill 2025'):
            self.assertEqual([r['id'] for r in self.index.search(query)],[1])

    def test_vector_path(self):
        a,b = np.eye(2,384,dtype='float32')
        self.index.model = SimpleNamespace(chunks=lambda t:[b,a] if 'aid' in t else [b],
                                           encode=lambda q:a if 'funding' in q else (a+b*2)/np.sqrt(5))
        self.index.add('one.txt','Financial aid 2025')
        self.index.add('two.txt','Travel')
        self.assertEqual(self.index.search('funding')[0]['reason'],'Semantic')
        self.assertFalse(self.index.search('funding 2024'))
        self.index.remove(2)
        self.assertEqual(len(self.index.search('funding')),1)
        self.index.remove(1)
        self.assertFalse(self.index.search('funding'))

    @unittest.skipUnless(Path('model/model.onnx').exists(),'MiniLM download unavailable')
    def test_model(self):
        index = Index(':memory:',Path('model'))
        self.addCleanup(index.db.close)
        index.add('one.txt','University scholarship for visiting students')
        self.assertGreater(index.semantic('University scholarship for visiting students')[1],.98)
        self.assertFalse(index.search('automobile repair manual'))

    @unittest.skipUnless(Path('model/model.onnx').exists(),'MiniLM download unavailable')
    def test_tags(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'index.db'
            legacy = Index(path,Path('no-model'))
            ident = legacy.add('certificate.pdf','University of Example\n'
                'This is to certify that Alex is a bonafide student in first semester of 4-year B.TECH '
                'degree program during the academic year 2023-2024. BONAFIDE CERTIFICATE')
            legacy.db.execute('DROP TABLE labels')
            legacy.db.close()
            index = Index(path,Path('model'))
            index.add('admission.txt','University admission offer for undergraduate education for academic year 2023-2024')
            meta = index.get(ident)['metadata']
            self.assertEqual(meta['document_type'],'Bonafide certificate')
            self.assertEqual(meta['academic_year'],'2023–2024')
            self.assertEqual(meta['institution'],'University of Example')
            for text in ("proof that I'm currently studying at a university",'Proof of enrollment','Student verification'):
                self.assertEqual([r['id'] for r in index.search(text)],[ident])
            for text in ('proof that I teach at a university','proof of funding','proof of enrollment 2026'):
                self.assertFalse(index.search(text))
            index.remove(ident)
            self.assertFalse(index.search('Proof of enrollment'))
            index.db.close()

    def test_folder_paths(self):
        for sub in ('first','second'):
            path = '/api/files?name=My%20folder%2F'+sub+'%2Freport.txt'
            self.request('POST',path,b'Identical content',201)
            self.request('POST',path,b'Identical content',201)
        results = self.request('GET','/api/search?q=report')['results']
        self.assertEqual({r['name'] for r in results},
                         {'My folder/first/report.txt','My folder/second/report.txt'})
        self.assertEqual(len(results),2)
        self.request('POST','/api/files?name=..%2Freport.txt',b'example',400)

    def test_grade_card_search(self):
        noisy = 'Name: Alex\nCourse Code\nSemester: FIFTHUR\nSemester Grade Point Average (SGPA)'
        expected = self.index.add('docs/5sem_gc.pdf',noisy)
        self.index.add('docs/sem5-gc.pdf',noisy.replace('Alex','Robin'))
        self.index.add('docs/5sem_other.pdf','Grade card Name: Alex Semester: Sixth')
        self.index.add('docs/5sem_notes.pdf','Alex fifth semester course notes')
        for query in ('5th semester grade card alex','alex fifth semester marksheet',
                      'semester 5 gradecard alex','5sem grade card alex'):
            self.assertEqual([r['id'] for r in self.index.search(query)],[expected])
        self.assertFalse(self.index.search('7th semester grade card alex'))
        self.assertFalse(self.index.search('5th semester grade card alex',starred=True))
        self.assertEqual(self.index.get(expected)['metadata']['semester'],5)

    def test_chat_and_typos(self):
        target = self.index.add('doc123.pdf','Grade Card Alex Semester: Fifth')
        self.index.add('doc124.pdf','Grade Card Blair Semester: Fifth')
        self.index.add('doc125.pdf','Grade Card Alex Semester: Sixth')
        for query in ("send me alex's 5th semster grdae crad pls",
                      'that fifth sem marksheet alex sent me on whatsapp',
                      'alxe 5th sem result','can you get me alex 5th sem marks again',
                      'get me that fifht semestr grad card alex'):
            self.assertEqual([r['id'] for r in self.index.search(query)],[target],query)
        self.assertFalse(self.index.search('alxe 7th sem grades'))
        self.assertFalse(self.index.search('alex 5th sem grades 2026'))
        self.assertFalse(self.index.search('alex 5th sem grades',starred=True))

    def test_typo_vocabulary(self):
        self.assertFalse(self.index.search('reciept'))
        ident = self.index.add('scan.txt','Harper payment receipt TX540')
        row = self.index.search('show me that paymnt reciept TX540')[0]
        self.assertEqual(row['corrections'],{'paymnt':'payment','reciept':'receipt'})
        self.assertFalse(self.index.search('reciept TX541'))
        self.assertEqual(self.index.search('harpr')[0]['id'],ident)
        self.index.add('other.txt','Harpor')
        self.assertFalse(self.index.search('harpr'))
        self.index.remove(ident)
        self.assertEqual(self.index.search('harpr')[0]['name'],'other.txt')

    def test_scan_quality(self):
        from scan import fragmented, reading_order, suppress_background
        self.assertTrue(fragmented('CHNO\nECHN\nTECHN\n'*10))
        self.assertFalse(fragmented('Course Code\nMEC501\nA\n4.0\n'*20))
        def line(x,y,text):
            return ([[x,y],[x+20,y],[x+20,y+10],[x,y+10]],text,.99)
        self.assertEqual(reading_order([line(100,2,'Fifth'),line(0,0,'Semester'),
                                        line(0,20,'Session')]),'Semester   Fifth\nSession')
        import importlib.util
        if importlib.util.find_spec('cv2'):
            paper=np.full((100,100),210,dtype=np.uint8)
            paper[40,30]=175
            paper[40,50]=40
            clean=suppress_background(paper)
            self.assertEqual(clean[40,30],255)
            self.assertEqual(clean[40,50],0)

    def test_fragmented_pdf(self):
        try:
            import pymupdf
        except ImportError:
            self.skipTest('PyMuPDF unavailable')
        from unittest.mock import patch
        from extraction import extract
        with pymupdf.open() as pdf:
            pdf.new_page().insert_text((50,50),'CHNO\nECHN\n'*12)
            pdf.new_page().insert_text((50,50),'Clean native text')
            data=pdf.tobytes()
        with patch('extraction.ocr'),patch('extraction.scan_page',return_value='Grade card') as scan:
            self.assertEqual(extract('test.pdf',data).split(),['Grade','card','Clean','native','text'])
            scan.assert_called_once()

    def test_document_role(self):
        record = 'University of Example\nACADEMIC TRANSCRIPT\nName: Alex Lee\nSemester 1\nCredits 24'
        self.index.add('tracker.md','Alex university checklist\n- [ ] Transcript')
        self.index.add('request.pdf','Application form\nTranscript\nName: Alex Lee\nSemester 1')
        self.index.add('application.pdf','Admissions application\n'+('Section\n'*15)+record)
        other = self.index.add('scan.pdf',record.replace('Alex Lee','BLAIRWONG'))
        self.assertFalse(self.index.search('alex transcript'))
        target = self.index.add('doc.pdf',record)
        for q in ['alex transcript','alxe transcrpit','send me alex’s academic transcript']:
            self.assertEqual([r['id'] for r in self.index.search(q)],[target])
        self.assertEqual([r['id'] for r in self.index.search('blair transcript')],[other])
        self.assertFalse(self.index.search('alex transcript 2028'))
        self.assertFalse(self.index.search('alex transcript',starred=True))
        self.assertTrue(self.index.search('alex transcript checklist'))

    def test_transcript_request(self):
        self.index.add('tasks.md','Alex needs to send a request for transcript')
        form = self.index.add('form.pdf','Transcript request form\nName: Alex\nStudent ID: 123')
        self.assertFalse(self.index.search('alex transcript'))
        self.assertEqual([r['id'] for r in self.index.search('alex transcript application')],[form])

    def test_whatsapp(self):
        import tempfile
        from whatsapp import WhatsAppStore
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.store = WhatsAppStore(root/'private',root/'Downloads',root/'no-model')
            (root/'private'/'allowed').write_text('15550000001\n15550000002')
            def call(number,method,path,data=b'',expected=200):
                headers = f'Authorization: Bearer {self.store.token}\r\nX-Sender: {number}\r\n'
                return self.request(method,'/api/whatsapp/'+path,data,expected,headers=headers)
            a,b='15550000001','15550000002'
            self.request('GET','/api/whatsapp/search?q=invoice',expected=401)
            call('15550000003','GET','search?q=invoice',expected=403)
            call(a,'POST','download?name=..%2Foutside.txt',b'x',400)
            doc = b'Invoice for travel\n'
            for _ in range(2):
                self.assertEqual(call(a,'POST','download?name=a.txt',doc,201)['id'],1)
            self.assertEqual(call(a,'GET','search?q=invoice')['total'],1)
            self.assertEqual(call(b,'GET','search?q=invoice')['total'],0)
            call(b,'GET','files/1',expected=404)
            call(b,'POST','download?name=a.txt',b'Other text',201)
            self.assertEqual(call(b,'GET','files/1'),b'Other text')
            self.assertEqual(call(a,'GET','files/1'),doc)
            self.assertFalse(self.index.search('invoice'))
            group = 'groups/meta-'+'a'*64+'/'
            call(a,'GET',group+'files/1',expected=404)
            call(a,'POST',group+'download?name=shared.txt',b'Shared agenda',201)
            self.assertEqual(call(b,'GET',group+'files/1'),b'Shared agenda')
            self.assertEqual(call(b,'GET',group+'search?q=agenda')['total'],1)
            self.assertEqual(call(a,'GET',group+'search?q=invoice')['total'],0)
            self.assertEqual(call(a,'GET','search?q=agenda')['total'],0)
            call(b,'GET','groups/meta-'+'b'*64+'/files/1',expected=404)
            call(b,'GET','groups/../files/1',expected=400)
            call('15550000003','GET',group+'files/1',expected=403)
            import threading
            from downloads import Downloads
            laptop = root/'laptop'/'Downloads'
            laptop.mkdir(parents=True)
            (laptop/'owner.txt').write_bytes(b'owner confidential')
            (root/'private'/'owner').write_text(a)
            self.store.watcher=Downloads(self.index,laptop,threading.RLock())
            self.store.watcher.scan()
            self.store.watcher.scan()
            hit=call(a,'GET','search?q=confidential')['results'][0]
            self.assertEqual(call(a,'GET','files/'+hit['id']),b'owner confidential')
            self.assertEqual(call(b,'GET','search?q=confidential')['total'],0)
            call(b,'GET','files/'+hit['id'],expected=404)
            self.assertEqual(call(a,'GET',group+'search?q=confidential')['total'],0)
            call(a,'GET',group+'files/'+hit['id'],expected=400)
            saved = next((root/'Downloads'/a).glob('*/a.txt'))
            self.assertEqual(saved.read_bytes(),doc)
            saved.write_bytes(b'changed')
            call(a,'GET','files/1',expected=404)
            for index in self.store.indexes.values():
                index.db.close()

    def test_downloads(self):
        import threading,tempfile
        from unittest.mock import patch
        from downloads import Downloads
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)/'Downloads'
            root.mkdir()
            (root/'Semantic Cloud').mkdir()
            (root/'Semantic Cloud'/'other.txt').write_text('secret')
            (root/'hidden.txt').symlink_to(root/'Semantic Cloud'/'other.txt')
            file = root/'old.txt'
            file.write_text('existing content')
            ident = self.index.add('Downloads/old.txt','existing content')
            self.index.star(ident)
            watcher = Downloads(self.index,root,threading.RLock())
            with patch.object(self.index,'embed',side_effect=AssertionError('re-embedded')):
                watcher.scan()
                watcher.scan()
                hit = watcher.search('existing')[0]
                self.assertTrue(hit['starred'])
                self.assertEqual(watcher.original(hit['id'][1:])[1],file.read_bytes())
                self.assertEqual(self.index.status()['files'],1)
                with patch('downloads.extract',side_effect=AssertionError('re-extracted')):
                    watcher.scan()
                    self.assertEqual(watcher.status()['failed'],0)
            file.write_text('updated contents')
            self.assertIsNone(watcher.original(hit['id'][1:]))
            watcher.scan()
            watcher.scan()
            self.assertEqual(self.index.get(ident)['body'],'updated contents')
            self.assertTrue(watcher.search('updated')[0]['starred'])
            self.assertFalse(watcher.search('existing'))
            self.assertIsNone(watcher.original(hit['id'][1:]))
            file.unlink()
            watcher.scan()
            self.assertIsNone(self.index.get(ident))
            file.write_text('new download')
            watcher.scan()
            watcher.scan()
            self.assertTrue(watcher.search('download'))
            self.index.remove(self.index.search('download')[0]['id'])
            watcher.scan()
            self.assertFalse(watcher.search('download'))

    def test_nautilus(self):
        import os,tempfile
        from unittest.mock import patch
        import nautilus_cloud as nc
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {
                'HOME':tmp,'XDG_CONFIG_HOME':tmp+'/config','XDG_DATA_HOME':tmp+'/data'}):
            home = Path(tmp)
            cfg = patch('library_config.CONFIG',home/'.semantic-cloud.json')
            cfg.start()
            self.addCleanup(cfg.stop)
            db = self.index.db
            db.execute('CREATE TABLE downloads(file_id INTEGER,name TEXT)')
            for i,sub in enumerate(('one','two'),1):
                name=f'Downloads/{sub}/paper.txt'
                path=home/name
                path.parent.mkdir(parents=True)
                path.write_text(sub)
                db.execute('INSERT INTO downloads VALUES (?,?)',(i,name))
            self.watcher=True
            self.index.add('one.txt','travel receipt')
            self.index.add('two.txt','grade card')
            self.assertEqual(self.request('GET','/api/nautilus?q=receipt')['results'],
                             [str(home/'Downloads/one/paper.txt')])
            nc.install(db)
            nc.install(db)
            folder=nc.library()
            self.assertEqual(len(list(folder.glob('*.txt'))),2)
            self.assertEqual((home/'config/gtk-3.0/bookmarks').read_text().count('file://'),1)
            self.assertTrue(os.access(home/'data/nautilus/scripts'/nc.SCRIPT,os.X_OK))
            self.assertTrue((home/'data/nautilus-python/extensions/semantic_cloud_search.py').is_file())
            with patch('urllib.request.build_opener') as opener:
                opener.return_value.open.return_value=io.BytesIO(b'{"results":[{"id":2},{"id":1}]}')
                result=nc.search(db,'academic paper')
                self.assertEqual((result/'0001 · paper.txt').read_text(),'two')
            (folder/'keep.txt').write_text('mine')
            db.execute('DELETE FROM downloads')
            nc.refresh(db)
            self.assertEqual(list(folder.glob('*.txt')),[folder/'keep.txt'])
            self.assertTrue(path.exists())

    def test_user_folder(self):
        import tempfile,threading
        from unittest.mock import patch
        import library_config as cfg
        from downloads import Downloads
        from nautilus_cloud import sources
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            folder = home/'somewhere'/'My documents'
            folder.mkdir(parents=True)
            doc = folder/'invoice.txt'
            doc.write_text('travel invoice')
            with patch.object(cfg,'CONFIG',home/'settings.json'),patch('builtins.input',return_value=str(folder)):
                cfg.configure()
                self.assertEqual(cfg.selected_folder(),folder)
                watcher = Downloads(self.index,folder,threading.RLock())
                with patch('nautilus_cloud.installed',return_value=False):
                    watcher.scan()
                    watcher.scan()
                self.assertEqual(list(sources(self.index.db,home)),[doc])
                self.assertEqual(watcher.search('invoice')[0]['name'],doc.name)
                first=cfg.database()
                cfg.configure(home/'somewhere')
                self.assertNotEqual(first,cfg.database())
                with self.assertRaises(ValueError):
                    cfg.configure(home/'absent')
