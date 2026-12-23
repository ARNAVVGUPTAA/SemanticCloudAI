"""SQLite indexing, hybrid retrieval and document ranking."""
import json
import hashlib
import os
import re
import sqlite3
from pathlib import Path

os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import numpy as np
from query import normalize
from encoder import MiniLM
from metadata import (Tagger, academic_fields, SEMESTER, GRADE_CARD, semester_number,
                      transcript_fields, TRANSCRIPT, TRANSCRIPT_FORM, REFERENCE)


# Small offline vocabulary for conservative lexical expansion.
GROUPS = ['invoice invoices','stipend stipends','scholarship scholarships',
          'salary salaries',
          'agreement agreements','contract contracts','resume cv','passport passports',
          'receipt receipts','flight flights','university universities',
          'purchase purchases','tax taxes','car automobile',
          'doctor physician','payment payments','meeting meetings']
ALIASES = {word:group.split() for group in GROUPS for word in group.split()}
STOP = set('a an and are at by can document documents file files find for from i in is me my of on or please show that the to was where with'.split())


def terms(text):
    return re.findall(r'[^\W_]+',text.lower())


def clause(words,expand=False):
    return ' AND '.join('('+' OR '.join('"'+token+'"' for token in
        (ALIASES.get(word,[word]) if expand else [word]))+')' for word in words)


class Index:
    def __init__(self,path,folder,shared_model=None):
        self.db = sqlite3.connect(path,check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.db.executescript("""
        CREATE TABLE IF NOT EXISTS files(id INTEGER PRIMARY KEY,name TEXT,body TEXT,
            type TEXT,starred INTEGER DEFAULT 0,digest TEXT UNIQUE);
        CREATE VIRTUAL TABLE IF NOT EXISTS keywords USING fts5(name,body);
        CREATE VIRTUAL TABLE IF NOT EXISTS lexicon USING fts5vocab(keywords,row);
        CREATE TABLE IF NOT EXISTS vectors(file_id INTEGER,embedding BLOB);
        CREATE VIRTUAL TABLE IF NOT EXISTS labels USING fts5(tags, metadata UNINDEXED, version UNINDEXED);
        CREATE INDEX IF NOT EXISTS vector_files ON vectors(file_id);
        CREATE TABLE IF NOT EXISTS config(model TEXT);
        """)
        self.model = None
        self.threshold = float(os.getenv('MIN_SCORE','0.68'))
        if (folder/'model.onnx').is_file():
            self.model = shared_model or MiniLM(folder)
            fingerprint = hashlib.sha256()
            for file in ('model.onnx','tokenizer.json'):
                with (folder/file).open('rb') as stream:
                    for block in iter(lambda:stream.read(65536),b''):
                        fingerprint.update(block)
            key = fingerprint.hexdigest()
            if not self.db.execute('SELECT 1 FROM config WHERE model=?',(key,)).fetchone():
                with self.db:
                    self.db.execute('DELETE FROM vectors')
                    for row in self.db.execute('SELECT id,body FROM files'):
                        self.embed(*row)
                    self.db.execute('DELETE FROM config')
                    self.db.execute('INSERT INTO config VALUES(?)',(key,))
        self.matrix = None
        self.vocabulary = None
        self.tagger = Tagger(self.model)
        self.version = '3:' + (key if self.model else 'keyword')
        with self.db:
            for ident,name,body in self.db.execute('SELECT id,name,body FROM files WHERE id NOT IN (SELECT rowid FROM labels WHERE version=?)',(self.version,)):
                self.tag(ident,name,body)

    def tag(self,ident,name,body):
        vectors = self.db.execute('SELECT embedding FROM vectors WHERE file_id=?',(ident,))
        metadata = self.tagger.extract(body,vectors)
        record = transcript_fields(body)
        if record:
            metadata.update(record)
            metadata['tags'].append(record['document_type'])
        else:
            metadata.update(academic_fields(name,body))
        if metadata.get('document_type')=='Grade card':
            metadata['tags'].extend(['Grade card','Mark sheet'])
        tags = ' '.join(metadata['tags'])
        if 'semester' in metadata:
            tags += ' semester ' + str(metadata['semester'])
        self.db.execute('INSERT OR REPLACE INTO labels(rowid,tags,metadata,version) VALUES(?,?,?,?)',
                        (ident,tags,json.dumps(metadata),self.version))

    def embed(self,ident,text):
        if self.model:
            for vector in self.model.chunks(text):
                packed = np.rint(vector*127/max(np.abs(vector).max(),1e-9)).astype('int8')
                self.db.execute('INSERT INTO vectors VALUES(?,?)',(ident,packed.tobytes()))
        self.matrix = None

    def add(self,name,body,source_hash=None):
        digest = hashlib.sha256((name+'\0'+(source_hash or body)).encode()).hexdigest()
        existing = self.db.execute('SELECT id FROM files WHERE digest=?',(digest,)).fetchone()
        if existing:
            return existing[0]
        with self.db:
            ident = self.db.execute('INSERT INTO files(name,body,type,digest) VALUES(?,?,?,?)',
                (name,body,Path(name).suffix[1:].upper(),digest)).lastrowid
            self.db.execute('INSERT INTO keywords(rowid,name,body) VALUES(?,?,?)',(ident,name,body))
            self.vocabulary = None
            self.embed(ident,body)
            self.tag(ident,name,body)
            if not self.model:
                self.db.execute('DELETE FROM config')
        return ident

    def replace_text(self,ident,name,body):
        """Refresh one monitored record in the caller's transaction."""
        digest = hashlib.sha256((name+'\0'+body).encode()).hexdigest()
        self.db.execute('UPDATE files SET body=?,digest=? WHERE id=? AND name=?',
                        (body,digest,ident,name))
        self.db.execute('UPDATE keywords SET body=? WHERE rowid=?',(body,ident))
        self.db.execute('DELETE FROM vectors WHERE file_id=?',(ident,))
        self.vocabulary = None
        self.embed(ident,body)
        self.tag(ident,name,body)
        if not self.model:
            self.db.execute('DELETE FROM config')

    def get(self,ident):
        row = self.db.execute('SELECT id,name,body FROM files WHERE id=?',(ident,)).fetchone()
        if row:
            metadata = self.db.execute('SELECT metadata FROM labels WHERE rowid=?',(ident,)).fetchone()[0]
            return dict(row,metadata=json.loads(metadata))

    def star(self,ident):
        with self.db:
            row = self.db.execute('UPDATE files SET starred=1-starred WHERE id=? RETURNING starred',(ident,)).fetchone()
        return dict(row) if row else None

    def remove(self,ident):
        with self.db:
            if not self.db.execute('DELETE FROM files WHERE id=?',(ident,)).rowcount:
                return None
            self.db.execute('DELETE FROM labels WHERE rowid=?',(ident,))
            self.db.execute('DELETE FROM keywords WHERE rowid=?',(ident,))
            self.db.execute('DELETE FROM vectors WHERE file_id=?',(ident,))
            self.matrix = None
            self.vocabulary = None
        return {'removed':ident}

    def status(self):
        return dict(encoder='MiniLM-L6-v2 INT8' if self.model else 'FTS5 + vocabulary only',
                    min_cosine=self.threshold,files=self.db.execute('SELECT count(*) FROM files').fetchone()[0],
                    chunks=self.db.execute('SELECT count(*) FROM vectors').fetchone()[0])

    def semantic(self,query):
        if self.matrix is None:
            n = self.db.execute('SELECT count(*) FROM vectors').fetchone()[0]
            self.matrix = np.empty((n,384),dtype='int8')
            self.ids = np.empty(n,dtype=np.int64)
            self.norms = np.empty(n,dtype=np.float32)
            for i,(ident,blob) in enumerate(self.db.execute('SELECT * FROM vectors')):
                self.ids[i] = ident
                self.matrix[i] = np.frombuffer(blob,dtype='int8')
                self.norms[i] = max(1,np.linalg.norm(self.matrix[i].astype('float32')))
        vec = self.model.encode(query)
        scores = {}
        for start in range(0,len(self.ids),2048):
            batch = slice(start,start+2048)
            similarities = (self.matrix[batch] @ vec)/self.norms[batch]
            for i in np.flatnonzero(similarities>=self.threshold):
                ident = int(self.ids[start+i])
                scores[ident] = max(scores.get(ident,-1),float(similarities[i]))
        return scores

    def search(self,query,kind='',starred=False):
        query = query.strip()
        if len(query)>500:
            raise ValueError('Search is limited to 500 characters')
        if not query:
            return self._search(query,kind,starred)
        if self.vocabulary is None:
            self.vocabulary = {term for (term,) in self.db.execute(
                'SELECT term FROM lexicon WHERE length(term) BETWEEN 3 AND 25')
                if term.isascii() and term.isalpha()}
        cleaned,changes = normalize(query,self.vocabulary,STOP)
        results = self._search(cleaned,kind,starred)
        if changes:
            for row in results:
                row['corrections'] = changes
        return results

    def _search(self,query,kind,starred):
        filters,values = [],[]
        if starred:
            filters.append('starred=1')
        if kind=='Images':
            filters.append("type IN ('JPG','JPEG','PNG')")
        elif kind:
            filters.append('type=?')
            values.append(kind)
        sql = 'SELECT id,name,type,starred FROM files'
        if not query:
            where = ' WHERE '+' AND '.join(filters) if filters else ''
            return [dict(r) for r in self.db.execute(sql+where+' ORDER BY id DESC',values)]
        words = list(dict.fromkeys(w for w in terms(query) if w not in STOP))
        if len(terms(query)) == 1 and words and len(words[0]) == 1 and not words[0].isdigit():
            return []
        if not words or len(words)>64:
            return []
        def matches(tokens,expand=False):
            return [r[0] for r in self.db.execute(
                'SELECT rowid FROM keywords WHERE keywords MATCH ? ORDER BY bm25(keywords,5,1),rowid',
                (clause(tokens,expand),))]
        # Combine structured metadata with remaining literal terms in the original index.
        semesters = {semester_number(m) for m in SEMESTER.finditer(query)}
        grade = GRADE_CARD.search(query)
        form = TRANSCRIPT_FORM.search(query)
        if TRANSCRIPT.search(query) and (form or not REFERENCE.search(query)):
            # Keep name and ID constraints even when the type matches exactly.
            role = 'Transcript request form' if form else 'Academic transcript'
            remainder = TRANSCRIPT_FORM.sub(' ',TRANSCRIPT.sub(' ',query))
            literals = [w for w in terms(remainder) if w not in STOP]
            ranked = {}
            semantic = {}
            for ident,name,metadata in self.db.execute(
                    "SELECT files.id,name,metadata FROM labels JOIN files ON files.id=labels.rowid "
                    "WHERE labels MATCH 'transcript'"):
                info = json.loads(metadata)
                if info.get('document_type') != role:
                    continue
                student = info.get('student_key','')
                filename = terms(Path(name).stem)
                def supported(word):
                    if word in filename:
                        return True
                    if word.isalpha() and len(word)>=4 and (student.startswith(word) or student.endswith(word)):
                        return True
                    return self.db.execute('SELECT 1 FROM keywords WHERE rowid=? AND keywords MATCH ?',
                                           (ident,clause([word]))).fetchone() is not None
                if all(supported(word) for word in literals):
                    ranked[ident] = role
        elif semesters or grade:
            constraints = []
            if semesters:
                constraints.extend(['semester', *map(str,semesters)])
            if grade:
                constraints.extend(['grade','card'])
            remainder = GRADE_CARD.sub(' ',SEMESTER.sub(' ',query))
            literals = [w for w in terms(remainder) if w not in STOP]
            academic = [r[0] for r in self.db.execute(
                'SELECT rowid FROM labels WHERE labels MATCH ? ORDER BY rank',(clause(constraints),))]
            if literals:
                allowed = set(matches(literals))
                academic = [i for i in academic if i in allowed]
            ranked = dict.fromkeys(academic,'Academic fields')
            semantic = {}
        else:
            exact = matches(words)
            expanded = matches(words,True) if any(w in ALIASES for w in words) else []
            semantic = self.semantic(query) if self.model and any(w.isalpha() and len(w)>2 for w in words) else {}
            required = [w for w in words if any(c.isdigit() for c in w)]
            if required:
                allowed = set(matches(required))
                semantic = {k:v for k,v in semantic.items() if k in allowed}
            ranked = dict.fromkeys(sorted(exact,key=lambda k:-semantic.get(k,0)),'All terms')
            tag = self.tagger.query_tag(query)
            expression = clause(words)
            if tag:
                expression += ' OR "' + tag + '"'
            for (ident,) in self.db.execute('SELECT rowid FROM labels WHERE labels MATCH ? ORDER BY rank',(expression,)):
                ranked.setdefault(ident,'Semantic tag')
            for ident in sorted(semantic,key=semantic.get,reverse=True):
                ranked.setdefault(ident,'Semantic')
            for ident in expanded:
                ranked.setdefault(ident,'Vocabulary')
        found = {}
        ids = list(ranked)
        for start in range(0,len(ids),500):
            batch = ids[start:start+500]
            where = ' AND '.join([f"id IN ({','.join('?'*len(batch))})",*filters])
            for row in self.db.execute(sql+' WHERE '+where,batch+values):
                ident = row['id']
                found[ident] = dict(row,reason=ranked[ident],score=semantic.get(ident))
        return [found[k] for k in ranked if k in found]
