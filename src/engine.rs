use crate::search::*;
use anyhow::{anyhow, ensure, Result};
use ort::{session::Session, value::Tensor};
use rusqlite::{params, Connection};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{
    collections::{HashMap, HashSet},
    fs,
    path::{Path, PathBuf},
    process::{Command, Stdio},
    sync::mpsc::{self, Receiver},
    time::{Duration, Instant},
};
use tokenizers::Tokenizer;

pub const LIMIT: usize = 32 * 1024 * 1024;
pub fn hash(data: &[u8]) -> String {
    format!("{:x}", Sha256::digest(data))
}
pub fn supported(name: &str) -> bool {
    matches!(
        name.rsplit('.')
            .next()
            .unwrap_or("")
            .to_ascii_lowercase()
            .as_str(),
        "pdf" | "txt" | "md" | "jpg" | "jpeg" | "png"
    )
}
fn run(cmd: &mut Command) -> Result<String> {
    let mut output = tempfile::tempfile()?;
    let errors = tempfile::tempfile()?;
    let mut child = cmd
        .stdout(Stdio::from(output.try_clone()?))
        .stderr(Stdio::from(errors.try_clone()?))
        .spawn()
        .map_err(|e| {
            anyhow!(
                "Cannot start {:?}: {e}. Run semantic-cloud doctor.",
                cmd.get_program()
            )
        })?;
    let start = Instant::now();
    let status = loop {
        if let Some(s) = child.try_wait()? {
            break s;
        }
        if start.elapsed() > Duration::from_secs(90) {
            let _ = child.kill();
            let _ = child.wait();
            anyhow::bail!("Document extraction timed out");
        }
        std::thread::sleep(Duration::from_millis(30));
    };
    ensure!(
        status.success(),
        "Document extraction failed in {:?}",
        cmd.get_program()
    );
    use std::io::{Read, Seek, SeekFrom};
    output.seek(SeekFrom::Start(0))?;
    let mut text = String::new();
    output.take(LIMIT as u64 + 1).read_to_string(&mut text)?;
    ensure!(text.len() <= LIMIT, "Extracted text exceeds limit");
    Ok(text)
}
fn ocr(path: &Path) -> Result<String> {
    run(crate::platform::tool("tesseract")
        .arg(path)
        .args(["stdout", "--psm", "6"]))
}
fn extract(name: &str, data: &[u8]) -> Result<String> {
    ensure!(
        supported(name) && !data.is_empty() && data.len() <= LIMIT,
        "Invalid file"
    );
    let ext = name.rsplit('.').next().unwrap().to_lowercase();
    if matches!(ext.as_str(), "txt" | "md") {
        return Ok(std::str::from_utf8(data)?.into());
    }
    let dir = tempfile::tempdir()?;
    let src = dir.path().join(format!("input.{ext}"));
    fs::write(&src, data)?;
    if ext != "pdf" {
        return ocr(&src);
    }
    let text = run(crate::platform::tool("pdftotext")
        .args(["-enc", "UTF-8"])
        .arg(&src)
        .arg("-"))?;
    let mut body = String::new();
    for (n, page) in text.split_terminator('\x0c').enumerate() {
        if page.trim().is_empty()
            || page
                .split_whitespace()
                .take(100)
                .filter(|s| s.len() == 1)
                .count()
                > 55
        {
            let page_no = (n + 1).to_string();
            let out = dir.path().join("scan");
            run(crate::platform::tool("pdftoppm")
                .args([
                    "-singlefile",
                    "-png",
                    "-scale-to",
                    "2400",
                    "-f",
                    &page_no,
                    "-l",
                    &page_no,
                ])
                .arg(&src)
                .arg(&out))?;
            body.push_str(&ocr(&out.with_extension("png"))?);
        } else {
            body.push_str(page)
        }
        body.push('\n')
    }
    Ok(body)
}
pub struct Engine {
    pub db: Connection,
    model: Session,
    tok: Tokenizer,
    pub min: f32,
    pub root: Option<PathBuf>,
    pub revision: u64,
    pub failed: usize,
    failures: HashMap<String, String>,
    cache: Option<Cache>,
    suggestions: Option<SuggestionCache>,
    scanning: Option<Receiver<ScanEvent>>,
    pub scan_error: Option<String>,
}
struct Cache {
    scope: String,
    revision: u64,
    vocab: HashSet<String>,
    vectors: Vec<(i64, [i8; D])>,
}
struct SuggestionDoc {
    id: i64,
    name: String,
    digest: String,
    star: bool,
    watched: bool,
    terms: HashSet<String>,
}
struct SuggestionCache {
    scope: String,
    revision: u64,
    docs: Vec<SuggestionDoc>,
}
impl Engine {
    pub fn open(root: Option<PathBuf>) -> Result<Self> {
        Self::open_with_model(root, crate::platform::model_dir()?)
    }
    pub fn open_with_model(root: Option<PathBuf>, model_dir: PathBuf) -> Result<Self> {
        let key = hash(
            root.as_deref()
                .unwrap_or(Path::new("manual"))
                .to_string_lossy()
                .as_bytes(),
        );
        let data = crate::platform::data_dir()?;
        crate::platform::create_private_dir(&data)?;
        let target = data.join(format!("rust-{key}.sqlite3"));
        let legacy = std::env::current_dir()?.join(format!("rust-{key}.sqlite3"));
        anyhow::ensure!(target.exists()||!legacy.exists(),"Existing Rust library found at {}. Move it into {} with the old app stopped, or choose SC_DATA_DIR for the old location.",legacy.display(),data.display());
        let db = Connection::open(target)?;
        Self::with_db_model(root, db, model_dir)
    }
    #[cfg(test)]
    pub(crate) fn with_db(root: Option<PathBuf>, db: Connection) -> Result<Self> {
        Self::with_db_model(root, db, crate::platform::model_dir()?)
    }
    fn with_db_model(root: Option<PathBuf>, db: Connection, model_dir: PathBuf) -> Result<Self> {
        let root = root.map(|p| p.canonicalize()).transpose()?;
        db.execute_batch("PRAGMA foreign_keys=ON;
 CREATE TABLE IF NOT EXISTS docs(id INTEGER PRIMARY KEY AUTOINCREMENT,scope TEXT,name TEXT,body TEXT,kind TEXT,sem INTEGER,star INTEGER DEFAULT 0,digest TEXT,source TEXT,stamp TEXT, UNIQUE(scope,source));
 CREATE VIRTUAL TABLE IF NOT EXISTS ft USING fts5(name,body);
CREATE VIRTUAL TABLE IF NOT EXISTS sc_vocab USING fts5vocab(ft,instance);
 CREATE TABLE IF NOT EXISTS chunks(doc INTEGER REFERENCES docs ON DELETE CASCADE,v BLOB);
 CREATE INDEX IF NOT EXISTS bydoc ON chunks(doc);
 CREATE INDEX IF NOT EXISTS bycontent ON docs(scope,digest);
 CREATE TABLE IF NOT EXISTS excluded(source TEXT PRIMARY KEY,stamp TEXT);
 CREATE TABLE IF NOT EXISTS settings(key TEXT PRIMARY KEY,value TEXT);
 CREATE TRIGGER IF NOT EXISTS cleanup AFTER DELETE ON docs BEGIN DELETE FROM ft WHERE rowid=old.id; END;")?;
        let model = Session::builder()?
            .with_intra_threads(2)?
            .commit_from_file(model_dir.join("model.onnx"))?;
        let mut tok =
            Tokenizer::from_file(model_dir.join("tokenizer.json")).map_err(|e| anyhow!("{e}"))?;
        tok.with_padding(None);
        tok.with_truncation(Some(tokenizers::TruncationParams {
            max_length: 256,
            stride: 40,
            ..Default::default()
        }))
        .map_err(|e| anyhow!("{e}"))?;
        let min = std::env::var("MIN_SCORE")
            .unwrap_or_else(|_| "0.68".into())
            .parse()?;
        ensure!((0.0..=1.0).contains(&min), "Invalid cutoff");
        let mut engine = Self {
            db,
            model,
            tok,
            min,
            root,
            revision: 0,
            failed: 0,
            failures: Default::default(),
            cache: None,
            suggestions: None,
            scanning: None,
            scan_error: None,
        };
        let mut fingerprint = Sha256::new();
        use std::io::Read;
        for file in ["model.onnx", "tokenizer.json"] {
            let mut file = fs::File::open(model_dir.join(file))?;
            let mut block = [0u8; 65536];
            loop {
                let n = file.read(&mut block)?;
                if n == 0 {
                    break;
                }
                fingerprint.update(&block[..n]);
            }
        }
        engine.ensure_model(&format!("{:x}", fingerprint.finalize()))?;
        Ok(engine)
    }
    fn ensure_model(&mut self, key: &str) -> Result<()> {
        let current = self.db.query_row(
            "SELECT EXISTS(SELECT 1 FROM settings WHERE key='model' AND value=?)",
            [key],
            |r| r.get::<_, bool>(0),
        )?;
        if current {
            return Ok(());
        }
        self.db.execute_batch("BEGIN IMMEDIATE")?;
        let update = (|| -> Result<()> {
            let ids = self
                .db
                .prepare("SELECT id FROM docs")?
                .query_map([], |r| r.get::<_, i64>(0))?
                .collect::<rusqlite::Result<Vec<_>>>()?;
            self.db.execute("DELETE FROM chunks", [])?;
            for id in ids {
                let body = self
                    .db
                    .query_row("SELECT body FROM docs WHERE id=?", [id], |r| {
                        r.get::<_, String>(0)
                    })?;
                for v in self.encode(&body, false)? {
                    self.db.execute(
                        "INSERT INTO chunks VALUES(?,?)",
                        params![id, v.map(|v| v as u8).to_vec()],
                    )?;
                }
            }
            self.db
                .execute("INSERT OR REPLACE INTO settings VALUES('model',?)", [key])?;
            self.db.execute_batch("COMMIT")?;
            Ok(())
        })();
        if update.is_err() {
            let _ = self.db.execute_batch("ROLLBACK");
        }
        update
    }
    fn encode(&mut self, text: &str, first: bool) -> Result<Vec<[i8; D]>> {
        let enc = self.tok.encode(text, true).map_err(|e| anyhow!("{e}"))?;
        let mut out = Vec::new();
        for e in std::iter::once(&enc).chain(enc.get_overflowing().iter()) {
            let tensor = |v: &[u32]| {
                Tensor::from_array((
                    [1usize, v.len()],
                    v.iter().map(|&i| i as i64).collect::<Vec<_>>(),
                ))
            };
            let result = self.model.run(ort::inputs![
                tensor(e.get_ids())?,
                tensor(e.get_attention_mask())?,
                tensor(e.get_type_ids())?
            ])?;
            let (_, v) = result[0].try_extract_tensor::<f32>()?;
            ensure!(v.len() == e.len() * D, "Unexpected hidden dimensions");
            out.push(pack(v));
            if first {
                break;
            }
        }
        Ok(out)
    }
    pub fn add(
        &mut self,
        scope: &str,
        name: &str,
        data: &[u8],
        source: Option<&str>,
        stamp: &str,
    ) -> Result<i64> {
        let digest = hash(data);
        if source.is_none() {
            use rusqlite::OptionalExtension;
            if let Some(id) = self
                .db
                .query_row(
                    "SELECT id FROM docs WHERE scope=? AND digest=? ORDER BY source IS NOT NULL DESC,id LIMIT 1",
                    params![scope, digest],
                    |r| r.get(0),
                )
                .optional()?
            {
                return Ok(id);
            }
        }
        let body = extract(name, data)?;
        self.add_text(scope, name, body, &digest, source, stamp)
    }
    fn add_text(
        &mut self,
        scope: &str,
        name: &str,
        body: String,
        digest: &str,
        source: Option<&str>,
        stamp: &str,
    ) -> Result<i64> {
        ensure!(!body.trim().is_empty(), "No readable text");
        let (sem, kind) = role(&body, name);
        let vectors = self.encode(&body, false)?;
        let tx = self.db.transaction()?;
        let id:i64=tx.query_row("INSERT INTO docs(scope,name,body,kind,sem,digest,source,stamp) VALUES(?,?,?,?,?,?,?,?) ON CONFLICT(scope,source) DO UPDATE SET body=excluded.body,kind=excluded.kind,sem=excluded.sem,digest=excluded.digest,stamp=excluded.stamp RETURNING id",params![scope,name,body,kind,sem,digest,source,stamp],|r|r.get(0))?;
        tx.execute(
            "INSERT OR REPLACE INTO ft(rowid,name,body) VALUES(?,?,?)",
            params![id, name, body],
        )?;
        tx.execute("DELETE FROM chunks WHERE doc=?", [id])?;
        for v in vectors {
            tx.execute(
                "INSERT INTO chunks VALUES(?,?)",
                params![id, v.map(|x| x as u8).to_vec()],
            )?;
        }
        if let Some(source) = source {
            tx.execute("DELETE FROM excluded WHERE source=?", [source])?;
        }
        tx.commit()?;
        self.revision += 1;
        Ok(id)
    }
    fn matches(&self, terms: &[String], scope: &str) -> Result<HashSet<i64>> {
        let expr = terms
            .iter()
            .map(|s| format!("\"{s}\""))
            .collect::<Vec<_>>()
            .join(" AND ");
        let mut st=self.db.prepare("SELECT ft.rowid FROM ft JOIN docs ON docs.id=ft.rowid WHERE ft MATCH ? AND scope=? ORDER BY bm25(ft,5,1)")?;
        let rows = st.query_map(params![expr, scope], |r| r.get(0))?;
        Ok(rows.collect::<rusqlite::Result<_>>()?)
    }
    pub fn suggest(
        &mut self,
        scope: &str,
        text: &str,
        kind: &str,
        starred: bool,
    ) -> Result<Vec<Value>> {
        ensure!(text.chars().count() <= 500, "Query too long");
        let tokens = words(text);
        if tokens.is_empty() || tokens.len() > 16 || tokens.last().unwrap().chars().count() < 2 {
            return Ok(Vec::new());
        }
        if self
            .suggestions
            .as_ref()
            .is_none_or(|c| c.scope != scope || c.revision != self.revision)
        {
            let mut docs = Vec::new();
            let mut ids = HashMap::new();
            let mut st=self.db.prepare("SELECT id,name,COALESCE(NULLIF(digest,''),'row:'||id),MAX(star) OVER (PARTITION BY scope,COALESCE(NULLIF(digest,''),'row:'||id)),source IS NOT NULL FROM docs WHERE scope=? ORDER BY id")?;
            let mut rows = st.query([scope])?;
            while let Some(r) = rows.next()? {
                let id = r.get(0)?;
                let name: String = r.get(1)?;
                ids.insert(id, docs.len());
                docs.push(SuggestionDoc {
                    id,
                    name: name.clone(),
                    digest: r.get(2)?,
                    star: r.get(3)?,
                    watched: r.get(4)?,
                    terms: words(&name).into_iter().collect(),
                });
            }
            let mut st=self.db.prepare("SELECT doc,term FROM sc_vocab JOIN docs ON docs.id=sc_vocab.doc WHERE scope=? GROUP BY doc,term")?;
            let mut rows = st.query([scope])?;
            while let Some(r) = rows.next()? {
                let id: i64 = r.get(0)?;
                let term: String = r.get(1)?;
                if term.chars().count() <= 64 {
                    if let Some(i) = ids.get(&id) {
                        docs[*i].terms.insert(term);
                    }
                }
            }
            self.suggestions = Some(SuggestionCache {
                scope: scope.into(),
                revision: self.revision,
                docs,
            });
        }
        let last = tokens.last().unwrap();
        let prior = &tokens[..tokens.len() - 1];
        let mut files = Vec::new();
        let mut completions = HashMap::<String, (u8, usize)>::new();
        for doc in &self.suggestions.as_ref().unwrap().docs {
            if starred && !doc.star {
                continue;
            }
            let ext = doc.name.rsplit('.').next().unwrap_or("").to_uppercase();
            if !kind.is_empty()
                && kind != ext
                && !(kind == "Images" && matches!(ext.as_str(), "JPG" | "JPEG" | "PNG"))
            {
                continue;
            }
            // All preceding terms must be supported by this same document.
            let mut corrected = Vec::new();
            let mut cost = 0u8;
            let mut supported = true;
            for word in prior {
                let best = doc
                    .terms
                    .iter()
                    .filter_map(|term| complete_cost(word, term).map(|score| (score, term)))
                    .min();
                if let Some((score, term)) = best {
                    cost += score;
                    corrected.push(term.clone())
                } else {
                    supported = false;
                    break;
                }
            }
            if !supported {
                continue;
            }
            let mut best = None;
            for term in &doc.terms {
                if let Some(score) = prefix_cost(last, term) {
                    let total = cost + score;
                    best = Some(best.map_or(total, |v: u8| v.min(total)));
                    let mut phrase = corrected.clone();
                    phrase.push(term.clone());
                    let phrase = phrase.join(" ");
                    if phrase != text.trim().to_lowercase() {
                        completions
                            .entry(phrase)
                            .and_modify(|v| {
                                v.0 = v.0.min(total);
                                v.1 += 1;
                            })
                            .or_insert((total, 1));
                    }
                }
            }
            if let Some(score) = best {
                files.push((score, !doc.watched, doc.name.len(), doc));
            }
        }
        files.sort_by(|a, b| {
            (a.0, a.1, a.2, &a.3.name, a.3.id).cmp(&(b.0, b.1, b.2, &b.3.name, b.3.id))
        });
        let mut seen = HashSet::new();
        let mut out=files.into_iter().filter(|v|seen.insert(v.3.digest.clone())).take(5)
            .map(|v|json!({"kind":"file","id":v.3.id,"name":v.3.name,"label":v.3.name,"fuzzy":v.0>0})).collect::<Vec<_>>();
        let mut phrases = completions.into_iter().collect::<Vec<_>>();
        phrases.sort_by(|a, b| {
            a.1 .0
                .cmp(&b.1 .0)
                .then(b.1 .1.cmp(&a.1 .1))
                .then(a.0.len().cmp(&b.0.len()))
                .then(a.0.cmp(&b.0))
        });
        out.extend(phrases.into_iter().take(3).map(
            |(value, (cost, _))| json!({"kind":"query","label":value,"value":value,"fuzzy":cost>0}),
        ));
        Ok(out)
    }
    pub fn search(
        &mut self,
        scope: &str,
        text: &str,
        filter: &str,
        star: bool,
    ) -> Result<Vec<Value>> {
        ensure!(text.chars().count() <= 500, "Query too long");
        let browse = text.trim().is_empty();

        if !browse
            && self
                .cache
                .as_ref()
                .is_none_or(|c| c.scope != scope || c.revision != self.revision)
        {
            let mut cache = Cache {
                scope: scope.into(),
                revision: self.revision,
                vocab: HashSet::new(),
                vectors: Vec::new(),
            };
            let mut st=self.db.prepare("SELECT DISTINCT term FROM sc_vocab JOIN docs ON docs.id=sc_vocab.doc WHERE scope=? AND length(term) BETWEEN 3 AND 25")?;
            for v in st.query_map([scope], |r| r.get::<_, String>(0))? {
                cache.vocab.insert(v?);
            }
            let mut st = self
                .db
                .prepare("SELECT doc,v FROM chunks JOIN docs ON docs.id=doc WHERE scope=?")?;
            let mut rows = st.query([scope])?;
            while let Some(r) = rows.next()? {
                let v = r.get_ref(1)?.as_blob()?;
                ensure!(v.len() == D, "Invalid vector");
                cache
                    .vectors
                    .push((r.get(0)?, std::array::from_fn(|i| v[i] as i8)));
            }
            self.cache = Some(cache);
        }
        let q = if browse {
            Query::new("", &Default::default())
        } else {
            Query::new(text, &self.cache.as_ref().unwrap().vocab)
        };
        let nums = q
            .terms
            .iter()
            .filter(|s| s.chars().any(|c| c.is_numeric()))
            .cloned()
            .collect::<Vec<_>>();
        let exact = if q.terms.is_empty() {
            HashSet::new()
        } else {
            self.matches(&q.terms, scope)?
        };
        let required = if nums.is_empty() {
            HashSet::new()
        } else {
            self.matches(&nums, scope)?
        };
        let mut scores = HashMap::<i64, f32>::new();
        if q.kind.is_empty()
            && q.sem.is_none()
            && q.terms
                .iter()
                .any(|s| s.len() > 2 && s.chars().all(char::is_alphabetic))
        {
            let query = self.encode(&q.semantic, true)?[0];
            for (id, v) in &self.cache.as_ref().unwrap().vectors {
                let score = cosine(&query, v);
                scores
                    .entry(*id)
                    .and_modify(|x| *x = x.max(score))
                    .or_insert(score);
            }
        }
        let mut found = Vec::new();
        let mut st = self.db.prepare(
            "SELECT id,name,kind,sem,MAX(star) OVER (PARTITION BY scope,COALESCE(NULLIF(digest,''),'row:'||id)),COALESCE(NULLIF(digest,''),'row:'||id),source IS NOT NULL FROM docs WHERE scope=? ORDER BY id DESC",
        )?;
        let mut rows = st.query([scope])?;
        while let Some(r) = rows.next()? {
            if star && !r.get::<_, bool>(4)? {
                continue;
            }
            let id: i64 = r.get(0)?;
            let name: String = r.get(1)?;
            let ext = name.rsplit('.').next().unwrap().to_uppercase();
            if !filter.is_empty()
                && filter != ext
                && !(filter == "Images" && matches!(ext.as_str(), "PNG" | "JPEG" | "JPG"))
            {
                continue;
            }
            let score = *scores.get(&id).unwrap_or(&-1.);
            let reason = if browse {
                None
            } else {
                let Some(reason) = q.rank(
                    r.get(3)?,
                    &r.get::<_, String>(2)?,
                    q.terms.is_empty() || exact.contains(&id),
                    nums.is_empty() || required.contains(&id),
                    score,
                    self.min,
                ) else {
                    continue;
                };
                Some(reason)
            };
            found.push((reason==Some("Semantic"),score,!r.get::<_,bool>(6)?,r.get::<_,String>(5)?,json!({"id":id,"name":name,"type":ext,"starred":r.get::<_,bool>(4)?,"reason":reason,"score":(score>=self.min).then_some(score)})));
        }
        found.sort_by(|a, b| a.0.cmp(&b.0).then(b.1.total_cmp(&a.1)).then(a.2.cmp(&b.2)));
        let mut seen = HashSet::new();
        Ok(found
            .into_iter()
            .filter(|v| seen.insert(v.3.clone()))
            .map(|v| v.4)
            .collect())
    }
    pub fn import_python(&mut self, path: &Path) -> Result<usize> {
        let source = Connection::open_with_flags(path, rusqlite::OpenFlags::SQLITE_OPEN_READ_ONLY)?;
        self.import_connection(&source)
    }
    fn import_connection(&mut self, source: &Connection) -> Result<usize> {
        let mut st = source.prepare("SELECT name,body,starred,id FROM files ORDER BY id")?;
        let mut rows = st.query([])?;
        let mut count = 0;
        let has_downloads = source.query_row(
            "SELECT EXISTS(SELECT 1 FROM sqlite_master WHERE name='downloads')",
            [],
            |r| r.get::<_, bool>(0),
        )?;
        // Imports preserve text and stars. Embeddings are rebuilt for this runtime.
        while let Some(row) = rows.next()? {
            let name: String = row.get(0)?;
            let body: String = row.get(1)?;
            let star: bool = row.get(2)?;
            let mut digest = hash(format!("legacy\0{name}\0{body}").as_bytes());
            let mut link = None;
            let mut version = String::new();
            if has_downloads {
                if let Some(root) = &self.root {
                    use rusqlite::OptionalExtension;
                    if let Some((path, expected)) = source
                        .query_row(
                            "SELECT name,hash FROM downloads WHERE file_id=?",
                            [row.get::<_, i64>(3)?],
                            |r| Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?)),
                        )
                        .optional()?
                    {
                        if let (Some(parent), Some(prefix)) = (root.parent(), root.file_name()) {
                            let path = Path::new(&path);
                            if let Ok(relative) = path.strip_prefix(prefix) {
                                let original = parent.join(path);
                                if original.canonicalize().ok().as_ref() == Some(&original)
                                    && original.starts_with(root)
                                {
                                    let meta = fs::metadata(&original)?;
                                    if meta.len() <= LIMIT as u64
                                        && meta.is_file()
                                        && hash(&fs::read(&original)?) == expected
                                    {
                                        digest = expected;
                                        version = format!("{}:{:?}", meta.len(), meta.modified()?);
                                        link = Some(relative.to_string_lossy().into_owned());
                                    }
                                }
                            }
                        }
                    }
                }
            }
            let exists = self.db.query_row(
                "SELECT EXISTS(SELECT 1 FROM docs WHERE scope='local' AND digest=?)",
                [&digest],
                |r| r.get::<_, bool>(0),
            )?;
            if exists {
                if star {
                    self.db.execute(
                        "UPDATE docs SET star=1 WHERE scope='local' AND digest=?",
                        [&digest],
                    )?;
                }
                continue;
            }
            let display = link.as_deref().unwrap_or(&name);
            let id = self.add_text("local", display, body, &digest, link.as_deref(), &version)?;
            self.db
                .execute("UPDATE docs SET star=? WHERE id=?", params![star, id])?;
            count += 1;
        }
        Ok(count)
    }
    pub fn star(&mut self, id: i64) -> Result<bool> {
        let tx = self.db.transaction()?;
        let digest: String = tx.query_row(
            "SELECT digest FROM docs WHERE scope='local' AND id=?",
            [id],
            |r| r.get(0),
        )?;
        let starred: bool = tx.query_row(
            "SELECT MAX(star)=0 FROM docs WHERE scope='local' AND digest=?",
            [&digest],
            |r| r.get(0),
        )?;
        tx.execute(
            "UPDATE docs SET star=? WHERE scope='local' AND digest=?",
            params![starred, digest],
        )?;
        tx.commit()?;
        self.suggestions = None;
        Ok(starred)
    }
    pub fn remove(&mut self, id: i64) -> Result<()> {
        let tx = self.db.transaction()?;
        let digest: String = tx.query_row(
            "SELECT digest FROM docs WHERE scope='local' AND id=?",
            [id],
            |r| r.get(0),
        )?;
        tx.execute("INSERT OR REPLACE INTO excluded SELECT source,stamp FROM docs WHERE scope='local' AND digest=? AND source IS NOT NULL",[&digest])?;
        tx.execute(
            "DELETE FROM docs WHERE scope='local' AND digest=?",
            [&digest],
        )?;
        tx.commit()?;
        self.revision += 1;
        Ok(())
    }
    pub fn scanning(&self) -> bool {
        self.scanning.is_some()
    }
    pub fn start_scan(&mut self) -> Result<()> {
        if self.scanning.is_some() {
            return Ok(());
        }
        let Some(root) = self.root.clone() else {
            return Ok(());
        };
        let mut known = self
            .db
            .prepare("SELECT source,stamp FROM docs WHERE scope='local' AND source IS NOT NULL")?
            .query_map([], |r| Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?)))?
            .collect::<rusqlite::Result<HashMap<_, _>>>()?;
        for row in self
            .db
            .prepare("SELECT source,stamp FROM excluded")?
            .query_map([], |r| Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?)))?
        {
            let (name, stamp) = row?;
            known.insert(name, stamp);
        }
        self.scan_error = None;
        let failures = self.failures.clone();
        let (tx, rx) = mpsc::sync_channel(1);
        self.scanning = Some(rx);
        std::thread::spawn(move || {
            if let Err(err) = scan_files(&root, known, failures, &tx) {
                let _ = tx.send(ScanEvent::Error(err.to_string()));
            }
        });
        Ok(())
    }
    pub fn poll_scan(&mut self) -> Result<()> {
        let Some(rx) = &self.scanning else {
            return Ok(());
        };
        match rx.try_recv() {
            Ok(ScanEvent::File {
                name,
                stamp,
                digest,
                body,
            }) => {
                if let Err(err) = self.add_text("local", &name, body, &digest, Some(&name), &stamp)
                {
                    self.failures.insert(name.clone(), stamp);
                    self.db
                        .execute("DELETE FROM docs WHERE scope='local' AND source=?", [name])?;
                    self.revision += 1;
                    eprintln!("Indexing failed: {err}");
                }
            }
            Ok(ScanEvent::Done { missing, failures }) => {
                self.failures = failures;
                for name in &missing {
                    self.db
                        .execute("DELETE FROM excluded WHERE source=?", [name])?;
                }
                for name in missing.iter().chain(self.failures.keys()) {
                    if self
                        .db
                        .execute("DELETE FROM docs WHERE scope='local' AND source=?", [name])?
                        > 0
                    {
                        self.revision += 1;
                    }
                }
                self.failed = self.failures.len();
            }
            Ok(ScanEvent::Error(err)) => {
                eprintln!("Folder scan failed: {err}");
                self.scan_error = Some(err);
            }
            Err(mpsc::TryRecvError::Disconnected) => self.scanning = None,
            Err(mpsc::TryRecvError::Empty) => {}
        }
        Ok(())
    }
    pub fn scan(&mut self) -> Result<()> {
        self.start_scan()?;
        while self.scanning() {
            self.poll_scan()?;
            std::thread::sleep(Duration::from_millis(10));
        }
        if let Some(err) = &self.scan_error {
            anyhow::bail!("{err}")
        }
        Ok(())
    }
}

enum ScanEvent {
    File {
        name: String,
        stamp: String,
        digest: String,
        body: String,
    },
    Done {
        missing: HashSet<String>,
        failures: HashMap<String, String>,
    },
    Error(String),
}
fn scan_files(
    root: &Path,
    mut known: HashMap<String, String>,
    old_failures: HashMap<String, String>,
    tx: &mpsc::SyncSender<ScanEvent>,
) -> Result<()> {
    ensure!(root.is_dir(), "Folder unavailable");
    let mut failures = HashMap::new();
    let stamp =
        |m: &fs::Metadata| -> Result<String> { Ok(format!("{}:{:?}", m.len(), m.modified()?)) };
    for entry in walkdir::WalkDir::new(root).into_iter().filter_entry(|e| {
        e.depth() == 0
            || (!e.file_name().to_string_lossy().starts_with('.')
                && e.file_name() != "Semantic Cloud")
    }) {
        let e = entry?;
        if !e.file_type().is_file() {
            continue;
        }
        let path = e.path();
        let Some(name) = path.strip_prefix(root)?.to_str() else {
            continue;
        };
        if !supported(name) {
            continue;
        }
        let meta = e.metadata()?;
        let version = stamp(&meta)?;
        if known.remove(name).as_ref() == Some(&version) {
            continue;
        }
        if old_failures.get(name) == Some(&version) {
            failures.insert(name.into(), version);
            continue;
        }
        let work = (|| -> Result<(String, String)> {
            ensure!(
                meta.len() <= LIMIT as u64 && meta.len() > 0,
                "Unsupported size"
            );
            ensure!(path.canonicalize()? == path, "Source changed");
            let bytes = fs::read(path)?;
            ensure!(
                stamp(&fs::metadata(path)?)? == version && bytes.len() == meta.len() as usize,
                "Source changed during read"
            );
            let body = extract(name, &bytes)?;
            ensure!(!body.trim().is_empty(), "No readable text");
            ensure!(
                stamp(&fs::metadata(path)?)? == version,
                "Source changed during extraction"
            );
            Ok((hash(&bytes), body))
        })();
        match work {
            Ok((digest, body)) => tx.send(ScanEvent::File {
                name: name.into(),
                stamp: version,
                digest,
                body,
            })?,
            Err(err) => {
                eprintln!("Could not index {name}: {err}");
                failures.insert(name.into(), version);
            }
        }
    }
    tx.send(ScanEvent::Done {
        missing: known.into_keys().collect(),
        failures,
    })?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    #[ignore = "requires local MiniLM assets"]
    fn identical_upload_and_watched_file_are_one_result() -> Result<()> {
        let mut e = Engine::with_db(None, Connection::open_in_memory()?)?;
        let bytes = b"Invoice number 8124";
        let uploaded = e.add("local", "Downloads/invoice.txt", bytes, None, "")?;
        e.star(uploaded)?;
        let watched = e.add("local", "invoice.txt", bytes, Some("invoice.txt"), "stamp")?;
        let private = e.add("private", "invoice.txt", bytes, None, "")?;
        for query in ["", "invoice", "invocie 8124"] {
            let rows = e.search("local", query, "", false)?;
            assert_eq!(rows.len(), 1);
            assert_eq!(rows[0]["id"], watched);
            assert_eq!(rows[0]["starred"], true);
        }
        assert_eq!(e.search("local", "", "", true)?.len(), 1);
        assert!(!e.star(watched)?);
        assert!(e.search("local", "", "", true)?.is_empty());
        assert_eq!(
            e.add("local", "another-name.txt", bytes, None, "")?,
            watched
        );
        e.add("local", "invoice.txt", b"Invoice number 9912", None, "")?;
        assert_eq!(e.search("local", "invoice", "", false)?.len(), 2);
        e.remove(uploaded)?;
        assert_eq!(e.search("local", "invoice", "", false)?.len(), 1);
        assert_eq!(e.search("private", "invoice", "", false)?[0]["id"], private);
        assert_eq!(
            e.db.query_row(
                "SELECT count(*) FROM excluded WHERE source='invoice.txt'",
                [],
                |r| r.get::<_, i64>(0)
            )?,
            1
        );
        Ok(())
    }
    #[test]
    #[ignore = "requires local MiniLM assets"]
    fn autocomplete_uses_scoped_index_and_fuzzy_prefixes() -> Result<()> {
        let mut e = Engine::with_db(None, Connection::open_in_memory()?)?;
        let text = "APS Akansha Prufnummer verification";
        let digest = hash(text.as_bytes());
        let id = e.add_text(
            "local",
            "akanshaAPS.pdf",
            text.into(),
            &digest,
            Some("akanshaAPS.pdf"),
            "stamp",
        )?;
        e.add_text(
            "local",
            "Downloads/akanshaAPS.pdf",
            text.into(),
            &digest,
            None,
            "",
        )?;
        e.add_text(
            "private",
            "private.txt",
            "secretword".into(),
            "private",
            None,
            "",
        )?;
        for q in ["akan", "akansah pru", "aps akansha pru"] {
            let suggestions = e.suggest("local", q, "", false)?;
            assert_eq!(
                suggestions.iter().filter(|v| v["kind"] == "file").count(),
                1
            );
            assert_eq!(suggestions[0]["id"], id);
        }
        let result = e.suggest("local", "aps akansha prfu", "", false)?;
        assert!(result.iter().any(|v| v["kind"] == "query"
            && v["value"] == "aps akansha prufnummer"
            && v["fuzzy"] == true));
        assert!(e.suggest("local", "secret", "", false)?.is_empty());
        assert!(e.suggest("local", "unsupported pru", "", false)?.is_empty());
        assert!(e.suggest("local", "akan", "Images", false)?.is_empty());
        assert!(e.suggest("local", "akan", "", true)?.is_empty());
        e.star(id)?;
        assert!(!e.suggest("local", "akan", "PDF", true)?.is_empty());
        assert!(e.suggest("local", "a", "", false)?.is_empty());
        e.remove(id)?;
        assert!(e.suggest("local", "akan", "", false)?.is_empty());
        Ok(())
    }
    #[test]
    #[ignore = "requires local MiniLM assets"]
    fn library() -> Result<()> {
        let tmp = tempfile::tempdir()?;
        let mut e = Engine::with_db(Some(tmp.path().into()), Connection::open_in_memory()?)?;
        let path = tmp.path().join("5sem_gc.txt");
        fs::write(&path, "Grade Card\nAlex Lee\nSemester Fifth")?;
        e.scan()?;
        let rev = e.revision;
        e.scan()?;
        assert_eq!(rev, e.revision);
        assert_eq!(
            e.search("local", "alex fifth semester grade card", "", false)?
                .len(),
            1
        );
        assert!(e
            .search("local", "alex fourth semester", "", false)?
            .is_empty());
        e.add("private", "tax.txt", b"invoice payment due", None, "")?;
        assert!(e.search("local", "invoice", "", false)?.is_empty());
        assert_eq!(e.search("private", "invocie", "", false)?.len(), 1);
        fs::write(&path, "University scholarship for visiting students")?;
        e.scan()?;
        let hits = e.search(
            "local",
            "University scholarship for visiting students",
            "",
            false,
        )?;
        assert!(hits[0]["score"].as_f64().unwrap() > 0.99);
        let id = hits[0]["id"].as_i64().unwrap();
        e.remove(id)?;
        e.scan()?;
        assert!(e.search("local", "", "", false)?.is_empty());
        fs::write(&path, "Invoice number 8124")?;
        e.scan()?;
        assert_eq!(e.search("local", "invocie 8124", "", false)?.len(), 1);
        fs::write(&path, [0xff, 0xfe])?;
        e.scan()?;
        assert!(e.search("local", "", "", false)?.is_empty());
        assert_eq!(e.failed, 1);
        fs::remove_file(path)?;
        e.scan()?;
        assert!(e.search("local", "", "", false)?.is_empty());
        let legacy = Connection::open_in_memory()?;
        legacy.execute_batch("CREATE TABLE files(id INTEGER,name TEXT,body TEXT,starred INTEGER); INSERT INTO files VALUES(1,'proof.txt','proof of enrollment',1)")?;
        assert_eq!(e.import_connection(&legacy)?, 1);
        assert_eq!(e.import_connection(&legacy)?, 0);
        assert_eq!(e.search("local", "proof", "", true)?.len(), 1);
        Ok(())
    }
}
