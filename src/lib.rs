mod engine;
mod meta;
mod platform;
mod search;
use anyhow::{ensure, Result};
use engine::{Engine, LIMIT};
use serde_json::{json, Value};
use std::{
    collections::HashMap,
    fs,
    io::Read,
    path::PathBuf,
    time::{Duration, Instant},
};
use tiny_http::{Header, Request, Response, Server};
type Reply = (u16, &'static str, Vec<u8>);
fn reply(v: Value) -> Reply {
    (200, "application/json", v.to_string().into_bytes())
}
fn header<'a>(r: &'a Request, k: &'static str) -> Option<&'a str> {
    r.headers()
        .iter()
        .find(|h| h.field.equiv(k))
        .map(|h| h.value.as_str())
}
fn read(r: &mut Request, max: usize) -> Result<Vec<u8>> {
    let mut b = Vec::new();
    r.as_reader().take(max as u64 + 1).read_to_end(&mut b)?;
    ensure!(b.len() <= max, "Too large");
    Ok(b)
}
fn local(e: &mut Engine, r: &mut Request, url: &url::Url, port: u16) -> Result<Reply> {
    ensure!(
        header(r, "Host")
            .is_some_and(|h| h == format!("localhost:{port}") || h == format!("127.0.0.1:{port}")),
        "Host"
    );
    if let Some(origin) = header(r, "Origin") {
        ensure!(
            origin == format!("http://{}", header(r, "Host").unwrap()),
            "Origin"
        )
    }
    let upload = if r.method().as_str() == "POST" && url.path() == "/api/files" {
        Some(read(r, LIMIT)?)
    } else {
        None
    };
    route(e, r.method().as_str(), url, upload)
}
fn route(e: &mut Engine, method: &str, url: &url::Url, upload: Option<Vec<u8>>) -> Result<Reply> {
    let args = url.query_pairs().into_owned().collect::<HashMap<_, _>>();
    let arg = |s: &str| args.get(s).map(String::as_str).unwrap_or("");
    let db = &e.db;
    match (method, url.path()) {
        ("GET", "/") => {
            return Ok((
                200,
                "text/html; charset=utf-8",
                include_bytes!("../web/index.html").to_vec(),
            ))
        }
        ("GET", "/app.js") => {
            return Ok((
                200,
                "text/javascript; charset=utf-8",
                include_bytes!("../web/app.js").to_vec(),
            ))
        }
        ("GET", "/autocomplete.js") => {
            return Ok((
                200,
                "text/javascript; charset=utf-8",
                include_bytes!("../web/autocomplete.js").to_vec(),
            ))
        }
        ("GET", "/style.css") => {
            return Ok((200, "text/css", include_bytes!("../web/style.css").to_vec()))
        }
        ("GET", "/api/status") => {
            let count = |sql: &str| db.query_row(sql, [], |r| r.get::<_, i64>(0));
            let linked =
                count("SELECT count(*) FROM docs WHERE scope='local' AND source IS NOT NULL")?;
            let downloads=e.root.as_ref().map(|p|json!({"folder":p.file_name().unwrap_or_default().to_string_lossy(),"linked":linked,"failed":e.failed,"error":e.scan_error,"scanning":e.scanning(),"revision":e.revision}));
            return Ok(reply(
                json!({"downloads":downloads,"min_cosine":e.min,"encoder":"MiniLM-L6-v2 INT8","files":count("SELECT count(DISTINCT COALESCE(NULLIF(digest,''),'row:'||id)) FROM docs WHERE scope='local'")?,"chunks":count("SELECT count(*) FROM chunks JOIN docs ON doc=id WHERE scope='local'")?}),
            ));
        }
        ("GET", "/api/suggest") => {
            let rows = e.suggest("local", arg("q"), arg("type"), arg("starred") == "1")?;
            return Ok(reply(json!({"suggestions":rows})));
        }
        ("GET", path @ ("/api/search" | "/api/nautilus")) => {
            let start = Instant::now();
            let rows = e.search("local", arg("q"), arg("type"), arg("starred") == "1")?;
            if path == "/api/nautilus" {
                let mut files = Vec::new();
                if let Some(root) = &e.root {
                    if !arg("q").trim().is_empty() {
                        for row in rows {
                            if let Some((p, _)) = original(e, row["id"].as_i64().unwrap(), root) {
                                files.push(p)
                            }
                        }
                    }
                }
                return Ok(reply(json!({"results":files})));
            }
            return Ok(reply(
                json!({"total":rows.len(),"results":rows,"ms":start.elapsed().as_secs_f64()*1000.}),
            ));
        }
        ("POST", "/api/files") => {
            let name = arg("name");
            ensure!(
                !name.contains(['\0', '\\'])
                    && name.split('/').all(|v| !matches!(v, "" | "." | "..")),
                "Invalid name"
            );
            let id = e.add(
                "local",
                name,
                upload.as_deref().unwrap_or_default(),
                None,
                "",
            )?;
            let mut res = reply(json!({"id":id}));
            res.0 = 201;
            return Ok(res);
        }
        (method, path) if path.starts_with("/api/files/") => {
            let mut parts = path[11..].split('/');
            let id = parts.next().unwrap().parse::<i64>()?;
            match (method, parts.next(), parts.next()) {
                ("GET", None, None) => {
                    let doc=db.query_row("SELECT body,kind,sem,name FROM docs WHERE scope='local' AND id=?",[id],|r|{
 let kind=r.get::<_,String>(1)?;
 Ok(json!({"body":r.get::<_,String>(0)?,"name":r.get::<_,String>(3)?,"metadata":{"document_type":kind,"semester":r.get::<_,Option<i64>>(2)?,"tags":kind.is_empty().then(Vec::<String>::new).unwrap_or_else(||vec![kind.clone()])}}))})?;
                    return Ok(reply(doc));
                }
                ("POST", Some("star"), None) => {
                    let star = e.star(id)?;
                    return Ok(reply(json!({"starred":star})));
                }
                ("DELETE", None, None) => {
                    e.remove(id)?;
                    return Ok(reply(json!({"removed":id})));
                }
                _ => {}
            }
        }
        _ => {}
    }
    Ok((
        404,
        "application/json",
        br#"{"error":"Not found"}"#.to_vec(),
    ))
}
fn original(e: &Engine, id: i64, root: &std::path::Path) -> Option<(PathBuf, Vec<u8>)> {
    let (name, digest) =
        e.db.query_row(
            "SELECT source,digest FROM docs WHERE scope='local' AND id=?",
            [id],
            |r| Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?)),
        )
        .ok()?;
    let p = root.join(name);
    if p.canonicalize().ok()? != p
        || !p.starts_with(root)
        || p.metadata().ok()?.len() > LIMIT as u64
    {
        return None;
    }
    let data = fs::read(&p).ok()?;
    (engine::hash(&data) == digest).then_some((p, data))
}
fn folder() -> Result<Option<PathBuf>> {
    if std::env::var("WATCH_DOWNLOADS").as_deref() == Ok("0") {
        return Ok(None);
    }
    let data = platform::data_dir()?;
    platform::create_private_dir(&data)?;
    let cfg = data.join("config.json");
    let p = if let Some(p) = std::env::args_os().nth(1) {
        PathBuf::from(p)
    } else if cfg.exists() {
        let v: Value = serde_json::from_slice(&fs::read(&cfg)?)?;
        PathBuf::from(
            v["folder"]
                .as_str()
                .ok_or_else(|| anyhow::anyhow!("Missing folder"))?,
        )
    } else {
        println!("Folder to monitor (absolute path, empty disables monitoring):");
        let mut line = String::new();
        std::io::stdin().read_line(&mut line)?;
        if line.trim().is_empty() {
            return Ok(None);
        }
        PathBuf::from(line.trim())
    };
    ensure!(p.is_dir(), "Missing folder");
    let root = p.canonicalize()?;
    ensure!(
        root.parent().is_some() && !std::env::current_dir()?.canonicalize()?.starts_with(&root),
        "Choose a document folder outside the app"
    );
    let mut temp = tempfile::NamedTempFile::new_in(&data)?;
    use std::io::Write;
    temp.write_all(&serde_json::to_vec(&json!({"folder":root}))?)?;
    temp.as_file().sync_all()?;
    temp.persist(&cfg)?;
    Ok(Some(root))
}
pub fn run_cli() -> Result<()> {
    match std::env::args().nth(1).as_deref() {
        Some("setup") => return platform::setup(),
        Some("doctor") => return platform::doctor(),
        Some("import-python") => {
            let args = std::env::args_os().collect::<Vec<_>>();
            ensure!(
                args.len() == 4,
                "Usage: semantic-cloud import-python DATABASE FOLDER"
            );
            let root = PathBuf::from(&args[3]).canonicalize()?;
            ensure!(root.is_dir(), "Folder must be a directory");
            let mut engine = Engine::open(Some(root))?;
            println!(
                "Imported {} documents",
                engine.import_python(std::path::Path::new(&args[2]))?
            );
            return Ok(());
        }
        Some("--help" | "-h") => {
            println!("semantic-cloud [FOLDER]\nsemantic-cloud setup\nsemantic-cloud doctor\nsemantic-cloud import-python DATABASE FOLDER\nSet SC_DATA_DIR for portable storage, SC_MODEL_DIR for model assets, SC_QUERY for one-shot JSON search.");
            return Ok(());
        }
        _ => {}
    }
    let mut e = Engine::open(folder()?)?;
    if let Ok(query) = std::env::var("SC_QUERY") {
        e.scan()?;
        println!(
            "{}",
            serde_json::to_string_pretty(&e.search("local", &query, "", false)?)?
        );
        return Ok(());
    }
    let bot = meta::Bot::load()?;
    let requested_port = std::env::var("SC_PORT")
        .unwrap_or_else(|_| "8765".into())
        .parse::<u16>()?;
    let server = Server::http(("127.0.0.1", requested_port)).map_err(|x| anyhow::anyhow!("{x}"))?;
    let port = server.server_addr().to_ip().unwrap().port();
    let webhook = if bot.is_some() {
        let port = std::env::var("WEBHOOK_PORT")
            .unwrap_or_else(|_| "8766".into())
            .parse::<u16>()?;
        Some(Server::http(("127.0.0.1", port)).map_err(|x| anyhow::anyhow!("{x}"))?)
    } else {
        None
    };
    println!("http://127.0.0.1:{port}");
    let mut last = None;
    loop {
        if last.is_none_or(|t: Instant| t.elapsed() >= Duration::from_secs(5)) {
            if let Err(err) = e.start_scan() {
                eprintln!("Scan failed: {err}")
            }
            last = Some(Instant::now())
        }
        e.poll_scan()?;
        let public = if let Some(w) = &webhook {
            w.try_recv()?
        } else {
            None
        };
        let (mut r, is_webhook) = if let Some(r) = public {
            (r, true)
        } else if let Some(r) = server.recv_timeout(Duration::from_millis(30))? {
            (r, false)
        } else {
            continue;
        };
        let result = (|| -> Result<Reply> {
            ensure!(r.url().starts_with('/'), "Invalid route");
            let url = url::Url::parse(&format!("http://localhost{}", r.url()))?;
            if is_webhook {
                if url.path() == "/webhook" {
                    return bot.as_ref().unwrap().handle(&mut e, &mut r, &url);
                }
                return Ok((
                    404,
                    "application/json",
                    br#"{"error":"Not found"}"#.to_vec(),
                ));
            }
            local(&mut e, &mut r, &url, port)
        })();
        let (status, mime, data) = result.unwrap_or_else(|err| {
            eprintln!("Request failed: {err}");
            (
                400,
                "application/json",
                br#"{"error":"Request failed. Check the local console."}"#.to_vec(),
            )
        });
        let mut res = Response::from_data(data).with_status_code(status);
        for (k, v) in [
            ("Content-Type", mime),
            ("Cache-Control", "no-store"),
            ("X-Content-Type-Options", "nosniff"),
            (
                "Content-Security-Policy",
                "default-src 'self'; frame-ancestors 'none'",
            ),
        ] {
            res.add_header(Header::from_bytes(k.as_bytes(), v.as_bytes()).unwrap())
        }
        let _ = r.respond(res);
    }
}

#[test]
#[ignore = "requires local MiniLM assets"]
fn local_routes() -> Result<()> {
    use tiny_http::{Method::*, TestRequest};
    let mut engine = Engine::with_db(None, rusqlite::Connection::open_in_memory()?)?;
    let mut call = |method, path: &str, body: &'static str| -> Result<Value> {
        let mut request = TestRequest::new()
            .with_header("Host: localhost:8765".parse().unwrap())
            .with_path(path)
            .with_method(method)
            .with_body(body)
            .into();
        let url = url::Url::parse(&format!("http://localhost:8765{path}"))?;
        let (status, _, bytes) = local(&mut engine, &mut request, &url, 8765)?;
        ensure!(status < 300, "Request failed");
        Ok(serde_json::from_slice(&bytes)?)
    };
    assert_eq!(
        call(Post, "/api/files?name=test.txt", "Invoice number 8124")?["id"],
        1
    );
    assert_eq!(call(Get, "/api/search?q=invocie", "")?["total"], 1);
    assert!(call(Get, "/api/suggest?q=invo", "")?["suggestions"]
        .as_array()
        .unwrap()
        .iter()
        .any(|v| v["kind"] == "file" && v["id"] == 1));
    assert_eq!(call(Get, "/api/search?q=invoice%208125", "")?["total"], 0);
    assert_eq!(
        call(Get, "/api/files/1", "")?["body"],
        "Invoice number 8124"
    );
    assert_eq!(call(Post, "/api/files/1/star", "")?["starred"], true);
    assert_eq!(call(Get, "/api/search?starred=1", "")?["total"], 1);
    call(Delete, "/api/files/1", "")?;
    assert_eq!(call(Get, "/api/status", "")?["chunks"], 0);
    assert_eq!(call(Get, "/api/search?q=invoice", "")?["total"], 0);
    Ok(())
}

/// In-process adapter shared by the Tauri window and the HTTP application.
/// It owns one encoder. Extraction continues through Engine's worker queue.
pub struct DesktopService {
    engine: Engine,
    model: PathBuf,
    last_scan: Option<Instant>,
}
impl DesktopService {
    pub fn open(bundled_model: Option<PathBuf>) -> Result<Self> {
        let data = platform::data_dir()?;
        let config = data.join("config.json");
        let root = if config.exists() {
            let value: Value = serde_json::from_slice(&fs::read(config)?)?;
            value["folder"].as_str().map(PathBuf::from)
        } else {
            None
        };
        let model = if let Some(path) = bundled_model.filter(|p| {
            std::env::var_os("SC_MODEL_DIR").is_none() && p.join("model.onnx").is_file()
        }) {
            path
        } else {
            platform::model_dir()?
        };
        Ok(Self {
            engine: Engine::open_with_model(root, model.clone())?,
            model,
            last_scan: None,
        })
    }
    pub fn tick(&mut self) -> Result<()> {
        if self
            .last_scan
            .is_none_or(|t| t.elapsed() >= Duration::from_secs(5))
        {
            self.engine.start_scan()?;
            self.last_scan = Some(Instant::now());
        }
        self.engine.poll_scan()
    }
    pub fn request(&mut self, path: &str, method: &str, body: Vec<u8>) -> Result<Value> {
        ensure!(body.len() <= LIMIT, "File exceeds 32 MiB");
        let url = url::Url::parse(&format!("http://localhost/api/{path}"))?;
        let (code, _, bytes) = route(&mut self.engine, method, &url, Some(body))?;
        ensure!(code < 400, "Request failed ({code})");
        Ok(serde_json::from_slice(&bytes)?)
    }
    pub fn choose_folder(&mut self, path: PathBuf) -> Result<String> {
        let root = path.canonicalize()?;
        ensure!(
            root.is_dir() && root.parent().is_some(),
            "Choose a document folder"
        );
        let data = platform::data_dir()?;
        platform::create_private_dir(&data)?;
        ensure!(
            !data.starts_with(&root),
            "Choose a folder outside application data"
        );
        let engine = Engine::open_with_model(Some(root.clone()), self.model.clone())?;
        use std::io::Write;
        let mut temp = tempfile::NamedTempFile::new_in(&data)?;
        temp.write_all(&serde_json::to_vec(&json!({"folder":root}))?)?;
        temp.as_file().sync_all()?;
        temp.persist(data.join("config.json"))?;
        self.engine = engine;
        self.last_scan = None;
        Ok(root.to_string_lossy().into_owned())
    }
}

#[test]
#[ignore = "requires local MiniLM assets"]
fn desktop_adapter_reuses_search_without_http() -> Result<()> {
    let mut service = DesktopService {
        engine: Engine::with_db(None, rusqlite::Connection::open_in_memory()?)?,
        model: platform::model_dir()?,
        last_scan: None,
    };
    let uploaded = service.request(
        "files?name=invoice.txt",
        "POST",
        b"Invoice number 8124".to_vec(),
    )?;
    assert_eq!(uploaded["id"], 1);
    assert_eq!(
        service.request("search?q=invoice", "GET", vec![])?["total"],
        1
    );
    let suggestions = service.request("suggest?q=invo", "GET", vec![])?;
    assert!(suggestions["suggestions"]
        .as_array()
        .unwrap()
        .iter()
        .any(|v| v["id"] == 1));
    assert_eq!(
        service.request("files/1/star", "POST", vec![])?["starred"],
        true
    );
    service.tick()?;
    service.request("files/1", "DELETE", vec![])?;
    assert_eq!(
        service.request("search?q=invoice", "GET", vec![])?["total"],
        0
    );
    Ok(())
}
