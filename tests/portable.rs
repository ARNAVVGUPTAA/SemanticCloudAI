use serde_json::Value;
use std::{
    fs,
    io::{BufRead, BufReader},
    path::Path,
    process::{Child, Command},
    time::{Duration, Instant},
};
fn command(data: &Path) -> Command {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_semantic-cloud"));
    cmd.current_dir(data)
        .env("SC_DATA_DIR", data.join("state"))
        .env(
            "SC_MODEL_DIR",
            std::env::var_os("SC_MODEL_DIR")
                .map(std::path::PathBuf::from)
                .unwrap_or_else(|| Path::new(env!("CARGO_MANIFEST_DIR")).join("model")),
        )
        .env_remove("ENABLE_META")
        .env_remove("WATCH_DOWNLOADS")
        .env_remove("SC_QUERY");
    cmd
}
#[test]
#[ignore = "requires MiniLM, Poppler and English Tesseract"]
fn portable_cli() {
    let data = tempfile::tempdir().unwrap();
    let root = data.path().join("Documents with spaces");
    fs::create_dir(&root).unwrap();
    fs::write(
        root.join("fifth.txt"),
        "Grade Card\nAlex Lee\nSemester Fifth",
    )
    .unwrap();
    fs::write(
        root.join("invoice.png"),
        include_bytes!("fixtures/invoice.png"),
    )
    .unwrap();
    fs::write(
        root.join("receipt.pdf"),
        include_bytes!("fixtures/receipt.pdf"),
    )
    .unwrap();
    let query = |q: &str| -> Vec<Value> {
        let output = command(data.path())
            .arg(&root)
            .env("SC_QUERY", q)
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        serde_json::from_slice(&output.stdout).unwrap()
    };
    assert_eq!(query("invocie 8124")[0]["name"], "invoice.png");
    assert_eq!(query("Berlin")[0]["name"], "receipt.pdf");
    assert_eq!(query("alex fifth semester")[0]["name"], "fifth.txt");
    assert!(query("alex fourth semester").is_empty());
    fs::remove_file(root.join("fifth.txt")).unwrap();
    assert!(query("alex fifth semester").is_empty());
    let cfg: Value =
        serde_json::from_slice(&fs::read(data.path().join("state/config.json")).unwrap()).unwrap();
    assert_eq!(
        Path::new(cfg["folder"].as_str().unwrap()),
        root.canonicalize().unwrap()
    );
}
struct Running(Child);
impl Drop for Running {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}
#[test]
#[ignore = "requires sockets and MiniLM"]
fn live_http() {
    let data = tempfile::tempdir().unwrap();
    let mut process = Running(
        command(data.path())
            .env("WATCH_DOWNLOADS", "0")
            .env("SC_PORT", "0")
            .stdout(std::process::Stdio::piped())
            .spawn()
            .unwrap(),
    );
    let mut reader = BufReader::new(process.0.stdout.take().unwrap());
    let mut url = String::new();
    reader.read_line(&mut url).unwrap();
    assert!(
        url.starts_with("http://127.0.0.1:"),
        "Server failed to start"
    );
    let url = url.trim();
    let http = reqwest::blocking::Client::builder()
        .timeout(Duration::from_secs(10))
        .build()
        .unwrap();
    assert!(http
        .get(url)
        .send()
        .unwrap()
        .text()
        .unwrap()
        .contains("Find your files"));
    let response = http
        .post(format!("{url}/api/files?name=test.txt"))
        .body("Invoice 8124")
        .send()
        .unwrap();
    assert_eq!(response.status(), 201);
    let result: Value = http
        .get(format!("{url}/api/search?q=invocie"))
        .send()
        .unwrap()
        .json()
        .unwrap();
    assert_eq!(result["total"], 1);
    assert!(http
        .get(format!("{url}/api/status"))
        .header("Origin", "http://example.com")
        .send()
        .unwrap()
        .status()
        .is_client_error());
    let started = Instant::now();
    let info: Value = http
        .get(format!("{url}/api/status"))
        .send()
        .unwrap()
        .json()
        .unwrap();
    assert_eq!(info["files"], 1);
    assert!(started.elapsed() < Duration::from_secs(5));
}
