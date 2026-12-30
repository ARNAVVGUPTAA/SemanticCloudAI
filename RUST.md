# Semantic Cloud in Rust

The Rust service runs the document library, MiniLM inference, SQLite search, folder monitoring and optional Meta adapter. It serves the existing browser interface. It requires no Python or Node runtime. Native GNOME/Nautilus integrations from the original implementation remain separate Linux clients.

## Tauri desktop window

A Tauri 2 shell is implemented in `src-tauri/`. It embeds the HTML, CSS and JavaScript and calls the shared Rust library through IPC. The desktop process owns one encoder. No local HTTP service, Python service or Node runtime is started. Use **Watch folder** for the native directory picker. Add files and Add folder still import through the existing interface.

On CachyOS, install Tauri's native development prerequisites if missing.

```sh
sudo pacman -S --needed webkit2gtk-4.1 base-devel curl wget file openssl librsvg
cargo fetch --manifest-path src-tauri/Cargo.toml
cargo run --manifest-path src-tauri/Cargo.toml
```

The Tauri crate added to the root manifest was moved into the desktop crate so command-line builds do not compile the GUI stack. `tauri-plugin-dialog` provides the native folder picker. No JavaScript build tool or npm install is required.

For a release executable, run `cargo build --release --manifest-path src-tauri/Cargo.toml`. It needs the ONNX Runtime library beside the executable, and Poppler/Tesseract installed as described below. Native installers can be built with the Tauri CLI after the desktop build passes. See the [official Tauri prerequisites](https://v2.tauri.app/start/prerequisites/) for macOS and Windows.

The shell source and IPC adapter are in place. Its first compilation is awaiting Tauri's remaining Rust dependencies, which this session cannot download because crates.io DNS resolution fails. The desktop window itself has not been launched or verified yet. The core adapter and browser build are tested separately.

## Linux

Install Rust and the document tools. On CachyOS or Arch, use the following command.

```sh
sudo pacman -Syu --needed rust base-devel pkgconf openssl poppler tesseract tesseract-data-eng
```

On Ubuntu, install Rust separately and install the system dependencies.

```sh
sudo apt-get install build-essential pkg-config libssl-dev poppler-utils tesseract-ocr tesseract-ocr-eng
```

From the checkout, run the setup script, then launch the service with the folder you want to monitor.

```sh
./scripts/setup.sh
./target/release/semantic-cloud "$HOME/Downloads"
```

## macOS

Install the Rust toolchain and Apple's command-line build tools. [Homebrew supplies Poppler](https://formulae.brew.sh/formula/poppler) and [Tesseract with English language data](https://formulae.brew.sh/formula/tesseract).

```sh
xcode-select --install
brew install rust poppler tesseract
./scripts/setup.sh
./target/release/semantic-cloud "$HOME/Downloads"
```

## Windows

Install Rust with the MSVC toolchain and Visual Studio Build Tools with Desktop development with C++. In an administrator PowerShell with Chocolatey installed, install [Poppler](https://community.chocolatey.org/packages/poppler) and [Tesseract](https://community.chocolatey.org/packages/tesseract).

```powershell
choco install poppler tesseract --yes
```

Open a new PowerShell in the checkout and run the following commands.

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\setup.ps1
.\target\release\semantic-cloud.exe "$env:USERPROFILE\Downloads"
```

The app checks PATH, the usual Tesseract Program Files directory and Chocolatey's bin directory. If a tool is installed elsewhere, set its full path with SC_PDFTOTEXT, SC_PDFTOPPM or SC_TESSERACT. Paths containing spaces work without additional escaping in environment variable values.

## First run and updates

Open http://127.0.0.1:8765 after starting the service. Supplying a folder saves it. Subsequent launches without a folder use that saved setting. Without an existing setting, the terminal prompts for a directory. An empty answer disables monitoring for that run. Set WATCH_DOWNLOADS=0 to disable monitoring explicitly. Folder selection does not move your originals.

The first build downloads Rust dependencies and ONNX Runtime. The setup command copies valid existing model files or downloads the quantized MiniLM model and tokenizer. It verifies their expected SHA-256 values and checks the extraction tools. Subsequent local searches need no internet connection.

Run `semantic-cloud doctor` to check the model, OCR language and native tools. The executable needs its ONNX Runtime library beside it. Copy the full package when moving an installation.

| Platform | Default data directory |
| --- | --- |
| Linux | $XDG_DATA_HOME/semantic-cloud or ~/.local/share/semantic-cloud |
| macOS | ~/Library/Application Support/SemanticCloud |
| Windows | %LOCALAPPDATA%\SemanticCloud |

SC_DATA_DIR overrides the data directory. SC_MODEL_DIR overrides the model location. The app also finds a model directory beside its executable or in a development checkout. SC_TOOLS_DIR can point to native PDF/OCR executables. SC_PORT changes the loopback port. SC_QUERY performs a scan, prints search results as JSON and exits.

```sh
env SC_QUERY="fifth semester grade card" ./target/release/semantic-cloud "$HOME/Downloads"
```

Each selected directory has its own Rust database. The original Python database has a different schema. Import its extracted text and stars with the following command. The importer opens the old database read-only, rebuilds embeddings and skips previously imported contents. It reconnects watched originals when their saved hashes match. Bot storage requires a separate migration.

```sh
./target/release/semantic-cloud import-python ./library.sqlite3 "$HOME/Downloads"
```

 Earlier Rust builds stored databases in the launch directory. If one exists there, startup tells you which file to move to the data directory. Stop the old service first. Alternatively, set SC_DATA_DIR to that old directory to continue using it in place.

## Indexing behavior

The watcher checks file metadata every five seconds. Unchanged files skip OCR and inference. Changed files are read and extracted by a worker thread. A bounded queue feeds the shared MiniLM session, so the application loads one encoder. Each completed document is committed transactionally. Search can run while OCR is pending, though embedding a long completed document can briefly delay a request.

Failed files are skipped until their size or modification time changes or the process restarts. Their count is visible in diagnostics. When a changed file fails extraction, its stale indexed contents are removed. Extraction subprocesses have a 90-second timeout. Deleted originals are removed from the index after a complete directory walk. Search caches vocabulary and vectors until the index changes or a different scope is queried.

Autocomplete offers indexed files and query completions, including one-edit fuzzy prefixes for alphabetic inputs of four or more characters. It respects the active file-type and starred filters. Select with the mouse, or use Up/Down then Enter. It uses index data without model inference.

The API serves file uploads, filters, previews, stars and deletion. Identical file-content hashes appear once in search and library lists. Matching watched copies take precedence when relevance is equal. Stars and index removal apply to all identical records in the local library. Different contents remain separate even when filenames match. Removing a monitored file from the index keeps it excluded until its size or modification time changes. Move the original out of the monitored folder to exclude it permanently.

## Meta adapter

ENABLE_META=1 enables the official Cloud API adapter with the META_* environment variables listed in meta.env.example. The allowlist and optional owner file live under whatsapp/ in the data directory. Signed webhooks use a separate loopback listener on WEBHOOK_PORT, default 8766. Forward only that webhook listener through your HTTPS reverse proxy. The private file API remains on its own loopback listener.

Personal queries receive direct replies. Shared group commands use group-scoped data. Meta credentials and a supported account are required for live delivery. The adapter's network delivery has not been tested in this environment. It lacks the old bridge's quoted-attachment handling and separate Downloads copies.

## Verification and packages

```sh
cargo fmt --check
cargo test --locked
cargo test --locked -- --include-ignored
cargo build --release --locked
./scripts/package.sh
```

The ignored tests require the local MiniLM model, extraction tools and socket access. They include real inference, OCR, a PDF, paths with spaces, launching from an unrelated directory, file changes and live HTTP requests. They fail if required facilities are missing.

On Windows, run `./scripts/package.ps1` to package the release executable, runtime and model. Both packaging scripts create dist/semantic-cloud and refuse to overwrite an existing package. Poppler and Tesseract must still be installed on the destination computer. These are unsigned portable packages, not graphical installers.

The workflow in .github/workflows/rust.yml builds and tests Ubuntu x64, Windows x64 and macOS Apple Silicon, then uploads platform artifacts. A workflow definition alone is not evidence that a platform passed. Windows and macOS results are pending an actual workflow run.

Linux unit and real-model tests, CLI OCR/PDF tests and relocation checks passed locally. The sandbox denies socket binding, so the live HTTP test fails here at startup. Retrieval accuracy needs a representative labelled dataset. The 0.68 cutoff is a heuristic and does not guarantee correct results.
