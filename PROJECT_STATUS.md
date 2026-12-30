# Semantic Cloud — implementation status

Semantic Cloud helps you recover a file from a description. For example, “Alex fifth semester grade card” should find a grade card even if the filename is opaque. The result is a ranked list of files. A preview displays extracted text. The embedding is a separate numeric representation used internally to compare meanings. There is no generative model.

## Existing implementation

The Python service serves the browser library on loopback. Pick a monitored directory or import individual files and folders. The watcher walks supported files every five seconds while the service runs. It compares filesystem stamps and skips unchanged files. It does not run when the service is stopped. The service limits individual inputs to 32 MiB.

PDF text comes from PyMuPDF or a command-line fallback. RapidOCR handles images and scanned pages. The scan pipeline includes watermark suppression and row grouping. It cannot reliably recover every name or table cell. Images without readable text have no visual object search.

SQLite stores extracted text, filenames, stars, metadata and vectors. MiniLM runs locally on CPU with a quantized ONNX model. The tokenizer uses 256-token windows with 40 tokens of overlap. Mean pooling and quantization produce 384 signed bytes per chunk. An in-memory matrix accelerates repeat searches. The 384 bytes exclude runtime memory, the model, text and index overhead.

Search combines FTS5, a small vocabulary, conservative typo correction, semantic tags and the best matching chunk. Numeric identifiers constrain semantic hits. Academic rules distinguish transcript forms, transcripts and grade cards. The default 0.68 cosine threshold is experimental. A match can be wrong and a search can return nothing. Use evaluate.py with manually labelled queries to measure quality.

The browser supports filters, stars, previews, diagnostics and index removal. Manual browser uploads index content without keeping a retrievable original. Monitored originals are verified before retrieval. GNOME Shell and the Nautilus extension provide Linux search surfaces. The Nautilus extension shows suggestions beside native search. The Node bridge implements signed Meta webhooks, personal and group commands, and allowlisted access. Owner queries in groups can disclose personal documents to that group. Slack and paid desktop installers are pending.

## Rust implementation

The Rust backend now builds on Linux and runs independently of Python and Node. It serves the existing browser UI, so browser JavaScript remains part of the frontend. Windows/macOS have platform-specific paths, tool discovery, setup instructions and a CI build/test matrix. Those two OS builds have not run in this environment.

| Source | Responsibility |
| --- | --- |
| src/main.rs, src/lib.rs | CLI entry point, local HTTP API, embedded browser assets and shared desktop adapter |
| src/platform.rs | Linux/Windows/macOS data locations, native tool discovery, checksum-verified model setup and dependency diagnostics |
| src/engine.rs | SQLite FTS5, ONNX Runtime inference, vector cache, PDF/OCR extraction, background folder scanning and Python library import |
| src/search.rs | Quantized pooling, cosine similarity, typo handling and academic filtering |
| src/meta.rs | Optional signed Meta webhook, scoped attachment storage and command replies |
| build.rs | Native runtime placement and relative library lookup |
| scripts/ | Unix/PowerShell setup and portable packaging |
| tests/portable.rs | Real binary tests for OCR, PDFs, relocation, paths with spaces and live HTTP |
| .github/workflows/rust.yml | Ubuntu, Windows and macOS builds, full tests and platform artifacts |

The watcher checks metadata every five seconds. A worker extracts changed documents and feeds a bounded queue, using one MiniLM session for encoding. Requests continue while OCR runs. Encoding a completed long document can still delay an individual request. Unchanged files skip extraction. Failed inputs are retried after a file change or process restart. Removing a watched item excludes it until its metadata changes. Complete directory scans remove deleted files. Model changes rebuild vectors transactionally.

Rust uses Poppler and Tesseract. The previous watermark suppression, semantic tagging and full query expansion have not been ported. Plain photographs have no object search. GNOME and Nautilus integrations are still the existing Linux clients. Python library import preserves text and stars, rebuilds embeddings, and reconnects unchanged monitored originals. It does not migrate WhatsApp attachment storage.

The Meta adapter is disabled by default. It uses a separate webhook listener, port 8766 by default, while the private API remains on port 8765. Live Meta delivery, quoted attachment handling and separate Downloads copies remain unverified or unfinished. Slack has not been implemented.

## Verified locally

Ten Rust tests pass with real MiniLM inference and SQLite. They cover academic constraints, typo correction, scoping, API handlers, changes, deletion, failed extraction, exclusions and idempotent Python imports duplicate upload/watched-file results, indexed autocomplete and the desktop adapter. Three JavaScript interaction tests cover keyboard selection, stale responses and request failure. The portable CLI test also passes with a PDF, a PNG, a folder containing spaces and an unrelated working directory. A relocated release package found its native runtime and model and retrieved the OCR invoice with “invocie 8124”.

The live HTTP test fails at server startup because this sandbox denies socket binding with Operation not permitted. GitHub DNS resolution also fails, preventing a remote CI run. Windows and macOS verification therefore remains pending. These are explicit test results, not a claim of full platform certification.

A semantic smoke test found a scholarship with “scholarship covering tuition fees” but missed the same file with “financial aid for university fees” at the 0.68 cutoff. Precision, recall and peak RAM need measurement on a representative corpus.

See [RUST.md](RUST.md) for installation, migration, packaging and environment settings. The original Python files and database remain available. No generative model has been introduced.

## Tauri shell and autocomplete

`src-tauri/` wraps the existing browser assets in a native Tauri 2 window. It invokes the shared Rust library directly and offers a native watched-folder picker. The core command-line app remains usable without GUI dependencies. Tauri dependencies are separate from the core manifest. The top-level tauri crate supplied during development was moved into the desktop manifest.

Autocomplete uses scoped indexed terms and filenames with conservative fuzzy prefixes. It presents matching files and query completions, respects type/star filters, deduplicates file contents and supports keyboard selection. A 120 ms debounce and stale-response guard keep old suggestions from replacing newer ones. Suggestions do not run the encoder.

The core compiles and its tests pass. The Tauri shell itself is awaiting dependency downloads and has not yet compiled or launched. Run `cargo fetch --manifest-path src-tauri/Cargo.toml` from a network-enabled terminal to make the desktop dependencies available, then continue desktop build verification.
