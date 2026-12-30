# Semantic Cloud

Search PDFs, images and text files locally using SQLite FTS5 and a quantized MiniLM encoder. The optional WhatsApp bridge can save and retrieve originals. Search and OCR run on the CPU without a generative model.

**Privacy before first run** — Setup asks which folder to monitor. Press Enter to use the suggested downloads directory. Set `WATCH_DOWNLOADS=0` to disable monitoring. The local web API has no login. Keep it on loopback. The index contains plaintext extracted from documents. The configured owner's group searches post files and filenames to everyone in the group.

## Rust application

The native Tauri window lives in `src-tauri/`. See [desktop instructions](RUST.md#tauri-desktop-window) for its separate dependency fetch and current verification status.

The Rust backend and portable build instructions are documented in [RUST.md](RUST.md). Start with `scripts/setup.sh` on Linux/macOS or `scripts/setup.ps1` on Windows. It includes CPU MiniLM inference, SQLite search, OCR through native tools and background extraction. Windows/macOS build verification is defined in `.github/workflows/rust.yml` and awaits a run. The sections below describe the original Python implementation.

## Source layout

| Files | Responsibility |
|---|---|
| `server.py`, `web/` | Local API and browser interface |
| `engine.py`, `encoder.py` | SQLite index, vector search and local inference |
| `extraction.py`, `scan.py` | Upload validation, text extraction and OCR |
| `query.py`, `metadata.py` | Query normalization, tags and document classification |
| `downloads.py` | File monitoring and original-file verification |
| `whatsapp.py`, `bridge.js`, `cloud.js`, `bot.js` | Isolated storage, commands and WhatsApp connection |

## Publishing changes

The root `.gitignore` allows only explicitly listed source files. Add an exception when introducing a new public file. Keep databases, input documents, credentials, browser profiles, QR codes and evaluation data private. Review `git status --short` and `git diff --cached` before committing. Ignore rules do not remove files already tracked or saved in history.

## Run

Use Python 3.11 or 3.12 with venv, curl and an internet connection for initial setup.

```sh
./setup.sh
.venv/bin/python -m unittest -v
.venv/bin/python server.py
```

The local setting lives in `.semantic-cloud.json` and is excluded from Git. For unattended setup, use `./setup.sh --folder "$HOME/Documents"`. To change the directory later, stop the server, run `python3 library_config.py`, and restart the server and desktop integrations. Each folder has a separate SQLite library, including its manual uploads and stars. Selecting the original folder restores its library. Existing installations without configuration keep using ~/Downloads and library.sqlite3. WhatsApp uploads stay in isolated storage.

Open http://127.0.0.1:8765. The runtime uses local assets only. The installer fetches the Xenova/all-MiniLM-L6-v2 quantized ONNX encoder and tokenizer from Hugging Face and installs ONNX Runtime, NumPy, PyMuPDF and RapidOCR. No text generation. PDF pages use OCR when the text layer is blank or heavily fragmented. For noisy scans, the pipeline suppresses faint watermark patterns before recognition and groups words by row. Verify table cells against the original. OCR indexes visible text only. Upload limit is 32 MiB per file. Import trusted files only.

For keyword mode without a model, run `python server.py` with NumPy and SQLite FTS5. PDF text extraction can use pdftotext. Images and scans require the full setup. Restart after installing the model to embed existing documents. The lower left mode indicator and Diagnostics show which engine is active.

## Search behavior

FTS5 requires every significant query word, with a small vocabulary of variants. MiniLM uses normalized mean pooling over 256-token windows with 40 tokens of overlap. Each chunk occupies 384 bytes of INT8 vector data. The first semantic search after an index change builds an in-memory matrix. Later queries scan it in batches and use the best matching chunk per document. Search results prioritize all-term matches, then semantic matches, then vocabulary matches. Numbers and alphanumeric codes must also appear as tokens. A search can return zero files.

The initial cosine cutoff of 0.68 is an uncalibrated heuristic. It applies only to semantic matches. Exact terms can still appear in irrelevant context. Cosine similarity is not a probability. For higher precision, evaluate real near-misses and queries that should find nothing. Restart with e.g. `MIN_SCORE=0.75 .venv/bin/python server.py` and compare. Long queries are limited to 500 characters and 64 distinct significant terms.

## Debug HTTP requests

```sh
base=http://127.0.0.1:8765/api
curl "$base/status"
curl --data-binary @example.pdf "$base/files?name=example.pdf"
curl -G "$base/search" --data-urlencode 'q=research funding' -d 'type=PDF&starred=0'
curl "$base/files/1"
curl -X POST "$base/files/1/star"
curl -X DELETE "$base/files/1"
```

Use GET /api/search without parameters to list IDs. The search response includes elapsed server milliseconds and a match reason per file. A null score means no qualifying semantic score. Upload raw bytes and URL-encode filenames. The server binds to loopback with no authentication. File processing and search share a lock, so large imports can delay queries.

## Measurement

Run `python benchmark.py` for warm synthetic retrieval on 8,000 one-chunk files. It excludes HTTP, model inference and browser time. Run `python evaluate.py labels.json` against the running server for measured precision, recall, false answers and latency. Supply a JSON map of queries to all relevant IDs, for example `{"travel receipt":[1,3],"unrelated query":[]}`. Keep a separate set for final evaluation.

## Semantic metadata

Restart the server after upgrading. Existing files are tagged automatically at startup. GET /api/files/{id} returns a metadata object containing tags and any recognized document type, institution and academic year. The preview keeps the original extracted text in a disclosure below the tags.

The initial vocabulary in metadata.py covers nine topics. Explicit phrases and MiniLM chunk similarity assign tags. Queries match indexed tag words or a high-similarity example. The separate example cutoff is 0.80. These are retrieval hints, not verification of a person's current status. Check the dated source text. Increment the version prefix in Index when changing extraction rules to regenerate existing tags.

**Add folder** imports supported files from the selected directory and all its subdirectories once. Relative paths include the selected folder name. Unsupported formats are skipped. Failed files appear in an expandable list. Reimporting the same path and extracted text reuses its index entry. Changed content creates a separate entry. Only the configured directory is monitored automatically.

## Chat-style search

GET /api/search accepts conversational requests such as “send me Alex's 5th semster grdae crad pls”. The parser strips common request phrases and recognizes semester marks and results. For unfamiliar English words of 4–24 letters it tries one insertion, deletion, substitution or adjacent swap per word. It checks a small document vocabulary first, then words in the local index, skipping ambiguous candidates within each tier. Numeric codes stay literal. Successful spelling changes appear in the result's corrections map and above the results.

Search can use only indexed evidence. “Sent me on WhatsApp” is treated as conversational wording. The index does not know who sent a file or when it was shared. Local search works without the optional WhatsApp bridge.

## WhatsApp Business Platform integration

This optional integration uses [Meta’s Cloud API](https://developers.facebook.com/documentation/business-messaging/whatsapp/overview). It requires Node.js 22.13+ with built-in SQLite. There are no npm runtime dependencies. The browser-based client has been removed. Stop any old bot process and revoke the old session in WhatsApp under Linked devices. Existing personal indexes and the local allowlist stay in place.

### Setup

1. Start the Python server. Keep port 8765 private.
2. Follow [Meta’s getting started guide](https://developers.facebook.com/documentation/business-messaging/whatsapp/get-started) to create an app with WhatsApp. For development use the provided test business number, add and verify your personal number as a test recipient, and use your personal account to message the business number. You cannot drive this bot from Message yourself.
3. Run `./start-bot.sh` to initialize local configuration. On first use it prompts for approved users in international digits and creates `.whatsapp/meta.env` with a random verification token. The process stops until credentials are populated. Use `./start-bot.sh --configure` to replace the approved list.
4. Edit the **private** `.whatsapp/meta.env`. Set `META_PHONE_NUMBER_ID` to the business phone number ID, `META_ACCESS_TOKEN` to a token authorized for WhatsApp messaging and `META_APP_SECRET` to the Meta app secret. Leave the generated `META_VERIFY_TOKEN` in place. The example file must remain blank. Replace temporary tokens before expiry.
5. For personal library access, put your own approved sender number in `.whatsapp/owner` on one line, including country code and digits only. This is the user's phone number, separate from Meta's phone number ID. Restart the bot after changing the owner.
6. Run `./start-bot.sh` again. Publish only `http://127.0.0.1:8766/webhook` through an HTTPS reverse proxy. Preserve the request body and signature header. Keep the local library and bridge port private. In the Meta app's WhatsApp configuration set the callback URL to your HTTPS URL ending in `/webhook`, enter the generated verification token and subscribe to `messages`. Ensure the app is subscribed to the WhatsApp Business Account. See [Meta's webhook instructions](https://developers.facebook.com/documentation/business-messaging/whatsapp/webhooks/create-webhook-endpoint).
7. Send `!test` from an approved phone to the business number, then try `!find my fifth sem marks`. Both the server and the webhook process must be running.

### Commands and privacy

| Command | Action |
|---|---|
| `!test`, `!help` | Check connectivity or list instructions |
| `!save` | Save to the sender's personal index |
| `!find <words>`, `!get <id>` | Search or fetch a personal file |
| `!share` | Add an attachment to the current API group's shared index |
| `!gfind <words>`, `!gget <id>` | Search or fetch a shared file in that group |

Caption a supported attachment with a save command or reply to your own attachment in the same chat within 24 hours. Uncaptioned media references are retained locally for this purpose. Search returns one file automatically or up to five choices. Local limits and Meta's [media restrictions](https://developers.facebook.com/documentation/business-messaging/whatsapp/business-phone-numbers/media) both apply.

[Meta Groups API](https://developers.facebook.com/documentation/business-messaging/whatsapp/groups) requires an Official Business Account. The bridge accepts group events from eligible API groups. Existing personal groups cannot be imported by this code. Group commands use the group ID from the signed webhook. New groups have separate storage from legacy groups. The owner's personal searches in a group post files and filenames to everyone there. Other users' personal results go by direct message, subject to Meta's messaging window. Use direct chats for sensitive requests.

OCR, indexing and search run locally. WhatsApp delivery sends files and replies through Meta. Each approved user has separate storage on the laptop. The laptop owner can read these files. Removing a number stops access and retains the data. Keep `.whatsapp/` private. The webhook validates HMAC signatures, queues commands in SQLite and retains delivery IDs for eight days to suppress retries. Completed commands are cleared. A failed command is logged and must be sent again. Review Meta's business messaging policies before deployment.

### Local bridge API

The server generates `.whatsapp/token`. Each request needs `Authorization: Bearer <token>` and `X-Sender: <approved digits>`. The token is a privileged local credential that can impersonate approved senders. Never distribute it or publish the API.

- POST `/api/whatsapp/download?name=example.pdf` with raw bytes. Supported readable files up to 32 MiB are saved under `~/Downloads/Semantic Cloud/<sender>/<sha256>/<filename>` and indexed. PDF, JPEG, PNG, TXT and Markdown extraction uses the same local OCR pipeline as the UI.
- GET `/api/whatsapp/search?q=example` returns at most five matches and the total.
- GET `/api/whatsapp/files/3` returns original bytes after verifying the stored hash. The X-Filename header contains the URL-encoded filename.

Run `node test_bot.js` and `.venv/bin/python -m unittest` to test locally without linking a live account.

## Automatic folder monitoring

While server.py runs it checks the selected folder recursively every five seconds after each scan. Files must be stable across two scans. Existing matching text and vectors are reused. First-time verification may run OCR. The watcher skips hidden paths, symbolic links and the reserved Semantic Cloud subfolder. It accepts the same file formats and 32 MiB limit as manual uploads. Changes refresh the index, and deleting a monitored file removes its linked record. Manual removal suppresses reindexing until the file changes. Diagnostics reports linked and failed counts. Set WATCH_DOWNLOADS=0 before starting the server to disable monitoring and WhatsApp access to monitored files.

Only the approved number recorded in .whatsapp/owner can search verified local files through !find. Use a direct chat with the business number for private results. Use !get d42 for a listed local file ID. Original file bytes are checked against a stored hash before delivery. Shared !gfind and !gget never access the personal library. Group members can see the text of any command sent to the group. Use !help there to check the bot is active.

Send `!test` to check WhatsApp command handling in the current chat independently of the API. `!get` accepts a description as well as an ID.

## GNOME Files (Nautilus)

Install the Python extension loader (on Arch or CachyOS, `sudo pacman -S --needed nautilus-python`). With the local database initialized, run these commands as your desktop user.

```sh
.venv/bin/python nautilus_cloud.py install
nautilus -q
```

Restart the Python server with folder monitoring enabled. Reopen Files, select **Semantic Cloud**, press **Ctrl+F** and type a description. Click a semantic match below the search field to open the original. Files still shows its own ordinary results in the main pane. The extension uses GTK and internal Nautilus widget names, which may change across releases. A fallback under **Scripts → Search Semantic Cloud** uses Zenity and GIO.

The sidebar contains symbolic links. Editing a linked file changes the original. The integration excludes WhatsApp storage and records without linked originals.

## GNOME Activities search

Run `./install-shell.sh` as your desktop user after initializing the database. This targets CachyOS with system Python, PyGObject, GNOME Shell SearchProvider2, Nautilus, and desktop-file-utils. Only the provider registration in /usr/local/share/gnome-shell/search-providers requires sudo. The desktop entry and D-Bus activation file are installed per user. Log out and back in, then enable Semantic Cloud under Settings → Search if necessary.

Press Super and type at least three characters. The provider returns up to ten indexed originals. Selecting a result opens it in its default app. Selecting the provider opens the full results in Files. The provider receives overview queries even when you are searching for other apps. It uses the local HTTP server when available and a short-lived local lookup process otherwise. It exits after 60 idle seconds. No WhatsApp files are included. Run `./install-shell.sh --remove` to unregister the provider and leave the sidebar library intact.
