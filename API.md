# MAG HTTP API (v1)

Base: the server's own origin. No frontend ships with the package; if one is built, pass its directory as `--dist` and
any non-`/api/` path returns the file or `index.html`, so client-side routes like `/q/<id>` work. Server binds 127.0.0.1; access by ssh tunnel. No auth.
All JSON is UTF-8. Real captured examples: `examples/` next to this file (`c_stream.txt` = a full SSE stream of a dev question).

## Endpoints

| Method | Path | Body / query | Response |
|---|---|---|---|
| GET | `/api/health` | – | `{"ok": true, "index": "musique_dev", "busy": false, "waiting": 0}` |
| GET | `/api/indexes` | – | `{"indexes": [{"name", "passages", "active"}], "active": "musique_dev"}` |
| POST | `/api/search` | `{"question": str, "k"?: int 1–30 (default 10), "index"?: name}`; query `?stream=1` (default) | `text/event-stream` (below) |
| POST | `/api/search?stream=0` | same | `{"id", ...fields of the "done" (or "error") event, "events": [all events]}` |
| GET | `/api/history?limit=50` | – | `{"items": [{"id", "question", "index", "created", "elapsed", "top": [{"id","title"}×≤3], "status": "ok"|"error"}]}` newest first |
| GET | `/api/history/<id>` | – | `{"id", "question", "index", "created", "elapsed", "status", "events": [same event objects as the stream, in order]}`; 404 `{"error": "not found"}` |
| POST | `/api/library/sync` | `{"gateway"?: base URL of the gateway}` | `{"ok": true}`; the file library catches up with the gateway's files in the background (see "File library"). The gateway calls this itself; 400 when no gateway URL is known yet |
| GET | `/api/library/status` | – | `{"passages": live passages, "files": [{"path", "status": "indexing"|"indexed"|"unsupported"|"error", "error", "passages", "size", "updated"}], "syncing": bool, "last": the last sync's counts}` |
| POST | `/api/index` | `{"name": "[A-Za-z0-9_-]+", "documents": [{"title"?, "text", "source"?}]}` | `{"name", "passages"}`; 400/409 `{"error"}`. Builds BM25 at once; first-stage vectors are built (GPU) the first time a search opens the index. |

Errors: HTTP 4xx with `{"error": "message"}` (e.g. empty question → 400 `{"error": "question is empty"}`).
`created` is a Unix timestamp (seconds, float). `elapsed` is seconds since the search started (float, 2 decimals).

## Stream (`POST /api/search`)

Server-Sent Events over the POST response (use `fetch` + a stream reader; `EventSource` cannot POST).
Each event: `event: <type>\ndata: <json>\n\n`; the JSON always has `"type"` equal to the event name.
The connection closes after `done` or `error`. If the client disconnects, the search stops: a queued one leaves the
queue, a running one stops at its next event (within about a second) and frees its slot; it is saved to history with
status `cancelled`. The page relies on this: it starts a search whenever the user pauses typing and drops the previous one.
Lines starting with `:` are keep-alive comments (the server writes them to notice a closed connection); skip them.
One search runs at a time; while waiting, a `queued` event is sent first.

| type | when | fields |
|---|---|---|
| `queued` | another search is running | `position` (int, searches ahead) |
| `status` | switching index (~20 s; longer the first time an uploaded index is opened) | `message` |
| `start` | run begins | `id` (12 hex; also the history id → shareable `/q/<id>`), `question`, `index`, `created` |
| `turn` | after each agent turn (generation + its tool calls) | `turn` (1-based), `searches` [str] (queries issued this turn), `reads` [str], `chain` [str] (confirmed relation lines so far, format `"sub-question → answer [W001374#0]"`), `pending` [str] (open hops, start with `"? "`; may contain the placeholder `(第2跳的结果)` = "result of hop 2"), `hits` [[Passage]] (the results each search returned, in its order, one list per search, full text included so a page can show them before the first ranking; absent when no search), `done` (bool: the agent stopped this turn), `finalized` (bool: forced final turn), `elapsed` |
| `ranking` | after each pipeline stage | `stage` ∈ `agent` → `pool` → `repair` → `final` (always in this order), `elapsed`, `ranked` [Passage] (top k), `queries` [str] (only on `repair`: the queries written for a missing hop; may be empty). Also, interleaved with the agent's events, a plain search on the question itself runs beside the agent and sends `retrieve` (its first stage alone, BM25 + layer-4 vectors, ~0.15 s; top 10) and then `base` (after the 12-layer prefilter and the full judge, ~1.5 s; top 10). Only `/api/search` sends these two, not chat |
| `done` | end | `elapsed` (total), `stages` {`agent`,`pool`,`repair`,`select`: seconds}, `ranked` [Passage] (= the `final` list) |
| `error` | failure | `message` |

Passage: `{"id": "W001374", "title": "Major League Baseball schedule", "text": "The Major League Baseball (MLB) season …" (full passage), "score"?: float, "source"?: str}`.
`score` is present on `pool` and `repair` lists (pointwise judge score, higher = better; not comparable across questions);
`agent` and `final` lists are orders without scores. `source` only for uploaded indexes (original file / document).

Stage meaning (for UI labels): `agent` = the search agent's own evidence list (usable early, ~7 s); `pool` = re-ranked over a
wider pool; `repair` = after checking for a missing hop; `final` = next-hop selector (best quality, ~10–13 s).
Measured on one 4090 (100 dev questions, concurrency 1): agent list at 4.5 s, pool 6.4 s, repair 6.7 s, final 8.3 s (means; max 17.5 s).

## Example (abridged from examples/c_stream.txt; texts cut)

```
event: start
data: {"type": "start", "id": "8174c40ec4ab", "question": "When does regular season start in the league where a team has played the most games in the competition where they give out the MLB MVP award after?", "index": "musique_dev", "created": 1797035738.75}

event: turn
data: {"type": "turn", "turn": 2, "searches": ["MLB MVP award winners played for"], "reads": [], "chain": ["Which league gives out the MLB MVP award? → Major League Baseball [W001374#0]"], "pending": ["? Which team has played the most games in Major League Baseball?", "? When does the regular season start in (第2跳的结果) ?"], "finalized": false, "done": false, "hits": [[{"id": "W001374", "title": "Major League Baseball schedule", "text": "…"}, {"id": "W001369", "title": "World Series Most Valuable Player Award", "text": "…"}]], "elapsed": 5.3}

event: turn
data: {"type": "turn", "turn": 4, "searches": [], "reads": [], "chain": ["…3 lines…"], "pending": [], "finalized": false, "done": true, "elapsed": 7.33}

event: ranking
data: {"type": "ranking", "stage": "agent", "elapsed": 7.33, "ranked": [{"id": "W001374", "title": "Major League Baseball schedule", "text": "…"}, …]}

event: ranking
data: {"type": "ranking", "stage": "pool", "elapsed": 9.53, "ranked": [{"id": "W001374", "title": "…", "text": "…", "score": 2.25}, …]}

event: ranking
data: {"type": "ranking", "stage": "repair", "elapsed": 9.98, "ranked": […], "queries": ["who gives out the mlb mvp award after the season"]}

event: ranking
data: {"type": "ranking", "stage": "final", "elapsed": 12.61, "ranked": […]}

event: done
data: {"type": "done", "elapsed": 12.61, "stages": {"agent": 7.33, "pool": 2.19, "repair": 0.45, "select": 2.63}, "ranked": […]}
```

## Files (gateway)

Served by the Rust gateway (`gateway/`), not by `mag serve`; the gateway forwards every other `/api/*` path above
to the engine unchanged (search events stream through unbuffered). `path` is a `/`-separated path relative to
the storage root (leading / trailing `/` ignored; empty = root). Names may be any UTF-8 except control characters;
`.` and `..` segments and the name `.keep` are rejected (400). In URLs, percent-encode the path as usual.

| Method | Path | Body / query | Response |
|---|---|---|---|
| GET | `/api/files` | `?path=DIR` | `{"path", "entries": [Entry]}`, folders first, then files, each by name; 404 no such folder, 400 it is a file |
| GET | `/api/files/stat` | `?path=P` | `Entry`; 404 |
| POST | `/api/files/mkdir` | `{"path"}` | 201 `Entry`; 409 a file is in the way |
| POST | `/api/files/move` | `{"from", "to", "overwrite"?: false}` | `{"count": files moved}`; moves a file or a whole folder (parents are created); 409 target exists (a file can be replaced with `overwrite`), 400 folder into itself, 404 |
| DELETE | `/api/files` | `?path=P&recursive=false` | `{"count": files deleted}`; a folder with files needs `recursive=true` (else 409); never the root |
| PUT | `/api/files/content/{path}` | body = the file bytes (any length, streamed); `?overwrite=false` | 201 `{"path", "size", "etag"?}`; 409 exists / a folder / a file in the way, 413 over the size limit |
| GET | `/api/files/content/{path}` | `?download=false`; header `Range: bytes=a-b` (one range) | the bytes, streamed: 200, or 206 with `Content-Range`; 416 bad range; `Content-Type` from the extension, `Content-Disposition` inline (attachment with `download=true`, and always for HTML / SVG / XML / JS) |
| GET | `/api/gateway/health` | – | `{"ok", "storage", "engine", "engine_ok", "version"}` |

Entry: `{"name", "path", "kind": "file"|"dir", "size"?, "modified"? (RFC 3339), "etag"?}` (size / modified / etag only
for files). Upload from a browser with `fetch(url, {method: "PUT", body: file})` (no multipart form).

## File library

Every file in the file manager is searchable as the index `library` (in `/api/indexes`; pass `"index": "library"`).
- **When it updates:** after an upload, delete or move, the gateway waits until the files have been quiet for 1.5 s, then calls `POST /api/library/sync`. It also syncs once when the gateway starts. The engine then lists and downloads what changed through the gateway's file API, so any storage backend works.
- **How fast:** a new file is searchable about 2 s after upload. When `library` is the open index, the tool server takes the new passages in at once (their first-stage vectors are encoded on upload). Otherwise they are encoded when the index is next opened (about 20 s for ten thousand passages).
- **Formats:**
  - `.txt` and `.md` are split into ~120-word passages (a leading Markdown heading is the title, else the file name).
  - `.jsonl` is one passage per line, `{"text", "title"?}`.
  - `.docx` (python-docx): headings start sections and title their passages; tables become `a | b` rows.
  - `.pdf` (pypdfium2): each page's text layer is split into passages that keep `"page"`. Each page is also rendered (1024 px tall, JPEG) and served at `GET /api/library/page/<id>.jpg`; passages carry it as `"image"`.
  - A PDF page without a text layer (under 20 characters, i.e. a scan) is first one image-only passage (`[page image only]`).
  - Transcription in the background: the base model (the `base` LoRA of `MAG_ANSWER_ADAPTER`, on the full model's vLLM, no extra model) reads the page rendered at 1600 px, with 6 requests at once.
    - Its transcript, with one `[Figure]` / `[Table]` line per figure or table, replaces that passage and is searched as text.
    - `/api/library/status` shows `"transcribing": {"done", "total"}` per file, and `"transcribe": {"off": reason or null, "last"}` overall.
  - Measured on a 4090: 0.9 pages/s at 6 at once, about 6 s per page.
  - Needs image input on that vLLM (`--limit-mm-per-prompt '{"image":1,"video":0}'`, which `mag serve-models` now uses when `MAG_TRANSCRIBE` is on, the default). The engine probes it at start and turns transcription off with the reason when the server refuses images.
  - Each page records its `text_source`: `text-layer`, `pending`, `vlm` or `none`.
  - Other files get status `unsupported`.
- **Optional page images:** `MAG_IMAGE_CKPT` (off by default) adds a page-image retriever to the first stage: z(text) + 1.0 z(image), and scans by image alone. It is an extra model of ~7 GB (`MAG_IMAGE_GPU` / `MAG_IMAGE_LOCK` place it).
- **Results:** passages carry `"source": path`, the file they came from, plus `"page"` and `"image"` for PDF passages.
- **Moves and renames:** a moved or renamed file keeps its passages.
- **Changes and deletes:** a changed or deleted file's passages are dropped. Passage ids are never reused.
- **Storage:** everything is in `data/indexes/library/library.sqlite`: files, passages, FTS5 for BM25, and the first-stage token vectors.

Default indexes: `musique_dev` (MuSiQue dev library, 11,656 passages) and `musique_official` (library of the official 1000-question set).
Example questions for the UI: the first lines of `data/agent_musdev/questions.jsonl`, e.g.
- "When did the party that gained control of Congress in the midterm elections in 1946 take control of the government branch that determines the rules of the US House?"
- "When does regular season start in the league where a team has played the most games in the competition where they give out the MLB MVP award after?"
