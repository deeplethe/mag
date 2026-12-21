"""The file library: every document in the gateway's file manager, kept as one searchable index.

One SQLite file (library.sqlite, in the index folder) is the source of truth:
  files     path, etag, size, modified, sha256, status (indexing | indexed | unsupported | error), error, passages
  passages  id (the passage id W000123 = "W" + id), path, ord, title, text, live, page / page_id (PDF passages)
            ids are assigned in order and never reused: a changed or deleted document's passages stay as
            tombstones (live = 0), so positions in the pipeline's passage list never shift
  fts       FTS5 over the passages' BM25 tokens (env.tokenize, joined by spaces): the BM25 of the library
  vectors   id, n, v: the first-stage (first 4 layers) token vectors of a passage, float16 [n, 128];
            written by the tool server, which holds the encoder (mag.envserver, library mode)
  pages     id, path, page (1-based), jpeg (the rendered page, for the UI and an optional page-image retriever), text_layer,
            text_source (where the page's passages came from: "text-layer", "vlm" = transcribed, "none" = image only), live
  page_vectors  id, n, v: a PDF page's image vectors (page-image retriever, float16 [n, 128]); written by the tool server
  meta      k, v: settings (the gateway's URL, so a restarted engine can sync again)

files.jsonl / meta.jsonl next to it are an export for the pipeline, which reads that format (tombstones have empty
text). Documents come from the gateway's file API (list + download), so any storage backend works.
Formats: .txt / .md (split into ~120-word passages), .jsonl (one passage per line: "text", optional "title"),
.docx (python-docx: headings start sections and title their passages; tables as "a | b" rows), .pdf (pypdfium2: the text
layer of each page split into passages that keep their page number; each page also rendered for the page-image retriever;
a page without a text layer, a scan, first becomes one image-only passage; when transcription is on (TRANSCRIBE, see
transcribe_pending and mag/transcribe.py) the base VLM reads it in the background and its transcript replaces that passage).
"""
import hashlib, json, os, pathlib, sqlite3, threading, time, urllib.parse, urllib.request
from . import _core  # noqa: F401  (puts the pipeline modules on sys.path)

TEXT = {".txt", ".md", ".markdown"}
SUPPORTED = TEXT | {".jsonl", ".docx", ".pdf"}
MAX_BYTES = 256 << 20         # larger files are recorded as errors, not read
MAX_PAGES = 3000              # pages read from one PDF
PAGE_H = 1024                 # pages are rendered this tall (the page-image retriever reads them at 800x1024)
NO_TEXT = "[page image only]"   # the text of a scanned page's passage until it is transcribed (or when it cannot be)
MIN_TEXT = 20                 # a page whose text layer has fewer characters counts as a scan
# Scans are queued for transcription (text_source "pending", then "vlm"; "none" when off or nothing came back). Set by the
# server when the model server takes images (mag.transcribe.probe).
TRANSCRIBE = False
MAX_PASSAGES = 999999         # ids are W + 6 digits

SCHEMA = """
CREATE TABLE IF NOT EXISTS files(path TEXT PRIMARY KEY, etag TEXT, size INTEGER, modified TEXT, sha256 TEXT,
                                 status TEXT, error TEXT, passages INTEGER DEFAULT 0, updated REAL);
CREATE TABLE IF NOT EXISTS passages(id INTEGER PRIMARY KEY, path TEXT, ord INTEGER, title TEXT, text TEXT, live INTEGER DEFAULT 1);
CREATE INDEX IF NOT EXISTS passages_path ON passages(path, live);
CREATE VIRTUAL TABLE IF NOT EXISTS fts USING fts5(tokens, tokenize='unicode61');
CREATE TABLE IF NOT EXISTS vectors(id INTEGER PRIMARY KEY, n INTEGER, v BLOB);
CREATE TABLE IF NOT EXISTS meta(k TEXT PRIMARY KEY, v TEXT);
CREATE TABLE IF NOT EXISTS pages(id INTEGER PRIMARY KEY, path TEXT, page INTEGER, jpeg BLOB, text_layer INTEGER, live INTEGER DEFAULT 1,
                                 text_source TEXT);
CREATE INDEX IF NOT EXISTS pages_path ON pages(path, live);
CREATE TABLE IF NOT EXISTS page_vectors(id INTEGER PRIMARY KEY, n INTEGER, v BLOB);
"""


def connect(path):
    db = sqlite3.connect(str(path), check_same_thread=False, timeout=60)
    db.execute("PRAGMA journal_mode=WAL"); db.execute("PRAGMA busy_timeout=60000")
    return db


def tokens(text):
    """The BM25 tokens of a text, as the pipeline's BM25 has them (English words, lowercased, stopwords dropped)."""
    import env
    env.ENGLISH = True
    return env.tokenize([text])[0]


def fts_query(text):
    """An FTS5 query matching any of the text's tokens (None when it has none)."""
    t = list(dict.fromkeys(tokens(text)))
    return " OR ".join(f'"{w}"' for w in t) if t else None


def chunk(title, body):
    """Rule-based chunker (paragraph-aware, ~120 words): a list of "Title: passage" strings. Replaceable: a learned
    boundary head (layer 12) is planned here."""
    from .index import _passages
    return _passages(title, body)


def parse(path, data):
    """A document -> (passages [(title, "Title: text", page or None)], pages [(page, jpeg bytes, text source)]).
    Raises ValueError for what cannot be read."""
    ext = pathlib.PurePosixPath(path).suffix.lower(); stem = pathlib.PurePosixPath(path).stem
    if ext == ".pdf":
        return _pdf(data, stem, path)
    if ext == ".docx":
        return _docx(data, stem), []
    raw = data.decode("utf8", errors="ignore").replace("\r\n", "\n").strip()
    if ext in TEXT:
        if not raw:
            return [], []
        first, _, rest = raw.partition("\n")
        if ext != ".txt" and first.startswith("#") and rest.strip():   # Markdown: a leading heading is the title
            title, body = first.lstrip("# ").strip()[:120] or stem, rest
        else:
            title, body = stem, raw
        return [(title, p, None) for p in chunk(title, body)], []
    if ext == ".jsonl":
        out = []
        for n, line in enumerate(raw.split("\n"), 1):
            if not line.strip():
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                raise ValueError(f"line {n} is not JSON")
            text = str(r.get("text", "")).strip() if isinstance(r, dict) else ""
            if text:
                t = str(r.get("title") or stem).strip()
                out.append((t, f"{t}: {text}", None))
        return out, []
    raise ValueError("unsupported format")


def _docx(data, stem):
    import io
    from docx import Document
    from docx.table import Table
    from docx.text.paragraph import Paragraph
    try:
        doc = Document(io.BytesIO(data))
    except Exception as ex:   # noqa: BLE001
        raise ValueError(f"not a Word document ({ex.__class__.__name__})")
    out, title, cur = [], stem, []

    def flush():
        if cur:
            out.extend((title, p, None) for p in chunk(title, "\n\n".join(cur)))
        cur.clear()
    for el in doc.element.body.iterchildren():
        tag = el.tag.rsplit("}", 1)[-1]
        if tag == "p":
            para = Paragraph(el, doc); t = para.text.strip()
            style = (para.style.name if para.style is not None else "") or ""
            if not t:
                continue
            if style.startswith("Heading") or style == "Title":   # a heading starts a section and titles its passages
                flush(); h = t[:120]; title = h if h.lower() == stem.lower() else f"{stem} · {h}"
            else:
                cur.append(t)
        elif tag == "tbl":
            rows = [" | ".join(c.text.strip() for c in r.cells) for r in Table(el, doc).rows]
            if any(r.strip(" |") for r in rows):
                cur.append("\n".join(rows))
    flush()
    return out


def _pdf(data, stem, path=""):
    import io
    import pypdfium2 as pdfium
    try:
        pdf = pdfium.PdfDocument(data)
    except Exception as ex:   # noqa: BLE001
        raise ValueError(f"not a readable PDF ({ex.__class__.__name__})")
    items, pages = [], []
    try:
        for i in range(min(len(pdf), MAX_PAGES)):
            page = pdf[i]; n = i + 1
            tp = page.get_textpage(); text = tp.get_text_range().replace("\r\n", "\n").replace("\r", "\n").strip(); tp.close()
            w, h = page.get_size(); scale = max(0.25, min(4.0, PAGE_H / max(h, 1)))
            im = page.render(scale=scale).to_pil().convert("RGB"); page.close()
            buf = io.BytesIO(); im.save(buf, "JPEG", quality=80)
            source = "text-layer"
            if len(text) < MIN_TEXT:   # no text layer (a scan): an image-only passage, transcribed later when that is on
                text, source = "", ("pending" if TRANSCRIBE else "none")
            pages.append((n, buf.getvalue(), source))
            if text:
                items += [(stem, p, n) for p in chunk(stem, text)]
            else:
                items.append((stem, f"{stem}: {NO_TEXT}", n))
    finally:
        pdf.close()
    return items, pages


class Gateway:
    """The gateway's file API (list folders, download files)."""

    def __init__(self, url):
        self.url = url.rstrip("/")
        self.open = urllib.request.build_opener(urllib.request.ProxyHandler({})).open   # local: never through a proxy

    def walk(self, path=""):
        """{path: {"etag", "size", "modified"}} of every file under path."""
        out, todo = {}, [path]
        while todo:
            d = todo.pop()
            with self.open(f"{self.url}/api/files?path={urllib.parse.quote(d)}", timeout=60) as r:
                listing = json.loads(r.read())
            for e in listing["entries"]:
                if e["kind"] == "dir":
                    todo.append(e["path"])
                else:
                    out[e["path"]] = {"etag": e.get("etag"), "size": e.get("size"), "modified": e.get("modified")}
        return out

    def read(self, path):
        with self.open(f"{self.url}/api/files/content/{urllib.parse.quote(path, safe='/')}", timeout=600) as r:
            return r.read()


class Library:
    """The library index folder. sync() brings it in line with the gateway's files; status() says how each file is."""

    def __init__(self, path):
        self.path = pathlib.Path(path); self.path.mkdir(parents=True, exist_ok=True)
        (self.path / "bm25").mkdir(exist_ok=True)   # the pipeline's index check wants one; BM25 is the fts table here
        self.db = connect(self.path / "library.sqlite"); self.lock = threading.RLock()
        with self.lock:
            self.db.executescript(SCHEMA)
            cols = {r[1] for r in self.db.execute("PRAGMA table_info(passages)")}
            for c in ("page", "page_id"):   # libraries made before PDF support
                if c not in cols:
                    self.db.execute(f"ALTER TABLE passages ADD COLUMN {c} INTEGER")
            if "text_source" not in {r[1] for r in self.db.execute("PRAGMA table_info(pages)")}:
                self.db.execute("ALTER TABLE pages ADD COLUMN text_source TEXT")
            self.db.execute("UPDATE pages SET text_source = CASE text_layer WHEN 1 THEN 'text-layer' ELSE 'none' END WHERE text_source IS NULL")
            self.db.commit()
        if not (self.path / "files.jsonl").exists():
            self.export()

    # ---- reading
    def get(self, key, default=None):
        with self.lock:
            r = self.db.execute("SELECT v FROM meta WHERE k=?", (key,)).fetchone()
        return r[0] if r else default

    def set(self, key, value):
        with self.lock:
            self.db.execute("INSERT OR REPLACE INTO meta VALUES (?, ?)", (key, value)); self.db.commit()

    def status(self):
        with self.lock:
            rows = self.db.execute("SELECT path, status, error, passages, size, updated FROM files ORDER BY path").fetchall()
            live = self.db.execute("SELECT count(*) FROM passages WHERE live=1").fetchone()[0]
            scans = {p: (t, w) for p, t, w in self.db.execute(   # scanned pages per file: all, still waiting for transcription
                "SELECT path, count(*), sum(text_source='pending') FROM pages WHERE live=1 AND text_layer=0 GROUP BY path")}
        out = []
        for p, s, e, n, z, u in rows:
            f = {"path": p, "status": s, "error": e, "passages": n, "size": z, "updated": u}
            if p in scans:
                t, w = scans[p]; f["scanned_pages"] = t
                if w:
                    f["transcribing"] = {"done": t - w, "total": t}
            out.append(f)
        return {"passages": live, "files": out}

    def pending_pages(self):
        with self.lock:
            return self.db.execute("SELECT count(*) FROM pages WHERE live=1 AND text_source='pending'").fetchone()[0]

    def live_count(self):
        with self.lock:
            return self.db.execute("SELECT count(*) FROM passages WHERE live=1").fetchone()[0]

    # ---- writing
    def _tombstone(self, path):
        ids = [r[0] for r in self.db.execute("SELECT id FROM passages WHERE path=? AND live=1", (path,))]
        if ids:
            self.db.executemany("DELETE FROM fts WHERE rowid=?", [(i,) for i in ids])
            self.db.executemany("UPDATE passages SET live=0, text='' WHERE id=?", [(i,) for i in ids])
            self.db.executemany("DELETE FROM vectors WHERE id=?", [(i,) for i in ids])
        pids = [r[0] for r in self.db.execute("SELECT id FROM pages WHERE path=? AND live=1", (path,))]
        if pids:
            self.db.executemany("UPDATE pages SET live=0, jpeg=NULL WHERE id=?", [(i,) for i in pids])
            self.db.executemany("DELETE FROM page_vectors WHERE id=?", [(i,) for i in pids])
        return len(ids)

    def _insert(self, path, items, pages=()):
        nxt = self.db.execute("SELECT coalesce(max(id), -1) + 1 FROM passages").fetchone()[0]
        if nxt + len(items) > MAX_PASSAGES:
            raise ValueError(f"the library is full ({MAX_PASSAGES} passages)")
        pid, nxp = {}, self.db.execute("SELECT coalesce(max(id), -1) + 1 FROM pages").fetchone()[0]
        for o, (n, jpeg, source) in enumerate(pages):
            pid[n] = nxp + o
            self.db.execute("INSERT INTO pages(id, path, page, jpeg, text_layer, live, text_source) VALUES (?, ?, ?, ?, ?, 1, ?)",
                            (nxp + o, path, n, jpeg, int(source == "text-layer"), source))
        for o, (title, text, page) in enumerate(items):
            i = nxt + o
            self.db.execute("INSERT INTO passages(id, path, ord, title, text, live, page, page_id) VALUES (?, ?, ?, ?, ?, 1, ?, ?)",
                            (i, path, o, title, text, page, pid.get(page)))
            if NO_TEXT not in text:   # a scan's placeholder has nothing for BM25
                self.db.execute("INSERT INTO fts(rowid, tokens) VALUES (?, ?)", (i, " ".join(tokens(text))))
        return len(items)

    def _replace_page(self, page_id, text):
        """A scan's transcript replaces its image-only passage (no-op if the page went away or changed meanwhile)."""
        with self.lock:
            r = self.db.execute("SELECT path, page FROM pages WHERE id=? AND live=1 AND text_source='pending'", (page_id,)).fetchone()
            if not r:
                return 0
            path, n = r
            if not text:
                self.db.execute("UPDATE pages SET text_source='none' WHERE id=?", (page_id,)); self.db.commit(); return 0
            old = self.db.execute("SELECT id, title FROM passages WHERE page_id=? AND live=1", (page_id,)).fetchall()
            title = old[0][1] if old else pathlib.PurePosixPath(path).stem
            for i, _ in old:
                self.db.execute("DELETE FROM fts WHERE rowid=?", (i,)); self.db.execute("DELETE FROM vectors WHERE id=?", (i,))
                self.db.execute("UPDATE passages SET live=0, text='' WHERE id=?", (i,))
            nxt = self.db.execute("SELECT coalesce(max(id), -1) + 1 FROM passages").fetchone()[0]
            o0 = self.db.execute("SELECT coalesce(max(ord), -1) + 1 FROM passages WHERE path=?", (path,)).fetchone()[0]
            parts = chunk(title, text)
            for o, t in enumerate(parts):
                self.db.execute("INSERT INTO passages(id, path, ord, title, text, live, page, page_id) VALUES (?, ?, ?, ?, ?, 1, ?, ?)",
                                (nxt + o, path, o0 + o, title, t, n, page_id))
                self.db.execute("INSERT INTO fts(rowid, tokens) VALUES (?, ?)", (nxt + o, " ".join(tokens(t))))
            self.db.execute("UPDATE pages SET text_source='vlm' WHERE id=?", (page_id,))
            self.db.execute("UPDATE files SET passages = passages + ? WHERE path=?", (len(parts) - len(old), path))
            self.db.commit()
            return len(parts)

    def transcribe_pending(self, gateway, fn, workers=6, every=8, changed=None, log=print):
        """Transcribe the scans waiting for it: each file is read again from the gateway, its pending pages rendered at
        1600 px (longest side) and sent to fn(PIL image) -> text, at most `workers` at once (live searches share the
        model server). Every `every` pages and at the end: export, then changed() (the open library takes them in).
        -> pages done."""
        import io
        from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
        import pypdfium2 as pdfium
        from .transcribe import LONG_SIDE
        with self.lock:
            rows = self.db.execute("SELECT id, path, page FROM pages WHERE live=1 AND text_source='pending' ORDER BY path, page").fetchall()
        if not rows:
            return 0
        gw = Gateway(gateway); done = since = 0; t0 = time.time()

        def flush():
            self.export()
            if changed:
                changed()
        by = {}
        for i, p, n in rows:
            by.setdefault(p, []).append((i, n))
        with ThreadPoolExecutor(workers) as ex:
            for path, pages in by.items():
                try:
                    pdf = pdfium.PdfDocument(gw.read(path))
                except Exception as e:   # noqa: BLE001 - gone or unreadable: its pages stay image-only
                    log(f"transcribe: cannot read {path}: {e}")
                    for i, _ in pages:
                        self._replace_page(i, "")
                    continue
                todo, running = list(pages), {}
                try:
                    while todo or running:
                        while todo and len(running) < workers:   # pdfium is not thread-safe: render here, transcribe there
                            i, n = todo.pop(0); pg = pdf[n - 1]; w, h = pg.get_size()
                            im = pg.render(scale=LONG_SIDE / max(w, h, 1)).to_pil().convert("RGB"); pg.close()
                            running[ex.submit(fn, im)] = i
                        fin, _ = wait(running, return_when=FIRST_COMPLETED)
                        for f in fin:
                            i = running.pop(f)
                            try:
                                text = f.result()
                            except Exception as e:   # noqa: BLE001
                                log(f"transcribe: {path} page {i}: {e}"); text = ""
                            self._replace_page(i, text); done += 1; since += 1
                            if since >= every:
                                flush(); since = 0
                finally:
                    pdf.close()
        flush()
        log(f"transcribed {done} pages in {time.time() - t0:.1f} s ({done / max(time.time() - t0, 1e-6):.2f} pages/s)")
        return done

    def page_image(self, page_id):
        """The rendered page (JPEG bytes) or None."""
        with self.lock:
            r = self.db.execute("SELECT jpeg FROM pages WHERE id=? AND live=1", (int(page_id),)).fetchone()
        return r[0] if r else None

    def _row(self, path, info, status, error=None, sha=None, passages=None):
        old = self.db.execute("SELECT sha256, passages FROM files WHERE path=?", (path,)).fetchone()
        self.db.execute("INSERT OR REPLACE INTO files(path, etag, size, modified, sha256, status, error, passages, updated) "
                        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                        (path, info.get("etag"), info.get("size"), info.get("modified"), sha if sha is not None else (old[0] if old else None),
                         status, error, passages if passages is not None else (old[1] if old else 0), time.time()))

    def export(self):
        """files.jsonl + meta.jsonl for the pipeline (every id in order; tombstones with empty text)."""
        with self.lock:
            rows = self.db.execute("SELECT id, path, title, text, live, page, page_id FROM passages ORDER BY id").fetchall()
        f_tmp, m_tmp = self.path / "files.jsonl.tmp", self.path / "meta.jsonl.tmp"
        with open(f_tmp, "w", encoding="utf8") as f, open(m_tmp, "w", encoding="utf8") as m:
            for k, (i, path, title, text, live, page, page_id) in enumerate(rows):
                assert i == k, "passage ids must be contiguous"
                fid = f"W{i:06d}"
                f.write(json.dumps({"file": fid, "paragraphs": [text if live else ""]}, ensure_ascii=False) + "\n")
                meta = {"file": fid, "source": path, "title": title}
                if page is not None:
                    meta.update(page=page, page_id=page_id)
                m.write(json.dumps(meta, ensure_ascii=False) + "\n")
        os.replace(f_tmp, self.path / "files.jsonl"); os.replace(m_tmp, self.path / "meta.jsonl")
        return len(rows)

    def sync(self, gateway, retry=False):
        """Bring the library in line with the gateway's files. Returns {"added", "removed", "moved", "unchanged",
        "errors", "changed": bool}. A file whose content is unchanged keeps its passages (a move keeps them too).
        retry: also read again the files that failed (once at engine start: a failure may have been the engine's)."""
        gw = Gateway(gateway); seen = gw.walk()
        with self.lock:
            known = {p: {"etag": e, "size": s, "modified": m, "sha": h, "status": st}
                     for p, e, s, m, h, st in self.db.execute("SELECT path, etag, size, modified, sha256, status FROM files")}
            todo = [p for p, info in seen.items()
                    if p not in known or known[p]["status"] == "indexing" or (retry and known[p]["status"] == "error")
                    or (info["etag"], info["size"], info["modified"]) != (known[p]["etag"], known[p]["size"], known[p]["modified"])]
            gone = [p for p in known if p not in seen]
            for p in todo:   # shown as "indexing" right away
                self._row(p, seen[p], "indexing")
            self.db.commit()
        out = {"added": 0, "removed": 0, "moved": 0, "unchanged": 0, "errors": 0}
        gone_sha = {known[p]["sha"]: p for p in gone if known[p]["sha"] and known[p]["status"] == "indexed"}
        for p in todo:
            info = seen[p]; ext = pathlib.PurePosixPath(p).suffix.lower()
            if ext not in SUPPORTED:
                with self.lock:
                    self._tombstone(p); self._row(p, info, "unsupported", passages=0); self.db.commit()
                continue
            try:
                if (info.get("size") or 0) > MAX_BYTES:
                    raise ValueError(f"larger than {MAX_BYTES >> 20} MiB")
                data = gw.read(p); sha = hashlib.sha256(data).hexdigest()
                with self.lock:
                    if p in known and known[p]["sha"] == sha and known[p]["status"] == "indexed":
                        self._row(p, info, "indexed", sha=sha); out["unchanged"] += 1
                    elif sha in gone_sha:   # moved or renamed: its passages follow it, vectors and all
                        old = gone_sha.pop(sha); gone.remove(old)
                        self._tombstone(p)   # what was at the new path before (an overwrite)
                        self.db.execute("UPDATE passages SET path=? WHERE path=? AND live=1", (p, old))
                        self.db.execute("UPDATE pages SET path=? WHERE path=? AND live=1", (p, old))
                        n = self.db.execute("SELECT passages FROM files WHERE path=?", (old,)).fetchone()[0]
                        self.db.execute("DELETE FROM files WHERE path=?", (old,))
                        self._row(p, info, "indexed", sha=sha, passages=n); out["moved"] += 1
                    else:
                        items, pages = parse(p, data)
                        self._tombstone(p); n = self._insert(p, items, pages)
                        self._row(p, info, "indexed", sha=sha, passages=n); out["added"] += 1
                    self.db.commit()
            except Exception as ex:   # noqa: BLE001 - one bad file must not stop the rest; its old passages go
                with self.lock:
                    self.db.rollback()
                    if self._tombstone(p):
                        out["removed"] += 1
                    self._row(p, info, "error", error=str(ex)[:300], passages=0); self.db.commit()
                out["errors"] += 1
        with self.lock:
            for p in gone:
                self._tombstone(p); self.db.execute("DELETE FROM files WHERE path=?", (p,)); out["removed"] += 1
            self.db.commit()
        out["changed"] = bool(out["added"] or out["removed"] or out["moved"])
        if out["changed"]:
            self.export()
        return out


class View:
    """What the later pipeline stages (ranker, repair) use of a library index, in place of env.Library: files, order
    and a BM25 index (.index.retrieve over the FTS5 table)."""

    def __init__(self, path):
        path = pathlib.Path(path); self.files, self.order = {}, []
        for line in open(path / "files.jsonl", encoding="utf8"):
            row = json.loads(line); self.files[row["file"]] = row["paragraphs"]
            self.order.extend((row["file"], i) for i in range(len(row["paragraphs"])))
        self.db = connect(path / "library.sqlite"); self.dblock = threading.Lock(); self.lock = threading.Lock()
        self.index = self

    def retrieve(self, queries, k, show_progress=False):
        """queries: token lists (env.tokenize) or strings -> ([array of passage positions per query], None).
        Like bm25s, but only passages that share a token are returned."""
        out = []
        for q in queries:
            t = list(dict.fromkeys(q if isinstance(q, (list, tuple)) else tokens(q)))
            ids = []
            if t:
                with self.dblock:
                    rows = self.db.execute("SELECT rowid FROM fts WHERE fts MATCH ? ORDER BY bm25(fts) LIMIT ?",
                                           (" OR ".join(f'"{w}"' for w in t), int(k))).fetchall()
                ids = [r[0] for r in rows if r[0] < len(self.order)]
            import numpy as np
            out.append(np.array(ids, dtype=np.int64))
        return out, None
