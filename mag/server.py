"""HTTP API (stdlib only) + static frontend.

  GET  /api/indexes                      -> {"indexes": [{name, passages, active}], "active": name}
  POST /api/search   {question, k?, index?}   ?stream=1 (default): text/event-stream, one event per pipeline step
                                              ?stream=0: application/json, the final "done" event plus all events
  GET  /api/history?limit=50             -> {"items": [{id, question, index, created, elapsed, top}]}
  GET  /api/history/<id>                 -> {id, question, index, created, elapsed, events: [...]}  (replay without recompute)
  POST /api/index    {name, documents: [{title?, text, source?}, ...]}  -> {name, passages}   (builds into the data dir)
  GET  /api/quick?q=...&k=10             -> {index, ranked, elapsed}: first stage only (BM25 + 4-layer vectors), for typing
  GET  /api/health                       -> {ok, index, busy}
  POST /api/library/sync  {gateway?}      -> {ok}: the file library follows the gateway's files (in the background;
                                              the gateway calls this after every change; gateway = its base URL)
  GET  /api/library/status               -> {passages, files: [{path, status, error, passages, size, updated}], syncing, last}
  GET  /api/library/page/<id>.jpg        -> a PDF page as rendered for the library (passages of PDFs carry it as "image")
  anything else: static files of the dist dir (index.html for unknown paths: client routing)

Searches on the open index run concurrently (vLLM batches them), up to --max-searches at once; more wait (a "queued"
event is sent while waiting). A search on another index waits for the running ones, then reopens the tool server alone.
usage: python -m mag.server --data DATA_DIR --index NAME [--dist DIST] [--port 9603] [--max-searches 4]
"""
import argparse, json, mimetypes, os, pathlib, sqlite3, threading, time, traceback, uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse, parse_qs
from .index import Index, build
from .library import Library


class History:
    def __init__(self, path):
        self.path = str(path); self.lock = threading.Lock()
        with self._c() as c:
            c.execute("CREATE TABLE IF NOT EXISTS runs (id TEXT PRIMARY KEY, question TEXT, idx TEXT, created REAL, elapsed REAL, top TEXT, events TEXT, status TEXT)")

    def _c(self):
        return sqlite3.connect(self.path, timeout=30)

    def save(self, rid, question, idx, created, elapsed, events, status):
        done = next((e for e in reversed(events) if e.get("type") == "done"), None)
        top = [{"id": x["id"], "title": x["title"]} for x in (done or {}).get("ranked", [])[:3]]
        with self.lock, self._c() as c:
            c.execute("INSERT OR REPLACE INTO runs VALUES (?,?,?,?,?,?,?,?)",
                      (rid, question, idx, created, elapsed, json.dumps(top, ensure_ascii=False), json.dumps(events, ensure_ascii=False), status))

    def list(self, limit=50):
        with self._c() as c:
            rows = c.execute("SELECT id, question, idx, created, elapsed, top, status FROM runs ORDER BY created DESC LIMIT ?", (limit,)).fetchall()
        return [{"id": r[0], "question": r[1], "index": r[2], "created": r[3], "elapsed": r[4], "top": json.loads(r[5] or "[]"), "status": r[6]} for r in rows]

    def get(self, rid):
        with self._c() as c:
            r = c.execute("SELECT id, question, idx, created, elapsed, events, status FROM runs WHERE id=?", (rid,)).fetchone()
        return None if not r else {"id": r[0], "question": r[1], "index": r[2], "created": r[3], "elapsed": r[4], "events": json.loads(r[5]), "status": r[6]}


class App:
    def __init__(self, engine, data, dist=None, max_searches=4):
        self.engine = engine; self.data = pathlib.Path(data); (self.data / "indexes").mkdir(parents=True, exist_ok=True)
        self.dist = pathlib.Path(dist) if dist else None
        self.history = History(self.data / "history.sqlite")
        # admission: `running` searches share the open index; a switch needs running == 0 and runs alone
        self.cv = threading.Condition(); self.running = 0; self.switching = False; self.want_switch = 0; self.waiting = 0
        self.max_searches = max(1, max_searches); self._counts = {}
        # the file library: one index of every document in the gateway's file manager, kept in sync in the background
        self.library = Library(self.data / "indexes" / "library")
        self._sync = threading.Condition(); self.syncing = False; self.sync_again = False; self.last_sync = None; self._retry = True
        # scanned PDF pages: transcribed by the base model in the background (mag.transcribe), when the model server takes images
        from . import library as L, transcribe as T
        c = engine.cfg; url = c.transcribe_url or c.url; self.transcribe_off = None if c.transcribe else "MAG_TRANSCRIBE=0"
        if not self.transcribe_off:
            self.transcribe_off = T.probe(url, c.answer_model)
        self.transcriber = None if self.transcribe_off else T.make(url, c.answer_model)
        L.TRANSCRIBE = self.transcriber is not None
        print("TRANSCRIBE", "on " + url if self.transcriber else "off: " + self.transcribe_off, flush=True)
        self._tx = threading.Condition(); self.transcribing = False; self.tx_again = False; self.last_transcribe = None
        if self.library.get("gateway"):   # catch up with changes made while the engine was down (and retry failures)
            self.request_sync()

    def request_sync(self, gateway=None):
        """Sync the library with the gateway's files soon (one run at a time; changes during a run start another)."""
        if gateway:
            self.library.set("gateway", gateway)
        if not self.library.get("gateway"):
            raise ValueError("no gateway URL yet (pass gateway)")
        with self._sync:
            if self.syncing:
                self.sync_again = True; return
            self.syncing = True
        threading.Thread(target=self._sync_loop, daemon=True).start()

    def _sync_loop(self):
        while True:
            with self._sync:
                self.sync_again = False
            t = time.time()
            try:
                out = self.library.sync(self.library.get("gateway"), retry=self._retry); self._retry = False
                if out["changed"] and not self.switching:   # the open library takes the new passages at once
                    out["reload"] = self.engine.library_changed(self.library.path)
                out["elapsed"] = round(time.time() - t, 2)
            except Exception as ex:   # noqa: BLE001 - reported in /api/library/status; the next change retries
                traceback.print_exc(); out = {"error": str(ex)[:300]}
            self.last_sync = {**out, "at": time.time()}
            if self.transcriber and self.library.pending_pages():
                self.request_transcribe()
            with self._sync:
                if not self.sync_again:
                    self.syncing = False; return

    def request_transcribe(self):
        with self._tx:
            if self.transcribing:
                self.tx_again = True; return
            self.transcribing = True
        threading.Thread(target=self._tx_loop, daemon=True).start()

    def _tx_loop(self):
        def changed():   # the open library takes the transcripts in (their first-stage vectors are encoded there)
            if not self.switching:
                self.engine.library_changed(self.library.path)
        while True:
            with self._tx:
                self.tx_again = False
            t = time.time()
            try:
                n = self.library.transcribe_pending(self.library.get("gateway"), self.transcriber, workers=self.engine.cfg.transcribe_workers, changed=changed)
                self.last_transcribe = {"pages": n, "elapsed": round(time.time() - t, 1), "pages_per_s": round(n / max(time.time() - t, 1e-6), 2), "at": time.time()}
            except Exception as ex:   # noqa: BLE001
                traceback.print_exc(); self.last_transcribe = {"error": str(ex)[:300], "at": time.time()}
            with self._tx:
                if not self.tx_again and not self.library.pending_pages():
                    self.transcribing = False; return

    def indexes(self):
        out = []
        for p in sorted((self.data / "indexes").iterdir()):
            if (p / "files.jsonl").exists():
                if p == self.library.path:   # changes as files come and go: count its live passages
                    out.append({"name": p.name, "passages": self.library.live_count(), "active": p.name == self.engine.index.name}); continue
                if p.name not in self._counts:
                    self._counts[p.name] = sum(1 for _ in open(p / "files.jsonl", encoding="utf8"))
                out.append({"name": p.name, "passages": self._counts[p.name], "active": p.name == self.engine.index.name})
        return out

    def index_path(self, name):
        p = self.data / "indexes" / name
        if not (p / "files.jsonl").exists():
            raise ValueError(f"no index {name}")
        return p

    def search(self, question, k, index, emit, messages=None, gone=lambda: False):
        """messages: a chat turn (engine.chat) instead of a plain search. gone(): whether the client has left (checked
        while queued and after every event: an abandoned search, as the page sends while the user is still typing,
        leaves the queue or stops at its next event and frees its slot)."""
        rid = uuid.uuid4().hex[:12]; created = time.time(); events = []; status = "ok"

        def send(e):
            events.append(e); emit(e)
        if index and not (self.data / "indexes" / index / "files.jsonl").exists():
            send({"type": "error", "message": f"no index {index}"})
            return rid, events
        plan = None
        if messages:   # chat: decide first; a turn without a search needs no slot and no index
            try:
                plan = self.engine.chat_plan(messages)
            except Exception as ex:
                send({"type": "error", "message": str(ex)[:500]}); traceback.print_exc()
                self.history.save(rid, question, self.engine.index.name, created, round(time.time() - created, 2), events, "error")
                return rid, events
            send({"type": "route", "action": plan["action"], "question": plan["standalone"], "elapsed": plan["route"]})
            if plan["action"] != "search":
                status = "ok"
                try:
                    for e in self.engine.chat(messages, k=k, qid=rid, plan=plan):
                        send(e)
                except Exception as ex:
                    status = "error"; send({"type": "error", "message": str(ex)[:500]}); traceback.print_exc()
                self.history.save(rid, question, self.engine.index.name, created, round(time.time() - created, 2), events, status)
                return rid, events
        other = lambda: bool(index) and index != self.engine.index.name
        with self.cv:   # wait for a slot; a search on another index waits until nothing runs, then switches alone
            self.waiting += 1; told = False; counted = False
            while True:
                mine = other()
                if mine != counted:   # count the searches waiting for a switch (they hold back new ones on the open index)
                    self.want_switch += 1 if mine else -1; counted = mine
                if mine:
                    busy = self.switching or self.running > 0
                else:
                    busy = self.switching or self.running >= self.max_searches or self.want_switch > 0
                if not busy:
                    break
                if not told:
                    emit({"type": "queued", "position": self.waiting - 1}); told = True
                if gone():
                    if counted:
                        self.want_switch -= 1
                    self.waiting -= 1; self.cv.notify_all()
                    return rid, events
                self.cv.wait(1.0)
            if counted:
                self.want_switch -= 1
            self.waiting -= 1
            switch = other()
            self.switching = switch; self.running += 1
        try:
            if switch:
                try:
                    send({"type": "status", "message": f"opening index {index}"})
                    self.engine.open(self.index_path(index))
                finally:
                    with self.cv:
                        self.switching = False; self.cv.notify_all()
            gen = self.engine.chat(messages, k=k, qid=rid, plan=plan) if messages else self.engine.search(question, k=k, qid=rid)
            try:
                for e in gen:
                    if e["type"] == "start":
                        e["created"] = created
                    send(e)
                    if gone():
                        status = "cancelled"; break
            finally:
                gen.close()
        except Exception as ex:
            status = "error"; send({"type": "error", "message": str(ex)[:500]}); traceback.print_exc()
        finally:
            with self.cv:
                self.running -= 1; self.cv.notify_all()
            self.history.save(rid, question, self.engine.index.name, created, round(time.time() - created, 2), events, status)
        return rid, events


def make_handler(app):
    class H(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *a):
            pass

        def _json(self, obj, code=200):
            b = json.dumps(obj, ensure_ascii=False).encode()
            self.send_response(code); self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)

        def _body(self):
            n = int(self.headers.get("Content-Length", 0) or 0)
            return json.loads(self.rfile.read(n) or b"{}")

        def do_GET(self):
            u = urlparse(self.path); q = parse_qs(u.query)
            if u.path == "/api/indexes":
                return self._json({"indexes": app.indexes(), "active": app.engine.index.name})
            if u.path == "/api/quick":   # results while typing: the open index only, never a switch, no admission slot
                query = q.get("q", [""])[0].strip()
                if not query:
                    return self._json({"error": "q is empty"}, 400)
                if app.switching:
                    return self._json({"index": app.engine.index.name, "ranked": [], "switching": True})
                t = time.time()
                try:
                    ranked = app.engine.quick(query, int(q.get("k", ["10"])[0]))
                except Exception as ex:
                    return self._json({"error": str(ex)[:300]}, 503)
                return self._json({"index": app.engine.index.name, "query": query, "ranked": ranked, "elapsed": round(time.time() - t, 3)})
            if u.path.startswith("/api/library/page/") and u.path.endswith(".jpg"):
                pid = u.path.rsplit("/", 1)[1][:-4]
                img = app.library.page_image(pid) if pid.isdigit() else None
                if img is None:
                    return self._json({"error": "no such page"}, 404)
                self.send_response(200); self.send_header("Content-Type", "image/jpeg"); self.send_header("Content-Length", str(len(img)))
                self.send_header("Cache-Control", "max-age=86400"); self.end_headers(); self.wfile.write(img); return
            if u.path == "/api/library/status":
                return self._json({**app.library.status(), "syncing": app.syncing, "last": app.last_sync, "transcribing": app.transcribing,
                                   "transcribe": {"off": app.transcribe_off, "last": app.last_transcribe}})
            if u.path == "/api/health":
                return self._json({"ok": True, "index": app.engine.index.name, "busy": app.running > 0, "running": app.running, "waiting": app.waiting})
            if u.path == "/api/history":
                return self._json({"items": app.history.list(int(q.get("limit", ["50"])[0]))})
            if u.path.startswith("/api/history/"):
                r = app.history.get(u.path.rsplit("/", 1)[1])
                return self._json(r) if r else self._json({"error": "not found"}, 404)
            if u.path.startswith("/api/"):
                return self._json({"error": "not found"}, 404)
            return self._static(u.path)

        def _static(self, path):
            if not app.dist:
                return self._json({"error": "no frontend (start with --dist)"}, 404)
            root = app.dist.resolve(); f = (root / path.lstrip("/")).resolve()
            if not str(f).startswith(str(root)) or not f.is_file():
                f = root / "index.html"   # client-side routes
            if not f.is_file():
                return self._json({"error": "not found"}, 404)
            b = f.read_bytes(); self.send_response(200)
            self.send_header("Content-Type", (mimetypes.guess_type(str(f))[0] or "application/octet-stream") + ("; charset=utf-8" if f.suffix in (".html", ".js", ".css") else ""))
            self.send_header("Content-Length", str(len(b)))
            self.send_header("Cache-Control", "no-cache" if f.name == "index.html" else "max-age=31536000, immutable")
            self.end_headers(); self.wfile.write(b)

        def do_POST(self):
            u = urlparse(self.path); q = parse_qs(u.query)
            try:
                body = self._body()
            except Exception:
                return self._json({"error": "body must be JSON"}, 400)
            if u.path == "/api/library/sync":
                try:
                    app.request_sync(str(body.get("gateway") or "").strip() or None)
                except ValueError as ex:
                    return self._json({"error": str(ex)}, 400)
                return self._json({"ok": True})
            if u.path in ("/api/search", "/api/chat"):
                messages = None
                if u.path == "/api/chat":
                    messages = [m for m in (body.get("messages") or []) if isinstance(m, dict)]
                    if not messages or messages[-1].get("role") != "user" or not str(messages[-1].get("content", "")).strip():
                        return self._json({"error": "messages must end with a non-empty user message"}, 400)
                    question = str(messages[-1]["content"]).strip()
                else:
                    question = str(body.get("question", "")).strip()
                if not question:
                    return self._json({"error": "question is empty"}, 400)
                k = max(1, min(int(body.get("k", 10)), 30)); index = body.get("index")
                if q.get("stream", ["1"])[0] == "0":
                    rid, events = app.search(question, k, index, lambda e: None, messages)
                    done = next((e for e in reversed(events) if e["type"] in ("done", "error")), {})
                    return self._json({"id": rid, **done, "events": events})
                self.send_response(200); self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-cache"); self.send_header("X-Accel-Buffering", "no"); self.send_header("Connection", "close")
                self.end_headers(); self.close_connection = True
                alive = [True]

                def write(b):
                    if alive[0]:
                        try:
                            self.wfile.write(b); self.wfile.flush()
                        except (BrokenPipeError, ConnectionResetError, OSError):
                            alive[0] = False   # the client left: the search stops at its next event (kept in the history as cancelled)

                def emit(e):
                    write(f"event: {e['type']}\ndata: {json.dumps(e, ensure_ascii=False)}\n\n".encode())

                def gone():
                    write(b": ping\n\n")   # an SSE comment: the only way to notice a closed socket is to write to it
                    return not alive[0]
                app.search(question, k, index, emit, messages, gone)
                return
            if u.path == "/api/index":
                name = str(body.get("name", "")).strip()
                docs = body.get("documents") or []
                if not name.replace("_", "").replace("-", "").isalnum() or not docs:
                    return self._json({"error": "need name (letters, digits, - _) and documents"}, 400)
                if (app.data / "indexes" / name).exists():
                    return self._json({"error": f"index {name} exists"}, 409)
                src = app.data / "uploads" / name; src.mkdir(parents=True, exist_ok=True)
                with open(src / "docs.jsonl", "w", encoding="utf8") as f:
                    for d in docs:
                        if str(d.get("text", "")).strip():
                            f.write(json.dumps({"title": d.get("title") or "", "text": d["text"], "source": d.get("source", "")}, ensure_ascii=False) + "\n")
                try:
                    n = build(src, app.data / "indexes" / name)
                except SystemExit as ex:
                    return self._json({"error": str(ex)}, 400)
                return self._json({"name": name, "passages": n})
            return self._json({"error": "not found"}, 404)
    return H


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="data dir: indexes/<name>/ and history.sqlite")
    ap.add_argument("--index", required=True, help="index opened at start (a name under DATA/indexes)")
    ap.add_argument("--dist", help="built frontend (index.html + assets)")
    ap.add_argument("--host", default="127.0.0.1"); ap.add_argument("--port", type=int, default=0)
    ap.add_argument("--late-cache", default="")
    ap.add_argument("--max-searches", type=int, default=int(os.environ.get("MAG_MAX_SEARCHES", "4")), help="searches run at once (one 4090 is saturated at about 4)")
    a = ap.parse_args()
    from .engine import Engine
    from .config import Config
    cfg = Config()
    p = pathlib.Path(a.data) / "indexes" / a.index
    eng = Engine(p, cfg, workdir=pathlib.Path(a.data) / "work", late_cache=a.late_cache)
    app = App(eng, a.data, a.dist, a.max_searches)
    port = a.port or cfg.ports["api"]

    class S(ThreadingHTTPServer):
        daemon_threads = True
    import signal
    def _term(*_):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, _term)   # kill PID stops the models and the tool server it started
    print(f"MAG-API-UP http://{a.host}:{port}  index {eng.index.name} ({len(eng.index)} passages)", flush=True)
    try:
        S((a.host, port), make_handler(app)).serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        eng.close()


if __name__ == "__main__":
    main()
