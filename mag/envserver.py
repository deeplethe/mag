"""The agent's tool server (search / read / list / sql) over one index, with the hybrid first stage and the two-tier
search judge. Same logic as the research scripts env_hyb.py + env_fast.py: the BM25 candidate stage of env.Library is
replaced by the top 100 of z(late interaction, first 4 layers) + w * z(BM25); the 100 are judged by the layer-12
prefilter, its best 20 by the full model. Runs as its own process (it patches bm25s / env globals).

Default (one vLLM engine with the mag_exit plugin): the query is encoded by the engine (model "ret4": layers 1..4 + final
norm, first 128 dims), the prefilter is the engine's layer-12 exit (model "point12"), the full judge is model "point";
judge requests go through the plugin's batched /mag/score route (MAG_SCORE_ROUTE=1). The passage vectors are held in the
packed layout (late.pack / late.maxsim: one GEMM per block) and cached in INDEX/first_stage.pt.
usage: python -m mag.envserver --data INDEX --port P --judge URL#point12 --judge-full URL#point --pad N --late-ckpt MERGED|slice --ret-url URL
"""
import argparse, json, os, sys, threading, time, pathlib
from . import _core  # noqa: F401  (puts the pipeline modules on sys.path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True); ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--judge", required=True); ap.add_argument("--judge-full", default="")
    ap.add_argument("--keep", type=int, default=30); ap.add_argument("--candidates", type=int, default=100)
    ap.add_argument("--pad", type=int, required=True, help="vLLM attention block size (judge prefix padding)")
    ap.add_argument("--hyb-w", type=float, default=0.3); ap.add_argument("--late-ckpt", required=True)
    ap.add_argument("--late-cache", default="", help="first-stage vectors to use instead of INDEX/first_stage.pt (read only)")
    ap.add_argument("--ret-url", default="", help="vLLM engine with the mag_exit plugin: encode with its model ret4 (else in-process torch)")
    a = ap.parse_args()
    os.environ.update(JUDGE_FORMAT="ranker", JUDGE_CANDIDATES=str(a.candidates), JUDGE_PAD=str(a.pad))
    if a.judge_full:
        os.environ.update(JUDGE_FULL=a.judge_full, JUDGE_FULL_KEEP=str(a.keep))
    import torch, numpy as np, bm25s, env, judge
    from .library import NO_TEXT
    import late as LT
    enc = LT.encoder(a.late_ckpt, a.ret_url)

    # env_fast: the shared part of the judge prompts is tokenized once per call (same token ids as judge.load with JUDGE_PAD)
    orig = judge.load

    def load(path, device="cuda"):
        if not path.startswith("http"):
            return orig(path, device)
        from transformers import AutoTokenizer
        url, name = path.split("#"); tok = AutoTokenizer.from_pretrained(os.environ.get("MAG_BASE", "Qwen/Qwen3.5-4B"))
        yes, no = tok.convert_tokens_to_ids("yes"), tok.convert_tokens_to_ids("no"); pad = a.pad
        orig_score = orig(path, device)

        def rscore(texts, chunk=64):
            if not texts:   # nothing to judge (an empty library)
                return []
            out = _rscore(texts)
            marks = [NO_TEXT in t for t in texts]
            if any(marks):   # a scanned page (no text layer) cannot be judged from text: the median, not a "no"
                rest = sorted(v for v, m in zip(out, marks) if not m) or [0.0]
                out = [rest[len(rest) // 2] if m else v for v, m in zip(out, marks)]
            return out

        def _rscore(texts):
            k = texts[0].index("<Document>: ")
            if any(t[:k + 12] != texts[0][:k + 12] for t in texts):
                return orig_score(texts)
            s = tok(texts[0][:k], add_special_tokens=False)["input_ids"]; s = s + [198] * ((-len(s)) % pad)
            ds = tok([t[k:] for t in texts], add_special_tokens=False)["input_ids"]
            if os.environ.get("MAG_SCORE_ROUTE") == "1":   # the plugin's /mag/score route: same engine requests, no OpenAI layer
                import urllib.request
                rq = urllib.request.Request(url.rsplit("/v1", 1)[0] + "/mag/score", headers={"Content-Type": "application/json"},
                                            data=json.dumps({"model": name, "prefix": s, "docs": ds, "yes": yes, "no": no}).encode())
                with urllib.request.urlopen(rq, timeout=600) as f_:
                    return json.loads(f_.read())["scores"]
            ids = [s + d for d in ds]
            return [c["logprobs"]["top_logprobs"][0].get("yes", -30.0) - c["logprobs"]["top_logprobs"][0].get("no", -30.0)
                    for c in judge.remote(url, name, ids, allowed=[yes, no], chunk=int(os.environ.get("JUDGE_CHUNK", "128")))]
        return rscore
    judge.load = load

    # env_hyb: hybrid first stage
    env.ENGLISH = True; tokfn = env.tokenize
    def zn(s):   # standardise; a constant score (e.g. BM25 of a query with no English token: all zeros) counts 0, not NaN
        sd = s.std()
        return (s - s.mean()) / sd if sd > 0 else torch.zeros_like(s)
    d = pathlib.Path(a.data)
    rows = [json.loads(l) for l in open(d / "files.jsonl", encoding="utf8")]
    docs = [p for r in rows for p in r["paragraphs"]]
    t0 = time.time(); real_load = bm25s.BM25.load

    def first_stage():
        """The packed passage vectors of this index: --late-cache, else INDEX/first_stage.pt, else converted from an old
        INDEX/late_index.pt (block layout) when it was built by the current first-stage model, else encoded now."""
        tag = {"late_ckpt": a.late_ckpt.split("|")[-1] if "|" in a.late_ckpt else a.late_ckpt, "model": os.path.basename(a.late_ckpt.split("|")[0].rstrip("/")), "layers": 4}
        own = str(d / "first_stage.pt"); legacy = d / "late_index.pt"
        for path, explicit in ((a.late_cache, True), (own, False), (str(legacy), False)):
            if not path or not os.path.exists(path):
                continue
            t_ = time.time(); P, old_tag, old = LT.load_cache(path)
            if P.n != len(docs):
                msg = f"{path} has {P.n} passages, the index {len(docs)}"
                if explicit:
                    raise SystemExit(f"FIRST-STAGE-MISMATCH {msg}: pass another --late-cache or none (the index then builds its own)")
                print(f"FIRST-STAGE-STALE {msg}; ignored", flush=True); continue
            ok, cos = LT.check(enc, docs, P)
            if not ok:
                msg = f"{path} was built by another first-stage model (re-encoded passages agree at cosine {cos:.3f})"
                if explicit:
                    raise SystemExit(f"FIRST-STAGE-MISMATCH {msg}: delete it / pass none, and the index builds {own}")
                print(f"FIRST-STAGE-STALE {msg}; ignored, rebuilding", flush=True); continue
            print(f"FIRST-STAGE-LOADED {path} ({'old block layout, packed' if old else 'packed'}; check cosine {cos:.3f}) in {time.time() - t_:.1f} s", flush=True)
            if old and not explicit:   # keep the converted copy next to the old file (which is left as it is)
                LT.save_packed(P, own, tag); print("FIRST-STAGE-SAVED", own, flush=True)
            return P
        t_ = time.time(); vecs = enc.passages(docs)
        P = LT.pack_vectors(list(range(len(docs))), vecs, len(docs)); del vecs
        LT.save_packed(P, own, tag)
        print(f"FIRST-STAGE-BUILT {len(docs)} passages in {time.time() - t_:.1f} s -> {own}", flush=True)
        return P

    class Hyb:
        threadsafe = True   # Library.search skips its global lock: nothing here changes per query, the encoder is thread-safe

        def __init__(s, docs, bm25_path):
            s.P = first_stage(); s.n = s.P.n; s.bi = real_load(bm25_path)
            print("LATE-PACKED blocks", len(s.P.blocks), "rows", s.P.n, "GiB %.3f" % (s.P.nbytes() / 2**30), flush=True)

        def bm25(s, q):   # dense BM25 scores of every passage (= retrieve(k=n) scattered back, without the full sort)
            t = tokfn([q])[0]
            if not any(w in s.bi.vocab_dict for w in t):
                return torch.zeros(s.n, device="cuda")
            return torch.from_numpy(np.asarray(s.bi.get_scores(t), dtype=np.float32)).cuda()

        @torch.inference_mode()
        def scores(s, q):
            return zn(LT.maxsim(enc.query(q), s.P).float()) + a.hyb_w * zn(s.bm25(q))

        def retrieve(s, qs, k, show_progress=False):
            return np.array([s.scores(q).topk(min(k, s.n)).indices.tolist() for q in qs]), None

    if (d / "library.sqlite").exists():   # the file library (mag.library): BM25 = FTS5, vectors kept in SQLite, hot reload
        x = library_mode(a, d, docs, enc, tokfn, torch, np)
    else:
        x = Hyb(docs, d / "bm25")
    print("LATE-BUILT", len(docs), round(time.time() - t0), "s", flush=True)
    env.tokenize = lambda t: t   # Library.search hands the raw query to Hyb.retrieve
    bm25s.BM25.load = staticmethod(lambda *args, **kw: x)
    env.serve(argparse.Namespace(english=True, simplify=False, reader="", data=str(d), judge=a.judge, dense=None, prior=None, port=a.port))


def library_mode(a, d, docs, enc, tokfn, torch, np):
    """The first stage over a library index folder: first-stage vectors of every live passage loaded from SQLite (the
    missing ones encoded and stored), BM25 from its FTS5 table, tombstones (empty passages) masked out. Adds the
    tool "reload": the library changed (files.jsonl re-exported), take in the new passages."""
    import env
    from .library import connect, NO_TEXT
    db = connect(d / "library.sqlite")

    import late as LT

    class LibLate:
        """Passage vectors of the live passages (CPU, by id) and their packed copy on the GPU, rebuilt at every sync."""
        def __init__(s):
            s.n = 0; s.vecs = {}; s.have = set(); s.lock = threading.Lock(); s.P = LT.pack_vectors([], [], 0, full=False)
            s.fresh()

        def fresh(s):
            """Vectors stored by another first-stage model (an older MAG) are dropped and encoded again."""
            rows = db.execute("SELECT id, n, v FROM vectors WHERE n > 0 ORDER BY id LIMIT 200").fetchall()
            rows = [r for r in rows if r[0] < len(docs) and docs[r[0]]][:4]
            if not rows:
                return
            cos = LT.agreement(enc.passages([docs[r[0]] for r in rows]), [s.vec(r) for r in rows])
            if cos < 0.9:
                print(f"LIBRARY-VECTORS-STALE stored first-stage vectors agree at cosine {cos:.3f} with the current model: "
                      "dropped, every passage is encoded again", flush=True)
                db.execute("DELETE FROM vectors"); db.commit()

        @staticmethod
        def vec(r):
            _, n, v = r; return torch.frombuffer(bytearray(v), dtype=torch.float16).view(n, len(v) // (2 * n))

        def encode(s, ids, texts):   # new passages: encode, store
            out = enc.passages(texts)
            for b in range(0, len(ids), 256):
                db.executemany("INSERT OR REPLACE INTO vectors(id, n, v) VALUES (?, ?, ?)",
                               [(i, len(e), e.numpy().tobytes()) for i, e in zip(ids[b:b + 256], out[b:b + 256])]); db.commit()
            return dict(zip(ids, out))

        def sync(s, docs):
            """Vectors for every live passage not loaded yet (from SQLite, else encoded). -> (added, encoded)"""
            need = [i for i, t in enumerate(docs) if t and i not in s.have]
            rows = []
            for b in range(0, len(need), 900):
                q = need[b:b + 900]
                rows += db.execute(f"SELECT id, n, v FROM vectors WHERE id IN ({','.join('?' * len(q))}) AND n > 0", q).fetchall()
            got = {r[0] for r in rows}; missing = [i for i in need if i not in got]
            new = {r[0]: s.vec(r) for r in rows}
            if missing:
                new.update(s.encode(missing, [docs[i] for i in missing]))
            with s.lock:
                s.vecs.update(new); s.n = max(s.n, len(docs)); s.have.update(need)
                ids = sorted(s.vecs); s.P = LT.pack_vectors(ids, [s.vecs[i] for i in ids], s.n, full=False)
            return len(need), len(missing)

        @torch.inference_mode()
        def scores(s, q):
            return LT.maxsim(enc.query(q), s.P)   # s.P is replaced, never changed: no lock

    def zv(v, ok):   # standardise over the valid passages only
        m = v[ok]
        if m.numel() < 2:
            return torch.zeros_like(v)
        sd = m.std()
        return (v - m.mean()) / sd if sd > 0 else torch.zeros_like(v)

    class Pages:
        """PDF pages by their image (mag/_core/imgret.py), loaded only once the library has pages."""
        def __init__(s):
            s.M = None; s.ch = []; s.have = set(); s.size = 0; s.lock = threading.Lock(); s.off = None; s.waiting = None

        def model(s):
            if s.M is not None or s.off:
                return s.M
            ck = os.environ.get("MAG_IMAGE_CKPT", ""); lock = os.environ.get("MAG_IMAGE_LOCK", "")
            if not ck or not os.path.exists(ck):
                s.off = f"no page-image retriever ({ck or 'MAG_IMAGE_CKPT unset'})"; print("PAGES-OFF", s.off, flush=True); return None
            if lock:   # a shared GPU: take its lock, unless a live process of someone else holds it
                if os.path.exists(lock):
                    held = open(lock).read(); pid = held.rsplit("pid ", 1)[-1].strip() if "pid " in held else ""
                    if not (pid.isdigit() and not os.path.exists(f"/proc/{pid}")):   # not sticky: tried again at the next reload
                        msg = f"GPU lock {lock} held: {held.strip()[:80]}"
                        if msg != s.waiting:
                            print("PAGES-WAIT", msg, flush=True)
                        s.waiting = msg; return None
                open(lock, "w").write(f"mag file library page-image retriever pid {os.getpid()}\n")
                import atexit, signal
                atexit.register(lambda: os.path.exists(lock) and str(os.getpid()) in open(lock).read() and os.remove(lock))
                signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
            from imgret import PageRetriever
            t = time.time(); s.M = PageRetriever(ck, os.environ.get("MAG_IMAGE_DEVICE", "cuda:0"))
            print("PAGES-MODEL", ck, s.M.dev, round(time.time() - t), "s", flush=True)
            return s.M

        @torch.inference_mode()
        def sync(s):
            """Vectors of every live page not loaded yet (from SQLite, else encoded from its JPEG). -> (added, encoded)"""
            import io
            from PIL import Image
            live = [r[0] for r in db.execute("SELECT id FROM pages WHERE live=1")]
            need = [i for i in live if i not in s.have]
            if not need or s.model() is None:
                return 0, 0
            M = s.M; rows = []
            for b in range(0, len(need), 900):
                q = need[b:b + 900]
                rows += db.execute(f"SELECT id, n, v FROM page_vectors WHERE id IN ({','.join('?' * len(q))}) AND n > 0", q).fetchall()
            got = {r[0] for r in rows}; missing = [i for i in need if i not in got]; new = []
            for b in range(0, len(rows), 16):   # stored: every page has the same number of image tokens at 800x1024
                g = rows[b:b + 16]; T = max(r[1] for r in g); D = len(g[0][2]) // (2 * g[0][1])
                P = torch.zeros(len(g), T, D, dtype=torch.float16); k = torch.zeros(len(g), T, dtype=torch.bool)
                for r, (_, n, v) in enumerate(g):
                    P[r, :n] = torch.frombuffer(bytearray(v), dtype=torch.float16).view(n, D); k[r, :n] = True
                new.append((torch.tensor([i for i, _, _ in g], device=M.dev), P.to(M.dev), k.to(M.dev)))
            for b in range(0, len(missing), 8):
                ids = missing[b:b + 8]
                ims = {i: Image.open(io.BytesIO(j)) for i, j in db.execute(
                    f"SELECT id, jpeg FROM pages WHERE id IN ({','.join('?' * len(ids))})", ids) if j}
                ids = [i for i in ids if i in ims]
                if not ids:
                    continue
                P = M.pages([ims[i] for i in ids])
                db.executemany("INSERT OR REPLACE INTO page_vectors(id, n, v) VALUES (?, ?, ?)",
                               [(i, P.shape[1], P[r].cpu().numpy().tobytes()) for r, i in enumerate(ids)]); db.commit()
                new.append((torch.tensor(ids, device=M.dev), P, torch.ones(P.shape[:2], dtype=torch.bool, device=M.dev)))
            torch.cuda.empty_cache()
            with s.lock:
                s.ch = s.ch + new; s.have.update(need); s.size = max([s.size] + [i + 1 for i in need])
            return len(need), len(missing)

        @torch.inference_mode()
        def scores(s, q):
            """-> score of every page id (on the text device; pages not loaded: 0)."""
            E = s.M.query(q); out = torch.zeros(s.size, device=s.M.dev)
            with s.lock:
                for ix, P, mk in s.ch:
                    out[ix] = torch.einsum("td,pud->ptu", E, P).masked_fill(~mk[:, None, :], -1.).amax(-1).float().mean(-1)
            return out.to("cuda")

    pages = Pages()

    class LibHyb:
        def __init__(s, docs):
            s.x = LibLate(); s.lock = threading.Lock(); s.n = 0; s.nv = 0; s.pg = None; s.refresh(docs)

        def refresh(s, docs):
            added, encoded = s.x.sync(docs)
            ok = torch.zeros(len(docs), dtype=torch.bool)
            have = [i for i in s.x.have if i < len(docs) and docs[i]]
            if have:
                ok[torch.tensor(have)] = True
            padd, penc = pages.sync()
            pg = None
            if pages.M is not None and pages.have:   # passage -> its page; which pages are loaded; which passages are scans
                pof = torch.full((len(docs),), -1, dtype=torch.long)
                for i, pid in db.execute("SELECT id, page_id FROM passages WHERE live=1 AND page_id IS NOT NULL"):
                    if i < len(docs):
                        pof[i] = pid
                pok = torch.zeros(pages.size, dtype=torch.bool); pok[torch.tensor(sorted(pages.have))] = True
                live = {r[0] for r in db.execute("SELECT id FROM pages WHERE live=1")}
                pok &= torch.tensor([i in live for i in range(pages.size)], dtype=torch.bool)
                scan = torch.tensor([bool(t) and NO_TEXT in t for t in docs], dtype=torch.bool)
                pg = (pof.cuda(), pok.cuda(), scan.cuda())
            with s.lock:
                s.valid = ok.cuda(); s.n = len(docs); s.nv = int(ok.sum()); s.pg = pg
            off = pages.off or (pages.waiting if pages.M is None else None)
            return {"passages": s.nv, "added": added, "encoded": encoded, "pages": len(pages.have), "pages_encoded": penc,
                    **({"pages_off": off} if off else {})}

        def bm25(s, q):
            out = torch.zeros(s.n, device="cuda"); t = list(dict.fromkeys(tokfn([q])[0]))
            if t:
                rows = db.execute("SELECT rowid, -bm25(fts) FROM fts WHERE fts MATCH ? ORDER BY bm25(fts) LIMIT 5000",
                                  (" OR ".join(f'"{w}"' for w in t),)).fetchall()
                rows = [r for r in rows if r[0] < s.n]
                if rows:
                    out[torch.tensor([r[0] for r in rows], device="cuda")] = torch.tensor([r[1] for r in rows], dtype=torch.float, device="cuda")
            return out

        @torch.inference_mode()
        def scores(s, q):
            with s.lock:
                ok, pg = s.valid, s.pg
                sc = zv(s.x.scores(q).float()[:s.n], ok) + a.hyb_w * zv(s.bm25(q), ok)
                if pg is not None:   # PDF pages: z(text hybrid) + 1.0 z(page image); a scan by its image alone
                    pof, pok, scan = pg; sc = zv(sc, ok)
                    zp = zv(pages.scores(q), pok)
                    on = (pof >= 0) & pok[pof.clamp_min(0)]
                    img = torch.zeros_like(sc); img[on] = zp[pof[on]]
                    sc = torch.where(scan, 2 * img, sc + img)
                return sc.masked_fill(~ok, float("-inf"))

        def retrieve(s, qs, k, show_progress=False):
            if s.nv == 0:
                return np.zeros((len(qs), 0), dtype=np.int64), None
            return np.array([s.scores(q).topk(min(k, s.nv)).indices.tolist() for q in qs]), None

    x = LibHyb(docs)

    def reload(self):
        """The library changed: read files.jsonl again, load or encode the new passages' vectors."""
        files, order, texts = {}, [], []
        for line in open(d / "files.jsonl", encoding="utf8"):
            row = json.loads(line); files[row["file"]] = row["paragraphs"]
            order.extend((row["file"], i) for i in range(len(row["paragraphs"]))); texts += row["paragraphs"]
        self.files = files; self.order = order   # the new ids only become valid in the first stage after this
        return x.refresh(texts)
    env.Library.reload = reload
    env.TOOLS = tuple(env.TOOLS) + ("reload",)
    return x


if __name__ == "__main__":
    main()
