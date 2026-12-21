#!/usr/bin/env python3
"""Serves the agent's four tools over HTTP: search, read, list_files and query_table.

search is BM25 over paragraphs, optionally reranked by the pruned reader. Tables are
CSV files in data/agent/tables, exposed to DuckDB as views named after the file.

Runs on the GPU server:
    CUDA_VISIBLE_DEVICES=0 .venv-rl/bin/python experiments/agent/env.py serve --port 8765
    curl -s localhost:8765/search --data-urlencode "query=丰巢取件码丢了"
"""

import argparse
import contextlib
import json
import os
import pathlib
import re
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs

TIMING = threading.local()   # seconds of the last search's stages in this thread, sent back as the X-Mag-Timing header

import numpy as np

OUT = pathlib.Path("data/agent")
RUNS = pathlib.Path("runs")
CANDIDATES = int(os.environ.get("CANDIDATES", "50"))
JUDGE_CANDIDATES = int(os.environ.get("JUDGE_CANDIDATES", "100"))
DENSE_K = int(os.environ.get("DENSE_K", "100"))   # dense hits added to the BM25 candidates (--dense)
RERANK_CHUNK = 400    # reranker pairs per forward pass
SNIPPET = 160
READ_LIMIT = 8
ROW_LIMIT = 30


CONVERT = None


ENGLISH = False
STOPWORDS = set(
    "a an the of in on at to for from by with and or but is are was were be been being as that this these those it its "
    "which who whom whose what when where why how did do does done has have had not no than then there their they he she "
    "his her him them we you your i me my our us so if into about over under after before between during".split()
)


def tokenize(texts):
    if ENGLISH:  # English corpora: lowercase words, common function words dropped
        return [[w for w in re.findall(r"[a-z0-9]+", t.lower()) if w not in STOPWORDS] for t in texts]
    import jieba

    if CONVERT:
        texts = [CONVERT(t) for t in texts]
    return [jieba.lcut(t) for t in texts]


class Library:
    def __init__(self, reader=None, data=OUT, judge=None, dense=None, prior=None):
        import bm25s
        import duckdb

        self.files = {}
        self.order = []
        with open(data / "files.jsonl", encoding="utf8") as f:
            for line in f:
                row = json.loads(line)
                self.files[row["file"]] = row["paragraphs"]
                self.order.extend((row["file"], i) for i in range(len(row["paragraphs"])))
        index_path = data / "bm25"
        if index_path.exists():
            self.index = bm25s.BM25.load(index_path)
        else:
            self.index = bm25s.BM25()
            self.index.index(tokenize([self.files[f][i] for f, i in self.order]), show_progress=False)
            self.index.save(index_path)
        self.lock = threading.Lock()
        self.reader = load_reader(reader) if reader else None
        self.judge = None
        if judge:  # contextual evidence judge (judge.py), used when a search carries the question
            import judge as judge_module
            self.judge, self.judge_fmt = judge_module.load(judge if judge.startswith("http") else str(RUNS / "judge" / judge)), judge_module.fmt
            if os.environ.get("JUDGE_FORMAT") == "ranker":   # the final ranker (ranker.py, 4B) as the search-time judge
                import ranker
                self.judge_fmt = lambda question, chain, query, doc, f: ranker.fmt(question, chain, f, doc)
            else:
                self.judge_fmt = lambda question, chain, query, doc, f, fmt=self.judge_fmt: fmt(question, chain, query, doc)
            self.judge_lock = threading.Lock() if not judge.startswith("http") else contextlib.nullcontext()
            self.judge_full = None   # cascade: JUDGE_FULL=url#name rescoring the judge's best JUDGE_FULL_KEEP candidates (the judge is then a cheap prefilter)
            if os.environ.get("JUDGE_FULL"):
                self.judge_full, self.judge_full_keep = judge_module.load(os.environ["JUDGE_FULL"]), int(os.environ.get("JUDGE_FULL_KEEP", "30"))

        self.prior = {}
        if prior:  # second round: "QUESTIONS.jsonl,RANKED.jsonl", the first-round ranking of every question (ranker.py)
            questions, ranked = prior.split(",")
            text = {json.loads(l)["id"]: json.loads(l)["question"].strip() for l in open(questions, encoding="utf8")}
            for l in open(ranked):
                row = json.loads(l)
                self.prior[text[row["id"]]] = [(f, 0) for f in row["ranked"][:10] if f in self.files]

        self.dense = None
        if dense:  # hybrid retrieval: an embedding model (ranker.embedder), paragraph vectors cached next to the library
            import ranker
            self.dense = ranker.embedder(dense, self, cache=data / f"dense_{pathlib.Path(dense.rstrip('/')).parts[-3][-24:]}.pt")
            self.dense_lock = threading.Lock()

        self.db = duckdb.connect()
        self.tables = {}
        for path in sorted((data / "tables").glob("*.csv")):
            name = re.sub(r"\W", "_", path.stem)
            self.db.execute(f"CREATE VIEW {name} AS SELECT * FROM read_csv_auto('{path}', header=true)")
            columns = [c[0] for c in self.db.execute(f"DESCRIBE {name}").fetchall()]
            self.tables[name] = columns

    def search(self, query, k=5, candidates=None, question=None, chain="", exclude=None):
        """candidates: BM25 hits handed to the reranker (default CANDIDATES; set per request for experiments).
        question (+ chain, the relations found so far): rerank by the contextual judge when the library has one."""
        k = max(1, min(int(k), 10))
        use_judge = self.judge is not None and question
        candidates = max(k, min(int(candidates or (JUDGE_CANDIDATES if use_judge else CANDIDATES)), 100))
        t0 = time.time()
        # the packed hybrid first stage (mag.envserver) is thread-safe: concurrent searches skip the global lock
        with (contextlib.nullcontext() if getattr(self.index, "threadsafe", False) else self.lock):
            hits, _ = self.index.retrieve(tokenize([query]), k=min(candidates, len(self.order)), show_progress=False)
        found = [self.order[i] for i in hits[0].tolist()]
        TIMING.last = {"retrieve": round(time.time() - t0, 3), "candidates": len(found)}
        prior = self.prior.get((question or "").strip())
        if prior and not (chain or "").strip():   # nothing found yet: open with the first round's best passages
            return [{"file": f, "paragraph": i, "text": self.files[f][i][:SNIPPET]} for f, i in prior[:k]]
        if prior:   # later searches bring passages the opening did not show
            found = [x for x in found if x not in prior]
        if self.dense:  # interleave BM25 and dense hits (the judge then reranks the union)
            with self.dense_lock:
                extra = [self.order[i] for i in self.dense([query], min(DENSE_K, len(self.order)), idx=True)[0]]
            found = list(dict.fromkeys(x for pair in zip(found + [None] * len(extra), extra + [None] * len(found)) for x in pair if x))
        if use_judge:
            texts = [self.judge_fmt(question, chain or "", query, self.files[f][i], f) for f, i in found]
            t1 = time.time()
            with self.judge_lock:
                scores = np.array(self.judge(texts))
            order = np.argsort(-scores, kind="stable").tolist()
            TIMING.last["prefilter"] = round(time.time() - t1, 3)
            if self.judge_full:
                t2 = time.time()
                head = order[:self.judge_full_keep]; full = np.array(self.judge_full([texts[i] for i in head]))
                order = [head[i] for i in np.argsort(-full, kind="stable")] + order[self.judge_full_keep:]
                TIMING.last.update(judge=round(time.time() - t2, 3), kept=len(head))
            found = [found[i] for i in order]
            _stage_log(TIMING.last)
        elif self.reader:
            scores = self.reader([query] * len(found), [self.files[f][i] for f, i in found])
            found = [found[i] for i in np.argsort(-scores)]
        if exclude:   # passages this episode has already been shown (a repeated query pages on instead of looping)
            skip = set(exclude); found = [x for x in found if x[0] not in skip] or found
        return [
            {"file": f, "paragraph": i, "text": self.files[f][i][:SNIPPET]}
            for f, i in found[:k]
        ]

    def read(self, file, start=0, count=READ_LIMIT):
        paragraphs = self.files.get(file)
        if paragraphs is None:
            return {"error": f"no file {file}"}
        start = max(0, int(start))
        count = max(1, min(int(count), READ_LIMIT))
        return {
            "file": file,
            "total_paragraphs": len(paragraphs),
            "paragraphs": [{"paragraph": i, "text": paragraphs[i]} for i in range(start, min(start + count, len(paragraphs)))],
        }

    def list_files(self, keyword=""):
        hits = [f for f, ps in self.files.items() if keyword and any(keyword in p for p in ps[:1])][:20]
        return {"files": [{"file": f, "first_paragraph": self.files[f][0][:60]} for f in hits], "tables": self.tables}

    def query_table(self, sql):
        if not re.match(r"^\s*(select|with)\b", sql, re.I):
            return {"error": "only SELECT queries are allowed"}
        try:
            with self.lock:
                cursor = self.db.execute(sql)
                columns = [c[0] for c in cursor.description]
                rows = cursor.fetchmany(ROW_LIMIT)
        except Exception as error:  # the agent sees the error and can retry
            return {"error": str(error)[:300]}
        return {"columns": columns, "rows": [[str(v) for v in row] for row in rows]}


_ST = {"rows": [], "n": 0, "lock": threading.Lock()}


def _stage_log(t):
    """SEARCH-MS line in the tool server's log every SEARCH_LOG_EVERY (200) judged searches: median / p90 of the first
    stage, the layer-12 prefilter, the full-depth judge and their sum, in ms."""
    every = int(os.environ.get("SEARCH_LOG_EVERY", "200"))
    if every <= 0:
        return
    row = [t.get("retrieve", 0.0), t.get("prefilter", 0.0), t.get("judge", 0.0)]
    with _ST["lock"]:
        _ST["rows"].append(row + [sum(row)]); _ST["n"] += 1; n = _ST["n"]
        if n % every:
            return
        a = np.array(_ST["rows"]) * 1000; _ST["rows"] = []
    print("SEARCH-MS n", n, " ".join(f"{nm} med {np.median(a[:, j]):.0f} p90 {np.percentile(a[:, j], 90):.0f}"
                                     for j, nm in enumerate(("first", "pre12", "full", "total"))), flush=True)


def load_reader(name):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(RUNS / name / "model")
    mapping = np.load(RUNS / name / "token_map.npy")
    model = AutoModelForSequenceClassification.from_pretrained(RUNS / name / "model", torch_dtype=torch.bfloat16).cuda().eval()
    lock = threading.Lock()

    @torch.inference_mode()
    def score(queries, texts):
        """Scores (query, text) pairs; queries is one per text. Chunked to bound GPU memory."""
        out = []
        for start in range(0, len(texts), RERANK_CHUNK):
            batch = tokenizer(queries[start: start + RERANK_CHUNK], texts[start: start + RERANK_CHUNK], padding=True,
                              truncation=True, max_length=320, return_tensors="np")
            with lock:
                ids = torch.from_numpy(mapping[batch["input_ids"]]).cuda()
                mask = torch.from_numpy(batch["attention_mask"]).cuda()
                out.append(model(input_ids=ids, attention_mask=mask).logits.squeeze(-1).float().cpu().numpy())
        return np.concatenate(out) if out else np.zeros(0)

    return score


TOOLS = ("search", "read", "list_files", "query_table")


def call(library, name, arguments):
    if name not in TOOLS:
        return {"error": f"unknown tool {name}"}
    try:
        return getattr(library, name)(**arguments)
    except TypeError as error:
        return {"error": str(error)[:300]}


def serve(args):
    global CONVERT, ENGLISH
    ENGLISH = args.english
    if args.simplify:
        import opencc

        CONVERT = opencc.OpenCC("t2s").convert
    start = time.time()
    library = Library(args.reader, pathlib.Path(args.data), args.judge, args.dense, args.prior)
    print(f"ready in {time.time() - start:.0f}s: {len(library.order)} paragraphs, {len(library.tables)} tables", flush=True)

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = self.rfile.read(int(self.headers.get("Content-Length", 0))).decode("utf8")
            if self.headers.get("Content-Type", "").startswith("application/json"):
                arguments = json.loads(body or "{}")
            else:
                arguments = {k: v[0] for k, v in parse_qs(body).items()}
            TIMING.last = None
            result = call(library, self.path.strip("/"), arguments)
            data = json.dumps(result, ensure_ascii=False).encode("utf8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            if getattr(TIMING, "last", None):
                self.send_header("X-Mag-Timing", json.dumps(TIMING.last))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *_):
            pass

    class Server(ThreadingHTTPServer):
        # several serve processes may share one port (the kernel spreads connections across them),
        # which spreads the GIL-bound tokenization; a deeper backlog avoids resets under bursts
        allow_reuse_port = True
        request_queue_size = 128

    Server(("127.0.0.1", args.port), Handler).serve_forever()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    step = commands.add_parser("serve")
    step.add_argument("--port", type=int, default=8765)
    step.add_argument("--data", default=str(OUT), help="library folder with files.jsonl and tables/")
    step.add_argument("--simplify", action="store_true", help="match traditional and simplified characters")
    step.add_argument("--english", action="store_true", help="English word tokenization for BM25 instead of jieba")
    step.add_argument("--reader", default="b100q30", help="run name of the reranker, or empty for BM25 only")
    step.add_argument("--judge", help="run name under runs/judge of the contextual judge (judge.py)")
    step.add_argument("--dense", help="path of an embedding model: dense hits join the BM25 candidates")
    step.add_argument("--prior", help="QUESTIONS.jsonl,RANKED.jsonl: a first-round ranking shown as the opening search result")
    arguments = parser.parse_args()
    serve(arguments)
    sys.exit(0)
