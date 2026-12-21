"""An index = a folder with
  files.jsonl   one passage per line: {"file": "W000123", "paragraphs": ["Title: text"]}  (ids W + 6 digits)
  bm25/         bm25s index of the passages (English word tokens, stopwords dropped; same tokenizer as the pipeline)
  meta.jsonl    optional: {"file", "source", "title"} per passage (where a passage came from)
  late_index.pt first-stage passage vectors, built on the GPU the first time the engine opens the index
The MuSiQue libraries of the paper (data/agent_musdev, data/agent_musique) are indexes in this format already.
"""
import json, os, pathlib, re
from . import _core  # noqa: F401

CHUNK_WORDS = 120     # passage length when splitting long documents (MuSiQue passages are ~100 words)


def _passages(title, text, words=CHUNK_WORDS):
    paras = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    out, cur = [], []
    for p in paras:
        w = p.split()
        if cur and len(cur) + len(w) > words:
            out.append(" ".join(cur)); cur = []
        while len(w) > words * 1.5:   # a very long paragraph is cut into pieces
            out.append(" ".join(w[:words])); w = w[words:]
        cur += w
    if cur:
        out.append(" ".join(cur))
    return [f"{title}: {p}" for p in out]


def read_folder(src):
    """.txt / .md: title = first line (or file name), split into passages. .jsonl: one passage per line with
    "text" and optional "title" (kept as is, not split)."""
    src = pathlib.Path(src); items = []
    for path in sorted(src.rglob("*")):
        if path.suffix in (".txt", ".md"):
            raw = path.read_text(encoding="utf8", errors="ignore").strip()
            first, _, rest = raw.partition("\n")
            title = first.lstrip("# ").strip()[:120] if rest.strip() else path.stem
            body = rest if rest.strip() else raw
            items += [(str(path.relative_to(src)), title, p) for p in _passages(title, body)]
        elif path.suffix == ".jsonl":
            for line in open(path, encoding="utf8"):
                if line.strip():
                    r = json.loads(line); t = r.get("title") or path.stem
                    items.append((str(path.relative_to(src)), t, f"{t}: {r['text'].strip()}"))
    return items


def build(src, out):
    """Folder of documents -> index folder (files.jsonl, meta.jsonl, bm25/). Returns the number of passages."""
    import bm25s, env
    env.ENGLISH = True
    items = read_folder(src)
    if not items:
        raise SystemExit(f"no .txt/.md/.jsonl documents under {src}")
    if len(items) > 999999:
        raise SystemExit("at most 999999 passages per index")
    out = pathlib.Path(out); out.mkdir(parents=True, exist_ok=True)
    with open(out / "files.jsonl", "w", encoding="utf8") as f, open(out / "meta.jsonl", "w", encoding="utf8") as m:
        for i, (source, title, text) in enumerate(items):
            fid = f"W{i:06d}"
            f.write(json.dumps({"file": fid, "paragraphs": [text]}, ensure_ascii=False) + "\n")
            m.write(json.dumps({"file": fid, "source": source, "title": title}, ensure_ascii=False) + "\n")
    idx = bm25s.BM25(); idx.index(env.tokenize([t for _, _, t in items]), show_progress=False); idx.save(out / "bm25")
    return len(items)


class Index:
    """A built index folder. Passage text and metadata by id."""

    def __init__(self, path):
        self.path = pathlib.Path(path)
        if not (self.path / "files.jsonl").exists() or not (self.path / "bm25").exists():
            raise FileNotFoundError(f"{path} is not an index (files.jsonl + bm25/); build one with: mag index DIR OUT")
        self.text = {}
        for line in open(self.path / "files.jsonl", encoding="utf8"):
            r = json.loads(line); self.text[r["file"]] = r["paragraphs"][0]
        self.meta = {}
        if (self.path / "meta.jsonl").exists():
            for line in open(self.path / "meta.jsonl", encoding="utf8"):
                r = json.loads(line); self.meta[r["file"]] = r
        self.name = self.path.name

    def __len__(self):
        return len(self.text)

    def passage(self, pid, score=None):
        fid = pid.split("#")[0]; t = self.text.get(fid, "")
        title, _, body = t.partition(": ")
        out = {"id": fid, "title": title if body else "", "text": body or t}
        if fid in self.meta:
            mt = self.meta[fid]; out["source"] = mt.get("source")
            if mt.get("page") is not None:   # a PDF passage (file library): its page, and the rendered page
                out["page"] = mt["page"]
                if mt.get("page_id") is not None:
                    out["image"] = f"/api/library/page/{mt['page_id']}.jpg"
        if score is not None:
            out["score"] = round(float(score), 3)
        return out

    @staticmethod
    def build(src, out):
        build(src, out)
        return Index(out)
