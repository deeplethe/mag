"""Contextual evidence judge (SAG2-Jev style): question + relation chain found so far + search query + candidate
paragraph -> is this a passage still needed for the question? Qwen3-Reranker-0.6B, scored as logit(yes) - logit(no).
  data   python judge.py data OUT.jsonl            pairs from data/agent_mh_train hops.jsonl (train questions) and BM25
  data2  python judge.py data2 RUNS.jsonl OUT.jsonl [MIX.jsonl]   pairs from the searches of agent trajectories on
         the train library (query + that turn's relation chain; gold not yet seen = 1), plus the pairs of MIX
  train  python judge.py train DATA.jsonl RUN      fine-tunes the reranker (runs/judge/RUN)
Shared with env.py (--judge RUN): fmt() and load().
"""
import json, os, random, re, sys
BASE = "Qwen/Qwen3-Reranker-0.6B"
INSTRUCT = ("Given a multi-hop question, the relations found so far and the current search, judge whether the document "
            "is evidence that is still needed: it states a fact on the path to the answer that the found relations "
            "do not already cover.")
PREFIX = ('<|im_start|>system\nJudge whether the Document meets the requirements based on the Query and the Instruct '
          'provided. Note that the answer can only be "yes" or "no".<|im_end|>\n<|im_start|>user\n')
SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
DOC_CHARS = int(os.environ.get("JUDGE_DOC_CHARS", "1000")) or None   # characters of a passage the pointwise prompts show; 0 = the whole passage


def fmt(question, chain, query, doc):
    found = chain.strip() or "(nothing yet)"
    return (f"{PREFIX}<Instruct>: {INSTRUCT}\n<Query>: Question: {question}\nFound:\n{found}\nSearch: {query}\n"
            f"<Document>: {doc[:DOC_CHARS]}{SUFFIX}")


def lm(path):
    """The language model at path: Qwen3 rerankers load as causal LMs, the agent's base (Qwen3.5) as image-text-to-text."""
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM, AutoModelForImageTextToText
    cls = AutoModelForImageTextToText if AutoConfig.from_pretrained(path).model_type.startswith("qwen3_5") else AutoModelForCausalLM
    return cls.from_pretrained(path, dtype=torch.bfloat16)


def remote(url, name, texts, max_tokens=1, logprobs=2, allowed=None, temperature=0.0, threads=8, chunk=64):
    """Completions of a vLLM OpenAI server (served with --logprobs-mode processed_logprobs) in parallel chunks ->
    one choice per text, in order."""
    import urllib.request
    from concurrent.futures import ThreadPoolExecutor

    def post(part):
        body = {"model": name, "prompt": part, "max_tokens": max_tokens, "temperature": temperature}
        if logprobs:
            body["logprobs"] = logprobs
        if allowed:
            body["allowed_token_ids"] = allowed
        req = urllib.request.Request(f"{url}/completions", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=3600) as r:
            return sorted(json.loads(r.read())["choices"], key=lambda c: c["index"])
    parts = [texts[i:i + chunk] for i in range(0, len(texts), chunk)]
    with ThreadPoolExecutor(threads) as ex:
        return [c for res in ex.map(post, parts) for c in res]


def load(path, device="cuda"):
    """Returns score(texts) -> list of floats (texts made by fmt). path "http://host:port/v1#adapter" scores on a
    vLLM server: logprob(yes) - logprob(no) of the next token, the tokens restricted to yes / no."""
    if path.startswith("http"):
        url, name = path.split("#")
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(__import__("os").environ.get("MAG_BASE", "Qwen/Qwen3.5-4B"))
        yes, no = tok.convert_tokens_to_ids("yes"), tok.convert_tokens_to_ids("no")

        pad = int(os.environ.get("JUDGE_PAD", "0"))   # shared part (up to <Document>) padded to a multiple of the vLLM cache block

        def padded(text):   # token ids: [shared part][token 198 x n][<Document>: ... suffix]
            k = text.index("<Document>: ")
            s = tok(text[:k], add_special_tokens=False)["input_ids"]
            return s + [198] * ((-len(s)) % pad) + tok(text[k:], add_special_tokens=False)["input_ids"]

        def rscore(texts, chunk=64):
            out = []
            texts = [padded(t) for t in texts] if pad else list(texts)
            for c in remote(url, name, texts, allowed=[yes, no]):
                lp = c["logprobs"]["top_logprobs"][0]
                out.append(lp.get("yes", -30.0) - lp.get("no", -30.0))
            return out
        return rscore
    import torch
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(path, padding_side="left")
    model = lm(path).to(device).eval()
    yes, no = tok.convert_tokens_to_ids("yes"), tok.convert_tokens_to_ids("no")

    @torch.inference_mode()
    def score(texts, chunk=32):
        out = []
        for i in range(0, len(texts), chunk):
            b = tok(texts[i:i + chunk], padding=True, truncation=True, max_length=768, return_tensors="pt").to(device)
            logits = model(**b, logits_to_keep=1).logits[:, -1, :].float()   # last position only: full-vocab logits for every token OOM
            out += (logits[:, yes] - logits[:, no]).tolist()
        return out
    return score


def keywords(text):
    import env
    return " ".join(env.tokenize([text])[0])


def make_data(out):
    pass  # mag: _core is on sys.path
    import pathlib, env
    env.ENGLISH = True
    M = pathlib.Path("data/agent_mh_train")
    lib = env.Library(None, M)
    text = {f: p[0] for f, p in lib.files.items()}
    qs = {json.loads(l)["id"]: json.loads(l) for l in open(M / "questions_train.jsonl")}
    dev = {json.loads(l)["id"] for l in open(M / "questions_dev.jsonl")}
    rng = random.Random(0)
    n = pos = 0
    with open(out, "w") as f:
        for line in open(M / "hops.jsonl"):
            r = json.loads(line); hops = r["hops"]
            if r["id"] not in qs or r["id"] in dev or not hops or not all(h["w"] for h in hops):
                continue
            question = qs[r["id"]]["question"]
            def fill(i, known):
                t = hops[i]["q"]
                t = re.sub(r"#(\d)", lambda m: hops[int(m.group(1)) - 1]["a"] if int(m.group(1)) - 1 in known else "", t)
                return t.replace(" >> ", " ").strip()
            for k in range(len(hops)):
                known = set(range(k))
                chain = "\n".join(f"{fill(i, known)} → {hops[i]['a']} [{hops[i]['w']}#0]" for i in known)
                sub = fill(k, known)
                query = rng.choice([sub, keywords(sub), keywords(sub)]) if k or rng.random() < 0.7 else keywords(question)
                with lib.lock:
                    hits, _ = lib.index.retrieve(env.tokenize([query]), k=50, show_progress=False)
                cands = [lib.order[i][0] for i in hits[0].tolist()]
                need = {h["w"] for i, h in enumerate(hops) if i >= k}
                done = {hops[i]["w"] for i in known} - need
                negs = [c for c in cands[:30] if c not in need and c not in done]
                picks = [(w, 1) for w in need] + [(w, 0) for w in rng.sample(negs, min(7, len(negs)))]
                picks += [(w, 0) for w in done if rng.random() < 0.5]
                for w, y in picks:
                    f.write(json.dumps({"text": fmt(question, chain, query, text[w]), "label": y, "id": r["id"]}) + "\n")
                    n += 1; pos += y
    print("pairs", n, "positive", pos)


def make_data2(runs, out, mix=None):
    import pathlib, env
    env.ENGLISH = True
    M = pathlib.Path("data/agent_mh_train")
    lib = env.Library(None, M)
    text = {f: p[0] for f, p in lib.files.items()}
    qs = {json.loads(l)["id"]: json.loads(l) for l in open(M / "questions_new_train.jsonl")}
    cite = re.compile(r"W\d{6}")
    search = re.compile(r"<search(?:\s+k=\d+)?>(.*?)</search>", re.S)
    rel = re.compile(r"<relations>(.*?)</relations>", re.S)
    rng = random.Random(1)
    n = pos = 0
    with open(out, "w") as f:
        for line in open(runs):
            r = json.loads(line); q = qs.get(r["id"].split("#")[0])
            if not q:
                continue
            gold = {e[0] for e in q["evidence"]}; seen = set()
            for m in r["messages"][2:]:
                if m["role"] == "tool":
                    seen |= set(cite.findall(m["content"])); continue
                b = rel.search(m["content"]); chain = b.group(1).strip() if b else ""
                for query in search.findall(m["content"]):
                    with lib.lock:
                        hits, _ = lib.index.retrieve(env.tokenize([query]), k=50, show_progress=False)
                    cands = [lib.order[i][0] for i in hits[0].tolist()]
                    need = gold - seen
                    negs = [c for c in cands[:30] if c not in gold]
                    picks = [(w, 1) for w in need] + [(w, 0) for w in rng.sample(negs, min(7, len(negs)))]
                    picks += [(w, 0) for w in gold & seen if rng.random() < 0.5]
                    for w, y in picks:
                        f.write(json.dumps({"text": fmt(q["question"], chain, query, text[w]), "label": y, "id": q["id"]}) + "\n")
                        n += 1; pos += y
        if mix:
            for line in open(mix):
                f.write(line); n += 1; pos += json.loads(line)["label"]
    print("pairs", n, "positive", pos)


def train(data, run):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    rows = [json.loads(l) for l in open(data)]
    random.Random(0).shuffle(rows)
    tok = AutoTokenizer.from_pretrained(BASE, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(BASE, dtype=torch.bfloat16).cuda()
    model.gradient_checkpointing_enable()
    yes, no = tok.convert_tokens_to_ids("yes"), tok.convert_tokens_to_ids("no")
    bs, accum = 16, 2
    steps = len(rows) // (bs * accum)
    opt = torch.optim.AdamW(model.parameters(), lr=float(os.environ.get("JUDGE_LR", "1e-5")), weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, s / 100) * max(0.0, 1 - s / max(steps, 1)))
    model.train(); seen = 0; total = 0.0
    for step in range(steps * accum):
        batch = rows[step * bs:(step + 1) * bs]
        b = tok([r["text"] for r in batch], padding=True, truncation=True, max_length=768, return_tensors="pt").to("cuda")
        logits = model(**b).logits[:, -1, :].float()
        s = logits[:, yes] - logits[:, no]
        y = torch.tensor([float(r["label"]) for r in batch], device="cuda")
        loss = torch.nn.functional.binary_cross_entropy_with_logits(s, y) / accum
        loss.backward(); total += loss.item()
        if (step + 1) % accum == 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); opt.zero_grad(set_to_none=True); seen += 1
            if seen % 100 == 0:
                print(f"step {seen}/{steps} loss {total / 100:.4f}", flush=True); total = 0.0
    path = f"runs/judge/{run}"
    os.makedirs(path, exist_ok=True)
    model.save_pretrained(path); tok.save_pretrained(path)
    print("saved", path)


if __name__ == "__main__":
    pass  # mag: _core is on sys.path
    if sys.argv[1] == "data":
        make_data(sys.argv[2])
    elif sys.argv[1] == "data2":
        make_data2(*sys.argv[2:5])
    else:
        train(sys.argv[2], sys.argv[3])
