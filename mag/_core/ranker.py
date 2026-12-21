"""Chain-aware final ranker: after the agent stops, rank a wide candidate pool by "is this passage evidence for the
question, given the relation chain the agent wrote". The chain names the bridge entities, so later-hop passages (which
never mention the question's entities) can be ranked; a question-only reranker cannot do that.
Pool per trajectory: cited + seen + BM25 top-K of the question + BM25 top-K2 of every agent search query.
  data   python ranker.py data LIBRARY QUESTIONS OUT.jsonl RUN.jsonl...     pairs (gold in pool = 1, sampled negatives = 0)
  data2  python ranker.py data2 LIBRARY QUESTIONS OUT.jsonl RUN.jsonl... [--emb PATH]   same over the wide pool of eval2
  train  python ranker.py train DATA.jsonl OUT [--base PATH] [--lora R]   pointwise BCE on logit(yes)-logit(no); LoRA is merged
  eval   python ranker.py eval LIBRARY QUESTIONS RUN.jsonl MODEL [--save OUT.jsonl]   R@k of several merges
  eval2  python ranker.py eval2 LIBRARY QUESTIONS MODEL --runs RUN.jsonl... [--emb PATH] [--expand N] [--pre SMALL]
         wide pool (several runs, chain lines, dense, neighbour expansion), chain ensemble, cascade
  data4 / train4 / write4  chain writer: writes the relation chain from the top 20 passages; its output is a run for eval2 (--w0)
  data3 / train3 / eval3   listwise second stage: one pass over the top 20 passages together, letter logits as scores
"""
import argparse, collections, json, os, random, re, sys
pass  # mag: _core is on sys.path
import judge

INSTRUCT = ("Given a multi-hop question and the relation chain a search agent wrote while answering it, judge whether "
            "the document is one of the evidence passages needed to answer the question.")
C = re.compile(r"W\d{6}"); S = re.compile(r"<search(?:\s+k=\d+)?>(.*?)</search>", re.S)
REL = re.compile(r"<relations>(.*?)</relations>", re.S); EV = re.compile(r"<evidence>(.*?)</evidence>", re.S)
K, K2 = 100, 30


COND_INSTRUCT = ("Given a multi-hop question and the evidence passages already chosen for it, judge whether the document "
                 "is another evidence passage still needed to answer the question.")
SAVE_TOP = int(os.environ.get("SAVE_TOP", "30"))   # passages of the pointwise ranking that eval2 --save keeps per question


def fmt(question, chain, doc_id, doc):
    return (f"{judge.PREFIX}<Instruct>: {INSTRUCT}\n<Query>: Question: {question}\nChain:\n{chain or '(none)'}\n"
            f"<Document>: [{doc_id}] {doc[:judge.DOC_CHARS]}{judge.SUFFIX}")


def cond_fmt(question, chosen, doc_id, doc):
    """Pointwise prompt conditioned on the evidence chosen so far (texts) instead of the agent's chain: every candidate of a
    step shares the part before <Document>, so the server's prefix cache holds it."""
    have = "\n".join(f"- {t[:500]}" for t in chosen)
    return (f"{judge.PREFIX}<Instruct>: {COND_INSTRUCT}\n<Query>: Question: {question}\nEvidence already chosen:\n{have}\n"
            f"<Document>: [{doc_id}] {doc[:judge.DOC_CHARS]}{judge.SUFFIX}")


def last_chain(r):
    for m in reversed(r["messages"]):
        if m["role"] == "assistant":
            b = REL.search(m["content"])
            if b:
                return b.group(1).strip()
    return ""


def library(path):
    import pathlib, env
    env.ENGLISH = True
    return env, env.Library(None, pathlib.Path(path))


def pool(env, lib, r, question):
    """-> cited, model order (cited + seen), {file: text} of the whole pool, chain"""
    f = r.get("final") or ""; ev = EV.search(f)
    cited = list(dict.fromkeys(C.findall(ev.group(1)) if ev else []))
    seen = [x for m in r["messages"][2:] if m["role"] == "tool" for x in C.findall(m["content"])]
    model = [x for x in dict.fromkeys(cited + seen) if x in lib.files]
    text = {x: lib.files[x][0] for x in model}
    queries = [s.strip() for m in r["messages"] if m["role"] == "assistant" for s in S.findall(m["content"])]
    for query, k in [(question, K)] + [(s, K2) for s in queries]:
        h, _ = lib.index.retrieve(env.tokenize([query]), k=k, show_progress=False)
        for i in h[0].tolist():
            fi, pi = lib.order[i]; text.setdefault(fi, lib.files[fi][pi])
    return [x for x in cited if x in lib.files], model, text, last_chain(r)


SPAN = re.compile(r"\b(?:[A-Z][\w'’\-\.]*|of|the|de|and)(?:\s+(?:[A-Z][\w'’\-\.]*|of|the|de|and))*")
STOP = {"The", "He", "She", "It", "In", "On", "At", "A", "An", "This", "That", "His", "Her", "They", "After", "Before",
        "During", "As", "By", "For", "From", "With", "When", "While", "Its", "There", "However", "January", "February",
        "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"}


def entities(text, limit):
    """The title and the capitalised spans of a passage: the entities a next hop may be about."""
    title, _, body = text.partition(": ")
    out = [title]
    for m in SPAN.finditer(body[:int(os.environ.get("ENT_CHARS", "800")) or None]):
        s = re.sub(r"^(?:of|the|de|and)\s+|\s+(?:of|the|de|and)$", "", m.group(0).strip(" ."))
        if len(s) >= 3 and s not in STOP and s.lower() != title.lower():
            out.append(s)
    return list(dict.fromkeys(out))[:limit]


def expand_ids(env, lib, text, seeds, ent, k):
    """Entity expansion as evaluate2 does it: BM25 of the entities of each seed passage -> new ids (not in text)."""
    new = {}
    for x in seeds:
        for e in entities(text[x], ent):
            h, _ = lib.index.retrieve(env.tokenize([e]), k=k, show_progress=False)
            for i in h[0].tolist():
                y = lib.order[i][0]
                if y not in text:
                    new[y] = lib.files[y][0]
    return new


def make_data(a):
    """Pointwise pairs. With --ent, the pool also gets the entity expansion of its top passages (the gold and cited ones
    first, as a good first-stage ranking has them); --pre picks the expansion negatives the small ranker scores highest,
    which are the ones the cascade passes to the big ranker."""
    env, lib = library(a.library)
    qs = {json.loads(l)["id"]: json.loads(l) for l in open(a.questions)}
    pre = judge.load(a.pre) if getattr(a, "pre", None) else None
    rng = random.Random(0); n = pos = 0
    with open(a.out, "w") as f:
        for run in a.runs:
            for line in open(run):
                r = json.loads(line); q = qs.get(r["id"].split("#")[0])
                if not q:
                    continue
                gold = {e[0] for e in q["evidence"]}
                cited, model, text, chain = pool(env, lib, r, q["question"])
                hard = [x for x in model if x not in gold]                      # passages the agent saw or cited
                rest = [x for x in text if x not in gold and x not in model]
                picks = []
                if a.ent:
                    seeds = list(dict.fromkeys([e[0] for e in q["evidence"] if e[0] in text] + cited + model))[:10]
                    new = expand_ids(env, lib, text, seeds, a.ent, a.expand_k)
                    text.update(new)
                    neg = [x for x in new if x not in gold]
                    if pre and neg:
                        ps = sorted_scores(pre, [fmt(q["question"], chain, x, text[x]) for x in neg])
                        neg = [x for _, x in sorted(zip(ps, neg), reverse=True)][:2 * a.n_exp]
                    picks += [(x, 0) for x in rng.sample(neg, min(a.n_exp, len(neg)))]
                picks += [(x, 1) for x in gold if x in text]
                picks += [(x, 0) for x in rng.sample(hard, min(a.n_hard, len(hard)))]
                picks += [(x, 0) for x in rng.sample(rest, min(a.n_rest, len(rest)))]
                for x, y in picks:
                    f.write(json.dumps({"text": fmt(q["question"], chain, x, text[x]), "label": y, "id": q["id"]}) + "\n")
                    n += 1; pos += y
    print("pairs", n, "positive", pos)


def make_data2(a):
    """Pairs over the wide pool of evaluate2 (pool + BM25 of the chain lines + dense hits when --emb): negatives from the
    passages the agent saw, the dense-only hits and the rest. Run ids may carry a #sample suffix."""
    env, lib = library(a.library)
    qs = {json.loads(l)["id"]: json.loads(l) for l in open(a.questions)}
    dense = embedder(a.emb, lib, cache=f"{a.library}/dense_train.pt") if a.emb else None
    first = {x: lib.files[x][0] for x in lib.files}
    rng = random.Random(0); n = pos = 0
    with open(a.out, "w") as f:
        for run in a.runs:
            for line in open(run):
                r = json.loads(line); q = qs.get(r["id"].split("#")[0])
                if not q:
                    continue
                gold = {e[0] for e in q["evidence"]}
                cited, model, text, chain = pool(env, lib, r, q["question"])
                base = set(text)
                lines = chain_lines(chain)
                for l in lines:
                    h, _ = lib.index.retrieve(env.tokenize([l]), k=K2, show_progress=False)
                    for i in h[0].tolist():
                        text.setdefault(lib.order[i][0], first[lib.order[i][0]])
                for x in model if a.titles else ():
                    h, _ = lib.index.retrieve(env.tokenize([first[x].split(": ")[0]]), k=a.titles, show_progress=False)
                    for i in h[0].tolist():
                        text.setdefault(lib.order[i][0], first[lib.order[i][0]])
                if dense:
                    queries = [s.strip() for m in r["messages"] if m["role"] == "assistant" for s in S.findall(m["content"])]
                    for row in dense([q["question"]] + list(dict.fromkeys(queries)) + lines, 30):
                        for x in row:
                            text.setdefault(x, first[x])
                hard = [x for x in model if x not in gold]
                wide = [x for x in text if x not in gold and x not in base]
                rest = [x for x in base if x not in gold and x not in model]
                picks = [(x, 1) for x in gold if x in text]
                for group, k in ((hard, 8), (wide, 5), (rest, 5)):
                    picks += [(x, 0) for x in rng.sample(group, min(k, len(group)))]
                for x, y in picks:
                    f.write(json.dumps({"text": fmt(q["question"], chain, x, text[x]), "label": y, "id": q["id"]}) + "\n")
                    n += 1; pos += y
    print("pairs", n, "positive", pos)


def train(a):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    rows = [json.loads(l) for l in open(a.data)]
    random.Random(0).shuffle(rows)
    tok = AutoTokenizer.from_pretrained(a.base, padding_side="left")
    model = judge.lm(a.base).cuda()
    model.gradient_checkpointing_enable()
    if a.lora:
        from peft import LoraConfig, get_peft_model
        model.enable_input_require_grads()
        model = get_peft_model(model, LoraConfig(r=a.lora, lora_alpha=2 * a.lora, lora_dropout=0.0, task_type="CAUSAL_LM",
                                                 target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
    yes, no = tok.convert_tokens_to_ids("yes"), tok.convert_tokens_to_ids("no")
    bs, accum = a.bs, a.accum
    steps = len(rows) // (bs * accum)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=a.lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, s / 50) * max(0.0, 1 - s / max(steps, 1)))
    model.train(); done = 0; total = 0.0
    for step in range(steps * accum):
        batch = rows[step * bs:(step + 1) * bs]
        b = tok([r["text"] for r in batch], padding=True, truncation=True, max_length=int(os.environ.get("POINT_MAXLEN", "1024")), return_tensors="pt").to("cuda")
        logits = model(**b, logits_to_keep=1).logits[:, -1, :].float()
        s = logits[:, yes] - logits[:, no]
        y = torch.tensor([float(r["label"]) for r in batch], device="cuda")
        loss = torch.nn.functional.binary_cross_entropy_with_logits(s, y) / accum
        loss.backward(); total += loss.item()
        if (step + 1) % accum == 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); opt.zero_grad(set_to_none=True); done += 1
            if done % 50 == 0:
                print(f"step {done}/{steps} loss {total / 50:.4f}", flush=True); total = 0.0
    if a.lora:
        model = model.merge_and_unload()
    os.makedirs(a.out, exist_ok=True)
    model.save_pretrained(a.out); tok.save_pretrained(a.out)
    print("saved", a.out)


def rrf(*rs, k=10):
    s = collections.Counter()
    for r in rs:
        for i, x in enumerate(r):
            s[x] += 1 / (k + i + 1)
    return [x for x, _ in s.most_common()]


def evaluate(a):
    env, lib = library(a.library)
    qs = {json.loads(l)["id"]: json.loads(l) for l in open(a.questions)}
    score = judge.load(a.model)
    tot = collections.defaultdict(float); n = 0; rows = []
    for line in open(a.run):
        if a.limit and n >= a.limit:
            break
        r = json.loads(line); q = qs[r["id"]]; gold = {e[0] for e in q["evidence"]}
        cited, model, text, chain = pool(env, lib, r, q["question"])
        ids = list(text); sc = dict(zip(ids, score([fmt(q["question"], chain, x, text[x]) for x in ids])))
        rank = sorted(ids, key=lambda x: -sc[x])
        v = {"model": model, "ranker": rank, "cited2+ranker": cited[:2] + rank, "cited+ranker": cited + rank,
             "rrf(model,ranker)": rrf(model, rank), "rrf(cited,ranker)": rrf(cited, rank)}
        for name, rk in v.items():
            rk = list(dict.fromkeys(rk))
            for k in (1, 2, 5, 10):
                tot[(name, k)] += len(gold & set(rk[:k])) / len(gold)
        tot["cover"] += len(gold & set(ids)) / len(gold); n += 1
        if a.save:
            best = list(dict.fromkeys(v[a.variant]))[:10]
            ev = "<evidence>" + "；".join(f"{x}#0" for x in best) + "</evidence>"
            final = r.get("final") or ""
            final = EV.sub(ev, final) if EV.search(final) else final + ev
            rows.append(json.dumps({**r, "final": final}, ensure_ascii=False) + "\n")
    print(f"{a.run} model={a.model} n={n} cover={100 * tot['cover'] / n:.2f}")
    for name in dict.fromkeys(k[0] for k in tot if isinstance(k, tuple)):
        print(f"  {name:20s} " + " ".join(f"R@{k}={100 * tot[(name, k)] / n:.2f}" for k in (1, 2, 5, 10)))
    if a.save:
        open(a.save, "w").writelines(rows)


TAG = re.compile(r"\[W\d{6}#\d+\]")


def chain_lines(chain):
    """search queries out of a relation chain: every line without its passage tags"""
    out = []
    for line in chain.splitlines():
        line = TAG.sub("", line).strip().lstrip("?").strip().replace("→", " ")
        if len(line) > 8:
            out.append(line)
    return out


def sorted_scores(score, texts):
    """score() pads every batch to its longest text: feed it by length"""
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    out = score([texts[i] for i in order], chunk=int(os.environ.get("RANK_CHUNK", "32")))
    res = [0.0] * len(texts)
    for i, v in zip(order, out):
        res[i] = v
    return res


def embedder(path, lib, cache=None):
    """dense(queries, k) -> files per query, over every paragraph of the library (Qwen3-Embedding, last token)"""
    import torch
    from transformers import AutoModel, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(path, padding_side="left")
    model = AutoModel.from_pretrained(path, dtype=torch.bfloat16).cuda().eval()

    @torch.inference_mode()
    def embed(texts, bs=64):
        out = []
        for i in range(0, len(texts), bs):
            b = tok(texts[i:i + bs], padding=True, truncation=True, max_length=512, return_tensors="pt").to("cuda")
            out.append(torch.nn.functional.normalize(model(**b).last_hidden_state[:, -1].float(), dim=-1))
        return torch.cat(out)
    docs = [f for f, _ in lib.order]
    if cache and os.path.exists(cache):
        D = torch.load(cache).cuda().float()
    else:
        D = embed([lib.files[f][i] for f, i in lib.order])
        if cache:
            torch.save(D.half().cpu(), cache)
    ins = "Instruct: Given a question or a search query, retrieve passages that contain the fact it asks for\nQuery: "

    def dense(queries, k, raw=False, idx=False):
        s = embed([q if raw else ins + q for q in queries]) @ D.T
        rows = s.topk(k, dim=-1).indices.tolist()
        return rows if idx else [[docs[j] for j in row] for row in rows]
    return dense


def evaluate2(a):
    """Wide pool + ensemble: the union of several agent runs of the same questions (their pools and chains), BM25 of
    the chain lines, dense retrieval, then --expand rounds that add the neighbours (BM25 of the title, dense of the
    text) of the current top passages. A passage's score is the mean / max over the chains."""
    global K, K2
    K, K2 = a.kq, a.ks   # BM25 depth of the question / of each agent query in the pool
    env, lib = library(a.library)
    qs = {json.loads(l)["id"]: json.loads(l) for l in open(a.questions)}
    runs = [{json.loads(l)["id"]: json.loads(l) for l in open(p)} for p in a.runs]
    dense = embedder(a.emb, lib) if a.emb else None
    score = judge.load(a.model)
    pre = judge.load(a.pre) if a.pre else None
    first = {x: lib.files[x][0] for x in lib.files}

    def bm25(query, k):
        h, _ = lib.index.retrieve(env.tokenize([query]), k=k, show_progress=False)
        return [lib.order[i][0] for i in h[0].tolist()]
    import threading, math
    FK, BK = int(os.environ.get("EXPAND_F", "0")), int(os.environ.get("EXPAND_BAG", "0")); CTX = int(os.environ.get("EXPAND_CTX", "0"))
    df = getattr(lib, "_df", None)   # document frequency of the library: fixed per library, counted once
    if df is None:
        df = collections.Counter()
        if BK:
            for t in first.values():
                df.update(set(re.findall(r"[a-z0-9]+", t.lower())))
            lib._df = df
    block = threading.Lock(); _bm25 = bm25
    def bm25(query, k):   # questions run in parallel (RANK_THREADS): the index is not thread-safe
        with block:
            return _bm25(query, k)

    def work(i):
        tot = collections.defaultdict(float); rows = []
        q = qs[i]; gold = {e[0] for e in q["evidence"]}; question = q["question"]
        text = {}; chains = []; cited0 = model0 = None; queries = []; seen_all = []
        for run in runs:
            if i not in run:
                continue
            cited, model, t, chain = pool(env, lib, run[i], question)
            if cited0 is None:
                cited0, model0 = cited, model
            text.update(t); seen_all += model
            if chain and chain not in chains:
                chains.append(chain)
            queries += [s.strip() for m in run[i]["messages"] if m["role"] == "assistant" for s in S.findall(m["content"])]
        lines = list(dict.fromkeys(l for c in chains for l in chain_lines(c)))
        for l in lines:
            for x in bm25(l, a.kl):
                text.setdefault(x, first[x])
        for x in dict.fromkeys(seen_all) if a.titles else ():   # neighbours of every passage an agent saw: BM25 of its title
            for y in bm25(first[x].split(": ")[0], a.titles):
                text.setdefault(y, first[y])
        if dense:
            for row in dense([question] + list(dict.fromkeys(queries)) + lines, a.dense_k):
                for x in row:
                    text.setdefault(x, first[x])
        chains = chains or [""]
        nc = a.nochain > 0 and "" not in chains   # one more score that reads the question alone, so a wrong chain cannot decide alone
        if nc:
            chains = chains + [""]
        sc = {}

        def add(ids, keep=a.keep):
            ids = [x for x in ids if x not in sc]
            if pre and len(ids) > keep:   # cascade: the small ranker keeps the best keep
                ps = sorted_scores(pre, [fmt(question, chains[0], x, text[x]) for x in ids])
                cut = sorted(zip(ps, ids), reverse=True)
                for _, x in cut[keep:]:
                    sc[x] = [-99.0] * len(chains)
                ids = [x for _, x in cut[:keep]]
            nch = 1 if a.rescore else len(chains)   # --rescore: the pool only under the first chain
            out = sorted_scores(score, [fmt(question, c, x, text[x]) for c in chains[:nch] for x in ids])
            for j, x in enumerate(ids):
                sc[x] = [out[k * len(ids) + j] for k in range(nch)]
        add(list(text))
        tot["cover0"] += len(gold & set(text)) / len(gold); tot["pool0"] += len(text)
        wts = [a.w0] + [1.0] * (len(chains) - 1)
        if nc:
            wts[-1] = a.nochain
        mean = lambda x: sum(w * v for w, v in zip(wts, sc[x])) / sum(wts[:len(sc[x])])
        c0 = chains[0]   # --expand-more: hard questions (a long chain, or an open "?" hop) get more expansion rounds
        hard = len(chain_lines(c0)) >= a.more_lines or any(l.strip().startswith("?") for l in c0.splitlines())
        tot["hard"] += hard
        for _ in range(a.expand + (a.expand_more if hard else 0)):
            top = sorted(sc, key=lambda x: -mean(x))[:a.expand_top]
            new = {}; src = {}
            for x in top:
                for e in (entities(text[x], a.ent) if a.ent else [text[x].split(": ")[0]]):
                    for y in bm25(e, a.expand_k):
                        if y not in text:
                            new[y] = first[y]
            if dense:
                for row in dense([text[x][:1500] for x in top], 20, raw=True):
                    for y in row:
                        if y not in text:
                            new[y] = first[y]
            if FK:   # bridge queries: all entities of one top passage as a single query (passages that tie its entities together)
                for x in top[:5]:
                    for y in bm25(" ".join(entities(text[x], 8)), FK):
                        if y not in text:
                            new[y] = first[y]; src.setdefault(y, x)
            if BK:   # term bag: rare terms shared by at least two of the top passages, as one query
                w = collections.Counter()
                for x in top:
                    w.update(set(re.findall(r"[a-z0-9]+", text[x].lower())))
                terms = sorted((t for t in w if w[t] >= 2 and df[t] < len(first) * 0.05 and len(t) > 2), key=lambda t: -w[t] * math.log(1 + len(first) / (1 + df[t])))[:20]
                for y in (bm25(" ".join(terms), BK) if terms else []):
                    if y not in text:
                        new[y] = first[y]
            src = {y: x for y, x in src.items() if y in new}
            text.update(new); add(list(new), a.expand_keep or a.keep)
            if CTX and src:   # a bridge passage is also read with its source passage named as an open hop; the better score counts
                ys = list(src); hs = sorted_scores(score, [fmt(question, (chains[0] + "\n" if chains[0] else "") + "? " + text[src[y]].split(": ")[0] + f" [{src[y]}#0]", y, text[y]) for y in ys])
                for y, h in zip(ys, hs):
                    sc[y] = [max(v, h) for v in sc[y]]
        tot["cover"] += len(gold & set(text)) / len(gold); tot["pool"] += len(text)
        if a.rescore and len(chains) > 1:   # the top under the first chain, scored again under the other chains
            top = sorted(sc, key=lambda x: -sc[x][0])[:a.rescore]
            out = sorted_scores(score, [fmt(question, c, x, text[x]) for c in chains[1:] for x in top])
            for j, x in enumerate(top):
                sc[x] = sc[x][:1] + [out[k * len(top) + j] for k in range(len(chains) - 1)]
            fused = (lambda x: max(sc[x])) if a.fuse == "max" else mean
            rest = [x for x in sorted(sc, key=lambda x: -sc[x][0]) if x not in set(top)]
            by_mean = sorted(top, key=lambda x: -fused(x)) + rest; by_max = by_mean
            tot["rescored"] += len(top)
        else:
            by_mean = sorted(sc, key=lambda x: -mean(x)); by_max = sorted(sc, key=lambda x: -max(sc[x]))
        v = {"model": model0, "ranker(mean)": by_mean, "ranker(max)": by_max, "cited2+ranker(mean)": cited0[:2] + by_mean,
             "cited1+ranker(mean)": cited0[:1] + by_mean}
        for name, rk in v.items():
            rk = list(dict.fromkeys(rk))
            for k in (1, 2, 5, 10):
                tot[(name, k)] += len(gold & set(rk[:k])) / len(gold)
            tot[(name, "all10")] += gold <= set(rk[:10])
        if a.save:
            rows.append(json.dumps({"id": i, "ranked": by_mean[:SAVE_TOP], "scores": [round(max(sc[x]) if a.rescore else mean(x), 3) for x in by_mean[:SAVE_TOP]], "cited": cited0,
                                    **({"all": {x: [round(v, 3) for v in sc[x]] for x in sc}, "nochain": nc} if a.save_all else {})}) + "\n")
        return tot, rows
    from concurrent.futures import ThreadPoolExecutor
    todo = list(runs[0])[:a.limit or None]; n = len(todo); tot = collections.defaultdict(float); rows = []
    with ThreadPoolExecutor(int(os.environ.get("RANK_THREADS", "1"))) as ex:
        for t, rw in ex.map(work, todo):
            rows += rw
            for k, v in t.items():
                tot[k] += v
    print(f"{a.runs} model={a.model} emb={bool(a.emb)} titles={a.titles} expand={a.expand} pre={a.pre} keep={a.keep} n={n} cover {100 * tot['cover0'] / n:.2f} -> {100 * tot['cover'] / n:.2f} "
          f"pool {tot['pool0'] / n:.0f} -> {tot['pool'] / n:.0f} hard {tot['hard']:.0f}")
    for name in dict.fromkeys(k[0] for k in tot if isinstance(k, tuple)):
        print(f"  {name:20s} " + " ".join(f"R@{k}={100 * tot[(name, k)] / n:.2f}" for k in (1, 2, 5, 10)) + f" all@10={100 * tot[(name, 'all10')] / n:.1f}")
    if a.save:
        open(a.save, "w").writelines(rows)


# ---- listwise second stage: one forward pass reads the top passages together, so it can follow a bridge the agent missed
LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
LIST_DOC, LIST_N = int(os.environ.get("LIST_DOC", "500")) or None, 20   # characters of each passage the listwise prompts show; 0 = the whole passage


def list_prompt(question, chain, cands):
    """cands: [(id, text)] -> prompt whose next token is the letter of an evidence passage"""
    body = "\n".join(f"[{LETTERS[j]}] {t[:LIST_DOC]}" for j, (_, t) in enumerate(cands))
    return ("<|im_start|>system\nYou pick the evidence passages of a multi-hop question.<|im_end|>\n<|im_start|>user\n"
            f"Question: {question}\nRelation chain a search agent wrote (it may be wrong or incomplete):\n{(chain or '(none)')[:1200]}\n"
            f"Passages:\n{body}\nWhich passage is evidence needed to answer the question? Reply with its letter."
            "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")


def seq_prompt(question, chain, chosen, cands):
    """Next-hop listwise prompt: the evidence already chosen is shown, the letter picks the next evidence passage."""
    if not chosen:
        return list_prompt(question, chain, cands)
    have = "\n".join(f"- {t[:LIST_DOC]}" for _, t in chosen)
    body = "\n".join(f"[{LETTERS[j]}] {t[:LIST_DOC]}" for j, (_, t) in enumerate(cands))
    return ("<|im_start|>system\nYou pick the evidence passages of a multi-hop question.<|im_end|>\n<|im_start|>user\n"
            f"Question: {question}\nRelation chain a search agent wrote (it may be wrong or incomplete):\n{(chain or '(none)')[:1200]}\n"
            f"Evidence already chosen:\n{have}\nPassages:\n{body}\nWhich passage is the next evidence needed to answer the question, "
            "given the evidence already chosen? Reply with its letter.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")


def seq_state(r, rng):
    """A training state from a listwise set: some gold passages already chosen (a hop prefix or any subset, sometimes
    with one wrong pick, as greedy selection makes), the rest of the set as candidates; the targets are the remaining gold."""
    have = list(r["gold"]); cands = list(r["cands"])
    k = 0 if len(have) < 2 or rng.random() < 0.2 else rng.randint(1, len(have) - 1)
    chosen = have[:k] if rng.random() < 0.5 else rng.sample(have, k)
    neg = [x for x, _ in cands if x not in have]
    if chosen and neg and rng.random() < 0.25:
        chosen = chosen + [rng.choice(neg[:6])]
    text = dict(cands)
    return [(x, text[x]) for x in chosen], [c for c in cands if c[0] not in chosen]


def make_data3(a):
    """Listwise sets: per trajectory the gold passages of the pool plus the non-gold passages a pointwise ranker scores
    highest (the confusable ones), LIST_N in all; sometimes one gold is left out, as the first stage does miss some."""
    global K, K2
    K, K2 = 30, 10
    env, lib = library(a.library)
    qs = {json.loads(l)["id"]: json.loads(l) for l in open(a.questions)}
    score = judge.load(a.model)
    rng = random.Random(0); n = 0
    with open(a.out, "w") as f:
        for run in a.runs:
            for line in open(run):
                r = json.loads(line); q = qs.get(r["id"].split("#")[0])
                if not q:
                    continue
                gold = [e[0] for e in q["evidence"]]
                cited, model, text, chain = pool(env, lib, r, q["question"])
                for g in gold:   # the first stage of the ensemble usually has every gold passage: teach with all of them
                    if g in lib.files:
                        text.setdefault(g, lib.files[g][0])
                if a.ent:   # the pool of an entity-expanded first stage: its confusable passages enter the sets
                    seeds = list(dict.fromkeys([g for g in gold if g in text] + cited + model))[:10]
                    text.update(expand_ids(env, lib, text, seeds, a.ent, a.expand_k))
                have = [g for g in gold if g in text]
                if len(have) > 1 and rng.random() < 0.15:
                    have.remove(rng.choice(have))
                if not have:
                    continue
                neg = [x for x in text if x not in gold]
                sc = sorted_scores(score, [fmt(q["question"], chain, x, text[x]) for x in neg])
                top = [x for _, x in sorted(zip(sc, neg), reverse=True)]
                k = LIST_N - len(have)
                hard = top[:k * 2]; picks = rng.sample(hard, min(k, len(hard)))   # half of the 2k most confusable
                cands = have + picks; rng.shuffle(cands)
                f.write(json.dumps({"id": q["id"], "question": q["question"], "chain": chain,
                                    "cands": [[x, text[x]] for x in cands], "gold": have}, ensure_ascii=False) + "\n")
                n += 1
                if n % 500 == 0:
                    print("sets", n, flush=True)
    print("sets", n)


def train3(a):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import LoraConfig, get_peft_model
    rows = [json.loads(l) for l in open(a.data)]
    random.Random(0).shuffle(rows)
    libs = {}
    for d in (a.library or "").split(","):
        if d:
            libs.update({x: v[0] for x, v in library(d)[1].files.items()})
    lib_text = libs.__getitem__
    tok = AutoTokenizer.from_pretrained(a.base, padding_side="left")
    letters = [tok.encode(c, add_special_tokens=False) for c in LETTERS]
    assert all(len(x) == 1 for x in letters); letters = torch.tensor([x[0] for x in letters]).cuda()
    model = judge.lm(a.base).cuda()
    model.gradient_checkpointing_enable(); model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(r=a.lora, lora_alpha=2 * a.lora, lora_dropout=0.0, task_type="CAUSAL_LM",
                                             target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
    accum = a.accum; steps = len(rows) * a.epochs // accum
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=a.lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, s / 30) * max(0.0, 1 - s / max(steps, 1)))
    model.train(); done = 0; total = 0.0
    rng = random.Random(1)
    for step in range(steps * accum):
        r = rows[step % len(rows)]
        if "chosen" in r:   # a dumped on-policy state: ids only
            chosen = [(x, lib_text(x)) for x in r["chosen"]]; cands = [(x, lib_text(x)) for x in r["cands"]]
        elif a.seq:
            chosen, cands = seq_state(r, rng)
        else:
            chosen, cands = [], list(r["cands"])
        rng.shuffle(cands)   # every epoch sees a new order
        b = tok(seq_prompt(r["question"], r["chain"], chosen, cands), truncation=True, max_length=int(os.environ.get("LIST_MAXLEN", "6000")), return_tensors="pt").to("cuda")
        logits = model(**b, logits_to_keep=1).logits[0, -1, :].float()[letters[:len(cands)]]
        gold = [j for j, (x, _) in enumerate(cands) if x in r["gold"] and x not in [c for c, _ in chosen]]
        if gold:
            lp = torch.log_softmax(logits, -1)[gold]
            loss = (-torch.logsumexp(lp, 0) if a.mass else -lp.mean()) / accum   # --mass: the probability of picking any remaining gold
            loss.backward(); total += loss.item()
        if (step + 1) % accum == 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); opt.zero_grad(set_to_none=True); done += 1
            if done % 25 == 0:
                print(f"step {done}/{steps} loss {total / 25:.4f}", flush=True); total = 0.0
    model = model.merge_and_unload()
    os.makedirs(a.out, exist_ok=True)
    model.save_pretrained(a.out); tok.save_pretrained(a.out)
    print("saved", a.out)


def evaluate3(a):
    """Second stage over a saved eval2 ranking (--save): the listwise model rescores its top LIST_N; the rest keeps its order."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    env, lib = library(a.library)
    qs = {json.loads(l)["id"]: json.loads(l) for l in open(a.questions)}
    run = {json.loads(l)["id"]: json.loads(l) for l in open(a.run)}
    tok = AutoTokenizer.from_pretrained(a.model, padding_side="left")
    letters = torch.tensor([tok.encode(c, add_special_tokens=False)[0] for c in LETTERS]).cuda()
    model = judge.lm(a.model).cuda().eval()
    rng = random.Random(0); tot = collections.defaultdict(float); n = 0; rows = []
    for line in open(a.ranked):
        if a.limit and n >= a.limit:
            break
        s = json.loads(line); q = qs[s["id"]]; gold = {e[0] for e in q["evidence"]}
        top = s["ranked"][:a.top]; chain = last_chain(run[s["id"]]) if s["id"] in run else ""
        ls = collections.defaultdict(float)
        for _ in range(a.perms):
            cands = [(x, lib.files[x][0]) for x in top]; rng.shuffle(cands)
            b = tok(list_prompt(q["question"], chain, cands), truncation=True, max_length=6000, return_tensors="pt").to("cuda")
            with torch.inference_mode():
                lg = torch.log_softmax(model(**b, logits_to_keep=1).logits[0, -1, :].float()[letters[:len(cands)]], -1).tolist()
            for (x, _), v in zip(cands, lg):
                ls[x] += v / a.perms
        point = dict(zip(s["ranked"], s["scores"]))
        z = lambda d: {x: (d[x] - sum(d[y] for y in top) / len(top)) / ((sum((d[y] - sum(d[t] for t in top) / len(top)) ** 2 for y in top) / len(top)) ** 0.5 + 1e-6) for x in top}
        zl, zp = z(ls), z(point); rest = s["ranked"][a.top:]
        v = {"point": s["ranked"], "list": sorted(top, key=lambda x: -ls[x]) + rest}
        for w in (0.25, 0.5, 1.0):
            v[f"list+{w}point"] = sorted(top, key=lambda x: -(zl[x] + w * zp[x])) + rest
        for name, rk in v.items():
            for k in (1, 2, 5, 10):
                tot[(name, k)] += len(gold & set(rk[:k])) / len(gold)
            tot[(name, "all10")] += gold <= set(rk[:10])
        n += 1
        if a.save:
            rows.append(json.dumps({"id": s["id"], "ranked": v[a.variant][:30]}) + "\n")
    print(f"{a.ranked} list={a.model} top={a.top} perms={a.perms} n={n}")
    for name in dict.fromkeys(k[0] for k in tot):
        print(f"  {name:16s} " + " ".join(f"R@{k}={100 * tot[(name, k)] / n:.2f}" for k in (1, 2, 5, 10)) + f" all@10={100 * tot[(name, 'all10')] / n:.1f}")
    if a.save:
        open(a.save, "w").writelines(rows)


def evaluate5(a):
    """Greedy next-hop selection over the top of a saved eval2 ranking (--save of eval2, with pointwise scores): each
    step the seq model scores the remaining candidates given the evidence chosen so far, fused with the pointwise z,
    and the best one is chosen; after --steps the rest keeps the last step's fused order."""
    import torch
    from transformers import AutoTokenizer
    env, lib = library(a.library)
    qs = {json.loads(l)["id"]: json.loads(l) for l in open(a.questions)}
    run = {json.loads(l)["id"]: json.loads(l) for l in open(a.run)}
    remote = a.model.startswith("http")   # "http://host:port/v1#adapter": letter logprobs from a vLLM server
    tok = AutoTokenizer.from_pretrained(__import__("os").environ.get("MAG_BASE", "Qwen/Qwen3.5-4B") if remote else a.model, padding_side="left")
    ids = [tok.encode(c, add_special_tokens=False)[0] for c in LETTERS]
    if not remote:
        letters = torch.tensor(ids).cuda()
        model = judge.lm(a.model).cuda().eval()
    over = {json.loads(l)["id"]: json.loads(l)["chain"] for l in open(a.chains)} if a.chains else {}   # --chains: chains that replace the agent's
    cscore = judge.load(a.cond_model) if a.cond else None   # --cond: from the second step the candidates are re-picked by cond_fmt scores
    rng = random.Random(0); tot = collections.defaultdict(float); n = 0; rows = []

    def z(d, keys):
        m = sum(d[x] for x in keys) / len(keys); sd = (sum((d[x] - m) ** 2 for x in keys) / len(keys)) ** 0.5 + 1e-6
        return {x: (d[x] - m) / sd for x in keys}

    def listscores(question, chain, chosen, keys, rng=rng):
        prompts, orders = [], []
        for _ in range(a.perms):
            c = list(keys); rng.shuffle(c); orders.append(c)
            prompts.append(seq_prompt(question, chain, [(x, lib.files[x][0]) for x in chosen], [(x, lib.files[x][0]) for x in c]))
        if remote:
            url, name = a.model.split("#")
            outs = judge.remote(url, name, prompts, logprobs=len(keys), allowed=ids[:len(keys)], threads=1, chunk=len(prompts))
            lg = [[c["logprobs"]["top_logprobs"][0].get(L, -30.0) for L in LETTERS[:len(keys)]] for c in outs]
        else:
            b = tok(prompts, padding=True, truncation=True, max_length=7000, return_tensors="pt").to("cuda")
            with torch.inference_mode():
                lg = torch.log_softmax(model(**b, logits_to_keep=1).logits[:, -1, :].float()[:, letters[:len(keys)]], -1).tolist()
        ls = collections.defaultdict(float)
        for c, row in zip(orders, lg):
            for x, v in zip(c, row):
                ls[x] += v / a.perms
        return ls

    def select(s):
        q = qs[s["id"]]
        top = s["ranked"][:a.top]; rest = s["ranked"][a.top:]
        chain = last_chain(run[s["id"]]) if s["id"] in run else ""
        chain = over.get(s["id"], chain)
        if os.environ.get("NO_CHAIN"): chain = ""   # selector reads the question alone
        point = dict(zip(s["ranked"], s["scores"]))
        r = random.Random(s["id"]) if remote else rng   # remote questions run in parallel: one generator each
        chosen, left, v, states = [], list(top), {}, []
        hopped = []; hist = []; runner = []
        parked = []
        gold = [e[0] for e in q["evidence"]]
        for step in range(a.steps):
            if a.dump and any(g in left for g in gold if g not in chosen):   # a state the selector really visits
                states.append({"id": s["id"], "question": q["question"], "chain": chain, "chosen": list(chosen), "cands": list(left), "gold": gold})
            if a.cond and step:   # re-pick the selector's candidates among the first --cond passages, given the evidence chosen so far
                seen = left + parked + rest; uni, tail = seen[:a.cond], seen[a.cond:]
                cd = dict(zip(uni, cscore([cond_fmt(q["question"], [lib.files[x][0] for x in chosen], x, lib.files[x][0]) for x in uni])))
                zc, zq = z(cd, uni), z(point, uni)
                uni = sorted(uni, key=lambda x: -(zc[x] + a.cond_w * zq[x]))
                left, parked, rest = uni[:a.top], [], uni[a.top:] + tail
            if a.swap and step and rest:   # the selector reads at most 26: the worst of the last fused order make room for the next unseen candidates
                w = min(a.swap, len(rest), len(left) - 1)
                parked = left[len(left) - w:] + parked; left = left[:len(left) - w] + rest[:w]; rest = rest[w:]
            if not left:   # fewer candidates than steps (a tiny library): everything is chosen
                for later in range(step, a.steps):
                    v[f"seq{later + 1}"] = chosen + left + parked + rest
                break
            ls = listscores(q["question"], chain, chosen, left, r)
            zl, zp = z(ls, left), z(point, left)
            fused = {x: zl[x] + a.w * zp[x] for x in left}
            order = sorted(left, key=lambda x: -fused[x])
            hist.append(fused); runner.append(order[1] if len(order) > 1 else None)
            if step == 0:
                v["list+point"] = order + rest   # the one-pass listwise fusion (eval3), as the baseline
            chosen.append(order[0]); left = order[1:]
            if a.hop:   # follow the chosen passage one hop: BM25 of its entities; hits join the candidates (letters cap at 26)
                per = []
                for e in entities(lib.files[order[0]][0], a.hop_ent):
                    h, _ = lib.index.retrieve(env.tokenize([e + " " + q["question"] if a.hop_q else e]), k=a.hop_k, show_progress=False)
                    per.append([lib.order[i][0] for i in h[0].tolist()])
                new = [y for tier in zip(*per) for y in tier] if per else []
                new = [y for y in dict.fromkeys(new) if y not in left and y not in chosen][:min(a.hop, len(LETTERS) - len(left))]
                floor = min(point[x] for x in left)
                for y in new:
                    point.setdefault(y, floor); hopped.append(y)
                left = left + new; rest = [x for x in rest if x not in new]
            v[f"seq{step + 1}"] = chosen + left + parked + rest
        if not a.hop and not a.cond:   # tail variants: a passage that lost an earlier step to the chosen one may support the same hop
            pool = left + parked; g = lambda h, x: h.get(x, -9.0)
            ru = [x for x in dict.fromkeys(runner) if x and x not in chosen]
            v["tail_runner"] = chosen + ru + [x for x in pool if x not in ru] + rest
            v["tail_max"] = chosen + sorted(pool, key=lambda x: -max(g(h, x) for h in hist)) + rest
            v["tail_mean"] = chosen + sorted(pool, key=lambda x: -sum(g(h, x) for h in hist)) + rest
            v["tail_first"] = chosen + sorted(pool, key=lambda x: -g(hist[0], x)) + rest
            v["tail_point"] = chosen + sorted(pool, key=lambda x: -point[x]) + rest
            mix = [y for t in zip(ru, [x for x in left if x not in ru]) for y in t]   # runners-up and the last order, alternating
            v["tail_mix"] = chosen + mix + [x for x in pool if x not in mix] + rest
        v["point"] = s["ranked"]; v["_hop"] = (len(hopped), len(set(hopped) & set(gold) - set(top)))
        return v, states
    saved = [json.loads(l) for l in open(a.ranked)][:a.limit or None]
    if remote:
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(int(os.environ.get("LIST_THREADS", "64"))) as ex:
            results = list(ex.map(select, saved))
    else:
        results = map(select, saved)
    dump = open(a.dump, "w") if a.dump else None
    hop = [0, 0]
    for s, (v, states) in zip(saved, results):
        for st in states:
            dump.write(json.dumps(st, ensure_ascii=False) + "\n")
        gold = {e[0] for e in qs[s["id"]]["evidence"]}
        ha, hg = v.pop("_hop"); hop[0] += ha; hop[1] += hg
        for name, rk in v.items():
            for k in (1, 2, 5, 10):
                tot[(name, k)] += len(gold & set(rk[:k])) / len(gold)
            tot[(name, "all10")] += gold <= set(rk[:10])
        n += 1
        if a.save:
            rows.append(json.dumps({"id": s["id"], "ranked": v[os.environ.get("TAIL") or f"seq{a.steps}"][:30]}) + "\n")
        if n % 200 == 0:
            print("questions", n, flush=True)
    print(f"{a.ranked} seq={a.model} top={a.top} perms={a.perms} steps={a.steps} w={a.w} n={n}")
    print(f"  hop: added {hop[0] / n:.1f}/q, gold from outside the top {hop[1] / n:.3f}/q")
    for name in dict.fromkeys(k[0] for k in tot):
        print(f"  {name:16s} " + " ".join(f"R@{k}={100 * tot[(name, k)] / n:.2f}" for k in (1, 2, 5, 10)) + f" all@10={100 * tot[(name, 'all10')] / n:.1f}")
    if a.save:
        open(a.save, "w").writelines(rows)


# ---- chain writer: reads the top passages and writes the relation chain itself, so the chain no longer depends on
# the path the agent happened to take; the ranker then scores the pool under this chain
W_DOC = 700


def write_prompt(question, cands):
    body = "\n".join(f"[{x}] {t[:W_DOC]}" for x, t in cands)
    return ("<|im_start|>system\nYou read candidate passages and write the relation chain that answers a multi-hop question, "
            "citing the evidence passage of every hop.<|im_end|>\n<|im_start|>user\n"
            f"Question: {question}\nPassages:\n{body}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")


def make_data4(a):
    """From the listwise sets: keep the trajectories whose chain cites exactly the gold passages (a correct chain) and
    whose set holds every gold passage; the target is that chain plus its evidence line."""
    qs = {json.loads(l)["id"]: json.loads(l) for l in open(a.questions)}
    n = 0
    with open(a.out, "w") as f:
        for line in open(a.sets):
            r = json.loads(line); gold = {e[0] for e in qs[r["id"]]["evidence"]}
            tags = list(dict.fromkeys(C.findall(r["chain"])))
            if set(tags) != gold or not gold <= {x for x, _ in r["cands"]}:
                continue
            target = f"<relations>\n{r['chain']}\n</relations>\n<evidence>" + "；".join(f"{x}#0" for x in tags) + "</evidence><|im_end|>"
            f.write(json.dumps({"question": r["question"], "cands": r["cands"], "target": target}, ensure_ascii=False) + "\n"); n += 1
    print("samples", n)


def train4(a):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import LoraConfig, get_peft_model
    rows = [json.loads(l) for l in open(a.data)]
    tok = AutoTokenizer.from_pretrained(a.base, padding_side="left")
    model = judge.lm(a.base).cuda()
    model.gradient_checkpointing_enable(); model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(r=a.lora, lora_alpha=2 * a.lora, lora_dropout=0.0, task_type="CAUSAL_LM",
                                             target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
    accum = a.accum; steps = len(rows) * a.epochs // accum
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=a.lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, s / 30) * max(0.0, 1 - s / max(steps, 1)))
    model.train(); done = 0; total = 0.0; rng = random.Random(1); order = []
    for _ in range(a.epochs):
        e = list(range(len(rows))); rng.shuffle(e); order += e
    for step in range(steps * accum):
        r = rows[order[step]]; cands = list(r["cands"]); rng.shuffle(cands)
        x = tok(write_prompt(r["question"], cands), truncation=True, max_length=7000)["input_ids"]
        y = tok(r["target"], add_special_tokens=False)["input_ids"]
        ids = torch.tensor([x + y]).cuda()   # logits only where the target is predicted: the vocabulary is large
        logits = model(input_ids=ids, logits_to_keep=len(y) + 1).logits[0, :-1].float()
        loss = torch.nn.functional.cross_entropy(logits, torch.tensor(y).cuda()) / accum
        loss.backward(); total += loss.item()
        if (step + 1) % accum == 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); opt.zero_grad(set_to_none=True); done += 1
            if done % 25 == 0:
                print(f"step {done}/{steps} loss {total / 25:.4f}", flush=True); total = 0.0
    model = model.merge_and_unload()
    os.makedirs(a.out, exist_ok=True)
    model.save_pretrained(a.out); tok.save_pretrained(a.out)
    print("saved", a.out)


def write4(a):
    """The writer over a saved eval2 ranking: its chain and evidence for every question, as a run file eval2 can read."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    env, lib = library(a.library)
    qs = {json.loads(l)["id"]: json.loads(l) for l in open(a.questions)}
    tok = AutoTokenizer.from_pretrained(a.model, padding_side="left")
    model = judge.lm(a.model).cuda().eval()
    rng = random.Random(0); items = []
    for line in open(a.ranked):
        s = json.loads(line); cands = [(x, lib.files[x][0]) for x in s["ranked"][:a.top]]; rng.shuffle(cands)
        items.append((s["id"], write_prompt(qs[s["id"]]["question"], cands)))
    if a.limit:
        items = items[:a.limit]
    order = sorted(range(len(items)), key=lambda i: len(items[i][1])); out = {}
    for i in range(0, len(order), a.bs):
        idx = order[i:i + a.bs]
        b = tok([items[j][1] for j in idx], padding=True, truncation=True, max_length=7000, return_tensors="pt").to("cuda")
        with torch.inference_mode():
            g = model.generate(**b, max_new_tokens=400, do_sample=False, pad_token_id=tok.pad_token_id)
        for j, row in zip(idx, g[:, b["input_ids"].shape[1]:]):
            out[j] = tok.decode(row, skip_special_tokens=True)
        if i % (a.bs * 10) == 0:
            print("written", len(out), flush=True)
    with open(a.out, "w") as f:
        for j, (qid, _) in enumerate(items):
            f.write(json.dumps({"id": qid, "messages": [{"role": "assistant", "content": out[j]}], "final": out[j]}, ensure_ascii=False) + "\n")
    print("saved", a.out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(); sub = p.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("data"); d.add_argument("library"); d.add_argument("questions"); d.add_argument("out"); d.add_argument("runs", nargs="+")
    d.add_argument("--ent", type=int, default=0); d.add_argument("--expand-k", type=int, default=10); d.add_argument("--pre")
    d.add_argument("--n-exp", type=int, default=6); d.add_argument("--n-hard", type=int, default=8); d.add_argument("--n-rest", type=int, default=8)
    d2 = sub.add_parser("data2"); d2.add_argument("library"); d2.add_argument("questions"); d2.add_argument("out"); d2.add_argument("runs", nargs="+")
    d2.add_argument("--emb"); d2.add_argument("--titles", type=int, default=0)
    t = sub.add_parser("train"); t.add_argument("data"); t.add_argument("out")
    t.add_argument("--base", default="Qwen/Qwen3-Reranker-0.6B"); t.add_argument("--lora", type=int, default=0)
    t.add_argument("--lr", type=float, default=1e-5); t.add_argument("--bs", type=int, default=16); t.add_argument("--accum", type=int, default=2)
    e = sub.add_parser("eval"); e.add_argument("library"); e.add_argument("questions"); e.add_argument("run"); e.add_argument("model")
    e.add_argument("--save"); e.add_argument("--variant", default="ranker"); e.add_argument("--limit", type=int, default=0)
    e2 = sub.add_parser("eval2"); e2.add_argument("library"); e2.add_argument("questions"); e2.add_argument("model")
    e2.add_argument("--runs", nargs="+", required=True); e2.add_argument("--emb"); e2.add_argument("--dense-k", type=int, default=30)
    e2.add_argument("--titles", type=int, default=0, help="BM25 hits of the title of every seen passage added to the pool")
    e2.add_argument("--expand", type=int, default=0); e2.add_argument("--expand-top", type=int, default=5)
    e2.add_argument("--ent", type=int, default=0, help="expansion queries: N entities of each top passage instead of its title")
    e2.add_argument("--expand-k", type=int, default=20); e2.add_argument("--expand-keep", type=int, default=0)
    e2.add_argument("--pre"); e2.add_argument("--keep", type=int, default=60)
    e2.add_argument("--kq", type=int, default=K); e2.add_argument("--ks", type=int, default=K2); e2.add_argument("--kl", type=int, default=K2)
    e2.add_argument("--save"); e2.add_argument("--limit", type=int, default=0)
    e2.add_argument("--w0", type=float, default=1.0, help="weight of the first run's chain in the mean")
    e2.add_argument("--nochain", type=float, default=0.0, help="weight of a score without any chain (question and passage only) in the mean")
    e2.add_argument("--expand-more", type=int, default=0, help="extra expansion rounds for hard questions")
    e2.add_argument("--more-lines", type=int, default=3, help="a chain with this many lines (or an open ? line) is hard")
    e2.add_argument("--rescore", type=int, default=0, help="score the pool under the first chain only, then its top N under every chain")
    e2.add_argument("--fuse", default="max", help="mean / max over the chains of the --rescore top")
    e2.add_argument("--save-all", action="store_true", help="--save keeps the score of every pool passage under every chain")
    d3 = sub.add_parser("data3"); d3.add_argument("library"); d3.add_argument("questions"); d3.add_argument("out"); d3.add_argument("model"); d3.add_argument("runs", nargs="+")
    d3.add_argument("--ent", type=int, default=0); d3.add_argument("--expand-k", type=int, default=10)
    t3 = sub.add_parser("train3"); t3.add_argument("data"); t3.add_argument("out"); t3.add_argument("--base", required=True)
    t3.add_argument("--lora", type=int, default=32); t3.add_argument("--lr", type=float, default=1e-4); t3.add_argument("--accum", type=int, default=8); t3.add_argument("--epochs", type=int, default=1)
    t3.add_argument("--seq", action="store_true", help="next-hop states: some gold already chosen")
    t3.add_argument("--library", help="passage texts for dumped states (eval5 --dump)"); t3.add_argument("--mass", action="store_true")
    e3 = sub.add_parser("eval3"); e3.add_argument("library"); e3.add_argument("questions"); e3.add_argument("ranked"); e3.add_argument("run"); e3.add_argument("model")
    e3.add_argument("--top", type=int, default=LIST_N); e3.add_argument("--perms", type=int, default=2)
    e3.add_argument("--save"); e3.add_argument("--variant", default="list+0.5point"); e3.add_argument("--limit", type=int, default=0)
    e5 = sub.add_parser("eval5"); e5.add_argument("library"); e5.add_argument("questions"); e5.add_argument("ranked"); e5.add_argument("run"); e5.add_argument("model")
    e5.add_argument("--top", type=int, default=LIST_N); e5.add_argument("--perms", type=int, default=2); e5.add_argument("--steps", type=int, default=4); e5.add_argument("--chains")
    e5.add_argument("--hop", type=int, default=0, help="per step, add up to N passages found by BM25 of the chosen passage's entities")
    e5.add_argument("--cond", type=int, default=0, help="from the second step, re-pick the --top candidates among the first N by cond_fmt scores (evidence chosen so far as the condition)")
    e5.add_argument("--cond-model", help="URL#adapter of the conditioned pointwise scorer"); e5.add_argument("--cond-w", type=float, default=0.5)
    e5.add_argument("--swap", type=int, default=0, help="from the second step, the worst N of the last order swap with the next N candidates beyond --top")
    e5.add_argument("--hop-ent", type=int, default=6); e5.add_argument("--hop-k", type=int, default=3); e5.add_argument("--hop-q", action="store_true")
    e5.add_argument("--w", type=float, default=1.0); e5.add_argument("--save"); e5.add_argument("--dump", help="write every visited selection state (for train3 --states)"); e5.add_argument("--limit", type=int, default=0)
    d4 = sub.add_parser("data4"); d4.add_argument("sets"); d4.add_argument("questions"); d4.add_argument("out")
    t4 = sub.add_parser("train4"); t4.add_argument("data"); t4.add_argument("out"); t4.add_argument("--base", required=True); t4.add_argument("--epochs", type=int, default=2)
    t4.add_argument("--lora", type=int, default=32); t4.add_argument("--lr", type=float, default=1e-4); t4.add_argument("--accum", type=int, default=8)
    w4 = sub.add_parser("write4"); w4.add_argument("library"); w4.add_argument("questions"); w4.add_argument("ranked"); w4.add_argument("model"); w4.add_argument("out")
    w4.add_argument("--top", type=int, default=LIST_N); w4.add_argument("--bs", type=int, default=4); w4.add_argument("--limit", type=int, default=0)
    a = p.parse_args()
    {"data4": make_data4, "train4": train4, "write4": write4, "data": make_data, "data2": make_data2, "train": train, "eval": evaluate, "eval2": evaluate2,
     "data3": make_data3, "train3": train3, "eval3": evaluate3, "eval5": evaluate5}[a.cmd](a)
