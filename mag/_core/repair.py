"""Check-and-repair after evidence selection: the model reads the question and the selected top passages, decides
whether the chain of facts is complete, and if not writes search queries for the missing hop (BM25).
  probe  python repair.py probe LIBRARY QUESTIONS RANKED.jsonl URL [--think] [--top 5] [--k 5]
         diagnostic only: how often do the written queries bring back a gold passage missing from the top?
"""
import argparse, collections, json, os, re, urllib.request
from concurrent.futures import ThreadPoolExecutor
import ranker

PROMPT = ("Question: {q}\n\nEvidence selected so far:\n{ev}\n\n"
          "Work out the chain of facts needed to answer the question, hop by hop, and which hops the passages above "
          "already state. If every hop is stated, reply with the single line\nCOMPLETE\n"
          "Otherwise write one to three search queries that would find a passage stating a missing hop. Put the "
          "specific entity names already found in the queries (not descriptions of them). One per line, as\n"
          "SEARCH: <query>")


MODEL = __import__("os").environ.get("MAG_BASE", "Qwen/Qwen3.5-4B")


def prompt_of(question, ev, chain=None):
    """chain (the search agent's relation chain) is shown when given: it tells where the search skipped or guessed a hop."""
    p = PROMPT.format(q=question, ev=ev)
    if chain is not None:
        p = p.replace("\n\nWork out", f"\n\nChain written by the search (may skip or guess hops):\n{chain or '(none)'}\n\nWork out", 1)
    return p


def chat(url, prompt, think, max_tokens):
    body = {"model": MODEL, "messages": [{"role": "user", "content": prompt}], "temperature": 0.0,
            "max_tokens": max_tokens, "chat_template_kwargs": {"enable_thinking": think}}
    req = urllib.request.Request(url + "/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    m = json.loads(urllib.request.urlopen(req, timeout=1800).read())["choices"][0]["message"]
    return m.get("content") or ""


def probe(a):
    env, lib = ranker.library(a.library)
    qs = {json.loads(l)["id"]: json.loads(l) for l in open(a.questions)}
    rows = [json.loads(l) for l in open(a.ranked)][:a.limit or None]
    run = {json.loads(l)["id"]: json.loads(l) for l in open(a.run)} if a.run else {}

    def one(s):
        q = qs[s["id"]]
        ev = "\n\n".join(f"[{i + 1}] {lib.files[x][0][:a.chars]}" for i, x in enumerate(s["ranked"][:a.top]))
        try:
            chain = (ranker.last_chain(run[s["id"]]) if s["id"] in run else "") if a.run else None
            out = chat(a.url, prompt_of(q["question"], ev, chain), a.think, 2500 if a.think else 400)
        except Exception as e:
            out = f"ERROR {e}"
        queries = [x.strip() for x in re.findall(r"SEARCH:\s*(.+)", out)][:3]
        hits = []
        for query in queries:
            h, _ = lib.index.retrieve(env.tokenize([query]), k=a.k, show_progress=False)
            hits += [lib.order[i][0] for i in h[0].tolist()]
        return out, queries, list(dict.fromkeys(hits))
    with ThreadPoolExecutor(int(os.environ.get("FIX_THREADS", "48"))) as ex:
        res = list(ex.map(one, rows))
    t = collections.Counter(); dump = open(a.save, "w") if a.save else None
    for s, (out, queries, hits) in zip(rows, res):
        gold = {e[0] for e in qs[s["id"]]["evidence"]}
        miss = gold - set(s["ranked"][:a.top]); new = [x for x in hits if x not in s["ranked"][:a.top]]
        t["n"] += 1; t["incomplete"] += bool(miss); t["said_search"] += bool(queries); t["error"] += out.startswith("ERROR")
        t["said_search&incomplete"] += bool(queries and miss); t["new_docs"] += len(new)
        t["miss_gold"] += len(miss); t["found_gold"] += len(miss & set(new))
        t["found_gold_beyond30"] += len((miss - set(s["ranked"])) & set(new)); t["miss_gold_beyond30"] += len(miss - set(s["ranked"]))
        t["q_fixed_any"] += bool(miss & set(new)); t["q_fixed_all"] += bool(miss and miss <= set(new))
        t["gold_frac"] += len(gold & set(s["ranked"][:a.top])) / len(gold); t["gold_frac+new"] += len(gold & (set(s["ranked"][:a.top]) | set(new))) / len(gold)
        if dump:
            dump.write(json.dumps({"id": s["id"], "out": out, "queries": queries, "found": [x.strip() for x in re.findall(r"FOUND:\s*(.+)", out)], "new": new, "miss": sorted(miss)}, ensure_ascii=False) + "\n")
    n = t["n"]
    print(f"{a.ranked} think={a.think} top={a.top} k={a.k} n={n} errors={t['error']}")
    print(f"  incomplete {t['incomplete']} said_search {t['said_search']} both {t['said_search&incomplete']}  new docs/q {t['new_docs'] / n:.1f}")
    print(f"  missing gold {t['miss_gold']} -> found {t['found_gold']} ({100 * t['found_gold'] / max(t['miss_gold'], 1):.1f}%)  beyond top30: {t['miss_gold_beyond30']} -> {t['found_gold_beyond30']}")
    print(f"  questions fixed any {t['q_fixed_any']} all {t['q_fixed_all']}   R@{a.top} {100 * t['gold_frac'] / n:.2f} -> union with new {100 * t['gold_frac+new'] / n:.2f}")


def hop_queries(hops, have, with_found=False):
    """Oracle repair queries: for each missing hop whose earlier answers are already in the evidence (have = doc ids),
    its sub-question with the #k references / relation arrows resolved."""
    ans = [h["a"] for h in hops]

    def deps(j):
        q = hops[j]["q"]; d = {int(k) - 1 for k in re.findall(r"#(\d+)", q)}
        return {k for k in d if 0 <= k < j} | {k for k in range(j) if len(ans[k]) > 2 and ans[k] in q}
    out = []; found = []
    res = lambda q: re.sub(r"\s*>>\s*", " ", re.sub(r"#(\d+)", lambda m: ans[int(m.group(1)) - 1] if 0 < int(m.group(1)) <= len(ans) else m.group(0), q)).strip()
    for j, h in enumerate(hops):
        if h["w"] in have:
            found.append(f"{res(h['q'])} → {h['a']}")
        elif all(hops[k]["w"] in have for k in deps(j)):
            out.append((res(h["q"]), h["w"]))
    return (out, found) if with_found else out


def pick_fmt(question, chain, ev, doc_id, doc):
    """Input of the pick model: the pointwise format, with the evidence already selected after the chain, so the model
    judges whether the passage states a hop that evidence lacks."""
    ctx = (chain or "(none)") + "\nEvidence already selected:\n" + "\n".join(f"- {t[:300]}" for t in ev)
    return ranker.fmt(question, ctx, doc_id, doc)


def pick_data(a):
    """Pairs for the pick model from saved writer probes on training questions: each query's BM25 top --k hits that are
    not in the kept top --keep; label = gold. All positives, the --hard best-ranked and --rand random negatives per q."""
    import random
    env, lib = ranker.library(a.library)
    qs = {json.loads(l)["id"]: json.loads(l) for l in open(a.questions)}
    rng = random.Random(0); n = pos = 0; t = collections.Counter(); out = open(a.out, "w")
    for pp, rp, kp in zip(a.probes, a.runs, a.points):
        run = {json.loads(l)["id"]: json.loads(l) for l in open(rp)}
        point = {json.loads(l)["id"]: json.loads(l)["ranked"] for l in open(kp)}
        for l in open(pp):
            f = json.loads(l); q = qs.get(f["id"]); rk = point.get(f["id"])
            if not q or not rk or not f.get("queries"):
                continue
            gold = {e[0] for e in q["evidence"]}; keep = set(rk[:a.keep])
            chain = ranker.last_chain(run[f["id"]]) if f["id"] in run else ""
            chain = (chain + "\n" if chain else "") + "\n".join(f"? {x}" for x in f["queries"])
            hits = []
            for query in f["queries"]:
                h, _ = lib.index.retrieve(env.tokenize([query]), k=a.k, show_progress=False)
                hits.append([lib.order[i][0] for i in h[0].tolist()])
            new = [x for x in dict.fromkeys(x for tier in zip(*hits) for x in tier) if x not in keep]
            posx = [x for x in new if x in gold]; neg = [x for x in new if x not in gold]
            if not posx and rng.random() > a.empty:
                continue
            picks = [(x, 1) for x in posx] + [(x, 0) for x in neg[:a.hard]]
            rest = neg[a.hard:]; picks += [(x, 0) for x in rng.sample(rest, min(a.rand, len(rest)))]
            ev = [lib.files[x][0] for x in rk[:a.ctx]]
            for x, y in picks:
                out.write(json.dumps({"text": pick_fmt(q["question"], chain, ev, x, lib.files[x][0]), "label": y, "id": f["id"]}) + "\n")
                n += 1; pos += y
            t["q"] += 1; t["q_pos"] += bool(posx)
    if a.hops:   # synthetic states: one gold dropped from the kept top, the oracle sub-question as the repair query
        hops = {json.loads(l)["id"]: json.loads(l)["hops"] for l in open(a.hops)}
        rows = []
        for rp, kp in zip(a.runs, a.points):
            run = {json.loads(l)["id"]: json.loads(l) for l in open(rp)}
            rows += [(json.loads(l), run) for l in open(kp)]
        rng.shuffle(rows); m = 0
        for s, run in rows:
            if m >= a.synth:
                break
            q = qs.get(s["id"]); hp = hops.get(s["id"])
            if not q or not hp:
                continue
            gold = {e[0] for e in q["evidence"]}; rk = s["ranked"]
            g = [x for x in rk[:5] if x in gold]
            if not g:
                continue
            drop = rng.choice(g); rk = [x for x in rk if x != drop]
            qr = [x for x, w in hop_queries(hp, set(rk[:5]))][:2]
            if not qr:
                continue
            keep = set(rk[:a.keep]); chain = ranker.last_chain(run[s["id"]]) if s["id"] in run else ""
            chain = (chain + "\n" if chain else "") + "\n".join(f"? {x}" for x in qr)
            hits = []
            for query in qr:
                h, _ = lib.index.retrieve(env.tokenize([query]), k=a.k, show_progress=False)
                hits.append([lib.order[i][0] for i in h[0].tolist()])
            new = [x for x in dict.fromkeys(x for tier in zip(*hits) for x in tier) if x not in keep]
            posx = [x for x in new if x in gold]; neg = [x for x in new if x not in gold]
            if not posx:
                continue
            picks = [(x, 1) for x in posx] + [(x, 0) for x in neg[:a.hard]]
            rest = neg[a.hard:]; picks += [(x, 0) for x in rng.sample(rest, min(a.rand, len(rest)))]
            ev = [lib.files[x][0] for x in rk[:a.ctx]]
            for x, y in picks:
                out.write(json.dumps({"text": pick_fmt(q["question"], chain, ev, x, lib.files[x][0]), "label": y, "id": s["id"]}) + "\n")
                n += 1; pos += y
            m += 1
        t["synth_q"] = m
    print(dict(t), "pairs", n, "positive", pos)


def make_data(a):
    """Rows {prompt, target} from the training questions: the evidence is the top of a saved ranking (so the gaps
    are the pipeline's own), the target the oracle queries of hop_queries or COMPLETE."""
    import random
    env, lib = ranker.library(a.library)
    hops = {json.loads(l)["id"]: json.loads(l)["hops"] for l in open(a.hops)}
    qs = {json.loads(l)["id"]: json.loads(l) for l in open(a.questions)}
    rng = random.Random(0); rows = []; t = collections.Counter()
    runs = {}
    for p in a.runs or []:
        runs.update({json.loads(l)["id"]: json.loads(l) for l in open(p)})
    for path in a.ranked:
        for l in open(path):
            s = json.loads(l); q = qs.get(s["id"]); hp = hops.get(s["id"])
            if not q or not hp:
                t["skipped"] += 1; continue
            chain = (ranker.last_chain(runs[s["id"]]) if s["id"] in runs else "") if a.runs else None
            seen = set()
            for v in range(a.variants):
                top = s["ranked"][:a.top]
                if v or rng.random() < 0.3:   # drop one gold from the evidence: more incomplete states (always in the extra variants)
                    g = [x for x in top if x in {h["w"] for h in hp}]
                    if g:
                        drop = rng.choice(g); top = [x for x in s["ranked"] if x != drop][:a.top]
                if tuple(top) in seen:
                    continue
                seen.add(tuple(top))
                qr, found = hop_queries(hp, set(top), True); qr = qr[:3]
                if qr:
                    for query, w in qr:
                        h, _ = lib.index.retrieve(env.tokenize([query]), k=a.k, show_progress=False)
                        t["oracle_q"] += 1; t["oracle_hit"] += w in [lib.order[i][0] for i in h[0].tolist()]
                elif rng.random() > a.complete:
                    continue
                t["incomplete" if qr else "complete"] += 1
                ev = "\n\n".join(f"[{i + 1}] {lib.files[x][0][:a.chars]}" for i, x in enumerate(top))
                rows.append({"id": s["id"], "prompt": prompt_of(q["question"], ev, chain),
                             "target": ("".join(f"FOUND: {x}\n" for x in found) if a.found else "") + ("\n".join(f"SEARCH: {x}" for x, _ in qr) if qr else "COMPLETE")})
    rng.shuffle(rows)
    open(a.out, "w").writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    print(dict(t), f"oracle queries hit@{a.k} {100 * t['oracle_hit'] / max(t['oracle_q'], 1):.1f}%", "rows", len(rows))


def train(a):
    import os, torch
    from transformers import AutoTokenizer
    from peft import LoraConfig, get_peft_model
    import judge
    rows = [json.loads(l) for l in open(a.data)][:a.limit or None]
    tok = AutoTokenizer.from_pretrained(a.base)
    model = judge.lm(a.base).cuda(); model.gradient_checkpointing_enable(); model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(r=a.lora, lora_alpha=2 * a.lora, lora_dropout=0.0, task_type="CAUSAL_LM",
                                             target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
    steps = len(rows) // a.accum
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=a.lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, s / 30) * max(0.0, 1 - s / max(steps, 1)))
    model.train(); total = 0.0
    for i, r in enumerate(rows[:steps * a.accum]):
        head = tok.apply_chat_template([{"role": "user", "content": r["prompt"]}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
        x = tok(head, add_special_tokens=False)["input_ids"][-a.maxlen:]; y = tok(r["target"] + "<|im_end|>", add_special_tokens=False)["input_ids"]
        ids = torch.tensor([x + y]).cuda(); labels = torch.tensor([[-100] * len(x) + y]).cuda()
        logits = model(input_ids=ids, logits_to_keep=len(y) + 1).logits[0, :-1].float()   # only the target positions: no full-vocab logits over the prompt
        loss = torch.nn.functional.cross_entropy(logits, torch.tensor(y).cuda()) / a.accum
        loss.backward(); total += loss.item()
        if (i + 1) % a.accum == 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
            if (i + 1) // a.accum % 25 == 0:
                print(f"step {(i + 1) // a.accum}/{steps} loss {total / 25:.4f}", flush=True); total = 0.0
    model = model.merge_and_unload(); os.makedirs(a.out, exist_ok=True)
    model.save_pretrained(a.out); tok.save_pretrained(a.out); print("saved", a.out)


def apply(a):
    """Second pass: the passages the repair queries found join the candidates of the selector. Writes a ranking for
    ranker.py eval5 (the pointwise top --keep, then up to --m new passages scored by the pointwise ranker, then the
    rest) and, with --mark, chains that carry the queries as open hops ("? query")."""
    import judge
    env, lib = ranker.library(a.library)
    qs = {json.loads(l)["id"]: json.loads(l) for l in open(a.questions)}
    run = {json.loads(l)["id"]: json.loads(l) for l in open(a.run)}
    fix = {json.loads(l)["id"]: json.loads(l) for l in open(a.probe)}
    seqr = {json.loads(l)["id"]: json.loads(l)["ranked"] for l in open(a.seq)} if a.seq else {}
    if a.pick_list:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(__import__("os").environ.get("MAG_BASE", "Qwen/Qwen3.5-4B")); ids = [tok.encode(c, add_special_tokens=False)[0] for c in ranker.LETTERS]
        lurl, lname = a.pick_list.split("#")
    score = judge.load(a.model); out = open(a.out, "w"); oc = open(a.out + ".chains", "w"); t = collections.Counter()
    import threading
    block = threading.Lock()

    def work(l):
        t = collections.Counter()
        s = json.loads(l); f = fix.get(s["id"], {}); q = qs[s["id"]]; gold = {e[0] for e in q["evidence"]}
        chain = ranker.last_chain(run[s["id"]]) if s["id"] in run else ""
        hits = []
        for query in f.get("queries", []):
            with block:
                h, _ = lib.index.retrieve(env.tokenize([query]), k=a.k, show_progress=False)
            hits.append([lib.order[i][0] for i in h[0].tolist()])
        keep = s["ranked"][:a.keep]
        new = [x for tier in zip(*hits) for x in tier] if hits else []   # round-robin over the queries
        new = [x for x in dict.fromkeys(new) if x not in keep][:a.m if not a.pick else None]
        if a.rechain and f.get("found"):   # the writer's own reading of the evidence replaces the agent's chain
            chain = "\n".join(f["found"])
        if a.mark and f.get("queries"):
            chain = (chain + "\n" if chain else "") + "\n".join(f"? {x}" for x in f["queries"])
        point = dict(zip(s["ranked"], s["scores"]))
        if new:
            allnew = list(new)
            pc = {"full": chain, "query": "\n".join(f"? {x}" for x in f.get("queries", [])), "none": ""}[a.pick_chain]
            if a.pick_ctx:
                ev = [lib.files[x][0] for x in s["ranked"][:a.pick_ctx]]
                sc = ranker.sorted_scores(score, [pick_fmt(q["question"], pc, ev, x, lib.files[x][0]) for x in new])
            else:
                sc = ranker.sorted_scores(score, [ranker.fmt(q["question"], pc, x, lib.files[x][0]) for x in new])
            if a.pick:   # --pick: all hits are scored under the marked chain, the best --m join the candidates
                fresh = dict(zip(new, sc))
                if a.pick_list:   # --pick-list: the next-hop selector reads the hits given the evidence already selected
                    import random
                    rng = random.Random(s["id"]); cand = new[:len(ranker.LETTERS)]; chosen = seqr.get(s["id"], s["ranked"])[:a.chosen]
                    orders = [rng.sample(cand, len(cand)) for _ in range(2)]
                    prompts = [ranker.seq_prompt(q["question"], chain, [(x, lib.files[x][0]) for x in chosen], [(x, lib.files[x][0]) for x in o]) for o in orders]
                    outs = judge.remote(lurl, lname, prompts, logprobs=len(cand), allowed=ids[:len(cand)], threads=1, chunk=len(prompts))
                    ls = collections.defaultdict(float)
                    for o, c in zip(orders, outs):
                        for x, L in zip(o, ranker.LETTERS):
                            ls[x] += c["logprobs"]["top_logprobs"][0].get(L, -30.0)
                    fresh = {x: (ls[x] if x in ls else -1e9) for x in new}; t["gold_listpick_in"] += len(gold & set(cand) - set(keep))
                new = sorted(new, key=lambda x: -fresh[x])[:a.m]
                pt = dict(zip([x for x in dict.fromkeys(allnew)], sc))
                point.update({x: round(pt[x], 3) for x in new})
            else:
                point.update({x: round(v, 3) for x, v in zip(new, sc) if x not in point})
        ranked = keep + new + [x for x in s["ranked"][a.keep:] if x not in new]
        t["n"] += 1; t["new"] += len(new); t["gold_new"] += len(gold & set(new) - set(s["ranked"][:a.keep]))
        t["gold_before"] += len(gold & set(s["ranked"][:a.keep + a.m])); t["gold_after"] += len(gold & set(ranked[:a.keep + a.m])); t["gold"] += len(gold)
        return json.dumps({"id": s["id"], "ranked": ranked, "scores": [point[x] for x in ranked]}) + "\n", json.dumps({"id": s["id"], "chain": chain}, ensure_ascii=False) + "\n", t
    with ThreadPoolExecutor(int(os.environ.get("RANK_THREADS", "1"))) as ex:
        for o1, o2, tt in ex.map(work, list(open(a.point))):
            out.write(o1); oc.write(o2); t.update(tt)
    print(f"{a.probe} keep={a.keep} m={a.m} k={a.k} mark={a.mark} new/q {t['new'] / t['n']:.1f} gold among new {t['gold_new']} "
          f"candidate recall {100 * t['gold_before'] / t['gold']:.2f} -> {100 * t['gold_after'] / t['gold']:.2f}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(); sub = p.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("probe"); b.add_argument("library"); b.add_argument("questions"); b.add_argument("ranked"); b.add_argument("url")
    b.add_argument("--think", action="store_true"); b.add_argument("--top", type=int, default=5); b.add_argument("--k", type=int, default=5)
    b.add_argument("--chars", type=int, default=3000); b.add_argument("--limit", type=int, default=0); b.add_argument("--save")
    b.add_argument("--model", default=MODEL); b.add_argument("--run", help="agent run file: its chain is shown to the writer")
    d = sub.add_parser("data"); d.add_argument("library"); d.add_argument("questions"); d.add_argument("hops"); d.add_argument("out"); d.add_argument("ranked", nargs="+")
    d.add_argument("--top", type=int, default=5); d.add_argument("--k", type=int, default=5); d.add_argument("--chars", type=int, default=3000); d.add_argument("--complete", type=float, default=0.5); d.add_argument("--runs", nargs="*"); d.add_argument("--found", action="store_true", help="the target first restates the hops the evidence states (FOUND: sub-question → answer)"); d.add_argument("--variants", type=int, default=1)
    pd = sub.add_parser("pickdata"); pd.add_argument("library"); pd.add_argument("questions"); pd.add_argument("out")
    pd.add_argument("--probes", nargs="+"); pd.add_argument("--runs", nargs="+"); pd.add_argument("--points", nargs="+")
    pd.add_argument("--keep", type=int, default=20); pd.add_argument("--k", type=int, default=20); pd.add_argument("--ctx", type=int, default=3)
    pd.add_argument("--hard", type=int, default=6); pd.add_argument("--rand", type=int, default=4); pd.add_argument("--empty", type=float, default=0.3); pd.add_argument("--hops"); pd.add_argument("--synth", type=int, default=4000)
    t = sub.add_parser("train"); t.add_argument("data"); t.add_argument("out"); t.add_argument("--base", default=MODEL); t.add_argument("--lora", type=int, default=32)
    t.add_argument("--lr", type=float, default=1e-4); t.add_argument("--accum", type=int, default=8); t.add_argument("--maxlen", type=int, default=6000); t.add_argument("--limit", type=int, default=0)
    ap = sub.add_parser("apply"); ap.add_argument("library"); ap.add_argument("questions"); ap.add_argument("point"); ap.add_argument("run"); ap.add_argument("probe")
    ap.add_argument("model"); ap.add_argument("out"); ap.add_argument("--keep", type=int, default=16); ap.add_argument("--m", type=int, default=4)
    ap.add_argument("--k", type=int, default=5); ap.add_argument("--mark", action="store_true"); ap.add_argument("--rechain", action="store_true"); ap.add_argument("--pick", action="store_true"); ap.add_argument("--pick-list", help="URL#adapter of the selector"); ap.add_argument("--seq", help="selected ranking: its top --chosen is the evidence shown to --pick-list"); ap.add_argument("--chosen", type=int, default=3); ap.add_argument("--pick-ctx", type=int, default=0, help="score the hits with the pick-model format, top N as evidence"); ap.add_argument("--pick-chain", default="full", choices=["full", "query", "none"], help="the chain the new passages are scored under")
    a = p.parse_args()
    if a.cmd == "probe":
        MODEL = a.model; probe(a)
    else:
        {"data": make_data, "pickdata": pick_data, "train": train, "apply": apply}[a.cmd](a)
