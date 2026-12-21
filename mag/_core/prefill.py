"""Agent stage with assistant prefill: the confirmed lines of the previous <relations> block are put at the start of
the new turn (prompt side), the model continues from there; the final <evidence> list is built by the program.
agent.py itself is unchanged. usage: pf.py eval --output R --questions Q   (same env vars as agent.py, LLM_URL=url#name)
PF_CHAIN=1/0 prefill the chain; PF_EV=prog (stop at <evidence>, program list) | fill (prefill chain ids, model adds the rest) | model."""
import sys, os, json, re, time, pathlib, argparse, urllib.request
pass  # mag: _core is on sys.path
import agent as A
from concurrent.futures import ThreadPoolExecutor
PF_CHAIN = os.environ.get("PF_CHAIN", "1") == "1"
PF_EV = os.environ.get("PF_EV", "prog")
ID = re.compile(r"[A-Z]\d{6,7}#\d+")
STATS = {"requests": 0, "completion_tokens": 0, "prompt_tokens": 0, "prefilled": 0, "ev_prog": 0, "ev_fill": 0}


def confirmed_lines(block):
    return [ln for ln in block.strip().split("\n") if ln.strip() and not ln.lstrip().startswith("?") and "→" in ln]


def prefill_of(messages):
    """'<relations>\\n' + the confirmed lines of the latest assistant turn that has a closed <relations> block."""
    if not PF_CHAIN:
        return ""
    for m in reversed(messages):
        if m["role"] == "assistant":
            rel = A.RELATIONS_BLOCK.search(str(m["content"]))
            if rel:
                lines = confirmed_lines(rel.group(1))
                return "<relations>\n" + "\n".join(lines) + "\n" if lines else ""
    return ""


def tool_ids(content):
    try:
        j = json.loads(content)
    except Exception:
        return []
    return ["%s#%s" % (x["file"], x.get("paragraph", 0)) for x in j if isinstance(x, dict) and "file" in x] if isinstance(j, list) else []


def chain_ids(text):
    rel = A.RELATIONS_BLOCK.search(text)
    return list(dict.fromkeys(x for ln in (confirmed_lines(rel.group(1)) if rel else []) for x in ID.findall(ln.replace(" ", ""))))


def program_evidence(messages, text):
    """Chain citations in order, then the search results in turn (rank 1 of each search, last search first, ...)."""
    per = [p for p in (tool_ids(str(m["content"])) for m in messages if m["role"] == "tool") if p]
    return list(dict.fromkeys(chain_ids(text) + [p[i] for i in range(12) for p in per[::-1] if i < len(p)]))[:10]


def post(url, body):
    req = urllib.request.Request(f"{url}/completions", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=3600) as r:
        j = json.loads(r.read())
    STATS["requests"] += len(j["choices"]); STATS["completion_tokens"] += j["usage"]["completion_tokens"]; STATS["prompt_tokens"] += j["usage"]["prompt_tokens"]
    return sorted(j["choices"], key=lambda c: c["index"])


def complete(url, name, prompts, max_tokens, temperature, stop=None, threads=16, chunk=8):
    def one(part):
        body = {"model": name, "prompt": part, "max_tokens": max_tokens, "temperature": temperature}
        if stop:
            body["stop"] = stop
        return post(url, body)
    parts = [prompts[i:i + chunk] for i in range(0, len(prompts), chunk)]
    with ThreadPoolExecutor(threads) as ex:
        return [c for res in ex.map(one, parts) for c in res]


def assemble(messages, prefill, choice, refill):
    """Full assistant text in the original format. refill(extra_prompt) -> text is used by PF_EV=fill."""
    text = prefill + choice["text"]
    if choice.get("stop_reason") == "<evidence>":
        if PF_EV == "fill":
            head = "；".join(chain_ids(text))
            head = head + "；" if head else ""
            STATS["ev_fill"] += 1
            return text + "<evidence>" + head + refill(choice["text"] + "<evidence>" + head) + "</evidence>"
        STATS["ev_prog"] += 1
        return text + "<evidence>" + "；".join(program_evidence(messages, text)) + "</evidence>"
    return text


def evaluate_remote(args, remote):
    from transformers import AutoTokenizer
    url, name = remote.split("#")
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    items = A.load_questions(args.questions, args.limit)
    overflowed = set()
    stop = ["<evidence>"] if PF_EV in ("prog", "fill") else None

    def generate_batch(conversations):
        texts = [None] * len(conversations); keep, prompts, fills = [], [], []
        for i, c in enumerate(conversations):
            text = tokenizer.apply_chat_template(c, tools=A.template_tools(), add_generation_prompt=True, enable_thinking=args.thinking, tokenize=False)
            if len(tokenizer.encode(text, add_special_tokens=False)) > args.max_len - args.max_tokens:
                texts[i] = "<answer>-</answer><evidence></evidence>"; overflowed.add(id(c))
            else:
                p = prefill_of(c); STATS["prefilled"] += bool(p)
                keep.append(i); prompts.append(text + p); fills.append(p)
        if prompts:
            outs = complete(url, name, prompts, args.max_tokens, args.temperature, stop)
            for i, p, pr, o in zip(keep, fills, prompts, outs):
                refill = lambda extra, pr=pr: complete(url, name, [pr + extra], 160, args.temperature, ["</evidence>"])[0]["text"]
                texts[i] = assemble(conversations[i], p, o, refill)
        return texts

    start = time.time()
    results = A.run_batch(generate_batch, items)
    summary = A.summarize(results)
    summary["overflowed"] = len(overflowed); summary["seconds"] = round(time.time() - start, 1); summary["pf"] = dict(STATS, chain=PF_CHAIN, ev=PF_EV)
    print(json.dumps(summary, ensure_ascii=False), flush=True)
    out = pathlib.Path(args.output); out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf8") as f:
        for row in results:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    step = commands.add_parser("eval")
    step.add_argument("--model", default=__import__("os").environ.get("MAG_BASE", "Qwen/Qwen3.5-4B")); step.add_argument("--questions", required=True); step.add_argument("--limit", type=int)
    step.add_argument("--output", required=True); step.add_argument("--temperature", type=float, default=0.0)
    step.add_argument("--max-tokens", type=int, default=1024); step.add_argument("--max-len", type=int, default=32768); step.add_argument("--thinking", action="store_true")
    a = parser.parse_args()
    evaluate_remote(a, os.environ["LLM_URL"])
