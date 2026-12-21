"""MAG engine: one GPU, one vLLM engine (the merged weights with the mag_exit plugin: full model, its layer-12 exit and
its first-4-layer first stage) and a tool server per index, and the per-query pipeline as a generator of events:

  agent turns ........ {"type": "turn", ...}            each turn's searches, the hits, the relation chain so far
  ranking "agent" .... the agent's evidence list (chain citations, then search ranks; built by the program)
  ranking "pool" ..... pointwise ranker over the wide pool (agent pool + chain-line BM25 + one expansion round)
  ranking "repair" ... check-and-repair: the model writes queries for a missing hop, the best hits join
  ranking "final" .... next-hop selector (4 greedy steps over the top 24, 2 permutations)
  done ............... the final list again with all stage timings

Each ranking event carries {"stage", "elapsed", "ranked": [{id, title, text, score?}, ...]}. The stage code is the
research code (mag/_core), run for one question at a time; the outputs are the same as the batch pipeline's.
"""
import argparse, contextlib, functools, io, json, os, pathlib, re, signal, subprocess, sys, threading, time, traceback, urllib.request, uuid
from queue import Queue
from .config import Config
from .index import Index
from . import _core  # noqa: F401

PIPELINE_ENV = dict(   # final_jj.sh: agent, prefill, ranker and selector settings
    AGENT_FORMAT="compact", FULL_SNIPPETS="1", SEARCH_K="10", EVIDENCE_MODE="1", DUPLICATES_FILE="none", RELATIONS="1",
    PROMPT_EXTRA="", JUDGE_CONTEXT="1", FINALIZE="1", TOOL_THREADS="64", SLIM_CHARS="0", PF_CHAIN="1", PF_EV="prog",
    LIST_DOC="0", RANK_THREADS="16", RANK_CHUNK="128", EXPAND_F="10", EXPAND_BAG="30", HF_HUB_OFFLINE="1",
    VLLM_USE_FLASHINFER_SAMPLER="0")
VLLM_ARGS = ["--logprobs-mode", "processed_logprobs", "--max-logprobs", "30", "--max-model-len", "32768", "--quantization", "fp8",
             "--max-num-seqs", "128", "--cudagraph-capture-sizes", "1", "2", "4", "8", "16", "32", "64", "128",
             "--enable-prompt-tokens-details"]
TEXT_ONLY = ["--limit-mm-per-prompt", '{"image":0,"video":0}']
ONE_IMAGE = ["--limit-mm-per-prompt", '{"image":1,"video":0}']   # the full model, for page transcription by the base model
NO_GOLD = [["Z999999", 0]]   # the stage code computes recall against gold; unlabelled questions get a dummy id


def _port_open(port):
    import socket
    with socket.socket() as s:
        s.settimeout(1)
        return s.connect_ex(("127.0.0.1", int(port))) == 0


def _up(url, name):
    try:
        with urllib.request.urlopen(url, timeout=3) as r:
            return name in r.read().decode()
    except Exception:
        return False


def _wait(check, proc, what, timeout=1800):
    t = time.time()
    while not check():
        if proc is not None and proc.poll() is not None:
            raise RuntimeError(f"{what} exited (code {proc.returncode}); see its log")
        if time.time() - t > timeout:
            raise RuntimeError(f"{what} not up after {timeout}s")
        time.sleep(3)


# the one engine (MAG_ENGINE=one): plugin settings of the reported configuration
PLUGIN_ENV = dict(
    VLLM_PLUGINS="mag_exit,mag_score",   # mag_exit: point12 / ret4 / scheduler; mag_score: the batched /mag/score route
    MAG_NOSPEC_BLOCKS="1",               # one-token scoring requests reserve no MTP speculative mamba blocks
    MAG_SWITCH_INTERVAL="0.0001",        # GIL switch interval in the vLLM processes (API server <-> engine core threads)
    MAG_SEGREGATE="1")                   # one request kind (ret4 / point12 / full depth) per engine step


class Services:
    """Starts (or attaches to) the vLLM engine(s) on one GPU. Ports from Config.ports."""

    def __init__(self, cfg: Config, logdir):
        self.cfg = cfg; self.logdir = pathlib.Path(logdir); self.logdir.mkdir(parents=True, exist_ok=True); self.procs = {}

    def _env(self):
        e = dict(os.environ, CUDA_VISIBLE_DEVICES=str(self.cfg.gpu), **PIPELINE_ENV)
        return e

    def models_up(self):
        p = self.cfg.ports
        if self.cfg.one:
            return _up(f"http://127.0.0.1:{p['main']}/v1/models", '"ret4"')
        return _up(f"http://127.0.0.1:{p['main']}/v1/models", f'"{self.cfg.role("fix")}"') and _up(f"http://127.0.0.1:{p['l12']}/v1/models", "point")

    def start_models(self):
        if self.models_up():
            return self
        c, p = self.cfg, self.cfg.ports
        if not c.one and not _up(f"http://127.0.0.1:{p['l12']}/v1/models", "point"):
            self.procs["l12"] = subprocess.Popen(
                [c.vllm, "serve", c.model_l12, "--served-model-name", "point", "--port", str(p["l12"]), "--gpu-memory-utilization", str(c.mem_l12)] + VLLM_ARGS + TEXT_ONLY,
                stdout=open(self.logdir / "vllm_l12.log", "w"), stderr=subprocess.STDOUT, env=self._env(), start_new_session=True)
            _wait(lambda: _up(f"http://127.0.0.1:{p['l12']}/v1/models", "point"), self.procs["l12"], "vLLM (first 12 layers)")
        if _up(f"http://127.0.0.1:{p['main']}/v1/models", f'"{c.role("fix")}"') and c.one:
            raise RuntimeError(f"port {p['main']} serves a model without ret4 (an engine without the mag_exit plugin?): stop it or set MAG_ENGINE=two")
        if not _up(f"http://127.0.0.1:{p['main']}/v1/models", f'"{c.role("fix")}"'):
            served = [c.model, "--served-model-name", "agent", "point", "list", "fix"] + (["point12", "ret4"] if c.one else [])
            env = self._env()
            if c.one:   # the plugin is loaded through its entry points (dist-info in the plugin folder); nothing is installed
                if not os.path.isdir(os.path.join(c.plugin_dir, "mag_exit")):
                    raise RuntimeError(f"vLLM plugin not found in {c.plugin_dir} (MAG_PLUGIN_DIR)")
                env = dict(env, **{k: os.environ.get(k, v) for k, v in PLUGIN_ENV.items()},
                           PYTHONPATH=c.plugin_dir + os.pathsep + env.get("PYTHONPATH", ""))
                if c.vcache:
                    env["VLLM_CACHE_ROOT"] = c.vcache
            if c.answer_adapter:   # merged weights - MAG LoRA = the base model, for chat answers only (searches run without LoRA)
                rank = json.load(open(pathlib.Path(c.answer_adapter) / "adapter_config.json"))["r"]
                served += ["--enable-lora", "--max-loras", "1", "--max-lora-rank", str(rank), "--lora-modules", f"{c.answer_model}={c.answer_adapter}"]
            self.procs["main"] = subprocess.Popen(
                [c.vllm, "serve", *served, "--port", str(p["main"]),
                 "--gpu-memory-utilization", str(c.mem_main), "--speculative-config", json.dumps({"method": "mtp", "num_speculative_tokens": c.mtp}),
                 "--scheduling-policy", "priority"] + VLLM_ARGS   # searches (priority 0) go before page transcription (mag.transcribe)
                + (ONE_IMAGE if c.transcribe and c.answer_adapter else TEXT_ONLY),
                stdout=open(self.logdir / "vllm_main.log", "w"), stderr=subprocess.STDOUT, env=env, start_new_session=True)
            _wait(lambda: _up(f"http://127.0.0.1:{p['main']}/v1/models", '"ret4"' if c.one else f'"{c.role("fix")}"'), self.procs["main"], "vLLM (full model)")
            if c.one:
                self.warm()
        return self

    def warm(self):
        """The plugin compiles its 12-layer trunk at the first step made only of point12 requests (~20 s the first time,
        loaded from vLLM's AOT cache afterwards): do it now, not inside the first user's search."""
        t = time.time()
        for model in ("point12", "point"):
            body = {"model": model, "prompt": [[9707] * 64], "max_tokens": 1, "temperature": 0.0}
            try:
                urllib.request.urlopen(urllib.request.Request(f"{self.cfg.url}/completions", data=json.dumps(body).encode(),
                                                              headers={"Content-Type": "application/json"}), timeout=600).read()
            except Exception as ex:   # noqa: BLE001 - a failed warm-up only costs time later
                print("warm-up failed:", model, ex, flush=True)
        print(f"engine warm-up {time.time() - t:.1f} s", flush=True)

    def block(self):
        """vLLM attention block size (judge prompt prefix padding): from the main service's log, else 528."""
        log = self.logdir / "vllm_main.log"
        if log.exists():
            m = re.findall(r"Setting attention block size to (\d+)", log.read_text(errors="ignore"))
            if m:
                return int(m[-1])
        return int(os.environ.get("JUDGE_PAD", "528"))

    def start_env(self, index_path, late_cache=""):
        c, p = self.cfg, self.cfg.ports
        if "env" in self.procs:
            self.stop("env")
        if _port_open(p["env"]):
            raise RuntimeError(f"port {p['env']} is in use by another tool server")
        cmd = [sys.executable, "-m", "mag.envserver", "--data", str(index_path), "--port", str(p["env"]), "--judge", c.prefilter,
               "--judge-full", f"{c.url}#{c.role('point')}", "--keep", str(c.judge_keep), "--candidates", str(c.judge_candidates), "--pad", str(self.block()),
               "--hyb-w", str(c.hyb_w), "--late-ckpt", c.late_ckpt] + (["--late-cache", late_cache] if late_cache else []) \
            + (["--ret-url", c.url] if c.first_stage == "engine" else [])
        env = dict(self._env(), MAG_LATE_ADAPTER=c.late_adapter, MAG_BASE=c.base, MAG_SCORE_ROUTE=os.environ.get("MAG_SCORE_ROUTE", "1" if c.one else "0"), MAG_IMAGE_CKPT=c.image_ckpt or "", MAG_IMAGE_LOCK=c.image_lock or "",
                   MAG_IMAGE_DEVICE="cuda:0", PYTHONPATH=str(pathlib.Path(__file__).resolve().parent.parent) + os.pathsep + os.environ.get("PYTHONPATH", ""))
        if c.image_gpu and str(c.image_gpu) != str(c.gpu):   # the page-image retriever on a GPU of its own: device 1 of the tool server
            env.update(CUDA_VISIBLE_DEVICES=f"{c.gpu},{c.image_gpu}", MAG_IMAGE_DEVICE="cuda:1")
        log = open(self.logdir / f"env_{pathlib.Path(index_path).name}.log", "w")
        self.procs["env"] = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env, start_new_session=True)
        logp = self.logdir / f"env_{pathlib.Path(index_path).name}.log"
        _wait(lambda: "ready in" in logp.read_text(errors="ignore"), self.procs["env"], "tool server")
        return f"http://127.0.0.1:{p['env']}"

    def stop(self, which=None):
        for k in ([which] if which else list(self.procs)):
            pr = self.procs.pop(k, None)
            if pr and pr.poll() is None:
                try:
                    os.killpg(pr.pid, signal.SIGTERM); pr.wait(30)
                except Exception:
                    try:
                        os.killpg(pr.pid, signal.SIGKILL)
                    except Exception:
                        pass


class _ThreadQuiet(io.TextIOBase):
    """sys.stdout that drops what the current thread prints while it is inside `quiet()`. The stage code prints its
    progress; contextlib.redirect_stdout swaps the process-wide stdout, which breaks when searches run concurrently."""

    def __init__(self, real):
        self.real = real; self.local = threading.local()

    def write(self, s):
        return len(s) if getattr(self.local, "quiet", False) else self.real.write(s)

    def flush(self):
        self.real.flush()

    @contextlib.contextmanager
    def quiet(self):
        prev = getattr(self.local, "quiet", False); self.local.quiet = True
        try:
            yield
        finally:
            self.local.quiet = prev


def _quiet():
    if not isinstance(sys.stdout, _ThreadQuiet):
        sys.stdout = _ThreadQuiet(sys.stdout)
    return sys.stdout.quiet()


def _cache_tokenizers():
    """The stage code loads the tokenizer at every call; once is enough."""
    from transformers import AutoTokenizer
    if getattr(AutoTokenizer.from_pretrained, "_mag", False):
        return
    orig = AutoTokenizer.from_pretrained; memo = {}

    def cached(*a, **k):
        key = (a, tuple(sorted(k.items())))
        if key not in memo:
            memo[key] = orig(*a, **k)
        return memo[key]
    cached._mag = True
    AutoTokenizer.from_pretrained = cached


class Engine:
    """engine = Engine(index_path); for event in engine.search("question"): ...   (or engine.search_final(question))"""

    def __init__(self, index, cfg: Config = None, workdir=None, start=True, late_cache=""):
        self.cfg = cfg or Config()
        os.environ.update(PIPELINE_ENV); os.environ["MAG_BASE"] = self.cfg.base
        self.work = pathlib.Path(workdir or os.environ.get("MAG_WORK") or (pathlib.Path.home() / ".cache" / "mag")); self.work.mkdir(parents=True, exist_ok=True)
        self.services = Services(self.cfg, self.work / "logs")
        if start:
            self.services.start_models()
        elif not self.services.models_up():
            raise RuntimeError("models are not running: start them with `mag serve-models` (or Engine(start=True))")
        os.environ["JUDGE_PAD"] = str(self.services.block())
        _cache_tokenizers()
        import agent, prefill, ranker, repair
        self.A, self.PF, self.R, self.RP = agent, prefill, ranker, repair
        repair.MODEL = self.cfg.role("fix")
        libs = {}; orig = ranker.library

        def library(path):   # the stage code reloads the library at every call; keep one per index
            if path not in libs:   # the file library (mag.library): BM25 from its FTS5 table, not bm25s
                if (pathlib.Path(path) / "library.sqlite").exists():
                    import env
                    from .library import View
                    env.ENGLISH = True; libs[path] = (env, View(path))
                else:
                    libs[path] = orig(path)
            return libs[path]
        ranker.library = library; self._libs = libs
        # live activity (which depth of the model is working): the searches the agent sends to the tool server are
        # reported to the search that runs that question, with the tool server's stage times (X-Mag-Timing)
        self._acts = {}; self._acts_lock = threading.Lock(); orig_call = agent.call_tool

        def call_tool(name, arguments):
            with self._acts_lock:
                sinks = list(self._acts.get(str(arguments.get("question", "")).strip(), [])) if name == "search" else []
            if not sinks:
                return orig_call(name, arguments)
            for q in sinks:
                q.put({"type": "activity", "phase": "search", "query": arguments.get("query", "")})
            req = urllib.request.Request(f"{agent.SERVER}/{name}", data=json.dumps(arguments, ensure_ascii=False).encode("utf8"),
                                         headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=1800) as r:
                timing = r.headers.get("X-Mag-Timing"); out = json.loads(r.read().decode("utf8"))
            for q in sinks:
                q.put({"type": "activity", "phase": "search_done", "query": arguments.get("query", ""), "timing": json.loads(timing) if timing else None})
            return out
        agent.call_tool = call_tool
        self.index = None
        self.open(index, late_cache)

    def open(self, index, late_cache=""):
        """Switch to another index (restarts the tool server: the first-stage vectors are built on first use)."""
        idx = index if isinstance(index, Index) else Index(index)
        self.A.SERVER = self.services.start_env(idx.path, late_cache)
        self.index = idx
        return self

    def library_changed(self, path):
        """The library at path was re-exported (mag.library): drop the stages' cached copy and, when it is the open
        index, have the tool server take in the new passages (their vectors are encoded there). -> its reply or None"""
        path = pathlib.Path(path).resolve()
        for k in [k for k in self._libs if pathlib.Path(k).resolve() == path]:
            self._libs.pop(k, None)
        if self.index is not None and self.index.path.resolve() == path:
            info = self.A.call_tool("reload", {})
            self.index = Index(path)
            return info
        return None

    def close(self):
        self.services.stop()

    # ---- stages
    def _agent(self, path, acts):
        """pf.py's generate_batch, stepped one turn at a time so every turn can be emitted. Each step runs in a thread
        while this generator passes on the activity events (generation, searches) it produces as they happen."""
        A, PF, cfg = self.A, self.PF, self.cfg
        from transformers import AutoTokenizer
        if getattr(self, "_tok", None) is None:   # loaded once: from disk it took ~1 s of every search
            self._tok = AutoTokenizer.from_pretrained(cfg.base)
        tok = self._tok; url = cfg.url; name = cfg.role("agent"); stop = ["<evidence>"]
        max_tokens, max_len = 1024, 32768

        def generate_batch(conversations):
            acts.put({"type": "activity", "phase": "generate"})
            texts = [None] * len(conversations); keep, prompts, fills = [], [], []
            for i, c in enumerate(conversations):
                text = tok.apply_chat_template(c, tools=A.template_tools(), add_generation_prompt=True, enable_thinking=False, tokenize=False)
                if len(tok.encode(text, add_special_tokens=False)) > max_len - max_tokens:
                    texts[i] = "<answer>-</answer><evidence></evidence>"
                else:
                    p = PF.prefill_of(c); keep.append(i); prompts.append(text + p); fills.append(p)
            if prompts:
                outs = PF.complete(url, name, prompts, max_tokens, 0.0, stop)
                for i, p, pr, o in zip(keep, fills, prompts, outs):
                    refill = lambda extra, pr=pr: PF.complete(url, name, [pr + extra], 160, 0.0, ["</evidence>"])[0]["text"]
                    texts[i] = PF.assemble(conversations[i], p, o, refill)
            return texts
        item = json.loads(open(path / "q.jsonl").readline())
        st = {"item": item, "messages": [{"role": "system", "content": A.system_prompt()}, {"role": "user", "content": item["question"]}], "final": None, "calls": 0}
        def live(fn, *args):   # run fn in a thread, yield its activity events until it returns
            err = []

            def run():
                try:
                    fn(*args)
                except BaseException as e:   # noqa: BLE001 - re-raised below, in the caller's thread
                    err.append(e)
                finally:
                    acts.put(None)
            th = threading.Thread(target=run, daemon=True); th.start()
            while (a := acts.get()) is not None:
                yield a
            th.join()
            if err:
                raise err[0]
        t0 = time.time()
        for turn in range(A.MAX_TURNS):
            n0 = len(st["messages"])
            yield from live(A.step_states, generate_batch, [st], 1)
            yield self._turn_event(turn + 1, st["messages"][n0:])
            if st["final"] is not None:
                break
        if A.FINALIZE and st["final"] is None:
            n0 = len(st["messages"]); yield from live(A.finalize, generate_batch, [st])
            yield self._turn_event(A.MAX_TURNS + 1, st["messages"][n0:], final=True)
        res = A.results_of([st], None, time.time() - t0)[0]
        with open(path / "run.jsonl", "w", encoding="utf8") as f:
            f.write(json.dumps(res, ensure_ascii=False) + "\n")
        ev = A.EVIDENCE.search(res["final"] or "")
        return [f"{a}" for a, _ in A.CITATION.findall(ev.group(1))] if ev else [], res

    def _turn_event(self, turn, msgs, final=False):
        A = self.A; out = {"type": "turn", "turn": turn, "searches": [], "reads": [], "chain": [], "pending": [], "finalized": final}
        for m in msgs:
            if m["role"] == "assistant":
                text = str(m["content"])
                for nm, args in A.parse_calls(text):
                    (out["searches"] if nm == "search" else out["reads"]).append(args.get("query") or args.get("file") or json.dumps(args, ensure_ascii=False))
                rel = A.RELATIONS_BLOCK.search(text)
                if rel:
                    for ln in rel.group(1).strip().split("\n"):
                        ln = ln.strip()
                        if ln:
                            (out["pending"] if ln.startswith("?") else out["chain"]).append(ln)
                out["done"] = "<evidence>" in text
            elif m["role"] == "tool":
                try:
                    j = json.loads(m["content"])
                except Exception:
                    j = None
                if isinstance(j, list):   # the search's results as full passages, so a page can show them at once
                    out.setdefault("hits", []).append([self.index.passage(x["file"]) for x in j if isinstance(x, dict) and x.get("file")])
        return out

    def _pool(self, path):
        a = argparse.Namespace(library=str(self.index.path), questions=str(path / "q.jsonl"), model=f"{self.cfg.url}#{self.cfg.role('point')}", runs=[str(path / "run.jsonl")],
                               emb=None, dense_k=30, titles=0, expand=1, expand_top=10, ent=6, expand_k=3, expand_keep=100000, pre=None, keep=100000,
                               kq=30, ks=10, kl=10, save=str(path / "point.jsonl"), limit=0, w0=1.0, nochain=0.0, expand_more=0, more_lines=3,
                               rescore=0, fuse="max", save_all=False)
        self.R.evaluate2(a)
        return json.loads(open(path / "point.jsonl").readline())

    def _repair(self, path):
        c = self.cfg; RP = self.RP
        RP.probe(argparse.Namespace(library=str(self.index.path), questions=str(path / "q.jsonl"), ranked=str(path / "point.jsonl"), url=c.url, think=False,
                                    top=5, k=20, chars=3000, limit=0, save=str(path / "probe.jsonl"), model=c.role("fix"), run=str(path / "run.jsonl")))
        RP.apply(argparse.Namespace(library=str(self.index.path), questions=str(path / "q.jsonl"), point=str(path / "point.jsonl"), run=str(path / "run.jsonl"),
                                    probe=str(path / "probe.jsonl"), model=f"{c.url}#{c.role('point')}", out=str(path / "c.jsonl"), keep=20, m=4, k=20, mark=True,
                                    rechain=False, pick=True, pick_list=None, seq=None, chosen=3, pick_ctx=0, pick_chain="full"))
        probe = json.loads(open(path / "probe.jsonl").readline()) if (path / "probe.jsonl").stat().st_size else {}
        return json.loads(open(path / "c.jsonl").readline()), probe

    def _select(self, path):
        c = self.cfg
        if c.select_tail:
            os.environ["TAIL"] = c.select_tail
        else:
            os.environ.pop("TAIL", None)
        self.R.evaluate5(argparse.Namespace(library=str(self.index.path), questions=str(path / "q.jsonl"), ranked=str(path / "c.jsonl"), run=str(path / "run.jsonl"),
                                            model=f"{c.url}#{c.role('list')}", top=24, perms=c.select_perms, steps=4, chains=str(path / "c.jsonl.chains"), hop=0, cond=0,
                                            cond_model=None, cond_w=0.5, swap=8, hop_ent=6, hop_k=3, hop_q=False, w=c.select_w, save=str(path / "seq.jsonl"),
                                            dump=None, limit=0))
        return json.loads(open(path / "seq.jsonl").readline())

    # ---- public
    def search(self, question, k=10, gold=None, qid=None, keep_files=False, base=True):
        """Generator of events (dicts). gold: optional [[id, 0], ...] (only for evaluation: recall is then attached).
        base: also run one plain search on the question itself, beside the agent (what retrieval alone finds, for the
        page: a "retrieve" ranking from the first stage in ~0.15 s, then "base" once the prefilter and judge ran)."""
        qid = qid or uuid.uuid4().hex[:12]; path = self.work / "q" / qid; path.mkdir(parents=True, exist_ok=True)
        with open(path / "q.jsonl", "w", encoding="utf8") as f:
            f.write(json.dumps({"id": qid, "type": "query", "question": question.strip(), "answer": "", "evidence": gold or NO_GOLD}, ensure_ascii=False) + "\n")
        t0 = time.time(); times = {}; queue = []
        g = {e[0] for e in gold} if gold else None

        def ranking(stage, ids, scores=None):
            ids = list(dict.fromkeys(i.split("#")[0] for i in ids))
            ev = {"type": "ranking", "stage": stage, "elapsed": round(time.time() - t0, 2),
                  "ranked": [self.index.passage(x, scores.get(x) if scores else None) for x in ids[:k]]}
            if g:
                ev["recall"] = {f"R@{n}": round(len(g & set(ids[:n])) / len(g), 4) for n in (1, 2, 5, 10)}
            return ev
        yield {"type": "start", "id": qid, "question": question, "index": self.index.name}
        try:
            # agent: turns are emitted as they happen (generator over a callback)
            s = time.time()
            acts = Queue(); key = question.strip()
            with self._acts_lock:
                self._acts.setdefault(key, []).append(acts)
            base_thread = None
            if base:
                def run_base():   # its rankings go through the agent's activity queue, so they are sent as they come
                    try:
                        ids = lambda hits: [h["file"] for h in hits if isinstance(h, dict) and h.get("file")] if isinstance(hits, list) else []
                        acts.put(ranking("retrieve", ids(self.A.call_tool("search", {"query": key, "k": 10}))))
                        acts.put(ranking("base", ids(self.A.call_tool("search", {"query": key, "k": 10, "question": key}))))
                    except Exception:   # noqa: BLE001 - the plain search is extra: the pipeline goes on without it
                        traceback.print_exc()
                base_thread = threading.Thread(target=run_base, daemon=True); base_thread.start()
            agen = self._agent(path, acts)
            while True:   # one event per agent turn, as soon as the turn (generation + its tool calls) is done
                try:
                    e = next(agen); e["elapsed"] = round(time.time() - t0, 2); yield e
                except StopIteration as stop:
                    cited, res = stop.value; break
            if base_thread:   # rankings the plain search sent after the agent's last step
                base_thread.join(30)
                while not acts.empty():
                    a = acts.get_nowait()
                    if a and a.get("type") == "ranking":
                        a["elapsed"] = round(time.time() - t0, 2); yield a
            self._unregister(key, acts)
            times["agent"] = round(time.time() - s, 2)
            yield ranking("agent", cited)
            yield {"type": "activity", "phase": "pool", "elapsed": round(time.time() - t0, 2)}
            s = time.time()
            with _quiet():
                pt = self._pool(path)
            times["pool"] = round(time.time() - s, 2)
            yield ranking("pool", pt["ranked"], dict(zip(pt["ranked"], pt["scores"])))
            yield {"type": "activity", "phase": "repair", "elapsed": round(time.time() - t0, 2)}
            s = time.time()
            with _quiet():
                rp, probe = self._repair(path)
            times["repair"] = round(time.time() - s, 2)
            ev = ranking("repair", rp["ranked"], dict(zip(rp["ranked"], rp["scores"]))); ev["queries"] = probe.get("queries", []); yield ev
            yield {"type": "activity", "phase": "select", "elapsed": round(time.time() - t0, 2)}
            s = time.time()
            with _quiet():
                sq = self._select(path)
            times["select"] = round(time.time() - s, 2)
            fin = ranking("final", sq["ranked"]); yield fin
            yield {"type": "done", "elapsed": round(time.time() - t0, 2), "stages": times, "ranked": fin["ranked"], **({"recall": fin["recall"]} if g else {})}
        finally:
            if "agen" in locals():
                agen.close()   # stopped early (the client left): end the agent too
            if "acts" in locals():
                self._unregister(key, acts)
            if not keep_files:
                import shutil
                shutil.rmtree(path, ignore_errors=True)

    def quick(self, query, k=10):
        """The first stage alone, for results while the user types: the tool server's hybrid retrieval (BM25 + the
        first-4-layer late interaction) without the question context, so no prefilter or judge runs (tens of ms)."""
        hits = self.A.call_tool("search", {"query": query, "k": max(1, min(int(k), 10))})
        return [self.index.passage(h["file"]) for h in hits if isinstance(h, dict) and h.get("file")] if isinstance(hits, list) else []

    def chat_plan(self, messages):
        """What a chat turn needs, decided before any search (so a turn that needs none never waits for the index):
        {"action": "search"|"reuse"|"chat", "question", "standalone", "history", "previous", "t0", "route"}."""
        from . import chat as C
        msgs = [m for m in messages if m.get("role") in ("user", "assistant") and str(m.get("content", "")).strip()]
        if not msgs or msgs[-1]["role"] != "user":
            raise ValueError("the last message must be the user's")
        question = str(msgs[-1]["content"]).strip(); history = msgs[:-1]; t0 = time.time()
        previous = next((m.get("evidence") or [] for m in reversed(history) if m["role"] == "assistant"), [])
        action, standalone = C.route(self.cfg.url, self.cfg.answer_model, history, question, has_evidence=bool(previous))
        return {"action": action, "question": question, "standalone": standalone, "history": history, "previous": previous,
                "t0": t0, "route": round(time.time() - t0, 2)}

    def chat(self, messages, k=10, qid=None, plan=None):
        """One chat turn: messages = [{"role": "user"|"assistant", "content", "evidence"?}], the last one the user's
        ("evidence" on an assistant message: the passages its answer cited, so a follow-up can reuse them).
        Events: "route" ({"action": "search"|"reuse"|"chat", "question"}, unless a plan from chat_plan is given);
        for a search, the search's events with its "done" renamed "evidence"; then "answer" ({"delta"}) pieces and
        "done" ({"answer", "ranked", "action", ...})."""
        from . import chat as C
        if plan is None:
            plan = self.chat_plan(messages)
            yield {"type": "route", "action": plan["action"], "question": plan["standalone"], "elapsed": plan["route"]}
        action, question, standalone, history, t0 = plan["action"], plan["question"], plan["standalone"], plan["history"], plan["t0"]
        url = self.cfg.url; model = self.cfg.answer_model; stages = {"route": plan["route"]}; previous = plan["previous"]
        ranked, unrelated = [], False
        if action == "search":
            for e in self.search(standalone, k=k, qid=qid, base=False):
                if e["type"] == "start":
                    e["question"] = question
                    if standalone != question:
                        e["search_question"] = standalone
                if e["type"] == "ranking" and e["stage"] == "pool":   # pointwise judge scores: is any passage evidence at all?
                    unrelated = max((p.get("score", 0.0) for p in e["ranked"]), default=0.0) < self.cfg.unrelated_below
                if e["type"] == "done":
                    ranked = e["ranked"]; stages.update(e["stages"])
                    e = dict(e, type="evidence", unrelated=unrelated)
                yield e
        elif action == "reuse":
            ranked = previous
        s = time.time(); text = []
        if unrelated:
            pieces = iter([C.nothing_found(question)])
        elif ranked:
            pieces = C.answer(url, model, history, question, ranked[:self.cfg.answer_passages], self.cfg.answer_max_tokens,
                              followup=action == "reuse")
        else:
            pieces = C.reply(url, model, history, question)
        for piece in pieces:
            text.append(piece)
            yield {"type": "answer", "delta": piece}
        stages["answer"] = round(time.time() - s, 2)
        yield {"type": "done", "answer": "".join(text), "ranked": ranked, "action": action, "unrelated": unrelated,
               "elapsed": round(time.time() - t0, 2), "stages": stages}

    def _unregister(self, key, acts):
        with self._acts_lock:
            sinks = self._acts.get(key, [])
            if acts in sinks:
                sinks.remove(acts)
            if not sinks:
                self._acts.pop(key, None)

    def search_final(self, question, k=10, **kw):
        kw.setdefault("base", False)
        last = None
        for e in self.search(question, k, **kw):
            last = e
        return last
