"""mag command line.
  mag serve-models                start the vLLM engine on MAG_GPU and keep it running (Ctrl-C stops)
  mag index DIR OUT               build an index from a folder of .txt / .md / .jsonl documents
  mag search INDEX "question"     run the pipeline once; prints each stage's list as it arrives (--json: events as JSON lines)
  mag serve --data DIR --index NAME [--dist DIST]   HTTP API + frontend (see mag.server)
  mag answer-adapter LORA OUT     the MAG LoRA with B negated: on the merged weights it gives back the base model (chat answers)
"""
import argparse, json, sys, time


def main(argv=None):
    ap = argparse.ArgumentParser(prog="mag", description="MAG: the RAG pipeline inside one model")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("serve-models")
    i = sub.add_parser("index"); i.add_argument("src"); i.add_argument("out")
    s = sub.add_parser("search"); s.add_argument("index"); s.add_argument("question"); s.add_argument("-k", type=int, default=10)
    s.add_argument("--json", action="store_true"); s.add_argument("--start", action="store_true", help="start the models if they are not running")
    sv = sub.add_parser("serve"); sv.add_argument("rest", nargs=argparse.REMAINDER)
    aa = sub.add_parser("answer-adapter"); aa.add_argument("lora"); aa.add_argument("out")
    a = ap.parse_args(argv)
    if a.cmd == "index":
        from .index import build
        n = build(a.src, a.out); print(f"{n} passages -> {a.out}"); return
    if a.cmd == "answer-adapter":
        import pathlib, shutil
        from safetensors.torch import load_file, save_file
        src, out = pathlib.Path(a.lora), pathlib.Path(a.out); out.mkdir(parents=True, exist_ok=True)
        w = load_file(src / "adapter_model.safetensors")
        w = {k: -v if "lora_B" in k else v for k, v in w.items()}   # W + BA - BA = W
        save_file(w, out / "adapter_model.safetensors"); shutil.copy(src / "adapter_config.json", out / "adapter_config.json")
        print(f"{sum('lora_B' in k for k in w)} B matrices negated -> {out}"); return
    if a.cmd == "serve":
        from . import server
        sys.argv = ["mag serve"] + a.rest; server.main(); return
    from .config import Config
    from .engine import Services
    cfg = Config()
    if a.cmd == "serve-models":
        import os, pathlib
        sv = Services(cfg, pathlib.Path(os.environ.get("MAG_WORK", pathlib.Path.home() / ".cache" / "mag")) / "logs").start_models()
        print(f"models up on GPU {cfg.gpu}: " + (f"one engine {cfg.url} (agent point list fix point12 ret4)" if cfg.one else
              f"full {cfg.url}, first-12-layers {cfg.url_l12}") + " (Ctrl-C stops)", flush=True)
        try:
            while True:
                time.sleep(3600)
        except KeyboardInterrupt:
            sv.stop()
        return
    from .engine import Engine
    eng = Engine(a.index, cfg, start=a.start)
    try:
        for e in eng.search(a.question, k=a.k):
            if a.json:
                print(json.dumps(e, ensure_ascii=False), flush=True); continue
            if e["type"] == "turn":
                for q in e["searches"]:
                    print(f"[{e['elapsed']:5.1f}s] turn {e['turn']} search: {q}")
                for c in e["chain"][-1:]:
                    print(f"           chain: {c}")
            elif e["type"] == "ranking":
                print(f"[{e['elapsed']:5.1f}s] {e['stage']} list: " + ", ".join(f"{x['id']} {x['title'][:40]}" for x in e["ranked"][:5]))
            elif e["type"] == "done":
                print(f"\nfinal evidence ({e['elapsed']:.1f}s; stages {e['stages']}):")
                for r, x in enumerate(e["ranked"], 1):
                    print(f"{r:2d}. [{x['id']}] {x['title']}: {x['text'][:160]}")
    finally:
        eng.close()


if __name__ == "__main__":
    main()
