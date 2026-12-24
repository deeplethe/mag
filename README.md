<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/banner_dark.png">
    <img src="assets/banner.png" alt="MAG, the RAG pipeline inside one model: the first layers retrieve, an early exit reranks, the full model reasons" width="100%">
  </picture>
</p>

# MAG: the RAG pipeline inside one model

<div align="center">

[Why it matters](#why-it-matters) · [Results](#results) · [What each stage needs](#what-makes-it-work-what-each-stage-needs) · [How a query runs](#how-a-query-runs) · [Quick start](#quick-start) · [Configuration](#configuration) · [Citation](#citation)

[![Stars](https://img.shields.io/github/stars/deeplethe/mag?style=flat-square&label=STARS&labelColor=161B22&color=2F9090&logo=github&logoColor=FFFFFF)](https://github.com/deeplethe/mag/stargazers)
[![Paper](https://img.shields.io/badge/ARXIV-2612.37124-B31B1B?style=flat-square&labelColor=161B22&logo=arxiv&logoColor=FFFFFF)](https://arxiv.org/abs/2612.37124)
[![Model](https://img.shields.io/badge/MODEL-DEEPLETHE%2FMAG--4B-2F9090?style=flat-square&labelColor=161B22&logo=huggingface&logoColor=FFFFFF)](https://huggingface.co/DeepLethe/MAG-4B)
[![One GPU](https://img.shields.io/badge/RUNS%20ON-ONE%2024%20GB%20GPU-2F9090?style=flat-square&labelColor=161B22&logo=nvidia&logoColor=FFFFFF)](#speed-and-memory)
[![Base model](https://img.shields.io/badge/BASE-QWEN3.5--4B-615CED?style=flat-square&labelColor=161B22)](https://huggingface.co/Qwen/Qwen3.5-4B)

[![License](https://img.shields.io/badge/LICENSE-APACHE%202.0-57606A?style=flat-square&labelColor=161B22)](LICENSE)
[![Engine](https://img.shields.io/badge/ENGINE-VLLM-57606A?style=flat-square&labelColor=161B22)](https://github.com/vllm-project/vllm)
[![Gateway](https://img.shields.io/badge/GATEWAY-RUST-57606A?style=flat-square&labelColor=161B22&logo=rust&logoColor=FFFFFF)](gateway/)
[![Built by DeepLethe](https://img.shields.io/badge/BUILT%20BY-DEEPLETHE-2D333B?style=flat-square&labelColor=161B22)](https://github.com/deeplethe)

</div>

A retrieval-augmented generation system for multi-hop questions is usually a stack of separate models: an embedding
model to retrieve, a reranker to filter, and a large language model to plan the search. **MAG ("Model as RAG") does
all three with one 4B model on one GPU.** It reads the same weights at three depths: the first layers retrieve, a
middle exit reranks, and the full model searches step by step.

Given a question and your documents, MAG returns **ranked evidence passages**, the passages a reader (a person or
an LLM) needs to answer. It reads the files you already have, `.txt`, `.md`, `.docx` and `.pdf`, including scanned
pages, which the same model transcribes. Trained on Wikipedia questions, it carries over to news, legal contracts
and company documents it has never seen, and it has been run on a company-scale collection of 3.7 million
passages.

## Why it matters

- **One model instead of three.** No separate embedding model or reranker to deploy, version and keep in sync:
  one set of weights (Qwen3.5-4B with one merged adapter), one inference engine.
- **One 24 GB GPU.** 4.7 GiB of weights, 13.7 GB peak memory on an RTX 4090. Nothing leaves your machine.
- **Evidence quality close to much larger systems.** On MuSiQue, MAG is within one point of recall@10 of Agentic
  SAG2, a pipeline that combines gpt-6.1-sol as the agent with the hosted Jev model as the passage scorer, and
  3 points above the same pipeline with an open 35B agent, which still uses Jev.
- **Results arrive as they are found.** The first passages come back in under a second, the agent's evidence list
  in about 3.6 s, the final list in about 7.3 s.

## Results

All numbers are from [the paper](https://arxiv.org/abs/2612.37124). Recall@k: share of the gold evidence passages found in the top k. All@10: share of
questions with every gold passage in the top 10.

### Multi-hop evidence retrieval

MuSiQue, 1,000 questions.

| System | Models | R@2 | R@5 | R@10 | All@10 |
|---|---|---|---|---|---|
| **MAG** | **one 4B model** | 70.7 | 91.2 | 94.9 | 86.8 |
| Agentic SAG2 | gpt-6.1-sol + Jev | **72.0** | **92.2** | **95.4** | **89.1** |
| Agentic SAG2 | Qwen3.6-35B-A3B + Jev | – | – | 91.6 | 79.8 |
| IRCoT | untrained 4B | 48.0 | 61.8 | 78.3 | 52.7 |
| Search-R1 | 7B | 39.6 | 61.1 | 65.0 | 36.4 |

SAG2 numbers are those reported by its authors; in both rows the agent calls SAG2's search tool, which scores passages with the hosted Jev model. MAG is trained on MuSiQue's training split, the other systems are
not; its evaluation questions were never seen in training. MAG is the mean of two runs; the 95% interval of its
recall@10 is [94.0, 95.7].

The per-question records of these runs, with a script that recomputes the MAG and Agentic SAG2 rows, are in
[evaluation/musique](evaluation/musique). The development set and the script that builds it are in
[evaluation/musique_dev](evaluation/musique_dev).

### Other benchmarks

Recall@5 on 1,000 questions per dataset.

| System | NQ | HotpotQA | 2Wiki | MuSiQue |
|---|---|---|---|---|
| **MAG (4B)** | 77.4 | 99.0 | **99.9** | 91.2 |
| NV-Embed-v2 (7B retriever) | 75.4 | 94.5 | 76.5 | 69.7 |
| HippoRAG 2 | **78.0** | 96.3 | 90.4 | 74.7 |
| Agentic SAG2 | – | **99.3** | **99.9** | **92.2** |

Baseline numbers as reported by their authors. The training splits of HotpotQA, 2Wiki and MuSiQue were used to
train MAG; NQ was not.

### Data outside the training sets

FRAMES, 818 questions; none of it was used in training.

| System | R@5 | R@10 | All@10 |
|---|---|---|---|
| **MAG** | 80.5 | 85.6 | 65.5 |
| bge-m3 + BM25 + bge-reranker, one search | 64.9 | 73.2 | 44.4 |
| The same bge models inside MAG's pipeline | **80.9** | **86.1** | **67.4** |

On unseen data MAG is level with a stack of dedicated encoders and rerankers run through the same pipeline, with
one model instead of three.

Two more collections outside the training data:

| Collection | Result |
|---|---|
| Company documents (EnterpriseRAG-Bench, 3.7M passages, 470 questions) | Recall@10 within 0.2 points of SAG2 without its agent (BM25 + Jev); no significant difference at recall@5 or @10. About 20 s per question, 20.3 GB peak GPU memory |
| Legal contracts (LegalBench-RAG) | Recall@8 40.0, against 28.6 for one bge search and 31.9 in the original paper |

### Speed and memory

One RTX 4090, one question at a time.

| Available to the caller | Seconds (mean) |
|---|---|
| Passages of the first search | 0.82 |
| Agent's evidence list | 3.56 |
| List after pool ranking | 5.37 |
| Final list | 7.28 |

| | Weights | Peak memory |
|---|---|---|
| **MAG, one engine** | 4.7 GiB | 13.7 GB |
| bge-m3 + bge-reranker + the same agent | 6.8 GiB | 17.2 GB |

## What makes it work: what each stage needs

In a chained multi-hop question, whether a passage is relevant depends on the entity the previous hop found, and the
question does not name it. Each stage gets that entity from a different place.

**Inside the search, the agent's query is enough.** Recall@10 of the agent's evidence list on the 1,000 MuSiQue test
questions, when only the search-time reranker changes:

| Reranker depth | Reads the question | Question + agent's query | Question + search state |
|---|---|---|---|
| 12 layers | 78.1 | 88.3 | 87.6 |
| 32 layers (full) | 84.9 | 91.4 | 91.8 |
| No reranker | 85.6 | | |
| **MAG: 12 layers, then 32 on the best 20** | | | **91.2** |

**When the results of all searches are ranked together, the search state is needed.** No single query stands for all
hops. Final recall@10 on the same questions:

| The final ranking reads | Recall@10 | All@10 |
|---|---|---|
| **Question + search state (MAG)** | **94.9** | **86.8** |
| Question only | 89.1 | 73.4 |

The judgment itself is shallow: a 12-layer filter with full-depth rescoring of 20 candidates matches full depth on all
100. This is why one model, read at three depths, can run the whole pipeline.

## How a query runs

| stage | what | model calls |
|---|---|---|
| first stage | z(MaxSim over the layer-4 states, first 128 dims) + 0.3·z(BM25) → 100 candidates per search | engine model `ret4` (layers 1-4) encodes the query; MaxSim over the packed passage vectors in the tool server (one GEMM per block, ~2 ms at 11.7k passages) |
| agent | up to 8 turns of search; relation chain prefilled each turn; evidence list built by the program | full model (MTP 3 speculative decoding) |
| search judge | layer-12 prefilter scores the 100, the full model rescores the best 20 | engine models `point12` (layer-12 exit) and `point`, through the plugin's batched `/mag/score` route |
| pool | wide pool (agent pool + BM25 of chain lines + one expansion round) scored pointwise under the chain | full model |
| repair | the model checks the top 5 for a missing hop and writes up to 3 queries; the best new hits join | full model |
| select | 4 greedy next-hop steps over the top 24 (2 permutations), fused with the pointwise scores | full model |


## Quick start

```bash
pip install -e .            # Python ≥ 3.10, CUDA GPU; tested with vllm 0.33.0, transformers 5.20.2, torch 2.14
```


The weights are downloaded from Hugging Face ([DeepLethe/MAG-4B](https://huggingface.co/DeepLethe/MAG-4B)) on first use.

### Command line

```bash
mag index ./my_docs ./my_index          # .txt/.md (split into ~120-word passages) or .jsonl ({"title","text"} per passage)
mag serve-models                        # start the vLLM engine on MAG_GPU (keep running)
mag search ./my_index "Who founded the company that makes ...?"     # prints each stage as it arrives
mag search ./my_index "..." --json      # the event stream as JSON lines
```

### Python

```python
from mag import Engine
eng = Engine("./my_index")                 # starts / attaches the models and opens the index
for e in eng.search("question", k=10):     # generator of events
    if e["type"] == "ranking":
        print(e["stage"], e["elapsed"], [p["title"] for p in e["ranked"][:3]])
final = eng.search_final("question")       # just the last ("done") event
```

Events: `start`, `turn` (one per agent turn: searches, hits, relation chain so far), `ranking` with `stage` =
`agent` → `pool` → `repair` → `final`, `done` (final list + per-stage seconds). Full schema: [API.md](API.md).

### HTTP API and web interface

```bash
mag serve --data ./mag_data --index my_index     # binds 127.0.0.1:MAG_PORT_BASE+3
```

The public side is the Rust gateway in [gateway/](gateway/README.md): it serves the file manager (local disk or
an S3-compatible object store) and the frontend, and forwards the rest of `/api/*` to `mag serve`.

- `mag_data/indexes/<name>/` holds the indexes (persisted; `POST /api/index` builds new ones there),
  `mag_data/history.sqlite` every past search with all streamed stages (`GET /api/history`, `/api/history/<id>`).
- `POST /api/search` streams Server-Sent Events; `?stream=0` returns the final JSON. See [API.md](API.md).
- One search runs at a time (one GPU); further searches queue (they get a `queued` event first).
- One index is open at a time; a search on another index reopens the tool server (~20 s, plus building the first-stage
  vectors the first time: a few seconds for small uploads, minutes for 10k+ passages).
- No authentication: keep it on 127.0.0.1 and reach it through an SSH tunnel
  (`ssh -L 9853:127.0.0.1:9853 user@server`, then open `http://localhost:9853`).

The web interface is in [web/](web/) (React, Vite): `cd web && npm install && npm run build`, then point the gateway
at `web/dist` (see [gateway/README.md](gateway/README.md)).

## Configuration

Set by environment variables (see `mag/config.py`):

| variable | what |
|---|---|
| `MAG_MODEL` | merged MAG weights, one set for every role including the layer-12 prefilter and the first-4-layer first stage (a Hugging Face id or a local path; default `DeepLethe/MAG-4B`) |
| `MAG_ENGINE` | `one` (default): one vLLM engine with the plugin in `mag/vllm_plugin`; `two`: the old layout with a second vLLM serving a 12-layer copy (`MAG_MODEL_L12`) and the first stage in torch |
| `MAG_LATE_CKPT` | first stage; default `MAG_MODEL|slice` (layer-4 state after the final norm, first 128 dims, no trained head) |
| `MAG_FIRST_STAGE` | `engine` (default): queries and passages encoded inside the vLLM engine; `torch`: in the tool server (a second copy of the first 4 layers) |
| `MAG_BASE` | base model id/path for the tokenizer (default `Qwen/Qwen3.5-4B`) |
| `MAG_GPU`, `MAG_PORT_BASE` | GPU index (default 0); first of four local ports (default 9600: engine, l12 (`two` only), tool server, API) |
| `MAG_WORK` | scratch dir (default `~/.cache/mag`) |

## Engine details

<details>
<summary>How one vLLM engine serves three depths</summary>

One engine, one copy of the weights: `vllm serve MAG_MODEL --served-model-name agent point list fix point12 ret4`
(fp8, MTP 3, memory share 0.48) with the `mag_exit` plugin loaded from `mag/vllm_plugin` (put on the engine's
`PYTHONPATH`; `VLLM_PLUGINS=mag_exit,mag_score`, `MAG_NOSPEC_BLOCKS=1`, `MAG_SWITCH_INTERVAL=0.0001`,
`MAG_SEGREGATE=1`, all set by `mag.engine`). `point12` requests stop at layer 12 (final norm + LM head on that state);
`ret4` requests run layers 1-4 and return the per-token read-out; the scheduler runs one request kind per step, so
cheap prefilter steps never pay for the full depth. The rest of a 24 GB card holds the passage vectors and the tool server.

The first-stage passage vectors are built by the engine the first time an index is opened and cached in
`INDEX/first_stage.pt` (packed layout). An index from an older release (`late_index.pt`, blocks of 16 passages) is
re-encoded on 5 passages at load: if it matches the current model it is converted (and saved as `first_stage.pt`),
otherwise it is ignored and rebuilt, with a `FIRST-STAGE-STALE` line in the tool server log. A file library's stored
vectors (`library.sqlite`) are checked the same way and re-encoded when they come from another model.

The stage code in `mag/_core` is the research code of the paper, unchanged except for configurable paths.

</details>

## Paper and model

- Model: https://huggingface.co/DeepLethe/MAG-4B
- Paper: [MAG: Unifying Retrieval, Reranking, and Search Planning through Shared Parameters](https://arxiv.org/abs/2612.37124)
- Contact: info@deeplethe.com

## Citation

```bibtex
@misc{yang2026mag,
  title         = {{MAG}: Unifying Retrieval, Reranking, and Search Planning through Shared Parameters},
  author        = {Dongxu Yang and Yuyu Luo and Youmin Chen and Ying Zhao and Xiaojian Liao},
  year          = {2026},
  eprint        = {2612.37124},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CL},
  url           = {https://arxiv.org/abs/2612.37124}
}
```

## License

Apache-2.0, see [LICENSE](LICENSE). The evaluation records carry their own terms, listed in
[evaluation/musique](evaluation/musique#license) and [evaluation/musique_dev](evaluation/musique_dev#license). The base model Qwen3.5-4B is released by its authors under Apache-2.0.
