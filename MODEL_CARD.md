---
license: apache-2.0
base_model: Qwen/Qwen3.5-4B
language: [en]
library_name: transformers
pipeline_tag: text-generation
tags: [retrieval, rag, multi-hop, evidence-retrieval, agent, reranker, late-interaction]
datasets: [musique, hotpotqa, 2wikimultihopqa]
---

# MAG-4B

**The RAG pipeline inside one model.** MAG ("Model as RAG") returns ranked evidence passages for multi-hop questions.
One set of weights (Qwen3.5-4B with one merged adapter) does every step of the pipeline, read out at three depths:

| Depth | Role |
|---|---|
| layers 1–4 | first-stage retrieval: late interaction (MaxSim) over the layer-4 states, first 128 dimensions, no extra head, fused with BM25 |
| layers 1–12 | reranking: an early exit scores each candidate with a yes/no logit |
| all 32 layers | multi-turn search agent, full-depth rescoring, pool ranking, missing-hop repair and final selection |

There is no separate embedding model or reranker. Everything runs in one vLLM engine on one 24 GB GPU; the layer-4 and
layer-12 exits come from the vLLM plugin in the code repository.

Paper: [MAG: Unifying Retrieval, Reranking, and Search Planning through Shared Parameters](https://arxiv.org/abs/2612.37124)

Code, serving package and HTTP API: https://github.com/deeplethe/mag

## Intended use

Evidence retrieval for question answering over a document collection: given a question, return the passages a
downstream reader (a person or an LLM) needs. MAG ranks evidence; it does not write the final answer.

## Training

- Base: Qwen/Qwen3.5-4B (Apache-2.0). LoRA of rank 64 on the full-attention layers and all feed-forward layers, merged
  into the released weights.
- Three stages from a fresh adapter, each run to a fixed step with no checkpoint selection: 4,000 steps over relevance
  pairs, selection states, repair examples and search trajectories; 1,200 steps adding the current trajectory set; and
  1,200 joint steps that add the layer-12 exit and first-stage retrieval.
- Data: training splits of MuSiQue (CC BY 4.0), 2WikiMultihopQA (Apache-2.0) and HotpotQA (CC BY-SA 4.0). The search
  trajectories were produced on training questions by an earlier agent of ours and kept only when they recovered every
  gold passage.
- No evaluation or development question was used for training. Some gold passages of the evaluation sets occur in
  training as passages of other questions.

## Limitations

- English only; trained on Wikipedia-based multi-hop questions. Other languages are untested.
- The search agent sometimes stops one hop early or writes an incomplete relation chain, the main remaining source of
  error.
- The full pipeline needs a CUDA GPU with about 24 GB. At millions of passages the per-token vectors are kept in host
  memory behind an approximate index (see the code repository).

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
