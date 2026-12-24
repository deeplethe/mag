# MAG: per-question evaluation records

Records behind the MuSiQue comparison in *MAG: Unifying Retrieval, Reranking, and Search Planning through Shared Parameters* ([arXiv:2612.37124](https://arxiv.org/abs/2612.37124)). They cover the 1,000 test questions.

```bash
cd evaluation/musique
pip install numpy
python evaluate.py
```

The script recomputes the main table's MAG and Agentic SAG2 rows, the recall after each stage, the paired differences with their intervals, and the training-seed results. It prints each value next to the one in the paper.

## Files

| File | Content |
|---|---|
| `questions.jsonl` | question id, number of hops, gold passages |
| `records/seed0_run1.jsonl`, `seed0_run2.jsonl` | the released model, two inference runs |
| `records/seed1.jsonl`, `seed2.jsonl` | the final training stage repeated with two other seeds, one run each |
| `baseline/agentic_sag2.jsonl` | per-question metrics copied from the records released with Agentic SAG2 |

Each line of a record file is one question:

| Field | Meaning |
|---|---|
| `id` | MuSiQue question id |
| `searches` | the agent's search queries, one list per turn |
| `agent` | the agent's evidence list, best first (empty if it gave none) |
| `pool`, `pool_scores` | all retrieved passages ranked together, with the model's scores |
| `final` | the final list, after repair and selection |

Passages are numbered from 0 in the order of `musique_corpus.json` (11,656 passages) from the [HippoRAG 2](https://github.com/OSU-NLP-Group/HippoRAG) benchmark. Question ids are those of MuSiQue. The text of questions and passages is not repeated here.

## Scope

The records cover MuSiQue only. The other datasets, the ablations and the timing runs are not included, nor is the code that ran the evaluation. Repeating inference gives slightly different lists, as the two runs of seed 0 show.

## Sources

Questions and gold labels derive from [MuSiQue](https://github.com/StonyBrookNLP/musique) (CC BY 4.0). The baseline metrics come from [SAG-Benchmark](https://github.com/Zleap-AI/SAG-Benchmark) (MIT, Copyright (c) 2026 Zleap Team; see `baseline/LICENSE`).

## License

`evaluate.py` is under the repository's Apache-2.0 license. The files in `records/` and `questions.jsonl` are under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). `baseline/agentic_sag2.jsonl` stays under the MIT license of its source.
