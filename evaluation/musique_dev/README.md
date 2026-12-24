# MAG: the MuSiQue development set

The 598 questions and 11,656 passages used as the development set in *MAG: Unifying Retrieval, Reranking, and Search Planning through Shared Parameters* ([arXiv:2612.37124](https://arxiv.org/abs/2612.37124)).

## Files

| File | Content |
|---|---|
| `questions.jsonl` | `id` (MuSiQue question id), `question`, `answer`, `hops`, `gold` (gold passages) |
| `corpus.jsonl` | one passage per line, `title` and `text`; `gold` counts lines from 0 |
| `build.py` | rebuilds both files from the original data (standard library only) |

## How it was built

- **Source.** The development split of MuSiQue-Answerable v1.0 (2,417 questions). The 1,000 test questions, those released with HippoRAG 2, come from the same split. They are excluded, as are questions with the same text as a test question and repeats, which leaves 1,411.
- **Questions.** All 238 remaining four-hop questions, and random samples of 200 three-hop and 160 two-hop questions. Four-hop questions are therefore over-represented compared with the test set (238 of 598, against 166 of 1,000).
- **Corpus.** The 6,480 distinct paragraphs of these questions, then random paragraphs of the other remaining questions until the corpus has 11,656 passages, the size of the test corpus.

```bash
python build.py --musique-dev musique_ans_v1.0_dev.jsonl --test musique.json --out rebuilt
```

`musique_ans_v1.0_dev.jsonl` comes from [MuSiQue](https://github.com/StonyBrookNLP/musique) and `musique.json` from the [HippoRAG 2](https://github.com/OSU-NLP-Group/HippoRAG) benchmark. The seed is fixed, so the output is the same as the files here.

## Overlap with the test set

No question is shared. The two sets are not independent, though: 528 of the 598 questions share a single-hop sub-question with some test question, and the two corpora have 4,651 passages in common.

## License

Questions, answers and passages come from MuSiQue ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)); the passages are excerpts from Wikipedia. `build.py` is under Apache-2.0.
