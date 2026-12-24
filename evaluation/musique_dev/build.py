"""Rebuild the MuSiQue development set used for MAG (598 questions, 11,656 passages).

    python build.py --musique-dev musique_ans_v1.0_dev.jsonl --test musique.json --out rebuilt

--musique-dev  the development split of MuSiQue-Answerable, v1.0
--test         the 1,000 test questions, musique.json of the HippoRAG 2 benchmark

Questions: every four-hop question of the split that is not a test question, plus 200 three-hop and 160 two-hop
ones drawn at random. Corpus: all paragraphs of these questions, then random paragraphs of the other unused
questions until it has 11,656 passages, the size of the test corpus. Standard library only; fixed seed.
"""
import argparse
import collections
import json
import pathlib
import random
import re

SEED, SIZE = 21, 11656


def norm(s):
    return " ".join(re.sub(r"[^\w ]", " ", s.lower()).split())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--musique-dev", required=True)
    ap.add_argument("--test", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    random.seed(SEED)
    with open(a.musique_dev, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]
    with open(a.test, encoding="utf-8") as f:
        test = json.load(f)
    test_ids, test_texts = {r["id"] for r in test}, {norm(r["question"]) for r in test}

    unused, seen = [], set()
    for r in rows:   # drop the test questions, questions with the same text, and repeats
        k = norm(r["question"])
        if r["id"] in test_ids or k in test_texts or k in seen:
            continue
        seen.add(k)
        unused.append(r)
    by = collections.defaultdict(list)
    for r in unused:
        by[r["id"][:4]].append(r)
    picked = by["4hop"] + random.sample(by["3hop"], 200) + random.sample(by["2hop"], 160)
    random.shuffle(picked)

    number, corpus = {}, []

    def add(p):
        key = p["title"] + ": " + p["paragraph_text"]
        if key not in number:
            number[key] = len(corpus)
            corpus.append({"title": p["title"], "text": p["paragraph_text"]})
        return number[key]

    questions = []
    for r in picked:
        gold = []
        for p in r["paragraphs"]:
            i = add(p)
            if p["is_supporting"] and i not in gold:
                gold.append(i)
        questions.append({"id": r["id"], "question": r["question"], "answer": r["answer"], "hops": int(r["id"][0]), "gold": gold})
    fill = [p for r in unused for p in r["paragraphs"]]
    random.shuffle(fill)
    for p in fill:
        if len(corpus) >= SIZE:
            break
        add(p)

    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for name, items in (("questions.jsonl", questions), ("corpus.jsonl", corpus)):
        with open(out / name, "w", encoding="utf-8", newline="\n") as f:
            f.writelines(json.dumps(x, ensure_ascii=False) + "\n" for x in items)
    print(len(questions), "questions,", len(corpus), "passages")


if __name__ == "__main__":
    main()
