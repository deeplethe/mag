"""Recompute the MuSiQue numbers of the MAG paper (arXiv:2612.37124) from the per-question records.

    python evaluate.py            # needs only numpy; runs in a few seconds

Passage lists are scored against the gold passages in questions.jsonl. Intervals are paired bootstrap
percentiles over questions (1,000 resamples, seed 0). The last column compares with the value printed in the paper.
"""
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
METRICS = ["R@1", "R@2", "R@5", "R@10", "All@10"]
failed = 0


def read(name):
    with open(HERE / name, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


QUESTIONS = read("questions.jsonl")
IDS = [q["id"] for q in QUESTIONS]
GOLD = {q["id"]: set(q["gold"]) for q in QUESTIONS}
IDX = np.random.default_rng(0).integers(0, len(IDS), (1000, len(IDS)))


def score(run, stage="final"):
    """Per-question metrics in percent, one row per question."""
    rows = {r["id"]: r[stage] for r in read(f"records/{run}.jsonl")}
    assert set(rows) == set(IDS), run
    out = []
    for i in IDS:
        gold, ranked = GOLD[i], rows[i]
        out.append([100 * len(gold & set(ranked[:k])) / len(gold) for k in (1, 2, 5, 10)]
                   + [100.0 * (gold <= set(ranked[:10]))])
    return np.array(out)


def interval(values, level):
    means = values[IDX].mean(1)
    return np.percentile(means, [50 - level / 2, 50 + level / 2], axis=0)


def compare(label, value, paper, digits=2):
    global failed
    ok = abs(value - paper) <= 0.5 * 10 ** -digits + 1e-6
    failed += not ok
    print(f"  {label:34s} {value:8.2f}   paper {paper:7.{digits}f}   {'ok' if ok else 'DIFFERS'}")


def difference(diff, level, paper, digits=2):
    lo, hi = interval(diff, level)
    for j, (d, a, b) in paper.items():
        compare(f"{METRICS[j]} difference", diff.mean(0)[j], d, digits)
        compare(f"{METRICS[j]} {level}% interval, low", lo[j], a, digits)
        compare(f"{METRICS[j]} {level}% interval, high", hi[j], b, digits)


def table(title, values, paper):
    print(title)
    for j, p in enumerate(paper):
        compare(METRICS[j], values.mean(0)[j], p, 1 if j == 4 else 2)


runs = [score("seed0_run1"), score("seed0_run2")]
mag = sum(runs) / 2
sag2 = np.array([[100 * r[m] for m in METRICS] for r in read("baseline/agentic_sag2.jsonl")])
assert [r["id"] for r in read("baseline/agentic_sag2.jsonl")] == IDS

table("Main table: MAG, mean of two runs", mag, [37.57, 70.72, 91.20, 94.85, 86.8])
table("Main table: Agentic SAG2, from its released records", sag2, [38.21, 71.99, 92.20, 95.39, 89.1])
print("Recall@10 of each run")
compare("run 1", runs[0].mean(0)[3], 94.82)
compare("run 2", runs[1].mean(0)[3], 94.88)
lo, hi = interval(mag, 95)
print("95% intervals of MAG")
for j, a, b in ((3, 94.0, 95.7), (4, 84.8, 88.8)):
    compare(f"{METRICS[j]} low", lo[j], a, 1)
    compare(f"{METRICS[j]} high", hi[j], b, 1)

for stage, title, paper in (("agent", "search agent", [36.60, 68.92, 87.14, 91.21, 78.5]),
                            ("pool", "+ pool ranking", [37.18, 69.78, 89.14, 93.68, 83.9]),
                            ("final", "+ repair, select", [37.57, 70.72, 91.20, 94.85, 86.8])):
    table(f"Stage table: {title}", (score("seed0_run1", stage) + score("seed0_run2", stage)) / 2, paper)

print("MAG minus Agentic SAG2: 90% intervals (two one-sided tests at 5%)")
difference(mag - sag2, 90, {0: (-0.63, -1.33, 0.03), 2: (-1.00, -1.90, -0.07), 3: (-0.55, -1.28, 0.19)})
print("MAG minus Agentic SAG2: 95% intervals")
difference(mag - sag2, 95, {1: (-1.3, -2.4, -0.1), 4: (-2.3, -4.3, -0.4)}, 1)

seeds = [mag, score("seed1"), score("seed2")]
print("Training seeds: recall@10")
compare("seed 1", seeds[1].mean(0)[3], 94.18)
compare("seed 2", seeds[2].mean(0)[3], 94.81)
print("Mean of three training seeds minus Agentic SAG2: 90% intervals over questions")
three = sum(seeds) / 3 - sag2
difference(three, 90, {0: (-0.44, -1.06, 0.12), 2: (-1.72, -2.53, -0.85), 3: (-0.78, -1.42, -0.13)})

# Not in the paper: the same differences for every metric, and with the training seeds resampled as well.
pick = np.random.default_rng(1).integers(0, 3, (1000, 3))
both = np.stack([(sum(seeds[s] for s in pick[k]) / 3 - sag2)[IDX[k]].mean(0) for k in range(1000)])
a, b = np.percentile(both, [5, 95], axis=0)
lo, hi = interval(three, 90)
print("For reference (not in the paper): 90% intervals, questions only | questions and seeds")
for j, m in enumerate(METRICS):
    print(f"  {m:8s} {three.mean(0)[j]:+6.2f}   [{lo[j]:+.2f}, {hi[j]:+.2f}]   [{a[j]:+.2f}, {b[j]:+.2f}]")

print("\nAll values match the paper." if not failed else f"\n{failed} value(s) differ from the paper.")
raise SystemExit(bool(failed))
