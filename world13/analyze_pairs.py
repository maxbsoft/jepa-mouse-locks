"""Paired comparison hier vs flat_bfs on the same levels (EXP-0005). Exact McNemar on discordant pairs.

    python analyze_pairs.py ../../runs/EXP-0005
"""
import glob
import json
import sys
from collections import defaultdict
from math import comb

import numpy as np

root = sys.argv[1]
rows = defaultdict(dict)   # (model, depth, level) -> {kind: (ok, calls)}
for f in glob.glob(f"{root}/*/eval_0_*.json"):  # main exam only (eval-seed 0); mini-exams use other seeds
    model = f.split("/")[-2]
    for e in json.load(open(f))["episodes"]:
        rows[(model, e["depth"], e["level"])][e["kind"]] = (e["ok"], e["calls"])


def mcnemar(b, c):  # exact two-sided binomial test on discordant pairs
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)


out = {}
for d in (2, 3):
    pairs = [(v["hier"], v["flat_bfs"], m) for (m, dd, _), v in rows.items() if dd == d and "hier" in v and "flat_bfs" in v]
    h = np.array([p[0][0] for p in pairs]); f = np.array([p[1][0] for p in pairs])
    b, c = int(((h == 1) & (f == 0)).sum()), int(((h == 0) & (f == 1)).sum())
    ch = np.median([p[0][1] for p in pairs]); cf = np.median([p[1][1] for p in pairs])
    per = {}
    for m in sorted({p[2] for p in pairs}):
        pm = [p for p in pairs if p[2] == m]
        per[m] = (round(100 * np.mean([p[0][0] for p in pm])), round(100 * np.mean([p[1][0] for p in pm])))
    out[d] = dict(n=len(pairs), hier=float(h.mean()), flat_bfs=float(f.mean()), hier_only=b, flat_only=c,
                  p_mcnemar=mcnemar(b, c), calls_median_hier=float(ch), calls_median_flat=float(cf), per_model=per)
    print(f"d{d}: n={len(pairs)}  hier {100*h.mean():.0f}%  flat_bfs {100*f.mean():.0f}%  "
          f"(only hier {b}, only flat {c}, McNemar p={mcnemar(b, c):.4f})  imagination median {ch:.0f} vs {cf:.0f}")
    print("     per model (hier%, flat%):", per)
json.dump(out, open(f"{root}/pairs.json", "w"), indent=1)
