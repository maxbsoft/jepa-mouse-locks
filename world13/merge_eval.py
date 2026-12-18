"""Merge sharded eval files of one run into a table: success / efficiency / imagination per planner and depth.

    python merge_eval.py runs/EXP-0003/s5
"""
import glob
import json
import sys
from collections import defaultdict

import numpy as np

rows = defaultdict(list)
for f in glob.glob(f"{sys.argv[1]}/eval_*of*.json"):
    for e in json.load(open(f))["episodes"]:
        rows[(e["kind"], e["depth"])].append(e)
order = ["oracle", "gcbc", "flat_cem", "flat_bfs", "hier"]
table = {}
print(f"{'planner':9s} | " + " | ".join(f"d{d}: succ  eff  imag" for d in range(4)))
for k in order:
    if not any(kk == k for kk, _ in rows):
        continue
    cells = []
    for d in range(4):
        r = rows[(k, d)]
        ok = [e for e in r if e["ok"]]
        succ = len(ok) / len(r) if r else float("nan")
        eff = np.mean([e["opt"] / max(1, e["steps"]) for e in ok]) if ok else float("nan")
        imag = np.median([e["calls"] for e in r]) if r else float("nan")
        table.setdefault(k, {})[d] = dict(n=len(r), success=succ, efficiency=eff, calls_median=imag)
        cells.append(f"{100 * succ:4.0f}% {100 * eff:4.0f} {imag:6.0f} (n={len(r)})")
    print(f"{k:9s} | " + " | ".join(cells))
json.dump(table, open(f"{sys.argv[1]}/eval_merged.json", "w"), indent=1, default=float)
