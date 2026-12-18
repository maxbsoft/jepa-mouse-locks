"""Why does flat_bfs fail behind doors? Replay the ORACLE route in imagination and compare with reality.

    python diag.py --out runs/EXP-0003/s0
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from lhj import DEV, T, Brain, amap
from locks_env import NC, TorchLevels, make_levels, oracle_path, step_np

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--n", type=int, default=60)
a = ap.parse_args()
ck = torch.load(Path(a.out) / "model.pt", map_location=DEV)
b = Brain(ck)
lv = make_levels(777_000, a.n * 4)
tl = TorchLevels(lv, DEV)
rows, door_sig, press = [], [], []
with torch.no_grad():
    for li in range(len(lv["depth"])):
        lv1 = {k: v[li] for k, v in lv.items()}
        if lv1["depth"] == 0:
            continue
        one = {k: v[None] for k, v in lv1.items()}
        acts = oracle_path(lv1, lv1["start"])
        pos, op = np.array(lv1["start"])[None], np.zeros((1, NC), bool)
        lit = torch.tensor([li], device=DEV)

        def enc(p, o):
            return b.enc(tl.render(lit, torch.tensor(p, device=DEV), torch.tensor(o, device=DEV)))

        z_im = enc(pos, op)
        errs, locok = [], []
        for t, act in enumerate(acts):
            z_true_prev = enc(pos, op)
            op_prev = op.copy()
            pos, op = step_np(one, pos, op, np.array([act]))
            z_true = enc(pos, op)
            z_im = b.pred(z_im, amap(torch.tensor([act], device=DEV)))
            errs.append((z_im - z_true).norm().item())
            locok.append(int(b.where(z_im).item() == pos[0, 0] * T + pos[0, 1]))
            if (op != op_prev).any():  # a button was just pressed
                z_closed = enc(pos, op_prev)  # same position, door NOT opened
                door_sig.append((z_true - z_closed).norm().item())
                one_step = b.pred(z_true_prev, amap(torch.tensor([act], device=DEV)))
                press.append(dict(to_open=(one_step - z_true).norm().item(),
                                  to_closed=(one_step - z_closed).norm().item()))
        rows.append(dict(depth=int(lv1["depth"]), L=len(acts), err=errs, loc=locok))

out = dict(delta=b.delta)
out["door_signal_median"] = float(np.median(door_sig))
out["press_one_step"] = dict(
    open_closer=float(np.mean([p["to_open"] < p["to_closed"] for p in press])),
    to_open_median=float(np.median([p["to_open"] for p in press])),
    to_closed_median=float(np.median([p["to_closed"] for p in press])))
for d in (1, 2, 3):
    r = [x for x in rows if x["depth"] == d]
    out[f"d{d}"] = dict(
        route_len=float(np.mean([x["L"] for x in r])),
        end_loc_ok=float(np.mean([x["loc"][-1] for x in r])),
        all_loc_ok=float(np.mean([all(x["loc"]) for x in r])),
        err_at=[float(np.median([x["err"][k] for x in r if len(x["err"]) > k])) for k in (0, 4, 9, 19, 29, 39)])
print(json.dumps(out, indent=1))
(Path(a.out) / "diag.json").write_text(json.dumps(out, indent=1))
