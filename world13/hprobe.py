"""Where does the strategy layer go wrong? On depth-1 test levels, from the start:
  reach: P(cheese) with the door closed (should be low), P(button) (high if button is in the start part)
  jump to the button, then reach from the IMAGINED latent: P(cheese) should now be high
  jump quality: distance of jump(z, button) to the true latent after walking there, vs door-closed counterfactual
  strategy: does the plan visit the button before the cheese?

    python hprobe.py --out runs/EXP-0003/s5
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from lhj import DEV, T, Brain, landmarks_of, tmap
from locks_env import NC, TorchLevels, make_levels

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--n", type=int, default=50)
a = ap.parse_args()
b = Brain(torch.load(Path(a.out) / "model.pt", map_location=DEV))
lv = make_levels(777_000, a.n * 4)
tl = TorchLevels(lv, DEV)
R = []
with torch.no_grad():
    for li in range(len(lv["depth"])):
        if lv["depth"][li] != 1:
            continue
        lit = torch.tensor([li], device=DEV)
        start = torch.tensor(lv["start"][li][None], device=DEV)
        closed = torch.zeros(1, NC, dtype=torch.bool, device=DEV)
        obs = tl.render(lit, start, closed)
        z = b.enc(obs)
        btn = np.argwhere(lv["btn"][li] >= 0)[0]
        col = lv["btn"][li][tuple(btn)]
        ch = lv["cheese"][li]
        cheese_t, btn_t = int(ch[0] * T + ch[1]), int(btn[0] * T + btn[1])
        p0 = torch.sigmoid(b.reach(z))[0].flatten()
        zj = b.jump(z, tmap(torch.tensor(btn[None], device=DEV)))
        p1 = torch.sigmoid(b.reach(zj))[0].flatten()
        opened = closed.clone()
        opened[0, col] = True
        z_true = b.enc(tl.render(lit, torch.tensor(btn[None], device=DEV), opened))
        z_cf = b.enc(tl.render(lit, torch.tensor(btn[None], device=DEV), closed))
        p_true = torch.sigmoid(b.reach(z_true))[0].flatten()
        plan = b.strategy(z[0], int(start[0, 0] * T + start[0, 1]), cheese_t, landmarks_of(obs))
        R.append(dict(
            reach_cheese_closed=p0[cheese_t].item(), reach_button=p0[btn_t].item(),
            reach_cheese_after_jump=p1[cheese_t].item(), reach_cheese_true_open=p_true[cheese_t].item(),
            jump_err=(zj[0] - z_true[0]).norm().item(), jump_to_closed=(zj[0] - z_cf[0]).norm().item(),
            jump_where_ok=int(b.where(zj).item() == btn_t),
            plan_found=plan is not None, plan_has_button_first=bool(plan and btn_t in plan and plan.index(btn_t) < len(plan) - 1),
            plan_len=len(plan) if plan else 0))
out = {k: float(np.mean([r[k] for r in R])) for k in R[0]}
out["delta"] = b.delta
out["frac_reach_button_gt_tau"] = float(np.mean([r["reach_button"] > 0.05 for r in R]))
out["frac_cheese_closed_gt_tau"] = float(np.mean([r["reach_cheese_closed"] > 0.05 for r in R]))
out["frac_cheese_after_jump_gt_tau"] = float(np.mean([r["reach_cheese_after_jump"] > 0.05 for r in R]))
out["frac_jump_closer_to_open"] = float(np.mean([r["jump_err"] < r["jump_to_closed"] for r in R]))
print(json.dumps(out, indent=1))
(Path(a.out) / "hprobe.json").write_text(json.dumps(out, indent=1))
