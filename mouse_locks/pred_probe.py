"""Why can't the 64x64 action predictor move the mouse? Train only a predictor on a frozen encoder, 1-step, map rows,
plain moves only, and report the error near the mouse vs the identity baseline. Variants via --lr / --width / --coord.

    python pred_probe.py --enc ../runs/jepa_n0/model.pt --data data/train.npz --lr 2e-3 --steps 3000
"""
import argparse
import time

import torch

import wm64
from wm64 import DEV, Brain, Data, Pred

ap = argparse.ArgumentParser()
ap.add_argument("--enc", required=True)
ap.add_argument("--data", default="data/train.npz")
ap.add_argument("--lr", type=float, default=2e-3)
ap.add_argument("--width", type=int, default=96)
ap.add_argument("--coord", type=int, default=1)
ap.add_argument("--steps", type=int, default=3000)
ap.add_argument("--batch", type=int, default=128)
a = ap.parse_args()
b = Brain(torch.load(a.enc, map_location=DEV))
d = Data(a.data, noise=False, max_levels=8000)
pred = Pred(w=a.width, coord=bool(a.coord)).to(DEV)
opt = torch.optim.Adam(pred.parameters(), lr=a.lr)
t0 = time.time()


def batch(n):
    fr, act, li, t = d.sample(n, 1)
    m = (d.EV[li, t] == 0)
    with torch.no_grad():
        return b.z(fr[m, 0]), b.z(fr[m, 1]), act[m, 0]


for it in range(a.steps + 1):
    z0, z1, ac = batch(a.batch)
    zp = pred(z0, ac)
    loss = ((zp - z1)[:, :, :wm64.MAP_ROWS] ** 2).sum((1, 2, 3)).mean()
    opt.zero_grad()
    loss.backward()
    opt.step()
    if it % 500 == 0:
        with torch.no_grad():
            z0, z1, ac = batch(512)
            zp = pred(z0, ac)
            c = (z1 - z0).norm(dim=1)[:, :wm64.MAP_ROWS]
            e = (zp - z1).norm(dim=1)[:, :wm64.MAP_ROWS]
            near = c > 0.5 * c.flatten(1).amax(1)[:, None, None]
            print(f"lr {a.lr} w {a.width} coord {a.coord} it {it:5d}: near mouse change {c[near].mean():.2f} "
                  f"error {e[near].mean():.2f} | elsewhere {c[~near].mean():.3f} / {e[~near].mean():.3f}  {time.time() - t0:.0f}s",
                  flush=True)
