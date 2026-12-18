"""EXP-0007: world models on 64x64 ARC frames of mouse-locks. JEPA vs pixel prediction, wall noise on/off.

    python wm64.py train --arm jepa  --noise 1 --seed 0 --data data/train.npz --out runs/x
    python wm64.py eval  --out runs/x --test data/test.npz

Arms (same encoder / predictor sizes, same data):
  jepa   stage 0: masked prediction in latent space WITHOUT actions (clips of 4 frames, ~40% of 16x16-px blocks
         hidden, EMA teacher, light VICReg) -> encoder frozen -> stage 1: action predictor, latent multi-step loss.
  pixel  encoder + action predictor + pixel decoder trained together: predict the next frames' pixels
         (16-color cross-entropy), including the wall noise. The classic generative world model.
Then for both: frozen encoder + probes (where is the mouse: 169 tiles; which doors are open: 4 bits).
Evaluation (on held-out levels):
  calibration  one-step prediction error vs distance between neighbouring states (map region, HUD excluded)
  press_ok     after stepping on a button, is the predicted thought closer to "door toggled" than "not toggled"
  diag         replay the oracle route in imagination: does the imagined mouse end where the real one is
  exam         flat search in imagination (BFS with memory) to the cheese on new levels, 1..3 doors
"""

from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import rules
from rules import NC, T
from torch_render import TorchRenderer

DEV = "cuda" if torch.cuda.is_available() else "cpu"
NCOL, D, G = 16, 32, 16          # palette colors, latent channels, latent grid (16 x 16 patches of 4 x 4 px)
NACT = 5                         # 4 moves + RESET
MAP_ROWS = 14                    # latent rows 0..13 = map; rows 14-15 see the HUD (step bar leaks into row 14 via 3x3 convs)


def conv(i, o, k=3, s=1):
    return nn.Conv2d(i, o, k, stride=s, padding=k // 2 if s == 1 else 0)


def onehot(f):  # [B,64,64] long -> [B,16,64,64]
    return F.one_hot(f.clamp(0, NCOL - 1), NCOL).permute(0, 3, 1, 2).float()


class Enc(nn.Module):
    def __init__(s, mask_ch=False, w=64):
        super().__init__()
        s.mask_ch = mask_ch
        s.c1 = conv(NCOL + int(mask_ch), 32)
        s.c2 = conv(32, w, 4, 4)
        s.c3, s.c4 = conv(w, w), conv(w, D, 1)

    def forward(s, x):
        if s.mask_ch and x.shape[1] == NCOL:
            x = torch.cat([x, torch.zeros_like(x[:, :1])], 1)
        return s.c4(F.relu(s.c3(F.relu(s.c2(F.relu(s.c1(x)))))))


class GBlock(nn.Module):
    def __init__(s, cin, w):
        super().__init__()
        s.c1, s.c2 = conv(cin, w), conv(2 * w, w)

    def forward(s, x):
        h = F.relu(s.c1(x))
        return F.relu(s.c2(torch.cat([h, h.amax((2, 3), keepdim=True).expand_as(h)], 1)))


class Pred(nn.Module):
    """coord=True (v3): two coordinate maps as input. 5-px cells and 4-px walls do not align with the 4-px patch grid,
    so how a move shifts the mouse across patches depends on WHERE it is; a plain conv cannot know that."""

    def __init__(s, nin=NACT, w=96, coord=False):
        super().__init__()
        s.coord = coord
        s.b1, s.b2, s.b3, s.out = GBlock(D + nin + 2 * int(coord), w), GBlock(w, w), GBlock(w, w), conv(w, D, 1)

    def forward(s, z, a):
        u = F.one_hot(a.long(), NACT).float()[:, :, None, None].expand(-1, NACT, G, G)
        x = [z, u]
        if s.coord:
            g = torch.linspace(-1, 1, G, device=z.device)
            x += [g[None, None, :, None].expand(len(z), 1, G, G), g[None, None, None, :].expand(len(z), 1, G, G)]
        return z + s.out(s.b3(s.b2(s.b1(torch.cat(x, 1)))))


class Dec(nn.Module):  # latent [D,16,16] -> 16-color logits [16,64,64]
    def __init__(s, w=64):
        super().__init__()
        s.c1 = conv(D, w)
        s.up = nn.ConvTranspose2d(w, w, 4, stride=4)
        s.c2, s.c3 = conv(w, w), conv(w, NCOL, 1)

    def forward(s, z):
        return s.c3(F.relu(s.c2(F.relu(s.up(F.relu(s.c1(z)))))))


class Probes(nn.Module):
    def __init__(s):
        super().__init__()
        s.loc = nn.Sequential(conv(D, 32), nn.ReLU(), conv(32, 1, 1), nn.Flatten(), nn.Linear(G * G, T * T))
        s.door = nn.Sequential(conv(D, 32), nn.ReLU(), nn.AdaptiveMaxPool2d(1), nn.Flatten(), nn.Linear(32, NC))


def vicreg(z):
    std = torch.sqrt(z.var(0) + 1e-4)
    var = F.relu(1 - std).mean()
    x = z.permute(0, 2, 3, 1).reshape(-1, D)
    x = x - x.mean(0)
    cov = (x.T @ x) / (len(x) - 1)
    return var, ((cov - torch.diag(torch.diag(cov))) ** 2).sum() / D


def block_mask(n, nb=4, size=4):  # on the 64x64 picture: blocks of size*4 px (= size x size latent patches)
    m = torch.zeros(n, 1, G, G, device=DEV)
    r = torch.randint(0, G - size + 1, (n, nb), device=DEV)
    c = torch.randint(0, G - size + 1, (n, nb), device=DEV)
    ar = torch.arange(G, device=DEV)[None]
    for k in range(nb):
        mr = (ar >= r[:, k:k + 1]) & (ar < r[:, k:k + 1] + size)
        mc = (ar >= c[:, k:k + 1]) & (ar < c[:, k:k + 1] + size)
        m = torch.maximum(m, (mr[:, :, None] & mc[:, None, :]).float()[:, None])
    return F.interpolate(m, scale_factor=4, mode="nearest"), m  # pixel mask [n,1,64,64], latent mask [n,1,16,16]


# ----------------------------------------------------------------------------- data
class Data:
    def __init__(s, path, noise, max_levels=None):
        d = np.load(path)
        n = len(d["seed"]) if max_levels is None else min(max_levels, len(d["seed"]))
        s.levels = [rules.generate(int(d["seed"][i]), int(d["depth"][i])) for i in range(n)]
        s.R = TorchRenderer(s.levels, DEV)
        s.P = torch.tensor(d["pos"][:n], device=DEV).long()
        s.O = torch.tensor(d["opened"][:n], device=DEV)
        s.SL = torch.tensor(d["steps_left"][:n], device=DEV).long()
        s.LL = torch.tensor(d["lives_left"][:n], device=DEV).long()
        s.A = torch.tensor(d["act"][:n], device=DEV).long()
        s.EV = torch.tensor(d["event"][:n], device=DEV).long()
        s.L, s.S = s.A.shape
        s.noise = bool(noise)
        # replayed events: predictable surprises only (toggle 3, win 4, game over 6). Life lost (5) and RESET (7)
        # teleport the mouse to a start tile that the picture does not show: unpredictable, they are masked out.
        s.ev = torch.nonzero((s.EV == 3) | (s.EV == 4) | (s.EV == 6))  # [E,2] (level, t)

    def frames(s, li, t):
        return s.R.render(li, s.P[li, t], s.O[li, t], s.SL[li, t], s.LL[li, t], noise=s.noise)

    def sample(s, B, H, event_frac=0.0):
        li = torch.randint(s.L, (B,), device=DEV)
        t0 = torch.randint(s.S - H + 1, (B,), device=DEV)
        ne = int(B * event_frac)
        if ne and len(s.ev):  # replay of surprising events: windows that contain one
            e = s.ev[torch.randint(len(s.ev), (ne,), device=DEV)]
            li[:ne] = e[:, 0]
            t0[:ne] = (e[:, 1] - torch.randint(H, (ne,), device=DEV)).clamp(0, s.S - H)
        fr = torch.stack([s.frames(li, t0 + k) for k in range(H + 1)], 1)  # [B,H+1,64,64]
        act = torch.stack([s.A[li, t0 + k] for k in range(H)], 1)
        if H:
            ev = torch.stack([s.EV[li, t0 + k] for k in range(H)], 1)
            s.valid = torch.cumprod(((ev != 5) & (ev != 7)).float(), 1)  # [B,H]: 0 from the first teleport on
        return fr, act, li, t0


# ----------------------------------------------------------------------------- training
def train(a):
    out = Path(a.out)
    if (out / "model.pt").exists():
        raise SystemExit(f"{out}/model.pt exists, refusing to overwrite")
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(a.seed)
    data = Data(a.data, a.noise, a.max_levels)
    log = open(out / "train.log", "a")
    t_start = time.time()

    def say(m):
        print(m, flush=True)
        log.write(m + "\n")
        log.flush()

    say(f"data: {data.L} levels x {data.S} steps, noise={data.noise}, arm={a.arm}, device={DEV}")
    enc = Enc(mask_ch=a.arm == "jepa").to(DEV)
    pred = Pred(coord=bool(a.coord)).to(DEV)
    B, H = a.batch, 4

    if a.arm == "jepa" and a.enc_from:  # reuse a pretrained (stage 0) encoder, train only the action predictor
        enc.load_state_dict(torch.load(a.enc_from, map_location=DEV)["enc"])
        say(f"stage 0 skipped: encoder from {a.enc_from}")
    if a.arm == "jepa":
        # stage 0: masked latent prediction without actions
        Kc = 4
        tgt = copy.deepcopy(enc).eval()
        for p in tgt.parameters():
            p.requires_grad_(False)
        pp = nn.ModuleDict(dict(inp=conv(Kc * (D + 1), 128), b1=GBlock(128, 128), b2=GBlock(128, 128),
                                out=conv(128, Kc * D, 1))).to(DEV)
        params0 = [*enc.parameters(), *pp.parameters()]
        opt0 = torch.optim.AdamW(params0, lr=a.lr, weight_decay=1e-4)
        for it in range(0 if a.enc_from else a.steps0):
            fr, _, _, _ = data.sample(B, Kc - 1)  # actions not used
            x = onehot(fr.flatten(0, 1))
            mp, ml = block_mask(len(x))
            zc = enc(torch.cat([x * (1 - mp), mp], 1))
            with torch.no_grad():
                zt = tgt(x)
            h = F.relu(pp["inp"](torch.cat([zc, ml], 1).view(B, Kc * (D + 1), G, G)))
            zp = pp["out"](pp["b2"](pp["b1"](h))).view(B * Kc, D, G, G)
            lm = (((zp - zt) ** 2).sum(1, keepdim=True) * ml).sum() / (ml.sum() * D).clamp(min=1)
            var, cov = vicreg(zc)
            loss = lm + a.pt_vic * (var + 0.04 * cov)  # pt_vic 0 = pure EMA teacher, as in I-JEPA
            opt0.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params0, 1.0)
            opt0.step()
            with torch.no_grad():
                for pt, pe in zip(tgt.parameters(), enc.parameters()):
                    pt.mul_(0.996).add_(pe, alpha=0.004)
            if it % max(1, a.steps0 // 20) == 0 or it == a.steps0 - 1:
                say(f"[s0 {it:6d}] masked {lm.item():.4f} var {var.item():.3f} cov {cov.item():.3f}  {time.time() - t_start:.0f}s")
        if not a.enc_from:
            enc.load_state_dict(tgt.state_dict())
        enc.eval()
        for p in enc.parameters():
            p.requires_grad_(False)
        opt = torch.optim.AdamW(list(pred.parameters()), lr=a.lr, weight_decay=1e-4)
        for it in range(a.steps1):
            fr, act, _, _ = data.sample(B, H, a.event_frac)
            with torch.no_grad():
                z = enc(onehot(fr.flatten(0, 1))).view(B, H + 1, D, G, G)
            zh, lp, v = z[:, 0], 0.0, data.valid
            for k in range(H):
                zh = pred(zh, act[:, k])
                lp = lp + (((zh - z[:, k + 1]) ** 2).sum((1, 2, 3)) * v[:, k]).sum() / (D * v.sum().clamp(min=1))
            opt.zero_grad(set_to_none=True)
            lp.backward()
            torch.nn.utils.clip_grad_norm_(pred.parameters(), 1.0)
            opt.step()
            if it % max(1, a.steps1 // 20) == 0 or it == a.steps1 - 1:
                say(f"[s1 {it:6d}] pred {lp.item():.4f}  {time.time() - t_start:.0f}s")
    elif a.arm == "jepa_e2e":
        # v5 (exploration): the old-world recipe (EXP-0005) on 64x64: encoder and action predictor trained together,
        # latent multi-step loss with stop-grad targets, VICReg per (channel, tile), inverse dynamics (which action?).
        # No separation loss: with wall noise it would force the encoder to encode the noise.
        idm = nn.Sequential(conv(2 * D, 64), nn.ReLU(), nn.AdaptiveMaxPool2d(1), nn.Flatten(), nn.Linear(64, NACT)).to(DEV)
        params = [*enc.parameters(), *pred.parameters(), *idm.parameters()]
        opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=1e-4)
        n = a.steps0 + a.steps1
        for it in range(n):
            fr, act, _, _ = data.sample(B, H, a.event_frac)
            v = data.valid
            z = enc(onehot(fr.flatten(0, 1))).view(B, H + 1, D, G, G)
            zt = z.detach()
            zh, lp = z[:, 0], 0.0
            for k in range(H):
                zh = pred(zh, act[:, k])
                lp = lp + (((zh - zt[:, k + 1]) ** 2).sum((1, 2, 3)) * v[:, k]).sum() / (D * v.sum().clamp(min=1))
            var, cov = vicreg(z[:, 0])
            li = (F.cross_entropy(idm(torch.cat([z[:, 0], z[:, 1]], 1)), act[:, 0], reduction="none") * v[:, 0]).sum() \
                / v[:, 0].sum().clamp(min=1)
            loss = lp + var + 0.04 * cov + li
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            if it % max(1, n // 20) == 0 or it == n - 1:
                say(f"[e2e {it:6d}] pred {lp.item():.4f} var {var.item():.3f} idm {li.item():.3f}  {time.time() - t_start:.0f}s")
        enc.eval()
        for p in enc.parameters():
            p.requires_grad_(False)
    else:
        dec = Dec().to(DEV)
        params = [*enc.parameters(), *pred.parameters(), *dec.parameters()]
        opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=1e-4)
        for it in range(a.steps0 + a.steps1):  # same total number of steps as the jepa arm
            fr, act, _, _ = data.sample(B, H, a.event_frac)
            z0 = enc(onehot(fr[:, 0]))
            lrec = F.cross_entropy(dec(z0), fr[:, 0])
            zh, lp, v = z0, 0.0, data.valid
            for k in range(H):
                zh = pred(zh, act[:, k])
                ce = F.cross_entropy(dec(zh), fr[:, k + 1], reduction="none").mean((1, 2))
                lp = lp + (ce * v[:, k]).sum() / v.sum().clamp(min=1)
            loss = lrec + lp
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            n = a.steps0 + a.steps1
            if it % max(1, n // 20) == 0 or it == n - 1:
                say(f"[px {it:6d}] recon {lrec.item():.4f} next {lp.item():.4f}  {time.time() - t_start:.0f}s")
        enc.eval()
        for p in enc.parameters():
            p.requires_grad_(False)

    # stage 2 (both arms): probes on the frozen encoder
    pr = Probes().to(DEV)
    opt2 = torch.optim.AdamW(pr.parameters(), lr=a.lr, weight_decay=1e-4)
    for it in range(a.steps2):
        li = torch.randint(data.L, (B * 2,), device=DEV)
        t = torch.randint(data.S + 1, (B * 2,), device=DEV)
        with torch.no_grad():
            z = enc(onehot(data.frames(li, t)))
        ll = F.cross_entropy(pr.loc(z), data.P[li, t, 0] * T + data.P[li, t, 1])
        ld = F.binary_cross_entropy_with_logits(pr.door(z), data.O[li, t].float())
        opt2.zero_grad(set_to_none=True)
        (ll + ld).backward()
        opt2.step()
        if it % max(1, a.steps2 // 10) == 0 or it == a.steps2 - 1:
            say(f"[pr {it:6d}] loc {ll.item():.4f} door {ld.item():.4f}  {time.time() - t_start:.0f}s")
    extra = dict(dec=dec.state_dict()) if a.arm == "pixel" else {}
    torch.save(dict(enc=enc.state_dict(), pred=pred.state_dict(), probes=pr.state_dict(), args=vars(a), **extra),
               out / "model.pt")
    say(f"saved {out / 'model.pt'}  {time.time() - t_start:.0f}s")


# ----------------------------------------------------------------------------- evaluation
class Brain:
    def __init__(s, ck):
        a = ck["args"]
        s.enc, s.pred, s.pr = Enc(mask_ch=a["arm"] == "jepa").to(DEV), Pred(coord=bool(a.get("coord", 0))).to(DEV), Probes().to(DEV)
        s.enc.load_state_dict(ck["enc"])
        s.pred.load_state_dict(ck["pred"])
        s.pr.load_state_dict(ck["probes"])
        for m in (s.enc, s.pred, s.pr):
            m.eval()
        s.delta, s.calls = None, 0
        # a pixel world model imagines in pictures: predict -> decode the next frame -> encode it again
        s.dec = None
        if a["arm"] == "pixel" and "dec" in ck:
            s.dec = Dec().to(DEV)
            s.dec.load_state_dict(ck["dec"])
            s.dec.eval()

    def step(s, z, a):
        zp = s.pred(z, a)
        if s.dec is not None:
            zp = s.enc(onehot(s.dec(zp).argmax(1)))
        return zp

    def z(s, f):
        return s.enc(onehot(f))

    def P(s, z, a):
        s.calls += len(z)
        return s.step(z, a)

    def where(s, z):
        return s.pr.loc(z).argmax(1)

    @staticmethod
    def mapd(z1, z2):  # distance on the map part of the thought (the HUD row is ignored)
        return (z1[:, :, :MAP_ROWS] - z2[:, :, :MAP_ROWS]).flatten(1).norm(dim=1)

    def bfs(s, z0, goal_tile, max_depth=80, budget=3000):
        Z, parent, pact = z0[None], [-1], [-1]
        if s.where(Z).item() == goal_tile:
            return []
        frontier = torch.tensor([0], device=DEV)
        for _ in range(max_depth):
            zf = Z[frontier].repeat_interleave(4, 0)
            acts = torch.arange(4, device=DEV).repeat(len(frontier))
            zc = torch.cat([s.P(zf[i:i + 1024], acts[i:i + 1024]) for i in range(0, len(zf), 1024)])
            fc, fz = zc[:, :, :MAP_ROWS].flatten(1), Z[:, :, :MAP_ROWS].flatten(1)
            dmin = torch.cat([torch.cdist(fc[i:i + 1024], fz).min(1).values for i in range(0, len(fc), 1024)])
            cand = torch.nonzero(dmin > s.delta).flatten()
            keep, kl = [], []
            if len(cand):
                close = (torch.cdist(fc[cand], fc[cand]) <= s.delta).cpu().numpy()
                for j, i in enumerate(cand.tolist()):
                    if not kl or not close[j, kl].any():
                        keep.append(i)
                        kl.append(j)
            if not keep:
                return None
            kt = torch.tensor(keep, device=DEV)
            base = len(parent)
            for i in keep:
                parent.append(frontier[i // 4].item())
                pact.append(i % 4)
            Z = torch.cat([Z, zc[kt]])
            hit = torch.nonzero(s.where(zc[kt]) == goal_tile).flatten()
            if len(hit):
                n, path = base + hit[0].item(), []
                while parent[n] != -1:
                    path.append(pact[n])
                    n = parent[n]
                return path[::-1]
            frontier = torch.arange(base, len(parent), device=DEV)
            if len(parent) > budget:
                return None
        return None


@torch.no_grad()
def evaluate(a):
    out = Path(a.out)
    ck = torch.load(out / "model.pt", map_location=DEV)
    noise = bool(ck["args"]["noise"])
    b = Brain(ck)
    test = Data(a.test, noise, a.max_levels)
    res = {"imagines_in": "pictures" if b.dec is not None else "latent"}
    # calibration on held-out frames
    fr, act, li, t0 = test.sample(512, 1)
    z0, z1 = b.z(fr[:, 0]), b.z(fr[:, 1])
    moved = (test.P[li, t0] != test.P[li, t0 + 1]).any(1) & (act[:, 0] < 4)
    err = b.mapd(b.step(z0, act[:, 0]), z1)
    nd = b.mapd(z0, z1)[moved]
    res["cal"] = dict(pred_err_med=err.median().item(), pred_err_p95=err.quantile(.95).item(),
                      neigh_med=nd.median().item(), neigh_p05=nd.quantile(.05).item(),
                      loc_acc=(b.where(z1) == test.P[li, t0 + 1, 0] * T + test.P[li, t0 + 1, 1]).float().mean().item(),
                      door_acc=((b.pr.door(z1) > 0) == test.O[li, t0 + 1]).float().mean().item())
    b.delta = min(3 * res["cal"]["pred_err_p95"], 0.5 * res["cal"]["neigh_p05"])
    res["cal"]["delta"] = b.delta
    # press_ok: toggle events, prediction vs counterfactual "door did not change"
    ev = torch.nonzero(test.EV == 3)  # 3 = toggle
    ev = ev[torch.randperm(len(ev), device=DEV)[:512]]
    li, t = ev[:, 0], ev[:, 1]
    zt = b.z(test.frames(li, t))
    zp = b.step(zt, test.A[li, t])
    real = b.z(test.frames(li, t + 1))
    cf = b.z(test.R.render(li, test.P[li, t + 1], test.O[li, t], test.SL[li, t + 1], test.LL[li, t + 1], noise=noise))
    res["press_ok"] = (b.mapd(zp, real) < b.mapd(zp, cf)).float().mean().item()
    res["door_probe_after_press"] = ((b.pr.door(zp) > 0) == test.O[li, t + 1]).all(1).float().mean().item()
    print("cal", json.dumps(res["cal"]), "press_ok", res["press_ok"], flush=True)
    # diag + exam on held-out levels, 1..3 doors
    for d in (1, 2, 3):
        idx = [i for i, lv in enumerate(test.levels) if lv.depth == d][:a.n_eval]
        ok_end, ok_door, wins, calls, eff = [], [], [], [], []
        for i in idx:
            lv = test.levels[i]
            path = rules.oracle(lv)
            st = rules.initial_state(lv)
            lit = torch.tensor([i], device=DEV)

            def frame(st):
                return test.R.render(lit, torch.tensor([st["pos"]], device=DEV), torch.tensor([st["opened"]], device=DEV),
                                     torch.tensor([st["steps_left"]], device=DEV), torch.tensor([st["lives_left"]], device=DEV), noise=noise)

            z = b.z(frame(st))
            for act_ in path[:-1]:  # stop before the win animation state
                z = b.step(z, torch.tensor([act_], device=DEV))
                st = rules.play_step(lv, st, act_)
            ok_end.append(b.where(z).item() == st["pos"][0] * T + st["pos"][1])
            ok_door.append(bool(((b.pr.door(z)[0] > 0).cpu().numpy() == np.array(st["opened"])).all()))
            # exam: plan and act in the real world until win / game over
            st, b.calls, plan, expect = rules.initial_state(lv), 0, [], None
            goal = int(lv.cheese[0] * T + lv.cheese[1])
            for step in range(4 * lv.budget):
                z = b.z(frame(st))
                if not plan or (expect is not None and b.mapd(z, expect)[0] > b.delta):
                    plan = b.bfs(z[0], goal, budget=a.bfs_budget) or [int(np.random.randint(4))]
                act_ = plan.pop(0)
                expect = b.step(z, torch.tensor([act_], device=DEV)) if plan else None
                st = rules.play_step(lv, st, act_)
                if st["event"] in ("win", "game_over"):
                    break
                if st["event"] == "life_lost":
                    plan, expect = [], None
            wins.append(st["event"] == "win")
            calls.append(b.calls)
        res[f"d{d}"] = dict(n=len(idx), end_loc_ok=float(np.mean(ok_end)), end_door_ok=float(np.mean(ok_door)),
                            exam_win=float(np.mean(wins)), calls_median=float(np.median(calls)))
        print(f"d{d}: {res[f'd{d}']}", flush=True)
        (out / "eval.json").write_text(json.dumps(res, indent=1))  # partial results survive a crash
    print(json.dumps(res, indent=1), flush=True)
    (out / "eval.json").write_text(json.dumps(res, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["train", "eval"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--arm", choices=["jepa", "pixel", "jepa_e2e"], default="jepa")
    ap.add_argument("--noise", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--data", default="data/train.npz")
    ap.add_argument("--test", default="data/test.npz")
    ap.add_argument("--max-levels", type=int, default=None)
    ap.add_argument("--batch", type=int, default=48)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--steps0", type=int, default=12000)
    ap.add_argument("--steps1", type=int, default=12000)
    ap.add_argument("--steps2", type=int, default=6000)
    ap.add_argument("--n-eval", type=int, default=30)
    ap.add_argument("--bfs-budget", type=int, default=3000)
    ap.add_argument("--pt-vic", type=float, default=1.0)
    ap.add_argument("--event-frac", type=float, default=0.0)
    ap.add_argument("--coord", type=int, default=0)
    ap.add_argument("--enc-from", default="")
    a = ap.parse_args()
    train(a) if a.cmd == "train" else evaluate(a)


if __name__ == "__main__":
    main()
