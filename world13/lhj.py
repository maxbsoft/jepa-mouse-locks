"""EXP-0003: does a JEPA world model plan subgoals ("press the button first") and does hierarchy help?

    python lhj.py train --out runs/EXP-0003/s0 --seed 0 [--smoke]
    python lhj.py eval  --out runs/EXP-0003/s0 [--smoke]

Models (all learned from persistent random walks on thousands of levels, never from the rules):
  enc   picture -> spatial latent z [D,T,T]
  pred  low level:  (z, action) -> z after one step                  (JEPA, VICReg + multi-step + IDM)
  loc   probe: where am I in z (used only to check "did I arrive at tile B")
  jump  high level: (z, target tile B) -> z when I first arrive at B  (jumpy JEPA, frozen enc)
  reach high level: z -> P(I can get to each tile within K steps)     (frozen enc)
  gcbc  model-free baseline: (picture, goal picture) -> action        (hindsight relabeling)

Planners on NEW levels, goal = picture "mouse on the cheese":
  oracle    true rules + BFS (upper bound)
  gcbc      no model, habit only
  flat_cem  imagination with the step model, CEM toward the goal latent (what JEPA planning papers do)
  flat_bfs  imagination with the step model, exhaustive search with memory, up to 80 steps deep
  hier      strategy with jump/reach over landmarks (buttons, passages, cheese), tactics with the step model
"""

from __future__ import annotations

import argparse
import heapq
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from locks_env import (CH_AGENT, CH_BTN, CH_CHEESE, CH_DOOR, CH_WALL, MOVES, NC, NCH, T, TorchLevels,
                       make_levels, oracle_path, random_walks, step_np)

DEV = "cuda" if torch.cuda.is_available() else "cpu"
D = 16      # latent channels per tile
K = 24      # reach / jump horizon in steps


# ----------------------------------------------------------------------------- networks
def conv(i, o, k=3):
    return nn.Conv2d(i, o, k, padding=k // 2)


class Enc(nn.Module):
    def __init__(s, w=32, mask_ch=False):
        super().__init__()
        s.mask_ch = mask_ch  # EXP-0006: an extra input channel "this tile is hidden" for masked pretraining
        s.c1, s.c2, s.c3 = conv(NCH + int(mask_ch), w), conv(w, w), conv(w, D, 1)

    def forward(s, x):
        if s.mask_ch and x.shape[1] == NCH:  # normal use: nothing is hidden
            x = torch.cat([x, torch.zeros_like(x[:, :1])], 1)
        return s.c3(F.relu(s.c2(F.relu(s.c1(x)))))


def block_mask(n, nb=5, size=4):
    """[n,1,T,T] with 1 = hidden: union of nb random size x size blocks (~40% of the tiles)."""
    m = torch.zeros(n, 1, T, T, device=DEV)
    r = torch.randint(0, T - size + 1, (n, nb), device=DEV)
    c = torch.randint(0, T - size + 1, (n, nb), device=DEV)
    ar = torch.arange(T, device=DEV)[None]
    for k in range(nb):
        mr = (ar >= r[:, k:k + 1]) & (ar < r[:, k:k + 1] + size)
        mc = (ar >= c[:, k:k + 1]) & (ar < c[:, k:k + 1] + size)
        m = torch.maximum(m, (mr[:, :, None] & mc[:, None, :]).float()[:, None])
    return m


class GBlock(nn.Module):
    """3x3 conv + global max-pool broadcast: lets a button press change a door far away."""

    def __init__(s, cin, w):
        super().__init__()
        s.c1, s.c2 = conv(cin, w), conv(2 * w, w)

    def forward(s, x):
        h = F.relu(s.c1(x))
        g = h.amax((2, 3), keepdim=True).expand_as(h)
        return F.relu(s.c2(torch.cat([h, g], 1)))


class Pred(nn.Module):
    """z + delta(z, conditioning maps). Used for the step model (4 action maps) and the jump model (1 target map)."""

    def __init__(s, nin, w=64):
        super().__init__()
        s.b1, s.b2, s.out = GBlock(D + nin, w), GBlock(w, w), conv(w, D, 1)

    def forward(s, z, u):
        return z + s.out(s.b2(s.b1(torch.cat([z, u], 1))))


class Recur(nn.Module):
    """Weight-tied conv iterated n times (learned flood fill, VIN-style)."""

    def __init__(s, cin, w=48, n=20):
        super().__init__()
        s.inp, s.rec, s.n = conv(cin, w), conv(2 * w, w), n

    def forward(s, x):
        e = F.relu(s.inp(x))
        h = e
        for _ in range(s.n):
            h = F.relu(s.rec(torch.cat([h, e], 1)))
        return h


class Reach(nn.Module):
    def __init__(s):
        super().__init__()
        s.r, s.out = Recur(D), conv(48, 1, 1)

    def forward(s, z):
        return s.out(s.r(z))[:, 0]  # logits [B,T,T]


class Policy(nn.Module):
    """Model-free goal-conditioned policy, same flood-fill backbone, read out at the agent's tile."""

    def __init__(s):
        super().__init__()
        s.r, s.out = Recur(2 * NCH), nn.Linear(48, 4)

    def forward(s, obs, goal):
        h = s.r(torch.cat([obs, goal], 1))
        a = obs[:, CH_AGENT].flatten(1).argmax(1)
        feat = h.flatten(2)[torch.arange(len(a), device=a.device), :, a]
        return s.out(feat)


def amap(a):  # action -> 4 broadcast one-hot maps
    return F.one_hot(a.long(), 4).float()[:, :, None, None].expand(-1, 4, T, T)


def tmap(tile):  # target tile [B,2] -> one-hot map [B,1,T,T]
    m = torch.zeros(len(tile), 1, T, T, device=tile.device)
    m[torch.arange(len(tile)), 0, tile[:, 0], tile[:, 1]] = 1
    return m


# ----------------------------------------------------------------------------- data
class Walks:
    def __init__(s, n_levels, steps, seed, diverse=False):
        lv = make_levels(seed, n_levels)
        P, O, A = random_walks(lv, steps, seed + 1, diverse=diverse)
        s.lv = TorchLevels(lv, DEV)
        s.P = torch.as_tensor(P, device=DEV).long()
        s.O = torch.as_tensor(O, device=DEV)
        s.A = torch.as_tensor(A, device=DEV).long()
        s.L, s.S = A.shape
        s.depth = lv["depth"]
        # "surprising" moments: something other than the mouse changed (a door opened) at step t -> t+1
        ev = np.argwhere((O[:, 1:] != O[:, :-1]).any(2))
        s.ev = torch.as_tensor(ev, device=DEV).long()  # [E,2] (level, t)

    def obs(s, li, t):
        return s.lv.render(li, s.P[li, t], s.O[li, t])

    def sample(s, B, H, event_frac=0.0):
        li = torch.randint(s.L, (B,), device=DEV)
        t0 = torch.randint(s.S - H + 1, (B,), device=DEV)
        ne = int(B * event_frac) if len(s.ev) else 0
        if ne:  # replay of surprising events: windows that contain a door opening
            e = s.ev[torch.randint(len(s.ev), (ne,), device=DEV)]
            li[:ne] = e[:, 0]
            t0[:ne] = (e[:, 1] - torch.randint(H, (ne,), device=DEV)).clamp(0, s.S - H)
        obs = torch.stack([s.obs(li, t0 + k) for k in range(H + 1)], 1)
        act = torch.stack([s.A[li, t0 + k] for k in range(H)], 1)
        return obs, act


def vicreg(z):
    # variance hinge per (channel, tile) across the batch: inside rooms only the mouse, buttons and cheese vary,
    # so the encoder cannot satisfy it while ignoring the mouse (pooling over tiles let walls do the job)
    std = torch.sqrt(z.var(0) + 1e-4)
    var = F.relu(1 - std).mean()
    x = z.permute(0, 2, 3, 1).reshape(-1, D)
    x = x - x.mean(0)
    cov = (x.T @ x) / (len(x) - 1)
    off = cov - torch.diag(torch.diag(cov))
    return var, (off ** 2).sum() / D


# ----------------------------------------------------------------------------- training
def train(a):
    out = Path(a.out)
    if (out / "model.pt").exists():  # s0 lost its model to a zombie run writing into the same folder
        raise SystemExit(f"{out}/model.pt exists - refusing to overwrite, pick a new --out")
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(a.seed)
    sm = a.smoke
    data = Walks(200 if sm else a.levels, 60 if sm else a.walk, seed=10_000 + a.seed, diverse=a.diverse_starts)
    enc, pred = Enc(mask_ch=a.pretrain == "mask").to(DEV), Pred(4).to(DEV)
    if a.stage2_from:  # reuse a trained step model, retrain only stage 2
        ck0 = torch.load(a.stage2_from, map_location=DEV)
        enc.load_state_dict(ck0["enc"])
        pred.load_state_dict(ck0["pred"])
    idm_c, idm_l = conv(2 * D, 32).to(DEV), nn.Linear(32, 4).to(DEV)  # sees z_t and z_t+1 side by side
    params1 = [*enc.parameters(), *pred.parameters(), *idm_c.parameters(), *idm_l.parameters()]
    opt = torch.optim.AdamW(params1, lr=a.lr, weight_decay=1e-4)
    log = open(out / "train.log", "a")
    H, B = 4, (16 if sm else a.batch)
    n1 = 0 if a.stage2_from else (30 if sm else a.steps)
    t_start = time.time()

    def say(msg):
        print(msg, flush=True)
        log.write(msg + "\n")
        log.flush()

    # stage 0 (EXP-0006, --pretrain mask): V-JEPA-lite WITHOUT actions. Clips of 4 frames, ~40% of tiles hidden in
    # every frame; the context encoder sees the visible tiles, a predictor over the whole clip guesses the teacher's
    # thoughts about the hidden ones. Teacher = EMA copy of the encoder. To fill a hidden door in frame 2 the model
    # has to notice the mouse standing on the button: the button rule can be learned from watching alone.
    if a.pretrain == "mask" and not a.stage2_from:
        import copy
        Kc = 4
        tgt = copy.deepcopy(enc).eval()
        for p in tgt.parameters():
            p.requires_grad_(False)
        pp = nn.ModuleDict(dict(inp=conv(Kc * (D + 1), 96), b1=GBlock(96, 96), b2=GBlock(96, 96),
                                out=conv(96, Kc * D, 1))).to(DEV)
        params0 = [*enc.parameters(), *pp.parameters()]
        opt0 = torch.optim.AdamW(params0, lr=a.lr, weight_decay=1e-4)
        n0 = 30 if sm else a.steps0
        for it in range(n0):
            obs, _ = data.sample(B, Kc - 1, a.event_frac)  # actions are returned but NOT used
            x = obs.flatten(0, 1)
            m = block_mask(len(x))
            zc = enc(torch.cat([x * (1 - m), m], 1))
            with torch.no_grad():
                zt0 = tgt(x)
            h = F.relu(pp["inp"](torch.cat([zc, m], 1).view(B, Kc * (D + 1), T, T)))
            zp = pp["out"](pp["b2"](pp["b1"](h))).view(B * Kc, D, T, T)
            lm = (((zp - zt0) ** 2).sum(1, keepdim=True) * m).sum() / (m.sum() * D).clamp(min=1)
            var, cov = vicreg(zc)
            loss = lm + a.pt_vic * (var + 0.04 * cov)
            opt0.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params0, 1.0)
            opt0.step()
            with torch.no_grad():
                for pt, pe in zip(tgt.parameters(), enc.parameters()):
                    pt.mul_(0.996).add_(pe, alpha=0.004)
            if it % max(1, n0 // 20) == 0 or it == n0 - 1:
                say(f"[s0 {it:6d}] masked {lm.item():.4f} var {var.item():.3f} cov {cov.item():.3f}  {time.time() - t_start:.0f}s")
        enc.load_state_dict(tgt.state_dict())  # keep the teacher (full-view, smooth) as the encoder

    frozen = bool(a.pretrain)  # V-JEPA 2-AC style: the encoder is frozen, only the action predictor learns
    if frozen:
        enc.eval()
        for p in enc.parameters():
            p.requires_grad_(False)
        params1 = list(pred.parameters())
        opt = torch.optim.AdamW(params1, lr=a.lr, weight_decay=1e-4)

    # stage 1: low-level JEPA (action-conditioned step predictor)
    for it in range(n1):
        obs, act = data.sample(B, H, a.event_frac)
        if frozen:
            with torch.no_grad():
                z = enc(obs.flatten(0, 1)).view(B, H + 1, D, T, T)
        else:
            z = enc(obs.flatten(0, 1)).view(B, H + 1, D, T, T)
        zt = z.detach()
        zh, lp = z[:, 0], 0.0
        for k in range(H):
            zh = pred(zh, amap(act[:, k]))
            lp = lp + ((zh - zt[:, k + 1]) ** 2).sum((1, 2, 3)).mean() / (D * H)  # per-tile sum: the mouse is 1 tile
        if frozen:  # nothing can collapse: no VICReg, no IDM, no separation
            opt.zero_grad(set_to_none=True)
            lp.backward()
            torch.nn.utils.clip_grad_norm_(params1, 1.0)
            opt.step()
            if it % max(1, n1 // 20) == 0 or it == n1 - 1:
                mv = (zt[:, 1] - zt[:, 0]).flatten(1).norm(dim=1).mean().item()
                say(f"[s1 {it:6d}] pred {lp.item():.4f} (frozen encoder) move {mv:.3f}  {time.time() - t_start:.0f}s")
            continue
        var, cov = vicreg(z[:, 0])
        li = F.cross_entropy(idm_l(F.relu(idm_c(torch.cat([z[:, 0], z[:, 1]], 1))).amax((2, 3))), act[:, 0])
        # separation per tile: if a tile of the picture changed, the latent AT THAT TILE must move by >= sep_margin
        # (a picture-level margin was satisfied by the mouse alone and the door change got lost)
        changed = (obs[:, 1:] != obs[:, :-1]).any(2).float()  # [B,H,T,T]
        dz = (z[:, 1:] - z[:, :-1]).norm(dim=2)              # [B,H,T,T]
        sep = (F.relu(a.sep_margin - dz) * changed).sum() / changed.sum().clamp(min=1)
        loss = lp + var + 0.04 * cov + 1.0 * li + sep
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params1, 1.0)  # s1 fell into "move = margin" at ~4k steps without it
        opt.step()
        if it % max(1, n1 // 20) == 0 or it == n1 - 1:
            mv = (zt[:, 1] - zt[:, 0]).flatten(1).norm(dim=1).mean().item()
            say(f"[s1 {it:6d}] pred {lp.item():.4f} var {var.item():.3f} cov {cov.item():.3f} idm {li.item():.3f} sep {sep.item():.3f} move {mv:.3f}"
                f"  {time.time() - t_start:.0f}s")

    # stage 2: frozen encoder -> locator probe, jump, reach; plus model-free policy on raw pictures
    enc.eval()
    for p in enc.parameters():
        p.requires_grad_(False)
    loc, jump, reach, pol = conv(D, 1, 1).to(DEV), Pred(1).to(DEV), Reach().to(DEV), Policy().to(DEV)
    # probe for pictures only: "decode the thought" back to the 11 channels. Not used by any planner.
    dec = nn.Sequential(conv(D, 32), nn.ReLU(), conv(32, NCH, 1)).to(DEV)
    params2 = [*loc.parameters(), *jump.parameters(), *reach.parameters(), *pol.parameters(), *dec.parameters()]
    opt2 = torch.optim.AdamW(params2, lr=a.lr2, weight_decay=1e-4)
    n2 = 30 if sm else a.steps2
    Kw = min(K, data.S - 1)
    for it in range(n2):
        li = torch.randint(data.L, (B,), device=DEV)
        t0 = torch.randint(data.S - Kw, (B,), device=DEV)
        k = torch.randint(Kw, (B,), device=DEV)
        ne = int(B * a.event_frac) if len(data.ev) else 0
        if ne:  # replay of surprising events for the high level too: a door opens on the way to the target
            e = data.ev[torch.randint(len(data.ev), (ne,), device=DEV)]
            li[:ne] = e[:, 0]
            t0[:ne] = (e[:, 1] - torch.randint(Kw // 2, (ne,), device=DEV)).clamp(0, data.S - Kw - 1)
            lo = (e[:, 1] - t0[:ne]).clamp(0, Kw - 1)  # arrival index after the door opened
            k[:ne] = lo + (torch.rand(ne, device=DEV) * (Kw - lo)).long().clamp(max=Kw - 1 - lo)
        future = data.P[li[:, None], t0[:, None] + torch.arange(1, Kw + 1, device=DEV)]  # [B,K,2]
        o0 = data.obs(li, t0)
        with torch.no_grad():
            z0 = enc(o0)
        # locator: where is the agent
        lloc = F.cross_entropy(loc(z0).flatten(1), (data.P[li, t0, 0] * T + data.P[li, t0, 1]))
        ldec = F.binary_cross_entropy_with_logits(dec(z0), o0)
        # reach: tiles visited within K steps
        tgt = torch.zeros(B, T * T, device=DEV)
        tgt.scatter_(1, future[..., 0] * T + future[..., 1], 1.0)
        lr_ = F.binary_cross_entropy_with_logits(reach(z0).flatten(1), tgt)
        # jump: target = a tile visited at random k, latent at its FIRST arrival
        tile = future[torch.arange(B), k]
        first = (future == tile[:, None]).all(-1).float().argmax(1)
        with torch.no_grad():
            z1 = enc(data.obs(li, t0 + 1 + first))
        lj = ((jump(z0, tmap(tile)) - z1) ** 2).sum((1, 2, 3)).mean() / D
        # model-free policy with hindsight goal = picture at a random future time (up to 64 steps)
        dt = torch.randint(1, 65, (B,), device=DEV).clamp(max=data.S - t0)
        lg = F.cross_entropy(pol(o0, data.obs(li, t0 + dt)), data.A[li, t0])
        loss = lloc + lr_ + lj + lg + ldec
        opt2.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params2, 1.0)  # run s0: jump loss blew up 0.02 -> 3.9 at ~4k steps without it
        opt2.step()
        if it % max(1, n2 // 20) == 0 or it == n2 - 1:
            say(f"[s2 {it:6d}] dec {ldec.item():.4f} loc {lloc.item():.4f} reach {lr_.item():.4f} jump {lj.item():.4f} gcbc {lg.item():.3f}"
                f"  {time.time() - t_start:.0f}s")

    # calibration: one-step prediction error vs distance between neighbouring real states
    with torch.no_grad():
        obs, act = data.sample(512 if not sm else 32, 1)
        z0, z1 = enc(obs[:, 0]), enc(obs[:, 1])
        moved = (obs[:, 0, CH_AGENT] != obs[:, 1, CH_AGENT]).flatten(1).any(1)
        err = (pred(z0, amap(act[:, 0])) - z1).flatten(1).norm(dim=1)
        dist = (z0 - z1).flatten(1).norm(dim=1)[moved]
        locacc = (loc(z1).flatten(1).argmax(1) == obs[:, 1, CH_AGENT].flatten(1).argmax(1)).float().mean()
        # does the step model believe that pressing a button opens the door? (counterfactual: door kept closed)
        e = data.ev[torch.randperm(len(data.ev), device=DEV)[:256]]
        li_e, t_e = e[:, 0], e[:, 1]
        ze0 = enc(data.obs(li_e, t_e))
        zp = pred(ze0, amap(data.A[li_e, t_e]))
        z_open = enc(data.obs(li_e, t_e + 1))
        z_closed = enc(data.lv.render(li_e, data.P[li_e, t_e + 1], data.O[li_e, t_e]))
        press_ok = ((zp - z_open).flatten(1).norm(dim=1) < (zp - z_closed).flatten(1).norm(dim=1)).float().mean()
        door_dist = (z_open - z_closed).flatten(1).norm(dim=1)
    cal = dict(pred_err_median=err.median().item(), pred_err_p95=err.quantile(0.95).item(),
               neighbour_dist_median=dist.median().item(), neighbour_dist_p05=dist.quantile(0.05).item(),
               loc_acc=locacc.item(), press_ok=press_ok.item(), door_dist_p05=door_dist.quantile(0.05).item(),
               seconds=time.time() - t_start)
    # same imagined state = closer than 3x the p95 one-step error (was 0.5 x neighbour distance: merged door states)
    cal["delta"] = min(3 * cal["pred_err_p95"], 0.5 * cal["door_dist_p05"], 0.5 * cal["neighbour_dist_p05"])
    say("calibration " + json.dumps(cal))
    torch.save(dict(enc=enc.state_dict(), pred=pred.state_dict(), loc=loc.state_dict(), jump=jump.state_dict(),
                    reach=reach.state_dict(), pol=pol.state_dict(), dec=dec.state_dict(), cal=cal, args=vars(a)), out / "model.pt")
    (out / "calibration.json").write_text(json.dumps(cal, indent=2))


# ----------------------------------------------------------------------------- planning
class Brain:
    def __init__(s, ck):
        mask_ch = (ck.get("args") or {}).get("pretrain", "") == "mask"
        s.enc, s.pred, s.loc, s.jump, s.reach, s.pol = Enc(mask_ch=mask_ch), Pred(4), conv(D, 1, 1), Pred(1), Reach(), Policy()
        for n in ["enc", "pred", "loc", "jump", "reach", "pol"]:
            getattr(s, n).load_state_dict(ck[n])
            getattr(s, n).to(DEV).eval()
        s.delta = ck["cal"].get("delta", 0.5 * ck["cal"]["neighbour_dist_p05"])  # closer = same imagined state
        s.calls = 0                                       # model predictions spent ("imagination")

    def P(s, z, a):
        s.calls += len(z)
        return s.pred(z, amap(a))

    def where(s, z):
        return s.loc(z).flatten(1).argmax(1)  # tile index r*T+c

    def bfs(s, z0, goal_tile: int, max_depth: int, budget: int):
        """Imagination search with memory (dedup of near-identical latents). Returns action list or None."""
        Z = z0[None]
        flat = Z.flatten(1)
        parent, pact = [-1], [-1]
        if s.where(Z).item() == goal_tile:
            return []
        frontier = torch.tensor([0], device=DEV)
        for _ in range(max_depth):
            zf = Z[frontier].repeat_interleave(4, 0)
            acts = torch.arange(4, device=DEV).repeat(len(frontier))
            zc = torch.cat([s.P(zf[i:i + 2048], acts[i:i + 2048]) for i in range(0, len(zf), 2048)])  # chunks: OOM at d2
            fc = zc.flatten(1)
            dmin = torch.cat([torch.cdist(fc[i:i + 2048], flat).min(1).values for i in range(0, len(fc), 2048)])
            cand = torch.nonzero(dmin > s.delta).flatten()
            fcc = fc[cand]  # chunked: a 13k x 13k distance matrix ran out of GPU memory (EXP-0004 ctrl_s6)
            close = torch.cat([(torch.cdist(fcc[i:i + 2048], fcc) <= s.delta) for i in range(0, len(fcc), 2048)]).cpu().numpy() \
                if len(fcc) else np.zeros((0, 0), bool)
            keep, kept_local = [], []
            for j, i in enumerate(cand.tolist()):  # greedy dedup among the new ones
                if not kept_local or not close[j, kept_local].any():
                    keep.append(i)
                    kept_local.append(j)
            if not keep:
                return None
            keep_t = torch.tensor(keep, device=DEV)
            base = len(parent)
            for i in keep:
                parent.append(frontier[i // 4].item())
                pact.append(i % 4)
            Z = torch.cat([Z, zc[keep_t]])
            flat = Z.flatten(1)
            hit = torch.nonzero(s.where(zc[keep_t]) == goal_tile).flatten()
            if len(hit):
                n = base + hit[0].item()
                path = []
                while parent[n] != -1:
                    path.append(pact[n])
                    n = parent[n]
                return path[::-1]
            frontier = torch.arange(base, len(parent), device=DEV)
            if len(parent) > budget:
                return None
        return None

    def cem(s, z0, zg, H=20, pop=128, elite=16, iters=3):
        probs = torch.full((H, 4), 0.25, device=DEV)
        for _ in range(iters):
            acts = torch.multinomial(probs, pop, replacement=True).T  # [pop,H]
            z = z0[None].expand(pop, -1, -1, -1)
            best = torch.full((pop,), float("inf"), device=DEV)
            for t in range(H):
                z = s.P(z, acts[:, t])
                best = torch.minimum(best, (z - zg).flatten(1).norm(dim=1) + 0.01 * t)
            el = acts[best.topk(elite, largest=False).indices]
            probs = 0.1 / 4 + 0.9 * F.one_hot(el, 4).float().mean(0)
        return probs.argmax(1).tolist()

    def strategy(s, z0, tile0: int, goal_tile: int, landmarks: list[int], tau=0.05, max_exp=60):
        """Dijkstra over imagined landmark visits using only the jump and reach models."""
        nodes = [(z0, tile0, -1)]
        heap = [(0.0, 0)]
        best_at = {}
        lm = torch.tensor(landmarks, device=DEV)
        for _ in range(max_exp):
            if not heap:
                break
            cost, n = heapq.heappop(heap)
            z, tile, _ = nodes[n]
            if tile == goal_tile:
                plan = []
                while n > 0:
                    plan.append(nodes[n][1])
                    n = nodes[n][2]
                return plan[::-1]
            p = torch.sigmoid(s.reach(z[None]))[0].flatten()[lm]
            s.calls += 1
            ok = [(lm[i].item(), p[i].item()) for i in range(len(lm)) if p[i] > tau and lm[i].item() != tile]
            if not ok:
                continue
            tiles = torch.tensor([[t // T, t % T] for t, _ in ok], device=DEV)
            zc = s.jump(z[None].expand(len(ok), -1, -1, -1), tmap(tiles))
            s.calls += len(ok)
            for (t, pr), zn in zip(ok, zc):
                c2 = cost - math.log(pr) + 0.1
                same = best_at.setdefault(t, [])
                if any((zn - zo).norm() < s.delta and co <= c2 for zo, co in same):
                    continue
                same.append((zn, c2))
                nodes.append((zn, t, n))
                heapq.heappush(heap, (c2, len(nodes) - 1))
        return None


def landmarks_of(obs) -> list[int]:
    """Things the mouse can SEE: buttons, the cheese, passages and doors in the walls between rooms."""
    o = obs[0]
    pts = torch.nonzero(o[CH_BTN:CH_BTN + NC].sum(0) + o[CH_CHEESE] > 0).tolist()
    ls = {r * T + c for r, c in pts}
    wall = o[CH_WALL]
    for r in range(1, T - 1):
        for c in range(1, T - 1):
            on_line = (r % 4 == 0) != (c % 4 == 0)
            if on_line and wall[r, c] == 0:
                ls.add(r * T + c)
    return sorted(ls)


def run_episode(kind, brain, lv1, tl, li, rng, limit):
    """One episode on a new level. Returns dict with success, steps, calls, trace."""
    pos = np.array(lv1["start"])
    opened = np.zeros(NC, bool)
    one = {k: v[None] for k, v in lv1.items()}
    goal_tile = int(lv1["cheese"][0] * T + lv1["cheese"][1])
    li_t = torch.tensor([li], device=DEV)
    goal_obs = tl.goal(li_t)
    brain.calls = 0
    plan, trace, strat_trace = [], [pos.tolist()], []
    expect = None
    with torch.no_grad():
        zg = brain.enc(goal_obs)[0]
        if kind == "oracle":
            plan = oracle_path(lv1, pos)
        for t in range(limit):
            if tuple(pos) == tuple(lv1["cheese"]):
                break
            obs = tl.render(li_t, torch.tensor(pos[None], device=DEV), torch.tensor(opened[None], device=DEV))
            z = brain.enc(obs)[0]
            if kind == "gcbc":
                a = int(torch.multinomial(F.softmax(brain.pol(obs, goal_obs)[0], 0), 1))
            elif kind == "oracle":
                a = plan[t]
            else:
                off_plan = expect is not None and (z - expect).norm() > brain.delta
                if not plan or off_plan:
                    if kind == "flat_cem":
                        plan = brain.cem(z, zg)[:4]
                    elif kind == "flat_bfs":
                        plan = brain.bfs(z, goal_tile, max_depth=80, budget=6000) or [int(rng.integers(4))]
                    elif kind == "hier":
                        tile = int(pos[0] * T + pos[1])
                        strat = brain.strategy(z, tile, goal_tile, landmarks_of(obs))
                        strat_trace.append([t, strat])
                        if strat:
                            plan = brain.bfs(z, strat[0], max_depth=16, budget=800) or [int(rng.integers(4))]
                        else:
                            plan = [int(rng.integers(4))]
                a = plan.pop(0)
                expect = brain.P(z[None], torch.tensor([a], device=DEV))[0] if plan else None
            pos, opened = step_np(one, pos[None], opened[None], np.array([a]))
            pos, opened = pos[0], opened[0]
            trace.append(pos.tolist())
    ok = tuple(pos) == tuple(lv1["cheese"])
    return dict(ok=bool(ok), steps=len(trace) - 1, calls=brain.calls, trace=trace, strat=strat_trace)


def evaluate(a):
    out = Path(a.out)
    ck = torch.load(out / "model.pt", map_location=DEV)
    brain = Brain(ck)
    n = 4 if a.smoke else a.n_eval
    kinds = a.kinds.split(",")
    depths = tuple(int(x) for x in a.depths.split(","))
    lv = make_levels(777_000 + a.eval_seed, len(depths) * n, depths=depths)  # test levels: seeds never used in training
    tl = TorchLevels(lv, DEV)
    res, examples, episodes = {}, {}, []
    t0 = time.time()
    for kind in kinds:
        for li in range(a.shard, len(depths) * n, a.nshards):
            rng = np.random.default_rng([a.eval_seed, li])  # per episode: same result however it is sharded
            lv1 = {k: v[li] for k, v in lv.items()}
            opt_len = len(oracle_path(lv1, lv1["start"]))
            limit = 3 * opt_len + 20
            r = run_episode(kind, brain, lv1, tl, li, rng, limit)
            d = int(lv1["depth"])
            episodes.append(dict(kind=kind, level=li, depth=d, opt=opt_len, ok=r["ok"], steps=r["steps"], calls=r["calls"]))
            row = res.setdefault(kind, {}).setdefault(d, dict(ok=0, n=0, eff=[], calls=[]))
            row["n"] += 1
            row["calls"].append(r["calls"])
            if r["ok"]:
                row["ok"] += 1
                row["eff"].append(opt_len / max(1, r["steps"]))
            if len(res[kind][d]["calls"]) % 10 == 0:
                done = sum(v["n"] for v in res[kind].values())
                print(f"  {kind} shard {a.shard}: {done} episodes [{time.time() - t0:.0f}s]", flush=True)
            if li < 8:
                examples.setdefault(kind, []).append(dict(level=li, depth=d, **{k: r[k] for k in ["ok", "steps", "trace", "strat"]}))
        print(f"{kind:9s} " + "  ".join(
            f"d{d}: {100 * v['ok'] / v['n']:3.0f}% eff {100 * np.mean(v['eff']) if v['eff'] else 0:3.0f} "
            f"calls {np.median(v['calls']):7.0f}" for d, v in sorted(res[kind].items())) + f"  [{time.time() - t0:.0f}s]",
            flush=True)
    summary = {k: {d: dict(success=v["ok"] / v["n"], n=v["n"], efficiency=float(np.mean(v["eff"])) if v["eff"] else None,
                           calls_median=float(np.median(v["calls"]))) for d, v in rows.items()} for k, rows in res.items()}
    name = f"eval_{a.eval_seed}_{'-'.join(kinds)}_{a.shard}of{a.nshards}.json"
    (out / name).write_text(json.dumps(dict(summary=summary, episodes=episodes, examples=examples), indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["train", "eval"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--levels", type=int, default=20000)
    ap.add_argument("--walk", type=int, default=400)
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--steps2", type=int, default=20000)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--lr2", type=float, default=1e-3)
    ap.add_argument("--stage2-from", default="")
    ap.add_argument("--event-frac", type=float, default=0.25)
    ap.add_argument("--diverse-starts", action="store_true")
    ap.add_argument("--pretrain", default="", choices=["", "mask"])
    ap.add_argument("--steps0", type=int, default=12000)
    ap.add_argument("--pt-vic", type=float, default=1.0)
    ap.add_argument("--sep-margin", type=float, default=3.0)
    ap.add_argument("--n-eval", type=int, default=50)
    ap.add_argument("--eval-seed", type=int, default=0)
    ap.add_argument("--kinds", default="oracle,gcbc,flat_cem,flat_bfs,hier")
    ap.add_argument("--depths", default="0,1,2,3")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    a = ap.parse_args()
    train(a) if a.cmd == "train" else evaluate(a)


if __name__ == "__main__":
    main()
