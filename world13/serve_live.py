"""Live demo server: the mouse thinks with the trained JEPA (PyTorch, CPU), the browser only draws.

    python serve_live.py [--model ../models/world13_pretrained_s10.pt] [--port 8765]
    open http://127.0.0.1:8765

Same planners as the exam (lhj.Brain): flat_bfs, hier, flat_cem. Inference only, tiny model, CPU.
"""

from __future__ import annotations

import argparse
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

import lhj
from lhj import D, T, Brain, amap, conv, landmarks_of, tmap
from locks_env import NC, NCH, TorchLevels, make_level, oracle_path, step_np

torch.set_num_threads(8)
lhj.DEV = "cpu"
HERE = Path(__file__).parent


class Demo:
    def __init__(s, model_path):
        ck = torch.load(model_path, map_location="cpu")
        s.brain = Brain(ck)
        s.dec = None
        if "dec" in ck:
            s.dec = nn.Sequential(conv(D, 32), nn.ReLU(), conv(32, NCH, 1))
            s.dec.load_state_dict(ck["dec"])
            s.dec.eval()
        s.lock = threading.Lock()
        s.think_s = 1.5  # demo: max seconds per thought (the exam has no time limit)
        s.new(1, 1)

    # ---------- episode
    def new(s, depth, seed):
        rng = np.random.default_rng(seed)
        s.lv1 = make_level(rng, depth)
        s.tl = TorchLevels({k: np.asarray(v)[None] for k, v in s.lv1.items()}, "cpu")
        s.pos, s.opened = np.array(s.lv1["start"]), np.zeros(NC, bool)
        s.trail, s.plan, s.expect, s.total, s.steps = [s.pos.tolist()], [], None, 0, 0
        s.opt = len(oracle_path(s.lv1, s.lv1["start"]))
        s.limit = 3 * s.opt + 20
        s.mind = dict(kind="", nodes=[], path=[], strat=None, cem=None, calls=0, ms=0)
        s.dec_now = s.dec_end = None
        s.goal_tile = int(s.lv1["cheese"][0] * T + s.lv1["cheese"][1])
        return s.state("New level.")

    def obs(s):
        return s.tl.render(torch.tensor([0]), torch.tensor(s.pos[None]), torch.tensor(s.opened[None]))

    def decode(s, z):
        if s.dec is None or z is None:
            return None
        with torch.no_grad():
            return (torch.sigmoid(s.dec(z[None]))[0] > 0.5).int().tolist()  # [NCH,T,T]

    # ---------- planners, instrumented copies of Brain.bfs to also return what was imagined
    def bfs_vis(s, z0, goal_tile, max_depth, budget, zg=None, time_limit=None):
        """Brain.bfs with the imagined states returned for drawing. Dedup compares a new thought only with
        thoughts about the SAME tile: thoughts about different tiles are >= ~14 apart (delta ~1.8), so the result
        is the same as comparing with all, but the cost is O(states per tile) instead of O(all states)."""
        b = s.brain
        t_start = time.time()
        Z = [z0]
        w0 = b.where(z0[None]).item()
        parent, pact, tiles, depth = [-1], [-1], [w0], [0]
        by_tile = {w0: [0]}
        if w0 == goal_tile:
            return [], tiles, depth, z0
        frontier = [0]
        for d in range(1, max_depth + 1):
            zf = torch.stack([Z[i] for i in frontier]).repeat_interleave(4, 0)
            acts = torch.arange(4).repeat(len(frontier))
            zc = b.P(zf, acts)
            w = b.where(zc).tolist()
            fc = zc.flatten(1)
            new = []
            groups = {}
            for i, t in enumerate(w):
                groups.setdefault(t, []).append(i)
            for t, idx in groups.items():
                old = by_tile.get(t, [])
                cand = fc[idx]
                if old:
                    far = torch.cdist(cand, torch.stack([Z[k] for k in old]).flatten(1)).min(1).values > b.delta
                else:
                    far = torch.ones(len(idx), dtype=torch.bool)
                kept_local = []
                for j, i in enumerate(idx):
                    if not far[j]:
                        continue
                    if kept_local and (torch.cdist(cand[j:j + 1], cand[kept_local]) <= b.delta).any():
                        continue
                    kept_local.append(j)
                    new.append(i)
            if not new:
                return None, tiles, depth, None
            new.sort()
            base = len(parent)
            for i in new:
                parent.append(frontier[i // 4])
                pact.append(i % 4)
                tiles.append(w[i])
                depth.append(d)
                by_tile.setdefault(w[i], []).append(len(Z))
                Z.append(zc[i])
            hit = [k for k, i in enumerate(new) if w[i] == goal_tile]
            if hit:
                n = base + hit[0]
                end = Z[n]
                path = []
                while parent[n] != -1:
                    path.append(pact[n])
                    n = parent[n]
                return path[::-1], tiles, depth, end
            frontier = list(range(base, len(parent)))
            if len(parent) > budget:
                break
            if time_limit and time.time() - t_start > time_limit:
                break
        if zg is not None and len(Z) > 1:  # demo only: did not finish thinking -> go to the imagined place closest to the goal
            dist = torch.stack(Z).flatten(1).sub(zg.flatten()).norm(dim=1)
            n = int(dist.argmin())
            path = []
            while parent[n] != -1:
                path.append(pact[n])
                n = parent[n]
            if path:
                return ("partial", path[::-1]), tiles, depth, None
        return None, tiles, depth, None

    def step(s, kind):
        with s.lock, torch.no_grad():
            if tuple(s.pos) == tuple(s.lv1["cheese"]) or s.steps >= s.limit:
                return s.state("Run finished. Press \"New level\".")
            b = s.brain
            o = s.obs()
            z = b.enc(o)[0]
            off = s.expect is not None and (z - s.expect).norm().item() > b.delta
            thought = not s.plan or off
            rng = np.random.default_rng(s.steps + 1000 * len(s.trail))
            if thought:
                b.calls, t0 = 0, time.time()
                m = dict(kind=kind, nodes=[], path=[], strat=None, cem=None)
                end = None
                if kind == "flat_bfs":
                    zg = b.enc(s.tl.goal(torch.tensor([0])))[0]
                    path, tiles, depth, end = s.bfs_vis(z, s.goal_tile, 80, 6000, zg=zg, time_limit=s.think_s)
                    m["nodes"] = [[t, d] for t, d in zip(tiles, depth)]
                    m["partial"] = isinstance(path, tuple)
                    if m["partial"]:
                        path = path[1][:6]  # commit to a few steps, then think again
                    s.plan = list(path) if path else [int(rng.integers(4))]
                    m["found"] = bool(path) and not m["partial"]
                elif kind == "flat_cem":
                    zg = b.enc(s.tl.goal(torch.tensor([0])))[0]
                    full = b.cem(z, zg)
                    zz, cem_tiles = z[None], []
                    for a in full:
                        zz = b.pred(zz, amap(torch.tensor([a])))
                        cem_tiles.append(b.where(zz).item())
                    m["cem"] = cem_tiles
                    s.plan = full[:4]
                    m["found"] = True
                else:
                    tile = int(s.pos[0] * T + s.pos[1])
                    strat = b.strategy(z, tile, s.goal_tile, landmarks_of(o))
                    m["strat"] = strat or []
                    if strat:
                        path, tiles, depth, _ = s.bfs_vis(z, strat[0], 16, 800, time_limit=s.think_s)
                        m["nodes"] = [[t, d] for t, d in zip(tiles, depth)]
                        s.plan = list(path) if path else [int(rng.integers(4))]
                        end = b.jump(z[None], tmap(torch.tensor([[strat[0] // T, strat[0] % T]])))[0]
                    else:
                        s.plan = [int(rng.integers(4))]
                    m["found"] = bool(strat)
                m["calls"], m["ms"] = b.calls, round(1000 * (time.time() - t0))
                s.total += b.calls
                s.mind = m
                s.dec_end = s.decode(end)
                m["path"] = list(s.plan)
            s.dec_now = s.decode(z)
            a = s.plan.pop(0)
            s.expect = b.pred(z[None], amap(torch.tensor([a])))[0] if s.plan else None
            pos, op = step_np({k: np.asarray(v)[None] for k, v in s.lv1.items()}, s.pos[None], s.opened[None], np.array([a]))
            s.pos, s.opened = pos[0], op[0]
            s.trail.append(s.pos.tolist())
            s.steps += 1
            if s.mind.get("path"):
                s.mind["path"] = s.mind["path"][1:]
            return s.state(None, thought=thought, action=a)

    def state(s, msg, thought=False, action=None):
        lv = s.lv1
        return dict(
            level=dict(wall=lv["wall"].astype(int).tolist(), door=lv["door"].tolist(), btn=lv["btn"].tolist(),
                       cheese=lv["cheese"].tolist(), start=lv["start"].tolist(), depth=int(lv["depth"])),
            pos=s.pos.tolist(), opened=s.opened.tolist(), trail=s.trail, steps=s.steps, limit=s.limit, opt=s.opt,
            total=s.total, mind=s.mind, thought=thought, action=action, msg=msg,
            at_cheese=tuple(s.pos) == tuple(lv["cheese"]), dec_now=s.dec_now, dec_end=s.dec_end,
            delta=s.brain.delta)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(HERE / "../models/world13_pretrained_s10.pt"))
    ap.add_argument("--port", type=int, default=8765)
    a = ap.parse_args()
    demo = Demo(a.model)
    page = (HERE / "live_server.html").read_text()

    class H(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def send(self, code, body, ctype):
            data = body.encode() if isinstance(body, str) else body
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path in ("/", "/index.html"):
                return self.send(200, page, "text/html; charset=utf-8")
            if self.path == "/api/state":
                return self.send(200, json.dumps(demo.state(None)), "application/json")
            self.send(404, "not found", "text/plain")

        def do_POST(self):
            n = int(self.headers.get("Content-Length") or 0)
            req = json.loads(self.rfile.read(n) or b"{}")
            try:
                if self.path == "/api/new":
                    out = demo.new(int(req.get("depth", 1)), int(req.get("seed", time.time_ns() % 1_000_000)))
                elif self.path == "/api/step":
                    out = demo.step(req.get("brain", "flat_bfs"))
                else:
                    return self.send(404, "not found", "text/plain")
                self.send(200, json.dumps(out), "application/json")
            except Exception as e:  # show the error in the page instead of a silent hang
                self.send(500, json.dumps(dict(error=repr(e))), "application/json")

    print(f"mouse demo: http://127.0.0.1:{a.port}  (model {a.model})", flush=True)
    ThreadingHTTPServer(("127.0.0.1", a.port), H).serve_forever()


if __name__ == "__main__":
    main()
