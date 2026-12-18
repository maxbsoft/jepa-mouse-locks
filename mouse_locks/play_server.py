"""Play mouse-locks yourself in the browser; every finished or abandoned level is recorded.

    cd envs/mouse_locks && .venv/bin/python play_server.py      ->  http://127.0.0.1:8770

Recordings: recordings/<time>_d<depth>_s<seed>.json, in the ARC-AGI-3-Training-Data layout:
  {"game_id", "levels": [{"level_id", "seed", "depth", "observations": [64x64 frames],
   "actions": [{"type", "index", "phase": "human", "changed", "n_obs", "optimal"}]}]}
"optimal" is what the oracle would do from that state (expert label), "changed" whether the frame changed
apart from the wall noise.
"""

from __future__ import annotations

import argparse
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
from arcengine import ActionInput, GameAction

import rules
from game import WALL_NOISE, MouseLocks

HERE = Path(__file__).parent
REC = HERE / "recordings"
ACTS = [GameAction.RESET, GameAction.ACTION1, GameAction.ACTION2, GameAction.ACTION3, GameAction.ACTION4]
NAMES = {0: "RESET", 1: "ACTION1", 2: "ACTION2", 3: "ACTION3", 4: "ACTION4"}


def denoise(f):
    f = np.array(f)
    f[np.isin(f, WALL_NOISE)] = 3
    return f


class Session:
    def __init__(s):
        s.lock = threading.Lock()
        s.new(1, None, True)

    def new(s, depth, seed, noise):
        s.save()
        s.seed = int(seed if seed is not None else time.time_ns() % 1_000_000_000)
        s.depth = int(depth)
        s.noise = bool(noise)
        s.lv = rules.generate(s.seed, s.depth)
        s.game = MouseLocks([s.lv], seed=s.seed, noise=s.noise)
        fd = s.game.perform_action(ActionInput(id=GameAction.RESET), raw=True)
        s.frame = np.asarray(fd.frame[-1])
        s.saved = False
        s.over = False
        s.anim = []
        s.obs, s.acts, s.won, s.steps = [s.frame.tolist()], [dict(type="RESET", index=0, phase="human", changed=True, n_obs=1, optimal=None)], False, 0
        s.opt_len = len(rules.oracle(s.lv))
        return s.view()

    def act(s, a):
        if s.won or s.over:
            if a == 0:
                return s.new(s.depth, s.seed, s.noise)
            return s.view()
        if a == 0:  # restart this level
            return s.new(s.depth, s.seed, s.noise)
        g = s.game
        opt = rules.oracle(s.lv, g.pos, g.opened)
        before = denoise(s.frame)
        fd = g.perform_action(ActionInput(id=ACTS[a]), raw=True)
        frames = [np.asarray(f) for f in fd.frame]
        s.frame = frames[-1] if frames else s.frame
        s.anim = [f.tolist() for f in frames] if len(frames) > 1 else []
        s.steps += 1
        s.obs.extend(f.tolist() for f in frames)
        s.acts.append(dict(type=NAMES[a], index=a, phase="human", changed=bool((denoise(s.frame) != before).any()),
                           n_obs=len(frames), optimal=(opt[0] + 1) if opt else None))
        if fd.state.name == "WIN":
            s.won = True
            s.save()
        elif fd.state.name == "GAME_OVER":
            s.over = True
            s.save()
        return s.view()

    def save(s):
        if not getattr(s, "acts", None) or len(s.acts) < 2 or getattr(s, "saved", False):
            return  # nothing played, or this level is already on disk
        REC.mkdir(exist_ok=True)
        name = REC / f"{time.strftime('%Y%m%d-%H%M%S')}_d{s.depth}_s{s.seed}.json"
        json.dump(dict(game_id="mouse-locks", levels=[dict(level_id=0, seed=s.seed, depth=s.depth, won=s.won, game_over=s.over, budget=s.lv.budget, lives=s.lv.lives,
                                                           observations=s.obs, actions=s.acts)]), open(name, "w"))
        s.saved = True

    def view(s):
        g = s.game
        return dict(frame=s.frame.tolist(), anim=s.anim, steps=s.steps, opt=s.opt_len, won=s.won, over=s.over,
                    steps_left=g.steps_left, budget=s.lv.budget, lives_left=g.lives_left, lives=s.lv.lives, depth=s.depth, seed=s.seed,
                    noise=s.noise, info=getattr(g, "last_info", ""), opened=list(g.opened) if not s.won else [],
                    chain=s.lv.chain, recorded=len(list(REC.glob("*.json"))) if REC.exists() else 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8770)
    a = ap.parse_args()
    S = Session()
    page = (HERE / "play.html").read_text()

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
                with S.lock:
                    return self.send(200, json.dumps(S.view()), "application/json")
            self.send(404, "not found", "text/plain")

        def do_POST(self):
            n = int(self.headers.get("Content-Length") or 0)
            req = json.loads(self.rfile.read(n) or b"{}")
            try:
                with S.lock:
                    if self.path == "/api/new":
                        out = S.new(req.get("depth", 1), req.get("seed"), req.get("noise", True))
                    elif self.path == "/api/act":
                        out = S.act(int(req["action"]))
                    else:
                        return self.send(404, "not found", "text/plain")
                self.send(200, json.dumps(out), "application/json")
            except Exception as e:
                self.send(500, json.dumps(dict(error=repr(e))), "application/json")

    print(f"mouse-locks: http://127.0.0.1:{a.port}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", a.port), H).serve_forever()


if __name__ == "__main__":
    main()
