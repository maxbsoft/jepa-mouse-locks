"""Generate gameplay for training: compact states (frames are drawn later by fastrender / its torch twin).

    .venv/bin/python gen_data.py --out data/train --levels 50000 --steps 400 --seed 1
    .venv/bin/python gen_data.py --out data/test  --levels 2000  --steps 400 --seed 900000   # held-out levels
    .venv/bin/python gen_data.py --export-json data/arc_json --levels 50 --seed 1            # official layout

Episode kinds (like ARC-AGI-3-Training-Data phases):
  explore  persistent random walk, turns after bumping a wall or a closed door
  expert   the oracle's optimal path from the start (then idles with random moves if it finishes early)
  mixed    random walk for a random number of steps, then the oracle's path from there ("burst" then "expert")
Saved arrays (npz): seed, depth, kind, pos [L,S+1,2], opened [L,S+1,NC], steps_left [L,S+1], lives_left [L,S+1],
act [L,S] (0..3 moves, 4 RESET), phase [L,S] (0 explore, 1 expert), event [L,S] (index into EVENTS).
Each level dict can be rebuilt with rules.generate(seed, depth).
"""

from __future__ import annotations

import argparse
import json
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

import rules
from rules import NC

KINDS = ("explore", "expert", "mixed")


EVENTS = ("move", "wall", "door", "toggle", "win", "life_lost", "game_over", "reset")
RESET = 4  # action index for ARC RESET after a win or a game over


def episode(args):
    """One long recording on one level with the full rules (step budget, lives, win, game over).
    After a win or a game over the player presses RESET (action 4) and the level starts again."""
    seed, depth, steps, kind, wseed = args
    lv = rules.generate(seed, depth)
    rng = np.random.default_rng(wseed)
    st = rules.initial_state(lv)
    P = np.zeros((steps + 1, 2), np.int8)
    O = np.zeros((steps + 1, NC), bool)
    SL = np.zeros(steps + 1, np.int16)
    LL = np.zeros(steps + 1, np.int8)
    A = np.zeros(steps, np.int8)
    PH = np.zeros(steps, np.int8)
    EV = np.zeros(steps, np.int8)
    P[0], O[0], SL[0], LL[0] = st["pos"], st["opened"], st["steps_left"], st["lives_left"]
    a = int(rng.integers(4))
    explore_until = 0 if kind == "expert" else (steps if kind == "explore" else int(rng.integers(steps // 2)))
    plan, terminal = [], False
    for t in range(steps):
        if terminal:
            act, st = RESET, dict(rules.initial_state(lv), event="reset")
            terminal, plan = False, []
        else:
            if t >= explore_until and not plan:
                plan = rules.oracle(lv, st["pos"], st["opened"]) or []
            if plan:
                act, PH[t] = plan.pop(0), 1
            else:
                if rng.random() > 0.6:
                    a = int(rng.integers(4))
                act = a
            st = rules.play_step(lv, st, act)
            if st["event"] in ("wall", "door"):
                a = int(rng.integers(4))  # turn after a bump
            if st["event"] == "life_lost":
                plan = []
            terminal = st["event"] in ("win", "game_over")
        A[t], EV[t] = act, EVENTS.index(st["event"])
        P[t + 1], O[t + 1], SL[t + 1], LL[t + 1] = st["pos"], st["opened"], st["steps_left"], st["lives_left"]
    return P, O, SL, LL, A, PH, EV


def generate(a):
    rng = np.random.default_rng(a.seed)
    seeds = rng.integers(0, 2**31 - 1, size=a.levels)
    depths = np.arange(a.levels) % 4
    kinds = rng.choice(len(KINDS), size=a.levels, p=[a.p_explore, a.p_expert, 1 - a.p_explore - a.p_expert])
    jobs = [(int(s), int(d), a.steps, KINDS[k], int(a.seed * 7919 + i)) for i, (s, d, k) in enumerate(zip(seeds, depths, kinds))]
    t0 = time.time()
    with Pool(a.workers) as pool:
        res = pool.map(episode, jobs, chunksize=64)
    P, O, SL, LL, A, PH, EV = (np.stack(x) for x in zip(*res))
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out.with_suffix(".npz"), seed=seeds, depth=depths, kind=kinds, pos=P, opened=O, steps_left=SL,
                        lives_left=LL, act=A, phase=PH, event=EV)
    moved = (P[:, 1:] != P[:, :-1]).any(2).mean()
    toggles = (EV == EVENTS.index("toggle")).sum()
    ev = {e: int((EV == i).sum()) for i, e in enumerate(EVENTS) if e in ("win", "life_lost", "game_over")}
    print(f"{a.levels} levels x {a.steps} steps = {A.size:,} transitions ({A.size / 10 / 3600:.0f} h of play at 10 fps) "
          f"in {time.time() - t0:.0f}s; moved {100 * moved:.0f}%, toggles {toggles:,}, {ev}; kinds "
          f"{dict(zip(KINDS, np.bincount(kinds, minlength=3).tolist()))} -> {out.with_suffix('.npz')}")


def export_json(a):
    """A small set in the official ARC-AGI-3-Training-Data layout, rendered by the real engine (with noise)."""
    from arcengine import ActionInput, GameAction
    from game import MouseLocks
    acts = [GameAction.ACTION1, GameAction.ACTION2, GameAction.ACTION3, GameAction.ACTION4]
    out = Path(a.export_json)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(a.seed)
    for i in range(a.levels):
        s, d = int(rng.integers(2**31 - 1)), i % 4
        P, O, SL, LL, A, PH, EV = episode((s, d, a.steps, "mixed", i))
        lv = rules.generate(s, d)
        g = MouseLocks([lv], seed=i)
        obs = [np.asarray(g.perform_action(ActionInput(id=GameAction.RESET), raw=True).frame[-1]).tolist()]
        actions = [dict(type="RESET", index=0, phase="reset", changed=True, n_obs=1)]
        for t in range(len(A)):
            if int(A[t]) == RESET:
                break  # one level attempt-sequence per exported episode
            opt = rules.oracle(lv, g.pos, g.opened)
            fd = g.perform_action(ActionInput(id=acts[int(A[t])]), raw=True)
            frames = [np.asarray(f).tolist() for f in fd.frame]
            obs.extend(frames)
            actions.append(dict(type=f"ACTION{int(A[t]) + 1}", index=int(A[t]) + 1, phase="expert" if PH[t] else "explore",
                                changed=True, n_obs=len(frames), optimal=(opt[0] + 1) if opt else None))
            if fd.state.name in ("WIN", "GAME_OVER"):
                break
        json.dump(dict(game_id="mouse-locks", levels=[dict(level_id=0, seed=s, depth=d, observations=obs, actions=actions)]),
                  open(out / f"ep{i:05d}_d{d}.json", "w"))
    print(f"exported {a.levels} episodes to {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/train")
    ap.add_argument("--levels", type=int, default=50000)
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--p-explore", type=float, default=0.6)
    ap.add_argument("--p-expert", type=float, default=0.1)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--export-json", default="")
    a = ap.parse_args()
    export_json(a) if a.export_json else generate(a)
