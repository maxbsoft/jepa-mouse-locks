"""Mouse & locks: world rules, level generator, validator and oracle. Pure numpy, no engine, no torch.

World (logical grid 13 x 13 tiles):
  * 3 x 3 rooms, each 3 x 3 floor tiles, separated by wall lines (every 4th row/column).
  * rooms are joined by passages (one tile in the wall line) along a random spanning TREE of rooms,
    so between any two rooms there is exactly one way: a door on it cannot be walked around.
  * `depth` colored doors stand on passages of the start->cheese room path, in order from the start.
  * every door has a button of the same color. Stepping ONTO a button tile toggles its door
    (closed -> open -> closed ...). Standing still does nothing; leaving and entering again toggles again.
  * the mouse wins when it steps onto the cheese.

Generator rules (checked by `validate` for every level):
  R1 solvable: the oracle finds a path to the cheese.
  R2 button k is reachable from the start with doors 1..k-1 open (so it never lies behind its own door).
  R3 locked: with all doors closed and no button pressed the cheese is unreachable (only if depth > 0).
  R4 no overlaps: start, cheese and buttons are on different floor tiles.
  R5 every door sits on a passage of the start->cheese path, and only there.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np

R, M = 3, 3                  # rooms per side, room interior size
T = R * (M + 1) + 1          # 13 logical tiles per side
NC = 4                       # door/button colors
MOVES = ((-1, 0), (1, 0), (0, -1), (0, 1))  # ACTION1 up, ACTION2 down, ACTION3 left, ACTION4 right


@dataclass
class Level:
    wall: np.ndarray                 # [T,T] bool
    door: np.ndarray                 # [T,T] int8, -1 or color
    btn: np.ndarray                  # [T,T] int8, -1 or color
    start: tuple
    cheese: tuple
    depth: int
    chain: list = field(default_factory=list)   # door colors in the order they must be opened
    seed: int = 0
    budget: int = 0                  # steps per life (shown as the 1-px bar at the bottom of the frame)
    lives: int = 0                   # extra lives (hearts) = number of doors


def _room_cells(i, j):
    r0, c0 = 1 + i * (M + 1), 1 + j * (M + 1)
    return [(r, c) for r in range(r0, r0 + M) for c in range(c0, c0 + M)]


def generate(seed: int, depth: int) -> Level:
    rng = np.random.default_rng(seed)
    wall = np.ones((T, T), bool)
    rooms = [(i, j) for i in range(R) for j in range(R)]
    for i, j in rooms:
        for r, c in _room_cells(i, j):
            wall[r, c] = False
    idx = {rm: k for k, rm in enumerate(rooms)}
    cand = [(idx[(i, j)], idx[(i + 1, j)]) for i in range(R - 1) for j in range(R)]
    cand += [(idx[(i, j)], idx[(i, j + 1)]) for i in range(R) for j in range(R - 1)]
    rng.shuffle(cand)
    parent = list(range(len(rooms)))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    adj = {k: [] for k in range(len(rooms))}
    gap = {}
    for a, b in cand:
        if find(a) != find(b):
            parent[find(a)] = find(b)
            adj[a].append(b)
            adj[b].append(a)
            (ia, ja), (ib, _) = rooms[a], rooms[b]
            if ib == ia + 1:
                tile = ((ia + 1) * (M + 1), 1 + ja * (M + 1) + int(rng.integers(M)))
            else:
                tile = (1 + ia * (M + 1) + int(rng.integers(M)), (ja + 1) * (M + 1))
            wall[tile] = False
            gap[(a, b)] = gap[(b, a)] = tile

    def room_path(s, c):
        prev, q = {s: None}, deque([s])
        while q:
            u = q.popleft()
            for v in adj[u]:
                if v not in prev:
                    prev[v] = u
                    q.append(v)
        p = [c]
        while prev[p[-1]] is not None:
            p.append(prev[p[-1]])
        return p[::-1]

    while True:
        s, c = (int(x) for x in rng.choice(len(rooms), 2, replace=False))
        path = room_path(s, c)
        if len(path) - 1 >= max(depth, 1):
            break
    edges = list(zip(path[:-1], path[1:]))
    chosen = sorted(rng.choice(len(edges), depth, replace=False).tolist())
    door_edges = [edges[k] for k in chosen]
    colors = [int(x) for x in rng.permutation(NC)[:depth]]
    cut = {frozenset(e) for e in door_edges}

    def comp_of(r0):
        seen, q = {r0}, deque([r0])
        while q:
            u = q.popleft()
            for v in adj[u]:
                if v not in seen and frozenset((u, v)) not in cut:
                    seen.add(v)
                    q.append(v)
        return seen

    comps = [comp_of(s)] + [comp_of(e[1]) for e in door_edges]
    door = -np.ones((T, T), np.int8)
    btn = -np.ones((T, T), np.int8)
    used = set()

    def free_cell(room_set):
        cells = [x for rm in sorted(room_set) for x in _room_cells(*rooms[rm]) if x not in used]
        x = cells[int(rng.integers(len(cells)))]
        used.add(x)
        return x

    start, cheese = free_cell({s}), free_cell({c})
    for k, e in enumerate(door_edges):
        door[gap[e]] = colors[k]
        btn[free_cell(comps[k])] = colors[k]  # rule R2 by construction: button k lies before door k
    lv = Level(wall, door, btn, start, cheese, depth, colors, seed)
    lv.budget = budget_for(len(oracle(lv)))
    lv.lives = depth
    return lv


def budget_for(opt_len: int) -> int:
    """Steps per life. Balanced on 16 human playtests: players needed 1.05x the optimum (p90 1.17x, worst 3.3x)."""
    return int(np.ceil(1.5 * opt_len)) + 8


# ----------------------------------------------------------------------------- dynamics
def step(lv: Level, pos: tuple, opened: tuple, action: int):
    """True rules. action 0..3 = up, down, left, right. Returns (pos, opened, info)."""
    dr, dc = MOVES[action]
    r, c = pos[0] + dr, pos[1] + dc
    if lv.wall[r, c]:
        return pos, opened, "wall"
    d = lv.door[r, c]
    if d >= 0 and not opened[d]:
        return pos, opened, "door"
    b = lv.btn[r, c]
    if b >= 0:
        o = list(opened)
        o[b] = not o[b]
        return (r, c), tuple(o), "toggle"
    return (r, c), opened, "move"


def play_step(lv: Level, st: dict, action: int) -> dict:
    """One action with the step budget and lives (same as game.MouseLocks.step).
    st = {pos, opened, steps_left, lives_left}; returns a new dict with "event" in
    {move, wall, door, toggle, win, life_lost, game_over}."""
    pos, op, info = step(lv, st["pos"], st["opened"], action)
    steps_left, lives = st["steps_left"] - 1, st["lives_left"]
    if pos == tuple(lv.cheese):
        info = "win"
    elif steps_left <= 0 and lives > 0:
        return dict(pos=tuple(lv.start), opened=(False,) * NC, steps_left=lv.budget, lives_left=lives - 1, event="life_lost")
    elif steps_left <= 0:
        info = "game_over"
    return dict(pos=pos, opened=op, steps_left=steps_left, lives_left=lives, event=info)


def initial_state(lv: Level) -> dict:
    return dict(pos=tuple(lv.start), opened=(False,) * NC, steps_left=lv.budget, lives_left=lv.lives, event="start")


def reachable(lv: Level, start, opened) -> set:
    """Tiles reachable without stepping on any button (doors fixed)."""
    seen, q = {tuple(start)}, deque([tuple(start)])
    while q:
        r, c = q.popleft()
        for dr, dc in MOVES:
            t = (r + dr, c + dc)
            if t in seen or lv.wall[t]:
                continue
            d = lv.door[t]
            if d >= 0 and not opened[d]:
                continue
            seen.add(t)
            q.append(t)
    return seen


def oracle(lv: Level, start=None, opened=None):
    """Optimal action list to the cheese with the true rules (BFS over position x door states), or None."""
    start = tuple(lv.start if start is None else start)
    opened = tuple([False] * NC if opened is None else opened)
    s0 = (start, opened)
    prev, q = {s0: None}, deque([s0])
    while q:
        u = q.popleft()
        if u[0] == tuple(lv.cheese):
            acts = []
            while prev[u] is not None:
                u, a = prev[u]
                acts.append(a)
            return acts[::-1]
        for a in range(4):
            p, o, info = step(lv, u[0], u[1], a)
            if info in ("wall", "door"):
                continue
            v = (p, o)
            if v not in prev:
                prev[v] = (u, a)
                q.append(v)
    return None


def validate(lv: Level) -> dict:
    """Generator rules R1..R5. Returns {rule: bool} plus the oracle length."""
    closed = [False] * NC
    out = {}
    path = oracle(lv)
    out["R1_solvable"] = path is not None
    ok = True
    for k, col in enumerate(lv.chain):
        o = [False] * NC
        for prev_col in lv.chain[:k]:
            o[prev_col] = True
        b = tuple(int(x) for x in np.argwhere(lv.btn == col)[0])
        ok &= b in reachable(lv, lv.start, o)
    out["R2_button_before_door"] = bool(ok)
    out["R3_locked"] = lv.depth == 0 or tuple(lv.cheese) not in reachable(lv, lv.start, closed)
    special = [tuple(lv.start), tuple(lv.cheese)] + [tuple(int(x) for x in t) for t in np.argwhere(lv.btn >= 0)]
    out["R4_no_overlap"] = len(set(special)) == len(special) and all(not lv.wall[t] for t in special)
    doors = [tuple(int(x) for x in t) for t in np.argwhere(lv.door >= 0)]
    on_path = True
    if doors:
        full = reachable(lv, lv.start, [True] * NC)
        on_path = tuple(lv.cheese) in full and len(doors) == lv.depth
        for dtile in doors:  # closing just this door must cut the cheese off
            o = [True] * NC
            o[lv.door[dtile]] = False
            on_path &= tuple(lv.cheese) not in reachable(lv, lv.start, o)
    out["R5_doors_on_path"] = bool(on_path)
    out["oracle_len"] = len(path) if path is not None else -1
    return out
