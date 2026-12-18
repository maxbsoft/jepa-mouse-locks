"""World 2 "mouse & locks": rooms seen from above, cheese locked behind colored doors.

Stepping on a button of color c opens the door of color c forever. The agent is never told this rule:
it only sees pictures (one-hot channels) and has to learn what its actions do.

depth k = number of doors on the way to the cheese; the button of door i lies behind door i-1,
so the plan is a chain: button 1 -> door 1 -> button 2 -> ... -> cheese.
"""

from __future__ import annotations

from collections import deque

import numpy as np
import torch

R, M = 3, 3                     # rooms per side, room interior size
T = R * (M + 1) + 1             # tiles per side (13)
NC = 4                          # colors
CH_WALL, CH_AGENT, CH_CHEESE, CH_DOOR, CH_BTN = 0, 1, 2, 3, 3 + NC
NCH = 3 + 2 * NC                # 11 channels
MOVES = np.array([[-1, 0], [1, 0], [0, -1], [0, 1]])
ACT_NAMES = ["up", "down", "left", "right"]


def _room_cells(i, j):
    r0, c0 = 1 + i * (M + 1), 1 + j * (M + 1)
    return [(r, c) for r in range(r0, r0 + M) for c in range(c0, c0 + M)]


def make_level(rng: np.random.Generator, depth: int) -> dict:
    """Random spanning tree of R x R rooms, `depth` doors on the start->cheese path."""
    wall = np.ones((T, T), bool)
    for i in range(R):
        for j in range(R):
            for r, c in _room_cells(i, j):
                wall[r, c] = False
    rooms = [(i, j) for i in range(R) for j in range(R)]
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

    tree, gap = [], {}
    for a, b in cand:
        if find(a) != find(b):
            parent[find(a)] = find(b)
            tree.append((a, b))
            (ia, ja), (ib, jb) = rooms[a], rooms[b]
            if ib == ia + 1:  # vertical neighbors
                tile = ((ia + 1) * (M + 1), 1 + ja * (M + 1) + int(rng.integers(M)))
            else:
                tile = (1 + ia * (M + 1) + int(rng.integers(M)), (ja + 1) * (M + 1))
            wall[tile] = False
            gap[(a, b)] = gap[(b, a)] = tile
    adj = {k: [] for k in range(len(rooms))}
    for a, b in tree:
        adj[a].append(b)
        adj[b].append(a)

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
        s, c = rng.choice(len(rooms), 2, replace=False)
        path = room_path(int(s), int(c))
        if len(path) - 1 >= max(depth, 1):
            break
    path_edges = list(zip(path[:-1], path[1:]))
    chosen = sorted(rng.choice(len(path_edges), depth, replace=False).tolist())
    door_edges = [path_edges[k] for k in chosen]
    colors = rng.permutation(NC)[:depth]

    # components after cutting the doors; comp[i] = rooms reachable before door i+1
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

    comps = [comp_of(int(s))] + [comp_of(e[1]) for e in door_edges]
    door = -np.ones((T, T), np.int8)
    btn = -np.ones((T, T), np.int8)
    used = set()

    def free_cell(room_set):
        cells = [x for rm in sorted(room_set) for x in _room_cells(*rooms[rm]) if x not in used]
        x = cells[int(rng.integers(len(cells)))]
        used.add(x)
        return x

    start = free_cell({int(s)})
    cheese = free_cell({int(c)})
    for i, e in enumerate(door_edges):
        door[gap[e]] = colors[i]
        btn[free_cell(comps[i])] = colors[i]
    chain = -np.ones(NC, np.int8)
    chain[:depth] = colors  # door colors in the order they must be opened (used only for diverse training starts)
    return dict(wall=wall, door=door, btn=btn, cheese=np.array(cheese), start=np.array(start), depth=depth, chain=chain)


def make_levels(seed: int, n: int, depths=(0, 1, 2, 3)) -> dict:
    rng = np.random.default_rng(seed)
    lv = [make_level(rng, int(depths[k % len(depths)])) for k in range(n)]
    return {k: np.stack([x[k] for x in lv]) for k in lv[0]}


def step_np(lv: dict, pos: np.ndarray, opened: np.ndarray, act: np.ndarray):
    """Batched true dynamics. pos [B,2], opened [B,NC] bool, act [B] -> new pos, opened."""
    b = np.arange(len(pos))
    nxt = pos + MOVES[act]
    blocked = lv["wall"][b, nxt[:, 0], nxt[:, 1]].copy()
    dc = lv["door"][b, nxt[:, 0], nxt[:, 1]]
    blocked |= (dc >= 0) & ~opened[b, np.clip(dc, 0, None)]
    pos = np.where(blocked[:, None], pos, nxt)
    bc = lv["btn"][b, pos[:, 0], pos[:, 1]]
    opened = opened.copy()
    m = bc >= 0
    opened[b[m], bc[m]] = True
    return pos, opened


def reachable(lv1: dict, start, opened) -> set:
    """Tiles reachable from start with the given doors open (no button presses)."""
    seen, q = {tuple(start)}, deque([tuple(start)])
    while q:
        r, c = q.popleft()
        for dr, dc in MOVES:
            t = (r + dr, c + dc)
            if t in seen or lv1["wall"][t]:
                continue
            d = lv1["door"][t]
            if d >= 0 and not opened[d]:
                continue
            seen.add(t)
            q.append(t)
    return seen


def oracle_path(lv1: dict, start, opened0=None):
    """Shortest action sequence to the cheese with the TRUE rules (BFS over position x open doors)."""
    opened0 = np.zeros(NC, bool) if opened0 is None else opened0
    s0 = (int(start[0]), int(start[1]), int(sum(1 << k for k in range(NC) if opened0[k])))
    prev, q = {s0: None}, deque([s0])
    goal = tuple(int(x) for x in lv1["cheese"])
    while q:
        u = q.popleft()
        if (u[0], u[1]) == goal:
            acts = []
            while prev[u] is not None:
                u, a = prev[u]
                acts.append(a)
            return acts[::-1]
        for a, (dr, dc) in enumerate(MOVES):
            r, c, m = u[0] + dr, u[1] + dc, u[2]
            if lv1["wall"][r, c]:
                continue
            d = lv1["door"][r, c]
            if d >= 0 and not (m >> d) & 1:
                continue
            bc = lv1["btn"][r, c]
            if bc >= 0:
                m |= 1 << bc
            v = (r, c, m)
            if v not in prev:
                prev[v] = (u, a)
                q.append(v)
    return None


def random_walks(lv: dict, steps: int, seed: int, persist: float = 0.6, diverse: bool = False):
    """Persistent random walks. Returns pos [L,S+1,2], opened, act.
    diverse=False: start on a random tile of the start component, all doors closed.
    diverse=True (EXP-0004): first open k ~ U{0..depth-1} doors of the chain, then start on a random tile reachable
    with them open. Only the variety of situations changes; the rules and the agent are the same."""
    rng = np.random.default_rng(seed)
    L = len(lv["wall"])
    pos = np.zeros((L, 2), np.int64)
    opened = np.zeros((L, NC), bool)
    for k in range(L):
        one = {key: lv[key][k] for key in lv}
        if diverse:
            n_open = int(rng.integers(max(int(one["depth"]), 1)))  # 0..depth-1: at least one door is left to open
            opened[k, one["chain"][:n_open]] = True
        cells = sorted(reachable(one, one["start"], opened[k]))
        pos[k] = cells[int(rng.integers(len(cells)))]
    a = rng.integers(4, size=L)
    P = np.zeros((L, steps + 1, 2), np.int16)
    O = np.zeros((L, steps + 1, NC), bool)
    A = np.zeros((L, steps), np.int8)
    P[:, 0], O[:, 0] = pos, opened
    bumped = np.zeros(L, bool)
    for t in range(steps):
        new = rng.integers(4, size=L)
        a = np.where((rng.random(L) < persist) & ~bumped, a, new)  # keep going, turn after hitting a wall
        old = pos
        pos, opened = step_np(lv, pos, opened, a)
        bumped = (pos == old).all(1)
        A[:, t], P[:, t + 1], O[:, t + 1] = a, pos, opened
    return P, O, A


class TorchLevels:
    """Levels on device; renders observations for (level index, agent pos, open doors)."""

    def __init__(self, lv: dict, device):
        self.wall = torch.as_tensor(lv["wall"], device=device).float()
        self.door = torch.as_tensor(lv["door"], device=device).long()
        self.btn = torch.as_tensor(lv["btn"], device=device).long()
        self.cheese = torch.as_tensor(lv["cheese"], device=device).long()
        self.device = device

    def render(self, li: torch.Tensor, pos: torch.Tensor, opened: torch.Tensor) -> torch.Tensor:
        B = li.shape[0]
        obs = torch.zeros(B, NCH, T, T, device=self.device)
        b = torch.arange(B, device=self.device)
        obs[:, CH_WALL] = self.wall[li]
        obs[b, CH_AGENT, pos[:, 0].long(), pos[:, 1].long()] = 1
        ch = self.cheese[li]
        obs[b, CH_CHEESE, ch[:, 0], ch[:, 1]] = 1
        door, btn = self.door[li], self.btn[li]
        for c in range(NC):
            obs[:, CH_DOOR + c] = ((door == c) & ~opened[:, c, None, None].bool()).float()
            obs[:, CH_BTN + c] = (btn == c).float()
        return obs

    def goal(self, li: torch.Tensor) -> torch.Tensor:
        """Goal picture: the mouse on the cheese, every door open."""
        return self.render(li, self.cheese[li], torch.ones(li.shape[0], NC, dtype=torch.bool, device=self.device))
