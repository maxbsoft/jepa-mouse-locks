"""Checks for the mouse-locks environment. Run: .venv/bin/python -m pytest -q tests_env.py"""

import numpy as np
from arcengine import ActionInput, GameAction

import rules
from fastrender import LevelPack
from game import WALL_NOISE, MouseLocks

ACT = [GameAction.ACTION1, GameAction.ACTION2, GameAction.ACTION3, GameAction.ACTION4]


def test_generator_rules_hold():
    for s in range(800):
        v = rules.validate(rules.generate(10_000 + s, s % 4))
        assert all(x for k, x in v.items() if k.startswith("R")), (s, v)


def test_generator_is_deterministic_and_diverse():
    a, b = rules.generate(5, 2), rules.generate(5, 2)
    assert (a.wall == b.wall).all() and (a.door == b.door).all() and a.start == b.start
    walls = {rules.generate(s, 1).wall.tobytes() for s in range(300)}
    assert len(walls) > 250


def test_oracle_is_optimal_and_wins_in_engine():
    for s in range(30):
        lv = rules.generate(20_000 + s, s % 4)
        path = rules.oracle(lv)
        g = MouseLocks([lv], seed=s)
        g.perform_action(ActionInput(id=GameAction.RESET), raw=True)
        for a in path:
            fd = g.perform_action(ActionInput(id=ACT[a]), raw=True)
        assert fd.state.name == "WIN"
        frames = [np.asarray(x) for x in fd.frame]
        assert len(frames) >= 6, "the win plays an eating animation"
        cheese_px = [(f == 11).sum() for f in frames]
        assert cheese_px[0] > cheese_px[-2] and all(a >= b for a, b in zip(cheese_px, cheese_px[1:-1]))
        # the renderer draws the same final frame (walls excluded: noise)
        pack = LevelPack([lv])
        mine = pack.render(np.array([0]), np.array([g.pos]), np.array([g.opened]), np.array([g.steps_left]),
                           np.array([g.lives_left]), noise=False)[0]
        noise = np.isin(frames[-1], WALL_NOISE)
        assert (mine[~noise] == frames[-1][~noise]).all()
        # no shorter path exists: BFS from the start never reaches the cheese in fewer steps (oracle is BFS)
        assert len(path) == rules.validate(lv)["oracle_len"]


def test_toggle_closes_the_door_again():
    lv = next(lv for lv in (rules.generate(30_000 + s, 1) for s in range(100)))
    b = tuple(int(x) for x in np.argwhere(lv.btn >= 0)[0])
    col = int(lv.btn[b])
    # walk onto the button, off it, and on again: the door must be open, then closed
    path = rules.oracle(lv)
    pos, op = lv.start, (False,) * rules.NC
    for a in path:
        pos, op, info = rules.step(lv, pos, op, a)
        if info == "toggle":
            break
    assert op[col]
    for a in range(4):  # step off and back on
        p2, o2, i2 = rules.step(lv, pos, op, a)
        if i2 == "move":
            back = {0: 1, 1: 0, 2: 3, 3: 2}[a]
            p3, o3, i3 = rules.step(lv, p2, o2, back)
            assert i3 == "toggle" and not o3[col]
            return
    raise AssertionError("button had no free neighbour")


def test_fast_renderer_matches_engine_pixel_by_pixel():
    rng = np.random.default_rng(0)
    levels = [rules.generate(40_000 + s, s % 4) for s in range(12)]
    pack = LevelPack(levels)
    deaths = []
    for i, lv in enumerate(levels):
        g = MouseLocks([lv], seed=i)
        f = np.asarray(g.perform_action(ActionInput(id=GameAction.RESET), raw=True).frame[-1])
        st = rules.initial_state(lv)
        for t in range(3 * lv.budget):  # long enough to burn lives
            mine = pack.render(np.array([i]), np.array([st["pos"]]), np.array([st["opened"]]),
                               np.array([st["steps_left"]]), np.array([st["lives_left"]]), noise=False)[0]
            noise = np.isin(f, WALL_NOISE)
            assert (mine[~noise] == f[~noise]).all(), (i, t)
            a = int(rng.integers(4))
            st = rules.play_step(lv, st, a)
            fd = g.perform_action(ActionInput(id=ACT[a]), raw=True)
            assert (g.pos, g.opened, g.steps_left, g.lives_left) == (st["pos"], st["opened"], st["steps_left"], st["lives_left"])
            if st["event"] in ("win", "game_over"):
                assert fd.state.name == ("WIN" if st["event"] == "win" else "GAME_OVER")
                if st["event"] == "game_over":  # the last frame shows the red cross, and the renderer agrees
                    f = np.asarray(fd.frame[-1])
                    mine = pack.render(np.array([i]), np.array([st["pos"]]), np.array([st["opened"]]),
                                       np.array([st["steps_left"]]), np.array([st["lives_left"]]), noise=False)[0]
                    noise = np.isin(f, WALL_NOISE)
                    assert (mine[~noise] == f[~noise]).all() and (f == 8).sum() >= 5
                    deaths.append(i)
                break
            f = np.asarray(fd.frame[-1])
    assert deaths, "random walks should die at least once in 12 levels"


def test_budget_and_lives():
    for s in range(200):
        lv = rules.generate(60_000 + s, s % 4)
        assert lv.lives == lv.depth and lv.budget >= len(rules.oracle(lv)) + 8
    lv = rules.generate(60_001, 2)
    st, events = rules.initial_state(lv), []
    while st["event"] not in ("game_over", "win"):  # bump into the first wall forever: burns every life
        st = rules.play_step(lv, st, 0 if not lv.wall[st["pos"][0] - 1, st["pos"][1]] else 0)
        events.append(st["event"])
    assert events.count("life_lost") == lv.lives or "win" in events


def test_noise_changes_only_walls_and_not_the_rules():
    lv = rules.generate(50_000, 2)
    g1, g2 = MouseLocks([lv], seed=1, noise=True), MouseLocks([lv], seed=2, noise=True)
    f1 = np.asarray(g1.perform_action(ActionInput(id=GameAction.RESET), raw=True).frame[-1])
    f2 = np.asarray(g2.perform_action(ActionInput(id=GameAction.RESET), raw=True).frame[-1])
    diff = f1 != f2
    assert diff.any() and np.isin(f1[diff], WALL_NOISE).all() and np.isin(f2[diff], WALL_NOISE).all()


def test_torch_renderer_matches_numpy_renderer():
    import torch
    from torch_render import TorchRenderer
    rng = np.random.default_rng(1)
    levels = [rules.generate(80_000 + s, s % 4) for s in range(16)]
    pack, tr = LevelPack(levels), TorchRenderer(levels)
    states = []
    for i, lv in enumerate(levels):
        st = rules.initial_state(lv)
        for t in range(3 * lv.budget):
            states.append((i, st))
            st = rules.play_step(lv, st, int(rng.integers(4)))
            if st["event"] in ("win", "game_over"):
                states.append((i, st))
                break
        path = rules.oracle(lv)  # also a won state for every level
        st = rules.initial_state(lv)
        for a in path:
            st = rules.play_step(lv, st, a)
        states.append((i, st))
    li = np.array([i for i, _ in states])
    pos = np.array([st["pos"] for _, st in states])
    op = np.array([st["opened"] for _, st in states])
    sl = np.array([st["steps_left"] for _, st in states])
    ll = np.array([st["lives_left"] for _, st in states])
    a = pack.render(li, pos, op, sl, ll, noise=False)
    b = tr.render(*(torch.tensor(x) for x in (li, pos, op, sl, ll)), noise=False).numpy()
    bad = np.nonzero((a != b).reshape(len(a), -1).any(1))[0]
    assert len(bad) == 0, f"{len(bad)} of {len(a)} frames differ, first {bad[:5]}"
    nb = tr.render(*(torch.tensor(x) for x in (li, pos, op, sl, ll)), noise=True).numpy()
    diff = nb != b
    assert np.isin(nb[diff], WALL_NOISE).all() and np.isin(b[diff], WALL_NOISE).all()
