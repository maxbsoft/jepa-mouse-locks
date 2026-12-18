"""Fast batched renderer for training: draws the same 64x64 frames as game.py (ARCEngine) from (level, state).

Training needs millions of frames; storing them costs ~4 KB each. We store levels + states and draw frames on the
fly. `tests_env.py` checks this renderer against the official engine pixel by pixel (wall noise excluded).

Numpy only (the same index tricks port 1:1 to torch on the GPU).
"""

from __future__ import annotations

import numpy as np

import rules
from game import (BLACK, CELL, CHEESE_PIX, CROSS_PIX, DOOR_COLORS, GREY, MOUSE_PIX, WALL_NOISE, WHITE, _filled,
                  _open_door, _pressed, _ring, eaten_cheese, hud, is_dead, tile_rect, SPARKLE_PIX, EAT_FRAMES)
from rules import NC, T


class LevelPack:
    """Precomputed per-level layers for a batch of levels."""

    def __init__(s, levels: list[rules.Level]):
        n = len(levels)
        s.levels = levels
        s.base = np.full((n, 64, 64), BLACK, np.int8)            # floor + walls (walls GREY), cheese
        s.wall_mask = np.zeros((n, 64, 64), bool)                # where the noise goes
        s.door_closed = np.full((n, NC, 64, 64), -1, np.int8)    # per color: pixels when closed (-1 = untouched)
        s.door_open = np.full((n, NC, 64, 64), -1, np.int8)
        s.btn_up = np.full((n, NC, 64, 64), -1, np.int8)
        s.btn_down = np.full((n, NC, 64, 64), -1, np.int8)
        s.mouse_xy = np.zeros((T, T, 2), np.int16)               # top-left pixel of the mouse sprite per tile
        for r in range(T):
            for c in range(T):
                x, y, w, h = tile_rect(r, c)
                s.mouse_xy[r, c] = (x + (w - 3) // 2, y + (h - 3) // 2)
        for i, lv in enumerate(levels):
            b = s.base[i]
            for r in range(T):
                for c in range(T):
                    x, y, w, h = tile_rect(r, c)
                    b[y:y + h, x:x + w] = GREY if lv.wall[r, c] else WHITE
                    if lv.wall[r, c]:
                        s.wall_mask[i, y:y + h, x:x + w] = True
            for r, c in np.argwhere(lv.door >= 0):
                k = int(lv.door[r, c])
                x, y, w, h = tile_rect(r, c)
                s.door_closed[i, k, y:y + h, x:x + w] = _filled(w, h, DOOR_COLORS[k])
                s.door_open[i, k, y:y + h, x:x + w] = _open_door(w, h, DOOR_COLORS[k])
            for r, c in np.argwhere(lv.btn >= 0):
                k = int(lv.btn[r, c])
                x, y, _, _ = tile_rect(r, c)
                s.btn_up[i, k, y:y + CELL, x:x + CELL] = _ring(DOOR_COLORS[k])
                s.btn_down[i, k, y:y + CELL, x:x + CELL] = _pressed(DOOR_COLORS[k])
            x, y, _, _ = tile_rect(*lv.cheese)
            patch = b[y:y + CELL, x:x + CELL]
            patch[CHEESE_PIX >= 0] = CHEESE_PIX[CHEESE_PIX >= 0]

    def render(s, li: np.ndarray, pos: np.ndarray, opened: np.ndarray, steps_left=None, lives_left=None,
               rng=None, noise=True) -> np.ndarray:
        """li [B] level index, pos [B,2] tile, opened [B,NC] bool, steps_left/lives_left [B] -> frames [B,64,64] int8."""
        f = s.base[li].copy()
        if steps_left is not None:
            for b in range(len(li)):
                lv = s.levels[li[b]]
                f[b, 61:64] = hud(int(steps_left[b]), lv.budget, int(lives_left[b]))
        if noise and rng is not None:
            m = s.wall_mask[li]
            f[m] = rng.choice(np.array(WALL_NOISE, np.int8), size=int(m.sum()))
        for k in range(NC):
            o = opened[:, k][:, None, None]
            for layer in (np.where(o, s.door_open[li, k], s.door_closed[li, k]),
                          np.where(o, s.btn_down[li, k], s.btn_up[li, k])):
                put = layer >= 0
                f[put] = layer[put]
        xy = s.mouse_xy[pos[:, 0], pos[:, 1]]
        for b in range(len(li)):
            x, y = int(xy[b, 0]), int(xy[b, 1])
            lv = s.levels[li[b]]
            if tuple(int(v) for v in pos[b]) == tuple(lv.cheese):  # won: the final frame of the eating animation
                cx, cy, _, _ = tile_rect(*lv.cheese)
                f[b, cy:cy + CELL, cx:cx + CELL] = WHITE
                sp = f[b, cy - 1:cy + 6, cx - 1:cx + 6]
                sp[SPARKLE_PIX >= 0] = SPARKLE_PIX[SPARKLE_PIX >= 0]
            dead = steps_left is not None and is_dead(int(steps_left[b]), int(lives_left[b]))
            sprite = CROSS_PIX if dead else MOUSE_PIX
            patch = f[b, y:y + 3, x:x + 3]
            patch[sprite >= 0] = sprite[sprite >= 0]  # the cross has transparent pixels
        return f
