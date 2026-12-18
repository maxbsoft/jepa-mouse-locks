"""GPU renderer: the same 64x64 frames as fastrender.py / the ARCEngine game, for millions of training frames.

Idea: the picture is a fixed mosaic of 13x13 logical tiles (4 or 5 px wide). Each tile has a type (floor, wall,
door k closed/open, button k up/down, cheese) and a patch library maps (type, tile shape, local y, local x) -> color.
Then the mouse (or the red cross), the win sparkles and the HUD rows are drawn on top. Fully batched.

    R = TorchRenderer(levels, device)        # levels: list[rules.Level]
    frames = R.render(li, pos, opened, steps_left, lives_left, noise=True)   # [B,64,64] long, palette indices
"""

from __future__ import annotations

import numpy as np
import torch

from game import (BAR_EMPTY, BAR_FULL, BAR_HALF, BAR_LOW, BLACK, CELL, CHEESE_PIX, CROSS_PIX, DOOR_COLORS, GREY, HEART,
                  MOUSE_PIX, SIZES, SPARKLE_PIX, WALL_NOISE, WHITE, _filled, _open_door, _pressed, _ring, tile_rect)
from rules import NC, T

FLOOR, WALL, CHEESE_T = 0, 1, 2
DOOR_C, DOOR_O, BTN_U, BTN_D = 3, 3 + NC, 3 + 2 * NC, 3 + 3 * NC
N_TYPES = 3 + 4 * NC
NOISE = -2  # placeholder in the patch library: "wall noise goes here"
SHAPES = [(5, 5), (5, 4), (4, 5), (4, 4)]  # (h, w)


def _shape_id(h, w):
    return SHAPES.index((h, w))


def _patch_library() -> np.ndarray:
    lib = np.full((N_TYPES, 4, 5, 5), BLACK, np.int64)
    for si, (h, w) in enumerate(SHAPES):
        lib[FLOOR, si, :h, :w] = WHITE
        lib[WALL, si, :h, :w] = NOISE
        ch = np.full((h, w), WHITE, np.int64)
        if (h, w) == (5, 5):
            ch[CHEESE_PIX >= 0] = CHEESE_PIX[CHEESE_PIX >= 0]
        lib[CHEESE_T, si, :h, :w] = ch
        for k in range(NC):
            lib[DOOR_C + k, si, :h, :w] = _filled(w, h, DOOR_COLORS[k])
            lib[DOOR_O + k, si, :h, :w] = _open_door(w, h, DOOR_COLORS[k])
            if (h, w) == (5, 5):
                lib[BTN_U + k, si] = _ring(DOOR_COLORS[k])
                lib[BTN_D + k, si] = _pressed(DOOR_COLORS[k])
    return lib


class TorchRenderer:
    def __init__(s, levels, device="cpu"):
        s.dev = device
        s.wall = torch.tensor(np.stack([lv.wall for lv in levels]), device=device)
        s.door = torch.tensor(np.stack([lv.door for lv in levels]), device=device).long()
        s.btn = torch.tensor(np.stack([lv.btn for lv in levels]), device=device).long()
        s.cheese = torch.tensor(np.array([lv.cheese for lv in levels]), device=device).long()
        s.start = torch.tensor(np.array([lv.start for lv in levels]), device=device).long()
        s.budget = torch.tensor([lv.budget for lv in levels], device=device).long()
        s.lives = torch.tensor([lv.lives for lv in levels], device=device).long()
        s.lib = torch.tensor(_patch_library(), device=device)
        # per-pixel lookup tables for the map area
        tr = -np.ones((64, 64), np.int64)
        tc, ly, lx, sh = (np.zeros((64, 64), np.int64) for _ in range(4))
        mxy = np.zeros((T, T, 2), np.int64)
        for r in range(T):
            for c in range(T):
                x, y, w, h = tile_rect(r, c)
                tr[y:y + h, x:x + w], tc[y:y + h, x:x + w] = r, c
                ly[y:y + h, x:x + w] = np.arange(h)[:, None]
                lx[y:y + h, x:x + w] = np.arange(w)[None, :]
                sh[y:y + h, x:x + w] = _shape_id(h, w)
                mxy[r, c] = (y + (h - 3) // 2, x + (w - 3) // 2)
        s.map_px = torch.tensor(tr >= 0, device=device)
        s.tr, s.tc = torch.tensor(np.maximum(tr, 0), device=device), torch.tensor(tc, device=device)
        s.ly, s.lx, s.sh = (torch.tensor(a, device=device) for a in (ly, lx, sh))
        s.mxy = torch.tensor(mxy, device=device)
        s.mouse = torch.tensor(MOUSE_PIX.astype(np.int64), device=device)
        s.cross = torch.tensor(CROSS_PIX.astype(np.int64), device=device)
        s.sparkle = torch.tensor(SPARKLE_PIX.astype(np.int64), device=device)
        s.noise_cols = torch.tensor(WALL_NOISE, device=device)

    def tile_types(s, li, opened, won):
        """[B,13,13] tile types for levels li with doors `opened` [B,NC] bool."""
        wall, door, btn = s.wall[li], s.door[li], s.btn[li]
        B = li.shape[0]
        t = torch.where(wall, WALL, FLOOR).long()
        dk = door.clamp(min=0)
        op = torch.gather(opened.long(), 1, dk.flatten(1)).view(B, T, T).bool()
        t = torch.where(door >= 0, torch.where(op, DOOR_O + dk, DOOR_C + dk), t)
        bk = btn.clamp(min=0)
        down = torch.gather(opened.long(), 1, bk.flatten(1)).view(B, T, T).bool()
        t = torch.where(btn >= 0, torch.where(down, BTN_D + bk, BTN_U + bk), t)
        ch = s.cheese[li]
        b = torch.arange(B, device=s.dev)
        t[b, ch[:, 0], ch[:, 1]] = torch.where(won, torch.full_like(won, FLOOR, dtype=torch.long),
                                                torch.full_like(won, CHEESE_T, dtype=torch.long))
        return t

    def render(s, li, pos, opened, steps_left, lives_left, noise=True, generator=None):
        li, pos, opened = li.long(), pos.long(), opened.bool()
        steps_left, lives_left = steps_left.long(), lives_left.long()
        B = li.shape[0]
        b = torch.arange(B, device=s.dev)
        won = (pos == s.cheese[li]).all(1)
        types = s.tile_types(li, opened, won)                                    # [B,13,13]
        pt = types[:, s.tr, s.tc]                                                 # [B,64,64]
        f = s.lib[pt, s.sh, s.ly, s.lx]
        f = torch.where(s.map_px, f, torch.full_like(f, BLACK))
        wall_px = f == NOISE
        if noise:
            idx = torch.randint(len(WALL_NOISE), f.shape, device=s.dev, generator=generator)
            f = torch.where(wall_px, s.noise_cols[idx], f)
        else:
            f = torch.where(wall_px, torch.full_like(f, GREY), f)
        # HUD: hearts (rows 61-62) and the step bar (row 63)
        cols = torch.arange(64, device=s.dev)
        k_of_col = (63 - cols) // 4                                               # heart index for this column
        in_heart = ((63 - cols) % 4 < 3)[None] & (k_of_col[None] < lives_left[:, None])
        f[:, 61, :] = torch.where(in_heart, HEART, BLACK)
        f[:, 62, :] = f[:, 61, :]
        budget = s.budget[li]
        n = torch.round(64 * steps_left.float() / budget.float().clamp(min=1)).long()
        frac = steps_left.float() / budget.float().clamp(min=1)
        col = torch.where(frac > 0.5, BAR_FULL, torch.where(frac > 0.25, BAR_HALF, BAR_LOW))
        f[:, 63, :] = torch.where(cols[None] < n[:, None], col[:, None], torch.full_like(f[:, 63, :], BAR_EMPTY))
        # sparkles around the cheese when won (drawn over everything, under nothing)
        y0x0 = s.mxy[pos[:, 0], pos[:, 1]]                                        # mouse top-left [B,2]
        dead = (steps_left <= 0) & (lives_left <= 0)
        spr = torch.where(dead[:, None, None], s.cross[None], s.mouse[None])      # [B,3,3]
        dy, dx = torch.meshgrid(torch.arange(3, device=s.dev), torch.arange(3, device=s.dev), indexing="ij")
        yy, xx = y0x0[:, 0, None, None] + dy, y0x0[:, 1, None, None] + dx
        cur = f[b[:, None, None], yy, xx]
        f[b[:, None, None], yy, xx] = torch.where(spr >= 0, spr, cur)
        if won.any():
            wb = b[won]
            ch = s.cheese[li[wb]]
            cy, cx = s.mxy[ch[:, 0], ch[:, 1]][:, 0] - 1 - 1, s.mxy[ch[:, 0], ch[:, 1]][:, 1] - 1 - 1  # tile top-left - 1
            sy, sx = torch.meshgrid(torch.arange(7, device=s.dev), torch.arange(7, device=s.dev), indexing="ij")
            YY, XX = cy[:, None, None] + sy, cx[:, None, None] + sx
            cur = f[wb[:, None, None], YY, XX]
            f[wb[:, None, None], YY, XX] = torch.where(s.sparkle >= 0, s.sparkle, cur)
        return f
