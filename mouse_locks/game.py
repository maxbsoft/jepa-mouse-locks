"""Mouse & locks on the official ARC-AGI-3 engine (ARCEngine): 64x64 frames, ARC palette, ACTION1-4.

The logic is rules.py (logical 13x13 grid); this file only turns it into ARC sprites and frames.
Pixel layout: wall lines are 4 px thick, room tiles 5 x 5 px: 4*4 + 9*5 = 61 px (rows 0..60, columns 1..61).
HUD in the 3 bottom rows: hearts (extra lives) at rows 61-62 on the right, the step bar on row 63 (full width).
Walls flicker every action between three greys ("TV noise"): unpredictable, irrelevant to the task.

    from game import MouseLocks; from rules import generate
    g = MouseLocks([generate(seed=1, depth=2)])
    frames = g.perform_action(ActionInput(id=GameAction.ACTION4), raw=True).frame
"""

from __future__ import annotations

import numpy as np
from arcengine import ActionInput, ARCBaseGame, Camera, GameAction, Level, Sprite

import rules
from rules import NC, T

WALL_W, CELL = 4, 5
MARGIN = 1  # left margin; the map starts at the top row
SIZES = [WALL_W if i % 4 == 0 else CELL for i in range(T)]
OFF = list(np.cumsum([MARGIN] + SIZES[:-1]))   # x offsets
OFF_Y = list(np.cumsum([0] + SIZES[:-1]))      # y offsets
BAR_ROW, HEART_ROWS = 63, (61, 62)
BAR_FULL, BAR_HALF, BAR_LOW, BAR_EMPTY, HEART = 14, 11, 8, 1, 8  # empty track off-white: not a noise color
# ARC-AGI-3 palette indices
BLACK, WHITE, GREY_L, GREY, GREY_D = 5, 0, 2, 3, 4
DOOR_COLORS = [8, 9, 14, 15]            # red, blue, green, purple
CHEESE, MOUSE, EAR, EYE = 11, 12, 7, 5  # yellow, orange, pink, black
WALL_NOISE = [GREY_L, GREY, GREY_D]
ACTION_TO_MOVE = {GameAction.ACTION1: 0, GameAction.ACTION2: 1, GameAction.ACTION3: 2, GameAction.ACTION4: 3}


def tile_rect(r, c):
    return int(OFF[c]), int(OFF_Y[r]), SIZES[c], SIZES[r]  # x, y, w, h


def hud(steps_left: int, budget: int, lives: int) -> np.ndarray:
    """[3,64] rows 61..63: hearts (3x2 red blocks from the right, 1 px gaps) and the step bar."""
    h = np.full((3, 64), BLACK, np.int8)
    for k in range(lives):
        x = 63 - 4 * k
        h[0:2, x - 2:x + 1] = HEART
    n = int(round(64 * steps_left / max(1, budget)))
    frac = steps_left / max(1, budget)
    h[2, :] = BAR_EMPTY
    h[2, :n] = BAR_FULL if frac > 0.5 else BAR_HALF if frac > 0.25 else BAR_LOW
    return h


def _filled(w, h, color):
    return np.full((h, w), color, np.int8)


def _ring(color):  # unpressed button: a ring on the floor
    a = np.full((CELL, CELL), WHITE, np.int8)
    a[0, :] = a[-1, :] = a[:, 0] = a[:, -1] = color
    return a


def _pressed(color):  # pressed button: filled, with a white dot
    a = np.full((CELL, CELL), color, np.int8)
    a[2, 2] = WHITE
    return a


def _open_door(w, h, color):  # open door: floor with colored corners, so you can still see where it is
    a = np.full((h, w), WHITE, np.int8)
    for y, x in ((0, 0), (0, w - 1), (h - 1, 0), (h - 1, w - 1)):
        a[y, x] = color
    return a


CHEESE_PIX = np.array([[-1, -1, -1, -1, CHEESE],
                       [-1, -1, -1, CHEESE, CHEESE],
                       [-1, -1, CHEESE, BLACK, CHEESE],
                       [-1, CHEESE, CHEESE, CHEESE, CHEESE],
                       [CHEESE, CHEESE, BLACK, CHEESE, CHEESE]], np.int8)
MOUSE_PIX = np.array([[EAR, MOUSE, EAR],
                      [MOUSE, EYE, MOUSE],
                      [MOUSE, MOUSE, MOUSE]], np.int8)
DEAD = 8  # red cross where the mouse was: out of steps and out of lives
CROSS_PIX = np.array([[DEAD, -1, DEAD],
                      [-1, DEAD, -1],
                      [DEAD, -1, DEAD]], np.int8)


EAT_FRAMES = 5  # the win animation: the cheese disappears bite by bite
# order in which cheese pixels disappear (right/top first), and yellow sparkles around the tile in the last frame
_cy, _cx = np.nonzero(CHEESE_PIX >= 0)
BITE_ORDER = sorted(zip(_cy.tolist(), _cx.tolist()), key=lambda p: (-p[1], p[0]))
SPARKLE_PIX = np.full((7, 7), -1, np.int8)
for _y, _x in ((0, 0), (0, 3), (0, 6), (3, 0), (3, 6), (6, 0), (6, 3), (6, 6)):
    SPARKLE_PIX[_y, _x] = CHEESE
CHEW_PIX = np.array([[EAR, MOUSE, EAR],
                     [MOUSE, MOUSE, MOUSE],
                     [MOUSE, EYE, MOUSE]], np.int8)


def eaten_cheese(k: int) -> np.ndarray:
    """Cheese sprite after k of EAT_FRAMES bites."""
    a = CHEESE_PIX.copy()
    n = int(np.ceil(len(BITE_ORDER) * k / EAT_FRAMES))
    for y, x in BITE_ORDER[:n]:
        a[y, x] = -1
    return a


def is_dead(steps_left: int, lives_left: int) -> bool:
    return steps_left <= 0 and lives_left <= 0


class MouseLocks(ARCBaseGame):
    def __init__(self, levels: list[rules.Level], seed: int = 0, noise: bool = True):
        self.rl = levels
        self.noise = noise
        self.rng = np.random.default_rng(seed)
        arc_levels = [self._build(lv, i) for i, lv in enumerate(levels)]
        super().__init__(game_id="mouse-locks", levels=arc_levels, camera=Camera(background=BLACK, letter_box=BLACK),
                         available_actions=[1, 2, 3, 4], seed=seed)

    # ---------- building
    def _build(self, lv: rules.Level, i: int) -> Level:
        board = np.full((64, 64), BLACK, np.int8)
        for r in range(T):
            for c in range(T):
                x, y, w, h = tile_rect(r, c)
                board[y:y + h, x:x + w] = GREY if lv.wall[r, c] else WHITE
        sprites = [Sprite(board, name="board", layer=0, collidable=False),
                   Sprite(hud(lv.budget, lv.budget, lv.lives), name="hud", x=0, y=61, layer=1, collidable=False)]
        for r, c in np.argwhere(lv.door >= 0):
            x, y, w, h = tile_rect(r, c)
            col = DOOR_COLORS[lv.door[r, c]]
            sprites.append(Sprite(_filled(w, h, col), name=f"door{lv.door[r, c]}", x=x, y=y, layer=1, collidable=False))
        for r, c in np.argwhere(lv.btn >= 0):
            x, y, _, _ = tile_rect(r, c)
            sprites.append(Sprite(_ring(DOOR_COLORS[lv.btn[r, c]]), name=f"btn{lv.btn[r, c]}", x=x, y=y, layer=1,
                                  collidable=False))
        x, y, _, _ = tile_rect(*lv.cheese)
        sprites.append(Sprite(CHEESE_PIX, name="cheese", x=x, y=y, layer=2, collidable=False))
        sprites.append(Sprite(SPARKLE_PIX, name="sparkle", x=x - 1, y=y - 1, layer=4, collidable=False, visible=False))
        sprites.append(Sprite(MOUSE_PIX, name="mouse", x=0, y=0, layer=3, collidable=False))
        return Level(sprites, grid_size=(64, 64), name=f"level{i}", data=dict(seed=lv.seed, depth=lv.depth))

    # ---------- state
    def on_set_level(self, level: Level) -> None:
        self.lv = self.rl[self.level_index]
        self.lives_left = self.lv.lives
        self.anim = None
        self._restart_attempt()
        self.last_info = "start"

    def _restart_attempt(self):
        self.pos = tuple(self.lv.start)
        self.opened = tuple([False] * NC)
        self.steps_left = self.lv.budget
        self._sync()

    def _sprite(self, name):
        return self.current_level.get_sprites_by_name(name)[0]

    def _sync(self):
        lv = self.lv
        x, y, w, h = tile_rect(*self.pos)
        m = self._sprite("mouse")
        m.set_position(x + (w - 3) // 2, y + (h - 3) // 2)
        m.pixels = CROSS_PIX if is_dead(self.steps_left, self.lives_left) else MOUSE_PIX
        for r, c in np.argwhere(lv.door >= 0):
            k = int(lv.door[r, c])
            _, _, w, h = tile_rect(r, c)
            s = self._sprite(f"door{k}")
            s.pixels = _open_door(w, h, DOOR_COLORS[k]) if self.opened[k] else _filled(w, h, DOOR_COLORS[k])
        for k in lv.chain:
            self._sprite(f"btn{k}").pixels = _pressed(DOOR_COLORS[k]) if self.opened[k] else _ring(DOOR_COLORS[k])
        self._sprite("hud").pixels = hud(self.steps_left, lv.budget, self.lives_left)
        if self.noise:
            b = self._sprite("board").pixels
            wall_px = np.isin(b, [GREY] + WALL_NOISE)
            b[wall_px] = self.rng.choice(WALL_NOISE, size=int(wall_px.sum()))

    def state(self):
        return dict(pos=self.pos, opened=self.opened, level=self.level_index, steps_left=self.steps_left,
                    lives_left=self.lives_left)

    # ---------- one action
    def _eat_frame(self):
        """One frame of the win animation (the engine renders a frame after every step() call)."""
        self.anim += 1
        self._sprite("cheese").pixels = eaten_cheese(self.anim)
        self._sprite("mouse").pixels = CHEW_PIX if self.anim % 2 else MOUSE_PIX
        if self.anim >= EAT_FRAMES:
            self._sprite("mouse").pixels = MOUSE_PIX
            self._sprite("sparkle").set_visible(True)
            self.anim = None
            self.complete_action()
            self.next_level()

    def step(self) -> None:
        if self.anim is not None:  # playing the win animation
            self._eat_frame()
            return
        a = ACTION_TO_MOVE.get(self.action.id)
        if a is not None:
            self.pos, self.opened, self.last_info = rules.step(self.lv, self.pos, self.opened, a)
            self.steps_left -= 1
            if self.pos == tuple(self.lv.cheese):
                self._sync()
                self.anim = 0  # first frame: the mouse stands on the cheese; the next frames eat it
                return
            elif self.steps_left <= 0 and self.lives_left > 0:  # out of steps: a heart burns, the level restarts
                self.lives_left -= 1
                self.last_info = "life_lost"
                self._restart_attempt()
            elif self.steps_left <= 0:
                self.last_info = "game_over"
                self._sync()
                self.lose()
            else:
                self._sync()
        self.complete_action()


def frame_of(game: MouseLocks, action: GameAction) -> np.ndarray:
    """Perform one action and return the last 64x64 frame (palette indices)."""
    fd = game.perform_action(ActionInput(id=action), raw=True)
    return np.asarray(fd.frame[-1]) if fd.frame else None
