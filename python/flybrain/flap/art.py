"""The game's look for videos: a chunky pixel-art scene with a cartoon fruit fly.

Only videos use this. The fly's eyes ray-cast the plain geometry in view.py, so restyling here never changes what
the brain sees. Everything is drawn at game resolution and scaled up with nearest-neighbour for crisp pixels.
"""

from __future__ import annotations

import math

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from game import FRAME_MS

FONT = "C:/Windows/Fonts/arialbd.ttf"

SKY_TOP, SKY_LOW = (96, 186, 214), (178, 228, 236)
CLOUD, CLOUD_SHADE = (250, 252, 252), (222, 238, 242)
HILL_FAR, HILL_NEAR = (128, 196, 140), (84, 168, 96)
TREE, TREE_DARK = (58, 140, 74), (44, 112, 58)
PIPE_LIGHT, PIPE, PIPE_DARK, OUTLINE = (176, 222, 96), (118, 190, 54), (78, 140, 34), (40, 56, 30)
GRASS_A, GRASS_B, SOIL, SOIL_DOT = (132, 206, 72), (108, 184, 56), (222, 206, 150), (204, 186, 128)
BODY, BODY_DARK, BAND, EYE, EYE_SHINE = (232, 190, 92), (190, 142, 58), (120, 78, 40), (214, 40, 36), (255, 200, 190)
WING, WING_EDGE = (236, 246, 255, 190), (150, 170, 190, 255)


def _backdrop(w: int, h: int, ground: int, seed: int = 3) -> tuple[np.ndarray, np.ndarray]:
    """Two wide, seamlessly tiling layers: the sky with clouds (slow) and hills with trees (faster)."""
    rng = np.random.default_rng(seed)
    W = 2 * w
    sky = Image.new("RGB", (W, h))
    px = sky.load()
    for y in range(h):
        f = min(y / max(ground, 1), 1.0)
        c = tuple(int(a + (b - a) * f) for a, b in zip(SKY_TOP, SKY_LOW))
        for x in range(W):
            px[x, y] = c
    d = ImageDraw.Draw(sky)
    for _ in range(7):
        cx, cy, s = int(rng.uniform(0, W)), int(rng.uniform(30, ground * 0.45)), rng.uniform(0.7, 1.3)
        for dx in (-W, 0, W):
            for ox, oy, r in ((-18, 4, 12), (0, -4, 16), (18, 2, 13), (8, 8, 12), (-8, 8, 11)):
                rr = r * s
                x0, y0 = cx + dx + ox * s, cy + oy * s
                d.ellipse([x0 - rr, y0 - rr + 3, x0 + rr, y0 + rr + 3], fill=CLOUD_SHADE)
            for ox, oy, r in ((-18, 4, 12), (0, -4, 16), (18, 2, 13), (8, 8, 12), (-8, 8, 11)):
                rr = r * s
                x0, y0 = cx + dx + ox * s, cy + oy * s
                d.ellipse([x0 - rr, y0 - rr, x0 + rr, y0 + rr], fill=CLOUD)

    hills = Image.new("RGBA", (W, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(hills)
    for colour, base, amp, waves in ((HILL_FAR, ground - 70, 22, (2, 5)), (HILL_NEAR, ground - 34, 14, (3, 7))):
        pts = [(0, ground)]
        for x in range(W + 1):
            t = 2 * math.pi * x / W
            y = base - amp * (0.6 * math.sin(waves[0] * t + base) + 0.4 * math.sin(waves[1] * t + 1.7))
            pts.append((x, y))
        pts.append((W, ground))
        d.polygon(pts, fill=colour)
    for _ in range(14):  # round trees along the near hills
        x = int(rng.uniform(0, W))
        t = 2 * math.pi * x / W
        y = ground - 34 - 14 * (0.6 * math.sin(3 * t + ground - 34) + 0.4 * math.sin(7 * t + 1.7))
        r = rng.uniform(7, 12)
        for dx in (-W, 0, W):
            d.rectangle([x + dx - 1, y - 2, x + dx + 1, y + 6], fill=BAND)
            d.ellipse([x + dx - r, y - 2 * r, x + dx + r, y], fill=TREE_DARK)
            d.ellipse([x + dx - r + 2, y - 2 * r, x + dx + r - 3, y - 4], fill=TREE)
    return np.asarray(sky), np.asarray(hills)


def _ground_strip(w: int, depth: int) -> np.ndarray:
    """A tiling ground: a striped grass band over sandy soil (2 x w wide so it can scroll)."""
    W = 2 * w
    img = Image.new("RGB", (W, depth), SOIL)
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, W, 1], fill=OUTLINE)
    for x in range(-12, W + 12, 12):
        d.polygon([(x, 2), (x + 6, 2), (x + 12, 11), (x + 6, 11)], fill=GRASS_A)
        d.polygon([(x + 6, 2), (x + 12, 2), (x + 18, 11), (x + 12, 11)], fill=GRASS_B)
    d.rectangle([0, 12, W, 13], fill=GRASS_B)
    rng = np.random.default_rng(7)
    for _ in range(W // 6):
        x, y = int(rng.uniform(0, W)), int(rng.uniform(17, depth - 2))
        d.rectangle([x, y, x + 1, y], fill=SOIL_DOT)
    return np.asarray(img)


def _fly_sprite(wing_up: bool) -> Image.Image:
    """A side-on cartoon fruit fly facing right, about 30 x 24 px, on a transparent canvas."""
    img = Image.new("RGBA", (40, 40), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    # abdomen with dark bands, thorax, head
    d.ellipse([6, 16, 24, 28], fill=OUTLINE)
    d.ellipse([7, 17, 23, 27], fill=BODY)
    for x in (10, 14, 18):
        d.rectangle([x, 18, x + 1, 26], fill=BAND)
    d.ellipse([19, 14, 30, 26], fill=OUTLINE)
    d.ellipse([20, 15, 29, 25], fill=BODY_DARK)
    d.ellipse([21, 15, 27, 20], fill=BODY)
    d.ellipse([26, 13, 36, 24], fill=OUTLINE)
    d.ellipse([27, 14, 35, 23], fill=EYE)  # the big red compound eye
    d.rectangle([31, 16, 32, 17], fill=EYE_SHINE)
    d.line([(33, 14), (35, 10)], fill=OUTLINE, width=1)  # antenna
    for x in (21, 24, 27):  # legs
        d.line([(x, 25), (x - 2, 29)], fill=OUTLINE, width=1)
    # wing: raised after a flap, swept back while gliding
    if wing_up:
        d.polygon([(22, 15), (14, 2), (6, 4), (12, 13)], fill=WING, outline=WING_EDGE)
    else:
        d.polygon([(21, 16), (4, 12), (2, 17), (14, 19)], fill=WING, outline=WING_EDGE)
    return img


class Art:
    """Renders game slot i as an RGB frame, (ground + 40) x width game pixels times `scale`."""

    def __init__(self, rules, scale: int = 2):
        self.r, self.scale = rules, scale
        self.w, self.ground, self.h = int(rules.width), int(rules.ground), int(rules.ground) + 40
        self.sky, self.hills = _backdrop(self.w, self.h, self.ground)
        self.soil = _ground_strip(self.w, self.h - self.ground)
        self.fly = {up: _fly_sprite(up) for up in (True, False)}
        self.font = ImageFont.truetype(FONT, 30)

    def _scroll(self, layer: np.ndarray, offset: float) -> np.ndarray:
        x0 = int(offset) % (layer.shape[1] // 2)
        return layer[:, x0:x0 + self.w]

    def frame(self, g, i: int = 0) -> np.ndarray:
        r = self.r
        t = float(g.t[i]) / FRAME_MS  # game frames
        travelled = r.scroll * t
        img = Image.fromarray(self._scroll(self.sky, travelled * 0.1).copy())
        hills = Image.fromarray(self._scroll(self.hills, travelled * 0.35).copy(), "RGBA")
        img.paste(hills, (0, 0), hills)
        d = ImageDraw.Draw(img)

        lip, lip_h = 3, 22
        for f, c in zip(g.fronts()[i].cpu().numpy(), g.centres[i].cpu().numpy()):
            if f > self.w or f + r.pipe_w < -lip:
                continue
            top, bot = c - r.gap / 2, c + r.gap / 2
            for y0, y1, cap_y0, cap_y1 in ((-2, top - lip_h, top - lip_h, top), (bot + lip_h, self.ground, bot, bot + lip_h)):
                x0, x1 = f + 2, f + r.pipe_w - 2  # the shaft sits inside the cap's edges
                d.rectangle([x0, y0, x1, y1], fill=OUTLINE)
                d.rectangle([x0 + 2, y0, x1 - 2, y1], fill=PIPE)
                d.rectangle([x0 + 5, y0, x0 + 10, y1], fill=PIPE_LIGHT)
                d.rectangle([x1 - 9, y0, x1 - 3, y1], fill=PIPE_DARK)
                cx0, cx1 = f - lip, f + r.pipe_w + lip
                d.rectangle([cx0, cap_y0, cx1, cap_y1], fill=OUTLINE)
                d.rectangle([cx0 + 2, cap_y0 + 2, cx1 - 2, cap_y1 - 2], fill=PIPE)
                d.rectangle([cx0 + 5, cap_y0 + 2, cx0 + 11, cap_y1 - 2], fill=PIPE_LIGHT)
                d.rectangle([cx1 - 10, cap_y0 + 2, cx1 - 4, cap_y1 - 2], fill=PIPE_DARK)

        img.paste(Image.fromarray(self._scroll(self.soil, travelled).copy()), (0, self.ground))

        # the fly: wing up for a moment after each flap, body tilted with its vertical speed
        vy = float(g.vy[i])
        angle = max(-25.0, min(60.0, vy * 7.0))
        wing_up = float(g.since_flap[i]) < 120 or (not bool(g.done[i]) and int(t // 6) % 2 == 0 and vy < 0)
        sprite = self.fly[wing_up].rotate(-angle, resample=Image.NEAREST, center=(22, 20))
        cx, cy = int(r.fly_x), int(float(g.y[i]))
        img.paste(sprite, (cx - 22, cy - 20), sprite)

        # score, outlined, at the top centre
        s = str(int(g.score[i]))
        tw = d.textlength(s, font=self.font)
        d.text(((self.w - tw) / 2, 24), s, font=self.font, fill=(255, 255, 255), stroke_width=3, stroke_fill=OUTLINE)
        a = np.asarray(img)
        return a.repeat(self.scale, 0).repeat(self.scale, 1)
