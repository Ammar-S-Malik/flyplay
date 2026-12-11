"""SuperTuxKart for FlyPlay: import pystk2 and turn its frames into the fly's eye image.

pystk2's Windows wheel is linked against SuperTuxKart's own DLL pack (SDL2, zlib, libpng, ...)
but doesn't ship it. Unpack `dependencies-win-x86_64.zip` from
github.com/supertuxkart/dependencies (release 1.5) into data/stk/dlls/; `load()` puts that folder
on the DLL search path before importing. On Linux and macOS the wheels carry their libraries.

The first `pystk2.init` downloads SuperTuxKart 1.5's game data (726 MB) into the user cache.
"""

from __future__ import annotations

import math
import os
import re
import sys

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))  # the repo root
DLLS = os.path.join(ROOT, "data", "stk", "dlls")

# BT.709 luminance, as the Doom worker uses.
LUMA = np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)


def load():
    """Import and return pystk2."""
    if sys.platform == "win32":
        if not os.path.isdir(DLLS):
            sys.exit(f"pystk2 needs SuperTuxKart's DLL pack unpacked into {DLLS}: see legacy/stk-flyvis/python/stk/game.py")
        os.add_dll_directory(DLLS)
    import pystk2

    return pystk2


def graphics(pystk2, width: int, height: int):
    """Lowest-detail rendering at width x height, off screen."""
    g = pystk2.GraphicsConfig.ld()
    g.screen_width, g.screen_height = width, height
    g.display = False
    return g


def view(image: np.ndarray, spec: str) -> np.ndarray:
    """A colour frame to the column view's frame, uint8, by block averaging.

    `spec` is "rgbWxH" (W x H x 3, row-major, channels last) or "greyWxH" (W x H).
    """
    m = re.fullmatch(r"(rgb|grey)(\d+)x(\d+)", spec)
    if not m:
        raise ValueError(f"unknown view {spec!r}: use rgbWxH or greyWxH")
    kind, w, h = m[1], int(m[2]), int(m[3])
    img = image.astype(np.float32)
    if kind == "grey":
        img = (img @ LUMA)[..., None]
    ih, iw = img.shape[:2]
    ys = np.linspace(0, ih, h + 1).astype(int)
    xs = np.linspace(0, iw, w + 1).astype(int)
    rows = np.add.reduceat(img, ys[:-1], axis=0)
    blocks = np.add.reduceat(rows, xs[:-1], axis=1) / np.outer(np.diff(ys), np.diff(xs))[..., None]
    return np.rint(blocks).astype(np.uint8)


def eye(image: np.ndarray, side: int, spec: str | None, cue: np.ndarray | None = None) -> np.ndarray:
    """The fly's frame as side*side bytes: the column view if `spec` is set, else the square grey image.

    With `cue` (see `cue_code`), the column view is followed by zeros and the cue fills the frame's
    last bytes, where `crates/vision` reads it."""
    if spec:
        out = view(image, spec).reshape(-1)
        if cue is None:
            if out.size != side * side:
                raise ValueError(f"view {spec} gives {out.size} values, not side*side = {side * side}")
            return out
        room = side * side - cue.size
        if out.size > room:
            raise ValueError(f"view {spec} ({out.size} values) and a {cue.size}-byte cue don't fit side*side = {side * side}")
        return np.concatenate([out, np.zeros(room - out.size, np.uint8), cue])
    if cue is not None:
        raise ValueError("a cue needs a column view (--view) to leave room in the frame")
    return squash(image, side).reshape(-1)


# The look-ahead cue (docs/notes/2026-12-11-stk-cue.md): the bearing of the expert's aim point on the
# centre line, and of a point CUE_FAR metres beyond it (the bend coming up), each as a ring of
# Gaussian-tuned bins, the way SuperFly64 gives its fly the bearing to a coin ahead. This is track
# geometry the fly can't see: an engineered input, not vision.
# Ranges from the expert driving lighthouse, zengarden and hacienda: the near bearing is under 8°
# 90% of the time (full steering lock is about 4°), the far one reaches about 60°.
CUE_RANGES = (math.radians(15.0), math.radians(60.0))
CUE_FAR = 25.0


def cue_bearings(kart, ex) -> tuple[float, float]:
    """(near, far) bearings in radians, positive to the kart's right (expert.signed_angle)."""
    from expert import signed_angle

    loc = np.asarray(kart.location, dtype=np.float64)[[0, 2]]
    front = np.asarray(kart.front, dtype=np.float64)[[0, 2]]
    heading = front - loc
    heading /= np.linalg.norm(heading) + 1e-9
    aim = float(kart.distance_down_track) + ex.lookahead + ex.per_speed * float(kart.speed)
    return (signed_angle(heading, ex.line.at(aim) - loc), signed_angle(heading, ex.line.at(aim + CUE_FAR) - loc))


def cue_code(bearings, bins: int) -> np.ndarray:
    """Each bearing as `bins` bytes over ±R (its CUE_RANGES entry): bin k prefers
    −R + (k + ½)·2R/bins (left half first) and fires 255·exp(−½((θ − pref)/σ)²), with θ clipped
    to ±R and σ 0.9 of the bin spacing."""
    out = []
    for b, r in zip(bearings, CUE_RANGES):
        spacing = 2 * r / bins
        pref = -r + (np.arange(bins) + 0.5) * spacing
        out.append(np.exp(-0.5 * ((np.clip(b, -r, r) - pref) / (0.9 * spacing)) ** 2))
    return np.rint(255 * np.concatenate(out)).astype(np.uint8)


def squash(image: np.ndarray, side: int) -> np.ndarray:
    """A colour frame to the fly's side x side grey image, uint8, by block averaging."""
    grey = image.astype(np.float32) @ LUMA
    h, w = grey.shape
    ys = np.linspace(0, h, side + 1).astype(int)
    xs = np.linspace(0, w, side + 1).astype(int)
    rows = np.add.reduceat(grey, ys[:-1], axis=0)
    blocks = np.add.reduceat(rows, xs[:-1], axis=1) / np.outer(np.diff(ys), np.diff(xs))
    return np.rint(blocks).astype(np.uint8)
