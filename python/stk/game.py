"""SuperTuxKart for FlyPlay: import pystk2 and turn its frames into the fly's eye image.

pystk2's Windows wheel is linked against SuperTuxKart's own DLL pack (SDL2, zlib, libpng, ...)
but doesn't ship it. Unpack `dependencies-win-x86_64.zip` from
github.com/supertuxkart/dependencies (release 1.5) into data/stk/dlls/; `load()` puts that folder
on the DLL search path before importing. On Linux and macOS the wheels carry their libraries.

The first `pystk2.init` downloads SuperTuxKart 1.5's game data (726 MB) into the user cache.
"""

from __future__ import annotations

import os
import sys

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DLLS = os.path.join(ROOT, "data", "stk", "dlls")

# BT.709 luminance, as the Doom worker uses.
LUMA = np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)


def load():
    """Import and return pystk2."""
    if sys.platform == "win32":
        if not os.path.isdir(DLLS):
            sys.exit(f"pystk2 needs SuperTuxKart's DLL pack unpacked into {DLLS}: see python/stk/game.py")
        os.add_dll_directory(DLLS)
    import pystk2

    return pystk2


def graphics(pystk2, width: int, height: int):
    """Lowest-detail rendering at width x height, off screen."""
    g = pystk2.GraphicsConfig.ld()
    g.screen_width, g.screen_height = width, height
    g.display = False
    return g


def squash(image: np.ndarray, side: int) -> np.ndarray:
    """A colour frame to the fly's side x side grey image, uint8, by block averaging."""
    grey = image.astype(np.float32) @ LUMA
    h, w = grey.shape
    ys = np.linspace(0, h, side + 1).astype(int)
    xs = np.linspace(0, w, side + 1).astype(int)
    rows = np.add.reduceat(grey, ys[:-1], axis=0)
    blocks = np.add.reduceat(rows, xs[:-1], axis=1) / np.outer(np.diff(ys), np.diff(xs))
    return np.rint(blocks).astype(np.uint8)
