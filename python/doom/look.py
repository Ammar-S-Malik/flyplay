"""What would the fly see in health gathering?

Plays random moves, records frames, and uses ViZDoom's labels buffer to
find every medkit on screen. Compares two ways to make the fly's 32 x 32
image: "crop" (centre square, cuts the sides of the view) and "squash"
(whole frame, stretched). Writes:

- a picture sheet per mode (full frame, 32 x 32 image, medkits marked),
- frames_<mode>.bin: labelled 32 x 32 frames for `flyplay decode --frames`,
- a printed summary of how visible medkits are.

    uv run python doom/look.py --frames 3000 --out ../results/doom
"""

import argparse
import os
import random
import struct
import zlib

import numpy as np
import vizdoom as vzd

SIDE = 32
MODES = ("crop", "squash")


def make_game(scenario: str, seed: int) -> vzd.DoomGame:
    game = vzd.DoomGame()
    game.load_config(os.path.join(vzd.scenarios_path, f"{scenario}.cfg"))
    game.set_screen_resolution(vzd.ScreenResolution.RES_160X120)
    game.set_screen_format(vzd.ScreenFormat.GRAY8)
    game.set_window_visible(False)
    game.set_sound_enabled(False)
    game.set_render_hud(False)
    game.set_render_crosshair(False)
    game.set_render_weapon(False)
    game.set_labels_buffer_enabled(True)
    game.set_seed(seed)
    game.init()
    return game


def block_mean(img: np.ndarray, out_h: int, out_w: int) -> np.ndarray:
    """Average an image down to out_h x out_w with uneven blocks."""
    h, w = img.shape
    ys = np.linspace(0, h, out_h + 1).astype(int)
    xs = np.linspace(0, w, out_w + 1).astype(int)
    rows = np.add.reduceat(img.astype(np.float32), ys[:-1], axis=0)
    blocks = np.add.reduceat(rows, xs[:-1], axis=1)
    return blocks / np.outer(np.diff(ys), np.diff(xs))


def to_eye(img: np.ndarray, mode: str) -> np.ndarray:
    """Make the fly's SIDE x SIDE image from a full frame (any dtype, same scale out)."""
    h, w = img.shape
    if mode == "crop":
        x0 = (w - h) // 2
        img = img[:, x0 : x0 + h]
    return block_mean(img, SIDE, SIDE)


def write_png(path: str, grey: np.ndarray) -> None:
    """Minimal 8-bit greyscale PNG writer (no extra dependencies)."""
    g = np.clip(grey, 0, 255).astype(np.uint8)
    h, w = g.shape
    raw = b"".join(b"\x00" + g[y].tobytes() for y in range(h))

    def chunk(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)

    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 0, 0, 0, 0))
    png += chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b"")
    with open(path, "wb") as f:
        f.write(png)


def upscale(img: np.ndarray, k: int) -> np.ndarray:
    return np.kron(img, np.ones((k, k)))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--scenario", default="health_gathering")
    p.add_argument("--frames", type=int, default=3000)
    p.add_argument("--skip", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="../results/doom")
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)

    rng = random.Random(a.seed)
    game = make_game(a.scenario, a.seed)
    game.new_episode()
    screens, masks = [], []
    while len(screens) < a.frames:
        if game.is_episode_finished():
            game.new_episode()
        s = game.get_state()
        mask = np.zeros_like(s.labels_buffer, dtype=bool)
        for lab in s.labels:
            if lab.object_name == "Medikit":
                mask |= s.labels_buffer == lab.value
        screens.append(s.screen_buffer.copy())
        masks.append(mask)
        # Random moves, but walk forward half the time so the view changes like a moving fly's.
        game.make_action(rng.choice([[1, 0, 0], [0, 1, 0], [0, 0, 1], [0, 0, 1]]), a.skip)
    game.close()

    screens = np.stack(screens)
    masks = np.stack(masks)
    n = len(screens)
    full_vis = masks.any(axis=(1, 2))
    print(f"{a.scenario}: {n} frames, medkit on screen in {100 * full_vis.mean():.0f}% (full 160x120 frame)")
    print(f"full frame: medkit grey {screens[masks].mean():.0f}, everything else {screens[~masks].mean():.0f} (0-255)\n")

    print(f"{'mode':>7} {'medkit visible':>15} {'lost vs full':>13} {'medkit px':>10} {'contrast':>9} {'labelled':>9}")
    for mode in MODES:
        eyes = np.stack([to_eye(s, mode) for s in screens])  # 0..255
        cover = np.stack([to_eye(m.astype(np.float32), mode) for m in masks])  # share of each pixel that is medkit
        vis = cover.sum(axis=(1, 2)) > 0.5  # at least half an eye pixel of medkit
        lost = (full_vis & ~vis).sum() / max(full_vis.sum(), 1)
        area = cover.sum(axis=(1, 2))[vis]
        # Contrast: brightness of mostly-medkit eye pixels against the rest of the same image.
        hot = cover > 0.5
        frames_hot = hot.any(axis=(1, 2))
        contrast = np.mean([eyes[i][hot[i]].mean() / max(eyes[i][~hot[i]].mean(), 1) for i in np.where(frames_hot)[0]])

        # Label: which side of the heading the biggest medkit is on (skip frames with none, or dead ahead).
        xs = np.arange(SIDE) - (SIDE - 1) / 2
        centre = (cover * xs).sum(axis=(1, 2)) / np.maximum(cover.sum(axis=(1, 2)), 1e-9)
        label = np.where(vis & (np.abs(centre) > 1.0), np.sign(centre), 0).astype(np.int8)
        keep = label != 0
        print(
            f"{mode:>7} {100 * vis.mean():>14.0f}% {100 * lost:>12.0f}% {np.median(area):>10.1f} {contrast:>9.2f} {keep.sum():>9}"
        )

        with open(os.path.join(a.out, f"frames_{mode}.bin"), "wb") as f:
            f.write(b"FLYFRAME" + struct.pack("<II", int(keep.sum()), SIDE))
            for img, lab in zip(eyes[keep], label[keep]):
                f.write(np.clip(img, 0, 255).astype(np.uint8).tobytes() + struct.pack("<b", int(lab)))

        # Picture sheet: 6 frames with a medkit; each row is full frame | eye image | eye image with medkits white.
        idx = np.where(vis)[0][:: max(1, vis.sum() // 6)][:6]
        rows = []
        for i in idx:
            full = screens[i].astype(np.float32)
            eye = upscale(eyes[i], 4)[: full.shape[0]]
            marked = upscale(np.where(cover[i] > 0.5, 255, eyes[i]), 4)[: full.shape[0]]
            gap = np.full((full.shape[0], 4), 128)
            rows.append(np.hstack([full, gap, eye, gap, marked]))
        sheet = np.vstack([np.vstack([r, np.full((4, r.shape[1]), 128)]) for r in rows])
        write_png(os.path.join(a.out, f"sheet_{mode}.png"), sheet)

    print("\nmedkit px: median medkit area in the 32x32 image, frames where visible")
    print("contrast: medkit eye pixels' brightness / the rest of the image")
    print("labelled: frames with a medkit clearly left or right, written for the decode test")
    print(f"wrote sheets and frames to {os.path.abspath(a.out)}")


if __name__ == "__main__":
    main()
