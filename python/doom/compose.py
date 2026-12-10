"""Make the demo video from a game recorded by `flyplay watch --record`.

Reads, from the recording folder:
- game.mp4: the colour game view, one frame per tic (35 per second);
- tics.csv: per frame, the decision it belongs to and the player's health;
- eye.bin: per decision, the exact 32 x 32 grey image the fly decided on;
- brain.csv: per decision, the steering signal and the turn (written by Rust).

Writes a 1280 x 720 MP4 with the game, the fly's eye view, its steering signal
and turn, health and medkits picked up.

    uv run python doom/compose.py <recording folder> --out demo.mp4
"""

import argparse
import csv
import os

import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw, ImageFont

W, H = 1280, 720
BG = (17, 17, 20)
FG = (235, 235, 235)
DIM = (150, 150, 155)
LEFT_C = (90, 170, 255)
RIGHT_C = (255, 150, 70)
GOOD = (90, 200, 110)
BAD = (220, 70, 60)


def font(size: int, bold: bool = False):
    names = ["arialbd.ttf", "DejaVuSans-Bold.ttf"] if bold else ["arial.ttf", "DejaVuSans.ttf"]
    for n in names:
        try:
            return ImageFont.truetype(n, size)
        except OSError:
            pass
    return ImageFont.load_default(size=size)


def read_csv(path: str) -> list:
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("folder")
    p.add_argument("--out", required=True)
    p.add_argument("--title", default="A fruit fly's brain playing Doom")
    p.add_argument("--subtitle", default="The FlyWire connectome (139,255 neurons) sees the screen and steers")
    p.add_argument("--caption", default="")
    p.add_argument("--threshold", type=float, default=0.0, help="the readout's turn threshold, marked on the bar")
    p.add_argument("--side", type=int, default=32)
    a = p.parse_args()

    tics = read_csv(os.path.join(a.folder, "tics.csv"))
    brain = {int(r["decision"]): r for r in read_csv(os.path.join(a.folder, "brain.csv"))}
    eyes = np.fromfile(os.path.join(a.folder, "eye.bin"), np.uint8).reshape(-1, a.side, a.side)
    health = np.array([float(r["health"]) for r in tics])
    # A medkit shows as health going up between frames.
    medkits = np.concatenate([[0], np.cumsum(np.diff(health) > 0)])
    signals = np.array([float(r["signal"]) for r in brain.values()]) if brain else np.zeros(1)
    scale = max(np.percentile(np.abs(signals), 98), a.threshold * 2, 1e-9)

    f_title, f_sub, f_label = font(34, True), font(20), font(19, True)
    f_big, f_turn, f_small = font(44, True), font(26, True), font(17)
    reader = imageio_ffmpeg.read_frames(os.path.join(a.folder, "game.mp4"))
    meta = reader.__next__()
    gw, gh = meta["size"]
    writer = imageio_ffmpeg.write_frames(a.out, (W, H), fps=35, quality=6, macro_block_size=8)
    writer.send(None)

    view = (40, 96, 800, 666)  # game view box, 760 x 570
    px = 880  # right panel left edge
    for i, raw in enumerate(reader):
        if i >= len(tics):
            break
        d = int(tics[i]["decision"])
        frame = Image.frombuffer("RGB", (gw, gh), raw, "raw", "RGB", 0, 1)
        img = Image.new("RGB", (W, H), BG)
        img.paste(frame.resize((view[2] - view[0], view[3] - view[1]), Image.BILINEAR), view[:2])
        g = ImageDraw.Draw(img)
        g.text((40, 18), a.title, font=f_title, fill=FG)
        g.text((40, 60), a.subtitle, font=f_sub, fill=DIM)

        # What the fly sees.
        g.text((px, 96), "What the fly sees (32 × 32)", font=f_label, fill=FG)
        eye = eyes[min(d, len(eyes) - 1)]
        img.paste(Image.fromarray(eye, "L").resize((224, 224), Image.NEAREST).convert("RGB"), (px + 68, 126))

        # Steering: left-minus-right descending neurons, after the running baseline.
        r = brain.get(d)
        s = float(r["signal"]) if r else 0.0
        strength = int(r["turn"]) if r else 0
        turn = (strength > 0) - (strength < 0)
        g.text((px, 372), "Steering neurons (DNa01 / DNa02)", font=f_label, fill=FG)
        bx0, bx1, by0, by1 = px, px + 360, 404, 436
        mid = (bx0 + bx1) // 2
        g.rectangle((bx0, by0, bx1, by1), outline=DIM)
        frac = max(-1.0, min(1.0, s / scale))
        # Positive signal means more left-side activity, which turns left.
        end = mid - int(frac * (bx1 - bx0) / 2)
        g.rectangle((min(mid, end), by0 + 3, max(mid, end), by1 - 3), fill=LEFT_C if frac > 0 else RIGHT_C)
        for sgn in (-1, 1):
            x = mid + int(sgn * a.threshold / scale * (bx1 - bx0) / 2)
            g.line((x, by0 - 4, x, by1 + 4), fill=DIM)
        g.line((mid, by0 - 6, mid, by1 + 6), fill=FG)
        label, colour = {-1: ("TURN LEFT", LEFT_C), 1: ("TURN RIGHT", RIGHT_C)}.get(turn, ("FORWARD", DIM))
        tw = g.textlength(label, font=f_turn)
        g.text((mid - tw / 2, 446), label, font=f_turn, fill=colour)
        if turn:
            # An arrow beside the word, drawn rather than typed (not every font has one).
            ax = mid - tw / 2 - 26 if turn < 0 else mid + tw / 2 + 26
            tip = ax - 12 if turn < 0 else ax + 12
            g.polygon([(tip, 461), (ax, 449), (ax, 473)], fill=colour)

        # Health and medkits.
        hp = health[i]
        g.text((px, 500), f"Health {hp:.0f}", font=f_label, fill=FG)
        hx1 = px + int(360 * max(0.0, min(1.0, hp / 100)))
        g.rectangle((px, 528, px + 360, 548), outline=DIM)
        if hp > 0:
            g.rectangle((px + 2, 530, hx1 - 2 if hx1 > px + 4 else px + 2, 546), fill=GOOD if hp > 30 else BAD)
        g.text((px, 566), "Medkits", font=f_label, fill=FG)
        g.text((px, 590), f"{medkits[i]}", font=f_big, fill=GOOD)
        secs = i / 35
        g.text((px + 200, 566), "Time", font=f_label, fill=FG)
        g.text((px + 200, 590), f"{int(secs // 60)}:{secs % 60:04.1f}", font=f_big, fill=FG)

        if a.caption:
            g.text((40, 680), a.caption, font=f_small, fill=DIM)
        writer.send(img.tobytes())
    writer.close()
    print(f"wrote {a.out} ({len(tics) / 35:.1f} s)")


if __name__ == "__main__":
    main()
