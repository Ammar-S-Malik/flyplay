"""Make a sharp demo video of a recorded SuperTuxKart episode by replaying it at high detail.

The fly drives at low detail (128 x 96). Its worker, run with --record, saves the track, seed
and every decision's steering (run.json) and the fly's eye images (eye.bin). This script starts the same race in its own
process at high detail, feeds it the same steering, and checks the kart's position against
the recording at every decision: physics doesn't depend on the graphics setting
(docs/plan.md, "Demo video"). Each decision is replayed whole, as the fly made it, giving
10 frames per second; splitting decisions into smaller steps is not exact (on `hacienda` the
kart drifted 57 m). ffmpeg's motion interpolation then smooths the video to 30 frames per
second for display (--smooth 0 keeps the raw 10).

The video shows the race, the fly's actual 32 x 32 eye image, its steering, and the distance
driven.

    uv run python stk/replay.py <recording folder> --out demo.mp4
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

import game

FG = (240, 240, 240)
DIM = (170, 170, 175)
PANEL = (15, 15, 18)
LEFT_C = (90, 170, 255)
RIGHT_C = (255, 150, 70)
BAD = (230, 80, 70)


def font(size: int, bold: bool = False):
    names = ["arialbd.ttf", "DejaVuSans-Bold.ttf"] if bold else ["arial.ttf", "DejaVuSans.ttf"]
    for n in names:
        try:
            return ImageFont.truetype(n, size)
        except OSError:
            pass
    return ImageFont.load_default(size=size)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("folder")
    p.add_argument("--out", required=True)
    p.add_argument("--size", default="1920x1080")
    p.add_argument("--sub", type=int, default=1, help="steps per decision (only 1 is exact)")
    p.add_argument("--smooth", type=int, default=30, help="interpolate to this frame rate; 0 keeps the raw frames")
    p.add_argument("--caption", default="")
    p.add_argument("--tolerance", type=float, default=0.05, help="metres the replay may drift before it stops")
    a = p.parse_args()

    with open(os.path.join(a.folder, "run.json")) as f:
        run = json.load(f)
    side = run["side"]
    eyes = np.fromfile(os.path.join(a.folder, "eye.bin"), dtype=np.uint8)
    if run.get("view"):  # a column-view frame: W x H x channels
        m = re.fullmatch(r"(rgb|grey)(\d+)x(\d+)", run["view"])
        ew, eh = int(m[2]), int(m[3])
        eyes = eyes.reshape(-1, eh, ew, 3) if m[1] == "rgb" else eyes.reshape(-1, eh, ew)
    else:
        eyes = eyes.reshape(-1, side, side)
    decisions = run["decisions"]
    n_fly = sum(d["kind"] == "fly" for d in decisions)

    width, height = (int(v) for v in a.size.lower().split("x"))
    pystk2 = game.load()
    pystk2.set_log_level(pystk2.LogLevel.error)
    g = pystk2.GraphicsConfig.hd()
    g.screen_width, g.screen_height, g.display = width, height, False
    pystk2.init(g)
    config = pystk2.RaceConfig(track=run["track"], num_kart=1, seed=run["race_seed"], laps=99)
    config.step_size = run["step"] / a.sub
    config.overlay = False
    config.players[0].controller = pystk2.PlayerConfig.Controller.PLAYER_CONTROL
    race = pystk2.Race(config)
    race.start()
    world = pystk2.WorldState()
    # The countdown, checked once per whole decision as the worker does.
    world.update()
    while world.time <= 0:
        for _ in range(a.sub):
            race.step(pystk2.Action())
        world.update()

    import imageio_ffmpeg

    fps = round(a.sub / run["step"])
    raw_out = a.out if not a.smooth else a.out + ".raw.mp4"
    video = imageio_ffmpeg.write_frames(raw_out, (width, height), fps=fps, quality=9, macro_block_size=8)
    video.send(None)

    s = height / 1080
    big, mid, small = font(int(44 * s), True), font(int(30 * s)), font(int(24 * s))
    eye_px = int(288 * s)
    pad = int(36 * s)

    def frame(img: np.ndarray, d: dict, fly_i: int | None) -> np.ndarray:
        im = Image.fromarray(img)
        if im.size != (width, height):
            # The game has now and then handed back a frame at half size; ffmpeg needs every frame
            # at the size it was opened with.
            im = im.resize((width, height), Image.BILINEAR)
        dr = ImageDraw.Draw(im, "RGBA")
        # Eye panel, bottom left: the exact image the fly decided on.
        x0, y0 = pad, height - pad - eye_px - int(130 * s)
        dr.rounded_rectangle([x0 - 14, y0 - int(56 * s), x0 + eye_px + 14, height - pad], 18, fill=PANEL + (200,))
        dr.text((x0, y0 - int(46 * s)), "What the fly sees", font=small, fill=DIM)
        if fly_i is not None and fly_i < len(eyes):
            e = eyes[fly_i]
            eye = Image.fromarray(e).resize((eye_px, eye_px * e.shape[0] // e.shape[1]), Image.NEAREST).convert("RGB")
            im.paste(eye, (x0, y0))
        # Steering bar under the eye.
        by = y0 + eye_px + int(30 * s)
        bw = eye_px
        dr.rectangle([x0, by, x0 + bw, by + int(22 * s)], fill=(60, 60, 66, 255))
        cx = x0 + bw // 2
        steer = d["steer"]
        colour = LEFT_C if steer < 0 else RIGHT_C
        dr.rectangle([min(cx, cx + steer * bw / 2), by, max(cx, cx + steer * bw / 2), by + int(22 * s)], fill=colour)
        dr.line([cx, by - 4, cx, by + int(26 * s)], fill=FG, width=2)
        label = "random start" if d["kind"] == "jitter" else ("left" if steer < 0 else "right" if steer > 0 else "straight")
        dr.text((x0, by + int(34 * s)), f"Steering: {label}", font=small, fill=FG)
        # Top left: caption and distance.
        dr.rounded_rectangle([pad - 14, pad - 10, pad + int(760 * s), pad + int(118 * s)], 18, fill=PANEL + (200,))
        dr.text((pad, pad), a.caption or "FlyWire connectome", font=big, fill=FG)
        road = "" if d["on_road"] else "   off road"
        dr.text(
            (pad, pad + int(60 * s)),
            f"{max(0.0, d['progress']):6.0f} m   {d['speed'] * 3.6:4.0f} km/h{road}",
            font=mid,
            fill=BAD if road else DIM,
        )
        if a.smooth:
            note = "10 decisions per second; frames between them interpolated"
            tw = dr.textlength(note, font=small)
            dr.text((width - pad - tw, height - pad - int(24 * s)), note, font=small, fill=DIM)
        if run["mirror"]:
            dr.text((pad, pad + int(128 * s)), "Mirrored: the fly sees the view flipped", font=small, fill=BAD)
        return np.asarray(im)

    fly_i = 0
    worst = 0.0
    for k, d in enumerate(decisions):
        for j in range(a.sub):
            gas = d.get("accel", run.get("throttle", 1.0)) if d["kind"] == "fly" else 1.0
            race.step(pystk2.Action(steer=d["steer"], acceleration=gas, brake=bool(d.get("brake", False))))
            img = np.asarray(race.render_data[0].image)
            shown = fly_i if d["kind"] == "fly" else None
            video.send(np.ascontiguousarray(frame(img, d, shown)).tobytes())
        world.update()
        drift = float(np.linalg.norm(np.asarray(world.karts[0].location) - np.asarray(d["location"])))
        worst = max(worst, drift)
        if drift > a.tolerance:
            video.close()
            sys.exit(f"replay drifted {drift:.2f} m from the recording at decision {k}; the video stops there")
        if d["kind"] == "fly":
            fly_i += 1
    video.close()
    race.stop()
    pystk2.clean()
    if a.smooth:
        import subprocess

        # Two threads: minterpolate at 1080p has crashed (access violation) with ffmpeg's default.
        cmd = [imageio_ffmpeg.get_ffmpeg_exe(), "-loglevel", "error", "-y", "-threads", "2", "-i", raw_out,
               "-vf", f"minterpolate=fps={a.smooth}:mi_mode=mci:mc_mode=aobmc:vsbmc=1",
               "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", "-threads", "2", a.out]
        if subprocess.run(cmd).returncode != 0:
            # Motion-compensated interpolation crashes ffmpeg on some tracks (hacienda); blend instead.
            print("minterpolate failed; blending frames instead", file=sys.stderr)
            cmd[cmd.index("-vf") + 1] = f"minterpolate=fps={a.smooth}:mi_mode=blend"
            subprocess.run(cmd, check=True)
        os.remove(raw_out)
        fps = a.smooth
    print(f"wrote {a.out}: {len(decisions)} decisions ({n_fly} by the fly), {fps} fps, worst drift {worst:.3f} m")


if __name__ == "__main__":
    main()
