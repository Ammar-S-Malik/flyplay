"""Film a drive recorded by fv_drive.py --record at high detail.

fv_drive.py drives at low detail with a live flyvis eye and, with --record, writes run.json (track, seed, physics
step, every decision's steering, accelerator, brake and rescue, and the kart's position) and eye.bin (the grey
frame the fly saw at each decision). This script starts the same race in its own process at 1080p and high
detail and feeds it the same actions on the same physics steps, so the film is the scored drive. It checks the
kart's position at every decision and stops if the replay drifts.

Every physics step becomes a frame (step 0.1 s with sub 5 gives 50 frames per second), so nothing is
interpolated.

    data/flyvis-env/Scripts/python.exe -I legacy/stk-flyvis/python/stk/fv_replay.py results/.../rec/lighthouse-704001 --out lighthouse.mp4 --caption "..."
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import game  # noqa: E402

FG = (240, 240, 240)
DIM = (190, 190, 196)
PANEL = (20, 20, 26)
LEFT_C = (90, 160, 255, 255)
RIGHT_C = (255, 150, 70, 255)
BRAKE_C = (235, 70, 70)
GOOD = (120, 220, 130)


def font(size: int, bold: bool = False):
    names = ["segoeuib.ttf", "arialbd.ttf", "DejaVuSans-Bold.ttf"] if bold else ["segoeui.ttf", "arial.ttf", "DejaVuSans.ttf"]
    for n in names:
        try:
            return ImageFont.truetype(n, size)
        except OSError:
            pass
    return ImageFont.load_default()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("folder")
    p.add_argument("--out", required=True)
    p.add_argument("--size", default="1920x1080")
    p.add_argument("--caption", default="Fruit fly brain driving")
    p.add_argument("--subtitle", default="flyvis optic lobe + trained readout")
    p.add_argument("--decisions", type=int, default=0, help="stop after this many decisions (0: all)")
    p.add_argument("--tolerance", type=float, default=0.05, help="metres the replay may drift before it stops")
    a = p.parse_args()

    with open(os.path.join(a.folder, "run.json")) as f:
        run = json.load(f)
    decisions = run["decisions"]
    if a.decisions:
        decisions = decisions[: a.decisions]
    eyes = None
    eye_path = os.path.join(a.folder, "eye.bin")
    if os.path.exists(eye_path):
        ew, eh = (int(v) for v in run["fast_view"].removeprefix("grey").split("x"))
        eyes = np.fromfile(eye_path, dtype=np.uint8).reshape(-1, eh, ew)
    length = float(run["length"])
    sub = int(run["sub"])

    width, height = (int(v) for v in a.size.lower().split("x"))
    pystk2 = game.load()
    pystk2.set_log_level(pystk2.LogLevel.error)
    g = pystk2.GraphicsConfig.hd()
    g.screen_width, g.screen_height, g.display = width, height, False
    pystk2.init(g)
    rc = pystk2.RaceConfig(track=run["track"], num_kart=1, seed=int(run["seed"]) % 2**31, laps=99)
    rc.step_size = run["step"] / sub
    rc.overlay = False
    rc.players[0].controller = pystk2.PlayerConfig.Controller.PLAYER_CONTROL
    race = pystk2.Race(rc)
    race.start()
    world = pystk2.WorldState()
    # The countdown, exactly as fv_drive.py runs it: one physics step per check.
    world.update()
    while world.time <= 0:
        race.step(pystk2.Action())
        world.update()

    import imageio_ffmpeg

    fps = round(sub / run["step"])
    video = imageio_ffmpeg.write_frames(a.out, (width, height), fps=fps, quality=None,
                                        output_params=["-crf", "18", "-preset", "medium"],
                                        pix_fmt_out="yuv420p", macro_block_size=8)
    video.send(None)

    s = height / 1080
    big, mid, small = font(int(44 * s), True), font(int(30 * s)), font(int(24 * s))
    eye_w = int(320 * s)
    pad = int(36 * s)

    def frame(img: np.ndarray, d: dict, k: int) -> np.ndarray:
        im = Image.fromarray(img)
        if im.size != (width, height):
            im = im.resize((width, height), Image.BILINEAR)
        dr = ImageDraw.Draw(im, "RGBA")
        # Top left: caption, lap and distance.
        dr.rounded_rectangle([pad - 14, pad - 10, pad + int(820 * s), pad + int(160 * s)], 18, fill=PANEL + (200,))
        dr.text((pad, pad), a.caption, font=big, fill=FG)
        dr.text((pad, pad + int(58 * s)), a.subtitle, font=small, fill=DIM)
        prog = max(0.0, d["progress"])
        lap = int(prog // length) + 1 if length > 0 else 1
        done = int(prog // length) if length > 0 else 0
        dr.text((pad, pad + int(100 * s)),
                f"Lap {lap}   {prog:6.0f} m   {d.get('speed', 0.0) * 3.6:4.0f} km/h",
                font=mid, fill=FG)
        if done:
            t = f"{done} lap{'s' if done > 1 else ''} complete"
            tw = dr.textlength(t, font=mid)
            dr.rounded_rectangle([width - pad - tw - 28, pad - 10, width - pad + 14, pad + int(50 * s)], 18,
                                 fill=PANEL + (200,))
            dr.text((width - pad - tw - 7, pad), t, font=mid, fill=GOOD)
        # Bottom left: the fly's eye, steering and brake.
        eye_h = eye_w * 3 // 4
        x0, y0 = pad, height - pad - eye_h - int(120 * s)
        dr.rounded_rectangle([x0 - 14, y0 - int(56 * s), x0 + eye_w + 14, height - pad], 18, fill=PANEL + (200,))
        dr.text((x0, y0 - int(46 * s)), "What the fly sees", font=small, fill=DIM)
        if eyes is not None and k < len(eyes):
            e = Image.fromarray(eyes[k]).resize((eye_w, eye_h), Image.NEAREST).convert("RGB")
            im.paste(e, (x0, y0))
        by = y0 + eye_h + int(28 * s)
        bw = eye_w
        dr.rectangle([x0, by, x0 + bw, by + int(22 * s)], fill=(60, 60, 66, 255))
        cx = x0 + bw // 2
        steer = d["steer"]
        dr.rectangle([min(cx, cx + steer * bw / 2), by, max(cx, cx + steer * bw / 2), by + int(22 * s)],
                     fill=LEFT_C if steer < 0 else RIGHT_C)
        dr.line([cx, by - 4, cx, by + int(26 * s)], fill=FG, width=2)
        if d.get("rescue"):
            label, colour = "Stuck: game rescue", BRAKE_C
        elif d.get("brake"):
            label, colour = "BRAKE", BRAKE_C
        else:
            label = "Steering " + ("left" if steer < -0.05 else "right" if steer > 0.05 else "straight")
            colour = FG
        dr.text((x0, by + int(34 * s)), label, font=small, fill=colour)
        return np.asarray(im)

    worst = 0.0
    for k, d in enumerate(decisions):
        world.update()
        drift = float(np.linalg.norm(np.asarray(world.karts[0].location) - np.asarray(d["location"])))
        worst = max(worst, drift)
        if drift > a.tolerance:
            video.close()
            sys.exit(f"replay drifted {drift:.2f} m from the recording at decision {k}; the video stops there")
        if d.get("rescue"):
            act = pystk2.Action(rescue=True)
        else:
            act = pystk2.Action(steer=d["steer"], acceleration=d["accel"], brake=bool(d["brake"]))
        for _ in range(sub):
            race.step(act)
            video.send(np.ascontiguousarray(frame(np.asarray(race.render_data[0].image), d, k)).tobytes())
    video.close()
    race.stop()
    pystk2.clean()
    print(f"wrote {a.out}: {len(decisions)} decisions, {len(decisions) * sub} frames at {fps} fps, "
          f"worst drift {worst:.4f} m", flush=True)


if __name__ == "__main__":
    main()
