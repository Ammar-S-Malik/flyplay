# SuperTuxKart fly, v1 (flyvis optic lobe + trained readout)

The working result of FlyPlay v1, kept for reuse: a connectome-constrained fly optic lobe
([flyvis](https://github.com/TuragaLab/flyvis), Lappalainen et al., 2024) watching SuperTuxKart at 50 frames per
second, with a linear steering and brake readout over its cells trained by DAgger against a scripted centre-line
expert. On its three training tracks it drives about 1,500 m per 90 s race and at least one lap in nearly every
race; with the same training on raw pixels it drives 589 m. It doesn't use the FlyWire connectome: routed through
FlyWire's central brain (the v1 rate model), the signal fell to the pixel level and random wiring did as well.
Full results: [notes/flyvis-laps.md](notes/flyvis-laps.md). Related projects: [notes/related-projects.md](notes/related-projects.md).

Everything else from v1 (the Rust rate-model brain, Snake, Doom, the parked Mario Kart frontend, every earlier
note) is on the `archive/flyplay-v1` branch and the `flyplay-v1` tag.

## What's here

| File | Role |
|---|---|
| `python/stk/game.py` | Loads pystk2 (SuperTuxKart) with its Windows DLL pack from `data/stk/dlls`; image helpers |
| `python/stk/expert.py` | Pure-pursuit centre-line driver; labels any state with steering, accelerator and brake |
| `python/stk/record.py`, `merge_rec.py` | Record the expert at 50 fps (`--sub 5`) into `fast.bin` and labels |
| `python/stk/flyvis_eye.py` | Run recorded frames through flyvis offline; pooled cell-type features |
| `python/stk/fv_drive.py` | Drive live: flyvis eye (or `--eye pixels`), expert or readout policy, DAgger data, `--record` |
| `python/stk/fv_fit.py` | Ridge readout (steering and brake) on the GPU from expert-labelled drives |
| `python/stk/fv_replay.py` | Replay a recorded drive at 1080p, high detail, 50 fps, with exact positions |
| `python/stk/fv_bridge.py` | Map flyvis cells onto FlyWire's T/Tm neurons (v1's bridge experiment) |
| `scripts/flyvis.sh` | Record stage and flyvis features for round 0 |
| `scripts/fv-dagger.sh` | The DAgger loop (`TRACKS`, `ROUNDS`, `PER`, `PAR`, `EYE`, `EXTRA`, `SEED0`, `OUT`) |
| `scripts/fv-pixels.sh` | The raw-pixel control |
| `scripts/fv-rescore.sh` | Score readouts on fixed races: training tracks, blind, held-out |
| [`scripts/gentle.sh`](../../scripts/gentle.sh) (repo root) | Runs a command at below-normal priority (`GENTLE_PRIORITY`) |

## Setup (Windows, this PC)

Everything runs from the repo root in one environment, `data/flyvis-env` (Python 3.12, CUDA PyTorch, flyvis
1.2.0, pysupertuxkart2 0.7.4, imageio-ffmpeg). Needs, all under the gitignored `data/`:

- `data/stk/dlls`: SuperTuxKart's Windows dependency pack (github.com/supertuxkart/dependencies, release 1.5),
  and SuperTuxKart's assets as pystk2 downloads them.
- `data/flyvis`: flyvis's pretrained models (`FLYVIS_ROOT_DIR`); the model used is `flow/0000/000`.
- `data/flyvis-env/Lib/site-packages/datamate/io.py`: patched locally so `_write_h5` closes the file before
  unlinking it (a Windows file-lock bug).

Each live driver commits about 4.3 GB (CUDA), so run at most three at once on this PC.

## Use

```bash
export FLYVIS_ROOT_DIR="$PWD/data/flyvis"
PY="data/flyvis-env/Scripts/python.exe -I"
# Drive the best readout for 90 s and record it
$PY legacy/stk-flyvis/python/stk/fv_drive.py --episodes lighthouse:800000 \
    --readout results/stk-fv/laps3/readout-2.npz --decisions 900 --no-features --record out/rec --out out/drive
# Film it
$PY legacy/stk-flyvis/python/stk/fv_replay.py out/rec/lighthouse-800000 --out lighthouse.mp4
```

Trained readouts and videos are in the gitignored `results/stk-fv` (best: `laps3/readout-2.npz`;
videos in `video/`).
