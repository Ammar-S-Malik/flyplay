# A trained optic lobe (flyvis) gets the fly round laps

Date: 2026-12-11. Tools: `python/stk/flyvis_eye.py`, `fv_drive.py`, `fv_fit.py`, `fv_replay.py`, `fv_bridge.py`,
`scripts/stk/flyvis.sh`, `scripts/stk/fv-dagger.sh`.

## Why

Every earlier SuperTuxKart result pointed to one cause: our FlyWire rate model uses guessed physiology, so its
optic lobe doesn't compute motion or edges, and the readout ends up memorising track textures. flyvis
(Lappalainen et al., 2024; TuragaLab, MIT licence) is a connectome-constrained optic lobe (FIB-25 wiring, 65 cell
types, 45,669 cells, 721 columns) whose unknown parameters were trained on optic flow, and whose motion cells
come out direction-selective like the real ones. We used its first pretrained model (`flow/0000/000`).

## Setup

- A separate environment (`data/flyvis-env`, Python 3.12, CUDA PyTorch, flyvis 1.2.0). One datamate file-lock
  bug on Windows was patched locally (`_write_h5` closes the file before unlinking).
- The game runs physics at 0.02 s (five steps per 0.1 s decision) and films a 64 × 48 grey frame every step, so
  flyvis sees 50 frames per second. Two eyes: the left half of the frame is mirrored into a second eye.
- Features: each cell type's voltage pooled over 7 × 7 patches of the eye, averaged over the decision's last five
  steps, plus its change since the last decision (11,684 numbers per eye pair).
- A linear readout for steering and brake, fitted by ridge regression on the centre-line expert's actions, then
  trained by DAgger: drive the readout, label every visited state with the expert, refit on everything.
- Each driver process commits about 4.3 GB (CUDA), so three drivers run at once.

## Offline probe (same 50 fps recording, ten tracks)

| Features | R² fresh races | r held-out tracks | Brake AUC |
|---|---|---|---|
| Pixels, 32 × 24 colour | 0.263 | 0.06 | 0.85 |
| flyvis, two eyes | **0.373** | 0.22 | **0.88** |
| flyvis, two eyes, T4/T5 motion only | 0.257 | **0.23** | 0.82 |
| FlyWire real graph (column view) | 0.235 | −0.03 | 0.85 |
| FlyWire random-wired | 0.181 | −0.01 | 0.86 |

flyvis is the first input to pass the plan's 0.3 bar. Held-out R² is still negative for everything; the
correlation column shows flyvis readouts at least steer the right way on unseen tracks, which the FlyWire model
doesn't.

## Driving: DAgger on three tracks (lighthouse, zengarden, hacienda)

Each round: 24 races of 60 s with the latest readout (rescue after 3 s stalled, counted).

| Readout | Mean distance | Laps |
|---|---|---|
| 0 (expert data only) | 409 m | 0 |
| 3 | 887 m | 15 |
| 9 (best) | 1,020 m | 18 |

Readout 9 scored on 36 fresh 90 s races:

| Track (lap length) | Mean distance | Laps | Races with a lap and no rescue | Rescues |
|---|---|---|---|---|
| lighthouse (880 m) | 1,655 m | 12 | 7 of 12 | 6 |
| hacienda (1,167 m) | 1,936 m | 12 | 7 of 12 | 7 |
| zengarden (710 m) | 858 m | 9 | 0 of 12 | 47 |
| all | 1,483 m | 33 | 14 of 36 | |
| blind (constant grey frame) | 96 m | 0 | | |

The best earlier result was 440 m with no laps. Blinded, the same readout drives 96 m, so it steers by what
the eye reports.

## Film

`fv_drive.py --record` saves every decision's action, position and eye frame; `fv_replay.py` replays it at 1080p
and high detail on the same physics steps (50 frames per second, nothing interpolated) and checks the position at
every decision. A 60 s lighthouse drive (1,121 m, one lap, no rescue) replayed with 0.0000 m drift:
`results/stk-fv/video/lighthouse-lap.mp4`.

## What this does and doesn't show

- It shows a trained fly optic lobe plus a linear readout can drive laps on its training tracks.
- It doesn't yet involve FlyWire: the readout sits directly on flyvis cells. The bridge (`fv_bridge.py`, a Rust
  retina taps file that drives FlyWire's T1–T5 and Tm neurons from the matching flyvis cells) is built but not
  yet tested.
- Not yet run: the same DAgger on raw pixels (does the optic lobe matter for driving, not just for the probe),
  held-out tracks, and more flyvis models (only one of the 50 was used).
