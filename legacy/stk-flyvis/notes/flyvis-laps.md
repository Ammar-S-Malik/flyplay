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

### Does the optic lobe matter? The raw-pixel control

The same DAgger (`scripts/stk/fv-pixels.sh`), but the readout sees the grey 64 × 48 frame itself, pooled to
32 × 24 and averaged over the decision's five frames, instead of flyvis's cells. Round 0 fits on expert drives
with steering noise on the same three tracks (16 per track, 30 s each, the same amount as the flyvis run's
expert data).

| Rollouts per round (24 races, 60 s) | flyvis | pixels |
|---|---|---|
| Readout 0 | 409 m, 0 laps | 130 m, 0 laps |
| Readout 3 | 887 m, 15 laps | 268 m, 0 laps |
| Readout 9 | 1,020 m, 18 laps | 437 m, 0 laps |

| Scored, 36 fresh 90 s races | flyvis (readout 9) | pixels (readout 9) |
|---|---|---|
| Mean distance | 1,483 m | 589 m |
| Laps | 33 | 3 |
| Races with a lap and no rescue | 14 | 0 |
| Rescues | 60 | 187 |
| Blind | 96 m | 199 m |

With the same readout, data and training, the fly's optic lobe drives about 2.5 times as far as the pixels it
looks at. The pixel readout was still improving at round 10, so the gap may narrow with more rounds; it hadn't
got close in the rounds that took flyvis to laps.

A second flyvis run (`results/stk-fv/laps2`: 6 more rounds with the expert's full laps and every earlier round
added) scored about the same, 1,526 m and 31 laps, with hacienda nearly solved (a lap and no rescue in 11 of 12
races) and zengarden still needing rescues.

### Held-out tracks

The second run's best readout on four tracks it never trained on (4 races each, 90 s): cornfield_crossing
691 m (best 922 m, no lap), snowmountain 370 m, fortmagma 36 m, sandtrack 1 m. Three training tracks aren't
enough for a rule that carries over; on the two that look most like the training tracks it drives a good part of
a lap.

## Through FlyWire: the bridge, offline

`fv_bridge.py` runs the same 50 fps recording through flyvis and drives FlyWire's optic lobe output types (T1,
T2, T2a, T3, T4a–d, T5a–d, Tm1–4, Tm9, Tm20; 26,708 FlyWire cells from 14,578 flyvis cells) with the flyvis cell
of the same type nearest the same place in the eye (each type scaled from its 1st to 99th percentile). The rest of
the FlyWire brain runs as before (`configs/stk-fvbridge.toml`) and the probe reads the expert's steering from the
1,305 descending neurons.

| Features (same recording) | R² fresh races | R² held-out | r held-out | Brake AUC |
|---|---|---|---|---|
| flyvis cells directly | 0.373 | −0.44 | 0.22 | 0.88 |
| FlyWire DNs, flyvis bridge, real graph | 0.282 | −0.82 | 0.14 | 0.86 |
| FlyWire DNs, flyvis bridge, random-wired | 0.293 | −0.63 | 0.10 | 0.86 |
| FlyWire DNs, our optic lobe (column view), real graph | 0.235 | −2.59 | −0.03 | 0.85 |
| Pixels | 0.263 | −0.39 | 0.06 | 0.85 |

A working optic lobe in front helps the FlyWire descending neurons (0.235 → 0.282, and on held-out tracks the
readout now steers the right way). But a randomly rewired central brain carries the signal just as well, and both
lose about a quarter of what flyvis itself holds, landing near the pixel level, which drove 589 m with no clean
laps. So the live bridge wasn't built: on this evidence it would drive about as well as pixels, and its result
wouldn't depend on FlyWire's wiring.

## Film

`fv_drive.py --record` saves every decision's action, position and eye frame; `fv_replay.py` replays it at 1080p
and high detail on the same physics steps (50 frames per second, nothing interpolated) and checks the position at
every decision. A 60 s lighthouse drive (1,121 m, one lap, no rescue) replayed with 0.0000 m drift:
`results/stk-fv/video/lighthouse-lap.mp4`.

## What this does and doesn't show

- It shows a trained fly optic lobe plus a linear readout can drive laps on its training tracks.
- It doesn't involve FlyWire: the readout sits directly on flyvis cells. Routed through FlyWire's central brain,
  the signal weakens to about the pixel level and doesn't depend on the real wiring (above).
- Not yet run: training on more tracks for held-out driving, and more flyvis models (only one of the 50 was used).

## Rescue-rule bugs and the third run (status when archived)

Earlier scores used a stall rule that rescued a stalled kart only once, so a kart pinned against a wall (zengarden
at about 244 m, where even the expert got stuck) stayed stuck. Two attempted fixes had bugs of their own: one
rescued again during the rescue animation (the kart chained rescues and went backwards), and one read past the
start of the progress array and rescued every race at its first decision. The final rule in `fv_drive.py`
rescues after 3 s with under 3 m of progress, ignores the 3 s after a rescue, and never fires in the first 3 s.

A third DAgger run (`results/stk-fv/laps3`, every earlier round plus expert laps, 6 rounds) ran with the
start-of-race bug: 1,556 m per 90 s race and at least one lap in all 36 races (zengarden 1,037 m, 12 laps),
but with one spurious rescue per race. A rescore of all readouts under the final rule
(`scripts/stk/fv-rescore.sh`) was stopped before it finished, so the tables above use the older rules. Spot
checks under the final rule: lighthouse 1,671 m with 1 rescue, hacienda 2,050 m with none.
