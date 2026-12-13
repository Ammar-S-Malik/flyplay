# Phase 2: a trained readout on one track (2026-12-11 to 12)

**Question** ([plan](plan.md), section 6): trained by reinforcement learning on one track, does the frozen FlyWire
brain plus a readout reliably drive 3 laps? And does FlyWire's wiring matter, next to the same training on
shuffled wiring?

**Answer: no, and no.** After 300 PPO updates (307,200 decisions) on lighthouse, the FlyWire readout drives
about 1.2 laps in the 180 s limit, with 14 to 15 stall rescues per race. The shuffled-wiring control
reaches about 1.0 lap. The same training on raw pixels, with no brain at all, drives 2.6 to 3 laps and finishes
on 2 of 4 seeds. The brain's descending neurons pass on less of what the road looks like than the pixels do, and
FlyWire's wiring is not clearly better than shuffled wiring: it is ahead in the greedy races, behind in training.

## Setup

All in [python/flybrain](../python/flybrain): `stkenv.py` (parallel races), `phase2/ppo.py` (training and greedy
evaluation), run by [scripts/phase2.sh](../scripts/phase2.sh).

- **Eyes:** as in phase 1, T4/T5 driven from each half of a 32×24 view, at up to 20 Hz (the graded range phase 1
  found).
- **Brain:** frozen. 20 ms of brain time per 0.1 s decision.
- **Readout:** all 1,305 descending neurons pooled by type and side (about 950 groups), their spike counts plus
  a slow average (EMA 0.7), through a running normaliser into linear policy and value heads.
- **Actions:** 8 discrete: accelerate, half or full left and right, drift left and right, brake.
- **Reward:** metres of progress along the track (clipped to ±10 per decision), −10 per stall rescue (after 3 s
  with under 3 m of progress), scaled by 0.1.
- **PPO:** GAE (γ 0.99, λ 0.95), 1,024 decisions per update, 4 epochs, minibatch 256, clip 0.2, entropy 0.01,
  learning rate 3e-4. Races last 600 decisions (60 s) and restart on fresh seeds.
- **Readouts compared**, each for 300 updates:
  - `flywire`: the FlyWire 783 brain.
  - `shuffle0x2`: shuffled wiring (seed 1000) with every weight doubled. At normal weights its descending
    neurons stay silent at this input, which would make a readout over them meaningless. Doubled, they fire
    about as much as FlyWire's (about 37 vs 53 Hz on average; `results/phase2/calib`).
  - `pixels`: no brain. The 32×24 view pooled 2×2 plus its frame-to-frame change, with the same EMA,
    normaliser and heads.
- **Test:** greedy (most likely action) 3-lap races on lighthouse, 4 seeds never seen in training, 180 s limit.

Departures from the plan:
- **Only the readout is trained.** PPO's gradients cannot pass back through the spiking brain to the encoder, so
  the encoder is fixed (phase 1's eyes).
- **Not all at 8 races.** `flywire` ran its first 264 updates with 8 races of 128-decision rollouts. Its
  last 36 updates and all of `shuffle0x2` ran with 4 races of 256 decisions, idle half the time, to leave the PC
  usable (`LIGHT=1 scripts/phase2.sh`). `pixels` also ran with 4 races. Every update is the same 1,024
  decisions.

## Greedy 3-lap races

| Readout | Laps in 180 s (4 seeds) | Mean metres | Finished | Rescues per race |
|---|---|---|---|---|
| pixels (no brain) | 3.00, 2.87, 2.60, 3.00 | 2,522 | 2 of 4 | 2–8 |
| flywire | 1.02, 1.51, 1.05, 1.38 | 1,089 | 0 of 4 | 14–15 |
| shuffle0x2 | 0.92, 0.86, 1.14, 0.93 | 850 | 0 of 4 | 15–19 |

An earlier evaluation of the same pixel readout finished all 4 seeds (154–174 s). The game isn't exactly
repeatable across runs, so one race per seed is a noisy measure. FlyWire's lead over the control here is 4 races
each and within that noise.

## Training

Mean metres per 60 s training race (stochastic policy), by blocks of 50 updates (about 85 races each):

| Updates | pixels | flywire | shuffle0x2 |
|---|---|---|---|
| 1–50 | 376 | 273 | 334 |
| 51–100 | 465 | 233 | 369 |
| 101–150 | 493 | 232 | 343 |
| 151–200 | 661 | 75 | 360 |
| 201–250 | 770 | 193 | 368 |
| 251–300 | 802 | 228 | 354 |

The pixel readout keeps improving and halves its rescues (3.6 to 1.6 per race). Neither brain readout improves
after the first 50 updates. FlyWire's stays below the control's throughout, with a bad stretch around update 200,
and has the most rescues (about 6 per race against about 4).

## What it means

- **The training works.** The same PPO, rewards and readout reach 3 laps from pixels, so the brain runs' failure
  isn't a broken setup.
- **The bottleneck is the brain's output.** A linear readout over descending-neuron counts, at the 20 Hz input
  phase 1 chose, doesn't carry enough about the road. Phase 1's large fixed left bias and the brain's slow,
  saturating response are likely parts of it.
- **No evidence for FlyWire's wiring.** It doesn't beat the activity-matched shuffled control consistently.

## Next

Options, roughly in order of cost:
1. **Feed the readout more of the brain:** central-complex or lateral-accessory-lobe neurons upstream of the
   descending neurons, or a longer brain window per decision.
2. **Train the encoder by evolution strategies** (a few parameters: input rates and gains per eye), so the
   brain's input is tuned for what the readout needs.
3. **Retune the input.** Lower the rates to stay out of saturation, and remove the left bias at its source.

Each needs the shuffled control run the same way before anything is claimed for FlyWire.

The first was tested next, with linear probes in place of more training: see [probes.md](probes.md). It showed
that no neurons outside the optic lobe carry the road, at this input or stronger ones, which ended the project.
