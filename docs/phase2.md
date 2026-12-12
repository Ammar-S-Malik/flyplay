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

All in [python/flybrain](../python/flybrain): `stkenv.py` (parallel races), `ppo.py` (training and greedy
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

Options, roughly in order of cost (the first was tried next; see the follow-up below):
1. **Feed the readout more of the brain:** central-complex or lateral-accessory-lobe neurons upstream of the
   descending neurons, or a longer brain window per decision.
2. **Train the encoder by evolution strategies** (a few parameters: input rates and gains per eye), so the
   brain's input is tuned for what the readout needs.
3. **Retune the input.** Lower the rates to stay out of saturation, and remove the left bias at its source.

Each needs the shuffled control run the same way before anything is claimed for FlyWire.

## Follow-up: reading more of the brain (2026-12-12)

Before training a readout on more neurons, linear probes tested whether any neurons carry the information a
driver needs. [probe_record.py](../python/flybrain/probe_record.py) records the whole brain, with the same eyes
and 20 ms window, while the centre-line expert drives lighthouse. 12 races of 600 decisions, with about a
quarter of the decisions spent in held random actions, so the kart is also seen off the centre line. Ridge
regressions then predict the expert's steering, scored on held-out races
([probe_fit.py](../python/flybrain/probe_fit.py) for rates pooled by type and side,
[probe_single.py](../python/flybrain/probe_single.py) for single neurons). Both use the 20 ms counts plus slow
averages of them.

Held-out R² for the expert's steering (results/probe):

| Features | FlyWire | Shuffled (×2) |
|---|---|---|
| Pixels (384, the phase 2 baseline's input) | 0.155 | 0.152 |
| Descending neurons, single (608 / 928 that spike) | −0.003 | −0.001 |
| Neurons with ≥20 synapses onto descending neurons, single | −0.007 | −0.006 |
| Visual projection neurons, single (372 / 5,251 that spike) | −0.004 | −0.004 |
| Central brain, single (12,422 / 19,523) | −0.008 | −0.013 |
| Every neuron outside the optic lobe and sensory neurons | −0.008 | −0.016 |
| Optic lobe pooled by type and side | −0.005 | 0.002 |

Even the pixels predict the expert only weakly (it mostly steers at full lock), but no set of brain neurons
predicts it at all, in either wiring. The eyes do work: the T4 and T5 rates follow the motion on their own side
(r ≈ 0.65 to 0.69). The signal stops at the optic lobe's output. At this input only 372 of FlyWire's 7,684
visual projection neurons spike at all, and the ones that do don't follow the road.

So a bigger readout cannot help at this input: there is nothing downstream to read. The next test is the input:
drive the eyes harder or from the photoreceptors, and check, using the same probes, whether visual projection
neurons start carrying the road before training anything on them.

## Follow-up: stronger eye input (2026-12-12)

The same single-neuron probes, at several eye inputs ([scripts/probe-sweep.sh](../scripts/probe-sweep.sh)): one
episode of 4 races of 600 decisions per setting, so each R² rests on 4 held-out races. Held-out R² for the expert's
steering (results/probe/sweep):

| Input | Rate (Hz) | Pixels | FlyWire VPN | FlyWire DN | FlyWire all | Shuffled VPN | Shuffled DN | Shuffled all |
|---|---|---|---|---|---|---|---|---|
| T4/T5 | 20 | 0.13 | −0.007 | −0.010 | −0.018 | −0.001 | −0.004 | −0.011 |
| T4/T5 | 50 | 0.13 | **0.049** | **0.032** | **0.042** | −0.001 | 0.002 | 0.001 |
| T4/T5 | 100 | 0.13 | 0.027 | 0.004 | 0.024 | −0.003 | −0.003 | −0.005 |
| Lamina | 100 | 0.13 | 0.003 | −0.010 | −0.015 | | | |
| Photoreceptors | 150 | 0.13 | 0.013 | 0.003 | 0.013 | | | |
| Photoreceptors | 300 | 0.13 | 0.019 | 0.007 | 0.019 | 0.006 | 0.012 | 0.018 |
| T4/T5, new races | 50 | 0.11 | 0.011 | −0.004 | −0.000 | −0.003 | −0.001 | 0.001 |

VPN = visual projection neurons, DN = descending neurons, all = every neuron outside the optic lobe and the
sensory neurons.

Stronger input gets a little of the road out of the optic lobe in FlyWire and not in the shuffled control. At
T4/T5 50 Hz FlyWire's visual projection neurons reached R² 0.05 (r 0.22) where shuffled wiring stayed at 0. But
the repeat on new races mostly lost it (VPN 0.011, descending neurons 0), and at best it is a third of what the
pixels give. No setting gives the readout anything close to the pixels' information.

So in this model the bottleneck is the step from the optic lobe to the central brain: the eye encoding drives
the optic lobe's columns, but almost nothing about where the road is reaches the visual projection neurons. The
next test, by the same logic as feeding T4/T5 directly, is to put the view into the visual projection neurons
themselves (LC, LPLC and LLPC types, by their position in the eye) and probe the central brain again.
