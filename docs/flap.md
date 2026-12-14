# The flapping game: results

Following [the plan](flap-plan.md). Code in [python/flybrain/flap](../python/flybrain/flap); outputs in the
gitignored `results/flap`.

## Step A: game, eyes and the untrained brain (2026-12-12)

**Summary.** The game matches FlappyFly's rules, and the scripted expert reaches the 79-pillar cap in every life.
The eye view works, and the dorsal side of FlyWire's eye map is now known. The untrained brain doesn't play:
DNg02 doesn't respond to whether the gap is above or below, and flying by DNg02 alone scores 0.03 pillars per life.
FlappyFly's "biology only" fly scored 0 too. Shuffled wiring does no worse. Training a readout (step C) was always
the route to beating FlappyFly; step B (development and probes) comes first.

### A1. The game ([game.py](../python/flybrain/flap/game.py), [test_game.py](../python/flybrain/flap/test_game.py))

Written from scratch to FlappyFly's published rules (the table in [the plan](flap-plan.md#4-the-game-flappyflys-rules-our-code)),
N games batched in PyTorch. Rule checks pass: gaps stay inside the margins and move at most the set shift,
layouts are reproducible, gliding crashes into the ground, flapping nonstop hits the ceiling, and the 90 ms
cooldown refuses a second flap 40 ms later.

The scripted expert flaps when, gliding for 40 ms, it would be more than 25 px below the next gap's centre. A
smaller margin failed the original setting (12 px: mean 11.5; 0 px or less: 0), because each flap lifts the fly
about 42 px.

| Player, 30 lives | Mean | Median | Best | At the cap | At zero |
|---|---|---|---|---|---|
| Expert, training settings | 79.0 | 79 | 79 | 30 | 0 |
| Expert, original settings (100 px gap, ±140 px) | 79.0 | 79 | 79 | 30 | 0 |
| Expert, easy settings (±30 px) | 79.0 | 79 | 79 | 30 | 0 |
| Expert, training settings, other layouts | 79.0 | 79 | 79 | 30 | 0 |
| Blind rhythm (flap every 15th decision, the best fixed rhythm) | 2.8 | 2 | 8 | 0 | 5 |
| Random flapping (p = 0.25) | 0.0 | 0 | 0 | 0 | 30 |

So the cap is reachable on both settings, and a fly with no vision can score a few pillars by rhythm alone
(2.3 to 4.2 on other layout sets). That is the floor any readout must clear. The expert flaps on 6.7% of
decisions, about once every 15, which is also the best blind rhythm.

### A1. The eyes ([view.py](../python/flybrain/flap/view.py), [check_view.py](../python/flybrain/flap/check_view.py), [viewer.py](../python/flybrain/flap/viewer.py))

The game is ray-cast into every eye column, 5 rays per column, as in FlappyFly. Each column's direction comes from
its place in FlyWire's column lattice: elevation −70° to +70°, azimuth −15° (front) to 160° (behind).

**Which way is up, settled.** The dorsal rim area is the strip of eye at the top that sees polarised sky light.
Its R7/R8 photoreceptors feed the dorsal-rim medulla neurons DmDRA1 and DmDRA2. The columns whose R7/R8 make 5 or
more synapses onto those neurons (51 columns in the left eye, 56 in the right) sit at lattice v = +9.2 and +9.1 on
average, against an eye spanning −14.5 to +14.5. So +v is dorsal in both eyes, as eyes.py assumed. Which way h
points (front or back) is still unknown. The eye's outline is the same way round in both eyes, so h at least
means the same in each. For a game decided by height, this matters much less than up and down.

`results/flap/view.png` shows the check. With the fly below the gap, the bright gap sits high in both eyes; with
the fly above it, low. `results/flap/expert.mp4` is the expert flying, with both eyes' views beside the game.

### A2. Open loop: does the brain see the gap above or below? ([open_loop.py](../python/flybrain/flap/open_loop.py))

The fly was held 60 px above, level with or 60 px below the next gap's centre while the pillars scrolled past,
for 1 s, with T4/T5 driven at up to 10, 20 or 50 Hz. Each condition ran on 6 layouts, each on its own brain. The
test: Welch's t between "below" and "above", for DNg02 (all cells together) and for every descending and
visual-projection neuron type.

| Wiring | Input (Hz) | DNg02 above / level / below (Hz per cell) | DNg02 t | DN types firing | DN types with \|t\| > 4 | VPN types with \|t\| > 4 |
|---|---|---|---|---|---|---|
| FlyWire | 10 | 5.8 / 4.7 / 3.5 | −1.2 | 210 of 473 | 0 | 1 of 323 |
| FlyWire | 20 | 4.7 / 6.9 / 6.9 | 1.6 | 212 | 0 | 4 |
| FlyWire | 50 | 6.8 / 6.9 / 6.9 | 0.4 | 214 | 1 | 18 |
| FlyWire, weights ×2 | 10 | 13.3 / 13.6 / 13.4 | 0.5 | 266 | 1 | 5 |
| FlyWire, weights ×2 | 20 | 13.7 / 13.6 / 13.4 | −2.8 | 258 | 1 | 8 |
| FlyWire, weights ×2 | 50 | 13.8 / 13.8 / 13.7 | −0.3 | 258 | 3 | 16 |
| Shuffled 0, ×1 | 10 to 50 | silent | | 0 to 23 | 0 to 6 | 0 to 16 |
| Shuffled 0, ×2 | 10 | 15.3 / 3.5 / 6.1 | −1.7 | 399 | 0 | 0 |
| Shuffled 0, ×2 | 20 | 30.0 / 28.9 / 27.3 | −2.4 | 401 | 12 | 6 |
| Shuffled 0, ×2 | 50 | 32.6 / 31.9 / 31.1 | −9.6 | 403 | 94 | 127 |
| Shuffled 1, ×2 | 50 | 26.3 / 26.0 / 24.5 | −5.2 | 410 | 64 | 107 |

- **FlyWire's output barely depends on where the gap is.** DNg02 never differs (|t| ≤ 2.8), and at most 3 of 473
  descending types do, at any input or gain. Up to 18 optic-lobe output types do at 50 Hz, but shuffled wiring
  at normal weights matches that (16), so it shows only that those types sit close to the eye, not that FlyWire's
  wiring carries the gap. As in SuperTuxKart, nothing about the gap reaches the descending neurons.
- **The shuffled brain responds more, not less.** At 50 Hz, 64 to 94 descending types differ, and DNg02 falls
  slightly when the gap is above. Its random wiring spreads the overall change in the view (how much bright sky
  and dark pillar each eye sees) everywhere. That is unrelated to anything FlyWire-specific.

### A3. Closed loop: DNg02 alone flies ([dng02_fly.py](../python/flybrain/flap/dng02_fly.py))

The threshold was calibrated while the expert flew 8 lives for 15 s each. It is set so DNg02's summed count per
40 ms decision is above it on the same fraction of decisions as the expert flaps (6.7%). Then the brain flew 30
lives on layouts not used for calibration, read both ways: "bio" flaps when DNg02 is high, "opposite" when it is
low. T4/T5 input at up to 20 Hz.

| Player, 30 lives | Mean | Best | At zero | DNg02 under the expert |
|---|---|---|---|---|
| Expert | 79.0 | 79 | 0 | |
| Blind rhythm (every 15th decision) | 2.3 | | | |
| Random at the expert's rate | 0.1 | | | |
| **FlyWire, DNg02, bio** | **0.03** | 1 | 29 | 6.6 Hz per cell |
| FlyWire, DNg02, opposite | 0.00 | 0 | 30 | |
| Shuffled 0 ×2, DNg02, bio | 0.10 | 2 | 28 | 30.2 Hz per cell |
| Shuffled 0 ×2, DNg02, opposite | 0.00 | 0 | 30 | |

The untrained brain doesn't fly the game. It scores about what random flapping does, below the blind rhythm, and
no better than shuffled wiring. This matches FlappyFly's own "biology only" fly (mean about 0.02 with
mushroom-body learning, 0 without).

### What step A means for beating FlappyFly

Nothing here was expected to beat FlappyFly: its 36.6 came from a trained readout over the eye, and the plan's
step C does the same. Step A says three things for the next steps:

1. The game, the expert and the eye view are ready and checked. Scores compare directly with FlappyFly's.
2. On the raw brain, the gap's height changes a few optic-lobe output types (no more than shuffled wiring does)
   and nothing downstream. Step B's
   development (homeostatic gains per cell class) is the one change left that might carry it further. Step B
   measures this with probes before any training.
3. The eye-column readout (FlappyFly's set-up) is the main route to tier 1. A readout downstream of the optic
   lobe needs step B to change the picture first.

Cost: the open-loop runs took about 25 s per wiring and input rate (18 brains, 1 s each). A 30-life closed-loop
run took about 10 minutes per wiring, most of it the 15 s calibration flights at full brain time.

## Step B: developing the brain and probing for the gap (2026-12-13)

Step B asks one question before any training: how far into the brain does the gap's height get? It first gives
every cell class a target firing rate (development, FlappyFly's homeostatic gains), then records the whole brain
while the expert flies and fits linear probes for the gap's offset.

### B1. Development ([develop.py](../python/flybrain/flap/develop.py))

Each neuron gets one gain on its incoming synapses (new in [lif.py](../python/flybrain/lif.py); the wiring
itself stays FlyWire's). While a detouring expert flies ([game.py](../python/flybrain/flap/game.py) `Detours`)
and photoreceptors drive the brain at up to 60 Hz, each gain moves its neuron's rate towards its class's set
point: 40 s fast, then 150 s slow, as FlappyFly does. Sensory neurons keep gain 1. About 75 minutes for
FlyWire and 47 for shuffled wiring.

Mean rate over the last 40 s, in Hz (set point in brackets):

| Class | FlyWire | Shuffled | Silent (FlyWire) |
| --- | --- | --- | --- |
| Optic lobe (10) | 8.0 | 8.6 | 4% |
| Optic lobe outputs, VPN (8) | 6.9 | 7.4 | 3% |
| Centrifugal (8) | 6.5 | 6.8 | 4% |
| Central brain (5) | 5.7 | 4.7 | 9% |
| Descending (6) | 6.2 | 5.6 | 4% |
| Motor (5) | 5.8 | 4.8 | 1% |
| Endocrine (5) | 4.2 | 4.0 | 11% |
| Ascending (5) | 2.0 | 2.4 | 58% |
| Kenyon cells (1.5) | 7.1, swinging widely | 1.5 | 33% |
| MBON (8) | 12.4, swinging | 7.5 | 2% |
| DAN (3) | 4.8, swinging | 2.6 | 15% |

- **The optic lobe wakes up.** 7,302 of FlyWire's 7,684 VPNs now fire, against 372 in the raw brain.
- **Most classes reach their set points.** Two don't. The ascending neurons get little input in a brain without
  a nerve cord; 77% of them hit the gain cap of 20. FlyWire's mushroom body runs in bursts: Kenyon cells, MBONs and
  DANs swing together several times a second, which shuffled wiring doesn't do. It doesn't matter for step C,
  which doesn't read the mushroom body, but step D would need it fixed first.

### B2. Probes ([probe_record.py](../python/flybrain/flap/probe_record.py), [probe_fit.py](../python/flybrain/flap/probe_fit.py))

The expert (with random detours, so the fly is sometimes well off the gap's centre) flies 8 games at once for 60
s each, 29 lives, 12,000 decisions per brain. At each 40 ms decision we store every cell type's rate per side,
and the pixels the eye sees. A ridge probe predicts the gap's offset from the fly; cross-validated by game, so
every score is on lives the probe never saw. R² of 1 is perfect, 0 is no better than the mean.

| Features | Raw FlyWire | Raw shuffled ×2 | Developed FlyWire | Developed shuffled | FlappyFly |
| --- | --- | --- | --- | --- | --- |
| Pixels | 0.94 | 0.94 | 0.94 | 0.94 | 0.90 (image) |
| Eye input (photoreceptors to T4/T5) | 0.64 | 0.60 | 0.69 | 0.62 | 0.73 (lamina) |
| Optic lobe | 0.68 | 0.35 | 0.68 | 0.41 | |
| VPN | 0.16 | 0.41 | **0.60** | 0.40 | |
| Central brain | 0.06 | 0.74 | 0.37 | 0.76 | |
| Descending | 0.0 | 0.42 | 0.11 | 0.51 | about 0 |
| DNg02 alone | 0.0 | 0.0 | 0.0 | 0.05 | |

- **Development carries the gap's height out of the optic lobe.** In FlyWire, the VPN probe rises from 0.16 to
  0.60, and the central brain from 0.06 to 0.37. Descending neurons stay weak (0.11), which matches FlappyFly's
  "DNs about 0". DNg02 carries nothing.
- **FlyWire beats shuffled wiring inside the visual system.** The optic lobe scores 0.68 against 0.41, and the
  VPNs 0.60 against 0.40. This is the first place where FlyWire's wiring keeps more of the picture than random wiring.
- **Shuffled wiring scores higher downstream (central 0.76, descending 0.51).** This isn't evidence that it
  works better. Random wiring spreads every input everywhere, so a linear probe can read the input back from
  anywhere, like a random projection. FlyWire routes the eyes' output to particular places, and the gap's height
  isn't one of the things it sends on to the descending neurons. The test that matters is whether a readout can
  *fly* with these features, in step C.
- **Our eye matches FlappyFly's.** Pixels 0.94 against their 0.90; eye input 0.69 against their lamina 0.73.

### What step B means for beating FlappyFly

1. **Tier 1, the eye readout, has the same information FlappyFly had.** Step C can go straight to it.
2. **Tier 2 is now realistic over VPNs.** In the developed brain the VPNs hold almost as much as the eye input
   (0.60 against 0.69), and more than shuffled wiring does. A VPN readout is the best chance of a central-brain
   result that FlyWire's wiring earns.
3. **A descending-neuron readout looks weak** (0.11), and DNg02 alone can't fly (tier 3 is very unlikely).
4. Step C uses the developed brains: `results/flap/develop/flywire_photoreceptors.pt` and
   `shuffle0_photoreceptors.pt`.

Cost: development 75 + 47 minutes; recordings about 25 minutes per brain; probes a few minutes.

## Step C: trained readouts (in progress, 2026-12-13 to 14)

[train.py](../python/flybrain/flap/train.py) trains one readout and evaluates it on FlappyFly's protocol;
[scripts/flap_c.sh](../scripts/flap_c.sh) runs both for one configuration.

- **Learner:** a linear Q over 64 whitened principal components of the readout, times 6 bins of the time since
  the last flap (FlappyFly's set-up). SARSA(λ 0.8, γ 0.94) online in 8 to 16 games at once, plus replay from a
  30,000-transition memory. Reward +1 per pillar, −1 per crash, plus potential-based shaping from the gap offset.
  Easy gaps (shift ±30) until the last 20 lives average 20 pillars, then the training setting.
- **Recipe search on pixels** (no brain, minutes per run):
  - The learning rate matters. At 0.05 the fly is stuck near 3 pillars after 600 lives; 1 works; 5 diverges.
  - Exploration has to fall to zero. The fly took off only once ε neared 0, since random flaps near a pillar
    end lives.
  - Heavy replay (512 per decision), 16 components, and least-squares policy iteration were no better.
- **Brain time step:** 0.25 and 0.5 ms double or triple every class's firing compared with 0.1 ms
  ([dt_check.py](../python/flybrain/flap/dt_check.py)), so brain readouts stay at 0.1 ms. 16 brains take about
  1 s per 40 ms decision.

### C1. The pixels ceiling and the blind floor

| Readout | Lives | Training layouts (mean / median / at cap) | Unseen | Original | Blind |
| --- | --- | --- | --- | --- | --- |
| FlappyFly, shipped (lamina PCs) | about 300 | 36.6 / 33 / 1 | 34.8 / 27 | 0.5 | 0 |
| Pixels, seed 0 (learning rate 1) | 600 | **79.0 / 79 / 30** | **79.0** | 0.17 | 0 |
| Blind (time since flap only) | 1,500 | 0 | | | |

The learner can fly the game perfectly from what the eye sees: all 30 lives reach the 120 s cap on training
layouts and on layouts it never saw. With its senses zeroed, it scores 0, so it flies by sight, not by rhythm.
It doesn't transfer to the original setting's 100 px gaps (0.17 against FlappyFly's 0.5), which it never trained on.

### C2. Tier 1: the eye readout beats FlappyFly

The same learner reads the developed FlyWire brain's lamina (L1 to L5, 7,952 neurons, counted over each 40 ms
decision), as FlappyFly's shipped readout does. Seed 0, 600 lives (523 on easy gaps, 77 on the training setting),
then FlappyFly's evaluation: 30 fixed lives per condition, no exploration.

| Readout | Training layouts (mean / median / best / at cap / at 0) | Unseen | Original | Blind |
| --- | --- | --- | --- | --- |
| FlappyFly, shipped (lamina) | 36.6 / 33 / | 34.8 / 27 | 0.5 | 0 |
| **FlyWire eye, seed 0** | **52.2 / 65 / 79 / 13 / 1** | **39.9 / 33 / 79 / 9 / 3** | **1.0** | 0 |

- It beats FlappyFly's averages on every condition. On training layouts the margin is clear: bootstrap 95% interval
  41.4 to 62.4, and 0.2% of resamples fall at or below 36.6. On unseen layouts it is ahead but not yet certain:
  29.0 to 50.9, with 18% of resamples at or below 34.8.
- Blinded, it scores 0: it flies by what the brain's eye passes on, not by rhythm.
- Lives are long or short, rarely middling: 13 of 30 training lives and 9 of 30 unseen lives reach the 120 s cap.
- [film.py](../python/flybrain/flap/film.py) filmed it on four training layouts: 79, 78, 78 and 12 pillars.
  The 79 is `results/flap/eye_flywire_s0.mp4` (not in git: 14 MB).
- FlappyFly's seeds ranged from 6 to 37, so one seed is not enough. Seed 1 is training.

### C3. Tier 2: optic lobe outputs, FlyWire against shuffled wiring

The readout pools the developed brain's 7,684 visual projection neurons by type and side (641 groups). Same
learner, same 600 lives.

| Wiring, seed | Lives on the training setting | Training layouts (mean / median / at 0) | Unseen (mean / median / at cap) | Original | Blind |
| --- | --- | --- | --- | --- | --- |
| FlyWire, 0 | 58 | 8.6 / 4 / 9 | 4.2 / 0 / 0 | 0.27 | 0 |
| FlyWire, 1 | 52 | 5.6 / 0.5 / 15 | 15.3 / 2 / 1 | 0.27 | 0 |
| Shuffled, 0 | 0 (never left easy gaps) | 4.7 / 2.5 / 11 | 2.1 / 0 / 0 | 0.23 | 0 |
| Shuffled, 1 | 0 (never left easy gaps) | 3.9 / 2 / 6 | 3.4 / 2.5 / 0 | 0.20 | 0 |

- Both FlyWire seeds reached the training setting (last 20 lives averaging 20 on easy gaps) by life 548; the shuffled
  brain never did in 600 lives.
- Pooling both seeds a side (60 lives each), FlyWire averages 7.1 against 4.3 on training layouts (permutation
  test, one-sided p = 0.09) and **9.8 against 2.8 on unseen layouts (p = 0.001)**. FlyWire's real wiring carries
  the game through the optic lobe better than shuffled wiring does.
- It is still far below FlappyFly, and its lives are all or nothing: up to half score 0 while others reach the cap.
- Running: FlyWire seed 0 continues to 1,200 lives (its 600-life results are kept in `eval600/`).

Also running: the eye readout on the shuffled brain (does the tier 1 win need FlyWire's wiring, or only the lamina's
nearness to the photoreceptors?) and eye readout seed 1.

### Interruptions

A Windows Update restart at 04:59 on 2026-12-13 stopped the first three runs. They resumed from their last
checkpoints with `--resume` (eye from life 100, FlyWire optic lobe from 300, shuffled from 400), with exploration
continuing where it stopped and fresh layouts. The first evaluation of the FlyWire optic lobe readout ran out of
spare layouts while good lives played to the cap; it was fixed and rerun.

