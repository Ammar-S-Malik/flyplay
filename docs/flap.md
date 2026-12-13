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
