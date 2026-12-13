# The flapping game: plan

**Goal: beat FlappyFly's averages.** [FlappyFly](https://github.com/baltap/FlappyFly) (baltap, September 2026) is
the only published fly-connectome game player with measured scores. On the same game rules and the same
evaluation, our fly must pass more pillars per life than FlappyFly's best fly does:

| FlappyFly's shipped fly (30 lives, learning off, 120 s cap = 79 pipes) | Mean | Median | Best |
|---|---|---|---|
| Training layouts | **36.6** | 33 | 79 (6 lives at the cap) |
| Unseen layouts (seed 99) | **34.8** | 27 | 79 (7 lives at the cap) |
| Original difficulty (100 px gap, 140 px shift) | 0.5 | 0 | 3 |
| Blind (eye input cut) | 0 | 0 | 0 |
| Its other checkpoints (frozen, training layouts) | 8.8, 6.3, 6.0, 5.3, 2.0 | | |

SuperTuxKart turned out to be too hard for this brain (see the [README](../README.md#conclusion)): steering needs
the position of road edges, and that never got past the optic lobe. The flapping game has one yes/no action every
40 ms (flap or glide) and one quantity that matters: is the next gap above or below the fly?

## Contents

1. [What FlappyFly did](#1-what-flappyfly-did)
2. [What the biology says](#2-what-the-biology-says)
3. [What our own results say](#3-what-our-own-results-say)
4. [The game: FlappyFly's rules, our code](#4-the-game-flappyflys-rules-our-code)
5. [The eyes](#5-the-eyes)
6. [The brain](#6-the-brain)
7. [Readouts and training](#7-readouts-and-training)
8. [Steps](#8-steps)
9. [How we beat FlappyFly](#9-how-we-beat-flappyfly)
10. [Evaluation and what counts as winning](#10-evaluation-and-what-counts-as-winning)
11. [Risks](#11-risks)
12. [Compute and keeping the PC comfortable](#12-compute-and-keeping-the-pc-comfortable)
13. [Order of work](#13-order-of-work)
14. [References](#14-references)

## 1. What FlappyFly did

From its README, [docs/DESIGN.md](https://github.com/baltap/FlappyFly/blob/HEAD/docs/DESIGN.md),
[docs/RESULTS.md](https://github.com/baltap/FlappyFly/blob/HEAD/docs/RESULTS.md) and its game and evaluation
scripts (read 2026-12-12). The repository has **no licence**, so none of its code is reused here: we take its
published rules and numbers, and write everything ourselves.

**Brain.** The Janelia/Google MaleCNS v1.0 connectome (166,000 neurons, 125 million synapses), cut to 79,992
neurons and 4.27 million connections: the short paths from eye to wing neurons plus the whole mushroom body.
Leaky integrate-and-fire neurons with Shiu et al. 2024's parameters, 1 ms steps, signs from predicted transmitter.
About 2.5× real time on one CPU core in Node.

**Eye.** The game is ray-cast in 3D from the fly into each of 4,363 lamina columns (5 rays per column, 2.5°
acceptance), re-rendered every 8 ms. Columns cover elevation −70° to +70° and azimuth −15° to 160°. Pipes are
pillars 52 px deep and 200 px wide with a horizontal slot; the ground is a striped plane; the sky is bright.
Photoreceptor signals are low-pass filtered (8 ms) and adapt over 300 ms. L1/L2 respond to darkening, L3 to
sustained darkness.

**Development (before any game).** Homeostatic synaptic scaling on flight scenes: every neuron class is pulled
towards a firing set point (eye 12, optic lobe 10, visual projection neurons 8, central brain 5, descending neurons
6, Kenyon cells 1.5, MBONs 8, dopamine neurons 3 Hz), for 40 s at rate 0.25 then 150 s at 0.08, after which the
gains are frozen. The connections themselves are never changed.

**Playing.** Two readouts were tried:
- *Biology only:* flap when the DNg02 population's z-score is above −0.2, calibrated so the fly hovers. With
  mushroom-body learning: best 1 pipe, mean about 0.02 over the first 50 lives. Without it: 0.
- *Hybrid* (the shipped fly): two linear Q-value readouts, Q(flap) and Q(glide), over 64 principal components of
  lamina activity plus a bias, crossed with 6 Gaussian bins of time since the last flap (390 features), plus a copy
  of the last wingbeat. Trained by SARSA(λ = 0.8, γ = 0.94, step 0.1), with 3,000 replayed one-step updates from a
  30,000-transition memory after each life. Reward +1 per pipe, −1 per crash, plus potential-based shaping
  −|gap offset| / 100.
- The same reward-prediction error drives the dopamine neurons PAM (positive error) and PPL1 (negative), 120 ms
  of current, which change the 8,286 Kenyon cell → MBON synapses (eligibility-trace rule, recovery over 2 min).

**Decoding (ridge, blocked 5-fold).** The gap's offset from the fly: R² 0.90 from the raw image, 0.73 from lamina
components, about 0 from descending neurons, Kenyon cells, MBONs and DNg02 (median DNg02 rate in flight: 0.2 Hz).

**What didn't work:** actor-critic; a linear readout over raw neuron pools (no learning in 300 lives); a random
Kenyon-cell-like expansion of the components; no replay (best 17); no shaping (best 25, mean 2.0 frozen).

**Lessons for us.**
1. The shipped fly reads the eye, not the central brain. "Beating FlappyFly" with an eye-layer readout is a fair
   comparison of like with like; doing it from the central brain would be a stronger result than theirs.
2. Their result is one seed out of five (frozen means 37, 9, 6, 6, 5). Averaged over seeds, their method gives
   about 12 pipes per life. We should report every seed.
3. The fly fails the tighter "original" difficulty (0.5). There is room to beat them there too.
4. Shaping and replay mattered a lot. A plain linear readout over neuron pools didn't learn.
5. Not published: training layout seed, number of training lives, camera height and pitch. We choose our own
   and say so.

## 2. What the biology says

- **DNg02 sets wing power.** Namiki et al. 2022 (Current Biology): at least 15 pairs of near-identical DNg02 cells
  control wingbeat amplitude by a population code; stroke amplitude rose about 1.8° for each extra pair activated
  (2.8° in closed-loop stripe fixation). DNg02 cells respond to visual motion in flight. So "more DNg02 → flap
  harder" is the natural biological reading, and the sum over all DNg02 cells (both sides) is the signal.
- **Flies hold altitude by horizontal edges.** Straw, Lee and Dickinson 2010 (Current Biology): flying
  *Drosophila* set their altitude to match nearby horizontal edges, using edge tracking, wide-field stabilisation
  and expansion avoidance, not a fixed ventral optic flow. The gap's top and bottom edges are exactly such
  horizontal edges. If any innate pathway can play this game, it is this one.
- **Where position gets lost.** Lobula columnar (LC) neurons tile the eye but their outputs converge on glomeruli
  where retinotopy is lost (Wu et al. 2016, eLife). An "edge is above me" signal must therefore survive as a
  feature (a specific cell type firing), not as a map. That is one reason vertical position may not reach the
  central brain, as both our probes and FlappyFly's suggest.

## 3. What our own results say

From SuperTuxKart ([phase1](phase1.md), [phase2](phase2.md), [probes](probes.md)):
- Left-eye vs right-eye stripes reached DNa02 in FlyWire and not in shuffled wiring. A coarse, whole-eye-region
  signal is the one thing that got through.
- Only 372 of FlyWire's 7,684 visual projection neurons fired at all, and none followed the road. FlappyFly's
  homeostatic set points (8 Hz for those neurons) attack exactly this problem, which is why step B adds them.
- A linear PPO readout on raw pixels learned fine; on descending neurons it stalled after about 50 updates. The
  training code works; the brain's outputs were the limit.

## 4. The game: FlappyFly's rules, our code

`python/flybrain/flap/game.py`, written from scratch in PyTorch, N games batched on the GPU. Every rule matches
FlappyFly's published game so scores compare directly. All values in the original 60-frames-per-second units,
stepped in 1 ms sub-steps.

| Rule | Value |
|---|---|
| World | 288 × 512 px, y down; ground at y = 400 px |
| Gravity | 0.25 px/frame² (≈ 0.0009 px/ms²) |
| Flap | sets vertical speed to −4.6 px/frame (≈ −0.276 px/ms) |
| Maximum fall speed | 10 px/frame (≈ 0.6 px/ms) |
| Flap cooldown | at least 90 ms between flaps |
| Scroll speed | 2 px/frame (120 px/s) |
| Fly | fixed at x = 70 px, radius 10 px, starts at y = 180 px |
| Pipes | 52 px wide, fronts 180 px apart, first front at x = 260 px |
| Gap (training / original) | 150 px / 100 px |
| Gap centre shift between pipes (training / original) | uniform in ±60 px / ±140 px from the previous centre, clamped |
| Gap limits | edges at least 60 px from the top and from the ground; first centre at 180 px |
| Crashes | fly bottom reaches the ground; fly top reaches y = 0; inside a pipe's width with the fly's vertical extent (0.8 × radius = 8 px) beyond a gap edge |
| Score | a pipe counts once its right edge passes the fly's left edge (x = 60 px) |
| Decision | every 40 ms: flap or glide |
| Life cap | 120 s (79 pipes); a capped life keeps its score |

Also in game.py:
- **Seeded layouts:** a layout is a seed. Training uses its own seeds; evaluation uses fixed seeds never used in
  training, plus a set named "seed 99" for the unseen-layout comparison. (Our generator isn't FlappyFly's, so our
  seed 99 isn't their layout; it plays the same role.)
- **Scripted expert:** flap when the fly is below the next gap's centre by more than a margin, predicting 40 ms
  ahead. Test before anything else: the expert must reach the 79-pipe cap in 30 of 30 lives on training settings,
  and nearly so on original settings. If it can't, the rules are wrong.
- **A viewer:** renders a life to video from the recorded states, for checking by eye and for the final video.
  Plain shapes, our own look, no borrowed art.

## 5. The eyes

`python/flybrain/flap/view.py`.

- **Ray-cast like FlappyFly.** The world is extruded into 3D: pillars 200 px deep, a striped ground plane, bright
  sky. Each eye column gets a viewing direction (azimuth, elevation) from its lattice position, covering about
  −15° to 160° in azimuth (from straight ahead to behind, on its own side) and −70° to +70° in elevation. Five rays
  per column, averaged; re-rendered every 8 ms.
- **Both eyes.** The world is the same on both sides, so both eyes see mirror images. That is fine: the signal we
  need is vertical, not left/right.
- **Into the existing encoder.** [eyes.py](../python/flybrain/eyes.py) turns luminance into Poisson rates per
  input neuron (edge strength plus change). The ray-caster replaces its "left half / right half of a frame" step;
  the rate rule stays. Input sets: photoreceptors (closest to FlappyFly), lamina, or T4/T5.
- **Up is up?** Which way the column lattice points isn't in FlyWire's tables (eyes.py assumes +v is up; left
  untested in SuperTuxKart). For this game it decides everything. Step A1 settles it: a horizontal edge swept
  vertically must give upward-moving responses in the T4/T5 subtypes tuned to upward motion. If the result is
  ambiguous, both orientations are carried through step A.
- **A picture to check:** for each eye, the column luminances drawn on the hex lattice beside the game frame, to
  confirm a gap above the fly lands on the upper columns.

## 6. The brain

- FlyWire 783 (139,255 neurons), Shiu et al.'s LIF in [lif.py](../python/flybrain/lif.py), 0.1 ms steps, 8 brains
  per batch on the GPU. A 40 ms decision is 400 brain steps: brain time runs at game time, as in FlappyFly.
- **Time step check:** compare 0.1 ms with 0.25 ms and FlappyFly's 1 ms on the same input. If DN and VPN rates
  match within 10%, use the larger step: up to 10× faster training.
- **Two brains, both with shuffled controls:**
  - **Raw:** synapse counts as weights, as in SuperTuxKart.
  - **Developed:** FlappyFly's idea, new to this project. One gain per neuron, pulled by homeostatic scaling towards
    a set point for its class (FlappyFly's values: eye 12, optic lobe 10, VPN 8, central 5, DN 6, Kenyon cells 1.5,
    MBON 8, dopamine neurons 3 Hz), while the fly watches flight scenes (not the scored game), then frozen. The
    wiring stays FlyWire's exactly. This is a cheap first version of the README's "train the neurons, not the
    wiring", and the best candidate for getting visual signals past the optic lobe.
- The shuffled brain gets the same development, so any difference is the wiring's.

## 7. Readouts and training

**Readouts.** Every readout is trained and evaluated for FlyWire and for shuffled wiring, raw and developed:

| Readout | Reads | Role |
|---|---|---|
| DNg02 alone | summed DNg02 rate; flap above a threshold set for hovering when blind | the biological fly (no training) |
| Descending neurons | all ~1,300, pooled by type and side, as in phase 2 | the central brain's output |
| Visual projection neurons | pooled by type and side | the optic lobe's output |
| Eye columns | lamina or T4/T5 rates, reduced to 64 principal components (FlappyFly's set-up) and to a larger 256 | **like-for-like with FlappyFly** |
| Raw pixels | the ray-cast column luminances, no brain | the ceiling for this training |
| Blind | time since the last flap only | the floor: every readout must beat it |

Every readout also gets the time since the last flap as 6 Gaussian bins (an efference copy, as in FlappyFly),
because the connectome has no wing circuits to supply a flap rhythm.

**Training.** Two learners, because FlappyFly's worked and ours scales:
1. **FlappyFly's recipe**, reimplemented: linear Q(flap), Q(glide), SARSA(λ 0.8, γ 0.94), replay of 3,000 updates
   per life from a 30,000-transition memory, ε-greedy exploration. Reproducing their result on our eye-column
   readout is step C's first checkpoint.
2. **PPO** from [phase2/ppo.py](../python/flybrain/phase2/ppo.py) with 2 actions, 8 games at once, and the same
   reward.

**Reward:** +1 per pipe, −1 per crash, plus potential-based shaping −|gap offset| / 100 (FlappyFly found it
mattered: without it, mean 2.0).

**Curriculum:** start with 150 px gaps and ±30 px shifts, widen to the training setting (±60 px) once the fly
averages 20 pipes, and later train a second fly towards the original setting.

## 8. Steps

Every step is checked against shuffled wiring and the blind baseline before moving on. Times are estimates on the
RTX 5060 at gentle settings.

### A. Game, eyes and the untrained brain (2 to 3 days)

1. **Game and expert:** the rules table, the expert reaching the cap, the viewer. Lattice orientation settled.
2. **Open loop:** a gap above vs below the fly at several input rates, raw brain. Does DNg02, or any descending
   neuron type, respond differently in FlyWire and not in shuffled wiring?
3. **Closed loop:** DNg02 alone flies 30 lives. Compare with the blind flapper and random flapping. (FlappyFly:
   biology only scored 0. Matching that is expected; beating it would be news.)

### B. Development and probes, before any training (1 to 2 days)

The lesson from SuperTuxKart: measure where the signal goes before spending days training.
1. **Develop** the brain (homeostatic gains), FlyWire and shuffled. Check every class reaches its set point and
   how many VPNs now fire (raw: 372 of 7,684).
2. **Probe:** record the whole brain while the expert plays (with random detours, so the fly is seen above and
   below the gap), then fit ridge probes for the gap's offset on held-out lives, from: pixels, eye columns, VPNs,
   central brain, descending neurons, DNg02. Raw and developed, FlyWire and shuffled. FlappyFly's numbers to
   compare: image 0.90, lamina 0.73, DNs about 0.
3. **Decide:** if the developed brain's VPNs or DNs carry the offset clearly above shuffled, those readouts are the
   main bet for step C. If not, step C still runs them, but the expected winner is the eye-column readout.

### C. Trained readouts: beat FlappyFly (about a week)

1. **Reproduce:** FlappyFly's recipe on the developed brain's eye-column readout. Target: within reach of their
   36.6 (any seed above about 12, their average over seeds, shows the reimplementation works).
2. **Improve** (section 9) on the eye-column readout until it beats 36.6 and 34.8.
3. **Train the brain-side readouts** (VPN, DN) with the best recipe, FlyWire and shuffled.
4. **Seeds:** 3 seeds for every readout that matters, all reported.

### D. Optional: learning inside the brain

FlappyFly's dopamine rule on the Kenyon cell → MBON synapses, with an MBON readout. Only if step B finds the gap's
offset in the central brain, since otherwise the mushroom body has nothing to learn from.

### E. Write-up and video (1 day)

`docs/flap.md` with every number and the controls, a README section, and a video of the best fly next to its eye
view.

## 9. How we beat FlappyFly

The levers, in the order to try them:

1. **More practice.** FlappyFly's fly was frozen at about life 300 on one CPU core. We run 8 games at once on the
   GPU and can afford thousands of lives.
2. **Seeds.** Their 36.6 is the best of five seeds. We train several and keep the best for the head-to-head, but
   report all of them; our mean over seeds should also beat theirs (about 12).
3. **Richer eye features.** 256 components instead of 64, T4/T5 motion as well as lamina contrast, and two time
   points (now and 40 ms ago) so the readout sees vertical motion as well as position.
4. **Better learners.** PPO with batched games; and SARSA with prioritised replay.
5. **Curriculum** from easy gaps to the training setting, then to the original setting.
6. **The developed brain** may make VPN or DN readouts competitive, a better result than theirs.
7. **Expert warm start (optional, reported separately):** behaviour cloning from the scripted expert before
   reinforcement learning. Faster, but it changes the comparison, so a fly trained this way is listed apart.

## 10. Evaluation and what counts as winning

**Protocol, matching FlappyFly:** learning and exploration off, greedy actions, 30 lives per condition, 120 s
cap, training settings (150 px gap, ±60 px shift). Report mean, median, best, lives at the cap and lives at zero.
Separate tables for training layouts, unseen layouts and original settings; plus blind and shuffled controls for
every fly.

**Report template:**

| Fly | Brain | Readout | Seeds | Training layouts (mean / median) | Unseen | Original | Blind | Shuffled |
|---|---|---|---|---|---|---|---|---|
| FlappyFly (shipped) | MaleCNS, developed | lamina PCs | best of 5 | 36.6 / 33 | 34.8 / 27 | 0.5 | 0 | not run |
| ours | FlyWire, developed | eye columns | 3 | | | | | |
| … | | | | | | | | |

**Winning tiers:**

| Tier | Result | Meaning |
|---|---|---|
| 1 (the goal) | Eye-column readout beats 36.6 mean (training) and 34.8 (unseen), and is 0 when blind | We beat FlappyFly like for like. |
| 2 | The same, with a VPN or DN readout, and FlyWire clearly beats shuffled | Beat FlappyFly *through the central brain*, which FlappyFly couldn't. A real scientific result. |
| 3 | DNg02 alone (untrained readout) beats blind and shuffled | The connectome itself flies. Unlikely, and the headline if it happens. |
| Bonus | Above 0.5 on the original setting | Beat them on the hard game too. |

Over 30 lives a mean of 36.6 has a wide spread (their median is 33 and best 79), so "beat" means our mean over 30
lives is higher on two separate 30-life runs, and we give a bootstrap interval for the difference.

## 11. Risks

| Risk | What we do |
|---|---|
| The lattice is upside down or sideways | Step A1 tests it before anything else |
| The brain is too slow to train for thousands of lives | Larger time step (section 6); 16 brains per batch if the GPU memory allows; train the eye-column readout on recorded eye activity first |
| Our scores aren't comparable (different layouts, physics detail) | Same rules and protocol; the expert sanity check; report layout seeds; compare on unseen layouts too |
| Eye-column readout is "just the eye" | Say so plainly; that is also what FlappyFly's shipped fly is. Tier 2 is the brain claim |
| Development makes shuffled wiring look as good as FlyWire | Then the write-up says so, as in SuperTuxKart |
| One lucky seed | Report all seeds and both 30-life runs |

## 12. Compute and keeping the PC comfortable

- Brain cost: about 1.15 ms per step for 8 brains, so one 40 ms decision for 8 games takes about 0.46 s at
  0.1 ms steps. A PPO update of 1,024 decisions takes about 1 minute; 300 updates about 5 hours. A full 30-life
  evaluation, if every life reached the cap, takes about 1.5 hours. A larger time step cuts all of these.
- No SuperTuxKart processes: the game is a few tensors on the GPU.
- Everything runs through [scripts/gentle.sh](../scripts/gentle.sh): below-normal priority, 6 brain threads, at most
  8 brains per batch (16 only after checking memory), at most 3 GPU jobs at once, GPU memory capped with
  `torch.cuda.set_per_process_memory_fraction`.

## 13. Order of work

1. `flap/game.py`: rules, seeded layouts, expert, tests (expert reaches the cap; crash and scoring edge cases).
2. `flap/view.py`: ray-casting into the eye columns; the lattice orientation test; the hex-lattice picture.
3. `flap/viewer.py`: video of a life with its eye view.
4. Step A: `flap/open_loop.py`, `flap/dng02_fly.py`.
5. Step B: `flybrain/develop.py` (homeostatic gains), `flap/probe_record.py`, reusing
   [probes/probe_fit.py](../python/flybrain/probes/probe_fit.py).
6. Step C: `flap/sarsa.py` (FlappyFly's recipe), `flap/ppo.py` (from phase 2), `flap/evaluate.py` (the protocol in
   section 10), `scripts/flap.sh`.
7. Step E: `docs/flap.md`, README, video.

## 14. References

- FlappyFly: [github.com/baltap/FlappyFly](https://github.com/baltap/FlappyFly) (README, docs/DESIGN.md,
  docs/RESULTS.md; no licence, no code reused).
- Namiki, S. et al. 2022. A population of descending neurons that regulates the flight motor of *Drosophila*.
  Current Biology. [PMC9206711](https://pmc.ncbi.nlm.nih.gov/articles/PMC9206711).
- Straw, A. D., Lee, S. and Dickinson, M. H. 2010. Visual control of altitude in flying *Drosophila*. Current
  Biology 20, 1550–1556. [doi:10.1016/j.cub.2010.07.025](https://doi.org/10.1016/j.cub.2010.07.025).
- Wu, M. et al. 2016. Visual projection neurons in the *Drosophila* lobula link feature detection to distinct
  behavioral programs. eLife 5, e21022. [elifesciences.org/articles/21022](https://elifesciences.org/articles/21022).
- Shiu, P. K. et al. 2024 (the LIF model); Dorkenwald et al. 2024 and Schlegel et al. 2024 (FlyWire);
  Lappalainen et al. 2024 (flyvis); Schulman et al. 2017 (PPO); as in the [README](../README.md).
- Other fly-connectome game demos (no scores published): Doom (Alex Wormuth), Super Mario 64
  ([github.com/ornata/fly](https://github.com/ornata/fly)), Minecraft and Beat Saber, reported by
  [Gizmodo](https://gizmodo.com/google-mapped-a-fruit-flys-brain-now-its-playing-doom-and-super-mario-64-2000808616).
