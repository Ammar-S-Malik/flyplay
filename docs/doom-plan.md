# FlyPlay: Doom plan

> Finished and superseded by [body-plan.md](body-plan.md): Stage A on health gathering reached 20.8 medkits per episode on fresh episodes ([demo.md](demo.md)). Kept as the record of the Doom phase.

Doom (through ViZDoom) becomes FlyPlay's main game. Snake stays as the fast test environment: milestones 1 and 2 are already built on it, and every brain change must keep working there before it goes to Doom. Everything else in [design.md](design.md) stays: the connectome crate, the rate-model simulator, evolution then dopamine learning, and the controls.

## Why Doom

- **Recognition.** "Can it run Doom?" is the best-known benchmark for odd hardware. Human neurons grown on a chip have already played it (Cortical Labs CL1, about 200,000 cells, early 2026), and they played badly.
- **A clear story.** The fly connectome has about 139,000 neurons, a similar count. FlyPlay asks whether a real, mapped wiring diagram plays better than a dish of cells or a random graph of the same size.
- **Controls answer the usual criticism.** Much of the CL1 result came from how the game was fed into the cells. FlyPlay's random-wiring, shuffled-wiring and lesion tests measure how much the wiring itself contributes.

## Where the repo stands

| Crate | State | Role in the Doom plan |
| --- | --- | --- |
| `connectome` | Built | Unchanged |
| `brain` | Built | Unchanged; a third readout group is added for attack |
| `vision` | Built | Unchanged; Doom frames are shrunk to the same 32 × 32 image first |
| `snake` | Built | Test environment and regression check |
| `train` | Built, with an `Env` trait | Rollouts run on Snake or Doom unchanged |
| `doom` | Built | `DoomEnv`: ViZDoom games in Python worker processes, driven over pipes |
| `cli` | Built | `play` and `probe` run Doom when the config has a `[doom]` section (`configs/doom.toml`) |

## Step 1: an environment trait (done)

`train` defines an `Env` trait in `crates/train/src/env.rs`: a batch of games that each give a square grey image and take one turn per tick (`-1` left, `0` straight, `1` right), with reset, done, reward and per-game totals. `SnakeEnv` implements it with no change in behaviour: play, probe and random-baseline outputs match the old code exactly. Doom implements the same trait next, so evolution, dopamine learning and the controls work on both games without copies. Attack in defend the center will need the turn type widened to a small action set.

## Doom setup

**Engine.** ViZDoom, installed with `pip install vizdoom`. It bundles the free Freedoom game data, so no commercial Doom files are needed or stored in the repo.

**Scenarios, in order.**

| Order | Scenario | What the fly does | Actions | Why this order |
| --- | --- | --- | --- | --- |
| 1 | Health gathering | Walks around picking up medkits on a floor that drains health | Turn left, turn right, move forward | Food-seeking in 3D: closest to Snake and to what a fly already does |
| 2 | Defend the center | Stands still, turns toward approaching enemies and shoots | Turn left, turn right, attack | Target tracking; adds one action |
| 3 | Health gathering supreme | Same as 1 with a harder maze and poison vials | Turn left, turn right, move forward | Held-out test of generalisation |

Full Doom levels are out of scope: they need maps, keys and memory that a fly brain does not have.

**Observation.** Grey-scale screen at the lowest resolution (160 × 120), cropped and shrunk to the same 32 × 32 image the `vision` crate already takes. Use frame skip (repeat each action for 4 frames) so the brain gets time to settle.

**Actions.** Turning comes from the existing left/right steering readout. In health gathering, "straight" maps to move forward. In defend the center, a third readout group of descending neurons drives attack; which cell types to use is set in the config, like `steering_types`.

**Reward signal to dopamine neurons.**

- Health gathering: medkit picked up fires PAM (reward); health lost and death fire PPL1 (punishment).
- Defend the center: enemy killed fires PAM; damage taken and death fire PPL1; a small cost per wasted shot.

**Splits and seeds.** Every episode uses a fixed seed so runs can be replayed. Scenario 3 is never used for training.

## Rust and Python bridge (done)

ViZDoom is C++ with an official Python API. Rust stays in charge and the game runs in Python worker processes, so evolution, the controls, the probe and decoding all use the same `Env` trait as Snake, with no PyO3 build step.

- `crates/doom` holds `DoomEnv`. It starts one `python/doom/worker.py` process per game and swaps small binary messages over stdin and stdout: one byte per turn out, and per game a reward, a flag byte and the 32 × 32 grey image back. A step writes to every worker before reading any reply, so the games advance in parallel.
- One process per game: several ViZDoom games in one process slow each other down about 100-fold.
- Workers ask Windows for 1 ms timer resolution. Without it, a decision that follows a pause (while the brain thinks) cost about 20 ms instead of 0.3 ms; with it, about 4–6 ms.
- The worker shrinks the whole frame to 32 × 32 (squash, not crop: see [notes/2026-12-09-doom-vision.md](notes/2026-12-09-doom-vision.md)) and reports a health increase as a medkit picked up.
- PyO3 or binding ViZDoom's C++ directly stay possible if the pipes ever become the bottleneck; they are not now.
- CI keeps running only the Rust tests; Doom runs stay local.

## Speed

Measured here (see [notes/2026-12-09-doom-speed.md](notes/2026-12-09-doom-speed.md)): about 5,000 decisions per second for one ViZDoom process at these settings and 15,000 with 8, against about 430 per second for 16 brains on the real connectome. The brain, not Doom, sets the pace. Still:

- Lowest resolution, no sound, no on-screen HUD.
- Frame skip of 4.
- Fewer simulation steps per decision (5 instead of 10) if a generation runs long: the brain is the cost.
- Short episodes during Stage A on Doom; full-length episodes only for final scoring.
- Time one Stage A generation on Doom early. If it takes more than a few minutes, shrink the population or episode length before adding features.

## Milestones from here

Weeks assume part-time work. Don't start a phase until the gate before it passes.

1. **Done: Connectome, simulator, Snake, vision, readout.** Built and tested.
2. **Done in part: real connectome probe.** FlyWire 783 is imported (139,255 neurons, 3,732,460 edges). Activity is stable under constant input, and food side reaches DNa01/DNa02 with the right sign, but only for a few ticks before an image-independent state takes over. A change-based readout lets the snake turn both ways; it does not yet seek food. See [notes/2026-12-09-steering-diagnosis.md](notes/2026-12-09-steering-diagnosis.md).
    - *Gate: activity stays stable and reaches the steering neurons. Stable: yes. Reaches: yes, briefly, and only the change in activity is usable.*
3. **Dropped: evolution strategies on Snake.** After the pivot to Doom, evolution is built directly on health gathering (milestone 5). The environment trait is done, and Snake stays as a regression check.
4. **Done: Doom bridge.** `doom` crate, ViZDoom worker, one process per game, health gathering running end to end through `flyplay play --config configs/doom.toml`. Random moves pick up 1.09 ± 0.39 medkits per episode over 32 episodes; the untrained fly 0.47 ± 0.20, always walking straight.
5. **Weeks 5–7: Stage A on health gathering.** Evolution strategies, plasticity off.
    - *Gate: picks up more medkits than random actions.* Already met before training: with the change-based readout the untrained real connectome picks up 6.05 ± 0.78 medkits per episode against 0.98 for random moves and 3.09 on average for 10 control graphs, and it does so by steering from vision (mirrored images drop it to 1.73). Stage A should beat 6.05. See [notes/2026-12-10-doom-baselines.md](notes/2026-12-10-doom-baselines.md).
6. **Weeks 8–9: Stage B dopamine learning.** Three-factor rule on Kenyon cell → MBON synapses; frozen vs learning.
7. **Weeks 10–12: Controls and lesions on Doom.** Random, shuffled, MLP, mushroom body and central complex removed; 5 seeds; held-out scenario.
    - *Gate: every control has run.*
8. **Weeks 13+: Defend the center, replay video, write-up.**

## Risks specific to Doom

| Risk | Early sign | Fallback |
| --- | --- | --- |
| Too slow to evolve | A generation takes much longer than a few minutes | Smaller population, shorter episodes, more cores, or a cloud machine for big runs |
| Image too busy for the eyes | Photoreceptor activity barely changes when a medkit comes into view | Raise contrast, shrink further, or use ViZDoom's object labels to brighten medkits |
| Sparse reward | Fly never finds a medkit early on | Start with more medkits, then reduce |
| Python overhead | Profiling shows most time in the driver | Batch more frames per call into Rust, or bind ViZDoom's C++ from Rust |

## Attribution

Credit ViZDoom and Freedoom alongside FlyWire (Dorkenwald et al., Nature, 2024) and SuperFly64 (Sanchez Perez and Franco).
