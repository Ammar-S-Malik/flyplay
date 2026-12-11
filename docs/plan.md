# FlyPlay: the fly races SuperTuxKart

**This is FlyPlay's only plan.** It replaces the earlier design, Doom, body and Doom-level plans (they are in git history before 2026-12-10), and the Super Mario Kart version of this plan, dropped the same day because Super Mario Kart needs a dump of your own cartridge (see [Parked work](#parked-work)). Everything already built feeds into it.

The FlyWire fruit-fly connectome (139,255 neurons, 3.7 million connections) drives a kart in SuperTuxKart, a free and open-source 3D kart racer. Its eyes see the race, its steering descending neurons (DNa01, DNa02) turn the kart, and the kart accelerates on its own. Once steering is trained, its stop neurons get the brake. Every claim is tested against control graphs of the same size, a mirror test and lesions, as the Doom phase was.

## Why SuperTuxKart

- **It is a real kart racer, free to use.** 21 race tracks, CPU opponents and items, all GPL and free assets. Nothing to buy or dump, and videos can be shared.
- **It trains in hours, not days.** Measured: one race process gives about 970 decisions per second; 16 give about 2,000 in all (see [Speed budget](#speed-budget)). The brain sets the pace again, as in Doom on pixels, where Stage A took 65 minutes.
- **The game reports its own state.** Distance along the track, lap, speed, whether the kart is on the road, and the track's centre line come straight from the engine, so there are no RAM addresses to hunt for.
- **It is a steering task.** Staying on a road while it curves is close to what flies already do with DNa01/02, and the change-based readout that worked on Doom carries over. Steering is analogue (−1 to 1), so the readout drives it directly.
- **Real tracks give a fair held-out test.** Train on some tracks, score on tracks the fly never saw.

## Claims

1. **Wiring matters.** The real connectome drives better than degree-matched random graphs and cell-type-shuffled graphs run through the same pipeline, untrained and with the same training budget.
2. **It steers from what it sees.** Flipping the image left to right breaks the real fly's driving and not the controls'.
3. **Regions do their known jobs.** Removing the central complex hurts steering; removing the mushroom body stops learning from reward (Stage B).
4. **It generalises.** A fly trained on some tracks drives tracks it never trained on.
5. **It brakes for what it sees.** Given a brake, the trained fly brakes before sharp corners rather than at random, does better than a kart that always accelerates, and stops braking when its stop neurons are removed.

A negative result on any claim is still a result and is written up the same way.

## What carries over

| Part | State | Role here |
| --- | --- | --- |
| `connectome` | Built | Unchanged: FlyWire 783, binary CSR, degree-matched random and type-shuffle controls |
| `brain` | Built | Unchanged: batched leaky rate model, shared weights across the batch, lesions, rate floor |
| `brain` readout | Built | Change-based, proportional steering from DNa01/02 (as in Doom Stage A) |
| `vision` v1 | Built | Unchanged: the kart's view, grey, squashed to 32 × 32, each half driving that eye's R7, R8 and R1-6 |
| `train` | Built | `Env` trait, rollouts, random baseline, ridge decoder, evolution strategies over per-cell-type gains |
| `doom` bridge | Built | The template for `crates/stk`: one Python worker per game, small binary messages over pipes |
| `cli` | Built | `play`, `probe`, `diagnose`, `decode`, `evolve`, `watch` run any `Env`; they gain an `[stk]` config section |
| `snake` | Built | Regression check: its output must not change |

### Results so far, and what they teach

| Result | Lesson for SuperTuxKart |
| --- | --- |
| Snake: activity stable, food side reaches DNa01/02 only briefly ([notes](notes/2026-12-09-steering-diagnosis.md)) | Read the **change** in left − right, not its level |
| Doom, untrained: 6.05 medkits against 3.09 for 10 control graphs and 0.98 for random moves; mirrored, the real fly drops to 1.73 and the controls don't move ([baselines](notes/2026-12-10-doom-baselines.md)) | The full table format to copy: 10 controls, mirror rows, fixed seeds |
| Doom, Stage A: 20.8 medkits on 128 fresh episodes in 65 minutes of evolution ([demo](demo.md)) | The training budget to aim for, and the `evolve` command to reuse |
| Doom speed: the brain, not the game, was the bottleneck; one game per process; denormal floats slowed the brain ([notes](notes/2026-12-09-doom-speed.md)) | Same worker layout; SuperTuxKart is measured below and is far from the bottleneck |
| Doom vision: squash, don't crop, the whole frame ([notes](notes/2026-12-09-doom-vision.md)) | Render the kart's view with no HUD and squash all of it |
| Body T1: untrained, the compound eye's signal was about the size of the brain's noise; tasks with fixed targets rewarded circling ([notes](notes/2026-12-10-body-t1.md)) | Score only new progress along the track, and run always-left, always-right and straight rows |
| Engineered inputs: gain 4 spreads activity everywhere, gain 1.5 stays specific ([notes](notes/2026-12-10-level-inputs.md)) | Sweep gain again on SuperTuxKart frames; keep the engineered-input route as a labelled fallback |

## The game

### SuperTuxKart through pystk2

[PySuperTuxKart2](https://github.com/bpiwowar/pystk2) (`pystk2`, 0.7.4) is SuperTuxKart 1.5 as a Python module: start a race, step it by a fixed amount of game time with an action, read each kart's rendered view and the world state. Races are reproducible from their seed, and several run in parallel across processes.

- **Installed** with uv in `python/` (`PySuperTuxKart2==0.7.4`). The first `pystk2.init` downloads SuperTuxKart 1.5's game data (726 MB) into the user cache.
- **Windows needs a DLL pack.** The Windows wheel is linked against SuperTuxKart's own libraries (SDL2, zlib, libpng, libjpeg, freetype, harfbuzz, curl, mbedcrypto, astcenc, shaderc) but doesn't ship them. `dependencies-win-x86_64.zip` from [supertuxkart/dependencies](https://github.com/supertuxkart/dependencies/releases/tag/1.5), unpacked into `data/stk/dlls/` (gitignored), fixes it; `python/stk/game.py` adds that folder to the DLL path before importing.
- **One race per process**, as in Doom: `init` may only be called once per process.

### Mode and tracks

- **Solo races first.** One kart, no CPU opponents, so every episode is reproducible from its seed and the score is driving alone. Item boxes stay on the track; the fly never fires, so they only change its kart's look.
- **The start countdown** takes about 5 s of game time (about 50 decisions at 0.1 s), with the kart unable to move. The worker steps through it before an episode begins.
- **Tracks:** 21 race tracks. Train on three with wide roads and clear edges (candidates: `lighthouse`, `zengarden`, `hacienda`); hold out at least two (candidates: `cornfield_crossing`, `snowmountain`), never used for training or tuning. Pick after the untrained rows, and write the split into the config before Stage A.
- **Start variety:** the race seed, plus a few decisions of random steering after the countdown, so the fly can't memorise one run.
- **Grand Prix later.** CPU opponents (`num_kart`, `difficulty`) and items come after Stage A works, for the film (milestone 7).

### Observation

The kart's chase-camera view, rendered off screen at 128 × 96 with the HUD overlay off (`RaceConfig.overlay = False`: no minimap, portrait or speedometer). The worker converts it to grey (BT.709 luminance) and squashes all of it to 32 × 32, as Doom's worker does. `mirror = true` flips the image left to right.

### Actions

- **Accelerate is always held** (`acceleration = 1`). Through Stage A the fly only steers, as it only steered in Doom.
- **Steering:** DNa01/02 left − right through the change-based readout, straight into `steer` (−1 to 1). No pulse width needed: SuperTuxKart's steering is analogue.
- **Brake (milestone 5):** a second readout from the fly's stop and backward-walking descending neurons: MDN (already used for backing in the parked Doom-level work) and the Brake stop neurons (Sapkal et al., 2024; check their FlyWire IDs before relying on them). `brake` is on or off, so it is held for the decision when the readout's change passes a threshold, or for part of it by stepping the decision in halves. Accelerate stays held and brake overrides it, so a silent readout drives exactly as Stage A does. In SuperTuxKart, brake with no acceleration becomes reverse gear: the worker only brakes above a small speed (about 1 m/s), and coasts below it.
- **Full throttle (optional, after the brake works):** the forward-walking descending neurons oDN1 and DNp09 (Bidaye et al., 2020) against the stop group, into the analogue `acceleration` (0 to 1). Only if brake-only control works and leaves speed on the table.
- **Later:** drift from a third readout group, if Stage A plateaus on tight corners.

### Score

- **Progress:** metres along the track (the kart's `overall_distance`), counted only when it passes the best so far, so circling or reversing earns nothing. Reported as "food" so `play`, `evolve` and the controls work unchanged. Laps and lap time are reported beside it.
- **Episode:** a fixed length of game time (about 60 s, 600 decisions at 0.1 s), ending early if the kart makes no new progress for about 5 s. Driving straight with full throttle on `lighthouse` leaves the road at the first curve (about 85 m) and sticks there at under 2 m/s, so the timeout matters.
- **Counted against the fly:** time off road (`is_on_road`), wrong-way time (velocity against the track's centre line), and rescues. These feed PPL1 in Stage B.

## Pipeline

```
SuperTuxKart 1.5 (pystk2) ──────────────────────────────► python/stk/worker.py
                                                             │  32 × 32 kart view, progress, flags
                                                             ▼
                            crates/stk (StkEnv: Env) ◄──► brain + readout (DNa01/02)
                                                             │  steer per decision
                                                             ▼
                                         train: play, evolve (Stage A), Stage B learning
```

- `crates/stk`: `StkEnv`, copied from `DoomEnv`. One worker process per game; a step writes to every worker before reading any reply.
- `python/stk/worker.py`: starts a race on the given track and seed, steps through the countdown, steps with the action, squashes the view, and replies with reward, flags and image.
- `configs/stk.toml` (untrained play) and `configs/stage-a-stk.toml` (evolution), with an `[stk]` section: training tracks, held-out tracks, step size, render size, mirror.
- `flyplay watch` records game 0 with the fly's eye and steering beside it, as it does for Doom, and the video is rendered sharp by replay (below).

### Demo video: replay at high detail

The fly drives at low detail (128 × 96), which looks poor on screen. Rendering its own game at high detail would change what it sees, so the film comes from a replay instead:

- **Record:** for every filmed episode, the worker saves the track, the seed and each decision's action (a few KB), plus the fly's 32 × 32 eye images and its readouts.
- **Replay:** `python/stk/replay.py` starts the same race in its own process at 1920 × 1080 with `GraphicsConfig.hd()` and feeds it the same actions, writing one frame per decision (10 per second). ffmpeg's motion interpolation smooths that to 30 frames per second for display, and the video says the frames between decisions are interpolated.
- **Checked 2026-12-10:** 600 decisions of wandering steering on `lighthouse`, run at low detail and replayed at 1280 × 720 high detail: the kart's position matched at every step (largest difference 0.0 m, final distance 167.66 m in both). So physics doesn't depend on the graphics setting. Splitting decisions into smaller steps is **not** exact: thirds matched on `lighthouse` but drifted 57 m on `hacienda`, so the replay steps whole decisions only. It compares positions at every decision and stops if they drift by more than 5 cm.
- **On screen:** the sharp replay, with the fly's actual eye image and its steering (and later brake) readouts in a corner, so the film shows exactly the run that was scored and what the fly saw.

## Experiments

Every row: fixed episode seeds and tracks, the same for every condition; 128 episodes; 95% intervals.

| Condition | What changes | Tests claim |
| --- | --- | --- |
| Random moves; always straight; always left; always right | No brain | Floor; catches scoring that rewards circling |
| Real connectome, untrained | Nothing | Baseline for all others |
| 5 degree-matched random + 5 type-shuffled graphs | Wiring | 1 |
| Mirrored image, real and controls | Image flipped | 2 |
| Central complex removed | CX neurons silenced | 3 |
| Stage A, real and 2+ controls with the same budget | Evolved gains | 1 |
| Stage B, frozen vs learning, mushroom body removed | Dopamine learning | 3 |
| Held-out tracks | Never trained on | 4 |
| Brake: always accelerate; random brake; brake by a hand-coded corner rule | No brain on the brake | Floors and a ceiling for 5 |
| Brake: real and 2+ controls, same budget | Brake readout on, steering gains from Stage A | 5 |
| Brake: stop neurons removed | MDN and Brake neurons silenced | 5 |

The mirror row says nothing about braking, since flipping the image shouldn't change speed. Claim 5 rests instead on when the fly brakes: brake against the sharpness of the curve ahead (from the track's centre line and the kart's position, used for analysis only).

**Inside the brain:** log which neurons fire before left and right turns, and whether central-complex activity tracks the curve ahead, so the write-up shows what the fly does, not only its score.

## Learning

1. **Stage A: evolution strategies**, as in Doom: per-cell-type log-gains (8,779 numbers), plasticity off, fitness = new progress per episode. Every member drives the same episodes each generation. Validate on fixed seeds every 5 generations.
2. **Stage A with brake (milestone 5):** the same evolution, starting from the Stage A gains, with the brake readout on and the same fitness. Braking only costs time, so evolution keeps it only where it saves more on the corners than it loses.
3. **Stage B: dopamine learning** on Kenyon cell → MBON synapses, with SuperFly64's three-factor rule reimplemented (not copied: see Related work). New progress fires PAM (reward); off road, wrong way and rescues fire PPL1 (punishment).
4. **Stage A′ (optional):** evolve for how much the fly improves during Stage B rather than how well it starts.

Every condition gets the same budget: generations, population, episodes and seeds.

## Speed budget

Measured 2026-12-10 on the 16-thread desktop with an RTX 5060 (`uv run python stk/speed_check.py`): `lighthouse`, 0.1 s of game time per decision, 128 × 96 render squashed to 32 × 32, random steering.

| Processes | Decisions per second each | In all | Game seconds per second |
| --- | --- | --- | --- |
| 1 | 968 | 968 | 97 |
| 8 | 237 (slowest 218) | 1,747 | 175 |
| 16 | 194 (slowest 126) | 2,019 | 202 |

- 16 brains on the real connectome take about 50 ms per decision at 10 simulation steps, about 300–430 decisions per second in all. The game gives about five times that, so the brain sets the pace, as in Doom.
- A Doom Stage A generation (32 brains × 2 episodes × 200 decisions) took about a minute. A SuperTuxKart generation with 600-decision episodes is three times as many decisions: about 3 minutes, so 60 generations is about 3 hours. Shorter training episodes (300 decisions, full length only for scoring) bring it back to 1–2 hours.
- Fewer simulation steps per decision (5) or a cloud machine remain the fallbacks.

## Milestones

Don't start a step until the gate before it passes.

1. **Game and timing.** pystk2 installed with its DLL pack and game data, a headless race, the speed check.
    - *Gate: decisions per second for 1, 8 and 16 workers (done, above); progress, laps and on-road readings agree with what the rendered view shows on a recorded AI lap (checked by eye on `lighthouse`: an 880 m lap, distance rising at the kart's speed; repeat on the chosen training tracks).*
2. **Bridge.** `crates/stk`, `python/stk/worker.py`, `configs/stk.toml`; random, straight, always-left and always-right rows.
    - *Gate: `flyplay play --config configs/stk.toml --random` runs end to end; Snake's output is unchanged.* Passed 2026-12-10, with `--turn straight|left|right` for the fixed rows ([notes](notes/2026-12-10-stk-bridge.md)).
3. **Untrained fly against controls.** Gain sweep on SuperTuxKart frames (1.5 to 4), then the real graph, 10 controls, mirror rows.
    - *Gate: the real graph beats random moves, and mirroring hurts it but not the controls.*
    - Mostly passed 2026-12-10 ([notes](notes/2026-12-10-stk-baselines.md)): 128 m against 76 m for random moves, 2nd of 11 graphs (controls 61 m, p ≈ 0.04), 29% worse mirrored. But one degree-matched random graph scores higher and is also hurt by mirroring, so Stage A uses it as a control; and at gain 2 the real graph is only 5th of 11, so its untrained lead depends on the gain.
    - If the untrained signal is too weak: the engineered-input route from the Doom-level work (the road edge ahead drives LC10a/LC10d on its side), labelled as engineered in every result.
4. **Stage A.** `flyplay evolve --config configs/stage-a-stk.toml`, real graph and 2 controls, same budget.
    - *Gate: the trained fly beats the untrained one on fresh episodes and on the held-out tracks.*
    - Not passed, first round 2026-12-11 ([notes](notes/2026-12-11-stk-stage-a.md)): on fresh races the trained real fly didn't improve (129 → 124 m) while the random-graph control did (127 → 197 m); on held-out tracks the real fly improved (75 → 112 m) and the control fell (105 → 84 m), but random turns beat both (141 m). Next round: more races per generation, final generation evaluated, gain 2 and 4 starts, 3 runs per graph.
5. **Brake.** Add the brake readout to the Stage A fly and evolve again from its gains, real graph and 2 controls, same budget. Test where braking pays: tight tracks, or a faster kart. First check that the hand-coded corner rule beats always-accelerate there; if it doesn't, braking can't help on that track, so pick another.
    - *Gate: the braking fly beats always-accelerate and random brake on fresh episodes, brakes more before sharp curves than on straights, and loses that when its stop neurons are removed.*
6. **Stage B.** Dopamine learning; frozen vs learning; mushroom body removed.
    - *Gate: with learning on, the fly improves within a session; frozen and MB-removed brains don't.*
7. **Grand Prix and film.** CPU opponents, items as a later option; drift from a third readout if needed; video of the real wiring and a control from the same seeds, replayed at high detail.
    - *Gate: a scored table for every condition and one video per condition.*
8. **Lesions and write-up.** Central complex, mushroom body and stop neurons removed; 5 seeds per condition; the held-out track table.

## Risks

| Risk | Early sign | Fallback |
| --- | --- | --- |
| pystk2's Windows build breaks again (an update needs different DLLs) | `ImportError: DLL load failed` | Pin `PySuperTuxKart2==0.7.4` and the 1.5 DLL pack; WSL or Linux wheels carry their own libraries |
| The road is hard to see at 32 × 32 | On `lighthouse` the dirt road and the grass beside it are close in grey; photoreceptor activity barely changes on curves; `decode` can't read the road's direction | Pick training tracks with clearer edges, raise contrast, render a larger image; then the engineered-input route |
| Scoring rewards circling or reversing | Always-left or always-right rows score above random | Progress counts only past the best so far; stuck timeout |
| Steering zigzags on straights | Large alternating `steer` on straight road | A dead zone in the readout; a smoothing time constant |
| Random graphs do as well as the real one | Claim 1 fails | Report it; check region-level structure with the lesions |
| The fly memorises its training tracks | Scores high on training tracks only | More start variety; more training tracks; the held-out tracks |
| Braking never pays | Evolution drives the brake readout silent; always-accelerate matches the braking fly | Tighter tracks, a faster kart, heavier cost for leaving the road; if the corner rule can't beat always-accelerate either, report that braking doesn't matter there |
| Brake noise makes the kart slow, or reverses it | Untrained or early brake rows trip the stuck timeout | A dead zone on the brake readout; no brake below 1 m/s; start evolution from the Stage A gains |
| GPU contention with many workers | Per-process rate falls well below the table | Fewer workers per brain batch; a smaller render |

## Parked work

Kept in the repo, built and tested unless marked, but off this plan's path:

- **Super Mario Kart through libretro** (`python/smk/`): a ctypes libretro frontend for the snes9x core (`libretro.py`), a speed check and a keyboard play window for making save states. The core loads (Snes9x 1.63, `data/smk/`), but nothing has run a game: it needs a dump of your own cartridge, and a downloaded ROM is not an option. stable-retro, the usual route, has no Windows build. Resume if a dump turns up.
- **The fly body** (`crates/body`, `python/body/`, `configs/body.toml`): NeuroMechFly v2 through FlyGym, compound eyes mapped onto FlyWire's R7/R8 columns, continuous left and right drive. Results: [body speed](notes/2026-12-10-body-speed.md), [eye](notes/2026-12-10-body-eye.md), [T1](notes/2026-12-10-body-t1.md). Parked because physics made training take days.
- **The Doom level** (`crates/wad`, `crates/arena`, `configs/level.toml`): Freedoom maps as MuJoCo rooms, respawning medkits, engineered LC10 target input, MDN backing. Results: [room](notes/2026-12-10-level-room.md), [inputs](notes/2026-12-10-level-inputs.md).
- **Doom on pixels** (`crates/doom`, `python/doom/`): finished; Stage A reached 20.8 medkits per episode ([demo](demo.md)). Kept as a result and a regression check for the bridge.
- **Stretch:** the male CNS connectome with its nerve cord, and the fly body driving through a level, if the kart work leaves time.

## Honesty notes for the write-up

- The worker holds accelerate. Through Stage A the brain only steers; from milestone 5 it also decides when to brake, overriding accelerate. Say which applies to each result.
- What the fly sees is a 32 × 32 grey squash of the kart's chase-camera view, fed to photoreceptors by image half, not a model of a fly's optics. The camera sits behind the kart, so the fly sees its own kart.
- Progress, off-road and wrong-way signals come from the game engine's state. They score the fly and, in Stage B, drive dopamine neurons; they are never input to its eyes, steering or brake, unless the engineered-input fallback is used, and then it is labelled.
- Every result comes with its controls, mirror row and lesion rows, not only the best run.

## Related work

- [SuperFly64](https://github.com/Hectorfranco123/SuperFly64) (Sanchez Perez and Franco, 2026): FlyWire's mushroom body learns Peach's Secret Slide in Super Mario 64 by dopamine reward and punishment. FlyPlay takes its three-factor rule as an idea (eligibility trace on Kenyon cells × MBON activity × dopamine burst; updates relative to each synapse's original strength, drifting back slowly). Its code is GPL-3.0 and FlyPlay is MIT or Apache-2.0, so the rule is reimplemented, not copied; its README asks for on-screen and spoken credit in any video using its code. It is told the angle to the next coin by hand-made direction cells and has no control graphs; FlyPlay's direction comes from the eyes through the connectome, and every claim has controls.
- [PySTK](https://github.com/philkr/pystk) (Krähenbühl): the SuperTuxKart binding pystk2 grew from, made for teaching image-based driving agents. The usual point of comparison for what a trained network does on these tracks.
- MariFlow (SethBling, 2017): a recurrent network trained on human play drives Super Mario Kart from the screen.
- [Cortical Labs CL1](https://corticallabs.com): human neurons on a chip playing Pong and Doom.
- [FlyWire whole-brain connectome](https://pmc.ncbi.nlm.nih.gov/articles/PMC11446842); [Shiu et al., whole-brain fly model](https://vcresearch.berkeley.edu/news/researchers-simulate-fly-brain-laptop-human-brain-next); [flyvis](https://github.com/TuragaLab/flyvis); [FlyGM (arXiv 2602.17997)](https://arxiv.org/abs/2602.17997); [NeuroMechFly v2](https://pubmed.ncbi.nlm.nih.gov/39533006/).

## Attribution

- SuperTuxKart is GPL-3.0, with game data under free licences listed in its data folder; pystk2's package metadata says MIT but its README says GPL, following SuperTuxKart. FlyPlay's Rust side talks to the worker over pipes and doesn't link it. Before release, check whether `python/stk/`, which imports pystk2, should carry the GPL, and credit SuperTuxKart and its artists in every video.
- The snes9x core (parked Super Mario Kart work) has its own non-commercial licence.
- Cite FlyWire (Dorkenwald et al., *Nature*, 2024) and follow its terms; credit SuperFly64 as the inspiration and for the learning rule's design; credit ViZDoom and Freedoom for the Doom results, and NeuroMechFly v2 and FlyGym for the parked body work. See [data.md](data.md).
