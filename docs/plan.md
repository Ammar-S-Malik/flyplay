# FlyPlay: the fly plays Super Mario Kart

**This is FlyPlay's only plan.** It replaces the earlier design, Doom, body and Doom-level plans (they are in git history before 2026-12-10). Everything already built feeds into it; what is parked is listed under [Parked work](#parked-work).

The FlyWire fruit-fly connectome (139,255 neurons, 3.7 million connections) drives a kart in Super Mario Kart (SNES). Its eyes see the race screen, its steering descending neurons (DNa01, DNa02) turn the kart, and the kart accelerates on its own. Once steering is trained, its stop neurons get the brake. Every claim is tested against control graphs of the same size, a mirror test and lesions, as the Doom phase was.

## Why Super Mario Kart

- **It was the original idea.** FlyPlay started from SuperFly64, a fly mushroom body playing Mario. A kart race is the game people expect a "fly plays Mario" project to play.
- **It trains in hours, not days.** The days in the Doom-level plan came from FlyGym's body physics (16 flies at 0.74× real time). An emulator runs far faster than real time, so the brain sets the pace again, as in Doom on pixels, where Stage A took 65 minutes.
- **It is a steering task.** Staying on a road while it curves is close to what flies already do with DNa01/02, and the change-based readout that worked on Doom carries over unchanged.
- **Real tracks give a fair held-out test.** Train on some of the game's courses, score on courses the fly never saw.

## Claims

1. **Wiring matters.** The real connectome drives better than degree-matched random graphs and cell-type-shuffled graphs run through the same pipeline, untrained and with the same training budget.
2. **It steers from what it sees.** Flipping the screen left to right breaks the real fly's driving and not the controls'.
3. **Regions do their known jobs.** Removing the central complex hurts steering; removing the mushroom body stops learning from reward (Stage B).
4. **It generalises.** A fly trained on some courses drives courses it never trained on.
5. **It brakes for what it sees.** Given a brake, the trained fly brakes before sharp corners rather than at random, does better than a kart that always accelerates, and stops braking when its stop neurons are removed.

A negative result on any claim is still a result and is written up the same way.

## What carries over

| Part | State | Role here |
| --- | --- | --- |
| `connectome` | Built | Unchanged: FlyWire 783, binary CSR, degree-matched random and type-shuffle controls |
| `brain` | Built | Unchanged: batched leaky rate model, shared weights across the batch, lesions, rate floor |
| `brain` readout | Built | Change-based, proportional steering from DNa01/02 (as in Doom Stage A) |
| `vision` v1 | Built | Unchanged: the race view, grey, squashed to 32 × 32, each half driving that eye's R7, R8 and R1-6 |
| `train` | Built | `Env` trait, rollouts, random baseline, ridge decoder, evolution strategies over per-cell-type gains |
| `doom` bridge | Built | The template for `crates/retro`: one Python worker per game, small binary messages over pipes |
| `cli` | Built | `play`, `probe`, `diagnose`, `decode`, `evolve`, `watch` run any `Env`; they gain a `[retro]` config section |
| `snake` | Built | Regression check: its output must not change |

### Results so far, and what they teach

| Result | Lesson for Mario Kart |
| --- | --- |
| Snake: activity stable, food side reaches DNa01/02 only briefly ([notes](notes/2026-12-09-steering-diagnosis.md)) | Read the **change** in left − right, not its level |
| Doom, untrained: 6.05 medkits against 3.09 for 10 control graphs and 0.98 for random moves; mirrored, the real fly drops to 1.73 and the controls don't move ([baselines](notes/2026-12-10-doom-baselines.md)) | The full table format to copy: 10 controls, mirror rows, fixed seeds |
| Doom, Stage A: 20.8 medkits on 128 fresh episodes in 65 minutes of evolution ([demo](demo.md)) | The training budget to aim for, and the `evolve` command to reuse |
| Doom speed: the brain, not the game, was the bottleneck; one game per process; denormal floats slowed the brain ([notes](notes/2026-12-09-doom-speed.md)) | Same worker layout; measure the emulator before assuming anything |
| Doom vision: squash, don't crop, the whole frame ([notes](notes/2026-12-09-doom-vision.md)) | Crop only the race view off Mario Kart's split screen, then squash |
| Body T1: untrained, the compound eye's signal was about the size of the brain's noise; tasks with fixed targets rewarded circling ([notes](notes/2026-12-10-body-t1.md)) | Score only new progress along the course, and run always-left, always-right and straight rows |
| Engineered inputs: gain 4 spreads activity everywhere, gain 1.5 stays specific ([notes](notes/2026-12-10-level-inputs.md)) | Sweep gain again on Mario Kart frames; keep the engineered-input route as a labelled fallback |

## The game

### Emulator: stable-retro

[stable-retro](https://github.com/Farama-Foundation/stable-retro) (MIT) wraps libretro emulator cores, including snes9x for the SNES, as Python environments that run headless and as fast as the CPU allows. It reads the game's RAM, so position, lap and surface can be scored without reading the screen.

- **Super Mario Kart is not one of its built-in games** (checked in stable-retro 1.0.2: Super Mario World and others are, Super Mario Kart is not). FlyPlay writes its own integration in `python/smk/integration/SuperMarioKart-Snes/`:
    - `data.json`: RAM addresses for lap, checkpoint, kart position, speed, surface type and the wrong-way flag. Find them with the integration tool and published RAM maps, and check each one against a recorded run before trusting it.
    - `scenario.json`: done conditions and reward, mostly overridden by the worker.
    - Save states, one per course: Time Trial, 50cc, with the countdown finished, so episodes start driving.
- **The ROM is yours, not the repo's.** Dump it from your own cartridge and import it with `python -m stable_retro.import <folder>`; stable-retro checks its hash against the integration's `rom.sha`. The ROM and save states made from it never go in git.

### Mode and courses

- **Time Trial first.** One kart, no CPU opponents and no items, so every episode is deterministic from its save state, and the score is driving alone.
- **Courses:** the Mario Circuit courses suit a first try (wide road, clear edges). Train on two or three courses from the early cups; hold out at least one course from a later cup, never used for training or tuning. Write the split into the config.
- **Grand Prix later.** CPU opponents and items come after Stage A works, for the film (milestone 7).

### Observation

The 1-player screen is split: the race view on top, the course map below. The worker crops the race view, converts to grey (BT.709 luminance) and squashes it to 32 × 32, as Doom's worker does. The map half is dropped: it is an overhead view no fly would have. `mirror = true` flips the image left to right.

### Actions

- **Accelerate is always held.** Through Stage A the fly only steers, as it only steered in Doom.
- **Steering:** DNa01/02 left − right through the change-based readout. SNES steering is digital, so a proportional turn is held for part of each decision: with a frame skip of 4, a turn of strength 0.5 holds left or right for 2 of the 4 frames.
- **Brake (milestone 5):** a second readout from the fly's stop and backward-walking descending neurons: MDN (already used for backing in the parked Doom-level work) and the Brake stop neurons (Sapkal et al., 2024; check their FlyWire IDs before relying on them). Its change-based signal, through the same pulse width, holds brake (Y) for part of each decision. Accelerate stays held, and brake overrides it, so a silent readout drives exactly as Stage A does.
- **Full throttle (optional, after the brake works):** the forward-walking descending neurons oDN1 and DNp09 (Bidaye et al., 2020) against the stop group, as a duty cycle on accelerate. Only if brake-only control works and leaves speed on the table.
- **Later:** a hop or drift button from a third readout group, if Stage A plateaus on tight corners.

### Score

- **Progress:** checkpoints passed, read from RAM, counted only for new progress along the lap, as the kart race goes. Reported as "food" so `play`, `evolve` and the controls work unchanged. Laps and lap time are reported beside it.
- **Episode:** a fixed length of game time (about 60 s, at frame skip 4), ending early if the kart makes no new progress for about 5 s (stuck, turned around, or fallen off).
- **Counted against the fly:** time off road (from the surface RAM byte), wrong-way time, falls and Lakitu rescues. These feed PPL1 in Stage B.

## Pipeline

```
Super Mario Kart ROM (yours) ──► stable-retro + snes9x ──► python/smk/worker.py
                                                             │  32 × 32 race view, progress, flags
                                                             ▼
                          crates/retro (RetroEnv: Env) ◄──► brain + readout (DNa01/02)
                                                             │  turn per decision
                                                             ▼
                                         train: play, evolve (Stage A), Stage B learning
```

- `crates/retro`: `RetroEnv`, copied from `DoomEnv`. One worker process per game; a step writes to every worker before reading any reply.
- `python/smk/worker.py`: loads the integration and a course's save state, steps with frame skip, crops and squashes the frame, and replies with reward, flags and image.
- `configs/smk.toml` (untrained play) and `configs/stage-a-smk.toml` (evolution), with a `[retro]` section: game, courses, held-out courses, frame skip, mirror, crop.
- `flyplay watch` records game 0 to video with the fly's eye and steering beside it, as it does for Doom.

## Experiments

Every row: fixed episode seeds and start states, the same for every condition; 128 episodes; 95% intervals.

| Condition | What changes | Tests claim |
| --- | --- | --- |
| Random moves; always straight; always left; always right | No brain | Floor; catches scoring that rewards circling |
| Real connectome, untrained | Nothing | Baseline for all others |
| 5 degree-matched random + 5 type-shuffled graphs | Wiring | 1 |
| Mirrored screen, real and controls | Image flipped | 2 |
| Central complex removed | CX neurons silenced | 3 |
| Stage A, real and 2+ controls with the same budget | Evolved gains | 1 |
| Stage B, frozen vs learning, mushroom body removed | Dopamine learning | 3 |
| Held-out course | Never trained on | 4 |
| Brake: always accelerate; random brake; brake by a hand-coded corner rule | No brain on the brake | Floors and a ceiling for 5 |
| Brake: real and 2+ controls, same budget | Brake readout on, steering gains from Stage A | 5 |
| Brake: stop neurons removed | MDN and Brake neurons silenced | 5 |

The mirror row says nothing about braking, since flipping the screen shouldn't change speed. Claim 5 rests instead on when the fly brakes: brake against the sharpness of the curve ahead (from the kart's position on the course in RAM, used for analysis only).

**Inside the brain:** log which neurons fire before left and right turns, and whether central-complex activity tracks the curve ahead, so the write-up shows what the fly does, not only its score.

## Learning

1. **Stage A: evolution strategies**, as in Doom: per-cell-type log-gains (8,779 numbers), plasticity off, fitness = checkpoints per episode. Every member drives the same episodes each generation. Validate on fixed seeds every 5 generations.
2. **Stage A with brake (milestone 5):** the same evolution, starting from the Stage A gains, with the brake readout on and the same fitness. Braking only costs time, so evolution keeps it only where it saves more on the corners than it loses.
3. **Stage B: dopamine learning** on Kenyon cell → MBON synapses, with SuperFly64's three-factor rule reimplemented (not copied: see Related work). New progress fires PAM (reward); off road, wrong way and falls fire PPL1 (punishment).
4. **Stage A′ (optional):** evolve for how much the fly improves during Stage B rather than how well it starts.

Every condition gets the same budget: generations, population, episodes and seeds.

## Speed budget

To measure in milestone 1, before promising anything. What is known:

- 16 brains on the real connectome take about 50 ms per decision at 10 simulation steps, about 300–430 decisions per second in all.
- A Doom Stage A generation (32 brains × 2 episodes × 200 decisions) took about a minute.
- **Target:** snes9x headless at frame skip 4 should give well over 100 decisions per second per process, so 16 workers keep the brain fed. Then a Stage A run of 60 generations is 1–2 hours, the same as Doom.
- If the emulator is slower than that: fewer workers per brain batch, a shorter episode in training (full length only for scoring), 5 simulation steps per decision, or a cloud machine.

## Milestones

Don't start a step until the gate before it passes.

1. **Emulator and integration.** Install stable-retro, import the ROM, write the integration (RAM variables, one save state per course), time it.
    - *Gate: decisions per second for 1, 8 and 16 workers; a scripted run's lap and checkpoint readings match what the screen shows.*
2. **Bridge.** `crates/retro`, `python/smk/worker.py`, `configs/smk.toml`; random, straight, always-left and always-right rows.
    - *Gate: `flyplay play --config configs/smk.toml --random` runs end to end; Snake's output is unchanged.*
3. **Untrained fly against controls.** Gain sweep on Mario Kart frames (1.5 to 4), then the real graph, 10 controls, mirror rows.
    - *Gate: the real graph beats random moves, and mirroring hurts it but not the controls.*
    - If the untrained signal is too weak: the engineered-input route from the Doom-level work (the road edge ahead drives LC10a/LC10d on its side), labelled as engineered in every result.
4. **Stage A.** `flyplay evolve --config configs/stage-a-smk.toml`, real graph and 2 controls, same budget.
    - *Gate: the trained fly beats the untrained one on fresh episodes and on the held-out course.*
5. **Brake.** Add the brake readout to the Stage A fly and evolve again from its gains, real graph and 2 controls, same budget. Test where braking pays: at 50cc nearly every corner on the Mario Circuit courses can be taken flat out, so add 100cc save states and at least one tight course. First check that the hand-coded corner rule beats always-accelerate there; if it doesn't, braking can't help on that course, so pick another.
    - *Gate: the braking fly beats always-accelerate and random brake on fresh episodes, brakes more before sharp curves than on straights, and loses that when its stop neurons are removed.*
6. **Stage B.** Dopamine learning; frozen vs learning; mushroom body removed.
    - *Gate: with learning on, the fly improves within a session; frozen and MB-removed brains don't.*
7. **Grand Prix and film.** CPU opponents, items as a later option; drift from a second readout if needed; video of the real wiring and a control from the same start states.
    - *Gate: a scored table for every condition and one video per condition.*
8. **Lesions and write-up.** Central complex, mushroom body and stop neurons removed; 5 seeds per condition; the held-out course table.

## Risks

| Risk | Early sign | Fallback |
| --- | --- | --- |
| No integration exists for Super Mario Kart | — (known) | Write it (milestone 1); find RAM addresses with stable-retro's tool and published maps, verify each on a recorded run |
| Emulator too slow | Under about 100 decisions per second per worker | Shorter training episodes, fewer steps per decision, a cloud machine |
| The race view is too busy at 32 × 32 | Photoreceptor activity barely changes on curves; `decode` can't read the road's direction from the frames | Raise contrast, crop tighter to the road ahead, or a larger image; then the engineered-input route |
| Scoring rewards circling or reversing | Always-left or always-right rows score above random | Progress counts only for new checkpoints along the lap; stuck timeout |
| Digital steering too coarse | The fly zigzags on straights | Pulse-width steering (above); a dead zone in the readout |
| Random graphs do as well as the real one | Claim 1 fails | Report it; check region-level structure with the lesions |
| Fixed save states let the fly memorise one run | Scores high on its training course only | Several start states per course; random start jitter (a few frames of random steering); the held-out course |
| Braking never pays | Evolution drives the brake readout silent; always-accelerate matches the braking fly | Faster class, tighter courses, heavier cost for walls and off road; if the corner rule can't beat always-accelerate either, report that braking doesn't matter there |
| Brake noise makes the kart slow | Untrained or early brake rows trip the stuck timeout | A dead zone on the brake readout; start evolution from the Stage A gains, not from scratch |
| ROM and licensing | — | The ROM is user-supplied and never committed; see Attribution |

## Parked work

Kept in the repo, built and tested, but off this plan's path:

- **The fly body** (`crates/body`, `python/body/`, `configs/body.toml`): NeuroMechFly v2 through FlyGym, compound eyes mapped onto FlyWire's R7/R8 columns, continuous left and right drive. Results: [body speed](notes/2026-12-10-body-speed.md), [eye](notes/2026-12-10-body-eye.md), [T1](notes/2026-12-10-body-t1.md). Parked because physics made training take days.
- **The Doom level** (`crates/wad`, `crates/arena`, `configs/level.toml`): Freedoom maps as MuJoCo rooms, respawning medkits, engineered LC10 target input, MDN backing. Results: [room](notes/2026-12-10-level-room.md), [inputs](notes/2026-12-10-level-inputs.md).
- **Doom on pixels** (`crates/doom`, `python/doom/`): finished; Stage A reached 20.8 medkits per episode ([demo](demo.md)). Kept as a result and a regression check for the bridge.
- **Stretch:** the male CNS connectome with its nerve cord, and the fly body driving through a level, if the Mario Kart work leaves time.

## Honesty notes for the write-up

- The emulator holds accelerate. Through Stage A the brain only steers; from milestone 5 it also decides when to brake, overriding accelerate. Say which applies to each result.
- What the fly sees is a 32 × 32 grey squash of the race view, fed to photoreceptors by image half, not a model of a fly's optics.
- Progress, off-road and wrong-way signals come from the game's RAM. They score the fly and, in Stage B, drive dopamine neurons; they are never input to its eyes, steering or brake, unless the engineered-input fallback is used, and then it is labelled.
- Every result comes with its controls, mirror row and lesion rows, not only the best run.

## Related work

- [SuperFly64](https://github.com/Hectorfranco123/SuperFly64) (Sanchez Perez and Franco, 2026): FlyWire's mushroom body learns Peach's Secret Slide in Super Mario 64 by dopamine reward and punishment. FlyPlay takes its three-factor rule as an idea (eligibility trace on Kenyon cells × MBON activity × dopamine burst; updates relative to each synapse's original strength, drifting back slowly). Its code is GPL-3.0 and FlyPlay is MIT or Apache-2.0, so the rule is reimplemented, not copied; its README asks for on-screen and spoken credit in any video using its code. It is told the angle to the next coin by hand-made direction cells and has no control graphs; FlyPlay's direction comes from the eyes through the connectome, and every claim has controls.
- MariFlow (SethBling, 2017): a recurrent network trained on human play drives Super Mario Kart. A useful point of comparison for what the screen alone supports.
- [Cortical Labs CL1](https://corticallabs.com): human neurons on a chip playing Pong and Doom.
- [FlyWire whole-brain connectome](https://pmc.ncbi.nlm.nih.gov/articles/PMC11446842); [Shiu et al., whole-brain fly model](https://vcresearch.berkeley.edu/news/researchers-simulate-fly-brain-laptop-human-brain-next); [flyvis](https://github.com/TuragaLab/flyvis); [FlyGM (arXiv 2602.17997)](https://arxiv.org/abs/2602.17997); [NeuroMechFly v2](https://pubmed.ncbi.nlm.nih.gov/39533006/).

## Attribution

- Super Mario Kart is Nintendo's. FlyPlay ships no ROM, no save states made from it and no game graphics; videos show gameplay of a cartridge the user owns.
- stable-retro is MIT-licensed. The snes9x core it bundles has its own non-commercial licence: fine for research, check it before any commercial use.
- Cite FlyWire (Dorkenwald et al., *Nature*, 2024) and follow its terms; credit SuperFly64 as the inspiration and for the learning rule's design; credit ViZDoom and Freedoom for the Doom results, and NeuroMechFly v2 and FlyGym for the parked body work. See [data.md](data.md).
