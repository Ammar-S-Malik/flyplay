# FlyPlay: the fly races SuperTuxKart

**This is FlyPlay's only plan.** Version 2, 2026-12-11. It replaces version 1 (in git history), whose first round ended without a result: evolving the fly's gains with a fixed four-neuron steering readout didn't make it a better driver than a randomly wired brain. Earlier plans (Doom, the fly body, Doom levels, Super Mario Kart) are in git history before 2026-12-10; their code is listed under [Parked work](#parked-work).

The FlyWire fruit-fly connectome (139,255 neurons, 3.7 million connections) drives a kart in SuperTuxKart, a free and open-source 3D kart racer. Its eyes see the race. The connectome stays fixed, and a readout trained by imitating the game's own AI driver turns the activity of its 1,305 descending neurons into steering, accelerator and brake. Every claim is tested by running the same pipeline on control graphs, on the pixels alone, and on blinded or mirrored input.

## Why the plan changed

**Round 1 (2026-12-10/11)** used version 1's approach: untrained steering from DNa01/DNa02 by a fixed rule, then evolution over 8,779 per-cell-type gains.

- Untrained, the real fly beat random steering (129 m against 88 m) and mirroring hurt it, but one degree-matched random graph did as well, and the lead disappeared at another gain ([baselines](notes/2026-12-10-stk-baselines.md)).
- Trained, the real fly didn't improve on fresh races (129 → 124 m) while the random-graph control did (127 → 197 m) ([Stage A](notes/2026-12-11-stk-stage-a.md)).
- Half throttle helped only the trained real fly (124 → 159 m): its steering is useful but too slow for full speed.
- Removing all 5,177 Kenyon cells changed nothing (153 → 150 m): the mushroom body barely reaches steering (MBON input is about 1% of the steering neurons' inputs), so version 1's Stage B couldn't work ([Stage B notes](notes/2026-12-11-stage-b-design.md)).
- A lap is 880–1,170 m. No brain got near one.

**A survey of 11 public fly-connectome projects** ([notes](notes/2026-12-11-related-projects.md)) found that none has a bare connectome playing well. The ones that play keep the connectome fixed and train a readout over the ~1,300 descending neurons, by imitating an expert and correcting with DAgger (DOOM-x-Fly reaches Doom's first exit 57% of the time; flydrive drives 557 m per episode with 0.06 crashes; a Pong-catch readout reaches 86%). Two lessons shape this plan: a readout judged offline can drive worse in game, and a trained readout learns from almost any activity, so it says nothing about the wiring on its own. Where the wiring has been shown to matter, training reached the wiring or its dynamics (FlyGM; Cho et al.; dopamine learning in fly-hero).

## Goals

- **Demo:** the fly completes laps of SuperTuxKart tracks, including tracks it never trained on, filmed at 1080p.
- **Science:** find out, with proper controls, whether the fly's real wiring does any of the work.

The demo can succeed while the science comes out negative. Both are reported.

## Claims

1. **It drives.** The readout over the real connectome's descending neurons completes laps on its training tracks and drives held-out tracks, measured against the game's AI and simple baselines.
2. **The brain adds something.** It drives better than the same readout trained on the pixels directly, with the same data and budget.
3. **Wiring matters.** It drives better than control graphs put through the identical pipeline: degree-preserving rewiring, cell-type shuffling, reciprocity-preserving rewiring and an Erdős–Rényi graph. Judged on held-out tracks and under lesions and noise as well as on raw score, since the literature finds the wiring shows there first.
4. **It drives from what it sees.** A black screen, shuffled frames and a blind replay of a winning run fail; mirrored input steers the wrong way.
5. **Speed follows what it sees.** It slows or brakes before sharp corners, not at random, and removing its stop and backward-walking neurons (MDN, Brake) changes that.
6. **Later: it learns within a session** from dopamine, where the connectome lets dopamine reach steering.

A negative result on any claim is a result and is written up the same way.

## Approach

```
SuperTuxKart 1.5 (pystk2) ── 32×32 grey view ──► photoreceptors (and the input routes below)
                                                     │  frozen connectome, rate model
                                                     ▼
                                     1,305 descending neuron rates (+ their change)
                                                     │  trained readout (linear first)
                                                     ▼
                                      steer (−1…1), accelerate (0…1), brake (on/off)
```

- **The connectome is frozen** through claims 1–5: shared weights, one global gain, no evolution and no plasticity. flydrive found its frozen brain drove better than a fine-tuned one (557 against 495 m), and a frozen brain keeps the comparison with controls clean.
- **The readout** is linear on standardised descending-neuron features (each neuron's rate and its change over the last decision), fitted in closed form by ridge regression (steer) and logistic regression (brake). `crates/train` already has ridge. A small MLP readout comes later, only if the linear one plateaus, and is labelled.
- **The expert is a pure-pursuit driver on the track's centre line** (`python/stk/expert.py`). The game's AI can't label states the fly drives into: `Race.get_kart_action(0)` returns the AI's action only for an AI-driven kart, which takes no actions from us, and under player control it echoes our own action (checked 2026-12-11). The game's AI stays as the ceiling row. The expert gets the track's geometry, which the fly never sees: it labels actions and nothing more.
- **Training: behaviour cloning, then DAgger.** Round 0 records the brain's descending-neuron activity while the AI drives and fits the readout to the AI's actions. Each later round, the fly drives, mixed with the expert at a rate that falls from 0.7 to 0 (flydrive's cap); the states the fly visits get expert labels; the readout is refitted on everything. The round kept is the one that drives furthest **in game** on validation seeds, never the one that fits best offline (FalinX's lesson).
- **Labels on states the fly visits:** the worker computes the expert's action for every state the fly drives into (`--expert`) and can let the expert take over a share of decisions (`--mix`).
- **Input routes** (decided in milestone 5, not assumed): (a) photoreceptors only, as now; (b) photoreceptors plus lamina (L1–L3) per eye column, as flydrive does, since photoreceptor adaptation can blank out a static scene; (c) a fixed projection onto visual projection neurons (LC/LPLC types), as FalinX and fly-plays-games did after finding the photoreceptor route dead. Route (c) skips the optic lobe and is labelled engineered in every result.
- **Speed control comes free.** The AI's accelerate and brake are imitated by the same readout, so version 1's brake milestone becomes part of the readout, and claim 5 is analysis rather than extra training.

## The game

### SuperTuxKart through pystk2

[PySuperTuxKart2](https://github.com/bpiwowar/pystk2) (`pystk2`, 0.7.4) is SuperTuxKart 1.5 as a Python module: start a race, step it by a fixed amount of game time with an action, read the rendered view and the world state. Races are reproducible from their seed and run in parallel across processes.

- **Installed** with uv in `python/` (`PySuperTuxKart2==0.7.4`). The first `pystk2.init` downloads the game data (726 MB) into the user cache.
- **Windows needs a DLL pack:** `dependencies-win-x86_64.zip` from [supertuxkart/dependencies](https://github.com/supertuxkart/dependencies/releases/tag/1.5), unpacked into `data/stk/dlls/` (gitignored); `python/stk/game.py` adds it to the DLL path. Linux wheels carry their own libraries.
- **One race per process:** `init` may only be called once per process.

### Mode, tracks and observation

- **Solo races,** one kart, reproducible from the seed. The start countdown (about 5 s) is skipped by the worker; a few random steering decisions after it vary the start.
- **Tracks:** train on `lighthouse`, `zengarden` and `hacienda`; hold out `cornfield_crossing` and `snowmountain`, never used for training, tuning or picking a round. Round 1 found the held-out pair open with long straights (driving straight scores 142 m), so add a harder held-out track before claim 3 is judged, chosen before any trained run.
- **Observation:** the chase-camera view rendered at 128 × 96 with the HUD off, converted to grey and squashed to 32 × 32. `mirror` flips it; `blind` sends a black frame; `shuffle_frames` sends frames from another episode. The camera sits behind the kart, so the fly sees its own kart.
- **Grand Prix later:** CPU opponents and items come with the film (milestone 11).

### Score

- **Progress:** metres along the track, counted only past the best so far, with laps unwrapped (the game's rescue can put a kart behind the line a lap ahead; fixed 2026-12-10). Reported as "food" so `play` and the controls work unchanged.
- **Laps:** completed laps per episode, and the share of episodes that complete at least one. Lap episodes run up to 3 minutes; training episodes stay short (60 s).
- **Episode end:** the time limit, or no new progress for 5 s.
- **Also logged:** time off road, rescues, crashes into walls, mean speed.

## Controls and baselines

Every row: fixed seeds and tracks, the same for every condition; 128 episodes; 95% intervals; at least 3 training seeds per trained condition.

| Row | What it is | Tests |
| --- | --- | --- |
| Game AI | The expert itself | Ceiling |
| Random steering; always straight | No brain | Floor |
| Round 1 best (evolved gains, fixed readout) | Version 1's approach | Whether the new approach is better |
| **Real connectome + readout** | The fly | 1 |
| Pixels + readout | The same readout on the 32 × 32 image (1,024 inputs, close to 1,305) | 2 |
| Degree-preserving rewire ×3; type shuffle ×3; reciprocity-preserving rewire ×3; Erdős–Rényi ×3 | Same pipeline, other wiring | 3 |
| Black screen; shuffled frames; blind replay of the best run | Input removed or broken | 4 |
| Mirrored input, real and controls | Image flipped, readout unchanged | 4 |
| Lesions: central complex; visual projection types; stop neurons (MDN, Brake) | Neurons silenced after training | 3, 5 |
| Robustness: 1–20% of neurons deleted at random; noise added | After training | 3 |
| Held-out tracks | Never trained on | 1, 3 |

Logged for every graph: how many descending neurons can be reached from the photoreceptors within 2, 4 and 8 hops, since a better-connected random graph can win shallow tasks (bpu-null-wiring).

## Milestones

Don't start a step until the gate before it passes. Milestones 1–4 were version 1's and are done.

1. **Game and timing.** Done 2026-12-10: 968 decisions per second for one race process, 2,019 for 16.
2. **Bridge.** Done 2026-12-10: `crates/stk`, `python/stk/worker.py`, fixed-turn rows ([notes](notes/2026-12-10-stk-bridge.md)).
3. **Untrained fly against controls.** Done 2026-12-10, mostly passed ([notes](notes/2026-12-10-stk-baselines.md)).
4. **Stage A, evolved gains.** Done 2026-12-11, gate not passed ([notes](notes/2026-12-11-stk-stage-a.md)). Half-throttle and mushroom-body checks in the same notes.
5. **Expert, recording and probes.** Done 2026-12-11, gate passed at gain 2 on route (a) ([notes](notes/2026-12-11-stk-m5-probe.md)); control graphs probe as well as the real one, and nothing carries over to held-out tracks offline.
    - Worker: AI-driven races; record per decision the frame, the AI's action, the kart's state; check whether the AI's action is readable for a player-driven kart, else build and check the pure-pursuit labeller.
    - `flyplay record`: run the frozen brain on recorded frames and save the 1,305 descending-neuron rates and their changes.
    - Probe: ridge from descending neurons to the AI's steering on held-out frames, against ridge from pixels and from 2 control graphs, for input routes (a), (b) and (c), at gains 1.5, 2 and 4.
    - *Gate: the AI completes laps on all five tracks; on held-out frames the real brain's probe predicts steering clearly above zero (R² ≥ 0.3, a target set before the run). The input route and gain with the best real-brain probe are fixed for everything after; if no route reaches the target, stop and report before training.*
6. **Behaviour cloning and DAgger, real graph.** Done 2026-12-11, gate half passed: 440 m per race on fresh races (above 197 m), but no laps ([notes](notes/2026-12-11-stk-m6-m7-dagger.md)). DAgger needed 14 rounds, not 6.
    - Round 0 on expert runs, then up to 14 DAgger rounds; pick the round by in-game progress on validation seeds.
    - *Gate: beats round 1's best on fresh races (197 m), and completes at least one lap in a fifth of episodes on at least one training track.*
7. **The table** (rented 64-core machine; [setup](../scripts/setup-linux.sh), [cost](notes/2026-12-11-next-round.md)). A reduced version ran on this PC on 2026-12-11 (real graph, random-1, shuffle-1, one seed each): random-1 drove furthest (516 against 440 m), every graph collapsed on the held-out tracks (61–96 m), and blind and mirrored rows fell to 17–66 m ([notes](notes/2026-12-11-stk-m6-m7-dagger.md)). Training on ten tracks instead (2026-12-11) didn't help: held-out driving stayed at black-screen level and training-track driving fell to about 200 m ([notes](notes/2026-12-11-stk-many-tracks.md)). **Before the full table: a richer view or input route**, since the linear readout on a 32 × 32 grey image can't find a rule that holds across tracks. A column view didn't fix it ([notes](notes/2026-12-11-stk-column-view.md)); a trained optic lobe did: with flyvis (Lappalainen et al., 2024) in the loop at 50 frames per second and a DAgger-trained linear readout on its cells, the fly drove 1,483 m per 90 s race on its three training tracks, 33 laps in 36 races, against 96 m blind ([notes](notes/2026-12-11-stk-flyvis-laps.md)). **Next: the same through FlyWire** (flyvis cells driving FlyWire's T and Tm neurons, readout on the descending neurons), raw-pixel and control-graph rows, and held-out tracks.
    - The same pipeline, 3 seeds each, on the real graph, pixels, and 12 control graphs; fresh and held-out tracks; blind, shuffled-frame, blind-replay and mirror rows.
    - *Gate: the full table with intervals. Claims 1, 2 and 4 are decided here, either way.*
8. **Speed and braking.** From the trained readout: brake and accelerator against the sharpness of the curve ahead (from the centre line, analysis only); stop-neuron lesions; against always-accelerate.
    - *Gate: claim 5 decided.*
9. **Fine-tuning on top of the readout.** Evolution strategies (or CEM, as treewalkr) on the readout weights with in-game progress, then on per-cell-type gains with the readout fixed, real and controls with the same budget. This is where version 1's evolution returns, as a separate claim: does the real wiring gain more from tuning than controls do?
    - *Gate: the comparison with 3 seeds per graph.*
10. **Robustness and lesions.** Neuron deletion and noise curves; central complex and visual projection lesions; real against controls.
    - *Gate: claim 3 decided, on score, held-out tracks and robustness together.*
11. **Grand Prix and film.** CPU opponents; videos of the real wiring, a control and the AI on the same seeds, replayed at 1080p.
    - *Gate: one video per condition and a scored Grand Prix table.*
12. **Dopamine learning (optional).** Only where dopamine can reach steering: learning on lateral accessory lobe → DNa synapses, or fly-hero's design with MBON action groups. Frozen, learning and dopamine-blocked conditions.
    - *Gate: improvement within a session with learning on, none frozen or blocked.*
13. **Write-up.** Every claim with its controls; what the fly does and what the readout does, stated plainly.

## Compute

- **This PC, light load** (after a crash on 2026-12-11 under 32 workers): at most 8 SuperTuxKart workers, 6 brain threads, below-normal priority. Milestones 5, 6 and 8 fit: recording is brain-bound at roughly 150–250 decisions per second, so 100,000 labelled decisions take about 10 minutes.
- **Rented machine** (64 cores, 251 GB, about $1.29/hour) for milestones 7, 9 and 10, which multiply the pipeline by 14 graphs × 3 seeds. First hour: `scripts/setup-linux.sh` checks that SuperTuxKart renders without a GPU; if it doesn't, rent one with any small GPU. Results are copied back after every run.

## Risks

| Risk | Early sign | Fallback |
| --- | --- | --- |
| The descending neurons carry little road information | Milestone 5 probe near zero for every input route | Report it; the pixels row then drives and the brain doesn't. Try more simulation steps per decision before giving up |
| Offline fit, poor driving | Ridge fits the AI well but the kart leaves the road | More DAgger rounds, a slower expert mix-down, choose rounds only in game |
| No expert labels for fly-driven states | `get_kart_action` is empty under player control | Pure-pursuit labeller on the centre line, checked against the AI |
| The readout drives just as well on every graph | Controls match the real graph in milestone 7 | That answers claim 3 for a frozen brain; the robustness, held-out and fine-tuning tests still run, then report |
| Pixels beat the brain | Pixels row above the real graph | Report it plainly: the brain is then a worse feature extractor than the image |
| The fly memorises training tracks | Held-out tracks far below training tracks | More training tracks; more start variety; report the gap |
| Steering jitters at 10 decisions per second | Zigzag on straights | Smooth the readout's output; more weight on the expert's smooth steering |
| The PC crashes again | Generations slowing sharply; commit charge near the limit | Fewer workers; move the run to the rented machine |
| pystk2's Windows build breaks | `ImportError: DLL load failed` | Pinned versions; Linux machine |

## Demo video: replay at high detail

The fly drives at 128 × 96; the film is a replay of exactly that run. The worker records each filmed episode's track, seed and actions with the fly's 32 × 32 eye images and readouts; `python/stk/replay.py` reruns the race at 1920 × 1080, high detail, stepping whole decisions (exact: largest position difference 0.0 m), checking position every decision and stopping on drift over 5 cm. ffmpeg smooths 10 to 30 frames per second (motion interpolation, or blending where interpolation crashes), and the video says so. The fly's eye image and readouts sit in a corner.

## Parked work

Kept in the repo, off this plan's path:

- **Version 1's gain evolution and Stage B code** (`flyplay evolve`, `flyplay learn`, `crates/brain/src/plastic.rs`): reused in milestones 9 and 12.
- **Super Mario Kart through libretro** (`python/smk/`): needs a dump of your own cartridge; nothing has run a game.
- **The fly body** (`crates/body`, `python/body/`): NeuroMechFly v2 through FlyGym; parked because physics made training take days.
- **The Doom level** (`crates/wad`, `crates/arena`) and **Doom on pixels** (`crates/doom`, `python/doom/`): Doom on pixels is finished (untrained real fly 6.05 medkits against 3.09 for controls, with a mirror effect; evolved, 20.8) and kept as FlyPlay's clearest wiring result ([baselines](notes/2026-12-10-doom-baselines.md), [demo](demo.md)).

## Honesty notes for the write-up

- The connectome is frozen; a trained linear readout over its descending neurons produces the controls. Say so in every result and video. "The fly drives" means this.
- The expert is SuperTuxKart's AI, which knows the track; the fly never receives that knowledge, only frames. Expert labels, progress, off-road and curve sharpness are for training labels, scoring and analysis, never input to the brain.
- What the fly sees is a 32 × 32 grey squash of a chase camera, not fly optics. Input route (c), if used, skips the optic lobe and is labelled engineered.
- Every result comes with its controls, the pixels row, blinded and mirrored rows, and several seeds, not only the best run.

## Related work

The survey with numbers and sources: [notes/2026-12-11-related-projects.md](notes/2026-12-11-related-projects.md). Closest to this plan: [DOOM-x-Fly](https://github.com/Aur1ety/DOOM-x-Fly) (imitation readout over descending neurons, Doom), [flydrive](https://github.com/ORI-Muchim/flydrive) (frozen MaleCNS, ridge readout and DAgger, driving), [fly-hero](https://github.com/bsgelman/fly-hero) (dopamine learning against a trained readout, with wiring controls), [FlyGM](https://arxiv.org/abs/2602.17997) (real wiring beats rewiring in a trained whole-brain controller), and [Cho et al.](https://arxiv.org/html/2610.10014v1) (real wiring beats degree-preserving rewires when edges are trained). Also [SuperFly64](https://github.com/Hectorfranco123/SuperFly64) (mushroom body learning in Super Mario 64; version 1's Stage B rule idea), [PySTK](https://github.com/philkr/pystk), [flyvis](https://github.com/TuragaLab/flyvis), [FlyWire](https://pmc.ncbi.nlm.nih.gov/articles/PMC11446842), [NeuroMechFly v2](https://pubmed.ncbi.nlm.nih.gov/39533006/).

## Attribution

- SuperTuxKart is GPL-3.0, with game data under free licences listed in its data folder; pystk2's metadata says MIT but its README says GPL. FlyPlay's Rust side talks to the worker over pipes and doesn't link it. Before release, check whether `python/stk/`, which imports pystk2, should carry the GPL, and credit SuperTuxKart and its artists in every video.
- Cite FlyWire (Dorkenwald et al., *Nature*, 2024) and follow its terms; credit the projects above where an idea came from them, SuperFly64 for version 1's learning rule, ViZDoom and Freedoom for the Doom results, and NeuroMechFly v2 and FlyGym for the parked body work. See [data.md](data.md).
