# FlyPlay: the fly in a Doom level

**This is FlyPlay's main goal.** The same connectome that played Doom from pixels walks through a real Doom level in NeuroMechFly's body: it sees the map through its compound eyes, smells the medkits, escapes monsters and backs out of dead ends. Every behavior in the film is scored against controls and can be switched off with a lesion, so the demo shows results rather than staging them.

The [body plan](body-plan.md) is now a source of parts for this demo, not a path to follow in order. Each milestone below takes from it only what that step needs (see [What comes from the body plan](#what-comes-from-the-body-plan)).

## Where it stands (2026-12-10)

| Piece | State |
| --- | --- |
| Body bridge: FlyGym workers driven from Rust, lean stepping loop | Done: 16 flies at 0.74× real time ([speed notes](notes/2026-12-10-body-speed.md)) |
| Real eye: ommatidia → FlyWire R7/R8 columns | Done: a bright pillar drives DNa01/02 on its side ([eye notes](notes/2026-12-10-body-eye.md)) |
| Untrained steering to bright pillars (task T1) | Fails: the real graph leads random drive and walking straight but not every rewired control, and mirroring hurts it only within the noise ([T1 notes](notes/2026-12-10-body-t1.md)) |
| WAD parser and one Freedoom room | Done: MAP01's start room loads; walls stop the fly, but walking head-on into one tips it over backward ([room notes](notes/2026-12-10-level-room.md)) |
| Recording | A chase camera with both eyes inset: `flyplay t1 --record` |

What this means for the plan: the untrained compound eye's pillar signal is about the size of the brain's own noise, and training would take a week or more of nights on this PC. So the demo takes **the no-training route** (below): engineered inputs to the visual neurons that fly brains use for these behaviors, with the untrained connectome doing everything from there. Training stays as a later option.

## What the film shows

One continuous walk through a section of a Freedoom level, cut into four behaviors:

| Moment | What happens | Circuit doing it | Lesion that breaks it |
| --- | --- | --- | --- |
| A medkit comes into view | The fly turns toward it, walks up, follows its odor plume the last stretch, stops on it | R7/R8 → central complex → DNa01/02; antennal ORNs → mushroom body | Mirror the eyes: it walks away; central complex removed: it wanders |
| A monster approaches | The fly freezes and runs or jumps away | Looming detectors (LC/LPLC) → giant fiber (DNp01) | Giant fiber silenced: the monster reaches it |
| A dead-end corridor | The fly backs out and turns around | MDN (moonwalker descending neurons) | MDN silenced: it stays stuck at the wall, or tips over |
| A nukage floor | The fly avoids it; with learning on, it avoids it sooner each time | PPL1 punishment → mushroom body | Mushroom body removed: no learning |

The nukage row comes from the optional learning milestone; the film works without it.

## Pipeline

```
Freedoom WAD ──► crates/wad ──► crates/arena ──► arena.xml (MJCF) ──► python/body/worker.py (FlyGym)
                 parse map       build world                           ▲
                                                                        │ drive [L, R] / observations
                                                     crates/body (BodyEnv) ◄── brain + readout
```

### 1. Parse the level: `crates/wad` (built)

Reads a WAD's directory and a map's vertices, linedefs, sidedefs, sectors and things (Doom format). Tested on a hand-made room and corridor; reads all 32 maps of `freedoom2.wad` (shipped with ViZDoom, copied into `data/`, git-ignored). Still to add: the textures and flats a section uses.

**Assets.** Freedoom's maps and textures only, under its BSD-style license, credited as it asks. id's original Doom assets are commercial and never go in the repo.

### 2. Build the world: `crates/arena` (first version built)

`flyplay arena --map MAP01 --out <dir>` writes `arena.xml` and `items.json`.

- **Walls (built):** each one-sided or impassable linedef becomes a thin box from floor to ceiling, collinear runs merged, grey at its sector's light level (at least 96 of 255). In the worker, walls stop the head and body; leg-wall contacts are off and walls are slippery, since sticky feet climbed them.
- **Ceiling (built):** one box over the section.
- **Floors (to build):** sections stop at the first floor-height change for now. For steps, triangulate each sector (earcut handles holes) and extrude each triangle into a prism down to its floor height; MuJoCo collides meshes by their convex hulls, so non-convex rooms need the triangles.
- **Look (to build):** Freedoom textures on walls and floors, so the eye sees Doom's lighting and patterns rather than flat grey.
- **Scale:** 16 Doom units per mm. The fly walks about 13 mm per second of fly time, so MAP01's 13 × 20 mm start room takes a second or two to cross.

### 3. Things in the level

Positions come from the map's own `THINGS` list.

| Doom thing | In the fly's world | Signal |
| --- | --- | --- |
| Medkit / stimpack | A bright pillar with an odor source | Contact: reward (score; PAM if learning) |
| Monster | A dark card that always faces the fly and slides toward it on a scripted path; Freedoom sprites once escape works | Contact: punishment (PPL1 if learning) |
| Nukage sector | A floor that punishes while the fly stands on it | PPL1 if learning |
| Player start | Where the fly starts | — |

A medkit the fly reaches reappears at another of the room's medkit spots, so the room never runs out. T1 showed why: pillars that stay put reward flies that circle near them, and the scoring must not.

### 4. The Python side

`python/body/worker.py` with `--arena arena.xml` (built). The worker protocol stays as in `crates/body`: Rust decides, Python steps the physics and returns position, contacts and both eyes. Odor adds the antennae's readings to each reply.

### 5. Recording

Three views, composed into one video:

1. **Chase camera** (built): behind and above the fly.
2. **Fly's eye** (built, as insets): the ommatidia as a hex mosaic.
3. **Brain panel** (to build): DNa01/02 left and right, the giant fiber, MDN and central-complex activity over time, with the lesion switchboard showing which cell types are off.

The **lesion switchboard** is a list of cell types with on/off toggles, using the brain's existing lesion support; set from the config for recorded runs.

## The no-training route

As in Doodle Fly and other fly-brain game demos, the simulator tells the brain where things are, through the visual cell types that carry that information in a real fly, and the untrained connectome does the rest:

| Behavior | Engineered input | Read out | Status |
| --- | --- | --- | --- |
| Go to a medkit | The biggest medkit in sight, not behind a wall, drives LC10a and LC10d on its side, stronger when it looks bigger | DNa01/DNa02 left − right, change-based | Built: open loop, one side's LC10a raises that side's DNa01/02 about 1000× more than a pillar seen through the compound eye; closed loop, the fly reaches a pillar and mirrored it keeps away |
| Back away from a wall | A wall close ahead drives a looming or obstacle cell type (LC16 is the candidate: it drives backward walking in flies) | MDN, as a negative drive on both sides | To probe |
| Escape a monster | An expanding dark shape drives LPLC2 / LC4 | Giant fiber (DNp01) → turn and run | To probe |

- The compound eyes stay connected to R7/R8; the engineered input is added to it.
- **Honesty:** the film and the write-up say the input is engineered. The claim is narrower than "the fly sees": given where a target is, the untrained wiring turns toward it, mirroring that input sends it the wrong way, and control graphs given the same input don't.
- **Controls still apply:** the same input to rewired and shuffled graphs, random drive, walking straight, and the mirror test.

## Training in the level (later, optional)

If the no-training route is too weak for some behavior, training in the room remains possible:

- **Method:** evolution strategies over the brain's per-type gains plus the drive's `base` and `k`, as in Stage A of the Doom phase (which raised health gathering from 6.05 to 20.8 medkits per episode).
- **Task:** medkits reached per episode in the room, 10 s of fly time per episode.
- **Cost:** a 32-episode evaluation takes about 10 minutes on 16 processes, so a generation of 16 candidates scored on 8 episodes each is about 40 minutes. Expect a night per graph for a first result.
- **Fair controls:** the same budget and the same episode seeds for the real graph and for at least 2 control graphs (1 rewired, 1 shuffled), then all 10 controls for the final table if the first ones are clear.
- **Held out:** a second room, never used for training or tuning, for final scoring. If the trained brain only works in the room it trained in, say so.

## Milestones

Don't start a step until the gate before it passes.

1. **WAD parser and one room.** Done, except head-on collisions (handled in step 3).
    - *Gate: the room loads in MuJoCo, and the fly stands, walks and is stopped by walls.*
2. **Medkits in the room.** Respawning medkits on the room's free floor; the LC10 target input. Score random drive, walking straight, the real graph with and without the target input, mirrored, and control graphs.
    - Odor: add the antennae (FlyGym's odor arena) if vision alone plateaus.
    - *Gate: the real graph with the target input beats the controls given the same input, and mirroring hurts it; also in a held-out room.*
3. **Dead end and monster.** One dead-end corridor and one scripted dark card.
    - Backing up: a wall-ahead input to LC16 (or whichever type the probe shows drives MDN), and MDN in the readout as a negative drive on both sides (FlyGym's CPGs walk backward with negative drives). This also answers the head-on tip-over, which flips most flies that walk straight in the room.
    - Escape: the giant fiber in the readout. FlyGym has no jump, so the escape is a fast turn-and-run first; a scripted takeoff motion later if time allows, labelled as scripted.
    - *Gate: silencing MDN and silencing the giant fiber each break their behavior, and the controls don't show them.*
4. **Optional: learning from reward and punishment.** Dopamine learning on Kenyon cell → MBON synapses (see SuperFly64 below), with medkits as PAM reward and the monster and nukage as PPL1 punishment.
    - *Gate: with learning on, the fly avoids nukage or the monster sooner over an episode; frozen and mushroom-body-removed brains don't.*
5. **Map section and film.** One room plus one or two corridors with steps; textures; three-view recording; switchboard.
    - *Gate: a scored table for every condition; one video with the real wiring and one with a control, from the same seeds.*

## What comes from the body plan

| Body plan step | Used here |
| --- | --- |
| 1. Body bridge | Yes (done) |
| 2. Real eye | Yes (done) |
| 3. Untrained T1 | Done; its lessons carry over (warm-up, respawning targets, the fixed-pillar sign check). Its gate no longer blocks this plan |
| 4. Stage A training | Yes, but in the level (milestone 2) instead of on T1 |
| 5. Odor and Stage B learning | Odor if needed in milestone 2; learning is milestone 4, optional |
| 6. Looming and escape | Yes (milestone 3) |
| 7. Held-out task T4, broad lesion study, write-up | No. The film's scored table, lesions and held-out room take their place |
| 0. Doom Stage A on pixels | Finished; not needed |

## Scoring

The same table format as [notes/2026-12-10-doom-baselines.md](notes/2026-12-10-doom-baselines.md):

- **Metrics:** medkits reached, time survived (not caught, not stuck, not tipped over), time on nukage.
- **Conditions:** real graph, trained and untrained; random drive; walking straight; the control graphs (5 rewired, 5 type-shuffled), trained with the same budget; mirrored eyes; each lesion in the film table.
- **Seeds:** fixed episode seeds (start jitter, medkit respawns, monster timing), the same for every row.
- **Held out:** the second room.

## Speed budget

Physics sets the pace: 16 flies run at 0.74× real time with vision on ([speed notes](notes/2026-12-10-body-speed.md)), one fly at about 3.4 decisions per second.

- **Map size:** one room for training; one room plus one or two corridors for the film. Every extra collision shape slows each step.
- **Scored rows:** 32 episodes of 10 s take about 10 minutes; a full table of about 20 rows at 64 episodes is under 7 hours.
- **Training (optional):** about a night per graph (see Training in the level). Never two heavy runs at once on the desktop (16 GB of RAM); a many-core cloud machine is the fallback if this is too slow.
- **Film:** recorded from scored episodes, at 20 frames per second of fly time.

## Risks

| Risk | Early sign | Fallback |
| --- | --- | --- |
| Training doesn't separate real wiring from controls | Trained controls score like the trained real graph | Report it honestly; try odor as a second input, or a readout from the central complex instead of only DNa01/02 |
| The task rewards circling, as T1 did | Controls that turn hard score well | Respawning medkits, score per new medkit, the fixed-pillar sign check alongside every row |
| Eye-column orientation wrong | Steering sign flips between eyes, or mirroring changes nothing | Check the FlyWire column axes against FlyGym's eye with a pillar sweep |
| Simulation too slow | A scoring row takes more than a night | 100 ms decisions, fewer episodes per lesion row, a cloud machine |
| The fly tips over at walls | Flipped decisions when it meets a wall head-on | MDN backing (milestone 3); a stronger stumbling reflex |
| Doom lighting too dark for the eye | Photoreceptors barely change in dark sectors | Raise the minimum sector brightness; keep medkits bright |
| Monster cards read as walls | No looming response | Plain dark discs first, sprites once escape works |
| No jump in FlyGym | — | Turn-and-run escape; a scripted takeoff, labelled as scripted |

## Related work: SuperFly64

[SuperFly64](https://github.com/Hectorfranco123/SuperFly64) (Sanchez Perez and Franco, 2026) has FlyWire's mushroom body (about 5,600 neurons) learn Peach's Secret Slide in Super Mario 64 through dopamine reward and punishment.

- **What we take, as an idea:** its three-factor rule on Kenyon cell → MBON synapses: a Kenyon cell eligibility trace over 1–2 s, times the MBON's activity, times dopamine, with PAM neurons for reward and PPL1 for punishment. Updates are relative to each synapse's original strength, weights drift slowly back toward it, and dopamine counts only as a burst above its recent level. Its notes on what failed (for example, absolute updates driving synapses to 0 or 1 within a second) are worth reading before milestone 4.
- **What we don't take:** its code. It is GPL-3.0 and FlyPlay is MIT or Apache-2.0, and its README asks for on-screen and spoken credit in any video that uses the code. The rule is reimplemented in `crates/brain`; we cite the project as related work.
- **How it differs:** the game gives its brain the angle to the next coin, encoded by hand-made direction cells, and the steering direction is a vote of those cells. In FlyPlay the direction comes from the compound eyes through the connectome to DNa01/02. It also has no control graphs.

## Honesty notes for the write-up

- The legs come from FlyGym's CPG controller, not the connectome; the brain sends steering, backing and escape commands.
- The brain is not trained. Where a target is comes from the simulator, through the visual cell types that carry it in real flies; the untrained connectome turns that into steering. Through the compound eye alone, the untrained fly did not steer to pillars better than all controls.
- Monsters move on scripted paths; the level and its things are designed. The brain decides; the scene is built.
- Each behavior in the film comes with its score against controls and its lesion clip, not just the best take.

## Attribution

Credit Freedoom for the level and textures (BSD-style license), alongside NeuroMechFly v2 and FlyGym, FlyWire, SuperFly64 for the learning rule's design, and the citations in [data.md](data.md) and [body-plan.md](body-plan.md).
