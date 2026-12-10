# FlyPlay: the fly in a Doom level

The headline demo for the [body plan](body-plan.md). The same connectome that played Doom from pixels walks through a real Doom level in NeuroMechFly's body: it sees the map through its compound eyes, smells the medkits, escapes monsters and backs out of dead ends. Every behavior in the film is scored against controls and can be switched off with a lesion, so the demo shows results rather than staging them.

This plan starts after body plan milestone 3 (T1 works untrained in a flat arena). A crowded level makes steering much harder to debug, so it comes second. The level is a place to score and film brains, not to train them: physics runs at about 0.3× real time on the desktop (see Speed budget).

## What the film shows

One continuous walk through a section of a Freedoom level, cut into four behaviors:

| Moment | What happens | Circuit doing it | Lesion that breaks it |
| --- | --- | --- | --- |
| A medkit comes into view | The fly turns toward it, walks up, follows its odor plume the last stretch, stops on it | R7/R8 → central complex → DNa01/02; antennal ORNs → mushroom body | Mirror the eyes: it walks away; central complex removed: it wanders |
| A monster approaches | The fly freezes, crouches and jumps away | Looming detectors (LC/LPLC) → giant fiber (DNp01) | Giant fiber silenced: the monster reaches it |
| A dead-end corridor | The fly backs out and turns around | MDN (moonwalker descending neurons) | MDN silenced: it stays stuck at the wall |
| A nukage floor | The fly avoids it; after Stage B, it learns to avoid it sooner | PPL1 punishment → mushroom body | Mushroom body removed: no learning |

## Pipeline

```
Freedoom WAD ──► crates/wad ──► crates/arena ──► arena.xml (MJCF) ──► python/body/worker.py (FlyGym)
                 parse map       build world                           ▲
                                                                        │ drive [L, R] / observations
                                                     crates/body (BodyEnv) ◄── brain + readout
```

### 1. Parse the level: `crates/wad`

Doom levels are 2.5D. A map is a set of **sectors** (floor polygons with a floor height, a ceiling height and a light level) bounded by **linedefs** (walls), with **sidedefs** naming each wall's texture. The WAD stores these as fixed-size records:

| Lump | Used for |
| --- | --- |
| `VERTEXES` | Corner positions |
| `LINEDEFS`, `SIDEDEFS` | Walls, which sector is on each side, wall textures |
| `SECTORS` | Floor and ceiling heights, flats, light level |
| `THINGS` | Start positions of medkits, monsters and the player |

Read the WAD directory, the map's lumps and the textures and flats the chosen section uses, and nothing else. Write unit tests against a tiny hand-made map, so the parser is tested without depending on Freedoom's files.

**Assets.** Use Freedoom's maps and textures only. They are released under a BSD-style license; credit Freedoom as its license asks. id's original Doom assets are commercial and never go in the repo. Like the FlyWire data, the WAD is downloaded into `data/` (git-ignored), not committed.

### 2. Build the world: `crates/arena`

Write one MJCF file per map section.

- **Walls:** each one-sided linedef becomes a thin box from floor to ceiling. Boxes collide faster and more reliably in MuJoCo than meshes. Merge collinear runs to cut the box count.
- **Floors:** MuJoCo collides with a mesh using its convex hull, so a non-convex room would collide as if its alcoves were filled in. Triangulate each sector (earcut handles holes and pillars), then extrude each triangle into a prism down to the sector's floor height. Steps between sectors become ledges the fly has to climb.
- **Ceilings:** extruded the same way. The fly's feet stick, and without ceilings it can walk up a wall and out of the map.
- **Look:** Freedoom textures on walls and floors, and each sector's light level as its brightness, so the compound eye sees Doom's lighting: dark corridors and bright rooms. Clamp the darkest sectors to a floor brightness if the eye can't see in them.
- **Scale:** one parameter, Doom units per millimetre. Set it so a corridor is a few body lengths wide. The fly walks about 13 mm in a second of fly time at full drive ([body speed notes](notes/2026-12-10-body-speed.md)), so a room a few centimetres across takes a few seconds of fly time to cross.

### 3. Things in the level

Positions come from the map's own `THINGS` list, so the level lays out the scene.

| Doom thing | In the fly's world | Reward to dopamine neurons |
| --- | --- | --- |
| Medkit / stimpack | A bright pillar with an odor source | Contact: PAM (reward) |
| Monster | A Freedoom sprite on a card that always faces the fly and slides toward it along a scripted path | Contact: PPL1 (punishment) |
| Nukage sector | A floor that sends punishment while the fly stands on it | Standing on it: PPL1 |
| Player start | Where the fly starts | — |

Monsters are moving cards on purpose: what triggers a fly's escape is a dark shape expanding on its eye, and a card does exactly that.

### 4. The Python side

The body side uses `flygym-gymnasium` 1.3.2, which keeps the hybrid turning controller ([body speed notes](notes/2026-12-10-body-speed.md)). Its arenas are MuJoCo models, so a custom arena class that loads `arena.xml` should be enough; check this with the first room. The worker protocol stays the same as `crates/body`: Rust decides, Python steps the physics and returns observations, rewards and contacts.

### 5. Recording

Three views, recorded per episode and composed into one video:

1. **Chase camera:** behind and above the fly, showing the body in the level.
2. **Fly's eye:** the ommatidia drawn as a hex mosaic, so viewers see how little a fly actually sees.
3. **Brain panel:** DNa01/02 left and right, the giant fiber, MDN and central-complex activity over time, with the lesion switchboard showing which cell types are switched off.

The **lesion switchboard** is a list of cell types with on/off toggles. It uses the brain's existing lesion support, is set from the config for recorded runs, and can be toggled live in the viewer.

## Speed budget

Physics, not the brain, sets the pace. Stock FlyGym runs about 0.3× real time across 16 processes on the desktop, perhaps 1× with the lean stepping loop the speed notes describe, and turning vision on halves a single process's rate ([body speed notes](notes/2026-12-10-body-speed.md)). For the level:

- **Map size:** one room plus one or two corridors, never a whole level. Every extra collision shape slows each physics step.
- **Scored runs:** 20 s of fly time per episode. At 0.3× real time, a 128-episode row is about 2.4 h on 16 processes; with the lean loop, under 1 h. A full scoring table (about 20 rows) is an overnight-to-weekend job; drop to 64 episodes per row for lesion rows if needed.
- **No training in the level.** Stage A and Stage B run in the simple T1 and T2 arenas, where episodes are cheap. The level only scores and films brains trained elsewhere, which also makes it a held-out test.
- **Film:** recorded from scored episodes, so the video costs no extra simulation; long crossings are shown as time-lapse.

## Scoring

The level is scored like health gathering, with the same table format as [notes/2026-12-10-doom-baselines.md](notes/2026-12-10-doom-baselines.md):

- **Metrics:** medkits collected, time survived (not caught by a monster, not stuck), time on nukage.
- **Conditions:** real graph; random drive; walking straight; 10 control graphs (5 random, 5 type-shuffle); mirrored eyes; each lesion in the table above.
- **Seeds:** fixed episode seeds (start jitter, monster timing), the same for every row.
- **Held out:** a second map section, never used for tuning, for final scoring.

## Milestones

This is milestone 3.5 of the body plan, after T1 works untrained. Don't start a step until the gate before it passes.

1. **WAD parser and MJCF export.** `crates/wad` and `crates/arena`, tested on a hand-made map, then one Freedoom room.
    - *Gate: the room loads in MuJoCo, and the fly stands, walks and collides with walls properly.*
2. **Medkits only.** Pillars with odor in that room.
    - *Gate: real graph beats random drive and the controls; mirror test passes.*
3. **Dead end and monster.** One dead-end corridor, one scripted monster.
    - *Gate: MDN and giant-fiber lesions each break their behavior.*
4. **Map section and video.** One room plus one or two corridors; three-view recording; switchboard.
    - *Gate: scored table for every condition; one video with real wiring and one with a control.*

## Risks

| Risk | Early sign | Fallback |
| --- | --- | --- |
| Simulation too slow | A scoring row takes more than a night | The lean stepping loop first; then fewer episodes per lesion row, 100 ms decisions, or a many-core cloud machine (every process is independent) |
| Too many collision shapes | MuJoCo step time grows with the map | Merge walls along straight runs; drop geometry the fly never reaches |
| Doom lighting too dark for the eye | Photoreceptor activity barely changes in dark sectors | Raise the minimum sector brightness; keep medkits bright, as on the Doom frames |
| The fly climbs walls oddly | It walks up walls or onto ceilings | Ceilings everywhere; less adhesion on wall surfaces |
| Monster sprites read as walls | No looming response | Plain dark discs first, sprites once escape works |

## Honesty notes for the write-up

- The legs come from FlyGym's CPG controller, not the connectome; the brain sends steering and the escape and backward-walking commands.
- Monsters move on scripted paths; the level and its things are designed. The brain decides; the scene is built.
- Each behavior in the film comes with its score against controls and its lesion clip, not just the best take.

## Attribution

Credit Freedoom for the level and textures (BSD-style license), alongside NeuroMechFly v2 and FlyGym, FlyWire, and the citations in [data.md](data.md) and [body-plan.md](body-plan.md).
