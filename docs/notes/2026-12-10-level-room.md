# A Freedoom room for the fly body (2026-12-10)

Milestone 1 of the former Doom-level plan (now parked: [plan.md](../plan.md#parked-work)): parse a Freedoom map, build a room as MuJoCo geometry, and check the fly stands, walks and collides with walls. Rerun with:

```powershell
.\target\release\flyplay arena --map MAP01 --out results/arena/map01
```

## What's built

- **`crates/wad`** reads a WAD's directory and a map's vertices, walls, sides, sectors and things (Doom format; not Hexen, not textures yet). Tested on a hand-made room and corridor written to a WAD and read back; it reads all 32 maps of `freedoom2.wad`, which ViZDoom ships, copied to `data/`.
- **`crates/arena`** takes the player start's sector and the sectors reachable from it, and writes them as MJCF: walls as thin boxes from floor to ceiling, collinear runs merged, each grey at its sector's light level (at least 96 of 255), and one ceiling over the section. 16 map units per mm, so a 128-unit corridor is 8 mm, about three body lengths.
- **Flat sections only for now.** Raised and lowered floors aren't built, so a section stops at the first floor change, which becomes a wall. Steps need the plan's triangulated, extruded floors.
- **MAP01's start room:** 5 sectors, 14 walls, 13 × 20 mm, ceiling 4.5 mm, 2 medikits, no monsters.

## The gate

Four seconds of fly time from the player start (`python/body/worker.py --arena`):

| Run | Where it ends up | Flipped decisions (of 80) |
| --- | --- | --- |
| Open floor, walking straight | 58 mm away | 0 |
| Room, standing | stays put | 0 |
| Room, turning left | stays inside the room (x −2 to 9 mm, y 0 to 12 mm) | 0 |
| Room, walking straight into the far wall | stopped at the wall (x ≤ 9.2 mm) | 60 |

- **Walls stop the fly.** FlyGym only collides the legs with arena geometry by default; here the head, thorax and abdomen collide with walls too.
- **Climbing.** With FlyGym's defaults the sticky feet walked up the walls and the fly tipped over. Walls are now slippery and leg-wall contacts are off (a contact margin nothing can reach, since MuJoCo has no per-pair switch).
- **Head-on, it still tips over backward:** the head is blocked while the legs keep walking, which pitches the body up. Turning along a wall is fine. FlyGym's own controller, whose stumbling reflex might help, became numerically unstable against walls.
- **So the gate passes in part:** the room loads, the fly stands, walks and is stopped by walls, but a head-on collision is not handled properly. The plan's dead-end milestone, backing out with MDN, is the real answer: a fly that walks into a wall should back away rather than keep pushing.
