# SuperTuxKart bridge: first rows (2026-12-10)

Milestone 2 of [plan.md](../plan.md): `crates/stk` (`StkEnv`), `python/stk/worker.py` and `configs/stk.toml`. The fly, or a baseline, drives solo races on `lighthouse`, `zengarden` and `hacienda` (a game on seed `s` races track `s % 3`).

## How it works

- One worker process per race; pystk2 can only start once per process. A step sends each worker a steering value (−1 to 1) with full acceleration and reads back the metres of new progress, a flag byte (new progress, off road, episode over) and the 32 × 32 grey image.
- An episode starts after the start countdown (about 5 s of game time, kart unable to move) and 5 decisions of seeded random steering. It ends after 5 s of game time without new progress, or at `max_ticks` (600 decisions, 60 s).
- Progress is `overall_distance`, counted only past the best so far. Before the kart first crosses the start line, SuperTuxKart reports about minus one lap; the worker shifts that so progress runs on smoothly through the line.
- `food` in the tables is whole metres of new progress, so `play`, `evolve` and the controls work unchanged.
- Plain turns steer at 0.5 (`steer`); proportional readouts (±127) scale up to full lock.
- The engine prints to stdout; the worker keeps a private copy of stdout for the protocol and sends the rest to stderr.

## Rows

`flyplay play --config configs/stk.toml`, seeds from 0, 48 games each (16 for the brain), 95% intervals:

| Policy | Metres per game | Decisions per game |
| --- | --- | --- |
| Random turns | 74.7 ± 16.1 | 199 ± 37 |
| Always straight | 75.2 ± 11.4 | 184 ± 34 |
| Always left | 76.4 ± 29.8 | 131 ± 18 |
| Always right | 111.7 ± 90.9 | 95 ± 22 |
| Real connectome, untrained (16 games) | 107.5 ± 25.6 | 244 ± 65 |

- Every baseline gets stuck within about 10–20 s; none comes near a lap (`lighthouse` is 880 m).
- **Correction (same day): these rows overstate some scores.** Always right's wide interval was a scoring bug, not driving. On `hacienda`, when the game rescues a stuck kart near the start line it puts the kart back just behind the line with the track distance reading a whole lap more (13.5 m to 1157.3 m in one decision, kart standing still), and the worker counted that as about 1,143 m of progress. Per track, always right scored 16 m on `lighthouse`, 14 m on `zengarden` and 305 ± 252 m on `hacienda`. The worker now treats any jump of more than half a lap in one decision as a wrap and undoes it; the affected `hacienda` seeds then score 13–15 m. The corrected rows are in the [baselines notes](2026-12-10-stk-baselines.md). `flyplay play` now also prints each track's scores.
- Scoring only new progress keeps circling from paying: circling karts stall out.
- The untrained fly is a first run, not a result: 16 games, no controls, no mirror row, gain not swept. Milestone 3 does that properly.
- 16 brains with 16 races ran about 85 decisions per second in all, including start-up. Measure it properly in milestone 3 before planning Stage A's budget.

## Checks

- Same seed and turns give the same race (rewards, flags, end) every time. The images nearly repeat: between two identical runs, 2.4% of pixels differed, by 0.05 grey levels on average, likely animated scenery. The fly's input is not bit-for-bit repeatable, so neither is a brain's run.
- Snake output is unchanged: `play --config configs/real.toml`, random and brain, gives the same numbers before and after.
- All workspace tests pass, including the new `stk_env_drives_and_is_reproducible` (skipped where pystk2 isn't installed).
- 16 workers starting together log `PlayerManager: Failed to write config ... players.xml`: they all save SuperTuxKart's player settings file at once. Harmless; races are unaffected.
