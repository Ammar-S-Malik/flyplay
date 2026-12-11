# SuperTuxKart baselines before training (2026-12-10)

Milestone 3 of [plan.md](../plan.md). Solo races on `lighthouse`, `zengarden` and `hacienda` (seed `s` races track `s % 3`), 128 episodes per row (43, 43 and 42 per track), the same seeds for every row (`run.seed = 0`, 16 games per batch), 0.1 s per decision, up to 600 decisions (60 s). An episode ends after 5 s without new progress. Scores are metres of new progress per episode, with 95% intervals.

These rows use the corrected worker (commit `8720095`). A first run had a scoring bug: on `hacienda`, the game's rescue of a stuck kart near the start line made the track distance jump by a lap, and policies that steer right scored far too high. That run is kept in `results/stk-m3/buggy/` and not used.

```powershell
.\target\release\flyplay play --config configs/stk.toml --random --games 128
.\target\release\flyplay play --config configs/stk.toml --turn straight --games 128
.\target\release\flyplay play --config configs/stk.toml --graph data/<graph>.bin --games 128
```

The scripts and raw logs are in `results/stk-m3/` (not in git). Control graphs are the Doom ones: `flyplay control --kind random` (degree-matched random) and `--kind type-shuffle`, seeds 1 to 5. Mirror rows add `mirror = true` to `[stk]`, which flips every image left to right.

## Choosing the gain

Real graph only, 64 episodes per gain, plus `flyplay probe` for 100 decisions:

| Gain | Metres | Turns L / S / R | Active | Saturated |
| --- | --- | --- | --- | --- |
| 1.5 | 42.8 ± 6.4 | 7 / 87 / 6% | 49% | 2.0% |
| 2 | 64.5 ± 9.2 | 20 / 78 / 3% | 59% | 3.4% |
| 3 | 109.3 ± 20.3 | 22 / 68 / 10% | 58% | 12.3% |
| 4 | 125.9 ± 17.6 | 29 / 47 / 24% | 58% | 20.6% |

Before seeing these, I set a rule that ignored score: the lowest gain where activity settles, under 5% of neurons saturate, and the fly turns on at least 25% of decisions. **No gain met it**: below 3 the fly hardly turns, and from 3 up a fifth of neurons saturate. So the rows use **gain 4**, the setting chosen on Snake and used unchanged on Doom, so nothing was tuned on SuperTuxKart. Gain 4 also scores highest for the real graph, so the real graph and the 10 controls are also run at gain 2 as a check (below).

## Simple baselines

| Policy | All | lighthouse | zengarden | hacienda |
| --- | --- | --- | --- | --- |
| Random turns | 76.3 ± 8.8 | 105.6 | 46.2 | 77.3 |
| Always straight | 73.4 ± 6.9 | 104.0 | 28.9 | 87.5 |
| Always left | 65.0 ± 8.6 | 106.3 | 71.6 | 16.1 |
| Always right | 15.5 ± 0.4 | 16.0 | 13.9 | 16.7 |

Steering right at the start runs into the wall on all three tracks. `lighthouse` gives about 104 m to almost anything that doesn't turn right at once: it opens with a long straight.

## Real wiring against controls, untrained (gain 4)

| Graph | All | lighthouse | zengarden | hacienda | Mirrored | Change | Turns L / S / R |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **FlyWire** | **128.3 ± 15.2** | **113.8** | **189.4** | **80.6** | **91.0 ± 8.7** | **−29%** | 30 / 46 / 24% |
| Random, seed 1 | 143.4 ± 21.8 | 252.9 | 44.9 | 132.0 | 95.7 ± 13.8 | −33% | 39 / 16 / 44% |
| Random, seed 2 | 49.1 ± 10.5 | 16.0 | 92.6 | 38.6 | 52.1 ± 15.5 | +6% | 28 / 22 / 50% |
| Random, seed 3 | 43.4 ± 7.5 | 21.7 | 54.4 | 54.2 | 42.9 ± 7.5 | −1% | 34 / 15 / 51% |
| Random, seed 4 | 25.6 ± 6.0 | 16.3 | 39.7 | 20.6 | 36.2 ± 7.8 | +42% | 26 / 28 / 45% |
| Random, seed 5 | 44.8 ± 7.6 | 21.0 | 78.5 | 34.7 | 43.1 ± 7.3 | −4% | 25 / 33 / 42% |
| Type shuffle, seed 1 | 61.6 ± 10.8 | 17.2 | 140.7 | 26.2 | 58.5 ± 10.3 | −5% | 9 / 69 / 22% |
| Type shuffle, seed 2 | 64.3 ± 10.7 | 25.7 | 132.0 | 34.5 | 60.7 ± 11.6 | −5% | 6 / 71 / 23% |
| Type shuffle, seed 3 | 87.4 ± 13.8 | 84.5 | 160.1 | 16.1 | 76.5 ± 10.1 | −12% | 18 / 77 / 5% |
| Type shuffle, seed 4 | 33.0 ± 3.6 | 22.1 | 30.6 | 46.5 | 36.4 ± 5.7 | +11% | 3 / 80 / 16% |
| Type shuffle, seed 5 | 53.6 ± 7.4 | 59.1 | 83.1 | 17.8 | 47.6 ± 5.5 | −11% | 22 / 70 / 9% |

- **The real fly beats random moves** (128.3 against 76.3 m) and every simple baseline, and it is the only graph that does well on all three tracks. It ranks 1st on `zengarden` and 2nd on the other two.
- **It ranks 2nd of 11 overall.** The 10 controls average 60.6 m (standard deviation 33.8; random 61.2, shuffle 60.0). The real graph is 2.0 standard deviations above them, one-sided p ≈ 0.04 (prediction t test, 9 degrees of freedom). Only degree-matched random seed 1 scores higher, on the strength of `lighthouse` (253 m); it scores 45 m on `zengarden`, where the real fly scores 189.
- **The real fly steers from what it sees.** Mirroring drops it 29%, and the intervals don't overlap. It turns about as often mirrored as not, so it steers the wrong way rather than less. The drop is largest on `lighthouse` (114 to 58 m).
- **So does one control.** Random seed 1 drops 33% mirrored, with intervals apart. Of the others, shuffle 3 and 5 drop 11–12% with overlapping intervals, and the rest barely change or rise. In Doom, none of the 3 controls tested responded to mirroring.
- **The gate passes at gain 4, with caveats.** The real graph beats random moves, beats the controls as a group (p ≈ 0.04), and mirroring hurts it. But one degree-matched random graph does as well on both counts, and at gain 2 the lead disappears (below). So "the real wiring steers better untrained" isn't established. Stage A decides claim 1: evolution tunes every cell type's gain for each graph alike, so no graph is stuck at one arbitrary uniform gain.

## Gain 2 check

Real graph and the 10 controls at gain 2, not mirrored, same seeds:

| Graph | All | lighthouse | zengarden | hacienda | Turns L / S / R |
| --- | --- | --- | --- | --- | --- |
| **FlyWire** | **66.2 ± 6.8** | **42.4** | **110.6** | **45.1** | 18 / 79 / 2% |
| Random, seed 1 | 56.3 ± 14.0 | 24.2 | 95.2 | 49.3 | 26 / 34 / 40% |
| Random, seed 2 | 47.1 ± 7.5 | 21.1 | 73.8 | 46.4 | 16 / 60 / 25% |
| Random, seed 3 | 145.5 ± 22.8 | 287.6 | 39.7 | 108.4 | 34 / 30 / 36% |
| Random, seed 4 | 34.0 ± 6.7 | 16.6 | 63.8 | 21.2 | 24 / 35 / 40% |
| Random, seed 5 | 88.5 ± 12.7 | 93.4 | 134.2 | 36.7 | 39 / 31 / 29% |
| Type shuffle, seed 1 | 29.0 ± 5.0 | 18.4 | 26.1 | 42.9 | 0 / 80 / 20% |
| Type shuffle, seed 2 | 44.1 ± 4.7 | 50.0 | 30.3 | 52.3 | 2 / 91 / 7% |
| Type shuffle, seed 3 | 70.7 ± 8.3 | 59.9 | 128.4 | 22.7 | 6 / 94 / 0% |
| Type shuffle, seed 4 | 34.9 ± 3.1 | 28.1 | 27.4 | 49.4 | 0 / 93 / 7% |
| Type shuffle, seed 5 | 71.1 ± 7.3 | 59.9 | 114.8 | 37.9 | 5 / 95 / 0% |

- **At gain 2 the real fly is not special.** It ranks 5th of 11, at the controls' mean (62.1 m, standard deviation 35.0; one-sided p ≈ 0.46). It hardly turns right (2%), and it scores below random moves (76.3 m).
- **The controls reshuffle between gains.** Random seed 3 goes from 43 m at gain 4 to 146 m at gain 2; random seed 1 from 143 to 56. A single uniform gain puts each graph somewhere arbitrary on its own curve.
- **So the untrained result at gain 4 is fragile.** Gain 4 wasn't tuned on SuperTuxKart (it came from Snake), but it is also the gain where the real graph does best. The real graph's lead over the controls at gain 4 holds there and not at gain 2, so it can't be called a property of the wiring alone.

## For Stage A

- Stage A is where claim 1 is tested: the real graph and controls get the same training budget. To avoid favouring the real graph, the controls are the **two strongest untrained ones**: random seed 1 (the best score of all, and the one control that also steers from vision) and type shuffle seed 3 (the best shuffle).
- The real fly must beat its own 128.3 m, not just random moves.

## Caveats

- One readout setting, carried over from Snake; one set of episode seeds.
- Rendering isn't exactly repeatable (about 2% of pixels shift slightly between identical runs; [bridge notes](2026-12-10-stk-bridge.md)), so a brain's row varies a little from run to run: the real graph scored 102.0 and 107.5 m on the same 16 seeds in two earlier runs.
- `lighthouse` hands about 104 m to anything that drives straight at the start, which compresses differences there.
