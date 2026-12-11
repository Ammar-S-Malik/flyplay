# SuperTuxKart Stage A: evolved gains (2026-12-11)

Milestone 4 of [plan.md](../plan.md). Evolution strategies over the gain of each of the 8,779 cell types, starting from the untrained fly at gain 4, as in the [baselines](2026-12-10-stk-baselines.md). Same budget for every graph: population 32, 60 generations, each generation 2 races of up to 20 s on training seeds (from 1,000,000; the tracks rotate), the centre validated on seeds 0–31 every 5 generations, `best.tsv` = the best validation.

```powershell
.\target\release\flyplay evolve --config configs/stage-a-stk.toml --graph data/<graph>.bin --generations 60 --out results/stk-stage-a/<graph>
```

| Graph | Run | Validation, start → best (32 races) | Best at |
| --- | --- | --- | --- |
| FlyWire | 72 min | 103 → 160 m | generation 55 |
| Random, seed 1 | 95 min | 171 → 224 m | generation 60 |
| Type shuffle, seed 3 | cut short | 79 → 108 m (generation 25) | — |

The controls are the two strongest untrained ones from the baselines, so the comparison doesn't favour the real graph. **Type shuffle seed 3 is incomplete:** the PC crashed and rebooted at 00:03 during its generation 35, with 32 SuperTuxKart workers and the brain on all 16 threads (the generation before took 440 s instead of about 70). It is left out below. Later runs use at most 8 workers.

Validation scores swing by ±40–50 m between checks (32 races, wide intervals), so the "best" generation is partly chosen by luck.

## Evaluation on races never used before

128 races per row on fresh seeds (500,000 up: not training, validation or baselines), batch 8, then the two held-out tracks. Metres of new progress, 95% intervals.

### Training tracks, fresh races

| Driver | All | lighthouse | zengarden | hacienda | Turns L / S / R |
| --- | --- | --- | --- | --- | --- |
| Random turns | 87.9 ± 9.3 | 113.9 | 69.4 | 79.9 | 34 / 33 / 33% |
| Always straight | 74.4 ± 7.0 | 102.2 | 31.8 | 88.2 | 0 / 100 / 0% |
| FlyWire, untrained | 129.0 ± 15.2 | 115.9 | 197.8 | 74.7 | 32 / 42 / 26% |
| **FlyWire, trained** | **124.1 ± 15.8** | 76.3 | 160.3 | 136.4 | 29 / 48 / 23% |
| Random 1, untrained | 126.9 ± 19.7 | 230.9 | 54.0 | 94.1 | 37 / 23 / 40% |
| **Random 1, trained** | **196.6 ± 24.8** | 129.4 | 178.8 | 281.3 | 43 / 18 / 39% |

### Held-out tracks (never trained on)

| Driver | All | cornfield_crossing | snowmountain |
| --- | --- | --- | --- |
| Random turns | 141.1 ± 14.5 | 128.3 | 153.9 |
| Always straight | 142.0 ± 13.4 | 103.1 | 180.9 |
| FlyWire, untrained | 75.5 ± 14.1 | 77.2 | 73.7 |
| **FlyWire, trained** | **111.7 ± 18.0** | 98.3 | 125.1 |
| Random 1, untrained | 105.3 ± 12.7 | 94.3 | 116.4 |
| **Random 1, trained** | **83.7 ± 10.7** | 82.8 | 84.6 |

### Mirror, training tracks, fresh races

| Driver | Normal | Mirrored | Change |
| --- | --- | --- | --- |
| FlyWire, trained | 124.1 ± 15.8 | 82.8 ± 9.7 | −33% |
| Random 1, trained | 196.6 ± 24.8 | 99.0 ± 11.1 | −50% |

## What it shows

- **The milestone 4 gate fails for the real fly.** On fresh races on its training tracks it did not improve (129 → 124 m, intervals overlapping). Training moved its skill between tracks rather than adding to it: `hacienda` rose 75 → 136 m, `lighthouse` fell 116 → 76 and `zengarden` 198 → 160. On the held-out tracks it did improve (75 → 112 m).
- **Training works: the control improved a lot** on its training tracks (127 → 197 m, all three tracks up or at its best), so the method is not the problem.
- **But the control overfitted.** On the held-out tracks it got worse (105 → 84 m), while the real fly got better (75 → 112). Per graph and per seed this is one run each, so it is a hint, not a result: the real wiring may generalise better to new tracks while fitting the training tracks less. Claim 4 (it generalises) is where that would show.
- **On the held-out tracks no brain beats simple policies.** Random turns (141 m) and always straight (142 m) both beat every trained brain; `snowmountain` opens with a long straight (181 m for always straight). The held-out tracks need a per-track reading and probably a harder pair.
- **Both trained brains steer from what they see.** Mirroring costs the real fly 33% and the control 50%.
- **Claim 1 is not supported by this round.** The real graph does not train to a better driver than a degree-matched random graph on the training tracks; it does better than that graph on held-out tracks, but there both lose to random turns.

## Why the real fly may have gained little (checkable)

- **Too few training races.** Every member of a generation raced the same 2 short races, which rewards fitting those starts. More races per generation (for example 6) would reward driving.
- **The best generation is picked on noise.** Using the final generation, or validating on more races, would avoid picking a lucky checkpoint.
- **A saturated start.** At gain 4 a fifth of the real fly's neurons are saturated, leaving evolution little room. Starting from gain 2 tests that.
- **One run per graph.** Evolution is random; the plan asks for several seeds per condition.

## Next round

The same comparison with 6 races per generation, the final generation evaluated, starts at gain 2 and gain 4, 3 runs per graph, and both controls run to the end. With at most 8 workers on this PC that is days; on a rented 64-core machine it is a few hours.

## Does slowing down help? (the brake question)

The same fresh races with the accelerator held at 75% or 50% while the fly steers (top speed 23, 21 and 17 m/s; `throttle` under `[stk]`). The 5 random start decisions stay at full throttle.

| Driver | Full | 75% | 50% |
| --- | --- | --- | --- |
| Random turns | 87.9 ± 9.3 | 88.8 ± 10.6 | 77.2 ± 9.7 |
| **FlyWire, trained** | **124.1 ± 15.8** | **140.7 ± 18.1** | **159.5 ± 18.7** |
| Random 1, trained | 196.6 ± 24.8 | 195.6 ± 25.0 | 179.6 ± 19.7 |
| FlyWire, untrained | 129.0 ± 15.2 | — | 110.4 ± 14.7 |

- **Slowing down helps the trained real fly, and only it:** +29% at half throttle (`hacienda` 136 → 226 m). The trained control, random turns and the untrained fly do the same or worse when slower.
- So the trained real fly's steering is useful but too slow for full speed: it needs more decisions per metre. A brake or throttle the fly controls is worth having for it; a fixed lower throttle is the cheap version.
- **Decision:** braking matters enough to keep. Milestone 5 goes into the next round of runs (on the rented machine), starting with fixed throttles during training (does a fly trained at 50% do better still?), then the brake readout from the stop neurons. It no longer waits behind Stage B.
