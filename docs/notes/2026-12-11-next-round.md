# Next round: plan and cost (2026-12-11)

**Superseded the same day by [plan.md](../plan.md) version 2** (trained readout over the descending neurons, imitating the game's AI). The machine, setup check and cost per hour below still apply; the runs are now milestone 7's table.

After the first SuperTuxKart Stage A round ([notes](2026-12-11-stk-stage-a.md)): the trained real fly didn't improve on fresh races, a random-graph control did, half throttle helped only the real fly, and removing every Kenyon cell changed nothing ([Stage B notes](2026-12-11-stage-b-design.md)). This round asks whether those hold with a fairer training setup and more runs.

## Machine

A rented 64-core / 128-thread EPYC with 251 GB RAM, no GPU (about $1.29/hour). First hour: `scripts/setup-linux.sh`, which builds everything and checks that SuperTuxKart renders in software (llvmpipe) and how fast. **If rendering fails or a single race manages under about 200 steps per second, stop and rent a similar machine with any small GPU instead.**

Copy the graphs up first (`data/*.bin`, 11 files, 366 MB); they are not in git.

## Runs, in order

| # | What | Runs | Each | Purpose |
| --- | --- | --- | --- | --- |
| 1 | Setup and render check | — | 1 h | Go / no-go for this machine |
| 2 | Stage A again, fairer: 6 races per generation, final generation evaluated, starting gain 2 and gain 4 | real, random-1, shuffle-3 × 2 gains × 3 seeds = 18 | ~40 min, 4 at once | Does the real graph train worse than controls, or was it one unlucky run? |
| 3 | Fixed throttle during training: the same at throttle 0.5 | real, random-1 × 3 seeds = 6 | ~40 min, 4 at once | Does a fly trained slower beat one slowed afterwards? Sets up the brake |
| 4 | Fresh-race and held-out evaluation of all of the above, plus mirror rows | 24 brains × 128 races | ~1.5 h in all | The milestone 4 gate, properly |
| 5 | Mushroom body path search (CPU, no races) | — | ~10 min | Are there MBON → descending neuron routes Stage B could use? |

Rows 2 and 3 fill the machine at 4 runs of 32 workers (128 races at once). With load set by `RAYON_NUM_THREADS` to leave headroom.

**Time:** about 6–7 hours of machine time, including setup. **Cost:** about $8–10 at $1.29/hour. Results are copied back after every run in case the host disappears (85% reliability).

## Not in this round

- **The brake readout** (milestone 5) waits for row 3: if a fly trained at half throttle does no better than one slowed afterwards, a learned brake has little to add.
- **Stage B** waits for a decision on where learning should sit (see the Stage B notes); row 5 informs it.
- **Grand Prix and the film** (milestones 7–8) wait for a fly that beats its controls.

## What would change the plan

- If the real graph trains as well as the controls in row 2, claim 1 stays open and the brake goes next.
- If it trains worse again across 3 seeds and both gains, the SuperTuxKart write-up reports that, and the project's next step is a modelling change (how vision reaches the steering neurons), not more compute.
