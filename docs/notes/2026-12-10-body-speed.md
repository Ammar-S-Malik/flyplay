# Body speed: FlyGym on this PC

Milestone 1 of the former body plan (now parked: [plan.md](../plan.md#parked-work)) asks first whether the fly walks and turns on command, and how many 50 ms decisions per second the body runs. Measured on the same 16-thread desktop as the [Doom speed notes](2026-12-09-doom-speed.md).

## Which FlyGym

FlyGym 2.x (`flygym` 2.1.1 on PyPI) has the NeuroMechFly body, the retina and the physics, but no locomotion controllers: no CPG network, no hybrid turning controller. The 1.x line, now `flygym-gymnasium` 1.3.2, still ships `HybridTurningController` (a two-number descending drive into CPGs plus stumbling and retraction reflexes) and a `simple_visual_taxis` example close to task T1. As the plan's fallback allows, the body side uses `flygym-gymnasium` 1.3.2 (Python 3.12, MuJoCo 3.2.7). Its examples also need `networkx`.

## Walking and turning on command

One second of fly time from the same start, physics step 10⁻⁴ s:

| Drive (left, right) | Heading change | Distance |
| --- | --- | --- |
| 1.0, 1.0 | +3° | 13.4 mm |
| 0.4, 1.2 | +163° (left) | 7.6 mm |
| 1.2, 0.4 | −145° (right) | 7.5 mm |

The fly walks straight on equal drives and turns hard toward the weaker side. This half of the milestone 1 gate passes.

## Speed

50 ms decisions (500 physics steps each):

| Setup | Decisions per second |
| --- | --- |
| 1 process, no vision | 1.1 |
| 1 process, vision on | 0.5 |
| 8 processes, no vision | 4.8 in total |
| 16 processes, no vision | 5.9 in total |
| Raw MuJoCo `mj_step` on the same model, 1 process (ceiling) | 3.4 |

Profiling one process: MuJoCo's own stepping is about 1 ms of each 2.5 ms step. The rest is FlyGym's Python: each step builds the full observation twice and calls an extra `mj_forward`. A lean loop that sets the CPG targets and steps MuJoCo in C could get each process close to the 3.4 ceiling, about 3× faster, but no further on this model and timestep.

The plan's early warning is under 100 decisions per second; this PC gives about 6 today and perhaps 20–30 with a lean loop. The brain is no longer the bottleneck: it ran about 430 decisions per second for 16 brains on Doom.

## What it costs

Fly time per second of wall time is a fairer measure: about 0.3× real time across 16 processes today, perhaps 1× with a lean loop. A Doom-sized Stage A generation (32 members, 2 episodes of 10 s of fly time) is 640 s of fly time:

| Setup | One generation | 60 generations |
| --- | --- | --- |
| Stock FlyGym, 16 processes | about 35 min | about 35 h |
| Lean loop, 16 processes (estimate) | about 10 min | about 10 h |

The lean loop plus the plan's fallbacks (100 ms decisions, shorter episodes, a simple arena) keeps Stage A on T1 to an overnight run on this PC. A cloud machine with many cores would scale this almost linearly, since every process is independent.

## The lean loop, measured

`python/body/worker.py` sets the CPG's joint targets and calls `mujoco.mj_step` directly, and renders the eyes once per decision rather than every 2 ms. Over one second of fly time it walks within a few degrees and a few tenths of a millimetre of FlyGym's own controller (the stumbling and retraction reflexes are left out; `--exact` keeps them). Updating the CPG less often than every physics step buys no speed and drifts (+25° on a straight walk with a 1 ms update), so it updates every step.

`flyplay body-speed`, 40 decisions of 50 ms on random drives, vision on:

| Flies (one process each) | Decisions per second in total | Fly time per second |
| --- | --- | --- |
| 1 | 3.4 | 0.17× |
| 8 | 13.9 | 0.69× |
| 16 | 14.8 | 0.74× |

That is 2.5 times stock FlyGym's 5.9 without vision. It stops scaling at 8 processes, likely the CPU's physical cores. No fly flipped. Milestone 1's gate passes: the fly walks and turns on command from Rust, and the rate is measured. A Doom-sized Stage A generation (640 s of fly time) now takes about 15 minutes.
