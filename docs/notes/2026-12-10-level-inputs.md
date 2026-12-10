# Engineered inputs for the Doom room: what the untrained connectome does with them (2026-12-10)

The no-training route of the former Doom-level plan (now parked: [plan.md](../plan.md#parked-work)): the simulator tells the brain where a medkit or a wall is, through the visual cell types that carry that information in real flies, and the untrained FlyWire connectome (release 783) turns it into descending commands. These probes run the brain alone, no body. Rerun with:

```powershell
.\target\release\flyplay target-probe --types LC10a,LC10d --amp 0.3
.\target\release\flyplay drive-probe --types LPLC1,LPLC2,LC4,LC10a --read MDN,DNp01,DNa02
.\target\release\flyplay upstream --type MDN
```

Both probes compare the same brain with and without the input, after a 100-tick warm-up. Add `--config` with a copy of `configs/body.toml` at another `gain` to repeat the gain comparison.

## Gain: 4.0 spreads everything, 1.5 stays specific

`configs/body.toml` runs the brain at gain 4.0, tuned for pixel Doom. With no input, every descending neuron is silent (rates around 1e-9).

| Gain | Any sustained input | LC10a on one side → DNa01/02, left − right |
| --- | --- | --- |
| 4.0 | Within 10 ticks drives MDN, the giant fiber and DNa02 alike, whatever was stimulated | +0.13 / −0.10 at tick 5; by tick 10 both sides drift to "steer left" |
| 2.0 | Spreads by tick 20 | +0.006 / −0.005, drifting by tick 10 |
| 1.75 | Runs away by tick 20 | +0.005 / −0.004, then drifts |
| **1.5** | **Stays specific for 20 ticks** | **+0.0035 / −0.0031, steady** |
| 1.0 | Specific, smaller | +0.0016 / −0.0015, steady |

- **The left drift is runaway activity.** The "left bias" in [the T1 notes](2026-12-10-body-t1.md) and the drift at gain 4 both look like activity spreading through the whole brain, reaching the left steering neurons more than the right.
- **The room uses gain 1.5** with a level-based readout (the left − right difference itself, offset by each brain's own difference at the end of the warm-up), since the response to a target is sustained rather than a transient.

## What drives what, at gain 1.5 (amp 0.3, both sides unless noted)

| Input | MDN (backing) | DNp01 (giant fiber) | DNa02 (steering) |
| --- | --- | --- | --- |
| LC10a, one side (target) | 0 | 0 | ±0.003 toward that side |
| LC10a, both sides | 0 | 0 | +0.010, equal on both sides |
| LPLC1 (looming, collisions) | +0.0002–0.0003 | +0.0003 | +0.0003, rising to +0.0014 by tick 20 |
| LC16 | +0.00005 | 0 | +0.00002 |
| LPLC2, LC4 (looming) | small | large and fast at every gain (+0.02–0.15) | small |
| JO-A, JO-B (antennal touch) | 0 | +0.008–0.010 | 0 |

At gain 1.0, MDN's own direct inputs (LAL160, DNpe023, LAL162, PS183) drive it cleanly (+0.006–0.015), but injecting there would be close to scripting the behavior.

- **Escape works untrained.** LC4 and LPLC2 are the giant fiber's two largest inputs in the connectome (`flyplay upstream --type DNp01`: LC4 +3080, LPLC2 +1177, then JO-A and DNp70), and driving them fires it within 2 ticks.
- **Backing is the weak one.** MDN's inputs are mostly LAL neurons and ascending neurons, with no visual type directly upstream. LPLC1 is the best visual route found; its effect on MDN is small, and it also raises the steering neurons on both sides. LC16, reported to drive backward walking in flies, barely reaches MDN in this model.
- **The medkit input doesn't trigger backing:** LC10a leaves MDN at zero, so medkits and walls don't interfere.

## Closed loop, before the gain change (gain 4.0, change-based readout)

- **One pillar 10 mm ahead, 4 mm to the side (16 episodes):** with LC10a and LC10d driven on the pillar's side, the fly came to 1.4 mm from it on either side. Mirrored, 8 mm. Walking straight, 3.8 mm (an earlier check). Steering was hard: mean strength 0.8–0.9.
- **MAP01's start room, 3 respawning medkits (32 episodes of 10 s):** 0.06 medkits per episode, 24 flies flipped over at walls, upright for 6.1 s on average. Walking straight: 0.06 medkits, 25 flipped, upright for 4.0 s. Walls decide the score, which is why backing comes before the full table.
