# Doom baselines before training (2026-12-10)

Health gathering, 128 episodes per row, the same episode seeds for every row (`run.seed = 0`, 16 games per batch), frame skip 4, every turn also walks forward. Medkits per episode are shown with 95% intervals.

```powershell
.\target\release\flyplay play --config configs/doom.toml --random --games 128
.\target\release\flyplay play --config configs/doom.toml --games 128
.\target\release\flyplay play --config configs/doom-turning.toml --graph data/<graph>.bin --games 128
```

Control graphs come from `flyplay control --kind random` (degree-matched random) and `--kind type-shuffle`, seeds 1 to 5. The mirror rows set `mirror = true` in `[doom]`, which flips every image left to right.

## Simple baselines

| Policy | Medkits | Decisions survived | Turns L / S / R |
| --- | --- | --- | --- |
| Random moves | 0.98 ± 0.18 | 114 | 33 / 34 / 34% |
| Always forward (untrained fly, gain 1, any graph) | 0.46 ± 0.10 | 103 | 0 / 100 / 0% |

At gain 1 with threshold 0.01 the steering signal never crosses the threshold, so the real graph and both control graphs walk straight and give identical games. That setting cannot compare wiring.

## A fly that turns: real wiring against controls

`configs/doom-turning.toml` uses the best untrained setting from Snake: gain 4 and the change-based readout (threshold 0.0003, 5-tick baseline). It was chosen on Snake and applied to Doom unchanged; nothing was tuned on Doom.

| Graph | Medkits | Decisions survived | Turns L / S / R |
| --- | --- | --- | --- |
| **FlyWire** | **6.05 ± 0.78** | 228 | 51 / 11 / 38% |
| Random, seed 1 | 1.66 ± 0.28 | 128 | 49 / 7 / 44% |
| Random, seed 2 | 4.04 ± 0.44 | 180 | 35 / 6 / 60% |
| Random, seed 3 | 2.82 ± 0.32 | 153 | 45 / 5 / 50% |
| Random, seed 4 | 4.52 ± 0.51 | 189 | 38 / 5 / 57% |
| Random, seed 5 | 2.32 ± 0.26 | 140 | 39 / 8 / 53% |
| Type shuffle, seed 1 | 2.59 ± 0.25 | 147 | 5 / 68 / 27% |
| Type shuffle, seed 2 | 4.18 ± 0.36 | 186 | 17 / 38 / 44% |
| Type shuffle, seed 3 | 2.85 ± 0.35 | 156 | 43 / 40 / 16% |
| Type shuffle, seed 4 | 2.25 ± 0.29 | 139 | 15 / 58 / 27% |
| Type shuffle, seed 5 | 3.69 ± 0.40 | 172 | 50 / 25 / 26% |

- Every graph beats random moves once it turns, so turning while walking is itself worth something here.
- The real connectome scores highest of the 11 graphs. The 10 controls average 3.09 (standard deviation 0.96 across graphs; random 3.07, shuffle 3.11). The real graph sits 3.1 standard deviations above them: one-sided p ≈ 0.008 against the controls' spread (t test with 9 degrees of freedom), or p = 1/11 ≈ 0.09 from its rank alone.
- Control graphs vary a lot from seed to seed (1.66 to 4.52), so a single control seed can mislead. Seed 1 alone would have overstated the gap.
- 3 of the real fly's 128 episodes lasted to the timeout; no control episode did.

## Mirror test: does steering follow what the fly sees?

| Graph | Normal | Mirrored | Turns L / S / R, mirrored |
| --- | --- | --- | --- |
| **FlyWire** | **6.05 ± 0.78** | **1.73 ± 0.29** | 54 / 8 / 38% |
| Random, seed 2 | 4.04 ± 0.44 | 4.09 ± 0.42 | 35 / 5 / 60% |
| Type shuffle, seed 1 | 2.59 ± 0.25 | 2.55 ± 0.24 | 3 / 72 / 25% |
| Type shuffle, seed 2 | 4.18 ± 0.36 | 3.88 ± 0.37 | 13 / 47 / 40% |

- **Mirroring the images drops the real fly from 6.05 to 1.73 medkits**, below most controls, while it turns about as often as before. Its steering depends on which side things appear: it turns toward medkits, and with flipped images it turns away.
- **Mirroring does not change the controls.** Their scores come from motor habits (random seed 2 curves right 60% of the time; shuffle seed 1 mostly walks straight), not from what they see.
- So the real connectome, untrained, steers toward medkits from vision. None of the tested controls do.

## Caveats

- One readout setting, chosen on Snake. Others may change the ranking, though choosing on Snake means no Doom tuning favoured the real graph.
- One set of episode seeds. The mirror test covers 3 of the 10 controls.
- This sits oddly with the decode test ([notes](2026-12-09-doom-vision.md)), where the four steering neurons read medkit side from single held frames at only 55–62%. The change-based readout uses how the signal moves from tick to tick in a moving view, which a held frame cannot show.

## For Stage A

Stage A must beat the turning fly's 6.05, not just random moves' 0.98: evolution has to improve on what the untrained wiring already does. Controls should be evolved with the same budget from several seeds, because they differ so much before training.
