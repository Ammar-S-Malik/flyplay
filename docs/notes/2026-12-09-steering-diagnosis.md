# Why the untrained brain doesn't steer (2026-12-09)

Real FlyWire graph (release 783, 139,255 neurons, 3,732,460 edges at ≥5 synapses), config `configs/real.toml`, untrained: every cell type has the same gain, threshold 0, tau 5, inputs normalised. Rerun with `flyplay diagnose` and `flyplay decode`.

## Findings

1. **The path is short.** DNa01 and DNa02, left and right, are 3 synapses from the photoreceptors, along excitatory-only paths.
2. **At gain 1 the signal fades by hop.** Input normalisation makes each neuron a weighted average of its inputs, and most are silent, so the mean rate falls 3–4× per synapse (0.017 → 0.006 → 0.0014 → 0.0005). The steering difference peaks near 0.00003, against a turn threshold of 0.01.
3. **Food direction does reach the steering neurons, but only briefly.** With an image held still, DNa01/DNa02 first respond on the food's side (gain 2, tick 9: food left gives L/R 0.0185 / 0.0061; food right gives 0.0024 / 0.0170). A slower recurrent wave then takes over and settles into a pattern that is the same for every image, with the left neurons about 1.5–2× the right. At gain 4 the side-specific response lasts about 3 ticks.
4. **Activity is stable under constant input.** It settles within about 5 ticks (drift under 0.5% over the last 10). The probe's "not settled" came from the scene changing each game.

## Decoding test

600 images per set, 10 ticks each on a fresh brain, ridge decoder, 20% held-out test. Chance is 50%. One random-graph seed.

| | Real graph | Degree-matched random |
| --- | --- | --- |
| Clean images, all 1,305 DNs | 100% at every gain | 100% at every gain |
| Clean images, 4 steering neurons | **100%** at every gain | 53–63% |
| Clean images, fixed L−R rule | 97% (gain 1), 100% (gain 2), 48% (gain ≥4) | 48–55% |
| Game frames, all DNs | 72–80% | 68–87% |
| Game frames, 4 steering neurons | 52–63% | 52% |
| Game frames, fixed L−R rule | 47–57% | 48–52% |

Raw pixels decode clean images at 100% but game frames at only 58%: a linear decoder on pixels doesn't generalise across food positions among walls and body, so it isn't a ceiling for game frames.

## What this means

- The information is there. On clean images, the real DNa01/DNa02 carry food side perfectly, with the ipsilateral sign the literature predicts, while the same four neurons in a random graph barely do. This is the first real-versus-random difference, though on a toy stimulus, untrained, with one control seed.
- The game is the hard case. The brain is never reset during a game, so the steering neurons sit in the slow, image-independent state, which is why the snake drives straight.
- Game frames are harder for every feature set: walls and body also differ left to right.

## Options

1. Read the change, not the level: compare steering activity with a slow running baseline, so the fast side-specific response drives turns. Tried below.
2. Add adaptation to the neuron model so sustained recurrent activity fades (one extra per-type parameter).
3. Make photoreceptors respond to change in brightness rather than brightness itself, as fly photoreceptors largely do.
4. Let Stage A tune per-type gains, with the readout's bias as a free parameter, and score it on game play.

## Follow-up: change-based readout in real games

The readout gained `baseline_ticks`: it subtracts a running average of the left-minus-right difference and turns on what is left. 64 games per row on training layouts A–J, uniform gain, everything else as in `configs/real.toml`.

| Setting | Food per game | Ticks survived | Turns L / straight / R |
| --- | --- | --- | --- |
| Random moves | 0.19 ± 0.11 | 28 | 32 / 36 / 32% |
| Level readout, gain 1–2 | 0.03 | 7 | always straight |
| Level readout, gain 4–8 | 0.02–0.03 | 125–130 (circling until timeout) | 97–99% left |
| Change readout, gain 2, any baseline, threshold 0.01 | 0.03 | 7 | always straight |
| Change readout, gain 8, baseline 5, threshold 0.01 | 0.09 ± 0.08 | 55 | 44 / 19 / 37% |
| Change readout, gain 8, baseline 15, threshold 0.01 | 0.09 ± 0.07 | 108 | 58 / 12 / 30% |
| Change readout, gain 2, baseline 5, threshold 0.0003 | 0.09 ± 0.07 | 65 | 55 / 33 / 12% |
| **Change readout, gain 4, baseline 5, threshold 0.0003** | **0.16 ± 0.10** | 74 | 62 / 12 / 25% |

- The change readout ends the stuck turning: the snake turns both ways and survives 2–10× longer.
- It does not seek food. The best setting eats about 0.002 food per tick against random's 0.007, and its food per game is within random's interval. The Snake gate (beat random moves) is not passed.
- A left lean remains in every setting.
- Not yet run: the best setting over 256 games, on the random-wiring control, and on held-out layouts.
