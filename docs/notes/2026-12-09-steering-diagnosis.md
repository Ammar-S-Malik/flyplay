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

1. Read the change, not the level: compare steering activity with a slow running baseline, so the fast side-specific response drives turns.
2. Add adaptation to the neuron model so sustained recurrent activity fades (one extra per-type parameter).
3. Make photoreceptors respond to change in brightness rather than brightness itself, as fly photoreceptors largely do.
4. Let Stage A tune per-type gains, with the readout's bias as a free parameter, and score it on game play.
