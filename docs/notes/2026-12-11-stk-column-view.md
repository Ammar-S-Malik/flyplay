# SuperTuxKart: a richer view laid over the eye's columns barely helps

A follow-up to [the ten-track round](2026-12-11-stk-many-tracks.md), whose 32 × 32 grey image
went to the photoreceptors in a scrambled order (by root id). The question: does a sharper, colour
image laid out the way the fly's eye is make the steering easier to read and to learn?

## Setup

- **Column view.** FlyWire's `column_assignment.csv.gz` places R7 and R8 (about 600 per eye) and
  the lamina and medulla types on the eye's columns, but not R1-6. `python/stk/r16_columns.py`
  places each R1-6 cell at the column of its strongest L1/L2/L3 target (6,672 of 8,456 placed;
  `data/flywire/r16_columns.csv`). The game image, 64 × 48 in colour, is laid over each eye's
  columns, front of each eye at the centre of the frame: R7 reads blue, R8 green, R1-6 brightness.
  9,201 photoreceptors are fed; the frame covers about 40% of each eye's columns.
  (`crates/vision`, `VisionConfig.columns`; `configs/stk-columns.toml`, grey in
  `stk-columns-grey.toml`. The worker sends the view with `--view rgb64x48`.)
- **Everything else as the ten-track round:** same tracks and seeds, gain 2, linear readout over
  the 1,305 descending neurons, 8 DAgger rounds of 40 races, best round by validation distance.
  Script: `scripts/stk/columns.sh`.

## Results

Offline probe (ridge to the expert's steering; R² on unseen episodes; brake as AUC):

| Features | Training tracks | Held-out tracks | Brake AUC |
| --- | --- | --- | --- |
| Pixels, 32 × 24 colour | 0.254 | −0.45 | 0.86 |
| Real graph, colour | 0.231 | −3.9 | 0.85 |
| Real graph, grey | 0.214 | −5.2 | 0.86 |
| Random-1, colour | 0.218 | −16 | 0.85 |
| *Scrambled 32 × 32 grey, for comparison* | | | |
| Pixels / real graph / random-1 | 0.13 / 0.18 / −0.04 | | |

The comparison rows come from a different recording of the same seeds (the runs don't repeat
frame for frame), so they're close, not exact.

DAgger, validation metres by round:

| Round | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Real graph | 126 | 137 | 180 | 190 | 189 | **204** | 192 | 137 | 136 |
| Random-1 | 219 | **231** | 203 | 189 | 199 | 195 | 193 | 199 | 183 |

Scored with each graph's best round, metres per 60 s race:

| Graph | Fresh races, training tracks | Held-out tracks | Black screen |
| --- | --- | --- | --- |
| Real graph | 209 ± 26 | 58 ± 8 | 76 ± 33 |
| Random-1 | 183 ± 29 | 68 ± 12 | 90 ± 35 |
| *Scrambled 32 × 32 grey, for comparison* | | | |
| Real graph | 197 ± 26 | 69 ± 17 | 64 ± 26 |
| Random-1 | 183 ± 40 | 158 ± 27 | 112 ± 35 |

The real graph's best races reach 790 m (ravenbridge_mansion); random-1 had two over 800 m. By
track the real graph ranges from 106 m (minigolf) to 430 m (ravenbridge_mansion).

## What it means

- **The image got better; the brain didn't.** Every probe row rose, the pixels most, so the gain
  is in the image. The real graph is no better than the pixels or random-1, and colour adds little
  over grey.
- **Driving is unchanged.** 209 against 197 m on training tracks, within the intervals, and on
  held-out tracks every graph still drives no further than with a black screen.
- **This points at the model's physiology, not its input.** With one time constant for every
  neuron and guessed synapse strengths, the optic lobe can't compute motion or edges, and the real
  wiring acts as a random reservoir. The next step tests that directly with a trained optic lobe
  (flyvis, Lappalainen et al. 2024): see the flyvis note.
