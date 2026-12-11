# SuperTuxKart: ten training tracks don't make the readout carry over

A revision after [milestones 6 and 7](2026-12-11-stk-m6-m7-dagger.md), where every graph trained
on three tracks collapsed on held-out tracks (61–96 m). The question: does training on more tracks
give a readout that drives on tracks it never saw?

## Setup

- **Tracks.** The expert drove all 22 race tracks for 60 s. Fourteen are drivable by it (600 m or
  more); the other six (candela_city, cocoa_temple, gran_paradiso_island, olivermath,
  stk_enterprise, volcano_island) defeat its centre-line pursuit, and three (alien_signal, mines,
  pumpkin_park) wouldn't load. Training: abyss, black_forest, hacienda, lighthouse, minigolf,
  ravenbridge_mansion, scotland, snowtuxpeak, xr591, zengarden. Held out: cornfield_crossing,
  fortmagma, sandtrack, snowmountain (`configs/stk-many.toml`).
- **Everything else as before:** real graph at gain 2, photoreceptor input, linear readout over
  the 1,305 descending neurons; expert recording (16 episodes per training track, 8 per held-out
  track), 14 DAgger rounds of 40 races, best round by distance on 40 validation races; the same
  for random-1. `python/stk/fit_readout.py` now streams episodes through summed statistics, so its
  memory no longer grows with the data. Script: `scripts/stk/many-tracks.sh`.

## Results

Offline probe (ridge to the expert's steering, R² on unseen episodes):

| Features | Training tracks | Held-out tracks |
| --- | --- | --- |
| Pixels | 0.13 | −0.20 |
| Real graph | 0.18 | −0.91 |
| Random-1 | −0.04 | −2.28 |

With three tracks these were 0.32, 0.37 and 0.29. A single linear map fits ten tracks much worse.

DAgger, validation metres by round:

| Round | 0 | 1 | 2 | 4 | 6 | 8 | 10 | 12 | 14 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Real graph | 117 | 159 | 195 | **203** | 121 | 120 | — | — | 113 |
| Random-1 | — | 188 | 217 | 190 | 189 | 171 | **219** | 198 | — |

The real graph peaked at round 4, then fell back as later rounds' data made the fit worse
(its validation steering R² went from 0.20 to below zero). Random-1 stayed flat around 170–220.

Scored with each graph's best round, metres per 60 s race:

| Graph | Fresh races, training tracks | Held-out tracks | Black screen |
| --- | --- | --- | --- |
| Real graph | 197 ± 26 | 69 ± 17 | 64 ± 26 |
| Random-1 | 183 ± 40 | 158 ± 27 | 112 ± 35 |
| *Three-track training, for comparison* | | | |
| Real graph | 440 ± 39 | 61 ± 10 | 66 ± 11 |
| Random-1 | 516 ± 45 | 91 ± 9 | 26 ± 6 |

By track, the real graph ranges from 85 m (scotland) to 463 m (ravenbridge_mansion) on training
tracks, and 38–114 m on held-out tracks.

## What it means

- **More tracks didn't buy transfer; they cost driving.** The real graph's held-out score stayed
  at the level of a black screen (69 against 64 m), and its training-track score fell from 440 to
  197 m. Random-1's held-out 158 m looks better, but its blind row is 112 m and its gain is mostly
  one track (sandtrack, 340 m), so it isn't evidence of reading the road either.
- **The bottleneck is the representation, not the amount of data.** A linear readout on the
  descending neurons' response to a 32 × 32 grey image can learn three tracks' scenery well enough
  to drive 440 m, but can't find a road-following rule that holds across ten. The pixels do no
  better offline (R² 0.13), so the brain isn't throwing away something the image has: the image
  and the linear map are too poor together.
- **Claim 1 stays where milestone 7 left it:** no sign that the real wiring helps.

## Options from here (the user's call)

1. **A richer view.** A bigger image (64 × 64 or the 128 × 96 render), or colour, through the
   photoreceptor taps the retina already has. It's cheap to try and the most likely to matter.
2. **Input routes (b) and (c)** from the plan: lamina, or visual projection neurons (engineered),
   which other projects needed once the photoreceptor route ran dry.
3. **A non-linear readout** (small MLP), labelled as such. More capacity, less claim that the brain
   does the work.
4. **Accept the three-track result for the demo** (440 m, no laps), and write up the science as
   negative: trained readouts work on any wiring, and nothing carries over to new tracks.
