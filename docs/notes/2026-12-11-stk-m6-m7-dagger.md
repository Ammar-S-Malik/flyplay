# SuperTuxKart milestones 6 and 7: a trained readout drives, but not because of the wiring

Plan v2, milestones 6 and 7, run on this PC at the light load (8 game workers, 6 brain threads,
below-normal priority). Milestone 7 is the reduced version: one seed per graph and two control
graphs, not the rented machine's 3 seeds and 12 controls.

## Method

The connectome is frozen at gain 2 with photoreceptor input (route a, from
[milestone 5](2026-12-11-stk-m5-probe.md)). A linear readout over the 1,305 descending neurons
(each one's rate and its change since the last decision) sets steer, accelerator and brake, fitted
by ridge regression to the centre-line expert's actions (`python/stk/fit_readout.py`,
`flyplay drive`).

- **Round 0:** fit on milestone 5's recording of the expert driving the three training tracks.
- **Rounds 1–14 (DAgger):** the fly drives 24 training races of 30 s with the current readout;
  in rounds 1 and 2 the expert takes over half, then a quarter, of the decisions. Every state is
  labelled with the expert's action, added to all earlier data, and the readout refitted.
- **Selection:** each round is scored in game on 32 validation races of 60 s (seeds 600,000 up),
  and the best round is kept. It's never picked on offline fit.
- **Scoring:** the kept readout drives 128 fresh races (seeds 500,000 up, the same seeds as
  Stage A's evaluation) on the training tracks, 64 on the held-out tracks
  (`cornfield_crossing`, `snowmountain`), 64 with a black screen, and for the real graph 64 with
  mirrored images. 60 s each; an episode ends after 5 s without progress.
- The same pipeline, seeds and budget for the real graph and two controls: random-1 (a random
  graph) and shuffle-1 (cell types shuffled), both from milestone 3.

Commands: `scripts/stk/m6-dagger.sh NAME GRAPH GAIN ROUNDS` and `scripts/stk/m7-reduced.sh`, run through `scripts/gentle.sh`; outputs under `results/`.

## DAgger works

Mean metres on the validation races, by round:

| Round | 0 | 2 | 4 | 6 | 8 | 10 | 12 | 14 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Real graph | 115 | 203 | 277 | 402 | 459 | 359 | **477** | 462 |
| Random-1 | 178 | 178 | 430 | 419 | 447 | 447 | **562** | 511 |
| Shuffle-1 | 101 | 215 | 198 | 335 | 338 | 462 | 477 | **513** |

Pure imitation (round 0) drives about as far as the untrained fly did. Every graph more than
triples its distance once DAgger adds the states the fly drives into. Offline fit went the other
way: the real graph's steering R² on its own validation episodes fell from 0.31 to 0.14 over the
same rounds, as FalinX found. Fitting the expert on more varied states is harder, but driving
improves.

## The table

Metres per 60 s race, mean ± 95% interval:

| Graph | Fresh races, training tracks | Held-out tracks | Black screen | Mirrored |
| --- | --- | --- | --- | --- |
| Real graph | 440 ± 39 | 61 ± 10 | 66 ± 11 | 53 ± 7 |
| Random-1 | **516 ± 45** | 91 ± 9 | 26 ± 6 | |
| Shuffle-1 | 468 ± 37 | 96 ± 24 | 17 ± 2 | |
| *Earlier rows* | | | | |
| Untrained real graph (milestone 3) | 129 | 75 | | |
| Stage A, real graph, evolved gains | 124 | 112 | | |
| Stage A, random-1, evolved gains | 197 | | | |
| Expert, 60 s (milestone 5, one race per track) | 861–995 | 841–872 | | |

Laps completed on the fresh races (lap lengths: lighthouse 880 m, zengarden 710 m, hacienda
1,167 m):

| Graph | lighthouse | zengarden | hacienda | Best race |
| --- | --- | --- | --- | --- |
| Real graph | 0 / 43 | 0 / 42 | 0 / 43 | 828 m |
| Random-1 | 6 / 43 | 0 / 42 | 1 / 43 | 1,216 m |
| Shuffle-1 | 0 / 43 | 0 / 42 | 0 / 43 | 810 m |

By track, the real graph averages 495 m on lighthouse, 228 m on zengarden and 591 m on hacienda.

## What it means

- **Milestone 6's gate passes in part.** The trained real fly drives 440 m per race, 2.2 times
  the best earlier row (197 m) and 3.4 times its untrained self. It doesn't complete a lap,
  though, so the second half of the gate (a lap in a fifth of races on one track) fails. Random-1
  is the only graph that laps at all (6 of 43 on lighthouse).
- **It drives by looking.** A black screen drops every graph to 17–66 m, and mirrored images drop
  the real fly to 53 m. Steering follows the image, not a memorised routine. (The real graph keeps
  more distance blind than the controls, 66 against 17–26 m. Its readout probably keeps some
  default steering from internal activity; it's not evidence of anything more.)
- **Claim 1 fails again on this budget: the real wiring isn't better.** Random-1 drives further
  than the real graph (516 against 440 m, intervals barely touching) and shuffle-1 is level with
  it (468). This matches milestone 5's probe, Stage A and the other projects (fly-hero,
  bpu-null-wiring): with a trained readout, a big recurrent network of almost any wiring works as
  a feature bank. One seed per graph can't rank them finely, but there's no sign of a real-wiring
  advantage to chase.
- **Nothing carries over to new tracks.** On the held-out tracks every graph drops to 61–96 m,
  below the untrained fly (75 m) for the real graph. With three training tracks, the readout
  learns those tracks' scenery, not the road. Milestone 5 predicted this offline (negative R² on
  held-out tracks for every feature set).

## Not done

- **The pixels row** (the same readout on the raw image, no brain). `flyplay drive` reads only
  neurons so far; milestone 5's probe had pixels about level with the brains offline.
- **3 seeds per graph and the other 10 control graphs.** That is the rented machine's job, if the
  table is still worth filling in.
- **Videos** of the trained readout, which `flyplay watch` doesn't drive yet.

## Next

The held-out collapse is the problem that matters for a demo and for any claim. The obvious fix
is more training tracks: SuperTuxKart ships about 20, and three is very few for a linear readout
on a 32 × 32 view. That's a revision of the track split, and it should come before the rented
machine's seeds and controls.
