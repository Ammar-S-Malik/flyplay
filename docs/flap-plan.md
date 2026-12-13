# The flapping game: plan

SuperTuxKart turned out to be too hard for this brain (see the [README](../README.md#conclusion)): steering needs
the position of road edges, and that never got past the optic lobe. This plan moves the same frozen FlyWire brain
to a one-button flapping game, in the genre of Flappy Bird. The fly flies right through a row of pillars, each with
a gap. Every 40 ms it chooses one of two actions: flap or glide. Hitting a pillar, the floor or the ceiling ends
the life.

It is a real game with a clear score (pillars passed per life), a single yes/no action instead of eight, and one
quantity that matters: is the next gap above or below the fly?

## Why this game

- **A precedent with numbers.** [FlappyFly](https://github.com/baltap/FlappyFly) (baltap, 2026) put the MaleCNS
  connectome, run with the same Shiu et al. neuron model, into this kind of game. Its best trained fly passes 36.6
  pillars per life on average and scores 0 when blinded. Its findings match ours: decoding the gap's height works
  from the eye (R² 0.73 from lamina activity) but gives about 0 from descending neurons, and "biology only" (the
  wing-power neuron DNg02 alone, with mushroom-body learning) scored 0. Its playing fly reads the eye layers,
  not the central brain. Its repository has no licence, so none of its code is reused here, only ideas and the
  numbers to compare against.
- **The signal is the simplest possible.** The gap is up or down relative to the fly. That lands on dorsal or
  ventral eye columns, the vertical twin of phase 1's left-eye/right-eye test, the one stimulus that FlyWire passed
  on to the descending neurons where shuffled wiring didn't.
- **A biological readout exists.** DNg02 controls wing-stroke amplitude in real flies, so "more DNg02, flap" is
  the natural reading.
- **Light on the PC.** The game is a few tensors, stepped on the GPU alongside the brain. There are no game
  processes, no rendering engine and no 1 GB-per-worker driver load.

## The game ([python/flybrain/flap](../python/flybrain/flap), to be written)

- Our own game, written here: a side view, the fly at a fixed horizontal position, pillars scrolling left. Plain
  shapes (dark pillars, light sky), no borrowed art.
- Batched in PyTorch: N games stepped together on the GPU, one per brain in the batch.
- Physics per 40 ms step: gravity pulls the fly down; a flap sets its upward speed to a fixed value. Settings
  chosen so a scripted player that flaps whenever it is below the gap's centre passes every pillar.
- Difficulty levels: **easy** (wide gaps, small changes in gap height between pillars), **medium** and **hard**.
  FlappyFly's fly passed 36.6 pillars on its training layout and 0.5 at the tighter original setting, so
  difficulty must be a setting from the start.
- Lives are capped at 120 s (3,000 decisions). Score = pillars passed. Layouts come from a seed; test layouts use
  seeds never seen in training.
- A scripted expert (flap when below the next gap's centre, with a little look-ahead) gives the right action for
  any state, for probes and as the ceiling.

## The eyes

- The fly looks forward. The view is rendered from the fly's position: rows are elevation relative to the fly,
  columns are distance ahead, so a gap above the fly falls on the upper part of the view.
- Both eyes see the forward view (each eye its own side of it), through FlyWire's column map in
  [eyes.py](../python/flybrain/eyes.py). Input set and rates as in phase 2 (T4/T5 or photoreceptors).
- **Open question to settle first:** which way is up in the column lattice. eyes.py assumes +v is up but the tables
  don't say (an item left untested in SuperTuxKart). For this game it decides everything, so step A1 tests both
  orientations.

## The brain and the readout

- FlyWire 783, frozen, the LIF model in [lif.py](../python/flybrain/lif.py), 8 brains per batch.
- Each 40 ms decision gets 20 ms of brain time to start (as in phase 2). Step A checks whether the full 40 ms is
  needed.
- Readouts, each paired with a shuffled-wiring version (weights doubled so its descending neurons fire about as
  much, as in phase 2):
  - **DNg02 alone** (biological): flap when its rate is above a threshold set so that, blind, the fly hovers.
  - **All descending neurons**, pooled by type and side, as in phase 2.
  - **Visual projection neurons** (the optic lobe's outputs).
  - **Eye columns** (FlappyFly's "hybrid" readout: it skips the central brain, so it is a reference, not a claim).
  - **Raw pixels** (no brain).
  - **Blind**: only the time since the last flap. Any readout must beat this to show the fly uses its eyes.
- Every readout also gets the time since the last flap (an efference copy), because a good flap rhythm needs it
  and the connectome has no wing circuits to supply it.

## Steps

Every step is checked against shuffled wiring and the blind baseline before moving on.

### A. Untrained brain (about a day)

1. **Open loop:** a bar or gap above vs below the fly, at several input rates. Does DNg02 (or any descending
   neuron type) differ between "gap above" and "gap below" in FlyWire but not in shuffled wiring? Run with both
   lattice orientations.
2. **Closed loop:** DNg02 flies the game, with the hover threshold. Score per life over 30 lives, against the blind
   flapper and random flapping.

### B. Probes before any training (a few hours)

The lesson from SuperTuxKart: measure where the signal goes before spending days training. Record the whole brain
while the expert plays (with random detours so the fly is seen above and below the gap), then fit ridge probes for
the gap's height relative to the fly, on held-out lives:
pixels, eye columns, visual projection neurons, central brain, descending neurons, DNg02. FlyWire and shuffled.

- If descending neurons carry the gap's height (R² clearly above shuffled): go to C with high hopes.
- If, as in FlappyFly and SuperTuxKart, they carry nothing: C still runs, but the expected result is that only the
  eye-column and pixel readouts play, and the write-up says so.

### C. Trained readouts (about 3 hours per readout)

PPO from [phase2/ppo.py](../python/flybrain/phase2/ppo.py), cut down to 2 actions. Reward +1 per pillar, −1 per
crash, plus a small shaping term for distance from the gap's centre. Train each readout above on the easy level,
then test greedily on unseen layouts: 30 lives each, mean and median pillars, 3 seeds per readout (FlappyFly's
seeds varied from 6 to 37 pillars, so one seed proves nothing).

### D. Optional: learning in the brain

FlappyFly's mushroom-body rule: a reward-prediction error drives the dopamine neurons PAM (reward) and PPL1
(punishment), which change Kenyon cell to MBON synapses. Only worth trying if B finds the gap's height in the
central brain, since otherwise the mushroom body has nothing to learn from.

## What counts as success

| Result | Meaning |
|---|---|
| DNg02 alone, untrained, beats blind and shuffled | The connectome itself flies. The headline result, and unlikely. |
| A descending-neuron readout beats shuffled and blind, over 3 seeds | FlyWire's wiring carries the gap's height to the motor neurons. A real positive result. |
| Only eye-column and pixel readouts play | The same finding as SuperTuxKart and FlappyFly, in a second game. Still worth writing up. |

For scale, FlappyFly's best fly scored 36.6 pillars per life (mean) on its own game, with its eye-layer readout.
The numbers aren't directly comparable, since the games differ.

## Keeping the PC comfortable

Everything runs through [scripts/gentle.sh](../scripts/gentle.sh): below-normal priority, 6 brain threads, at most
8 brains per batch and at most 3 GPU jobs at once, with a capped GPU memory fraction. No SuperTuxKart processes
are needed.

## Order of work

1. `flap/game.py`: the batched game, expert, difficulty levels; a test that the expert passes every pillar.
2. `flap/view.py`: the forward view into the eyes, with a picture of the view for checking by eye.
3. Step A (`flap/open_loop.py`, `flap/dng02_fly.py`).
4. Step B (reuse the probe scripts with the flapping game's recorder).
5. Step C (`flap/ppo.py`, adapted from phase 2), then evaluation and a video of the best fly.
6. Write-up in `docs/flap.md` and the README.
