# flyplay

Can the wiring diagram of a fruit fly's brain drive a kart?

This project simulated the whole FlyWire connectome (release 783: 139,255 neurons, 3.7 million connections) as a
spiking network on a GPU, fed it the view from SuperTuxKart through the fly's own eyes, and read steering out of
its descending neurons. The brain stayed frozen; only small pieces around it were trained, following
[the plan](docs/plan.md) ([original PDF](docs/FlyWirePlan.pdf)).

**Result: it doesn't drive, and the reason is now clear.** Untrained, it doesn't steer at all. With a readout
trained by reinforcement learning, it manages about one lap in three minutes, and the same brain with shuffled
wiring does nearly as well. Linear probes over every neuron show why: information about the road reaches the
optic lobe but stops there. No neurons in the central brain or among the descending neurons carry it, at any
input tried. The same training on raw pixels drives three laps. The project stopped at that point (2026-12-12).

**Next: a flapping game.** The same frozen brain moves to a one-button game in the Flappy Bird genre, where the
only thing that matters is whether the next gap is above or below the fly. The goal is to beat
[FlappyFly](https://github.com/baltap/FlappyFly)'s average of 36.6 pipes per life on the same rules. See
[the plan](docs/flap-plan.md). Step A is done ([results](docs/flap.md)): the game and eye view are
ready, and the untrained brain doesn't play (0.03 pillars per life by DNg02 alone). Step B is done too: developing
the brain (a target firing rate per cell class) carries the gap's height out of the optic lobe, and FlyWire's optic lobe
outputs keep more of it than shuffled wiring (probe R² 0.60 against 0.40). Step C, the trained readouts, has its
first win: a readout of the developed FlyWire brain's eye averages **52.2 pillars per life on the training layouts
and 39.9 on unseen ones**, beating FlappyFly's 36.6 and 34.8 (one seed so far; it scores 0 blinded). Read from the
optic lobe outputs instead, FlyWire learns faster than shuffled wiring but averages only 4 to 15.

## Contents

- [The model](#the-model)
- [What was tested](#what-was-tested)
- [Conclusion](#conclusion)
- [What it would take to go further](#what-it-would-take-to-go-further)
- [Repository layout](#repository-layout)
- [Setup and reproducing](#setup-and-reproducing)
- [Earlier work](#earlier-work)

## The model

All in [python/flybrain](python/flybrain).

- **Connectome** ([connectome.py](python/flybrain/connectome.py)): FlyWire 783 as a signed matrix. Weight =
  synapse count, negative where the presynaptic neuron's predicted transmitter is GABA or glutamate (as in Shiu
  et al. 2024). `shuffled(seed)` builds the control: postsynaptic ends permuted, so every neuron keeps its
  number of inputs and outputs but the wiring is random.
- **Neurons** ([lif.py](python/flybrain/lif.py)): Shiu et al.'s leaky integrate-and-fire model with their
  parameters: 0.1 ms steps, 1.8 ms synaptic delay, 20 ms membrane time constant, Poisson input. Batched on the GPU
  with a sparse matrix and CUDA graphs, it runs one brain step in about 0.23 ms, or 8 brains in about 1.15 ms, on an
  RTX 5060.
- **Eyes** ([eyes.py](python/flybrain/eyes.py)): the left half of the frame goes to the left eye and the right
  half to the right, through FlyWire's map of the eye's ~790 columns. Each input neuron fires in proportion to
  edge strength and frame-to-frame change at its column. The input can be the photoreceptors (R1-6, R7, R8),
  lamina (L1, L2) or the motion detectors T4/T5 directly.
- **Readout** ([readout.py](python/flybrain/readout.py), [phase2/ppo.py](python/flybrain/phase2/ppo.py)): the
  steering neurons DNa02 in phase 1, then all 1,305 descending neurons pooled by cell type and side (about 950
  groups) in phase 2.
- **Game** ([stkenv.py](python/flybrain/stkenv.py)): SuperTuxKart through pystk2, one race per worker
  process, stepped in lock-step with one batched brain. 0.1 s decisions, each getting 20 ms of brain time. A
  stuck kart is rescued after 3 s without progress. A scripted centre-line driver (the "expert") gives the right
  steering for any state.
- **Control:** every claim was checked against shuffled wiring. For phase 2 its weights were doubled, so its
  descending neurons fire about as much as FlyWire's (about 37 vs 53 Hz). At normal weights they stay silent.

## What was tested

### Phase 1: does the untrained brain steer? No ([docs/phase1.md](docs/phase1.md))

The plan's first test: road-edge contrast on one eye, fed into the frozen brain, should move DNa02 so the kart
turns away from walls.

- **Stripes on one eye (open loop):** with T4/T5 driven at 10 to 20 Hz, FlyWire carries the signal to DNa02 and
  shuffled wiring doesn't. Right-eye stripes raise the right DNa02 from 22 to 126 Hz. But the stimulated side wins,
  which reads as a turn *toward* the contrast. The left DNa02 sits near 300 Hz whenever the eyes see anything, a
  fixed left bias that DNa02's own (symmetric) inputs don't explain.
- **In the game (closed loop):** while the expert drives, the brain's left/right signal has no relation to the
  expert's steering (correlation 0.00 to 0.01). Steering by it, read either way round, does worse than holding the
  wheel straight.

| Driver (lighthouse, zengarden, hacienda; 60 s each) | Net metres |
|---|---|
| Expert | 1,281 |
| Straight ahead | 238 |
| FlyWire, biological reading (T4/T5 / photoreceptor input) | −104 / −57 |
| FlyWire, opposite reading | −154 / −135 |

### Phase 2: does a trained readout drive 3 laps? No ([docs/phase2.md](docs/phase2.md))

A linear readout over the descending neurons picks one of 8 actions (accelerate, half or full left and right,
drift left and right, brake), trained by PPO on progress along the track minus a penalty for rescues. 300 updates
(307,200 decisions) on lighthouse for each of three readouts:

| Readout on | Laps in 180 s, 4 unseen seeds (greedy) | Finished 3 laps | Training races, last 50 updates |
|---|---|---|---|
| Raw pixels (no brain) | 3.00, 2.87, 2.60, 3.00 | 2 of 4 | 802 m |
| FlyWire brain | 1.02, 1.51, 1.05, 1.38 | 0 of 4 | 228 m |
| Shuffled wiring | 0.92, 0.86, 1.14, 0.93 | 0 of 4 | 354 m |

The pixel readout kept improving throughout, so the training works. Neither brain readout improved after its
first 50 updates. FlyWire was slightly ahead in the test races and behind during training: no evidence that its
wiring helps.

### Probes: where does the road signal stop? In the optic lobe ([docs/probes.md](docs/probes.md))

Instead of training a bigger readout, the whole brain was recorded while the expert drove (with random detours,
so the kart is also seen off the centre line). Ridge regressions then tried to predict the expert's steering
from each set of neurons, scored on races they hadn't seen.

| Features (held-out R² for the expert's steering) | FlyWire | Shuffled |
|---|---|---|
| Raw pixels | 0.155 | 0.152 |
| Descending neurons | −0.003 | −0.001 |
| Neurons with ≥20 synapses onto descending neurons | −0.007 | −0.006 |
| Visual projection neurons (the optic lobe's outputs) | −0.004 | −0.004 |
| Whole central brain | −0.008 | −0.013 |

The eyes work: T4/T5 rates follow the motion on their own side (r ≈ 0.65 to 0.69). But only 372 of FlyWire's 7,684
visual projection neurons fire at all, and none follow the road. A sweep of stronger inputs (T4/T5 at 50 and 100
Hz, lamina at 100 Hz, photoreceptors at 150 and 300 Hz) got at most a faint trace through. The best was FlyWire's
visual projection neurons at T4/T5 50 Hz, R² 0.05, against 0 for shuffled wiring. A repeat on new races gave 0.01.

## Conclusion

The plan's bet was that the connectome, frozen and run with generic neuron parameters, already contains a usable
visual-steering pathway, so that training only an encoder and a readout around it would be enough. In this model
that's not the case:

1. **The signal dies between the optic lobe and the central brain.** The eye encoding drives the optic lobe's
   columns, but almost nothing about where the road is reaches the visual projection neurons. Everything
   downstream, including the descending neurons, has nothing to pass on.
2. **No readout can fix that.** Bigger readouts, more neurons, longer averaging and stronger inputs all gave the same
   answer, in FlyWire and in shuffled wiring alike.
3. **FlyWire's wiring never clearly beat the shuffled control.** Its only distinct effect was in phase 1: the
   visual signal reached DNa02 at a low input rate where shuffled wiring stayed silent. That signal didn't help
   steering.

A likely reason: Shiu et al.'s model gives every neuron the same parameters and uses raw synapse counts as
weights. That was enough for their question, whether activating a sensory pathway (such as taste) reaches the
right motor neurons. Extracting where an edge is in a moving scene needs precisely timed processing across many
optic lobe layers. The flyvis work (Lappalainen et al. 2024) showed that such processing only appears in a
connectome model once its cell parameters are trained.

## What it would take to go further

- **Train the neurons, not the wiring:** a gain, threshold and time constant for each of the ~8,000 cell types,
  with the connections kept exactly FlyWire's, as flyvis does for the optic lobe. Training a spiking network this
  size needs surrogate gradients or evolution strategies. It is the only route found where "the fly completes
  races" and "FlyWire's wiring matters" could both end up true. A new project, not a next step; my estimate was
  about a 1 in 5 chance of beating the shuffled control.
- **Bypass the optic lobe:** feed the view straight into the visual projection neurons by their position in the
  eye. A readout would probably then drive, but the brain would be little more than a relay, and shuffled wiring
  would likely do as well.
- **Untested in this project:** other tracks (the plan's phase 3), repeats over random seeds for phase 1's single
  runs, which way each eye's column lattice faces, and the cause of the left DNa02 bias.

## Repository layout

| Path | What's there |
|---|---|
| [docs/plan.md](docs/plan.md) | The plan, adapted to SuperTuxKart ([FlyWirePlan.pdf](docs/FlyWirePlan.pdf) is the original) |
| [docs/flap-plan.md](docs/flap-plan.md) | The next plan: the same brain in a one-button flapping game |
| [docs/flap.md](docs/flap.md) | The flapping game's results so far |
| [python/flybrain/flap](python/flybrain/flap) | The flapping game, the eye ray-caster, the viewer, step A's tests and step B's development and probes |
| [docs/phase1.md](docs/phase1.md), [phase2.md](docs/phase2.md), [probes.md](docs/probes.md) | Full write-ups with every number, method and caveat |
| [python/flybrain](python/flybrain) | The shared model: `connectome.py`, `lif.py`, `eyes.py`, `readout.py`, `stkenv.py` |
| [python/flybrain/phase1](python/flybrain/phase1) | `reflex_open.py` and `analyze_open.py` (stripes), `reflex_drive.py` and `analyze_drive.py` (in the game) |
| [python/flybrain/phase2](python/flybrain/phase2) | `ppo.py`: PPO training and greedy evaluation, for the brain or the pixel baseline |
| [python/flybrain/probes](python/flybrain/probes) | `probe_record.py` (record the brain under the expert), `probe_fit.py` (pooled probes), `probe_single.py` (single-neuron probes) |
| [scripts](scripts) | `phase1-drive.sh`, `phase2.sh`, `probe-sweep.sh` (run the experiments), `gentle.sh` (keeps them at low priority) |
| [legacy/stk-flyvis](legacy/stk-flyvis) | The v1 SuperTuxKart fly and the game bridge reused here (see below) |

Results go to the gitignored `results/` folder: `results/phase1`, `results/phase2` (training logs, readouts,
evaluation races) and `results/probe` (recordings and probe scores).

## Setup and reproducing

Windows, one Python environment, `data/flyvis-env` (Python 3.12, PyTorch 2.11 with CUDA 12.8, pandas, scipy,
pysupertuxkart2). Large inputs live in the gitignored `data/` folder:

- `data/flywire`: FlyWire release 783 tables (`neurons.csv.gz`, `connections_princeton.csv.gz`,
  `classification.csv.gz`, `consolidated_cell_types.csv.gz`, `column_assignment.csv.gz`, `r16_columns.csv`).
  The first load takes about a minute and caches the matrix in `data/brain/flywire783.pt`.
- `data/stk`: SuperTuxKart's Windows DLL pack and assets, set up as in
  [legacy/stk-flyvis/README.md](legacy/stk-flyvis/README.md#setup-windows-this-pc).

Everything runs from the repo root. `scripts/gentle.sh` runs a command at below-normal priority with 6 brain
threads. Keep to 8 game workers at a time: 32 once crashed this PC.

```bash
PY="data/flyvis-env/Scripts/python.exe -I -W ignore"

# Phase 1: stripes on one eye across input rates, then the brain driving in the game
$PY python/flybrain/phase1/reflex_open.py --out results/phase1/sweep --ms 500 --max-rates 2,5,10,20,40,80,150
INPUTS=t4t5 MAXRATE=20 OUT=results/phase1/drive-t4t5-20 scripts/phase1-drive.sh

# Phase 2: PPO for FlyWire, pixels and shuffled wiring (300 updates each), then 3-lap races.
# LIGHT=1 halves the load (4 races, idle priority, idle half the time) at about 4x the time.
LIGHT=1 scripts/phase2.sh

# Probes: record the brain under the expert and fit single-neuron probes; then the input sweep
$PY python/flybrain/probes/probe_record.py --wiring flywire --out results/probe/flywire
$PY python/flybrain/probes/probe_single.py results/probe/flywire
scripts/probe-sweep.sh
scripts/probe-sweep.sh --wiring shuffle0 --gain 2
```

Rough costs on an RTX 5060: phase 2 is about 35 s per training update at full speed (about 3 hours per readout);
one probe recording of 4 races takes about 5 minutes.

## Earlier work

- [legacy/stk-flyvis](legacy/stk-flyvis): FlyPlay v1's working SuperTuxKart fly. A trained, connectome-constrained
  optic lobe (flyvis) with a readout trained against the expert drives laps on its training tracks (about 1,500 m
  per 90 s race; raw pixels with the same training: 589 m). It doesn't use FlyWire's central brain. Routing its
  signal through v1's rate model of the central brain lost it, the same finding as here.
- The rest of v1 (the Rust rate-model brain, Snake, Doom, a parked Mario Kart frontend and every earlier note) is on
  the `archive/flyplay-v1` branch and the `flyplay-v1` tag.

References: Dorkenwald et al. 2024 and Schlegel et al. 2024 (FlyWire); Shiu et al. 2024 (the LIF model);
Lappalainen et al. 2024 (flyvis); Schulman et al. 2017 (PPO).

## Licence

MIT or Apache-2.0, at your option.
