# Phase 1: open-loop visual reflex (2026-12-11)

**Question** ([plan](plan.md), section 5): with no training, does road-edge contrast on one eye, fed into the frozen
FlyWire brain, move the steering descending neurons (DNa02) so as to avoid walls?

**Answer: no.** FlyWire's wiring does carry visual input to DNa02 (shuffled wiring mostly doesn't), but it drives the
left DNa02 near saturation whatever the eyes see. The right DNa02's share follows the stimulated eye, toward the
contrast, not away from it. In the game, DNa02's left/right index has no relation to how the road bends
(correlation with the expert's steering 0.00 to 0.01). Steering by it, read either way, does worse than holding
the wheel straight.

## What was built

All in [python/flybrain](../python/flybrain), running in `data/flyvis-env`:

| File | Role |
|---|---|
| `connectome.py` | FlyWire 783 as a signed matrix: 139,255 neurons, 3,732,460 connections (summed over neuropils), weight = synapse count, negative for GABA and glutamate (Shiu et al. 2024). Cached in `data/brain/`. `shuffled(seed)` is the control: postsynaptic ends permuted, so every neuron keeps its in- and out-degree. |
| `lif.py` | Shiu et al.'s LIF model (their parameters, 0.1 ms Euler steps, 1.8 ms synaptic delay, Poisson input), batched on the GPU with a CSR matrix. About 0.4 ms per step for one brain, 0.15 ms per brain in a batch of 8, on the RTX 5060. |
| `eyes.py` | Puts the frame on the two eyes. The left half goes to the left eye and the right half to the right eye, through FlyWire's column map (about 790 columns per eye). Each input neuron fires at `max_rate × clip(4·edge + 4·change)` from its column's Sobel edge strength and frame-to-frame change. The input populations are photoreceptors (R1-6, R7, R8), lamina (L1, L2) or T4/T5 directly. Which way each eye's column lattice faces isn't in the tables; the left/right tests don't depend on it. |
| `readout.py` | Rates of DNa02, DNg13, DNa01, DNg02, DNg100 and MDN by side. The steering index is (R − L)/(R + L) over DNa02. |
| `phase1/reflex_open.py`, `phase1/analyze_open.py` | Synthetic stimuli: stripes, static or drifting, on one eye or both. Runs FlyWire and 3 shuffled wirings across input rates. |
| `phase1/reflex_drive.py`, `phase1/analyze_drive.py`, [scripts/phase1-drive.sh](../scripts/phase1-drive.sh) | SuperTuxKart closed loop. Each 0.1 s game step gets 20 ms of brain time. Steering = sign × the smoothed DNa02 index, at full throttle. The brain runs under every policy, so the expert's own drive doubles as the in-game open-loop test. |

## Open loop: stripes on one eye

Single runs of 500 ms per stimulus (results/phase1/sweep). "Toward" = index(right-eye stripes) − index(left-eye
stripes): positive means the stimulated side's DNa02 wins, a turn toward the stripes.

| Input | Rate (Hz) | DNa02 mean (Hz) | Toward, static | Toward, drifting | Index, both eyes |
|---|---|---|---|---|---|
| Photoreceptors | ≤ 20 | 0 | 0 | 0 | 0 |
| Photoreceptors | 150 | 135 | +0.45 | +0.22 | −0.61 |
| Lamina | ≤ 20 | 0 | 0 | 0 | 0 |
| Lamina | 150 | 123 | +0.62 | +0.02 | −0.30 |
| T4/T5 | 10 | 150 | +0.46 | +0.66 | −0.66 |
| T4/T5 | 20 | 152 | +0.58 | +0.69 | −0.73 |
| T4/T5 | 150 | 159 | +0.05 | +0.14 | −0.44 |

- With any visual input, the left DNa02 fires near 300 Hz. With T4/T5 at 20 Hz, the right DNa02 goes from 22 Hz
  (stripes on the left eye) to 126 Hz (stripes on the right eye). That's real lateralised signal, toward the contrast.
- Shuffled wirings at T4/T5 10–20 Hz leave DNa02 silent (index 0): the visual signal reaching DNa02 at all
  depends on FlyWire's wiring. At 150 Hz input the shuffled brains respond too, with toward-scores of −1.0 to +1.3
  (DNa02 under 30 Hz), so the high-rate rows can't be told apart from chance.
- Blank grey input leaves the whole brain silent; T4/T5 at 10 Hz activates about 12% of all neurons.
- DNa02's own inputs are symmetric (9,421 vs 9,786 excitatory synapses, about 70% from its own side). The left
  bias comes from upstream activity, not from DNa02's wiring. Not yet explained.

## Closed loop: SuperTuxKart

Lighthouse, zengarden and hacienda, 60 s each (600 decisions), one seed each. Metres are net progress
(negative: circling back over the start); rescues are the 3 s stall resets.

| Condition | T4/T5 at 20 Hz: metres | Rescues | Photoreceptors at 150 Hz: metres | Rescues |
|---|---|---|---|---|
| Expert (centre-line driver) | 1,281 | 0.3 | 1,281 | 0.3 |
| Straight ahead | 238 | 5.0 | 238 | 5.0 |
| FlyWire, biological reading (right DNa02 → right) | −104 | 9.7 | −57 | 9.0 |
| FlyWire, opposite reading | −154 | 10.0 | −135 | 10.0 |
| Shuffled 0, both readings | 238 (silent: drives straight) | 5.0 | −59 / −69 | 9.0 |
| Shuffled 1, both readings | 234 / 219 | 5.3 | 74 / −63 | 7.7 / 9.0 |

FlyWire's index sits at −0.91 (hard left) throughout, under every policy. Correlation of the index with the expert's
steering for the same state, while the expert drives: 0.00 (T4/T5), 0.01 (photoreceptors). Under the brain's own
driving: −0.03 to 0.13.

## What this means for phase 2

- The innate circuit gives no usable steering by itself. The plan's trainable encoder and readout have to supply it.
  Phase 2's readout should cover many descending neurons, not DNa02 alone. Its baseline should be removed (the plan's
  rolling buffer of DN rates), since the raw L/R index is dominated by a fixed bias.
- Input rate decides whether the brain is silent, graded or saturated: T4/T5 at about 10–20 Hz is the graded range
  found here. A trained encoder needs to be held in that range.
- Keep the shuffled-wiring control. At the plan's suggested drive it reaches DNa02 as well, so a phase-2 driver
  only says something about FlyWire if it beats the same training on shuffled wiring.
- Not done: repeats over Poisson seeds (each open-loop number is one 500 ms run); checking which way the eyes'
  column lattices face; explaining the left bias.

## Reproduce

```bash
PY="data/flyvis-env/Scripts/python.exe -I -W ignore"
$PY python/flybrain/phase1/reflex_open.py --out results/phase1/sweep --ms 500 --max-rates 2,5,10,20,40,80,150
$PY python/flybrain/phase1/analyze_open.py results/phase1/sweep/open.csv
INPUTS=t4t5 MAXRATE=20 OUT=results/phase1/drive-t4t5-20 scripts/phase1-drive.sh
INPUTS=photoreceptors MAXRATE=150 OUT=results/phase1/drive-photo-150 scripts/phase1-drive.sh
$PY python/flybrain/phase1/analyze_drive.py results/phase1/drive-t4t5-20 results/phase1/drive-photo-150
```
