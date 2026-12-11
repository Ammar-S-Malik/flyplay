# FlyWire Connectome Agent: design plan

The plan as written ([FlyWirePlan.pdf](FlyWirePlan.pdf)) targets Super Mario Kart on the SNES. **This project runs
it on SuperTuxKart instead** (Mario Kart needs a dump of your own cartridge). The section below lists what that
changes; the plan follows as written.

## Adapting the plan to SuperTuxKart

| Plan (SNES) | Here (SuperTuxKart) |
|---|---|
| stable-retro / Gymnasium, Super Mario Kart ROM | pystk2 0.7.4 (headless SuperTuxKart), set up in [legacy/stk-flyvis](../legacy/stk-flyvis) (`game.py`) |
| RAM telemetry: speed, lap, surface, progress | pystk2's world state: `kart.speed`, `overall_distance`, `distance_down_track`, `finished_laps`, `is_on_road`, the track's centre line and length |
| Crop the lower half (rear-view mirror / map) | No map in the frame with the overlay off; crop to the road ahead if useful |
| Mode 7 perspective, inverse perspective warp | A true 3D view; the warp may still help a low-resolution encoder |
| Mario Circuit 1, 50cc Time Trial | One SuperTuxKart track, one kart, no opponents (v1 used lighthouse, zengarden, hacienda) |
| Discrete SNES buttons | pystk2 actions: steer −1..1, acceleration 0..1, brake, drift, fire (item), rescue |

Already measured in v1: physics is identical at any graphics setting, so drives can be replayed at 1080p for video
exactly; a 3 s stall rescue keeps races going; a centre-line expert labels any state and can supply a reward
baseline.

---

> **Executive summary.** This document outlines a technical design for training a spiking neural network based on
> the *Drosophila melanogaster* (FlyWire) whole-brain connectome (~138,600 neurons; ~15 million directed synapses)
> to play *Super Mario Kart* (SNES). Because the biological wiring diagram lacks an intrinsic task objective, the
> frozen connectome serves as a fixed reservoir/policy core wrapped in lightweight, trainable sensory encoder and
> motor readout layers optimized via reinforcement learning (RL).

## 1. System architecture overview

The pipeline bridges a headless SNES emulator with a GPU-accelerated leaky integrate-and-fire (LIF) neural
simulation in PyTorch.

| Subsystem | Component and specification | Role in pipeline |
|---|---|---|
| Game environment | `stable-retro` / `Gymnasium` SNES wrapper (headless mode) | Executes Super Mario Kart ROM frames, injects controller inputs, and extracts RAM telemetry (speed, lap, surface type, progress). |
| Sensory encoder | Cropped greyscale frame stacker + trainable linear/conv projection | Converts the top half of the SNES viewport (excluding the split-screen map) into spike currents injected into ~10,000 visual input neurons. |
| Connectome core | FlyWire graph in a PyTorch CUDA sparse LIF simulator (Shiu et al. / Eon Systems port) | Propagates spiking activity across ~138,600 neurons with fixed excitatory/inhibitory signs and biological synaptic weights. |
| Motor readout | Descending-neuron spike-rate counter + trainable linear policy head | Reads firing rates from steering (DNa02, DNg13) and locomotion (DNg02, DNg100) neurons to output discrete SNES button combinations. |
| RL optimizer | Proximal Policy Optimization (PPO) or Evolution Strategies (ES) | Updates only the encoder, readout, and optional per-synapse gain multipliers while preserving connectome topology. |

## 2. Sensory-to-motor mapping details

### 2.1 Visual input encoding (screen to fly retina)

- **Viewport cropping:** discard the lower 50% of the SNES screen (which displays the rear-view mirror or track map
  in 1P mode) so visual capacity focuses strictly on the upcoming Mode 7 road geometry.
- **Spatial and temporal downsampling:** resize the cropped track view to a 16×16 or 24×24 greyscale grid and stack
  4 consecutive frames to encode optic flow, turning velocity, and approaching hazards.
- **Current injection:** map pixel intensities and frame-to-frame luminance changes into tonic input currents
  targeting lamina and medulla visual input populations (e.g. L1, L2, T4/T5 motion-sensitive pathways).

### 2.2 Motor output decoding (descending neurons to controller)

- **Target motor circuits:** monitor spike counts over a fixed simulation window (e.g. 10 to 20 ms of biological
  time per game frame) across key descending neurons (DNs) responsible for steering (DNa02, DNg13) and forward
  drive/halting (DNg02, DNg100, Moonwalker/MDN).
- **Action space discretization:** map the readout linear layer logits to a compact multi-discrete or categorical
  action set: Accelerate, Accelerate + Left, Accelerate + Right, Accelerate + Hop/Drift Left, Accelerate + Hop/Drift
  Right, Brake/Reverse, and Use Item.

## 3. Reinforcement learning and training strategy

### 3.1 Trainable vs. frozen parameters

- **Frozen topology:** keep the ~15 million FlyWire connectivity edges and neurotransmitter signs (cholinergic
  excitatory vs. GABAergic/glutamatergic inhibitory) locked to preserve biological structure.
- **Trainable adapters:** optimize the input projection weights, output readout matrix, and optional global or
  cell-type-specific synaptic gain scalars.

### 3.2 Reward shaping function

Direct state extraction enables dense, low-variance reward signals per step:

- **Forward track progress (+):** positive reward proportional to checkpoint delta along the spline of the current
  circuit (e.g. Mario Circuit 1).
- **Velocity bonus (+):** small continuous reward scaled by current kart ground speed to discourage stalling.
- **Off-road and collision penalties (−):** negative penalty when state flags indicate driving on dirt/grass,
  hitting pipes/walls, or spinning out.
- **Lap completion bonus (+):** large terminal reward upon crossing the finish line cleanly.

## 4. Key bottlenecks and engineering mitigations

- **Simulation throughput:** simulating 138,600 spiking neurons for multiple sub-steps per frame is compute-bound.
  Use PyTorch CSR sparse matrix multiplication on CUDA, run vectorized parallel game instances, and apply
  frame-skipping (action repeat of 2 to 4 frames).
- **Perspective distortion:** low-resolution inputs struggle with shallow horizon angles. Applying a bird's-eye
  inverse perspective warp (IPM) to the road crop before downsampling makes track edges linearly separable for
  simple visual encoders.
- **Credit assignment across spiking delays:** synaptic propagation delays across multi-hop fly pathways introduce
  temporal lag between visual cues and motor spikes. Maintain a rolling buffer of recent descending-neuron firing
  rates and use Generalized Advantage Estimation (GAE) with a horizon tuned to account for sensorimotor latency.

## 5. Phased implementation roadmap

1. **Phase 1 — Open-loop visual reflex demo:** connect the game to the FlyWire simulator without RL training. Map
   left/right road edge contrast directly to left/right optic lobe inputs and verify whether innate fly turning
   circuits (T4/T5 → DNa02) produce basic wall-avoidance steering.
2. **Phase 2 — Single-track time trial PPO:** train the encoder and readout adapters on one track (the plan: Mario
   Circuit 1, 50cc Time Trial, no CPU racers or items) using checkpoint rewards until the agent reliably completes
   3 laps.
3. **Phase 3 — Full Grand Prix generalization:** introduce additional tracks, CPU opponents, and item usage
   triggers to evaluate generalization across varied track textures and dynamic obstacles.
