# FlyPlay: connectome plays Snake — design plan

## Goal

FlyPlay runs the full FlyWire fruit-fly connectome (about 139,000 neurons) as a controller that plays Snake from pixels, and tests whether the real wiring beats random wiring of the same size. SuperFly64 showed a mushroom-body model can learn one Mario course; FlyPlay fixes its two gaps: the fly is told nothing the game would not show it, and every claim gets a control.

The project tests three claims:

1. **Wiring matters.** The real connectome learns Snake faster or plays better than degree-matched random graphs and cell-type-shuffled graphs run through the same pipeline.
2. **Regions do their known jobs.** Removing the mushroom body stops learning from reward; removing the central complex hurts steering toward food.
3. **It generalises.** A fly trained on some board layouts plays layouts it never saw.

A negative result on claim 1 is still a result and gets written up the same way.

## Language and game choice

**Rust for the core, Python only for one-off jobs.** The hot loop is a sparse matrix times a vector, run millions of times, plus a game that must run headless thousands of times faster than real time. Both suit Rust. Python stays only where it saves months.

| Part | Language | Why |
| --- | --- | --- |
| Connectome loader | Rust | Reads FlyWire CSVs once, writes a compact binary graph |
| Neuron simulator | Rust (rayon on CPU, cubecl or wgpu on GPU) | Sparse matrix-vector product is the whole cost |
| Snake game | Rust | Headless, batched, deterministic with a seed |
| Trainer (evolution strategies) | Rust | Thousands of independent rollouts, no gradients needed |
| Vision front end (flyvis) | Python once, then Rust | Export flyvis weights, port its forward pass, check outputs match |
| Plots and stats | Python (polars, matplotlib) | Reads the run logs; nothing time-critical |

Gradient training in Rust is possible with burn or candle, but backprop through hundreds of time steps of a 139,000-neuron network needs a lot of memory. Evolution strategies sidesteps that, and it parallelises perfectly. cubecl is the natural route to a GPU sparse kernel.

**Snake is a good game for a fly, but not Google's Snake itself.** Driving the Google page in a browser runs at real speed, one game at a time, from screenshots. Training needs millions of steps, so FlyPlay uses its own Snake clone with its own art.

The clone is shaped for a fly:

- **First-person view.** The fly sees a small image from the snake's head, not the whole board from above.
- **Three actions:** turn left, go straight, turn right. These map onto left and right steering.
- **Rewards a fly understands:** food is good, hitting a wall or itself is bad.

Expected ceiling, as a guess: the fly should learn to chase food and avoid walls, which is close to what flies already do. Long games need planning so the snake does not box itself in, which is hard even for standard RL agents. Expect a modest best length, and report it honestly.

## Architecture

Game, eyes and brain run in one closed loop:

1. **Snake game** (batched, headless) renders an egocentric image.
2. **Vision** turns pixels into photoreceptor input for each eye.
3. **Connectome brain** spreads activity through the whole connectome, including the **central complex** (heading and steering) and the **mushroom body** (learns from dopamine).
4. **Descending neurons** are read out as the action: left, straight or right, which goes back to the game.
5. **Reward** from the game (food, death) drives the dopamine neurons (PAM, PPL1) in the mushroom body.
6. **Evolution strategies** tunes per-cell-type gains between generations, in Stage A only.

## Snake environment

The game is a crate (`flyplay-snake`) that steps a batch of N boards in one call and never draws to a screen unless asked.

- **Board:** a grid, default 16 × 16, with walls on the edge. Variants add inner wall blocks for the held-out tests.
- **Observation:** an egocentric image, about 32 × 32 grey pixels, centred ahead of the head and rotated so "forward" is always up. Food, wall and body get different brightness, so the fly has to tell them apart by sight.
- **Actions:** left, straight, right, chosen once per game tick.
- **Ticks:** the brain runs several simulation steps per game tick (start with 10), so neural activity has time to settle.
- **Reward signal:** +1 for food, -1 for death, a small cost for wasted ticks so the snake doesn't circle forever. These feed the dopamine neurons, not a loss function.
- **Episode end:** death, or a tick limit that grows with length.
- **Seeds:** every board layout and food sequence comes from a seed, so any run can be replayed exactly.
- **Splits:** layouts A–J are for training, K–O are held out and never seen until final testing.
- **Viewer:** an optional window (macroquad or minifb) that replays a saved run, with the fly's choice and its top active neurons beside the board.

## The brain

The whole connectome is loaded, wired with signs from each neuron's neurotransmitter, and simulated as a leaky rate network; only a few thousand per-cell-type numbers are free.

**Data.** Download the FlyWire public release from [FlyWire Codex](https://codex.flywire.ai): neurons, connections with synapse counts, cell types and predicted neurotransmitters. Keep connections with at least 5 synapses, merge each neuron pair into one weighted edge, and save the result as a binary CSR matrix so loading takes seconds.

**Regions and their jobs.**

| Region | Role in FlyPlay | Version |
| --- | --- | --- |
| Photoreceptors and optic lobe | Turn the game image into visual signals | v1: pixels drive photoreceptors directly; v2: ported flyvis |
| Central complex | Heading and steering toward food | Simulated as wired |
| Mushroom body (Kenyon cells, MBONs) | Learns which situations are good or bad | Simulated + plastic synapses |
| Dopamine neurons (PAM, PPL1) | Reward and punishment | Driven by the game's reward signal |
| Descending neurons | Brain-to-body output | Read out as the action |
| Everything else | Left in, as wired | Removed only in lesion tests |

**Input mapping.** Split the egocentric image into a left and a right half and map each onto that eye's photoreceptors on a hex grid. Each photoreceptor's input current is the brightness of its pixel.

**Output mapping.** Sum the activity of the left-side and right-side steering descending neurons. The difference picks left, straight or right, with a threshold for straight. Which descending neurons count as steering neurons comes from the literature and is written in a config file, so it can be checked and changed.

**Neuron model.** Start with a rate model: each neuron's activity leaks toward its input and is clipped at zero. Weights are synapse count × sign × a gain. Acetylcholine is excitatory; GABA and glutamate are treated as inhibitory. A spiking (LIF) model can come later if the rate model works.

**Free parameters.** Gain, threshold and time constant per cell type, plus the readout threshold. That is thousands of numbers, not millions, so the connectome supplies the structure and training only tunes it.

**Same code for controls.** Random and shuffled graphs are built by the same loader and run by the same simulator, so the only difference between conditions is the wiring.

## Learning

Learning happens in two stages: evolution tunes the brain once, then dopamine does all learning inside a game, like a real fly.

1. **Stage A: tune the brain ("development").** Evolution strategies adjusts the per-cell-type parameters. Each generation tries a few hundred small random changes, plays a batch of games with each, and moves toward the changes that scored best. This runs on the training layouts only, with mushroom-body plasticity switched off, so it builds a brain that can see and steer but has learned nothing about where food is.
2. **Stage B: learn by dopamine ("lifetime").** Freeze those parameters. Now only the Kenyon cell → MBON synapses change, using SuperFly64's three-factor rule: a synapse strengthens or weakens when its Kenyon cell was active, its MBON was active, and dopamine arrived. Food fires PAM neurons, death fires PPL1 neurons.
3. **Stage A' (optional): tune for learning.** Run evolution again, scoring each brain by how much it improves during Stage B rather than how well it starts. This is the step most likely to make the dopamine learning actually matter.

To keep it honest, every condition in the experiments (real, random, shuffled, lesioned) gets the same Stage A budget: same number of generations, population size and seeds.

## Experiments and controls

Every condition runs with 5 or more seeds, the same training budget, and is scored on the held-out layouts.

| Condition | What changes | Tests claim |
| --- | --- | --- |
| Real connectome | Nothing | Baseline for all others |
| Degree-matched random graph | Same neurons, in/out connection counts and sign ratio; wiring random | 1: wiring matters |
| Cell-type shuffle | Connections shuffled within each pair of cell types | 1: fine wiring vs coarse wiring |
| MLP with the same number of free parameters | No connectome at all | 1: is a brain better than a plain network |
| Mushroom body removed | Kenyon cells and MBONs silenced | 2: learning needs the MB |
| Central complex removed | CX neurons silenced | 2: steering needs the CX |
| Frozen vs learning | Stage B plasticity on or off | 2: dopamine learning helps |
| Held-out layouts | Layouts K–O | 3: generalisation |

**Metrics.** Food eaten per game (main score), best length, ticks survived, and how fast the score rises during Stage B. Report the mean with a confidence interval across seeds, never the single best run.

**Inside the brain.** For the real connectome, log which neurons fire before left and right turns, and whether central-complex activity tracks the direction to food. These plots show what the fly is doing, not just that it scores.

## Repo layout and performance

One Cargo workspace; each crate does one job and can be tested alone.

```
flyplay/
  crates/
    connectome/   FlyWire CSV -> binary CSR graph; random and shuffled graph builders
    brain/        rate-model simulator (CPU via rayon, GPU via cubecl), lesions, plasticity
    snake/        batched headless Snake, egocentric renderer, seeded layouts
    vision/       pixels -> photoreceptors (v1); ported flyvis forward pass (v2)
    train/        evolution strategies, Stage B runner, checkpointing
    cli/          `flyplay train | eval | replay | ablate` with TOML configs
    viewer/       optional replay window
  configs/        one TOML per experiment condition
  python/         flyvis weight export, plots and stats
  data/           FlyWire files (git-ignored) + a script to download them
  results/        run logs as Parquet (git-ignored)
```

**Where the time goes.** Each simulation step costs one pass over every synapse edge, so step time grows with the edge count after thresholding. Measure that count in milestone 1 before promising any speed.

**The key trick: share the weights across a batch.** Per-cell-type gains can be applied to each neuron's output before the matrix multiply. Then all brains in an evolution population use the same matrix and differ only in small per-neuron vectors. A batch of B games becomes one sparse-matrix-times-dense-matrix product, which reads the big matrix once instead of B times.

**Plasticity stays small.** Only the Kenyon cell → MBON block changes in Stage B. Store it as a separate small matrix per game, so the large shared matrix never needs copying.

**Budget rule.** Aim for one Stage A generation in under a minute. If it's slower, shrink the population, cut simulation steps per tick, or move to the GPU kernel before adding features.

## Milestones

Controls run before any upgrades. Weeks assume part-time work. Don't start a phase until the gate before it passes.

1. **Weeks 1–2: Connectome in Rust.** Load FlyWire, keep 5+ synapse links, save as CSR; count edges, time one step.
2. **Weeks 3–4: Game and simulator.** Batched headless Snake; CPU rate model; pixels drive photoreceptors.
    - *Gate: activity stays stable and reaches the descending neurons.*
3. **Weeks 5–7: Stage A, evolve the brain.** Evolution strategies on training layouts, plasticity off.
    - *Gate: beats random actions.*
4. **Weeks 8–9: Stage B, dopamine learning.** Three-factor rule on Kenyon cell → MBON synapses; frozen vs learning.
5. **Weeks 10–12: Controls and lesions.** Random, shuffled, MLP, MB and CX removed; 5 seeds; held-out layouts.
    - *Gate: every control has run.*
6. **Weeks 13+: Upgrades and write-up.** flyvis port, GPU kernel, replay viewer, report or workshop paper.

## Risks and attribution

| Risk | Early sign | Fallback |
| --- | --- | --- |
| Activity dies out or explodes | Most neurons at 0 or all saturated after a few steps | Normalise each neuron's total input; start gains small |
| Too slow to train | A Stage A generation takes over a minute | GPU kernel, fewer steps per tick, smaller population |
| Visual signals never reach the steering neurons | No descending neuron responds to food position | Start with a shortened path: drive central-complex inputs directly, then add the optic lobe back |
| Random graphs do as well as the real one | Claim 1 fails | Report it; it's still a finding. Check whether region-level structure matters with the lesions |
| Wrong steering neurons chosen | Turn readout doesn't respond to anything | Fit a small linear readout over all descending neurons, then see which ones it uses |
| Scope creep | Adding games before Snake works | Snake only until all controls have run |

**Attribution.** Cite the FlyWire connectome (Dorkenwald et al., Nature, 2024) and follow the data's terms on the FlyWire site. Cite flyvis (Lappalainen et al., Nature, 2024) if the vision port is used. Credit SuperFly64 (Sanchez Perez and Franco) as the inspiration, as its README asks.

## Related work

- [FlyWire whole-brain connectome](https://pmc.ncbi.nlm.nih.gov/articles/PMC11446842) — the data
- [Shiu et al., whole-brain fly model](https://vcresearch.berkeley.edu/news/researchers-simulate-fly-brain-laptop-human-brain-next) — LIF simulation of the full connectome
- [flyvis](https://github.com/TuragaLab/flyvis) — connectome-constrained visual system in PyTorch
- [FlyGM (arXiv 2602.17997)](https://arxiv.org/abs/2602.17997) — full connectome as an RL controller for a simulated fly body
- [NeuroMechFly v2](https://pubmed.ncbi.nlm.nih.gov/39533006/) — physics-simulated fly body
- [SuperFly64](https://github.com/Hectorfranco123/SuperFly64) — mushroom body plays Super Mario 64
