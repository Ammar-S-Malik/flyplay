# FlyPlay: body plan

> **Focus moved to the Doom demo (2026-12-10).** [doom-level-plan.md](doom-level-plan.md) is now the main plan, and it takes from this one only the steps it needs: milestones 1–2 are done, milestone 3 (untrained T1) ran and failed its gate ([notes](notes/2026-12-10-body-t1.md)), and training moves into the Doom level. Milestone 7's held-out task and broad write-up are dropped. This plan stays as the design record for the body.

The connectome stops playing games through buttons and drives a simulated fly body instead: NeuroMechFly v2 through FlyGym, seeing through its compound eyes and walking on its legs. Doom stays the main game until Stage A on health gathering is done, and Snake stays the regression check. Everything in [design.md](design.md) and [doom-plan.md](doom-plan.md) still holds: the connectome crate, the rate model, evolution then dopamine learning, and every claim tested against controls.

## What carries over

| Part | State | Role in the body plan |
| --- | --- | --- |
| `connectome`, controls | Built | Unchanged: the same FlyWire 783 graph (139,255 neurons, 3,732,460 edges), degree-matched random and type-shuffle controls |
| `brain` | Built | Unchanged; the readout gains a continuous drive output |
| `train` (ES, `Env` trait) | Built | ES over per-type log-gains scores episodes and doesn't care where they come from; the `Env` trait is widened (below) |
| `doom` bridge pattern | Built | Copied: one Python worker per body, small binary messages over pipes |
| Mirror test | Done on Doom | The main check that steering comes from vision, repeated on every body task |

The Doom result to reproduce in a body: untrained, with the change-based readout, the real graph picks up 6.05 medkits per episode against 3.09 for 10 control graphs, and mirroring the images drops it to 1.73 while the controls don't move ([baselines](notes/2026-12-10-doom-baselines.md)).

## What changes

### 1. The body: FlyGym in Python workers

FlyGym is the Python library for NeuroMechFly v2, a MuJoCo model of an adult female fly with compound-eye vision, olfaction and leg adhesion. The library is moving: FlyGym 1.x now lives on as `flygym-gymnasium`, and the main repo is 2.x. Spend a day on the current API before designing the bridge, and pin the version in `uv.lock`.

A new `crates/body` mirrors `crates/doom`: `BodyEnv` starts one `python/body/worker.py` process per fly and drives it over stdin and stdout.

### 2. Motor output: continuous drive, not three buttons

FlyGym's hybrid turning controller takes a two-number descending signal, a left and a right drive, and its CPG network and leg reflexes turn that into joint movements. DNa01/DNa02 left and right map onto it directly.

The readout already has proportional steering (`proportional` in `ReadoutConfig`, used by Doom's `turn_degrees`). Extend it to give both drives:

- `drive_L = base + k · s`, `drive_R = base − k · s`, where `s` is the proportional, change-based steering strength.
- `base` and `k` become free parameters for ES, next to the per-type gains.

The brain steers; the CPG walks. This is the same split NeuroMechFly's own tutorials use, and the write-up should say so plainly.

### 3. Vision: ommatidia instead of a 32 × 32 squash

FlyGym's retina gives each eye's ommatidia on a hex lattice, split into pale and yellow types, which match the R7/R8 photoreceptor subtypes `configs/real.toml` already names. `vision` gets a `Retina` v2 that maps each ommatidium to its FlyWire column's photoreceptors one to one, instead of splitting a square image into halves.

Open question: does the FlyWire release (or Codex) give column or hex coordinates for R7/R8? Check first. Fallback: order photoreceptors by position on each eye; last resort, pool by eye region as v1 does.

### 4. Timing

The body steps at 10⁻⁴ s, so a 50 ms decision is 500 physics steps. On Doom the brain was the bottleneck (about 430 brain decisions per second for 16 brains against 15,000 for 8 ViZDoom workers). Physics may now be slower than the brain. Measure it first, as in [notes/2026-12-09-doom-speed.md](notes/2026-12-09-doom-speed.md), and fix how many brain steps one body decision gets.

### 5. A wider `Env` trait

Today an `Env` gives a square grey image and takes a turn. Widen it:

- **Observation:** an enum, `Image(32 × 32)` or `Body { ommatidia, odor, … }`.
- **Action:** continuous left and right drive; Snake and Doom convert it back to their turns.

Snake's regression output must match line for line, as it did when the trait was added.

## Tasks

Each task rebuilds a Doom scenario for a body.

| Order | Task | Doom counterpart | Fly cells it uses |
| --- | --- | --- | --- |
| T1 | **Object approach:** walk to dark pillars in a flat arena and touch them | Health gathering | R7/R8 → central complex → DNa01/02 |
| T2 | **Odor foraging:** pillars also give off odor; touching one is food | Health gathering, plus a sense Doom can't give | Antennal ORNs, mushroom body |
| T3 | **Looming threat:** objects approach; the fly turns away or escapes | Defend the center (no shooting, so escape replaces it) | LC/LPLC looming neurons, giant fiber |
| T4 | **Held out:** new arena layouts and rough terrain | Health gathering supreme | Never used for training |

T1 is scored like health gathering: pillars touched per episode, against random drive and walking straight. Rewards for Stage B follow the Doom plan: contact with food fires PAM; contact with a threat and falls fire PPL1.

## Milestones

Weeks assume part-time work. Don't start a phase until the gate before it passes.

0. **Week 1: finish Doom Stage A; read the prior work.** Run ES on health gathering (`configs/stage-a*.toml`) to a result above 6.05. It stands on its own, and the evolved gains are a starting point for the body. Read the papers under Related work.
1. **Weeks 2–3: body bridge.** FlyGym worker with the hybrid turning controller, driven from Rust with random left and right drives.
    - *Gate: the fly walks and turns on command; decisions per second measured for 1, 8 and 16 workers.*
2. **Weeks 3–4: the real eye, open loop.** Ommatidia → FlyWire photoreceptors, column mapping checked with `flyplay probe`.
    - *Gate: a pillar held still on one side drives DNa01/02 on that side, as in step 3 of [notes/2026-12-09-steering-diagnosis.md](notes/2026-12-09-steering-diagnosis.md).*
3. **Weeks 5–6: T1 closed loop, untrained.** Change-based proportional readout into continuous drive. Real graph, 10 control graphs, mirror test.
    - *Gate: the real graph beats random drive, and mirroring hurts it but not the controls: the Doom result reproduced in a body.*
    - *Then: the fly in a Doom level, the headline demo, planned in [doom-level-plan.md](doom-level-plan.md).*
4. **Weeks 7–8: Stage A on T1.** ES over gains plus `base` and `k`, the same budget for every control seed.
5. **Weeks 9–11: T2 odor and Stage B.** Antennal ORNs as a second input; the three-factor rule on Kenyon cell → MBON synapses, rewarded on contact. Frozen vs learning, mushroom body removed.
6. **Weeks 12–13: T3 looming and escape.** Escape descending neurons added to the readout.
7. **Weeks 14+: controls, lesions, held-out T4, write-up.** Plus the Doom-level video ([doom-level-plan.md](doom-level-plan.md)): the body fly in a Freedoom level, real wiring against a control.

**Stretch: the male CNS with its nerve cord.** The male CNS connectome (Janelia, Cambridge, MRC LMB and Google; v1.0, June 2026, CC-BY) adds the ventral nerve cord, so descending output could pass through real VNC wiring instead of the CPG stand-in. Recent work found the connectome alone did not walk and kept the hybrid controller for the legs, so leg control from the connectome stays a stretch goal, not a milestone. A male nervous system in a female body is a caveat to state.

## Risks

| Risk | Early sign | Fallback |
| --- | --- | --- |
| Physics too slow to evolve | Under about 100 decisions per second in milestone 1 | Shorter episodes, 100 ms decisions, simpler arena, or a cloud machine for ES runs |
| No column map for R7/R8 | Photoreceptors can't be matched to ommatidia | Map by position; or pool per eye region, as v1 does |
| Steering too weak to walk on | The fly walks straight whatever it sees | What worked on Snake and Doom: change readout, gain 4, then let ES tune `k`; redo the gain sweep, since high gain hurt the real graph's decoding on Doom frames |
| FlyGym API churn | Tutorials don't match the installed version | Pin the version; or use `flygym-gymnasium` (1.x) |
| Prior work overlaps | A paper already runs an untrained connectome in this body | Lead with what FlyPlay adds: the controls over many seeds, the mirror test, and one method from Snake to Doom to a body |

## Related work

Read these before milestone 1; check each for controls before claiming FlyPlay is the only one with them.

- [Sensorimotor behavior from an untrained brain-and-nerve-cord connectome (arXiv 2610.33881)](https://arxiv.org/abs/2610.33881): untrained connectome in FlyGym's body with odor and looming, using the hybrid controller with one amplitude per leg. The closest to this plan.
- [The cyborg fly (arXiv 2611.31644)](https://arxiv.org/abs/2611.31644): the male CNS driving the FlyGym body through descending neurons.
- [FlyGM (arXiv 2602.17997)](https://arxiv.org/abs/2602.17997): the whole connectome as a graph-structured RL controller for the fly body.
- Eon Systems: connectome-based brain emulation joined to a MuJoCo fly body.
- [NeuroMechFly v2](https://pubmed.ncbi.nlm.nih.gov/39533006/) and [FlyGym](https://github.com/NeLy-EPFL/flygym): the body.
- [Male CNS connectome](https://male-cns.janelia.org/release/): for the stretch goal.

## Attribution

Cite NeuroMechFly v2 (Wang-Chen et al., *Nature Methods*, 2024) and FlyGym alongside FlyWire (Dorkenwald et al., *Nature*, 2024) and the citations in [data.md](data.md). Cite the male CNS release if the stretch goal is used.
