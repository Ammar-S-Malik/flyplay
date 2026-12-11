# Stage B design: dopamine learning in the mushroom body (2026-12-11)

Milestone 6 of [plan.md](../plan.md). Stage A tunes gains by evolution, between lifetimes. Stage B lets one fly learn within a session, from reward and punishment, through the mushroom body.

## What learns

Only the **Kenyon cell → MBON synapses**, as in the fly. In FlyWire there are 5,177 Kenyon cells (11 types), 96 MBONs (35 types) and **26,937 Kenyon cell → MBON connections**. Everything else stays fixed.

Every brain in a batch shares one weight matrix, so plasticity is a per-brain change `dw` on top of it, kept only for those 26,937 connections: about 215,000 values for a batch of 8. In the simulation step, an MBON's input gets an extra `Σ dw · x` over its Kenyon cell inputs; no other row changes.

## The learning signal comes from the wiring

The fly's mushroom body is split into compartments: each dopamine neuron type innervates one compartment, where one MBON type takes its output. FlyWire records this as dopamine neuron → MBON connections (915 of them; 85 of the 96 MBONs receive some). So each MBON's dopamine level is read from the connectome rather than from a hand-made table:

```text
DA_m = Σ_j |W_mj| · r_j        over the PAM and PPL1 neurons j that connect to MBON m
```

## The rule (three-factor)

For a connection from Kenyon cell `k` to MBON `m`, per brain:

```text
trace_k  ← trace_k + (r_k − trace_k) / τ_trace          (recent Kenyon cell activity)
dw_km    ← dw_km − η · DA_m · trace_k · w_km − ρ · dw_km  (dopamine depresses; slow recovery)
dw_km    clamped to [−w_km, 0]                           (a synapse can weaken to zero, never flip)
```

Dopamine depresses the Kenyon cell → MBON synapses of recently active Kenyon cells, which is what pairing does in the fly. There is no separate potentiation; the slow recovery `ρ` brings unused synapses back. Reward and punishment act through different compartments (PAM mostly in the horizontal lobes, PPL1 in the vertical), so which MBONs lose drive depends on whether the moment was rewarded or punished. Whether that changes steering for the better is the experiment, not an assumption.

The rule is written from the published biology and the three-factor idea credited to SuperFly64; no code is copied.

## Reward and punishment

They drive dopamine neurons, never the eyes or the steering:

- **PAM (307 neurons, reward):** input current proportional to the metres of new progress in the last decision, capped.
- **PPL1 (16 neurons, punishment):** input current while the kart is off road. The worker already reports it; `Outcome` gains a `punished` flag to carry it. Wrong-way time and rescues aren't reported yet; they can be added later.

## A session

One brain drives a session of K episodes on different seeds. Activity resets between episodes; `dw` does not. Each condition runs the same sessions on the same seeds:

| Condition | What differs |
| --- | --- |
| Learning | η > 0 |
| Frozen | η = 0 (the Stage A fly as it is) |
| Mushroom body removed | Kenyon cells lesioned, η > 0 |

All start from the Stage A gains of the real graph. The measure is improvement within a session: the last two episodes against the first two, compared between conditions on the same seeds.

**Gate (plan):** with learning on, the fly improves within a session; frozen and mushroom-body-removed brains don't.

## Load

Batch 8 (8 SuperTuxKart workers), 6 brain threads, below-normal priority: the PC crashed under 32 workers on 2026-12-10. Plastic state is small; the extra cost per step is the 96 MBON rows.

## Risks

- **Kenyon cells may barely see the road.** Most Kenyon cells are olfactory; only some (for example `KCg-d`, `KCab-p`) get visual input. If their activity hardly changes with the scene, nothing useful can be learned. Check first: Kenyon cell activity in a probe run, by type.
- **Parameters.** η, τ_trace, ρ and the reward and punishment currents are new. Tune them on training seeds only, with the frozen condition as the reference, and report every setting tried.
- **Sessions are short.** A session of 10 episodes is about 3–4 minutes of driving; the fly may need more.

## First checks (2026-12-11, smoke runs: 2 sessions of 4 episodes, 60 decisions each)

- **The machinery works.** `flyplay learn` finds 26,937 Kenyon cell → MBON synapses onto 84 MBONs, drives 307 PAM and 16 PPL1 neurons, and keeps learned changes across episodes. Brain tests cover the rule (15 pass).
- **Tonic dopamine was teaching.** With the raw dopamine level, synapses weakened about 8% per 6-second episode whatever happened, heading for all silenced within a dozen episodes. Learning now follows dopamine above its running average over 50 decisions (`baseline_ticks`); depression then levels off near 7%.
- **Kenyon cells are saturated.** With the Stage A gains, 97% of Kenyon cells are above 10% of the maximum rate (mean rate 0.92). In the fly about 5–10% fire at once. Raising every Kenyon cell type's threshold (`kc_threshold`, engineered) gives: 0.9 → 47% active, 1.5 → 24%, 2.5 → 1.7%, 4 → none. About 2.0 should give fly-like sparseness.
- **Warning: the mushroom body may not steer.** Across those settings, including none active, the 6-second scores were the same (49–53 m). Next check, on full-length fresh races: the trained fly with all MBONs removed against the intact fly. If they drive alike, Kenyon cell → MBON learning cannot change behaviour through this readout, and Stage B as designed has nothing to act on.

## Does the mushroom body steer? (2026-12-11, 64 fresh races each, seeds 600,000 up)

The Stage A fly (real graph, `best.tsv`), at gain 4, batch 8:

| Brain | Metres | lighthouse | zengarden | hacienda |
| --- | --- | --- | --- | --- |
| Intact | 153.0 ± 27.2 | 69.9 | 167.6 | 225.3 |
| All 96 MBONs removed | 121.7 ± 23.2 | 72.1 | 140.1 | 155.1 |
| All 5,177 Kenyon cells removed | 150.5 ± 33.4 | 68.0 | 211.1 | 176.2 |

- **Removing every Kenyon cell changes nothing** (153 → 150 m). Whatever the Kenyon cells carry does not reach the steering neurons in this model.
- **Removing the MBONs may cost about 20%** (153 → 122 m), but the intervals overlap, so this is weak evidence at most.
- **So Stage B as designed cannot work.** Learning on Kenyon cell → MBON synapses changes MBON activity only through Kenyon cell input, and that input has no measurable effect on driving. Learning there would be invisible in the score, whatever the rule.
- This is not a tuning problem; it is where the learning sits. Options, for the user to choose:
  1. **Learn where vision meets steering:** put the same dopamine-gated rule on synapses that do affect steering (for example onto the descending neurons or the central complex). Less faithful to fly biology, since dopamine-gated learning is best known in the mushroom body.
  2. **Find a path from the mushroom body to steering first:** check which MBON → descending neuron routes exist in the connectome and whether stronger gains on them make the Kenyon cells matter, then rerun this check.
  3. **Drop Stage B for SuperTuxKart** and report the negative result: in this model, the fly's learning centre is not connected strongly enough to its steering to learn a driving task.

## Is there a path from the mushroom body to steering? (`flyplay upstream`)

- **No MBON connects directly to DNa01 or DNa02.** Their strongest inputs are lateral accessory lobe (LAL), vest (VES) and posterior slope (PS) types, plus PFL3 from the central complex (24 connections onto DNa02).
- **One step up, the MBON share is about 1%.** Among the top 25 inputs to each steering neuron, MBONs reach LAL018 (MBON27 +128, MBON32 −13, MBON31 −5, of 13,196 total input weight), LAL040 (MBON35 +156, of 13,056), LAL124 (MBON35 +34, of 3,577), LAL028 (MBON33 +19, of 4,751) and a few single connections. Nothing reaches PFL3, VES051, LAL126, LAL054 or LAL046.
- **So the route exists but is thin:** MBON27 and MBON35 → LAL018 and LAL040 → DNa01 and DNa02. That fits the Kenyon cell lesion changing nothing.
- **What option 1 would take:** raising the gains of MBON27, MBON35, LAL018 and LAL040, by hand or by letting Stage A evolve them with a reward for the Kenyon cells mattering. Both are engineered settings that the write-up would have to name. Option 2 (learning on the LAL → DNa synapses, for example) needs no boost but is less like the fly.
