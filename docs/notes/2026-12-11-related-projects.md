# Fly-connectome game and control projects: what they did and what it teaches (2026-12-11)

A survey of public projects that connect a fruit-fly connectome to a game, vehicle or body, read to replan FlyPlay after the first SuperTuxKart round ([Stage A](2026-12-11-stk-stage-a.md), [Stage B checks](2026-12-11-stage-b-design.md)). Most are GitHub projects with self-reported numbers; none was rerun here. Papers behind Nature's login (Lappalainen 2024, Shiu 2024, NeuroMechFly v2) and some news pages couldn't be read.

## The pattern

**Nobody has a bare connectome playing a game well.** Every project that plays well keeps the connectome fixed and puts a trained or hand-written layer on the output side, usually a readout over the ~1,300 descending neurons. The viral demos without one (Super Mario 64 flying into a wall; the live Doom fly, "6,000+ attempts" per news headlines; doomfly's own review) don't play.

## Projects

| Project | Connectome, model | Input | Output and training | Result | Wiring control |
| --- | --- | --- | --- | --- | --- |
| [DOOM-x-Fly](https://github.com/Aur1ety/DOOM-x-Fly) | MaleCNS, rate, one global scale | Hand-built eye into 9,199 visual projection neurons | 256-unit MLP on 1,312 DNs + 9,199 VPNs; imitation of a map-seeing script, 3 correction rounds | E1M1 exit 57% (script 98%; random, shuffled frames, black screen 0%; blind replay 6%) | Not tested |
| [flydrive](https://github.com/ORI-Muchim/flydrive) | MaleCNS, leaky rate, per-neuron τ/gain/bias + per-type gains | 1,317 photoreceptors + L1–L3 (5,708 neurons), hex eye | Ridge readout on 1,311 DNs of the **frozen** brain, DAgger (mix ≤ 0.7) | Track: 557 m/episode, 0.06 crashes (hand-built pathway 617 m); city grid 54% routes (hand-built 89%) | Named, not run |
| [treewalkr/flybrain](https://github.com/treewalkr/flybrain) | MaleCNS 4,706-neuron sensory→DN circuit, leaky rate | 16×12 retina via random projection to 300 sensory neurons (32 px failed) | Linear readout on 256 DNs, trained by CEM (pop 64) | Pong catch 86% (chance 33%; circuit without skip path 54%) | None |
| [fly-hero](https://github.com/bsgelman/fly-hero) | MaleCNS 6,900 neurons, LIF (Shiu) | Lane-coded eye neurons | (a) dopamine KC→MBON learning with reward prediction error, MBON action groups; (b) REINFORCE readout on 313 DNs | (a) real 99%, shuffled 22%, random 26%, dopamine blocked 33%; (b) real 99%, shuffled 83%, **random 100%** | Yes, 5 seeds |
| [FalinX/fly-brain](https://github.com/FalinX/fly-brain) | MaleCNS 166,700, LIF, never trained | Game state written onto LC/LPLC detector cells; **photoreceptor route dead** | Hand-coded DNa02/DNp01, then ridge on 1,314 DNs + DAgger | Ridge raised offline aim 67 → 79% but **cut in-game survival 75 → 64 s** (distribution shift) | Blind encoder only |
| [fly-plays-games](https://github.com/blackicon-eth/fly-plays-games) | MaleCNS, LIF, frozen | Object position into LPLC2/LC4/LPLC1/LC10a (from game RAM) | Logistic readout on PCA of ~1,300 DN traces | Arkanoid tracking: real and weight-shuffled never lose the ball; **topology rewired loses it at frame 204** | Yes |
| [acamilo/flybrain](https://github.com/acamilo/flybrain) | FlyWire, LIF | Nearest pixel per retina column | Hand-written decoder with fatigue/hysteresis; macro layer for Pokémon; KC→MBON reward learning | Leaves the starting house 14/15 | None |
| [nftechie/doomfly](https://github.com/nftechie/doomfly) | MaleCNS, LIF 0.1 ms | 3,335 R1–R6 + 811 R8 | Fixed 4-cell decoder; anti-Hebbian KC→MBON11 on damage | Own review: no learning; black screen beat live vision (kills 3,3,2 vs 1,1,1) | None |
| [gnepud/flybrain-snake](https://github.com/gnepud/flybrain-snake) | MaleCNS, LIF | Hand-coded odour and LC10a bearing | DNa02 left − right plus a hand-written obstacle state machine | No numbers | None |
| [zozo123/SuperFly](https://github.com/zozo123/fly-fruit-fly) | BANC 256-neuron subgraph, RNN | Body state, no vision | Imitation of the flybody expert + DAgger | 5/10 flights pass (expert 10/10) | Implemented, not run |
| [FlyGM, arXiv 2602.17997](https://arxiv.org/abs/2602.17997) | FlyWire graph, per-neuron shared MLP | 2 × 16×16 grey + body state | Imitation, then PPO | Walking heading error 5.0° vs 7.8° degree-preserving rewire, 12° random, 6.8° MLP; LIF version never walked | **Yes: real wiring wins** |

## Wiring against random: the wider evidence

- **Real wiring wins** when training touches the wiring or the dynamics: FlyGM (above); [Cho et al., arXiv 2610.10014](https://arxiv.org/html/2610.10014v1), training one scalar per MaleCNS edge: addition 92.8% vs 67.9% for degree-preserving rewires, language task 61.6% vs 44.2%; fly-hero's dopamine learning; fly-plays-games' rewired topology losing the ball.
- **Random wiring ties or wins** with a trained readout on a frozen reservoir: fly-hero's readout (random 100%); [bpu-null-wiring](https://github.com/Mohith26/bpu-null-wiring), larval connectome on MNIST: Erdős–Rényi best in all three regimes (97.1% vs 97.0%), 3 seeds. A better-connected random graph reaches more outputs in one hop (95.7% vs 57.8%), which helps shallow tasks.
- **Wiring cost matters:** [Correig-Fraga et al., arXiv 2610.10023](https://arxiv.org/html/2610.10023): at matched wiring cost the biological visual network is more accurate; unconstrained rewiring beats it only with inflated wiring.
- **Degree-preserving rewiring is a weak null:** it destroys reciprocity (29.9% of edges reciprocated in MaleCNS vs 0.5% rewired) and shortens sensory-to-output paths (2.55 vs 1.38 hops). Cho et al. suggest reciprocity-preserving nulls.

## Lessons for FlyPlay

1. **Read many descending neurons through a trained readout.** We steer from 4 neurons by a fixed rule; projects that drive read ~1,300 DNs. FlyWire labels 1,305 neurons `descending` and 7,684 `visual_projection`.
2. **Imitation learning from an expert, then DAgger.** SuperTuxKart's AI is the expert: `Race.get_kart_action(0)` returns its steer, accelerate, brake, drift and nitro each step (checked 2026-12-11; it drove 653 m of `lighthouse` in 30 s, where the fly manages about 150 m).
3. **Judge only in game.** A readout that fits better offline can drive worse (FalinX), because the fly visits states the expert never did. DAgger rounds and in-game scoring at every step.
4. **The trained readout is not evidence for the wiring.** It learns from almost any activity (fly-hero's random network 100%). Claims rest on the same pipeline run on controls, and on a readout from the pixels themselves: if pixels alone drive as well, the brain adds nothing.
5. **Check the input route.** Two projects found the photoreceptor route dead for their detectors and wrote input onto visual projection cells; flydrive also fed L1–L3, and found photoreceptor adaptation zeroed static scenes. Measure first whether the DNs carry road information (flydrive: untrained DN ridge recovers lane position, R² 0.83).
6. **Better controls,** all cheap: degree-preserving and type-shuffled graphs (have), reciprocity-preserving rewire, Erdős–Rényi, black screen, shuffled frames, blind replay of a winning run, mirror. Several seeds, held-out tracks, reachability logged per graph.
7. **Where the wiring can show:** under training that uses it (dopamine learning in the right place, or tuning per-type gains on top of a readout), in robustness to lesions and noise, and in generalisation to new tracks; less likely in raw score with a readout alone.
8. **A frozen brain can beat a fine-tuned one** (flydrive 557 vs 495 m) and evolution-only training is weak next to gradients (FlyGM, flydrive). Keep the connectome frozen while the readout learns; tune gains only afterwards, as a separate claim.

## Sources not read

TechSpot, HotHardware and TweakTown (403); Tom's Hardware (body not reached); Lappalainen 2024, Shiu 2024, NeuroMechFly v2 (login); the time-series reservoir paper (bot check); the NeuroCraft Minecraft code.
