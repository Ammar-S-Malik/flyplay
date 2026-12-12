# flyplay

The goal: the FlyWire fruit-fly connectome drives a kart in SuperTuxKart. The whole-brain wiring diagram is
simulated as a spiking (leaky integrate-and-fire) network in PyTorch on the GPU and kept frozen; a small trainable
sensory encoder feeds it the game's view, and a trainable readout turns its descending neurons' activity into
controls, trained by reinforcement learning. The plan is [docs/plan.md](docs/plan.md).

## Status

Fresh start (2026-12-11).

- **Phase 1 done, negative** ([docs/phase1.md](docs/phase1.md)): the whole-brain spiking model
  ([python/flybrain](python/flybrain): FlyWire 783, Shiu et al.'s LIF on the GPU, both eyes mapped through FlyWire's
  column map) drives SuperTuxKart through DNa02 with no training. FlyWire's wiring carries visual input to DNa02
  where shuffled wiring mostly doesn't. But the left DNa02 saturates whatever the eyes see, and the index has no
  relation to the road. Steering by it does worse than driving straight.
- **Phase 2 done, negative** ([docs/phase2.md](docs/phase2.md)): a PPO-trained readout over all descending
  neurons drives about 1.2 laps of lighthouse in 180 s (shuffled-wiring control: 1.0). The same training on raw
  pixels drives 2.6 to 3 laps. The brain's output carries too little about the road, and FlyWire's wiring isn't
  clearly better than shuffled. Next: feed the readout more of the brain, or tune the encoder by evolution.
- [legacy/stk-flyvis](legacy/stk-flyvis) is the working SuperTuxKart fly from v1: a flyvis optic lobe with a
  DAgger-trained readout that drives laps on its training tracks. It has the reusable game bridge (pystk2 setup,
  a centre-line expert that labels any state, exact high-detail replays for video).
- Everything else from v1 (the Rust rate-model brain, Snake, Doom, the parked Mario Kart frontend and every earlier
  note) is on the `archive/flyplay-v1` branch and the `flyplay-v1` tag.

## Local data

Large files live in the gitignored `data/` and `results/` folders: `data/flywire` (FlyWire release 783 tables),
`data/flyvis` and `data/flyvis-env` (flyvis models and the Python environment), `data/stk` (SuperTuxKart's DLL
pack and assets), and `results/stk-fv` (the v1 fly's readouts and videos).

## Licence

MIT or Apache-2.0, at your option.
