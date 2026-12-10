# flyplay

The FlyWire fruit-fly connectome plays Snake from pixels, tested against random-wiring controls. Written in Rust.

## Status

Milestones 1 and 2 run on the real FlyWire connectome (release 783). Activity is stable and food side reaches the steering neurons, but only briefly; the untrained fly does not yet beat random moves at Snake ([notes](docs/notes/2026-12-09-steering-diagnosis.md)). Next: an environment trait, then evolution strategies. See [docs/design.md](docs/design.md) for the plan and [docs/doom-plan.md](docs/doom-plan.md) for moving to Doom.

| Crate | Does |
| --- | --- |
| `connectome` | FlyWire CSV import, binary CSR graph, degree-matched random and cell-type-shuffle controls, synthetic test graphs |
| `snake` | Batched headless Snake, 15 seeded layouts (A–J train, K–O held out), egocentric 32×32 renderer |
| `brain` | Batched leaky rate model over the whole graph, lesions, steering readout from descending neurons |
| `vision` | v1: each half of the image drives that eye's photoreceptors |
| `train` | Closed-loop rollouts, a random-action baseline, and a ridge decoder for readout tests |
| `cli` | The `flyplay` command: import, controls, stats, probe, diagnose, decode, play |

## Quick start

Without the real data, try the pipeline on a synthetic graph (it says nothing about the fly):

```powershell
cargo run --release -p flyplay-cli -- synth --out data/synth.bin
```

```powershell
cargo run --release -p flyplay-cli -- probe --config configs/synth.toml
```

```powershell
cargo run --release -p flyplay-cli -- play --config configs/synth.toml --games 64
```

With the real data, follow [docs/data.md](docs/data.md), then run `probe`, `diagnose`, `decode` and `play` with `configs/real.toml`. `probe` prints the milestone 2 gate; `diagnose` and `decode` trace the signal from the eyes to the steering neurons.

Run the tests with `cargo test --workspace`.

## Data

The connectome comes from the FlyWire public release ([FlyWire Codex](https://codex.flywire.ai)).
The files are large and are not stored in this repo: they go in `data/`, which git ignores.
Please follow FlyWire's terms of use and cite Dorkenwald et al., *Nature*, 2024.

## License

Licensed under either of

- Apache License, Version 2.0 ([LICENSE-APACHE](LICENSE-APACHE))
- MIT license ([LICENSE-MIT](LICENSE-MIT))

at your option.
