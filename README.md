# flyplay

The FlyWire fruit-fly connectome drives a simulated fly body (NeuroMechFly v2, through FlyGym): it sees through compound eyes and steers the walking legs, tested against random-wiring controls. Written in Rust, with the body in Python worker processes. Doom and Snake, the earlier games, are kept as finished results and regression checks; see [docs/body-plan.md](docs/body-plan.md).

## Status

Milestones 1 and 2 run on the real FlyWire connectome (release 783). Activity is stable and food side reaches the steering neurons, but only briefly; the untrained fly does not yet beat random moves at Snake ([notes](docs/notes/2026-12-09-steering-diagnosis.md)). Doom runs end to end: health gathering plays through `configs/doom.toml`, where the untrained real connectome, with a change-based readout, picks up 6.05 medkits per episode against 0.98 for random moves and 3.09 for 10 random and shuffled control graphs, and steers toward medkits from what it sees ([baselines](docs/notes/2026-12-10-doom-baselines.md), [vision notes](docs/notes/2026-12-09-doom-vision.md), [speed notes](docs/notes/2026-12-09-doom-speed.md)). Evolution strategies on health gathering (Stage A) raised that to 20.8 medkits per episode on 128 fresh episodes, surviving 98 of them ([demo](docs/demo.md)). The fly body now walks and sees: FlyGym bodies run from Rust, and their compound eyes drive FlyWire's photoreceptors; untrained, the fly doesn't yet steer to bright pillars better than every control ([notes](docs/notes/2026-12-10-body-t1.md)). The main goal is the fly walking through a Doom level, planned in [docs/doom-level-plan.md](docs/doom-level-plan.md); [docs/body-plan.md](docs/body-plan.md) is the design record for the body. [docs/design.md](docs/design.md) holds the overall design and [docs/doom-plan.md](docs/doom-plan.md) the finished Doom phase.

| Crate | Does |
| --- | --- |
| `connectome` | FlyWire CSV import, binary CSR graph, degree-matched random and cell-type-shuffle controls, synthetic test graphs |
| `snake` | Batched headless Snake, 15 seeded layouts (A–J train, K–O held out), egocentric 32×32 renderer |
| `brain` | Batched leaky rate model over the whole graph, lesions, steering readout from descending neurons |
| `vision` | v1: each half of the image drives that eye's photoreceptors |
| `train` | Closed-loop rollouts on any game through an `Env` trait, a random-action baseline, and a ridge decoder for readout tests |
| `doom` | ViZDoom games as an `Env`, one Python worker process per game (`python/doom/worker.py`) |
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

For Doom, set up the Python side once (needs [uv](https://docs.astral.sh/uv/); it installs Python 3.12 and ViZDoom in `python/.venv`):

```powershell
cd python; uv sync; cd ..
```

```powershell
cargo run --release -p flyplay-cli -- play --config configs/doom.toml --games 32
```

Add `--random` for the random-moves baseline.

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
