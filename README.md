# flyplay

The goal: the FlyWire fruit-fly connectome races SuperTuxKart, a free 3D kart racer. It sees the race through its photoreceptors; the connectome stays fixed, and a readout trained by imitating the game's AI turns its descending neurons' activity into steering, accelerator and brake. Every claim is tested against the pixels alone and against random-wiring controls. Written in Rust, with games run in Python worker processes. The plan is [docs/plan.md](docs/plan.md); Snake, Doom and the simulated fly body are earlier work kept as results and regression checks.

## Status

Milestones 1 and 2 run on the real FlyWire connectome (release 783). Activity is stable and food side reaches the steering neurons, but only briefly ([notes](docs/notes/2026-12-09-steering-diagnosis.md)). On Doom's health gathering, the untrained real connectome, with a change-based readout, picks up 6.05 medkits per episode against 0.98 for random moves and 3.09 for 10 random and shuffled control graphs, and steers from what it sees ([baselines](docs/notes/2026-12-10-doom-baselines.md)). Evolution strategies (Stage A) raised that to 20.8 medkits per episode in about an hour of training ([demo](docs/demo.md)). The simulated fly body (FlyGym) walks and sees, but its physics made training take days, so it is parked. **SuperTuxKart** runs through pystk2 on the Doom bridge. A first round with evolved gains and a fixed steering readout didn't beat a randomly wired brain ([Stage A](docs/notes/2026-12-11-stk-stage-a.md)), so the plan now trains a readout over all 1,305 descending neurons by imitating the game's AI, as other fly-connectome game projects do ([survey](docs/notes/2026-12-11-related-projects.md)). See [docs/plan.md](docs/plan.md). Super Mario Kart was dropped because it needs a dump of your own cartridge.

| Crate | Does |
| --- | --- |
| `connectome` | FlyWire CSV import, binary CSR graph, degree-matched random and cell-type-shuffle controls, synthetic test graphs |
| `snake` | Batched headless Snake, 15 seeded layouts (A–J train, K–O held out), egocentric 32×32 renderer |
| `brain` | Batched leaky rate model over the whole graph, lesions, steering readout from descending neurons |
| `vision` | v1: each half of the image drives that eye's photoreceptors |
| `train` | Closed-loop rollouts on any game through an `Env` trait, a random-action baseline, and a ridge decoder for readout tests |
| `doom` | ViZDoom games as an `Env`, one Python worker process per game (`python/doom/worker.py`) |
| `body`, `wad`, `arena` | Parked: FlyGym fly bodies driven from Rust, and Freedoom maps built as MuJoCo rooms |
| `cli` | The `flyplay` command: import, controls, stats, probe, diagnose, decode, play, evolve, watch |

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
