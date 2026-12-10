# Getting the FlyWire data

FlyPlay reads the FlyWire public release as downloaded from FlyWire Codex. The files are large and are not stored in this repo; they go in `data/`, which git ignores.

## Download

Codex asks you to sign in and accept the data's terms before downloading, so this is a manual step.

1. Go to [codex.flywire.ai](https://codex.flywire.ai), sign in, and open the download page (**Download Data**).
2. Pick the latest public release (FlyPlay was written against 783).
3. Download these three files into `data/flywire/`, keeping their names:

| File | Columns FlyPlay uses |
| --- | --- |
| `neurons.csv.gz` | `root_id`, `nt_type` |
| `classification.csv.gz` | `root_id`, `super_class`, `cell_type`, `hemibrain_type`, `side` |
| `connections.csv.gz` | `pre_root_id`, `post_root_id`, `syn_count` |

Columns are matched by name, so extra columns are fine. Plain `.csv` works too.

If Codex offers an unthresholded connections file, either one works: FlyPlay sums each neuron pair over neuropils and then applies its own threshold.

## Build the graph

```powershell
cargo run --release -p flyplay-cli -- import --dir data/flywire --out data/flywire.bin
```

This keeps neuron pairs with at least 5 synapses in total (`--min-syn`), signs every edge by the presynaptic neuron's predicted transmitter, and prints the edge count. Acetylcholine is excitatory; GABA and glutamate are inhibitory. Dopamine, serotonin, octopamine and unknown transmitters get `--modulatory-sign` (default `1`); the value is saved in the graph's provenance.

Then check the size and speed:

```powershell
cargo run --release -p flyplay-cli -- stats --graph data/flywire.bin
```

## Build the controls

```powershell
cargo run --release -p flyplay-cli -- control --graph data/flywire.bin --kind random --seed 1 --out data/random-1.bin
```

```powershell
cargo run --release -p flyplay-cli -- control --graph data/flywire.bin --kind type-shuffle --seed 1 --out data/shuffle-1.bin
```

Make one per seed. Both keep every neuron's in-degree, out-degree and output sign; `type-shuffle` also keeps how many edges run between each pair of cell types.

## Check names before trusting the config

`configs/real.toml` names cell types for the eyes (`R7`, `R8`, `R1-6`) and the steering neurons (`DNa01`, `DNa02`). `flyplay probe` prints how many neurons each matched. If a count is zero or surprising, look up the names in the classification file and fix the config.

## Terms and citation

Follow the terms of use on the FlyWire site, and cite:

- Dorkenwald et al., "Neuronal wiring diagram of an adult brain", *Nature*, 2024.
- Schlegel et al., "Whole-brain annotation and multi-connectome cell typing of *Drosophila*", *Nature*, 2024 (cell types).
- Eckstein et al., "Neurotransmitter classification from electron microscopy images at synaptic sites in *Drosophila melanogaster*", *Cell*, 2024 (transmitter predictions).
