# Demo: a fruit fly's connectome playing Doom

The FlyWire connectome (139,255 neurons, 3.7 million connections) plays ViZDoom's health gathering. Its eyes get a 32 × 32 grey image of the screen; the fly walks forward, and its two steering descending neurons (DNa01, DNa02) on each side decide when to turn left or right. The floor slowly drains health, so it has to find medkits to stay alive. No learned network sits between the screen and the steering neurons: Stage A only tuned one gain per cell type (8,779 numbers) by evolution strategies.

## Watch it

One-time setup: build the Rust side, the Python side (needs [uv](https://docs.astral.sh/uv/)), and the connectome (see [data.md](data.md)).

```powershell
cargo build --release
```

```powershell
cd python; uv sync; cd ..
```

Watch the trained fly live, in a game window at Doom's own speed:

```powershell
.\target\release\flyplay watch --gains results/stage-a/flywire/best.tsv --live
```

Record it to a video instead (or as well), with the fly's eye view, its steering signal, health and medkits beside the game:

```powershell
.\target\release\flyplay watch --gains results/stage-a/flywire/best.tsv --record results/demo/trained --episodes 5
```

Leave out `--gains` to watch the untrained fly. `--seed` picks the episode; the default, 2,000,000 onward, is a range the fly never trained or was selected on. Each episode lasts at most one minute (2,100 game tics).

## The recorded demo

- `results/demo/fly-plays-doom.mp4`: the trained fly on a fresh episode (seed 2,000,003). It survives the full minute and picks up 22 medkits, close to its average, so the clip is typical rather than its best.
- `results/demo/untrained-same-episode.mp4`: the untrained fly on the same episode: 6 medkits, dead after 27 seconds.
- `results/demo/trained/seed-2000000` to `seed-2000004`: five fresh episodes in a row, unpicked. 3 of 5 survive the minute (27, 22 and 29 medkits); the other two die after 16 and 36 seconds.

(`results/` is not in git; regenerate the videos with the commands above.)

## How good is it

Scored on 128 fresh episodes (seeds 3,000,000 onward), none used in training or to choose the checkpoint:

| Fly | Medkits per episode | Survived the full minute |
| --- | --- | --- |
| Random moves | 0.98 ± 0.18 | 0 / 128 |
| Untrained connectome | 6.05 ± 0.78 | 3 / 128 |
| **Trained (Stage A, generation 35)** | **20.80 ± 1.46** | **98 / 128** |

The untrained connectome already steers toward medkits from what it sees (flipping its images left to right drops it to 1.73; see [notes/2026-12-10-doom-baselines.md](notes/2026-12-10-doom-baselines.md)). Stage A more than tripled that.

The video renders the game in colour at 640 × 480 for people; the fly still sees the same 32 × 32 grey image it trained on, and scores the same with this render (21.2 ± 2.0 medkits on 32 of the test episodes).

## How it was trained

```powershell
.\target\release\flyplay evolve --config configs/stage-a.toml --generations 60 --out results/stage-a/flywire
```

60 generations of 32 brains took 65 minutes on a 16-thread desktop CPU. Validation (32 episodes, seeds 0–31) rose from 6.2 medkits at the start to 23.1 at generation 35, then levelled off around 19–22; `best.tsv` is generation 35.
