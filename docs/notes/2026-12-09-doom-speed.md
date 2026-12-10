# ViZDoom speed on this machine (2026-12-09)

Doom plan step 1. ViZDoom 1.3.3 on Python 3.12 (the system default, 3.15, is newer than ViZDoom supports), 16 logical CPUs, Windows 11.

## Setup

```powershell
cd python
uv sync
uv run python doom/speed_check.py --decisions 3000 --workers 1,4,8,16
```

ViZDoom bundles Freedoom and all three scenarios in the plan: `health_gathering`, `defend_the_center` and `health_gathering_supreme`. Health gathering's buttons are turn left, turn right and move forward; it gives +1 per tic alive and −100 for death, and ends after 2,100 tics.

## Results

Health gathering, 160×120 grey, no window, sound or HUD, frame skip 4 (one decision = 4 tics), random moves, each frame shrunk to 32×32.

| Workers | Decisions/s | Tics/s | Per worker | Start-up |
| --- | --- | --- | --- | --- |
| 1 | 5,090 | 20,361 | 5,090 | 1.0 s |
| 4 | 12,068 | 48,274 | 3,017 | 1.2 s |
| 8 | 15,272 | 61,087 | 1,909 | 1.8 s |
| 16 | 16,757 | 67,029 | 1,047 | 3.1 s |

Random moves last about 125 decisions (500 tics) per episode. The very first launch took about 12 s; later launches take 1–3 s.

## What this means

- **The brain is the bottleneck, not Doom.** 16 brains on the real connectome take 3.7 ms per simulation step; at 10 steps per decision that is about 430 brain decisions per second, about 12× slower than a single ViZDoom process. One or two game workers keep the brain fed, leaving the other cores for the simulator.
- **A rough Stage A budget.** 200 brains × one episode of ~300 decisions = 60,000 decisions, about 2.3 minutes per generation at 430 decisions/s. Fewer simulation steps per decision (5 instead of 10) would halve that.
- The plan's worry that ViZDoom is too slow to evolve on does not apply at these settings.
