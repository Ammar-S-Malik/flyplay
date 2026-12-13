"""Summarise phase1-drive.sh runs: metres, rescues, and whether DNa02's index follows the road.

Per condition (folder) over its episodes: mean metres and rescues; `steering` the share of decisions
where DNa02's index isn't 0 (a silent brain drives straight); `index` its mean (the left/right bias);
`corr` the correlation of the index with the expert's steering label for the same state, pooled over
the episodes' unstuck decisions (only meaningful where `steering` is well above 0).

  python analyze_drive.py results/phase1/drive-t4t5-20 [more folders]
"""

import glob
import os
import sys

import numpy as np
import pandas as pd


def summary(root: str) -> pd.DataFrame:
    rows = []
    for d in sorted(glob.glob(os.path.join(root, "*", ""))):
        files = sorted(glob.glob(os.path.join(d, "*.npz")))
        if not files:
            continue
        ep = [np.load(f) for f in files]
        idx = np.concatenate([e["index"][e["stuck"] == 0] for e in ep])
        exs = np.concatenate([e["expert_steer"][e["stuck"] == 0] for e in ep])
        csv = pd.read_csv(os.path.join(d, "episodes.csv"), header=None,
                          names=["track", "seed", "policy", "wiring", "sign", "metres", "rescues", "corr", "on_road", "n"])
        rows.append({
            "condition": os.path.basename(os.path.normpath(d)),
            "metres": csv.metres.mean(), "per_track": "/".join(f"{m:.0f}" for m in csv.metres),
            "rescues": csv.rescues.mean(), "on_road": csv.on_road.mean(),
            "steering": float((idx != 0).mean()), "index": float(idx.mean()),
            "corr": float(np.corrcoef(idx, exs)[0, 1]) if idx.std() > 0 else 0.0,
        })
    return pd.DataFrame(rows)


if __name__ == "__main__":
    pd.set_option("display.width", 200)
    for root in sys.argv[1:]:
        print(f"\n{root}")
        print(summary(root).round(2).to_string(index=False))
