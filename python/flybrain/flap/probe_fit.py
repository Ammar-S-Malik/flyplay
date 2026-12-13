"""Step B3: linear probes for the gap's height. How well does each set of neurons predict where the next gap is
relative to the fly? (Recorded by probe_record.py.)

Ridge regression (probes/probe_fit.py's cross-validation: penalty from a grid, 4 folds held out by game) from
each feature set's rates at a decision to the gap offset at that decision. The features are the rates over the
40 ms after the decision's view, so the brain has 40 ms to respond. Sets:

  pixels         ray-cast column luminance and its change (no brain): the ceiling for a linear readout
  eye input      the photoreceptor or T4/T5 groups the eyes drive
  optic lobe     every optic-lobe intrinsic group
  VPN            visual projection neurons
  central        central brain
  descending     descending neurons
  DNg02          the summed DNg02 rate alone

Prints held-out R^2 and correlation per set and recording, and writes them to --out (CSV).

  data/flyvis-env/Scripts/python.exe -I python/flybrain/flap/probe_fit.py results/flap/probe/* --out results/flap/probe/fit.csv
"""

from __future__ import annotations

import argparse
import os
import sys

os.environ.setdefault("OMP_NUM_THREADS", "6")
os.environ.setdefault("MKL_NUM_THREADS", "6")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "probes"))
from probe_fit import cv_ridge  # noqa: E402

EYE_TYPES = ("R1-6", "R7", "R8", "L1", "L2", "T4a", "T4b", "T4c", "T4d", "T5a", "T5b", "T5c", "T5d")


def sets(d) -> dict[str, np.ndarray]:
    names = d["names"]
    sc = d["super_class"]
    types = np.array([n.rsplit("_", 1)[0] for n in names])
    gr = d["groups"].astype(np.float32)
    out = {"pixels": np.concatenate([d["pixels"], d["dpixels"]], 1).astype(np.float32)}
    masks = {
        "eye input": np.isin(types, EYE_TYPES),
        "optic lobe": (sc == "optic") & ~np.isin(types, EYE_TYPES),
        "VPN": sc == "visual_projection",
        "central": sc == "central",
        "descending": sc == "descending",
        "DNg02": np.char.startswith(types.astype(str), "DNg02"),
    }
    for k, m in masks.items():
        x = gr[:, m]
        if k == "DNg02":
            x = x.sum(1, keepdims=True)
        else:
            x = x[:, x.std(0) > 0]  # drop silent groups
        out[k] = x
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("dirs", nargs="+")
    p.add_argument("--out", default="results/flap/probe/fit.csv")
    p.add_argument("--max-rows", type=int, default=8000, help="subsample decisions (keeps the dual solve small)")
    a = p.parse_args()
    rows = []
    for dname in a.dirs:
        path = os.path.join(dname, "probe.npz")
        if not os.path.exists(path):
            continue
        d = np.load(path, allow_pickle=False)
        y = d["offset"].astype(np.float32)
        game = d["game"]
        rng = np.random.default_rng(0)
        keep = np.sort(rng.choice(len(y), min(len(y), a.max_rows), replace=False))
        for k, x in sets(d).items():
            if x.shape[1] == 0:
                r2, r, alpha = 0.0, 0.0, float("nan")
            else:
                r2, r, alpha = cv_ridge(x[keep], y[keep], game[keep])
            rows.append(dict(recording=os.path.basename(dname.rstrip("/\\")), features=k, n_features=x.shape[1],
                             r2=round(float(r2), 3), r=round(float(r), 3), alpha=alpha))
            print(f"{rows[-1]['recording']:<22} {k:<12} features {x.shape[1]:6d}  R2 {r2:6.3f}  r {r:6.3f}", flush=True)
    pd.DataFrame(rows).to_csv(a.out, index=False)


if __name__ == "__main__":
    main()
