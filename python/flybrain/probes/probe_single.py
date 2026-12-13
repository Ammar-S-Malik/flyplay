"""Linear probes on single neurons: does any set of individual neurons predict the expert's steering?

Like probe_fit.py, but on the per-neuron spike counts probe_record.py saves for every neuron outside the optic lobe
and the sensory neurons. Features per neuron: the count in the decision's 20 ms window and two exponential
averages of it (0.7 and 0.95 per decision). Kernel ridge regression, built over column chunks to keep memory low,
scored on held-out races (4 folds by race). Neurons that never spike are dropped.

    python python/flybrain/probes/probe_single.py results/probe/flywire results/probe/shuffle0
"""

from __future__ import annotations

import os
import sys

os.environ.setdefault("OMP_NUM_THREADS", "6")
os.environ.setdefault("MKL_NUM_THREADS", "6")
import numpy as np  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import connectome  # noqa: E402

ALPHAS = [1e1, 1e2, 1e3, 1e4, 1e5, 1e6]
CHUNK = 2000


def order(race, t):
    """Row indices as (race, time) so averages can run along time."""
    rs = np.unique(race)
    idx = np.stack([np.flatnonzero(race == r)[np.argsort(t[race == r], kind="stable")] for r in rs])
    return idx  # races x T


def features(x, idx):
    """Counts plus their 0.7 and 0.95 exponential averages along each race (rows in the original order)."""
    x3 = x[idx]  # races x T x c
    out = [x3]
    for keep in (0.7, 0.95):
        e = np.empty_like(x3)
        acc = np.zeros_like(x3[:, 0])
        for t in range(x3.shape[1]):
            acc = keep * acc + (1 - keep) * x3[:, t]
            e[:, t] = acc
        out.append(e)
    f = np.concatenate(out, 2)
    res = np.empty((x.shape[0], f.shape[2]), np.float32)
    res[idx.reshape(-1)] = f.reshape(-1, f.shape[2])
    return res


def probe(get, ncols, y, race, idx, folds=4):
    """Kernel ridge over column chunks. get(cols) -> rows x len(cols) float32. Returns best (R^2, r, alpha)."""
    races = np.unique(race)
    f = np.array([{r: i % folds for i, r in enumerate(races)}[r] for r in race])
    preds = {a: np.zeros_like(y) for a in ALPHAS}
    for k in range(folds):
        tr, te = np.flatnonzero(f != k), np.flatnonzero(f == k)
        ktr = np.zeros((len(tr), len(tr)))
        kte = np.zeros((len(te), len(tr)))
        for c0 in range(0, ncols, CHUNK):
            x = features(get(np.arange(c0, min(ncols, c0 + CHUNK))), idx)
            mu, sd = x[tr].mean(0), x[tr].std(0) + 1e-3
            xtr, xte = (x[tr] - mu) / sd, (x[te] - mu) / sd
            ktr += xtr @ xtr.T
            kte += xte @ xtr.T
        ym = y[tr].mean()
        for a in ALPHAS:
            preds[a][te] = kte @ np.linalg.solve(ktr + a * np.eye(len(tr)), y[tr] - ym) + ym
    best = None
    for a in ALPHAS:
        r2 = 1 - ((y - preds[a]) ** 2).sum() / ((y - y.mean()) ** 2).sum()
        r = np.corrcoef(y, preds[a])[0, 1]
        if best is None or r2 > best[0]:
            best = (r2, r, a)
    return best


def main():
    c = connectome.load()
    sc_all = c.cells["super_class"].fillna("na").to_numpy()
    dn = sc_all == "descending"
    pre, post, w = np.asarray(c.pre), np.asarray(c.post), np.abs(np.asarray(c.weight, dtype=np.float64))
    m = dn[post]
    onto_dn = np.bincount(pre[m], weights=w[m], minlength=len(dn))
    for d in sys.argv[1:]:
        z = np.load(os.path.join(d, "probe.npz"))
        s, si = z["single"], z["single_index"]
        y, race, t = z["steer"].astype(np.float64), z["race"], z["t"]
        idx = order(race, t)
        live = s.max(0) > 0
        sc = sc_all[si]
        sets = {
            "descending": sc == "descending",
            "inputs to descending (>=20 syn)": (onto_dn[si] >= 20) & (sc != "descending"),
            "visual_projection": sc == "visual_projection",
            "central": sc == "central",
            "all outside optic+sensory": np.ones(len(si), bool),
        }
        print(f"\n== {d}: {len(y)} decisions, {live.sum()} of {len(si)} neurons spike")
        px = z["pixels"].astype(np.float32)
        r2, r, a = probe(lambda cols: px[:, cols], px.shape[1], y, race, idx)
        print(f"{'pixels':34s} {px.shape[1]:6d}  R2 {r2:6.3f}  r {r:6.3f}  alpha {a:g}", flush=True)
        for name, mask in sets.items():
            cols = np.flatnonzero(mask & live)
            r2, r, a = probe(lambda cc: s[:, cols[cc]].astype(np.float32), len(cols), y, race, idx)
            print(f"{name:34s} {len(cols):6d}  R2 {r2:6.3f}  r {r:6.3f}  alpha {a:g}", flush=True)


if __name__ == "__main__":
    main()
