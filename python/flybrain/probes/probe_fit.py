"""Linear probes: how well does each set of neurons predict the expert's steering? (Recorded by probe_record.py.)

Ridge regression from pooled rates (and their exponential average) to the expert's steering, scored on held-out
races (4 folds by race), R^2 and correlation. Feature sets: the pixel baseline, the descending neurons the
phase 2 readout used, the neurons that synapse onto them, and each super class. The ridge penalty is chosen
per set from a grid by the same cross-validation.

    python python/flybrain/probes/probe_fit.py results/probe/flywire results/probe/shuffle0
"""

from __future__ import annotations

import os
import sys

os.environ.setdefault("OMP_NUM_THREADS", "6")
os.environ.setdefault("MKL_NUM_THREADS", "6")
import numpy as np  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import connectome  # noqa: E402

ALPHAS = [1e0, 1e1, 1e2, 1e3, 1e4, 1e5]


def ema(x, race, t, keep):
    """Exponential average along each race's time order."""
    out = np.empty_like(x)
    for r in np.unique(race):
        ix = np.flatnonzero(race == r)
        ix = ix[np.argsort(t[ix], kind="stable")]
        acc = np.zeros(x.shape[1], np.float32)
        for i in ix:
            acc = keep * acc + (1 - keep) * x[i]
            out[i] = acc
    return out


def cv_ridge(x, y, race, folds=4):
    """Best (R^2, r, alpha) over ALPHAS, scored on held-out races; solved in the dual (rows < columns)."""
    races = np.unique(race)
    fold = {r: i % folds for i, r in enumerate(races)}
    f = np.array([fold[r] for r in race])
    preds = {a: np.zeros_like(y) for a in ALPHAS}
    for k in range(folds):
        tr, te = f != k, f == k
        mu, sd = x[tr].mean(0), x[tr].std(0) + 1e-3
        xtr, xte = (x[tr] - mu) / sd, (x[te] - mu) / sd
        ym = y[tr].mean()
        if xtr.shape[1] < xtr.shape[0]:
            g = xtr.T @ xtr
            b = xtr.T @ (y[tr] - ym)
            for a in ALPHAS:
                w = np.linalg.solve(g + a * np.eye(len(g)), b)
                preds[a][te] = xte @ w + ym
        else:
            kmat = xtr @ xtr.T
            kte = xte @ xtr.T
            for a in ALPHAS:
                c = np.linalg.solve(kmat + a * np.eye(len(kmat)), y[tr] - ym)
                preds[a][te] = kte @ c + ym
    best = None
    for a in ALPHAS:
        r2 = 1 - ((y - preds[a]) ** 2).sum() / ((y - y.mean()) ** 2).sum()
        r = np.corrcoef(y, preds[a])[0, 1]
        if best is None or r2 > best[0]:
            best = (r2, r, a)
    return best


def dn_inputs(min_syn=20):
    """Groups holding a neuron with at least `min_syn` synapses onto descending neurons (any sign)."""
    c = connectome.load()
    dn = np.zeros(len(c.cells), bool)
    dn[c.cells.index[c.cells["super_class"].eq("descending")]] = True
    pre, post, w = np.asarray(c.pre), np.asarray(c.post), np.abs(np.asarray(c.weight, dtype=np.float64))
    m = dn[post]
    tot = np.bincount(pre[m], weights=w[m], minlength=len(dn))
    cells = c.cells
    key = cells["type"].fillna("untyped").astype(str) + "_" + cells["side"].fillna("na").astype(str)
    return set(key[(tot >= min_syn) & ~dn])


def main():
    up = None
    for d in sys.argv[1:]:
        z = np.load(os.path.join(d, "probe.npz"))
        g, px = z["groups"].astype(np.float32), z["pixels"].astype(np.float32)  # float32 keeps memory down
        y, race, t = z["steer"].astype(np.float64), z["race"], z["t"]
        names, sc = z["names"], z["super_class"]
        if up is None:
            up = dn_inputs()
        live = g.std(0) > 0
        sets = {"pixels": None, "descending": sc == "descending", "inputs to descending": np.isin(names, list(up))}
        for s in ["central", "visual_projection", "ascending", "optic", "visual_centrifugal"]:
            sets[s] = sc == s
        sets["all"] = np.ones(len(names), bool)
        print(f"\n== {d}: {len(y)} decisions, {live.sum()} of {len(names)} groups active, steer sd {y.std():.3f}")
        print(f"{'set':24s} {'groups':>6s}  {'R2 now':>7s} {'r':>6s}  {'R2 +ema':>7s} {'r':>6s}  {'R2 +slow':>8s} {'r':>6s}")
        for name, m in sets.items():
            x = px if m is None else g[:, m & live]
            cols = x.shape[1]
            x1 = np.concatenate([x, ema(x, race, t, 0.7)], 1)
            res = [cv_ridge(x, y, race), cv_ridge(x1, y, race)]
            if cols <= 4000:  # the slow average too, where memory allows
                res.append(cv_ridge(np.concatenate([x1, ema(x, race, t, 0.95)], 1), y, race))
            print(f"{name:24s} {cols:6d}  " + "  ".join(f"{r2:7.3f} {r:6.3f}" for r2, r, _ in res), flush=True)


if __name__ == "__main__":
    main()
