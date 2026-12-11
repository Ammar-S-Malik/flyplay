"""Fit FlyPlay's linear readout (plan milestone 6): ridge regression from a neuron population's
rates and their changes to the scripted expert's steer, accelerator and brake.

Data sets, all aggregated (DAgger):
  --rec REC_FOLDER:FEAT_FOLDER   an expert recording (record.py) and its features (flyplay features)
  --drive DRIVE_FOLDER           a closed-loop run (flyplay drive): features.bin + labels.bin
Held-out tracks, stalled frames and decisions after an episode ended are left out. The penalty is
chosen by steering R^2 on every fifth episode, then the readout is refitted on everything.
Writes FLYRD001 for `flyplay drive`.

  python stk/fit_readout.py --rec ../results/stk-m5/rec:../results/stk-m5/feat/flywire-g2 --out readout.bin
"""

from __future__ import annotations

import argparse
import csv
import os
import struct

import numpy as np

from probe import HELD_OUT, load_features, r2, ridge_fit, ridge_predict, with_change


def load_drive_labels(folder: str) -> np.ndarray:
    with open(os.path.join(folder, "labels.bin"), "rb") as f:
        head = f.read(20)
        assert head[:8] == b"FLYLAB01", folder
        e, d, k = struct.unpack("<III", head[8:])
        return np.fromfile(f, dtype=np.float32).reshape(e, d, k)


def gather(a):
    """Lists of per-episode (features with change, targets[d, 3], keep mask) and the neuron ids."""
    eps, neurons = [], None
    for spec in a.rec:
        rec, feat = spec.split(":", 1) if ":" in spec[2:] else spec.rsplit(":", 1)
        lab = np.load(os.path.join(rec, "labels.npz"))
        x = with_change(load_features(feat))
        neurons = neurons or read_neurons(feat)
        y = np.stack([lab["steer"], lab["accel"], lab["brake"]], axis=2)
        for e, track in enumerate(lab["track"]):
            if track not in HELD_OUT:
                eps.append((x[e], y[e], lab["stuck"][e] < 0.5))
    for folder in a.drive:
        x = with_change(load_features(folder))
        lab = load_drive_labels(folder)
        neurons = neurons or read_neurons(folder)
        for e in range(len(x)):
            eps.append((x[e], lab[e, :, :3], lab[e, :, 4] > 0.5))
    return eps, neurons


def read_neurons(folder: str):
    path = os.path.join(folder, "neurons.csv")
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return [int(r["index"]) for r in csv.DictReader(f)]


def stack(eps):
    x = np.concatenate([e[0][e[2]] for e in eps])
    y = np.concatenate([e[1][e[2]] for e in eps])
    return x, y


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--rec", action="append", default=[])
    p.add_argument("--drive", action="append", default=[])
    p.add_argument("--neurons-from", help="a features folder whose neurons.csv lists the population")
    p.add_argument("--lambdas", default="0.0001,0.001,0.01,0.1,1")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    eps, neurons = gather(a)
    if a.neurons_from:
        neurons = read_neurons(a.neurons_from)
    assert neurons, "no neurons.csv found: pass --neurons-from"
    val = eps[4::5]
    fit = [e for i, e in enumerate(eps) if i % 5 != 4]
    xf, yf = stack(fit)
    xv, yv = stack(val)
    best = None
    for lam in [float(v) for v in a.lambdas.split(",")]:
        s = r2(yv[:, 0], ridge_predict(ridge_fit(xf, yf[:, 0], lam), xv))
        if best is None or s > best[0]:
            best = (s, lam)
    _, lam = best
    x, y = stack(eps)
    mu, sd, _, _ = ridge_fit(x, y[:, 0], lam)
    scale = np.where(np.isinf(sd), 0.0, 1.0 / sd)
    ws, bs = [], []
    for k in range(3):
        _, _, w, b = ridge_fit(x, y[:, k], lam)
        ws.append(w)
        bs.append(b)
    n = len(neurons)
    assert x.shape[1] == 2 * n, (x.shape, n)
    with open(a.out, "wb") as f:
        f.write(b"FLYRD001" + struct.pack("<II", n, 3))
        f.write(np.asarray(neurons, dtype=np.uint32).tobytes())
        for arr in [mu, scale, np.stack(ws), np.asarray(bs)]:
            f.write(np.asarray(arr, dtype=np.float32).tobytes())
    print(f"readout: {len(eps)} episodes, {len(x)} decisions, lambda {lam:g}, validation steer R2 {best[0]:.3f} -> {a.out}")


if __name__ == "__main__":
    main()
