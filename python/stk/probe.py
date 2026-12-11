"""Milestone 5 probe: can the expert's steering be read linearly from a set of features?

Features per decision: either neuron rates from `flyplay features` (rate and its change since the
last decision) or the 32x32 pixels themselves (and their change). Ridge regression to the expert's
steering, fitted on training-track episodes, with the penalty chosen on held-out training-track
episodes, then scored as R^2 on held-out episodes of the training tracks and on the held-out tracks.
Stalled frames (rescue pending) are left out. Also: brake predicted by the same ridge, as AUC.

  python stk/probe.py --rec ../results/stk-m5/rec --feat real=../results/stk-m5/feat/real-g4 --pixels
"""

from __future__ import annotations

import argparse
import os
import struct

import numpy as np

HELD_OUT = {"cornfield_crossing", "snowmountain"}


def load_features(folder: str) -> np.ndarray:
    with open(os.path.join(folder, "features.bin"), "rb") as f:
        head = f.read(20)
        assert head[:8] == b"FLYFEAT1", folder
        e, d, n = struct.unpack("<III", head[8:])
        return np.fromfile(f, dtype=np.float32).reshape(e, d, n)


def load_frames(folder: str, shape: str = "", pool: int = 1, cue: int = 0) -> np.ndarray:
    """Frames as 0-1 floats. `shape` ("W,H,C") reads a column-view frame, block-averaged by `pool`.
    `cue` > 0: the frames carry a look-ahead cue of that many bytes in their tail (left out here)."""
    with open(os.path.join(folder, "frames.bin"), "rb") as f:
        head = f.read(20)
        e, d, s = struct.unpack("<III", head[8:])
        raw = np.fromfile(f, dtype=np.uint8).reshape(e, d, s * s)
    if not shape:
        return (raw / 255.0).astype(np.float32)
    w, h, c = (int(v) for v in shape.split(","))
    assert w * h * c == s * s or (cue and w * h * c + cue <= s * s), (shape, s, cue)
    raw = raw[:, :, : w * h * c]
    out = np.empty((e, d, (h // pool) * (w // pool) * c), dtype=np.float32)
    for i in range(e):  # one episode at a time, to keep memory down
        x = raw[i].reshape(d, h // pool, pool, w // pool, pool, c).astype(np.float32).mean(axis=(2, 4))
        out[i] = x.reshape(d, -1) / 255.0
    return out


def load_cue(folder: str, cue: int) -> np.ndarray:
    """The look-ahead cue bytes from the frames' tail, as 0-1 floats."""
    with open(os.path.join(folder, "frames.bin"), "rb") as f:
        e, d, s = struct.unpack("<III", f.read(20)[8:])
        raw = np.fromfile(f, dtype=np.uint8).reshape(e, d, s * s)
    return (raw[:, :, s * s - cue:] / 255.0).astype(np.float32)


def with_change(x: np.ndarray) -> np.ndarray:
    dx = np.diff(x, axis=1, prepend=x[:, :1])
    return np.concatenate([x, dx], axis=2)


def ridge_fit(x: np.ndarray, y: np.ndarray, lam: float):
    mu, sd = x.mean(0), x.std(0)
    sd[sd < 1e-6] = np.inf
    z = (x - mu) / sd
    w = np.linalg.solve(z.T @ z + lam * len(z) * np.eye(z.shape[1]), z.T @ (y - y.mean()))
    return mu, sd, w, y.mean()


def ridge_predict(model, x: np.ndarray) -> np.ndarray:
    mu, sd, w, b = model
    return ((x - mu) / sd) @ w + b


def r2(y: np.ndarray, p: np.ndarray) -> float:
    return 1.0 - float(((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum())


def auc(y: np.ndarray, s: np.ndarray) -> float:
    pos, neg = s[y > 0.5], s[y <= 0.5]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    order = np.argsort(np.concatenate([pos, neg]))
    ranks = np.empty(len(order))
    ranks[order] = np.arange(1, len(order) + 1)
    return float((ranks[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--rec", required=True, help="folder with frames.bin and labels.npz")
    p.add_argument("--feat", action="append", default=[], help="name=folder from flyplay features")
    p.add_argument("--pixels", action="store_true")
    p.add_argument("--pixel-shape", default="", help="W,H,C of a column-view frame")
    p.add_argument("--pool", type=int, default=1, help="block-average column-view pixels by this factor")
    p.add_argument("--cue", type=int, default=0, help="bytes of look-ahead cue in the frames' tail: adds a cue-only row")
    p.add_argument("--lambdas", default="0.001,0.01,0.1,1,10")
    p.add_argument("--held-out", help="comma-separated held-out tracks (default: HELD_OUT)")
    a = p.parse_args()
    lab = np.load(os.path.join(a.rec, "labels.npz"))
    tracks = lab["track"]
    e = len(tracks)
    held_set = set(a.held_out.split(",")) if a.held_out else HELD_OUT
    held = np.array([t in held_set for t in tracks])
    train_idx = np.where(~held)[0]
    # Every fourth training-track episode is held out for scoring, the next for choosing the penalty.
    test_ep = train_idx[3::4]
    val_ep = train_idx[2::4]
    fit_ep = np.setdiff1d(train_idx, np.concatenate([test_ep, val_ep]))
    keep = lab["stuck"] < 0.5
    steer, brake = lab["steer"], lab["brake"]

    sets = []
    if a.pixels:
        sets.append(("pixels", with_change(load_frames(a.rec, a.pixel_shape, a.pool, a.cue))))
    if a.cue:
        sets.append(("cue bytes", with_change(load_cue(a.rec, a.cue))))
    for spec in a.feat:
        name, folder = spec.split("=", 1)
        sets.append((name, with_change(load_features(folder))))

    def rows(x, eps):
        m = keep[eps]
        return x[eps][m], steer[eps][m], brake[eps][m]

    print(f"episodes: {len(fit_ep)} fit, {len(val_ep)} penalty, {len(test_ep)} test (training tracks), "
          f"{held.sum()} held-out-track; decisions per episode {steer.shape[1]}")
    print(f"{'features':>14} {'n':>6} {'lambda':>7} {'R2 fresh':>9} {'R2 held-out':>12} {'r held-out':>11} {'brake AUC':>10}")
    for name, x in sets:
        xf, yf, bf = rows(x, fit_ep)
        xv, yv, _ = rows(x, val_ep)
        best = None
        for lam in [float(v) for v in a.lambdas.split(",")]:
            m = ridge_fit(xf, yf, lam)
            s = r2(yv, ridge_predict(m, xv))
            if best is None or s > best[0]:
                best = (s, lam, m)
        _, lam, m = best
        xt, yt, bt = rows(x, test_ep)
        fresh = r2(yt, ridge_predict(m, xt))
        out = corr = float("nan")
        if held.any():
            xh, yh, _ = rows(x, np.where(held)[0])
            ph = ridge_predict(m, xh)
            out = r2(yh, ph)
            # Correlation separates a readout that steers the right way with the wrong size or
            # offset (negative R2, positive r) from one that doesn't track the road at all.
            corr = float(np.corrcoef(yh, ph)[0, 1])
        mb = ridge_fit(xf, bf, lam)
        b_auc = auc(bt, ridge_predict(mb, xt))
        print(f"{name:>14} {x.shape[2]:>6} {lam:>7g} {fresh:>9.3f} {out:>12.3f} {corr:>11.3f} {b_auc:>10.3f}", flush=True)


if __name__ == "__main__":
    main()
