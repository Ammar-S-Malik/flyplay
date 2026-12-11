"""Fit the steering and brake readout over flyvis features (for fv_drive.py), DAgger style.

Data: an expert recording's offline features (--rec, with --rec-feat from flyvis_eye.py, only the
--tracks given) and any number of fv_drive.py output folders (--drive). Every decision is labelled
with the expert's action; stalled frames are left out. Features are the eye's state plus its change
since the last decision, standardised. Ridge regression, the penalty chosen on every fifth episode
by steering R², then refitted on all of it. Sums are accumulated on the GPU, so memory stays fixed.

  data/flyvis-env/Scripts/python.exe -I legacy/stk-flyvis/python/stk/fv_fit.py --rec results/stk-fv/rec \
      --rec-feat results/stk-fv/feat/fv2/all --tracks lighthouse,zengarden,hacienda \
      --drive DIR1 --drive DIR2 --out readout.npz
"""

from __future__ import annotations

import argparse
import glob
import os
import struct

import numpy as np
import torch


def episodes(a):
    """Yield (features float32 (d, n), steer, brake, keep) per episode."""
    if a.rec:
        lab = np.load(os.path.join(a.rec, "labels.npz"))
        tracks = set(a.tracks.split(",")) if a.tracks else None
        with open(os.path.join(a.rec_feat, "features.bin"), "rb") as f:
            e, d, n = struct.unpack("<III", f.read(20)[8:])
        mm = np.memmap(os.path.join(a.rec_feat, "features.bin"), dtype=np.float32, mode="r", offset=20, shape=(e, d, n))
        for i in range(e):
            if tracks is None or lab["track"][i] in tracks:
                yield np.asarray(mm[i]), lab["steer"][i], lab["brake"][i], lab["stuck"][i] < 0.5
    for folder in a.drive:
        for path in sorted(glob.glob(os.path.join(folder, "*.npz"))):
            z = np.load(path)
            if z["feats"].shape[1] == 0:
                continue
            yield z["feats"].astype(np.float32), z["steer"], z["brake"], z["stuck"] < 0.5


def with_change(x: np.ndarray) -> np.ndarray:
    return np.concatenate([x, np.diff(x, axis=0, prepend=x[:1])], axis=1)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--rec")
    p.add_argument("--rec-feat")
    p.add_argument("--tracks", default="")
    p.add_argument("--drive", action="append", default=[])
    p.add_argument("--lambdas", default="0.01,0.03,0.1,0.3,1,3")
    p.add_argument("--gain", type=float, default=1.0, help="steering gain stored with the readout")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    # Two sets of sums: fit (four episodes in five) and validation (the fifth), then all together.
    sums = {}
    n_ep = 0
    ref = None  # the first episode's mean, taken off every row so float32 sums don't lose the spread
    for i, (x, steer, brake, keep) in enumerate(episodes(a)):
        x = with_change(x)[keep].astype(np.float64)
        if ref is None:
            ref = x.mean(0)
        x = (x - ref).astype(np.float32)
        y = np.stack([steer[keep], brake[keep]], axis=1).astype(np.float32)
        part = "val" if i % 5 == 4 else "fit"
        xt = torch.tensor(x, device=dev)
        yt = torch.tensor(y, device=dev)
        if part not in sums:
            f = x.shape[1]
            sums[part] = {"n": 0, "s": torch.zeros(f, dtype=torch.float64, device=dev),
                          "S": torch.zeros(f, f, dtype=torch.float64, device=dev),
                          "sy": torch.zeros(f, 2, dtype=torch.float64, device=dev),
                          "ys": torch.zeros(2, dtype=torch.float64, device=dev),
                          "yy": torch.zeros(2, dtype=torch.float64, device=dev)}
        s = sums[part]
        s["n"] += len(x)
        s["s"] += xt.sum(0).double()
        s["S"] += (xt.T @ xt).double()
        s["sy"] += (xt.T @ yt).double()
        s["ys"] += yt.sum(0).double()
        s["yy"] += (yt * yt).sum(0).double()
        n_ep += 1
    print(f"{n_ep} episodes, {sums['fit']['n'] + sums.get('val', {'n': 0})['n']} decisions, "
          f"{sums['fit']['s'].shape[0]} features", flush=True)

    def solve(s, lam):
        n = s["n"]
        mu = s["s"] / n
        cov = s["S"] / n - torch.outer(mu, mu)
        sd = torch.sqrt(torch.clamp(torch.diag(cov), min=0))
        ok = sd > 1e-6
        inv = torch.where(ok, 1 / torch.where(ok, sd, torch.ones_like(sd)), torch.zeros_like(sd))
        zz = cov * torch.outer(inv, inv)  # Z'Z / n
        ybar = s["ys"] / n
        zy = (s["sy"] / n - torch.outer(mu, ybar)) * inv[:, None]  # Z'(y - ybar) / n
        zz = zz + lam * torch.eye(len(zz), dtype=zz.dtype, device=zz.device)
        w = torch.linalg.solve(zz.cpu(), zy.cpu()).to(zz.device)
        return mu, sd, inv, w, ybar

    def val_r2(model, v):
        mu, sd, inv, w, ybar = model
        # Prediction p = (x - mu) * inv @ w + ybar; SSE from the validation sums.
        wv = w[:, 0] * inv
        c = ybar[0] - mu @ wv
        n = v["n"]
        sse = wv @ v["S"] @ wv + 2 * c * (wv @ v["s"]) + n * c * c - 2 * (wv @ v["sy"][:, 0]) - 2 * c * v["ys"][0] + v["yy"][0]
        sst = v["yy"][0] - v["ys"][0] ** 2 / n
        return float(1 - sse / sst)

    best = None
    if "val" in sums:
        for lam in [float(v) for v in a.lambdas.split(",")]:
            score = val_r2(solve(sums["fit"], lam), sums["val"])
            print(f"  lambda {lam:g}: validation steering R2 {score:.3f}", flush=True)
            if best is None or score > best[0]:
                best = (score, lam)
    lam = best[1] if best else float(a.lambdas.split(",")[0])
    total = sums["fit"]
    if "val" in sums:
        total = {k: total[k] + sums["val"][k] for k in total}
    mu, sd, inv, w, ybar = solve(total, lam)
    sd_out = torch.where(sd > 1e-6, sd, torch.full_like(sd, np.inf))
    np.savez(a.out, mu=(mu.cpu().numpy() + ref).astype(np.float32), sd=sd_out.float().cpu().numpy(),
             w_steer=w[:, 0].float().cpu().numpy(), b_steer=float(ybar[0]),
             w_brake=w[:, 1].float().cpu().numpy(), b_brake=float(ybar[1]), gain=a.gain, lam=lam,
             val_r2=best[0] if best else np.nan)
    print(f"lambda {lam:g} -> {a.out}")


if __name__ == "__main__":
    main()
