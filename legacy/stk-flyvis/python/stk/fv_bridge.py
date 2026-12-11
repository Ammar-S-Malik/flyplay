"""Bridge a trained optic lobe (flyvis) into the FlyWire brain, cell for cell.

flyvis models the optic lobe's columnar cells over 721 columns per eye; FlyWire places the same
cell types on its own eye columns (data/flywire/column_assignment.csv.gz). This drives FlyWire's
optic lobe output types (T1-T5, Tm) from flyvis's cells of the same type at the same place in the
eye, so the rest of the FlyWire brain (lobula plate, lobula, visual projection neurons, central
brain, descending neurons) runs on a working optic lobe's output instead of our untuned one's.

  taps    write the taps file the v1 Rust retina read (`[vision] taps`; Rust is in the flyplay-v1 archive): root_id,byte
  frames  run a 50 fps recording (record.py --sub 5) through flyvis and write frames.bin whose
          bytes are the bridged cells' voltages at each decision, scaled per type to 0-255

Place: flyvis lays its hexagonal columns over each eye's half of the frame (the left half mirrored);
FlyWire's columns are laid over the same half as in the column view (x toward the front of the eye,
y toward the top). Each FlyWire cell takes the flyvis cell of its type nearest its place.
Frame bytes: eye (left, right) x type x flyvis column, padded to side x side.

Runs in data/flyvis-env:
  FLYVIS_ROOT_DIR=data/flyvis data/flyvis-env/Scripts/python.exe -I legacy/stk-flyvis/python/stk/fv_bridge.py taps --out data/flywire/fv_taps.csv
  ... fv_bridge.py frames --rec results/stk-fv/rec --out results/stk-fv/bridge-rec
"""

from __future__ import annotations

import argparse
import gzip
import csv
import os
import shutil
import struct
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(__file__))
import flyvis  # noqa: E402
from flyvis.datasets.rendering import BoxEye  # noqa: E402

from flyvis_eye import read_fast  # noqa: E402

TYPES = ["T1", "T2", "T2a", "T3", "T4a", "T4b", "T4c", "T4d", "T5a", "T5b", "T5c", "T5d",
         "Tm1", "Tm2", "Tm3", "Tm4", "Tm9", "Tm20"]
EXTENT = 15


def bridge_cells(net):
    """Per bridged type, flyvis node indices and their (row, col) place in the eye, 0-1."""
    nodes = net.connectome.nodes
    ctype = np.asarray(nodes.type[:]).astype(str)
    u, v = np.asarray(nodes.u[:], dtype=float), np.asarray(nodes.v[:], dtype=float)
    out = []
    for t in TYPES:
        idx = np.flatnonzero(ctype == t)
        assert len(idx) == 721, (t, len(idx))
        # As BoxEye lays receptors: row d(u + v/2), column d v, from the centre (row grows down).
        row = (u[idx] + v[idx] / 2 + EXTENT) / (2 * EXTENT)
        col = (v[idx] + EXTENT) / (2 * EXTENT)
        out.append((t, idx, np.stack([row, col], axis=1)))
    return out


def load_net(model: str):
    return flyvis.NetworkView(flyvis.results_dir / model).init_network()


def cmd_taps(a) -> None:
    net = load_net(a.model)
    cells = bridge_cells(net)
    n_per_eye = len(TYPES) * 721
    rows = []
    with gzip.open(a.columns, "rt") as f:
        recs = [r for r in csv.DictReader(f) if r["type"] in TYPES]
    for e, hemi in enumerate(["left", "right"]):
        mine = [r for r in recs if r["hemisphere"] == hemi]
        x = np.array([float(r["x"]) for r in mine])
        y = np.array([float(r["y"]) for r in mine])
        uu = (x - x.min()) / max(np.ptp(x), 1e-9)  # 0 at the back of the eye, 1 at the front
        vv = (y - y.min()) / max(np.ptp(y), 1e-9)  # 0 at the bottom, 1 at the top
        # In the eye's half of the frame (left half mirrored), the front of the eye is at the
        # half's left edge and the top at row 0.
        place = np.stack([1 - vv, 1 - uu], axis=1)
        for k, r in enumerate(mine):
            ti = TYPES.index(r["type"])
            d = ((cells[ti][2] - place[k]) ** 2).sum(1)
            rows.append((r["root_id"], e * n_per_eye + ti * 721 + int(d.argmin())))
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["root_id", "byte"])
        w.writerows(rows)
    side = int(np.ceil(np.sqrt(2 * n_per_eye)))
    print(f"{len(rows)} FlyWire cells of {len(TYPES)} types -> {a.out}; frame bytes {2 * n_per_eye} (side {side})")


def cmd_frames(a) -> None:
    frames, sub = read_fast(os.path.join(a.rec, "fast.bin"))
    n_ep, n_dec = frames.shape[:2]
    dt = a.step / sub
    if torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(a.gpu_share)
    net = load_net(a.model)
    eye = BoxEye()
    cells = bridge_cells(net)
    sel = torch.tensor(np.concatenate([c[1] for c in cells]), device=flyvis.device)
    n_per_eye = len(sel)
    side = int(np.ceil(np.sqrt(2 * n_per_eye)))
    idx = np.clip(np.arange(n_dec)[:, None] * sub - np.arange(sub)[None, ::-1], 0, None)
    idx_t = torch.tensor(idx, device=flyvis.device)

    def episode(e):
        m = frames[e].reshape(n_dec * sub, *frames.shape[3:]).astype(np.float32) / 255.0
        half = m.shape[2] // 2
        out = []
        # One eye at a time, and the eye rendering in chunks of frames: a whole episode at once doesn't
        # fit in the GPU share.
        for half_img in (m[:, :, :half][:, :, ::-1].copy(), m[:, :, half:]):
            with torch.no_grad():
                stim = torch.cat([eye(torch.tensor(half_img[None, c:c + 250], device=flyvis.device))
                                  for c in range(0, len(half_img), 250)], dim=1)  # (1, T, 1, 721)
                state = net.fade_in_state(1.0, dt, stim[:, 0])
                resp = net.simulate(stim, dt, initial_state=state)[0][:, sel]  # (T, cells)
                out.append(resp[idx_t].mean(dim=1).cpu().numpy())  # (decisions, cells)
                del stim, resp
        return np.concatenate(out, axis=1)  # (decisions, 2 * cells)

    # Per-type scale from a sample of episodes: 1st to 99th percentile maps to 0-255.
    sample = np.concatenate([episode(e) for e in range(0, n_ep, max(1, n_ep // a.sample))])
    lo, hi = np.zeros(2 * n_per_eye, np.float32), np.ones(2 * n_per_eye, np.float32)
    for e in range(2):
        for ti in range(len(TYPES)):
            s = slice(e * n_per_eye + ti * 721, e * n_per_eye + (ti + 1) * 721)
            lo[s], hi[s] = np.percentile(sample[:, s], 1), np.percentile(sample[:, s], 99)
    os.makedirs(a.out, exist_ok=True)
    np.savez(os.path.join(a.out, "scale.npz"), lo=lo, hi=hi, types=np.array(TYPES))
    with open(os.path.join(a.out, "frames.bin"), "wb") as f:
        f.write(b"FLYREC01" + struct.pack("<III", n_ep, n_dec, side))
        for e in range(n_ep):
            x = np.clip((episode(e) - lo) / np.maximum(hi - lo, 1e-6), 0, 1)
            out = np.zeros((n_dec, side * side), np.uint8)
            out[:, : 2 * n_per_eye] = np.round(x * 255).astype(np.uint8)
            f.write(out.tobytes())
            if e % 20 == 0:
                print(f"  episode {e + 1}/{n_ep}", flush=True)
    shutil.copy(os.path.join(a.rec, "labels.npz"), os.path.join(a.out, "labels.npz"))
    print(f"{n_ep} episodes x {n_dec} decisions, side {side} -> {a.out}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=["taps", "frames"])
    p.add_argument("--model", default="flow/0000/000")
    p.add_argument("--columns", default="data/flywire/column_assignment.csv.gz")
    p.add_argument("--rec")
    p.add_argument("--step", type=float, default=0.1)
    p.add_argument("--sample", type=int, default=16, help="episodes used to set each type's scale")
    p.add_argument("--gpu-share", type=float, default=0.35)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    {"taps": cmd_taps, "frames": cmd_frames}[a.cmd](a)


if __name__ == "__main__":
    main()
