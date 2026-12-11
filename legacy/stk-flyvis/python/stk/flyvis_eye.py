"""Run a recording's 50 fps frames through a pretrained flyvis optic lobe and write probe features.

flyvis (Lappalainen et al., Nature 2024; github.com/TuragaLab/flyvis, MIT licence) is a model of the
fly's optic lobe, 64 cell types over 721 hexagonal columns, built on the Janelia FIB-25 wiring, with
its unknown parameters (time constants, resting potentials, synapse strengths per type pair) trained
on optic flow. Its cells end up computing what the real ones do: T4 and T5 become direction
selective. Here it stands in for our untuned optic lobe, to ask whether a working one makes the
expert's steering easier to read out than the pixels are.

It runs in its own environment (data/flyvis-env, Python 3.12 with CUDA PyTorch), not the project's:

  FLYVIS_ROOT_DIR=data/flyvis data/flyvis-env/Scripts/python.exe -I legacy/stk-flyvis/python/stk/flyvis_eye.py \
      --rec results/stk-fv/rec --out results/stk-fv/feat --eyes 2

Input: fast.bin from record.py --sub N (grey frames before every physics sub-step).
Output, for each feature set, OUT/<name>/features.bin in the FLYFEAT1 format probe.py reads
(episodes x decisions x features, float32): every cell type's voltage averaged over a G x G grid of
patches of the eye, and over the sub-steps up to each decision's moment.
  all     every cell type
  motion  T4a-d and T5a-d only
With --eyes 2 the frame's left half, mirrored, goes to one copy of the model and its right half to
another, as a left and a right eye; with --eyes 1 the whole frame goes to one eye.
"""

from __future__ import annotations

import argparse
import os
import struct
import time

import numpy as np
import torch

import flyvis
from flyvis.datasets.rendering import BoxEye

MOTION = [f"T{k}{d}" for k in (4, 5) for d in "abcd"]


def read_fast(path: str) -> tuple[np.ndarray, float]:
    with open(path, "rb") as f:
        head = f.read(28)
        assert head[:8] == b"FLYFAST1", path
        e, d, sub, h, w = struct.unpack("<IIIII", head[8:])
        return np.fromfile(f, dtype=np.uint8).reshape(e, d, sub, h, w), sub


def pooling(net, g: int):
    """Each cell to one of g x g patches of the eye for its type.

    Returns the patch index per cell, cells per patch, the patches some cell falls in (the "all"
    feature columns), those of T4/T5 (the "motion" columns), and the cell types in order.
    """
    nodes = net.connectome.nodes
    ctype = np.asarray(nodes.type[:]).astype(str)
    u, v = np.asarray(nodes.u[:], dtype=float), np.asarray(nodes.v[:], dtype=float)
    x, y = u + v / 2, v * np.sqrt(3) / 2  # axial hex coordinates to a plane
    bx = np.clip(((x - x.min()) / (np.ptp(x) + 1e-9) * g).astype(int), 0, g - 1)
    by = np.clip(((y - y.min()) / (np.ptp(y) + 1e-9) * g).astype(int), 0, g - 1)
    types = list(dict.fromkeys(ctype))
    tix = {t: i for i, t in enumerate(types)}
    fidx = np.array([tix[t] * g * g + by[i] * g + bx[i] for i, t in enumerate(ctype)])
    count = np.bincount(fidx, minlength=len(types) * g * g).astype(np.float32)
    keep = count > 0
    motion_cols = np.array([tix[t] * g * g + k for t in MOTION for k in range(g * g)])
    return fidx, count, np.flatnonzero(keep), motion_cols[keep[motion_cols]], types


def write_feat(folder: str, x: np.ndarray) -> None:
    os.makedirs(folder, exist_ok=True)
    with open(os.path.join(folder, "features.bin"), "wb") as f:
        f.write(b"FLYFEAT1" + struct.pack("<III", *x.shape))
        f.write(x.astype(np.float32).tobytes())


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--rec", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--model", default="flow/0000/000", help="pretrained network under flyvis.results_dir")
    p.add_argument("--eyes", type=int, default=2, choices=[1, 2])
    p.add_argument("--grid", type=int, default=7)
    p.add_argument("--step", type=float, default=0.1, help="seconds per decision")
    p.add_argument("--batch", type=int, default=1, help="eye sequences per GPU call")
    p.add_argument("--pause", type=float, default=0.0, help="seconds to rest between GPU calls, to keep the load down")
    p.add_argument("--gpu-share", type=float, default=0.5, help="most of the GPU's memory to use")
    a = p.parse_args()

    frames, sub = read_fast(os.path.join(a.rec, "fast.bin"))
    n_ep, n_dec = frames.shape[:2]
    dt = a.step / sub
    net = flyvis.NetworkView(flyvis.results_dir / a.model).init_network()
    eye = BoxEye()
    fidx, count, all_cols, motion_cols, types = pooling(net, a.grid)
    n_feat = len(count)
    dev = flyvis.device
    if torch.cuda.is_available():
        # Past the card's own memory Windows spills into system RAM, which is slow and heavy.
        torch.cuda.set_per_process_memory_fraction(a.gpu_share)
    fidx_t = torch.tensor(fidx, device=dev)
    count_t = torch.tensor(np.maximum(count, 1), device=dev)
    print(f"{n_ep} episodes x {n_dec} decisions x {sub} sub-steps (dt {dt * 1000:.0f} ms); "
          f"{len(types)} cell types, {len(all_cols)} patches per eye; eyes {a.eyes}; device {dev}", flush=True)

    out_all = np.zeros((n_ep, n_dec, a.eyes * len(all_cols)), dtype=np.float32)
    out_mot = np.zeros((n_ep, n_dec, a.eyes * len(motion_cols)), dtype=np.float32)
    # Each eye sequence: (frames, height, width) grey in 0-1.
    seqs = []
    for e in range(n_ep):
        m = frames[e].reshape(n_dec * sub, *frames.shape[3:]).astype(np.float32) / 255.0
        if a.eyes == 1:
            seqs.append((e, 0, m))
        else:
            half = m.shape[2] // 2
            seqs.append((e, 0, m[:, :, :half][:, :, ::-1].copy()))
            seqs.append((e, 1, m[:, :, half:]))
    t0 = time.time()
    # Decision t is taken just before sub-step t*sub; average the sub steps up to that moment.
    idx = np.arange(n_dec)[:, None] * sub - np.arange(sub)[None, ::-1]
    idx = np.clip(idx, 0, None)
    idx_t = torch.tensor(idx, device=dev)
    with torch.no_grad():
        for b in range(0, len(seqs), a.batch):
            chunk = seqs[b:b + a.batch]
            movie = torch.tensor(np.stack([c[2] for c in chunk]), device=dev)
            stim = eye(movie)  # (B, T, 1, 721)
            state = net.fade_in_state(1.0, dt, stim[:, 0])
            resp = net.simulate(stim, dt, initial_state=state)  # (B, T, cells)
            for k, (e, side, _) in enumerate(chunk):
                pooled = torch.zeros(resp.shape[1], n_feat, device=dev)
                pooled.index_add_(1, fidx_t, resp[k])
                pooled /= count_t
                per_dec = pooled[idx_t].mean(dim=1).cpu().numpy()  # (decisions, n_feat)
                out_all[e, :, side * len(all_cols):(side + 1) * len(all_cols)] = per_dec[:, all_cols]
                out_mot[e, :, side * len(motion_cols):(side + 1) * len(motion_cols)] = per_dec[:, motion_cols]
            del resp, stim, movie
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            if a.pause > 0:
                time.sleep(a.pause)
            if b % (20 * a.batch) == 0:
                print(f"  {b + len(chunk)}/{len(seqs)} eye sequences, {time.time() - t0:.0f} s", flush=True)
    write_feat(os.path.join(a.out, "all"), out_all)
    write_feat(os.path.join(a.out, "motion"), out_mot)
    print(f"wrote {out_all.shape} and {out_mot.shape} in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
