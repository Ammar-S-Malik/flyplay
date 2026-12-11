"""Merge record.py folders into one: merge_rec.py PARTS_DIR OUT_DIR track..."""
import os
import struct
import sys

import numpy as np

base, out, tracks = sys.argv[1], sys.argv[2], sys.argv[3:]
os.makedirs(out, exist_ok=True)
frames, labs = [], []
for t in tracks:
    with open(f"{base}/{t}/frames.bin", "rb") as f:
        e, d, s = struct.unpack("<III", f.read(20)[8:])
        frames.append(np.fromfile(f, dtype=np.uint8).reshape(e, d, s * s))
    labs.append(dict(np.load(f"{base}/{t}/labels.npz")))
fr = np.concatenate(frames)
with open(f"{out}/frames.bin", "wb") as f:
    f.write(b"FLYREC01" + struct.pack("<III", fr.shape[0], d, s))
    f.write(fr.tobytes())
if all(os.path.exists(f"{base}/{t}/fast.bin") for t in tracks):
    parts = []
    for t in tracks:
        with open(f"{base}/{t}/fast.bin", "rb") as f:
            e, d2, sub, h, w = struct.unpack("<IIIII", f.read(28)[8:])
            parts.append(np.fromfile(f, dtype=np.uint8).reshape(e, d2, sub, h * w))
    fa = np.concatenate(parts)
    with open(f"{out}/fast.bin", "wb") as f:
        f.write(b"FLYFAST1" + struct.pack("<IIIII", fa.shape[0], d2, sub, h, w))
        f.write(fa.tobytes())
    print("merged fast", fa.shape)
np.savez(f"{out}/labels.npz", **{k: np.concatenate([lab[k] for lab in labs]) for k in labs[0]})
print("merged", fr.shape)
