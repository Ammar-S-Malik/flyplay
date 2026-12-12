"""The FlyWire connectome (release 783) as a signed weight matrix, and lookups by cell type and side.

Follows Shiu et al. (2024, "A Drosophila computational brain model reveals sensorimotor processing"):
every connection between two neurons is summed over neuropils, and its weight is the synapse count,
negative when the presynaptic neuron's predicted transmitter is GABA or glutamate and positive
otherwise. Neurons are the 139,255 proofread cells in neurons.csv.gz.

The first load reads the tables in data/flywire (about a minute) and caches the result in
data/brain/flywire783.pt.

The control wiring (`shuffled`) moves every connection to a random postsynaptic neuron by permuting
the postsynaptic ends of all edges: each neuron keeps its out-degree, in-degree and its own outgoing
weights, but who connects to whom is random.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
FLYWIRE = os.path.join(ROOT, "data", "flywire")
CACHE = os.path.join(ROOT, "data", "brain", "flywire783.pt")

INHIBITORY = ("GABA", "GLUT")


@dataclass
class Connectome:
    root_ids: np.ndarray  # (n,) int64, neuron i's FlyWire root id
    pre: np.ndarray  # (e,) int64 neuron index
    post: np.ndarray  # (e,) int64 neuron index
    weight: np.ndarray  # (e,) float32, signed synapse count
    cells: pd.DataFrame  # one row per neuron: root_id, type, side, super_class, nt

    @property
    def n(self) -> int:
        return len(self.root_ids)

    def index(self, root_ids) -> np.ndarray:
        """Neuron indices of these root ids (all must be present)."""
        pos = pd.Index(self.root_ids).get_indexer(np.asarray(root_ids, dtype=np.int64))
        if (pos < 0).any():
            raise KeyError(f"{int((pos < 0).sum())} root ids are not in the connectome")
        return pos

    def of_type(self, pattern: str, side: str | None = None) -> np.ndarray:
        """Indices of neurons whose primary type fully matches the regex `pattern`, on `side` if given."""
        m = self.cells["type"].str.fullmatch(pattern, na=False)
        if side is not None:
            m &= self.cells["side"].eq(side)
        return np.flatnonzero(m.to_numpy())

    def shuffled(self, seed: int) -> "Connectome":
        """The control: the same edges with their postsynaptic ends randomly permuted."""
        rng = np.random.default_rng(seed)
        post = self.post[rng.permutation(len(self.post))]
        keep = post != self.pre  # drop the few self-connections the permutation makes
        return Connectome(self.root_ids, self.pre[keep], post[keep], self.weight[keep], self.cells)

    def matrix(self, scale: float, device) -> torch.Tensor:
        """W (post x pre) as a CSR tensor of weight * scale."""
        idx = torch.tensor(np.stack([self.post, self.pre]), dtype=torch.int64)
        val = torch.tensor(self.weight * scale, dtype=torch.float32)
        w = torch.sparse_coo_tensor(idx, val, (self.n, self.n), check_invariants=False).coalesce()
        return w.to_sparse_csr().to(device)


def load() -> Connectome:
    if os.path.exists(CACHE):
        d = torch.load(CACHE, weights_only=False)
        return Connectome(d["root_ids"], d["pre"], d["post"], d["weight"], d["cells"])
    neurons = pd.read_csv(os.path.join(FLYWIRE, "neurons.csv.gz"), usecols=["root_id", "nt_type"])
    root_ids = neurons["root_id"].to_numpy(np.int64)
    types = pd.read_csv(os.path.join(FLYWIRE, "consolidated_cell_types.csv.gz"), usecols=["root_id", "primary_type"])
    cls = pd.read_csv(os.path.join(FLYWIRE, "classification.csv.gz"), usecols=["root_id", "super_class", "side"])
    cells = (neurons.rename(columns={"nt_type": "nt"})
             .merge(types.rename(columns={"primary_type": "type"}), on="root_id", how="left")
             .merge(cls, on="root_id", how="left"))
    assert (cells["root_id"].to_numpy() == root_ids).all()

    conn = pd.read_csv(os.path.join(FLYWIRE, "connections_princeton.csv.gz"),
                       usecols=["pre_root_id", "post_root_id", "syn_count"])
    conn = conn.groupby(["pre_root_id", "post_root_id"], as_index=False)["syn_count"].sum()
    ix = pd.Index(root_ids)
    pre = ix.get_indexer(conn["pre_root_id"].to_numpy())
    post = ix.get_indexer(conn["post_root_id"].to_numpy())
    ok = (pre >= 0) & (post >= 0)
    pre, post = pre[ok].astype(np.int64), post[ok].astype(np.int64)
    sign = np.where(cells["nt"].isin(INHIBITORY).to_numpy(), -1.0, 1.0).astype(np.float32)
    weight = conn["syn_count"].to_numpy(np.float32)[ok] * sign[pre]
    os.makedirs(os.path.dirname(CACHE), exist_ok=True)
    torch.save({"root_ids": root_ids, "pre": pre, "post": post, "weight": weight, "cells": cells}, CACHE)
    return Connectome(root_ids, pre, post, weight, cells)


if __name__ == "__main__":
    c = load()
    print(f"{c.n} neurons, {len(c.pre)} connections, {np.abs(c.weight).sum():.0f} synapses, "
          f"{(c.weight < 0).mean():.1%} of connections inhibitory")
    for t in ["DNa02", "DNg13", "DNa01", "DNg100", "MDN", "DNg02_.*", "T4[a-d]", "T5[a-d]", "L1", "L2", "R7", "R8"]:
        print(t, {s: len(c.of_type(t, s)) for s in ("left", "right")})
