"""The descending neurons the plan reads (section 2.2), by side."""

from __future__ import annotations

import numpy as np

from connectome import Connectome

# Steering: DNa02 (Rayshubskiy et al. 2020: fires before ipsilateral turns), DNg13; also DNa01.
# Forward drive and halting: DNg02, DNg100, and the moonwalker MDN (backward walking).
GROUPS = {
    "DNa02": "DNa02",
    "DNg13": "DNg13",
    "DNa01": "DNa01",
    "DNg02": "DNg02_.*",
    "DNg100": "DNg100",
    "MDN": "MDN",
}


class Readout:
    def __init__(self, conn: Connectome):
        self.names, self.idx = [], []
        for g, pat in GROUPS.items():
            for side in ("left", "right"):
                ix = conn.of_type(pat, side)
                if len(ix):
                    self.names.append(f"{g}_{side[0].upper()}")
                    self.idx.append(ix)

    def rates(self, counts, ms: float) -> dict[str, np.ndarray]:
        """Mean firing rate (Hz) of each group-side from spike counts (n x b) over `ms`; arrays of length b."""
        c = counts.cpu().numpy() if hasattr(counts, "cpu") else counts
        return {k: c[ix].mean(0) * 1000.0 / ms for k, ix in zip(self.names, self.idx)}


def steer_index(r: dict[str, np.ndarray], group: str = "DNa02") -> np.ndarray:
    """(right - left) / (right + left), 0 when both are silent; positive means a rightward turn."""
    a, b = r[f"{group}_R"], r[f"{group}_L"]
    s = a + b
    return np.where(s > 0, (a - b) / np.maximum(s, 1e-9), 0.0)
