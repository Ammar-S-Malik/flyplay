"""Write FlyGym's ommatidia lattice to a CSV the Rust side maps onto FlyWire's eye columns.

One row per ommatidium (both eyes share the lattice): its id (0-based, the order the
worker sends), its centre in the eye camera's image (row down, column right, in
pixels), and whether it is pale (1) or yellow (0).

    python python/body/export_ommatidia.py python/body/ommatidia.csv
"""

import sys

import numpy as np
from flygym_gymnasium.vision import Retina


def main(out):
    r = Retina()
    rows = []
    for i in range(r.num_ommatidia_per_eye):
        rr, cc = np.argwhere(r.ommatidia_id_map == i + 1).mean(axis=0)
        rows.append(f"{i},{rr:.2f},{cc:.2f},{int(r.pale_type_mask[i])}")
    with open(out, "w", newline="\n") as f:
        f.write("ommatidium,row,col,pale\n" + "\n".join(rows) + "\n")
    print(f"{len(rows)} ommatidia per eye; image {r.nrows} x {r.ncols}; pale {int(r.pale_type_mask.sum())}")


if __name__ == "__main__":
    main(sys.argv[1])
