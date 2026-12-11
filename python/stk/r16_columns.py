"""Place each R1-6 photoreceptor in an eye column, for the column view.

FlyWire's column map (Codex, column_assignment.csv.gz) gives columns for R7, R8 and the lamina
and medulla cells, but not for R1-6. Each R1-6 cell is given the column of the lamina cell
(L1, L2 or L3) it makes the most synapses onto, from the real connectome. Written once, so the
same eye layout is used for the real graph and for every control graph.

  python stk/r16_columns.py ../data/flywire ../data/flywire/r16_columns.csv
"""

from __future__ import annotations

import csv
import gzip
import sys
from collections import defaultdict


def main() -> None:
    src, out = sys.argv[1], sys.argv[2]
    r16 = set()
    with gzip.open(f"{src}/consolidated_cell_types.csv.gz", "rt") as f:
        for row in csv.DictReader(f):
            if row["primary_type"] == "R1-6":
                r16.add(int(row["root_id"]))
    lamina = {}  # root -> (hemisphere, column, x, y)
    with gzip.open(f"{src}/column_assignment.csv.gz", "rt") as f:
        for row in csv.DictReader(f):
            if row["type"] in ("L1", "L2", "L3"):
                lamina[int(row["root_id"])] = (row["hemisphere"], row["column_id"], row["x"], row["y"])
    syn: dict[int, dict[int, int]] = defaultdict(lambda: defaultdict(int))
    with gzip.open(f"{src}/connections_princeton.csv.gz", "rt") as f:
        r = csv.reader(f)
        next(r)
        for pre, post, _np, n, _nt in r:
            pre_i = int(pre)
            if pre_i in r16:
                post_i = int(post)
                if post_i in lamina:
                    syn[pre_i][post_i] += int(n)
    placed = 0
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["root_id", "hemisphere", "type", "column_id", "x", "y", "synapses"])
        for root in sorted(syn):
            post, n = max(syn[root].items(), key=lambda kv: kv[1])
            h, col, x, y = lamina[post]
            w.writerow([root, h, "R1-6", col, x, y, n])
            placed += 1
    print(f"R1-6 cells {len(r16)}, placed {placed} by their strongest lamina target")


if __name__ == "__main__":
    main()
