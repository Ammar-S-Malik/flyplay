"""Summarise reflex_open.py's open.csv: does one-eyed contrast push DNa02 toward or away from that side?

Per wiring, input population and input rate:
  toward_static  index(R_static) - index(L_static), index = (R - L) / (R + L) over DNa02. Positive: the
                 contrast side's DNa02 wins (by biology, a turn toward the contrast); negative: a turn away
                 (wall avoidance). Range -2..2.
  toward_motion  the same for the drifting stripes, averaged over both directions.
  bias           the index for both eyes drifting outward (a symmetric stimulus): left/right imbalance.
  DNa02_Hz       DNa02's mean rate over both sides and all stimuli; near 300+ Hz is saturation.

  python analyze_open.py results/phase1/sweep/open.csv
"""

import sys

import pandas as pd


def summary(path: str) -> pd.DataFrame:
    d = pd.read_csv(path)
    if "max_rate" not in d:
        d["max_rate"] = 150.0
    out = []
    for key, g in d.groupby(["wiring", "inputs", "max_rate"]):
        s = g.set_index("stimulus")["steer_DNa02"]
        out.append({
            "wiring": key[0], "inputs": key[1], "max_rate": key[2],
            "toward_static": s["R_static"] - s["L_static"],
            "toward_motion": (s["R_out"] + s["R_in"] - s["L_out"] - s["L_in"]) / 2,
            "bias": s["both_out"],
            "DNa02_Hz": (g["DNa02_L"] + g["DNa02_R"]).mean() / 2,
        })
    return pd.DataFrame(out)


if __name__ == "__main__":
    pd.set_option("display.width", 200)
    pd.set_option("display.max_rows", 500)
    t = summary(sys.argv[1])
    print(t.round(2).to_string(index=False))
    real = t[t.wiring == "flywire"].set_index(["inputs", "max_rate"])
    ctl = t[t.wiring != "flywire"].groupby(["inputs", "max_rate"])
    print("\nFlyWire against the shuffled controls (control mean and range):")
    for col in ["toward_static", "toward_motion", "bias"]:
        m = pd.DataFrame({"flywire": real[col], "ctl_mean": ctl[col].mean(), "ctl_min": ctl[col].min(), "ctl_max": ctl[col].max()})
        print(f"\n{col}\n{m.round(2).to_string()}")
