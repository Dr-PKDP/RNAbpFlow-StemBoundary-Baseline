"""Distinct maps among the accepted perturbations and stability of the baseline variance between attempt budgets.

The perturbed maps are regenerated from each target's base-pair map with perturb_dotbracket and stem_correspondence
(seed 0), so the accepted and distinct counts can be read without coordinates. For targets whose label check removes
further maps (2L1V, HCV IRES domain IIa, 7KD1) the regenerated count exceeds the accepted count and is omitted.
The baseline variance ratio between 300 and 3,000 attempts is Var300/Var3000 = R3000/R300 for every coordinate.

Usage (from analysis/):
    python perturbation_set_audit.py ../data/cohort_noise_reference.json
"""
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "pipeline"))
import clearing as C  # noqa: E402

NAMES = {"2miy": "2MIY", "5kh8": "5KH8", "4rzd": "4RZD", "t02": "2L1V", "t06": "8THV", "hcv_iia": "HCV IRES domain IIa",
         "5e54": "5E54", "t07": "8F4O", "7kd1": "7KD1"}


def regenerate(db, budget, seed=0):
    rng = np.random.default_rng(seed)
    maps = []
    for _ in range(budget):
        db2 = C.perturb_dotbracket(db, rng)
        if C.stem_correspondence(db, db2):
            maps.append(db2)
    return maps


def main(path):
    J = json.load(open(path))
    print("target  budget  accepted(analysis)  regenerated  distinct  unshifted")
    for t, name in NAMES.items():
        for budget in (300, 3000):
            acc = J[t]["observed"][str(budget)]["accepted"]
            maps = regenerate(J[t]["dotbracket"], budget)
            if len(maps) != acc:
                print(f"{name:20s} {budget:5d} {acc:6d}  label check removes further maps (regenerated {len(maps)})")
                continue
            print(f"{name:20s} {budget:5d} {acc:6d} {len(maps):6d} {len(set(maps)):6d} "
                  f"{sum(m == J[t]['dotbracket'] for m in maps):4d}")
    logs = []
    for t in list(NAMES)[:8]:
        for a, b in zip(J[t]["observed"]["300"]["rows"], J[t]["observed"]["3000"]["rows"]):
            for k in ("R_distance", "R_angle"):
                logs.append(abs(math.log10(b[k] / a[k])))
    f = 10 ** np.array(logs)
    print(f"baseline variance factor, 300 vs 3,000 attempts: median {np.median(f):.2f}, max {f.max():.2f}, "
          f"{int((f <= 2).sum())} of {len(f)} within a factor of 2")
    g = np.array([[J[t]["observed"][b]["mean_c"] for b in ("300", "3000")] for t in list(NAMES)[:8]])
    print(f"mean gamma {g[:, 0].mean():.3f} (300) and {g[:, 1].mean():.3f} (3,000); r = {np.corrcoef(g.T)[0, 1]:.3f}")


if __name__ == "__main__":
    main(sys.argv[1])
