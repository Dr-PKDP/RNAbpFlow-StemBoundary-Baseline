"""Continuous angle-versus-distance contrast across targets.

For each matched stem pair, c = log10(R_angle) - log10(R_distance); a target's contrast is the mean of c over its stem
pairs. The target means are tested with the exact two-sided Wilcoxon signed-rank test, with a leave-one-target-out check
and a percentile bootstrap (10,000 resamples of targets, seed 0) of their mean.

Usage (from analysis/):
    python continuous_contrast.py ../data/clearing_signal_ratios.csv [../data/clearing_signal_ratios_7kd1_3000.csv]
"""
import csv
import itertools
import math
import sys

import numpy as np
from scipy.stats import rankdata


def target_means(paths):
    pairs = {}
    for path in paths:
        for r in csv.DictReader(open(path)):
            c = math.log10(float(r["angle_signal_to_baseline"]) / float(r["distance_signal_to_baseline"]))
            pairs.setdefault(r["target"], []).append(c)
    return pairs


def exact_wilcoxon(x):
    x = np.asarray(x, float)
    ranks = rankdata(np.abs(x))
    w_neg = ranks[x < 0].sum()
    sums = np.array([sum(c) for k in range(len(x) + 1) for c in itertools.combinations(ranks, k)])
    tail = np.mean(sums <= min(w_neg, ranks.sum() - w_neg) + 1e-9)
    return float(w_neg), float(min(1.0, 2 * tail))


def main():
    pairs = target_means(sys.argv[1:])
    means = {t: float(np.mean(c)) for t, c in pairs.items()}
    x = list(means.values())
    w, p = exact_wilcoxon(x)
    rng = np.random.default_rng(0)
    boot = [np.mean(rng.choice(x, len(x))) for _ in range(10000)]
    for t, v in sorted(means.items(), key=lambda kv: kv[1]):
        print(f"{t:6s} pairs={len(pairs[t])}  c>0: {sum(c > 0 for c in pairs[t])}  mean c = {v:+.3f}")
    print(f"targets positive: {sum(v > 0 for v in x)}/{len(x)}; W- = {w}; exact two-sided p = {p:.4f}")
    print(f"mean {np.mean(x):.3f}, median {np.median(x):.3f}, bootstrap 95% interval "
          f"{np.percentile(boot, 2.5):.3f} to {np.percentile(boot, 97.5):.3f}")
    loo = [exact_wilcoxon([v for u, v in means.items() if u != t])[1] for t in means]
    print(f"leave-one-target-out p: {min(loo):.4f} to {max(loo):.4f}")
    all_c = [c for cs in pairs.values() for c in cs]
    print(f"pairs with c > 0: {sum(c > 0 for c in all_c)}/{len(all_c)}")


if __name__ == "__main__":
    main()
