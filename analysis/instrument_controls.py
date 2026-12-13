"""Positive control and coordinate-class symmetry of the stem-boundary perturbation baseline.

The clearing procedure (pipeline/clearing.py: perturbed_z with the stem-correspondence rule, seed 0) is applied, unchanged,
to ensembles of 100 members built from a substrate structure with known variation. The first member of every ensemble is
the baseline substrate, as in the study.

  noise        isotropic Gaussian noise on every C1' atom (sigma = 0.25, 0.5, 1, 2 A); no inter-helix motion. The
               baseline is computed on the first (noisy) member and, as a sensitivity, on the noise-free sample.
  translation  0.25 A noise plus a rigid translation of one stem along the line joining the closest points of the two
               axis segments of a matched stem pair, SD = 1, 2, 4 x the baseline SD of that distance.
  rotation     0.25 A noise plus a rigid rotation of the same stem about its axis centre and the normal to the two axes,
               SD = 1, 2, 4 x the baseline SD of that angle.

Substrates: Sample_0 and Sample_1 of the example predictions shipped with RNAbpFlow (Predictions/2oiu_P, 8tux_R) with
the three-predictor consensus of their Inputs maps, and ideal A-form two-stem constructs with 2-9 base pairs per stem.

Usage (from analysis/):
    python instrument_controls.py --rnabpflow-root <path to the RNAbpFlow source tree> --out instrument_controls.json
"""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "pipeline"))
from clearing import read_c1_coords, load_consensus_structure, perturbed_z  # noqa: E402
from collective_coords import (extract_z, parse_dotbracket, find_stems, fit_helix_axis,  # noqa: E402
                               mark_pseudoknot_stems, nested_pairs_only)

K = 100
SIGMAS = (0.25, 0.5, 1.0, 2.0)
MULTS = (1, 2, 4)


def matched_pairs(labels):
    out = []
    for i, l in enumerate(labels):
        if l.startswith("d["):
            out.append((i, labels.index("theta[" + l[2:]), l[2:-1]))
    return out


def stems_by_id(db):
    pairs = parse_dotbracket(db)
    stems = find_stems(pairs)
    mark_pseudoknot_stems(stems, set(nested_pairs_only(pairs)))
    return {s.id: s for s in stems}


def ratios(ens, db, npert, substrate=None):
    Z, labels = [], None
    for c in ens:
        z, labels = extract_z(c, db)
        Z.append(z)
    Z = np.array(Z)
    zs, base_labels = perturbed_z(ens[0] if substrate is None else substrate, db, n_perturbations=npert, seed=0,
                                  correspondence=True)
    assert list(base_labels) == list(labels)
    if len(zs) < 10:
        return None, len(zs)
    vb, vg = zs.var(axis=0), Z.var(axis=0)
    rows = []
    for i, j, key in matched_pairs(labels):
        rows.append({"pair": key,
                     "R_distance": float(vg[i] / vb[i]) if vb[i] > 1e-6 else None,
                     "R_angle": float(vg[j] / vb[j]) if vb[j] > 1e-6 else None})
    return rows, len(zs)


def noisy(X0, sigma, rng):
    return [{k: v + rng.normal(0, sigma, 3) for k, v in X0.items()} for _ in range(K)]


def rigid(X, residues, R=None, centre=None, t=None):
    Y = dict(X)
    for r in residues:
        v = X[r]
        if R is not None:
            v = centre + R @ (v - centre)
        if t is not None:
            v = v + t
        Y[r] = v
    return Y


def rotation(axis, deg):
    a = axis / np.linalg.norm(axis)
    Kx = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    t = math.radians(deg)
    return np.eye(3) + math.sin(t) * Kx + (1 - math.cos(t)) * Kx @ Kx


def summary(rows):
    c = [math.log10(r["R_angle"] / r["R_distance"]) for r in rows
         if r["R_angle"] and r["R_distance"]]
    return {"pairs": len(rows), "mean_c": float(np.mean(c)), "pairs_c_positive": int(sum(x > 0 for x in c)),
            "distance_cleared": int(sum((r["R_distance"] or 0) > 1 for r in rows)),
            "angle_cleared": int(sum((r["R_angle"] or 0) > 1 for r in rows)), "rows": rows}


def controls(X0, db, npert):
    """Translation and rotation controls on every matched stem pair (stem b of each pair is moved)."""
    stems = stems_by_id(db)
    _, labels = extract_z(X0, db)
    zs, _ = perturbed_z(X0, db, n_perturbations=npert, seed=0, correspondence=True)
    sd = zs.std(axis=0)
    out = {"accepted": len(zs), "pairs": [], "translation": [], "rotation": []}
    background = ratios(noisy(X0, 0.25, np.random.default_rng(1)), db, npert)[0]
    for idx, (i, j, key) in enumerate(matched_pairs(labels)):
        a, b = [int(s.replace("stem", "")) for s in key.split(":")[1].split("-")]
        axa, axb = fit_helix_axis(X0, stems[a]), fit_helix_axis(X0, stems[b])
        out["pairs"].append({"pair": key, "stem_lengths": [len(stems[a].pairs), len(stems[b].pairs)],
                             "baseline_sd_distance": float(sd[i]), "baseline_sd_angle": float(sd[j])})
        res_b = sorted({x for p in stems[b].pairs for x in p})
        normal = np.cross(axa.direction, axb.direction)
        if np.linalg.norm(normal) < 1e-6:
            normal = np.cross(axa.direction, [1.0, 0.0, 0.0])
        normal /= np.linalg.norm(normal)
        u = np.linspace(0, 1, 201)[:, None]
        pa = axa.start + u * (axa.end - axa.start)
        pb = axb.start + u * (axb.end - axb.start)
        D = np.linalg.norm(pa[:, None] - pb[None], axis=2)
        ia, ib = np.unravel_index(D.argmin(), D.shape)
        tdir = pb[ib] - pa[ia]
        tdir = tdir / np.linalg.norm(tdir) if np.linalg.norm(tdir) > 1e-3 else normal
        for kind, unit in (("translation", sd[i]), ("rotation", sd[j])):
            for m in MULTS:
                rng = np.random.default_rng(100 + 10 * idx + m)
                ens = []
                for base in noisy(X0, 0.25, np.random.default_rng(1)):
                    if kind == "translation":
                        ens.append(rigid(base, res_b, t=tdir * rng.normal(0, m * unit)))
                    else:
                        ens.append(rigid(base, res_b, R=rotation(normal, rng.normal(0, m * unit)), centre=axb.point))
                rows, _ = ratios(ens, db, npert)
                target = next(r for r in rows if r["pair"] == key)
                angle_calls_changed = sum(((r["R_angle"] or 0) > 1) != ((q["R_angle"] or 0) > 1)
                                          for r, q in zip(rows, background))
                out[kind].append({"pair": key, "multiple": m,
                                  "target_distance_cleared": (target["R_distance"] or 0) > 1,
                                  "target_angle_cleared": (target["R_angle"] or 0) > 1,
                                  "angle_calls_changed": int(angle_calls_changed), "rows": rows})
    return out


def aform(levels, origin, rot, rise=2.81, twist=32.7, radius=9.4):
    s1, s2 = [], []
    for k in range(levels):
        th = math.radians(k * twist)
        s1.append(origin + rot @ np.array([radius * math.cos(th), radius * math.sin(th), k * rise]))
        s2.append(origin + rot @ np.array([radius * math.cos(th + math.pi), radius * math.sin(th + math.pi), k * rise]))
    return s1, s2


def two_stem_construct(La, Lb, bend=50.0):
    """Ideal A-form stems of La and Lb pairs joined by 3-nt internal loops and a 4-nt hairpin; the unpaired positions
    next to each stem continue its helix, the others are interpolated."""
    db = "." + "(" * La + "..." + "(" * Lb + "...." + ")" * Lb + "..." + ")" * La + "."
    n, X = len(db), {}
    A1, A2 = aform(La + 2, np.zeros(3), np.eye(3))
    for k in range(La + 2):
        X[k], X[n - 1 - k] = A1[k], A2[k]
    t = math.radians(bend)
    R = np.array([[math.cos(t), 0, math.sin(t)], [0, 1, 0], [-math.sin(t), 0, math.cos(t)]])
    B1, B2 = aform(Lb + 2, np.array([0, 0, (La + 2) * 2.81 + 8.0]), R)
    for k in range(Lb + 2):
        X[La + 3 + k], X[n - 1 - (La + 3) - k] = B1[k], B2[k]
    for i in range(n):
        if i not in X:
            lo, hi = max(j for j in X if j < i), min(j for j in X if j > i)
            X[i] = X[lo] + (X[hi] - X[lo]) * (i - lo) / (hi - lo)
    return dict(sorted(X.items())), db


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rnabpflow-root", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("instrument_controls.json"))
    args = ap.parse_args()
    root = args.rnabpflow_root
    out = {"noise": {}, "controls": {}, "ideal_helices": []}
    budgets = {"2oiu_P": 300, "8tux_R": 3000}  # 8tux_R has 1 accepted perturbation at 300 attempts
    for name in ("2oiu_P", "8tux_R"):
        db = load_consensus_structure(name, root / "Inputs" / name)
        for sample in ("Sample_0", "Sample_1"):
            X0 = read_c1_coords(root / "Predictions" / name / f"{sample}.pdb")
            for npert in (300, 3000):
                for sigma in SIGMAS:
                    # baseline substrate: the first ensemble member (noisy, as in the study) or the noise-free sample
                    for tag, sub in (("member0", None), ("noise_free", X0)):
                        rows, n_acc = ratios(noisy(X0, sigma, np.random.default_rng(1)), db, npert, substrate=sub)
                        out["noise"][f"{name}/{sample}/{npert}/{sigma}/{tag}"] = (
                            {"accepted": n_acc, **summary(rows)} if rows else {"accepted": n_acc, "estimable": False})
        X0 = read_c1_coords(root / "Predictions" / name / "Sample_0.pdb")
        out["controls"][name] = {"attempts": budgets[name], **controls(X0, db, budgets[name])}
    for La in (2, 3, 4, 6, 9):
        for Lb in (2, 3, 4, 6, 9):
            X0, db = two_stem_construct(La, Lb)
            zs, _ = perturbed_z(X0, db, n_perturbations=300, seed=0, correspondence=True)
            entry = {"stem_lengths": [La, Lb], "baseline_sd_distance": float(zs.std(axis=0)[0]),
                     "baseline_sd_angle": float(zs.std(axis=0)[1]), "noise": {}}
            for sigma in SIGMAS[:3]:
                rows, n_acc = ratios(noisy(X0, sigma, np.random.default_rng(1)), db, 300)
                entry["noise"][sigma] = {"accepted": n_acc, **summary(rows)}
            out["ideal_helices"].append(entry)
    args.out.write_text(json.dumps(out, indent=1))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
