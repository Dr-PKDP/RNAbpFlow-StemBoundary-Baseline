"""Noise reference, positive controls and stem lengths on the cohort's own baseline substrates.

For every target, on the first generated sample (the baseline substrate of the study):
  1. observed signal-to-baseline ratios R of every matched stem pair at 300 and 3,000 attempts, the contrast
     c = log10 R_angle - log10 R_distance, the clearing calls and the target-level difference (angle minus distance);
  2. the noise reference: the same quantities for 100-member ensembles of the substrate with isotropic C1' noise
     (sigma = 0.25, 0.5, 1, 2 A), with the baseline on the first (noisy) member and on the noise-free sample;
     c0 is the contrast that the baseline gives for variation without any coordinate-class preference;
  3. the excess contrast c - c0 per target, tested across targets with the exact Wilcoxon signed-rank test;
  4. translation and rotation positive controls on every matched stem pair (instrument_controls.controls);
  5. the length (base pairs) and bracket class of the two stems of every matched pair.
The observed ratios at 300 attempts are compared with data/clearing_signal_ratios.csv as an input check.

Usage (from analysis/, with the same --sample-root and --bpmaps-root as the other analysis scripts):
    python cohort_noise_reference.py --sample-root ../data/Predictions --bpmaps-root ../data/Inputs \
        --out cohort_noise_reference.json
"""
import argparse
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "pipeline"))
sys.path.insert(0, str(HERE))
from clearing import read_c1_coords, load_consensus_structure, perturbed_z  # noqa: E402
from collective_coords import extract_z  # noqa: E402
from instrument_controls import SIGMAS, matched_pairs, stems_by_id, ratios, noisy, controls  # noqa: E402
from continuous_contrast import exact_wilcoxon  # noqa: E402

TARGETS = ["2miy", "5kh8", "4rzd", "t02", "t06", "hcv_iia", "5e54", "t07", "7kd1"]
PDB = {"2miy": "2MIY", "5kh8": "5KH8", "4rzd": "4RZD", "t02": "2L1V", "t06": "8THV", "hcv_iia": "1P5M",
       "5e54": "5E54", "t07": "8F4O", "7kd1": "7KD1"}
BUDGETS = (300, 3000)


def observed(Z, labels, X0, db, npert):
    zs, base_labels = perturbed_z(X0, db, n_perturbations=npert, seed=0, correspondence=True)
    assert list(base_labels) == list(labels)
    if len(zs) < 10:
        return {"accepted": len(zs), "estimable": False}
    vb, vg = zs.var(axis=0), Z.var(axis=0)
    rows = []
    for i, j, key in matched_pairs(labels):
        Rd = float(vg[i] / vb[i]) if vb[i] > 1e-6 else None
        Ra = float(vg[j] / vb[j]) if vb[j] > 1e-6 else None
        rows.append({"pair": key, "R_distance": Rd, "R_angle": Ra,
                     "c": math.log10(Ra / Rd) if Rd and Ra else None})
    cs = [r["c"] for r in rows if r["c"] is not None]
    pd_ = np.mean([(r["R_distance"] or 0) > 1 for r in rows])
    pa_ = np.mean([(r["R_angle"] or 0) > 1 for r in rows])
    return {"accepted": len(zs), "estimable": True, "rows": rows, "mean_c": float(np.mean(cs)),
            "distance_clearing": float(pd_), "angle_clearing": float(pa_), "delta": float(pa_ - pd_)}


def noise_reference(X0, db, npert):
    out = {}
    for sigma in SIGMAS:
        for tag, sub in (("member0", None), ("noise_free", X0)):
            rows, n_acc = ratios(noisy(X0, sigma, np.random.default_rng(1)), db, npert, substrate=sub)
            if not rows:
                out[f"{sigma}/{tag}"] = {"accepted": n_acc, "estimable": False}
                continue
            c = {r["pair"]: (math.log10(r["R_angle"] / r["R_distance"])
                             if r["R_angle"] and r["R_distance"] else None) for r in rows}
            out[f"{sigma}/{tag}"] = {"accepted": n_acc, "estimable": True, "c0": c,
                                     "mean_c0": float(np.mean([v for v in c.values() if v is not None]))}
    return out


def published_ratios(path):
    pub = {}
    if path.exists():
        for r in csv.DictReader(open(path)):
            pub.setdefault(r["target"], []).append((float(r["distance_signal_to_baseline"]),
                                                    float(r["angle_signal_to_baseline"])))
    return pub


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sample-root", type=Path, required=True)
    ap.add_argument("--bpmaps-root", type=Path, required=True)
    ap.add_argument("--targets", nargs="+", default=TARGETS)
    ap.add_argument("--skip-controls", action="store_true", help="omit the translation and rotation controls")
    ap.add_argument("--out", type=Path, default=Path("cohort_noise_reference.json"))
    args = ap.parse_args()
    pub = published_ratios(HERE.parent / "data" / "clearing_signal_ratios.csv")
    out = {}
    for t in args.targets:
        print(f"== {t}", flush=True)
        db = load_consensus_structure(t, args.bpmaps_root / t)
        files = sorted((args.sample_root / t).glob("Sample_*.pdb"))
        assert files and files[0].name == "Sample_0.pdb", f"{t}: first sample file is {files[0].name if files else None}"
        coords = [read_c1_coords(f) for f in files]
        Z, labels = [], None
        for c in coords:
            z, labels = extract_z(c, db)
            Z.append(z)
        Z = np.array(Z)
        X0 = coords[0]
        stems = stems_by_id(db)
        rec = {"pdb": PDB.get(t, t), "n_samples": len(files), "dotbracket": db, "pairs": [], "observed": {},
               "noise": {}}
        for _, _, key in matched_pairs(labels):
            a, b = [int(s.replace("stem", "")) for s in key.split(":")[1].split("-")]
            rec["pairs"].append({"pair": key, "stem_lengths": [len(stems[a].pairs), len(stems[b].pairs)],
                                 "pseudoknot": [stems[a].is_pseudoknot, stems[b].is_pseudoknot]})
        for npert in BUDGETS:
            rec["observed"][npert] = observed(Z, labels, X0, db, npert)
            if rec["observed"][npert]["estimable"]:
                rec["noise"][npert] = noise_reference(X0, db, npert)
        primary = 300 if rec["observed"][300]["estimable"] else (3000 if rec["observed"][3000]["estimable"] else None)
        rec["primary_budget"] = primary
        if primary and not args.skip_controls:
            ctl = controls(X0, db, primary)
            rec["controls"] = {k: [{x: e[x] for x in ("pair", "multiple", "target_distance_cleared",
                                                       "target_angle_cleared", "angle_calls_changed")}
                                   for e in ctl[k]] for k in ("translation", "rotation")}
            rec["controls"]["baseline_sd"] = ctl["pairs"]
        o = rec["observed"].get(300, {})
        if o.get("estimable") and rec["pdb"] in pub:
            mine = [(r["R_distance"], r["R_angle"]) for r in o["rows"]]
            ref = pub[rec["pdb"]]
            if len(mine) == len(ref):
                diff = max(abs(m - r) / max(abs(r), 1e-3) for pm, pr in zip(mine, ref) for m, r in zip(pm, pr))
                rec["input_check_max_relative_difference"] = float(diff)
                print(f"   input check against the published ratios: max relative difference {diff:.3f}")
            else:
                rec["input_check_max_relative_difference"] = None
                print(f"   input check: {len(mine)} pairs here, {len(ref)} published")
        out[t] = rec
    # cohort summary: excess contrast c - c0 per target at the primary budget
    summary = {}
    for sigma in SIGMAS:
        for tag in ("member0", "noise_free"):
            excess = {}
            for t, rec in out.items():
                b = rec["primary_budget"]
                if not b:
                    continue
                nz = rec["noise"][b].get(f"{sigma}/{tag}", {})
                if not nz.get("estimable"):
                    continue
                d = [r["c"] - nz["c0"][r["pair"]] for r in rec["observed"][b]["rows"]
                     if r["c"] is not None and nz["c0"].get(r["pair"]) is not None]
                excess[t] = float(np.mean(d))
            for label, keep in (("without_7kd1", [k for k in excess if k != "7kd1"]), ("all", list(excess))):
                x = [excess[k] for k in keep]
                w, p = exact_wilcoxon(x) if x else (None, None)
                summary[f"{sigma}/{tag}/{label}"] = {"excess_by_target": {k: excess[k] for k in keep},
                                                     "positive": int(sum(v > 0 for v in x)), "n": len(x),
                                                     "mean": float(np.mean(x)) if x else None, "wilcoxon_p": p}
    out["_summary"] = summary
    args.out.write_text(json.dumps(out, indent=1))
    print("\nExcess contrast c - c0 (mean over targets; positive / n; exact Wilcoxon p), targets other than 7KD1:")
    for sigma in SIGMAS:
        line = []
        for tag in ("member0", "noise_free"):
            s = summary[f"{sigma}/{tag}/without_7kd1"]
            if s["n"]:
                line.append(f"{tag}: {s['mean']:+.3f} ({s['positive']}/{s['n']}; p = {s['wilcoxon_p']:.4f})")
        print(f"  sigma {sigma}: " + " | ".join(line))
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
