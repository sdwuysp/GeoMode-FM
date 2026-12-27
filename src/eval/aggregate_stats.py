"""
Automated Statistical Aggregation Script (Phase 2.4).

Reads all `results/runs/*/metrics.json` directly (zero manual copying) and produces
`results/summary/main_stats.json` containing:
  - Mean, SD, 95% bootstrap CI per (dataset, protocol, method) across all seeds
  - Exact paired permutation & Wilcoxon p-values, Holm-Bonferroni adjusted q-values,
    paired Cohen's d, and Cliff's delta comparing GeoMode-FM (geomode_full) vs every baseline.
"""

import os
import sys
import glob
import json
import argparse
from collections import defaultdict
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.eval.metrics_and_stats import bootstrap_ci, compare_paired_methods, holm_bonferroni


def aggregate(runs_dir: str, out_json: str):
    files = sorted(glob.glob(os.path.join(runs_dir, "*", "metrics.json")))
    print(f"[Aggregate] Found {len(files)} run metrics.json files")

    # Group by (dataset, protocol, method) -> dict[seed -> metric_dict]
    # Keep latest run if a (dataset, method, seed) was rerun
    grouped = defaultdict(dict)
    run_provenance = defaultdict(list)

    for fp in files:
        with open(fp, "r") as f:
            d = json.load(f)
        ds = d["dataset"]
        meth = d["method"]
        seed = int(d["seed"])
        run_id = os.path.basename(os.path.dirname(fp))

        if d.get("in_montage") is not None:
            grouped[(ds, "in_montage", meth)][seed] = d["in_montage"]
            run_provenance[(ds, "in_montage", meth)].append(run_id)
        if d.get("cross_montage_19ch") is not None:
            grouped[(ds, "cross_montage_19ch", meth)][seed] = d["cross_montage_19ch"]
            run_provenance[(ds, "cross_montage_19ch", meth)].append(run_id)

    summary = defaultdict(lambda: defaultdict(dict))
    for (ds, proto, meth), seed_map in grouped.items():
        seeds = sorted(seed_map.keys())
        entry = {"n_seeds": len(seeds), "seeds": seeds, "run_ids": run_provenance[(ds, proto, meth)][-len(seeds):]}
        for metric_k in ["bacc", "auroc", "macro_f1", "auprc", "ece"]:
            vals = np.array([seed_map[s][metric_k] for s in seeds], dtype=np.float64)
            finite = vals[np.isfinite(vals)]
            if len(finite) == 0:
                continue
            lo, hi = bootstrap_ci(finite) if len(finite) > 1 else (float(finite[0]), float(finite[0]))
            entry[metric_k] = {
                "mean": float(np.mean(finite)),
                "sd": float(np.std(finite, ddof=1)) if len(finite) > 1 else 0.0,
                "ci95": [lo, hi],
                "per_seed": [float(v) for v in finite],
            }
        summary[ds][proto][meth] = entry

    # Pairwise statistical tests: geomode_full vs every other method within each (ds, proto)
    comparisons = defaultdict(lambda: defaultdict(dict))
    for ds in summary:
        for proto in summary[ds]:
            if "geomode_full" not in summary[ds][proto]:
                continue
            ours_seeds = set(summary[ds][proto]["geomode_full"]["seeds"])
            for metric_k in ["bacc", "auroc"]:
                if metric_k not in summary[ds][proto]["geomode_full"]:
                    continue
                other_methods = []
                raw_p_perm = []
                raw_p_wilc = []
                comp_list = []
                for meth, mdata in summary[ds][proto].items():
                    if meth == "geomode_full" or metric_k not in mdata:
                        continue
                    common_s = sorted(ours_seeds & set(mdata["seeds"]))
                    if len(common_s) < 2:
                        continue
                    ours_map = dict(zip(summary[ds][proto]["geomode_full"]["seeds"],
                                        summary[ds][proto]["geomode_full"][metric_k]["per_seed"]))
                    base_map = dict(zip(mdata["seeds"], mdata[metric_k]["per_seed"]))
                    a = np.array([ours_map[s] for s in common_s])
                    b = np.array([base_map[s] for s in common_s])
                    res = compare_paired_methods(a, b)
                    other_methods.append(meth)
                    raw_p_perm.append(res["p_perm"])
                    raw_p_wilc.append(res["p_wilcoxon"] if np.isfinite(res["p_wilcoxon"]) else 1.0)
                    comp_list.append(res)

                if other_methods:
                    q_perm = holm_bonferroni(raw_p_perm)
                    q_wilc = holm_bonferroni(raw_p_wilc)
                    for meth, res, qp, qw in zip(other_methods, comp_list, q_perm, q_wilc):
                        res["q_holm_perm"] = qp
                        res["q_holm_wilcoxon"] = qw
                        comparisons[ds][proto].setdefault(metric_k, {})[meth] = res

    os.makedirs(os.path.dirname(out_json), exist_ok=True)
    with open(out_json, "w") as f:
        json.dump({"summary": summary, "comparisons_vs_geomode_full": comparisons}, f, indent=2)
    print(f"[Aggregate] Saved summary to {out_json}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs_dir", type=str, default="results/runs")
    parser.add_argument("--out_json", type=str, default="results/summary/main_stats.json")
    args = parser.parse_args()
    aggregate(args.runs_dir, args.out_json)
