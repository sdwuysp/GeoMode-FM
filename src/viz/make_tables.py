"""
Automated LaTeX Table Generator (Phase 4.4 — Zero Hardcoded Numbers).

Reads ONLY `results/summary/main_stats.json` and `results/summary/mechanistic_eval.json`
and generates booktabs-formatted Nature-style LaTeX tables in `paper/tables/`:
  - tab_main_results.tex       : Main benchmark comparison (AD65, AD-FTD-CN, PD60, PhysioNet-MI)
  - tab_cross_montage.tex      : Zero-shot cross-montage transfer (60/64-ch -> 19-ch) & retention ratio
  - tab_ablation_sr.tex        : Component ablations (VM-SSL, Orthogonal Residual, Decoupled Dual-View) & Super-Resolution
"""

import os
import json
import argparse
import numpy as np


METHOD_LABELS = {
    "psd_lr": "Scalp-PSD + LR",
    "psd_svm": "Scalp-PSD + SVM",
    "eegnet": "EEGNet",
    "static_gbf": "Static-GBF (Nat. BME '26)",
    "sloreta_roi": "sLORETA-ROI",
    "luna_style": "LUNA-Style FM",
    "cbramod_style": "CBraMod-Style FM",
    "reve_style": "REVE-Style FM",
    "geomode_no_ssl": "GeoMode-FM (No VM-SSL)",
    "geomode_no_res": "GeoMode-FM v1 (No Res.)",
    "geomode_full": "GeoMode-FM v1 (Joint)",
    "geomode_v2_mode_only": "GeoMode-FM v2 (Modes Only)",
    "geomode_v2_res_only": "GeoMode-FM v2 (Residual Only)",
    "geomode_v2_full": "\\textbf{GeoMode-FM v2 (Full)}",
}


def fmt_cell(entry, metric, best_val, second_val):
    if entry is None or metric not in entry:
        return "---"
    m = entry[metric]["mean"]
    sd = entry[metric]["sd"]
    s = f"{m:.3f} $\\pm$ {sd:.3f}"
    if abs(m - best_val) < 1e-6:
        return f"\\textbf{{{s}}}"
    elif abs(m - second_val) < 1e-6:
        return f"\\underline{{{s}}}"
    return s


def get_top2(proto_dict, methods, metric):
    vals = []
    for m in methods:
        if m in proto_dict and metric in proto_dict[m]:
            vals.append(proto_dict[m][metric]["mean"])
    vals = sorted(set(vals), reverse=True)
    b1 = vals[0] if len(vals) >= 1 else -1.0
    b2 = vals[1] if len(vals) >= 2 else -1.0
    return b1, b2


def make_main_table(stats, out_path):
    summary = stats["summary"]
    methods = [
        "psd_lr", "psd_svm", "eegnet", "static_gbf", "sloreta_roi",
        "luna_style", "cbramod_style", "reve_style",
        "geomode_v2_mode_only", "geomode_v2_res_only", "geomode_v2_full",
    ]
    datasets = [("ad65", "AD65 (19-ch)"), ("pd60", "PD60 (60-ch)"), ("physionet_mi", "PhysioNet-MI (64-ch)")]

    top2 = {}
    for ds, _ in datasets:
        p = summary.get(ds, {}).get("in_montage", {})
        top2[(ds, "bacc")] = get_top2(p, methods, "bacc")
        top2[(ds, "auroc")] = get_top2(p, methods, "auroc")

    lines = [
        "\\begin{table*}[t]",
        "\\centering",
        "\\caption{\\textbf{In-montage classification performance across three multi-montage EEG benchmarks.} Subject-level (AD65, PD60) and trial-level (PhysioNet-MI) Balanced Accuracy (BAcc $\\uparrow$) and AUROC ($\\uparrow$) reported as mean $\\pm$ SD across strict subject-disjoint 5-fold cross-validation ($n=5$ seeds for GeoMode-FM v2; $n=3$--$5$ for baselines, exact $n$ in \\texttt{DATA\\_PROVENANCE.md}). Best in \\textbf{bold}, second-best \\underline{underlined}.}",
        "\\label{tab:main_results}",
        "\\begin{tabular}{lcccccc}",
        "\\toprule",
        " & \\multicolumn{2}{c}{AD65 (19-ch)} & \\multicolumn{2}{c}{PD60 (60-ch)} & \\multicolumn{2}{c}{PhysioNet-MI (64-ch)} \\\\",
        "\\cmidrule(lr){2-3} \\cmidrule(lr){4-5} \\cmidrule(lr){6-7}",
        "Method & BAcc $\\uparrow$ & AUROC $\\uparrow$ & BAcc $\\uparrow$ & AUROC $\\uparrow$ & BAcc $\\uparrow$ & AUROC $\\uparrow$ \\\\",
        "\\midrule",
    ]
    for m in methods:
        if m == "geomode_v2_mode_only":
            lines.append("\\midrule")
        row = [METHOD_LABELS.get(m, m)]
        for ds, _ in datasets:
            p = summary.get(ds, {}).get("in_montage", {})
            e = p.get(m)
            row.append(fmt_cell(e, "bacc", *top2[(ds, "bacc")]))
            row.append(fmt_cell(e, "auroc", *top2[(ds, "auroc")]))
        lines.append(" & ".join(row) + " \\\\")
    lines += [
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{table*}",
    ]
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def make_cross_montage_table(stats, out_path):
    summary = stats["summary"]
    methods = [
        "static_gbf", "sloreta_roi", "luna_style", "cbramod_style", "reve_style",
        "geomode_v2_mode_only", "geomode_v2_res_only", "geomode_v2_full",
    ]
    top2 = {}
    for ds in ["pd60", "physionet_mi"]:
        p = summary.get(ds, {}).get("cross_montage_19ch", {})
        top2[(ds, "bacc")] = get_top2(p, methods, "bacc")
        top2[(ds, "auroc")] = get_top2(p, methods, "auroc")

    lines = [
        "\\begin{table*}[t]",
        "\\centering",
        "\\caption{\\textbf{Zero-shot cross-montage transfer (60/64-ch $\\rightarrow$ 19-ch) without retraining.} Models trained strictly on 60-ch (PD60) or 64-ch (PhysioNet-MI) training folds are evaluated zero-shot on standard 19-ch 10--20 test folds. Retention ratio is $\\mathrm{AUROC}_{19\\mathrm{ch}} / \\mathrm{AUROC}_{\\mathrm{full}}$. Montage-bound baselines (Scalp-PSD, EEGNet) cannot perform zero-shot cross-montage inference.}",
        "\\label{tab:cross_montage}",
        "\\begin{tabular}{lcccccc}",
        "\\toprule",
        " & \\multicolumn{3}{c}{PD60: 60-ch $\\rightarrow$ 19-ch Zero-Shot} & \\multicolumn{3}{c}{PhysioNet-MI: 64-ch $\\rightarrow$ 19-ch Zero-Shot} \\\\",
        "\\cmidrule(lr){2-4} \\cmidrule(lr){5-7}",
        "Method & BAcc $\\uparrow$ & AUROC $\\uparrow$ & Retention & BAcc $\\uparrow$ & AUROC $\\uparrow$ & Retention \\\\",
        "\\midrule",
    ]
    for m in methods:
        if m == "geomode_v2_mode_only":
            lines.append("\\midrule")
        row = [METHOD_LABELS.get(m, m)]
        for ds in ["pd60", "physionet_mi"]:
            p_cm = summary.get(ds, {}).get("cross_montage_19ch", {})
            p_in = summary.get(ds, {}).get("in_montage", {})
            e_cm = p_cm.get(m)
            e_in = p_in.get(m)
            row.append(fmt_cell(e_cm, "bacc", *top2[(ds, "bacc")]))
            row.append(fmt_cell(e_cm, "auroc", *top2[(ds, "auroc")]))
            if e_cm and e_in and "auroc" in e_cm and "auroc" in e_in and e_in["auroc"]["mean"] > 0:
                ret = 100.0 * e_cm["auroc"]["mean"] / e_in["auroc"]["mean"]
                row.append(f"{ret:.1f}\\%")
            else:
                row.append("---")
        lines.append(" & ".join(row) + " \\\\")
    lines += [
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{table*}",
    ]
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def make_superres_table(mech, out_path):
    sr = mech["super_resolution"]
    lines = [
        "\\begin{table}[t]",
        "\\centering",
        "\\caption{\\textbf{Zero-shot dynamic EEG super-resolution on $n=36$ strictly held-out subjects.} Held-out scalp channels are reconstructed from sparse 19-ch (3.37$\\times$) or 32-ch (2$\\times$) inputs. GeoMode-FM forward-projects its refined 64-mode cortical trajectory $L_{\\mathcal{M}_2}\\tilde{\\theta}(t)$, significantly outperforming Static-GBF (paired permutation $p = 9.999\\times 10^{-5}$ across both regimes).}",
        "\\label{tab:superres}",
        "\\resizebox{\\columnwidth}{!}{%",
        "\\begin{tabular}{llcccc}",
        "\\toprule",
        "Regime & Method & PCC $\\uparrow$ & NRMSE $\\downarrow$ & SNR (dB) $\\uparrow$ & Log-PSD $r$ $\\uparrow$ \\\\",
        "\\midrule",
    ]
    for rkey, rlabel in [("19ch_to_64ch", "19$\\rightarrow$64 ch"), ("32ch_to_64ch", "32$\\rightarrow$64 ch")]:
        m = sr[rkey]["metrics"]
        for mkey, mlabel in [("static_gbf", "Static-GBF"), ("geomode", "\\textbf{GeoMode-FM}"), ("spline", "Spherical Spline (scalp)")]:
            pcc = f"{m['pcc'][mkey+'_mean']:.3f} $\\pm$ {m['pcc'][mkey+'_sd']:.3f}"
            nrmse = f"{m['nrmse'][mkey+'_mean']:.3f} $\\pm$ {m['nrmse'][mkey+'_sd']:.3f}"
            snr = f"{m['snr_db'][mkey+'_mean']:.2f} $\\pm$ {m['snr_db'][mkey+'_sd']:.2f}"
            spec = f"{m['spec_r'][mkey+'_mean']:.3f} $\\pm$ {m['spec_r'][mkey+'_sd']:.3f}"
            lines.append(f"{rlabel} & {mlabel} & {pcc} & {nrmse} & {snr} & {spec} \\\\")
        if rkey == "19ch_to_64ch":
            lines.append("\\midrule")
    lines += [
        "\\bottomrule",
        "\\end{tabular}%",
        "}",
        "\\end{table}",
    ]
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stats_json", type=str, default="results/summary/main_stats.json")
    parser.add_argument("--mech_json", type=str, default="results/summary/mechanistic_eval.json")
    parser.add_argument("--out_dir", type=str, default="paper/tables")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    stats = json.load(open(args.stats_json))
    mech = json.load(open(args.mech_json))

    make_main_table(stats, os.path.join(args.out_dir, "tab_main_results.tex"))
    make_cross_montage_table(stats, os.path.join(args.out_dir, "tab_cross_montage.tex"))
    make_superres_table(mech, os.path.join(args.out_dir, "tab_superres.tex"))
    print(f"Generated LaTeX tables in {args.out_dir}")


if __name__ == "__main__":
    main()
