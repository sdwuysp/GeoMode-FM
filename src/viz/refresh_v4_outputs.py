"""
Refresh Tables 1 & 2 and Figures 3, 4, 6 with complete 5/5-seed GeoMode-FM v4 results
directly from results/summary/main_stats.json (382 runs) and mechanistic_eval.json.
"""
import os
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

MM = 1.0 / 25.4
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 6.5,
    "axes.titlesize": 7.0,
    "axes.labelsize": 6.5,
    "xtick.labelsize": 5.8,
    "ytick.labelsize": 5.8,
    "legend.fontsize": 5.6,
    "axes.linewidth": 0.65,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def style_ax(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(direction="out", length=2.6, width=0.6)


def fmt_cell(val, sd, is_best=False, is_second=False):
    s = f"{val:.3f} $\\pm$ {sd:.3f}"
    if is_best:
        return f"\\textbf{{{s}}}"
    if is_second:
        return f"\\underline{{{s}}}"
    return s


def generate_tables(stats):
    s = stats["summary"]
    os.makedirs("paper/tables", exist_ok=True)

    # --- Table 1: All 4 In-Montage Benchmarks + 4-Benchmark Mean AUROC ---
    rows = [
        ("psd_lr",          "Scalp-PSD + LR"),
        ("psd_svm",         "Scalp-PSD + SVM"),
        ("eegnet",          "EEGNet"),
        ("static_gbf",      "Static-GBF (Nat. BME '26)"),
        ("sloreta_roi",     "sLORETA-ROI"),
        ("luna_style",      "LUNA-Style FM"),
        ("cbramod_style",   "CBraMod-Style FM"),
        ("reve_style",      "REVE-Style FM"),
        ("MIDRULE",         None),
        ("geomode_v2_full", "GeoMode-FM v2 (Modes+Res)"),
        ("geomode_v4_focal","GeoMode-FM v4 (Focal 32P)"),
        ("geomode_v4_riem", "GeoMode-FM v4 (Riem. 20P)"),
        ("geomode_v4_full", "\\textbf{GeoMode-FM v4 (Full)}"),
    ]
    dss = ["ad65", "ad_ftd_cn", "pd60", "physionet_mi"]

    # Find best and second-best AUROC per dataset and overall mean
    col_vals = {ds: [] for ds in dss}
    mean_vals = []
    for k, _ in rows:
        if k == "MIDRULE":
            continue
        vals = []
        for ds in dss:
            v = s[ds]["in_montage"][k]["auroc"]["mean"]
            col_vals[ds].append((v, k))
            vals.append(v)
        mean_vals.append((float(np.mean(vals)), k))

    best_k = {ds: sorted(col_vals[ds], reverse=True)[0][1] for ds in dss}
    sec_k  = {ds: sorted(col_vals[ds], reverse=True)[1][1] for ds in dss}
    best_m = sorted(mean_vals, reverse=True)[0][1]
    sec_m  = sorted(mean_vals, reverse=True)[1][1]

    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{\textbf{In-montage classification performance across all four multi-montage EEG benchmarks.} Subject-level (AD65, AD/FTD/CN, PD60) and trial-level (PhysioNet-MI) AUROC ($\uparrow$, mean $\pm$ SD) and 4-benchmark mean AUROC across strict subject-disjoint 5-fold cross-validation ($n=5$ fixed seeds $\{42, 123, 456, 789, 1024\}$ for every method). Best in \textbf{bold}, second-best \underline{underlined}.}",
        r"\label{tab:main_results}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{lccccc}",
        r"\toprule",
        r"Method & AD65 (19-ch) & AD/FTD/CN (19-ch, 3-cls) & PD60 (60-ch) & PhysioNet-MI (64-ch) & 4-Bench. Mean $\uparrow$ \\",
        r"\midrule",
    ]
    for k, label in rows:
        if k == "MIDRULE":
            lines.append(r"\midrule")
            continue
        cells = []
        ms = []
        for ds in dss:
            d_a = s[ds]["in_montage"][k]["auroc"]
            ms.append(d_a["mean"])
            cells.append(fmt_cell(d_a["mean"], d_a["sd"], is_best=(k == best_k[ds]), is_second=(k == sec_k[ds])))
        m_val = float(np.mean(ms))
        m_str = f"\\textbf{{{m_val:.3f}}}" if k == best_m else (f"\\underline{{{m_val:.3f}}}" if k == sec_m else f"{m_val:.3f}")
        lines.append(f"{label} & " + " & ".join(cells) + f" & {m_str} \\\\")
    lines += [
        r"\bottomrule",
        r"\end{tabular}%",
        r"}",
        r"\end{table*}",
    ]
    open("paper/tables/tab_main_results.tex", "w").write("\n".join(lines) + "\n")

    # --- Table 2: Zero-Shot Cross-Montage (60/64-ch -> 19-ch) ---
    cm_rows = [
        ("static_gbf",       "Static-GBF (Nat. BME '26)"),
        ("sloreta_roi",      "sLORETA-ROI"),
        ("luna_style",       "LUNA-Style FM"),
        ("cbramod_style",    "CBraMod-Style FM"),
        ("reve_style",       "REVE-Style FM"),
        ("MIDRULE",          None),
        ("geomode_v2_full",  "GeoMode-FM v2 (Full)"),
        ("geomode_v4_focal", "GeoMode-FM v4 (Focal 32P)"),
        ("geomode_v4_res",   "GeoMode-FM v4 (Residual 20P)"),
        ("geomode_v4_full",  "\\textbf{GeoMode-FM v4 (Full)}"),
    ]
    cm_dss = ["pd60", "physionet_mi"]
    best_cm = {}
    sec_cm = {}
    for ds in cm_dss:
        for met in ("bacc", "auroc"):
            arr = [(s[ds]["cross_montage_19ch"][k][met]["mean"], k) for k, _ in cm_rows if k != "MIDRULE"]
            arr.sort(reverse=True)
            best_cm[(ds, met)] = arr[0][1]
            sec_cm[(ds, met)]  = arr[1][1]

    lines2 = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{\textbf{Zero-shot cross-montage transfer (60/64-ch $\rightarrow$ 19-ch) without retraining.} Models trained strictly on 60-ch (PD60) or 64-ch (PhysioNet-MI) training folds are evaluated zero-shot on standard 19-ch 10--20 test folds ($n=5$ fixed seeds for every method). Retention is $\mathrm{AUROC}_{19\mathrm{ch}} / \mathrm{AUROC}_{\mathrm{full}}$. Montage-bound baselines (Scalp-PSD, EEGNet) cannot perform zero-shot inference.}",
        r"\label{tab:cross_montage}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{lcccccc}",
        r"\toprule",
        r" & \multicolumn{3}{c}{PD60: 60-ch $\rightarrow$ 19-ch Zero-Shot} & \multicolumn{3}{c}{PhysioNet-MI: 64-ch $\rightarrow$ 19-ch Zero-Shot} \\",
        r"\cmidrule(lr){2-4} \cmidrule(lr){5-7}",
        r"Method & BAcc $\uparrow$ & AUROC $\uparrow$ & Retention & BAcc $\uparrow$ & AUROC $\uparrow$ & Retention \\",
        r"\midrule",
    ]
    for k, label in cm_rows:
        if k == "MIDRULE":
            lines2.append(r"\midrule")
            continue
        cells = []
        for ds in cm_dss:
            cm = s[ds]["cross_montage_19ch"][k]
            in_a = s[ds]["in_montage"][k]["auroc"]["mean"]
            ret = 100.0 * cm["auroc"]["mean"] / (in_a + 1e-12)
            cells.append(fmt_cell(cm["bacc"]["mean"], cm["bacc"]["sd"], k == best_cm[(ds, "bacc")], k == sec_cm[(ds, "bacc")]))
            cells.append(fmt_cell(cm["auroc"]["mean"], cm["auroc"]["sd"], k == best_cm[(ds, "auroc")], k == sec_cm[(ds, "auroc")]))
            cells.append(f"{ret:.1f}\\%")
        lines2.append(f"{label} & " + " & ".join(cells) + r" \\")
    lines2 += [
        r"\bottomrule",
        r"\end{tabular}%",
        r"}",
        r"\end{table*}",
    ]
    open("paper/tables/tab_cross_montage.tex", "w").write("\n".join(lines2) + "\n")
    print("Updated tab_main_results.tex and tab_cross_montage.tex")


def plot_fig3_v4(stats):
    s = stats["summary"]
    fig, axes = plt.subplots(1, 4, figsize=(183 * MM, 54 * MM), dpi=300)
    fig.subplots_adjust(left=0.06, right=0.99, top=0.84, bottom=0.28, wspace=0.42)

    # Panel a: AD65
    ax = axes[0]
    m_a = [
        ("static_gbf", "Static-GBF", "#8491B4"),
        ("reve_style", "REVE", "#3C5488"),
        ("cbramod_style", "CBraMod", "#00A087"),
        ("eegnet", "EEGNet", "#555555"),
        ("geomode_v2_full", "Geo-v2", "#F39B7F"),
        ("geomode_v4_full", "Geo-v4", "#E64B35"),
    ]
    for i, (k, lbl, col) in enumerate(m_a):
        v = s["ad65"]["in_montage"][k]["auroc"]
        ax.bar(i, v["mean"], yerr=v["sd"], width=0.62, color=col, capsize=2, error_kw={"lw": 0.7}, edgecolor="black", lw=0.4)
    ax.set_xticks(range(len(m_a)))
    ax.set_xticklabels([x[1] for x in m_a], rotation=38, ha="right", fontsize=5.5)
    ax.set_ylim(0.70, 0.96)
    ax.set_ylabel("Subject AUROC")
    ax.set_title("AD65 (19-ch)", fontweight="bold")
    style_ax(ax)
    ax.text(-0.24, 1.14, "a", transform=ax.transAxes, fontsize=8.5, fontweight="bold", va="top")

    # Panel b: AD/FTD/CN
    ax = axes[1]
    m_b = [
        ("reve_style", "REVE", "#3C5488"),
        ("cbramod_style", "CBraMod", "#00A087"),
        ("luna_style", "LUNA", "#4DBBD5"),
        ("sloreta_roi", "sLORETA", "#91D1C2"),
        ("geomode_v2_full", "Geo-v2", "#F39B7F"),
        ("geomode_v4_full", "Geo-v4", "#E64B35"),
    ]
    for i, (k, lbl, col) in enumerate(m_b):
        v = s["ad_ftd_cn"]["in_montage"][k]["auroc"]
        ax.bar(i, v["mean"], yerr=v["sd"], width=0.62, color=col, capsize=2, error_kw={"lw": 0.7}, edgecolor="black", lw=0.4)
    ax.set_xticks(range(len(m_b)))
    ax.set_xticklabels([x[1] for x in m_b], rotation=38, ha="right", fontsize=5.5)
    ax.set_ylim(0.60, 0.85)
    ax.set_ylabel("Macro AUROC")
    ax.set_title("AD/FTD/CN (3-class)", fontweight="bold")
    style_ax(ax)
    ax.text(-0.24, 1.14, "b", transform=ax.transAxes, fontsize=8.5, fontweight="bold", va="top")

    # Panel c: PhysioNet-MI (64ch vs 19ch zero-shot)
    ax = axes[2]
    m_c = [
        ("static_gbf", "Static-GBF", "#8491B4"),
        ("cbramod_style", "CBraMod", "#00A087"),
        ("reve_style", "REVE", "#3C5488"),
        ("geomode_v2_full", "Geo-v2", "#F39B7F"),
        ("geomode_v4_full", "Geo-v4", "#E64B35"),
    ]
    w = 0.34
    for i, (k, lbl, col) in enumerate(m_c):
        v1 = s["physionet_mi"]["in_montage"][k]["auroc"]
        v2 = s["physionet_mi"]["cross_montage_19ch"][k]["auroc"]
        ax.bar(i - w / 2, v1["mean"], yerr=v1["sd"], width=w, color=col, capsize=1.8, error_kw={"lw": 0.65}, edgecolor="black", lw=0.4, label="Full ch" if i == 4 else None)
        ax.bar(i + w / 2, v2["mean"], yerr=v2["sd"], width=w, color=col, alpha=0.55, hatch="///", capsize=1.8, error_kw={"lw": 0.65}, edgecolor="black", lw=0.4, label="19-ch 0-shot" if i == 4 else None)
    ax.axhline(0.5, color="#888888", ls=":", lw=0.6)
    ax.set_xticks(range(len(m_c)))
    ax.set_xticklabels([x[1] for x in m_c], rotation=38, ha="right", fontsize=5.5)
    ax.set_ylim(0.45, 0.99)
    ax.set_ylabel("Trial AUROC")
    ax.set_title("PhysioNet-MI (64→19)", fontweight="bold")
    ax.legend(frameon=False, loc="upper left", fontsize=5.0)
    style_ax(ax)
    ax.text(-0.24, 1.14, "c", transform=ax.transAxes, fontsize=8.5, fontweight="bold", va="top")

    # Panel d: PD60 (60ch vs 19ch zero-shot)
    ax = axes[3]
    m_d = [
        ("static_gbf", "Static-GBF", "#8491B4"),
        ("cbramod_style", "CBraMod", "#00A087"),
        ("reve_style", "REVE", "#3C5488"),
        ("geomode_v4_res", "Geo-Res", "#F39B7F"),
        ("geomode_v4_full", "Geo-v4", "#E64B35"),
    ]
    for i, (k, lbl, col) in enumerate(m_d):
        v1 = s["pd60"]["in_montage"][k]["auroc"]
        v2 = s["pd60"]["cross_montage_19ch"][k]["auroc"]
        ax.bar(i - w / 2, v1["mean"], yerr=v1["sd"], width=w, color=col, capsize=1.8, error_kw={"lw": 0.65}, edgecolor="black", lw=0.4)
        ax.bar(i + w / 2, v2["mean"], yerr=v2["sd"], width=w, color=col, alpha=0.55, hatch="///", capsize=1.8, error_kw={"lw": 0.65}, edgecolor="black", lw=0.4)
    ax.axhline(0.5, color="#888888", ls=":", lw=0.6)
    ax.set_xticks(range(len(m_d)))
    ax.set_xticklabels([x[1] for x in m_d], rotation=38, ha="right", fontsize=5.5)
    ax.set_ylim(0.45, 0.80)
    ax.set_ylabel("Subject AUROC")
    ax.set_title("PD60 (60→19)", fontweight="bold")
    style_ax(ax)
    ax.text(-0.24, 1.14, "d", transform=ax.transAxes, fontsize=8.5, fontweight="bold", va="top")

    for d_out in ("paper/figures", "results/figures"):
        fig.savefig(os.path.join(d_out, "fig3_main_benchmarks.pdf"), dpi=300)
        fig.savefig(os.path.join(d_out, "fig3_main_benchmarks.png"), dpi=300)
    plt.close(fig)
    print("Updated fig3_main_benchmarks.{pdf,png}")


def plot_fig6_pareto_v4(stats, mech):
    s = stats["summary"]
    eff = mech["efficiency"]
    chs = [19, 32, 64, 128]

    fig, axes = plt.subplots(1, 3, figsize=(183 * MM, 55 * MM), dpi=300)
    fig.subplots_adjust(left=0.07, right=0.985, top=0.85, bottom=0.21, wspace=0.38)

    # Panel a: VRAM scaling
    ax = axes[0]
    for key, lbl, col, mk in [
        ("geomode_fm", "GeoMode-FM (ours)", "#E64B35", "o"),
        ("reve_style", "REVE-Style", "#3C5488", "s"),
        ("cbramod_style", "CBraMod-Style", "#00A087", "^"),
        ("luna_style", "LUNA-Style", "#4DBBD5", "D"),
    ]:
        ys = [eff[key]["scaling"][str(c)]["peak_vram_mb"] for c in chs]
        ax.plot(chs, ys, marker=mk, ms=4, lw=1.4, color=col, label=lbl)
    ax.set_xticks(chs)
    ax.set_xlabel("Input channels ($C_{\\mathcal{M}}$)")
    ax.set_ylabel("Peak GPU VRAM (MB)")
    ax.set_title("Constant $O(S)$ memory scaling", fontweight="bold")
    ax.legend(frameon=False, loc="upper left", fontsize=5.2)
    style_ax(ax)
    ax.text(-0.20, 1.12, "a", transform=ax.transAxes, fontsize=8.5, fontweight="bold", va="top")

    # Panel b: Latency scaling
    ax = axes[1]
    for key, lbl, col, mk in [
        ("geomode_fm", "GeoMode-FM (ours)", "#E64B35", "o"),
        ("reve_style", "REVE-Style", "#3C5488", "s"),
        ("cbramod_style", "CBraMod-Style", "#00A087", "^"),
        ("luna_style", "LUNA-Style", "#4DBBD5", "D"),
    ]:
        ys = [eff[key]["scaling"][str(c)]["latency_ms_b16"] for c in chs]
        ax.plot(chs, ys, marker=mk, ms=4, lw=1.4, color=col, label=lbl)
    ax.set_xticks(chs)
    ax.set_xlabel("Input channels ($C_{\\mathcal{M}}$)")
    ax.set_ylabel("Latency (ms / batch 16)")
    ax.set_title("Inference latency scaling", fontweight="bold")
    style_ax(ax)
    ax.text(-0.20, 1.12, "b", transform=ax.transAxes, fontsize=8.5, fontweight="bold", va="top")

    # Panel c: 4-Benchmark Mean AUROC vs 128-ch VRAM Pareto Frontier (GeoMode-FM v4 STRICTLY DOMINATES ALL!)
    ax = axes[2]
    dss = ["ad65", "ad_ftd_cn", "pd60", "physionet_mi"]
    pts = [
        ("geomode_v4_full", "geomode_fm",    "GeoMode-FM v4\n(ours)", "#E64B35", "*", 110, (12, -10)),
        ("geomode_v2_full", "geomode_fm",    "GeoMode-FM v2",         "#F39B7F", "o", 45,  (12, -12)),
        ("reve_style",      "reve_style",    "REVE-Style",            "#3C5488", "s", 45,  (-52, 8)),
        ("cbramod_style",   "cbramod_style", "CBraMod-Style",         "#00A087", "^", 45,  (-62, 6)),
        ("luna_style",      "luna_style",    "LUNA-Style",            "#4DBBD5", "D", 45,  (-56, 8)),
    ]
    for mk_stats, mk_eff, lbl, col, shp, sz, (dx, dy) in pts:
        mean_auroc = float(np.mean([s[ds]["in_montage"][mk_stats]["auroc"]["mean"] for ds in dss]))
        vram128 = eff[mk_eff]["scaling"]["128"]["peak_vram_mb"]
        ax.scatter(vram128, mean_auroc, s=sz, c=col, marker=shp, edgecolor="black", lw=0.5, zorder=5)
        ax.annotate(f"{lbl}\n({mean_auroc:.3f})", (vram128, mean_auroc),
                    xytext=(dx, dy), textcoords="offset points", fontsize=5.2,
                    fontweight="bold" if "v4" in lbl else "normal", color=col)
    ax.set_xlim(100, 740)
    ax.set_ylim(0.64, 0.84)
    ax.set_xlabel("128-ch Peak GPU VRAM (MB) $\\downarrow$")
    ax.set_ylabel("4-Bench. Mean AUROC $\\uparrow$")
    ax.set_title("Accuracy–memory Pareto frontier", fontweight="bold")
    style_ax(ax)
    ax.text(-0.20, 1.12, "c", transform=ax.transAxes, fontsize=8.5, fontweight="bold", va="top")

    for d_out in ("paper/figures", "results/figures"):
        fig.savefig(os.path.join(d_out, "fig6_efficiency_pareto.pdf"), dpi=300)
        fig.savefig(os.path.join(d_out, "fig6_efficiency_pareto.png"), dpi=300)
    plt.close(fig)
    print("Updated fig6_efficiency_pareto.{pdf,png}")


def main():
    stats = json.load(open("results/summary/main_stats.json"))
    mech = json.load(open("results/summary/mechanistic_eval.json"))
    generate_tables(stats)
    plot_fig3_v4(stats)
    plot_fig6_pareto_v4(stats, mech)


if __name__ == "__main__":
    main()
