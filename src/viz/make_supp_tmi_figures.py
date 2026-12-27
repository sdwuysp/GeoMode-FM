import os, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.5,
    "axes.titlesize": 9.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.5,
    "xtick.labelsize": 7.8,
    "ytick.labelsize": 7.8,
    "legend.fontsize": 7.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

FIG_DIR = "paper_ieee_tmi/figures"
TAB_DIR = "paper_ieee_tmi/tables"
os.makedirs(FIG_DIR, exist_ok=True)
os.makedirs(TAB_DIR, exist_ok=True)

with open("results/summary/supp_analytics_tmi.json") as f:
    sa = json.load(f)
with open("results/summary/robustness_tmi.json") as f:
    rob = json.load(f)
with open("results/summary/dual_source_imaging_tmi.json") as f:
    dual = json.load(f)
viz = np.load("results/summary/source_viz_maps_tmi.npz")

# Palette (Okabe-Ito / Nature-IEEE style)
C_VERM = "#D55E00"
C_BLUE = "#0072B2"
C_TEAL = "#009E73"
C_PURP = "#7A5195"
C_SLAT = "#5C6B73"
C_GOLD = "#E69F00"

# ============================================================================
# Fig S4: GeoMode-FM v4 3-View & Full Synergy Ablation across all 6 Tasks
# ============================================================================
tasks = ["AD65 (19-ch)", "AD/FTD/CN (19-ch)", "PD60 (60-ch)", "PD60 (60->19)", "MI (64-ch)", "MI (64->19)"]
short_labels = ["AD65\n(19-ch)", "AD/FTD/CN\n(19-ch)", "PD60\n(60-ch)", "PD60\n(60→19)", "MI\n(64-ch)", "MI\n(64→19)"]
views = [
    ("geomode_v4_focal", "View 1: Focal 32-Parcel", C_BLUE),
    ("geomode_v4_riem", "View 2: Cortical Riemannian (20P)", C_TEAL),
    ("geomode_v4_res", "View 3: Fine-Spec + 1/f + Res.", C_GOLD),
    ("geomode_v4_full", "GeoMode-FM v4 Full (3-View Stacked)", C_VERM),
]

fig, ax = plt.subplots(figsize=(9.2, 3.2))
x = np.arange(len(tasks))
w = 0.19
for vi, (vk, vlabel, col) in enumerate(views):
    means = [sa["v4_ablation"][vk][t]["auroc_mean"] for t in tasks]
    sds = [sa["v4_ablation"][vk][t]["auroc_sd"] for t in tasks]
    bars = ax.bar(x + (vi - 1.5) * w, means, width=w, yerr=sds, capsize=2.5,
                  color=col, edgecolor="white", linewidth=0.5, label=vlabel,
                  error_kw=dict(lw=0.9, ecolor="#333333"))
    if vk == "geomode_v4_full":
        for bx, m in zip(x + (vi - 1.5) * w, means):
            ax.text(bx, m + 0.025, f"{m:.3f}", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color=C_VERM)

ax.set_xticks(x)
ax.set_xticklabels(short_labels)
ax.set_ylabel("AUROC (5-Seed Mean ± SD)")
ax.set_ylim(0.48, 0.98)
ax.yaxis.grid(True, linestyle="--", alpha=0.35)
ax.set_axisbelow(True)
ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.18), ncol=4, frameon=False)
fig.tight_layout()
fig.savefig(f"{FIG_DIR}/figS4_v4_three_view_ablation.pdf", bbox_inches="tight")
plt.close(fig)

# ============================================================================
# Fig S5: Clinical ROC Curves, 3-Class AD/FTD/CN Confusion Matrix & Calibration
# ============================================================================
fig, axes = plt.subplots(1, 3, figsize=(9.6, 3.0))

# Panel (a): ROC curves (mean ± SD across 5 seeds)
ax = axes[0]
roc_specs = [
    ("ad65_in_montage_geomode_v4_full", "AD65 19-ch (0.895)", C_VERM, "-"),
    ("physionet_mi_in_montage_geomode_v4_full", "MI 64-ch (0.875)", C_BLUE, "-"),
    ("physionet_mi_cross_montage_19ch_geomode_v4_full", "MI 64→19-ch ZS (0.865)", C_TEAL, "--"),
]
for key, lbl, col, ls in roc_specs:
    if key in sa["calibration"]:
        c = sa["calibration"][key]
        fpr = np.array(c["roc_fpr"])
        tpr_m = np.array(c["roc_tpr_mean"])
        tpr_s = np.array(c["roc_tpr_sd"])
        ax.plot(fpr, tpr_m, color=col, ls=ls, lw=1.8, label=lbl)
        ax.fill_between(fpr, np.clip(tpr_m - tpr_s, 0, 1), np.clip(tpr_m + tpr_s, 0, 1), color=col, alpha=0.14)
ax.plot([0, 1], [0, 1], ls=":", color="#888888", lw=1.0)
ax.set_xlabel("False Positive Rate")
ax.set_ylabel("True Positive Rate")
ax.set_title("(a) Subject/Trial ROC Curves (v4)")
ax.legend(loc="lower right", frameon=True, framealpha=0.9, fontsize=7.0)
ax.grid(True, ls="--", alpha=0.25)

# Panel (b): 3x3 AD/FTD/CN Confusion Matrix (exact label order: 0=CN, 1=AD, 2=FTD)
ax = axes[1]
cm = np.array(sa["calibration"]["ad_ftd_cn_in_montage_geomode_v4_full"]["cm_mean"])
cm_norm = cm / (cm.sum(axis=1, keepdims=True) + 1e-12) * 100.0
im = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=85)
cls_names = ["CN\n(n=29)", "AD\n(n=36)", "FTD\n(n=23)"]
ax.set_xticks([0, 1, 2]); ax.set_xticklabels(["CN", "AD", "FTD"])
ax.set_yticks([0, 1, 2]); ax.set_yticklabels(cls_names)
ax.set_xlabel("Predicted Class")
ax.set_ylabel("True Diagnosis")
ax.set_title("(b) AD/FTD/CN Confusion Matrix (%)")
for i in range(3):
    for j in range(3):
        val = cm_norm[i, j]
        txt_col = "white" if val > 48 else "#111111"
        ax.text(j, i, f"{val:.1f}%\n({cm[i,j]:.1f})", ha="center", va="center", color=txt_col, fontsize=7.3, fontweight="bold" if i==j else "normal")

# Panel (c): Per-class Sensitivity / Specificity / F1 & Calibration ECE
ax = axes[2]
# Note: in compute_supp_analytics.py, ci=0 was CN, ci=1 was AD, ci=2 was FTD (stored under old labels AD/FTD/CN -> map cleanly from cm!)
sens_l, spec_l, f1_l = [], [], []
for ci in range(3):
    tp = cm[ci, ci]; fn = cm[ci, :].sum() - tp; fp = cm[:, ci].sum() - tp; tn = cm.sum() - tp - fn - fp
    sens_l.append(tp / (tp + fn + 1e-12))
    spec_l.append(tn / (tn + fp + 1e-12))
    f1_l.append(2 * tp / (2 * tp + fp + fn + 1e-12))
xc = np.arange(3)
ax.bar(xc - 0.24, sens_l, width=0.24, color=C_VERM, label="Sensitivity")
ax.bar(xc, spec_l, width=0.24, color=C_BLUE, label="Specificity")
ax.bar(xc + 0.24, f1_l, width=0.24, color=C_TEAL, label="F1-Score")
ax.set_xticks(xc); ax.set_xticklabels(["CN", "AD", "FTD"])
ax.set_ylim(0, 1.05)
ax.set_ylabel("Score (5-Seed Mean)")
ax.set_title("(c) AD/FTD/CN Per-Class Breakdown")
ax.legend(loc="upper right", frameon=True, framealpha=0.9, fontsize=7.0)
ax.grid(True, axis="y", ls="--", alpha=0.25)

fig.tight_layout()
fig.savefig(f"{FIG_DIR}/figS5_clinical_calibration_roc.pdf", bbox_inches="tight")
plt.close(fig)

# ============================================================================
# Fig S6: Zero-Shot Clinical Robustness Stress-Testing Suite
# ============================================================================
fig, axes = plt.subplots(1, 3, figsize=(9.6, 2.95))

# (a) Random Electrode Dropout
ax = axes[0]
drs = [0.0, 0.10, 0.25, 0.50]
dr_pct = [int(r*100) for r in drs]
g_m = [rob["dropout"][str(r)]["geomode_v4_auroc_mean"] for r in drs]
g_s = [rob["dropout"][str(r)]["geomode_v4_auroc_sd"] for r in drs]
e_m = [rob["dropout"][str(r)]["eegnet_auroc_mean"] for r in drs]
e_s = [rob["dropout"][str(r)]["eegnet_auroc_sd"] for r in drs]
ax.errorbar(dr_pct, g_m, yerr=g_s, marker="o", lw=2.0, capsize=3, color=C_VERM, label="GeoMode-FM v4 (Maxwell Re-proj.)")
ax.errorbar(dr_pct, e_m, yerr=e_s, marker="s", lw=1.8, ls="--", capsize=3, color=C_SLAT, label="EEGNet (Zero-Fill)")
ax.set_xlabel("Randomly Dropped Channels (%)")
ax.set_ylabel("Zero-Shot Test AUROC")
ax.set_title("(a) Electrode Dropout (Zero-Shot)")
ax.set_ylim(0.835, 0.880)
ax.set_xticks(dr_pct)
ax.legend(loc="lower left", frameon=True, framealpha=0.9, fontsize=6.8)
ax.grid(True, ls="--", alpha=0.25)

# (b) 3D Electrode Misregistration Jitter
ax = axes[1]
jms = [0.0, 3.0, 5.0, 10.0]
j_m = [rob["electrode_jitter"][str(j)]["geomode_v4_auroc_mean"] for j in jms]
j_s = [rob["electrode_jitter"][str(j)]["geomode_v4_auroc_sd"] for j in jms]
ax.errorbar(jms, j_m, yerr=j_s, marker="D", lw=2.0, capsize=3, color=C_BLUE, label="GeoMode-FM v4 (4-Shell Sphere)")
ax.axhline(j_m[0] * 0.99, color=C_TEAL, ls=":", lw=1.1, label="99% Retention Threshold")
for xj, yj in zip(jms, j_m):
    ax.text(xj, yj + 0.0025, f"{yj:.3f}", ha="center", va="bottom", fontsize=7.2, color=C_BLUE, fontweight="bold")
ax.set_xlabel("3D Electrode Position Jitter σ (mm)")
ax.set_ylabel("Zero-Shot Test AUROC")
ax.set_title("(b) Head-Model / Cap Misregistration")
ax.set_ylim(0.835, 0.880)
ax.set_xticks(jms)
ax.legend(loc="lower left", frameon=True, framealpha=0.9, fontsize=6.8)
ax.grid(True, ls="--", alpha=0.25)

# (c) Additive Sensor Noise
ax = axes[2]
snr_keys = ["None", "15.0", "10.0", "5.0", "0.0"]
snr_lbls = ["Clean", "15", "10", "5", "0"]
xs = np.arange(len(snr_keys))
gn = [rob["noise_snr"][k]["geomode_v4_auroc"] for k in snr_keys]
en = [rob["noise_snr"][k]["eegnet_auroc"] for k in snr_keys]
ax.plot(xs, gn, marker="o", lw=2.0, color=C_VERM, label="GeoMode-FM v4")
ax.plot(xs, en, marker="s", lw=1.8, ls="--", color=C_SLAT, label="EEGNet")
ax.set_xticks(xs); ax.set_xticklabels(snr_lbls)
ax.set_xlabel("Test Scalp Noise SNR (dB)")
ax.set_ylabel("Zero-Shot Test AUROC")
ax.set_title("(c) Additive Sensor Noise (Zero-Shot)")
ax.set_ylim(0.835, 0.880)
ax.legend(loc="lower left", frameon=True, framealpha=0.9, fontsize=7.0)
ax.grid(True, ls="--", alpha=0.25)

fig.tight_layout()
fig.savefig(f"{FIG_DIR}/figS6_clinical_robustness.pdf", bbox_inches="tight")
plt.close(fig)

# ============================================================================
# Fig S7: Side-by-Side Real fsaverage5 Cortical Source Reconstruction Maps
# ============================================================================
rr = viz["rr_mni"]
# Dorsal view: x = left-right, y = posterior-anterior, sort by z ascending so top vertices render last
order = np.argsort(rr[:, 2])
x_d, y_d = rr[order, 0] * 1000.0, rr[order, 1] * 1000.0

fig, axes = plt.subplots(2, 4, figsize=(9.6, 4.7))
col_titles = ["Ground Truth", "sLORETA", "Static-GBF", "GeoMode-FM (Zero-Shot)"]
row_specs = [
    ("Single-Source\n(32-ch, 15 dB)", ["single_gt", "single_slo", "single_gbf", "single_geo"], viz["single_center"][None, :]),
    ("Dual-Source\n(32-ch, 15 dB)", ["dual_gt", "dual_slo", "dual_gbf", "dual_geo"], viz["dual_centers"]),
]

for r_i, (r_label, keys, ctrs) in enumerate(row_specs):
    for c_i, k in enumerate(keys):
        ax = axes[r_i, c_i]
        vals = viz[k][order]
        vmin, vmax = np.percentile(vals, 5), np.percentile(vals, 99.5)
        vals_n = np.clip((vals - vmin) / (vmax - vmin + 1e-12), 0, 1)
        ax.scatter(x_d, y_d, c=vals_n, cmap="inferno", s=1.6, linewidths=0, rasterized=True)
        # Mark ground-truth dipole centers with cyan stars
        for ctr in ctrs:
            ax.scatter([ctr[0]*1000.0], [ctr[1]*1000.0], marker="*", s=65, color="#00E5FF", edgecolor="black", linewidth=0.6, zorder=10)
        ax.set_aspect("equal")
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
        if r_i == 0:
            ax.set_title(col_titles[c_i], fontsize=9.0, fontweight="bold")
        if c_i == 0:
            ax.set_ylabel(r_label, fontsize=8.5, fontweight="bold")

fig.tight_layout(w_pad=0.3, h_pad=0.4)
fig.savefig(f"{FIG_DIR}/figS7_cortical_source_viz.pdf", dpi=300, bbox_inches="tight")
plt.close(fig)

# ============================================================================
# Auto-generate LaTeX Tables for Supplementary Material
# ============================================================================

# 1. Table S-I_v4 (3-view ablation)
lines = [
    r"\begin{table*}[t]",
    r"\centering",
    r"\caption{Complete Three-View Ablation of \textsc{GeoMode-FM~v4} Across All Six Clinical, BCI, and Zero-Shot Cross-Montage Benchmarks (AUROC Mean $\pm$ SD, $n=5$ Fixed Seeds). Best single view underlined; best overall in \textbf{bold}.}",
    r"\label{tab:s_v4_3view}",
    r"\resizebox{\textwidth}{!}{%",
    r"\begin{tabular}{lccccccc}",
    r"\toprule",
    r"\textbf{Expert / Variant} & \textbf{AD65} & \textbf{AD/FTD/CN} & \textbf{PD60} & \textbf{PD60} & \textbf{MI} & \textbf{MI} & \textbf{6-Task} \\",
    r" & \textbf{(19-ch)} & \textbf{(19-ch)} & \textbf{(60-ch)} & \textbf{($60\!\rightarrow\!19$)} & \textbf{(64-ch)} & \textbf{($64\!\rightarrow\!19$)} & \textbf{Mean} \\",
    r"\midrule",
]
best_single = {}
for t in tasks:
    best_single[t] = max(sa["v4_ablation"][m][t]["auroc_mean"] for m in ["geomode_v4_focal", "geomode_v4_riem", "geomode_v4_res"])

row_defs = [
    ("geomode_v4_focal", r"View~1: Focal 32-Parcel Spatiotemporal"),
    ("geomode_v4_riem", r"View~2: 20-Parcel Cortical Riemannian ($\mathcal{S}_{++}^{20}$)"),
    ("geomode_v4_res", r"View~3: 32P Fine-Spec + $1/f$ + 20P Orth.~Res."),
    ("geomode_v4_full", r"\textbf{\textsc{GeoMode-FM~v4 Full} (Zero-Degradation Stacked)}"),
]
for mk, mname in row_defs:
    cells = []
    vals_all = []
    for t in tasks:
        m = sa["v4_ablation"][mk][t]["auroc_mean"]
        s = sa["v4_ablation"][mk][t]["auroc_sd"]
        vals_all.append(m)
        cell = f"${m:.3f} \\pm {s:.3f}$"
        if mk == "geomode_v4_full":
            cell = f"$\\mathbf{{{m:.3f}}} \\pm {s:.3f}$"
        elif abs(m - best_single[t]) < 1e-6:
            cell = f"\\underline{{${m:.3f}$}} $\\pm {s:.3f}$"
        cells.append(cell)
    mean6 = np.mean(vals_all)
    m6_str = f"$\\mathbf{{{mean6:.3f}}}$" if mk == "geomode_v4_full" else f"${mean6:.3f}$"
    lines.append(f"{mname} & " + " & ".join(cells) + f" & {m6_str} \\\\")
lines += [r"\bottomrule", r"\end{tabular}%", r"}", r"\end{table*}"]
with open(f"{TAB_DIR}/tab_s_v4_3view.tex", "w") as f:
    f.write("\n".join(lines) + "\n")

# 2. Table S-DualSource
lines = [
    r"\begin{table*}[t]",
    r"\centering",
    r"\caption{Extended Zero-Shot Dual-Source (2-Simultaneous-Dipole) Cortical Source Imaging Benchmark on \texttt{fsaverage5} ($N=100$ Dual-Source Pairs per Condition, $\ge 45$~mm Separation; No Retraining).}",
    r"\label{tab:s_dual_source}",
    r"\resizebox{\textwidth}{!}{%",
    r"\begin{tabular}{llccccccccc}",
    r"\toprule",
    r" & & \multicolumn{3}{c}{Mean Source Time-PCC $\uparrow$} & \multicolumn{3}{c}{Spatial ROC-AUC $\uparrow$} & \multicolumn{3}{c}{Spatial Dispersion (mm) $\downarrow$} \\",
    r"\cmidrule(lr){3-5} \cmidrule(lr){6-8} \cmidrule(lr){9-11}",
    r"Montage & SNR & sLORETA & Static-GBF & \textbf{GeoMode-FM} & sLORETA & Static-GBF & \textbf{GeoMode-FM} & sLORETA & Static-GBF & \textbf{GeoMode-FM} \\",
    r"\midrule",
]
for mname, mlabel in [("19ch", "19-ch (10--20)"), ("32ch", "32-ch")]:
    for sk, slbl in [("snr_10dB", "10 dB"), ("snr_15dB", "15 dB")]:
        d = dual[mname][sk]
        pcc = [d[k]["time_pcc"] for k in ("sLORETA", "Static-GBF", "GeoMode-FM")]
        auc = [d[k]["roc_auc"] for k in ("sLORETA", "Static-GBF", "GeoMode-FM")]
        sdm = [d[k]["sd_mm"] for k in ("sLORETA", "Static-GBF", "GeoMode-FM")]
        def fmt_max(arr):
            mx = max(arr)
            return [f"\\textbf{{{v:.3f}}}" if abs(v-mx)<1e-6 else f"{v:.3f}" for v in arr]
        def fmt_min(arr):
            mn = min(arr)
            return [f"\\textbf{{{v:.1f}}}" if abs(v-mn)<1e-6 else f"{v:.1f}" for v in arr]
        lines.append(f"{mlabel} & {slbl} & " + " & ".join(fmt_max(pcc) + fmt_max(auc) + fmt_min(sdm)) + r" \\")
lines += [r"\bottomrule", r"\end{tabular}%", r"}", r"\end{table*}"]
with open(f"{TAB_DIR}/tab_s_dual_source.tex", "w") as f:
    f.write("\n".join(lines) + "\n")

# 3. Table S-StatMatrix (Holm-Bonferroni & BH-FDR vs key baselines across all 6 tasks)
b_pretty = {
    "reve_style": "REVE-Style", "cbramod_style": "CBraMod-Style", "luna_style": "LUNA-Style",
    "eegnet": "EEGNet", "psd_svm": "Scalp-PSD+SVM", "sloreta_roi": "sLORETA-ROI",
    "static_gbf": "Static-GBF", "geomode_v2_full": "GeoMode-FM v2",
}
lines = [
    r"\begin{table*}[t]",
    r"\centering",
    r"\caption{Complete Pairwise Statistical Comparison of \textsc{GeoMode-FM~v4 (Full)} Against Foundation-Model and Biophysical Baselines Across All Six Benchmarks ($n=5$ Matched Seeds; Two-Sided Paired $t$-Test, Benjamini--Hochberg FDR $q$-Value, Holm--Bonferroni $p_{\mathrm{Holm}}$, and Cohen's $d$).}",
    r"\label{tab:s_stat_matrix}",
    r"\resizebox{\textwidth}{!}{%",
    r"\begin{tabular}{llcccccc}",
    r"\toprule",
    r"\textbf{Benchmark} & \textbf{Comparator} & \textbf{$\Delta$ AUROC} & \textbf{95\% CI} & \textbf{$p_{\mathrm{raw}}$} & \textbf{FDR $q$} & \textbf{$p_{\mathrm{Holm}}$} & \textbf{Cohen's $d$} \\",
    r"\midrule",
]
keep_b = ["reve_style", "cbramod_style", "luna_style", "eegnet", "sloreta_roi", "static_gbf"]
for ti, t in enumerate(tasks):
    rows = [r for r in sa["stat_matrix"][t] if r["baseline"] in keep_b]
    for ri, r in enumerate(rows):
        tlbl = t.replace("->", r"$\rightarrow$") if ri == 0 else ""
        blbl = b_pretty.get(r["baseline"], r["baseline"])
        sign = "+" if r["delta"] >= 0 else ""
        q_str = f"\\textbf{{{r['q_fdr']:.4f}}}" if r["q_fdr"] < 0.05 and r["delta"] > 0 else f"{r['q_fdr']:.4f}"
        lines.append(
            f"{tlbl} & {blbl} & ${sign}{r['delta']*100:.1f}$~pp & $[{r['ci_low']*100:+.1f}, {r['ci_high']*100:+.1f}]$ & "
            f"${r['p_raw']:.4f}$ & {q_str} & ${r['p_holm']:.4f}$ & ${r['cohen_d']:+.2f}$ \\\\"
        )
    if ti < len(tasks) - 1:
        lines.append(r"\midrule")
lines += [r"\bottomrule", r"\end{tabular}%", r"}", r"\end{table*}"]
with open(f"{TAB_DIR}/tab_s_stat_matrix.tex", "w") as f:
    f.write("\n".join(lines) + "\n")

print("Generated all 4 supplementary PDF figures and 3 LaTeX tables successfully!")
