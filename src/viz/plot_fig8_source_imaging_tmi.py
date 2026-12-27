"""
Generate Figure 8 (fig8_source_imaging_tmi.{pdf,png}) and Table IV (tab_source_imaging.tex)
strictly from results/summary/source_imaging_tmi.json (N=100 fsaverage5 cortical sources x 3 SNRs x 2 montages).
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
    "legend.fontsize": 5.4,
    "axes.linewidth": 0.65,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def style_ax(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(direction="out", length=2.6, width=0.6)


def make_table4(d):
    os.makedirs("paper_ieee_tmi/tables", exist_ok=True)
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Zero-shot cortical dipole source imaging benchmark on the canonical \texttt{fsaverage5} pial surface ($N=100$ focal oscillatory cortical sources per condition; no retraining on simulated sources). DLE: dipole localization error (mm, $\downarrow$); Time-PCC: source waveform correlation ($\uparrow$); ROC-AUC: active-cortex spatial detection ($\uparrow$). Best per condition in \textbf{bold}. $p$-values compare \textsc{GeoMode-FM} vs.~\textsc{Static-GBF} (two-sided paired Wilcoxon test).}",
        r"\label{tab:source_imaging}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{llccccccccc}",
        r"\toprule",
        r" & & \multicolumn{3}{c}{DLE (mm) $\downarrow$} & \multicolumn{3}{c}{Source Time-PCC $\uparrow$} & \multicolumn{3}{c}{Spatial ROC-AUC $\uparrow$} \\",
        r"\cmidrule(lr){3-5} \cmidrule(lr){6-8} \cmidrule(lr){9-11}",
        r"Montage & SNR & sLORETA & Static-GBF & \textbf{GeoMode-FM} & sLORETA & Static-GBF & \textbf{GeoMode-FM} & sLORETA & Static-GBF & \textbf{GeoMode-FM} \\",
        r"\midrule",
    ]
    for m_key, m_lbl in [("19ch", "19-ch (10--20)"), ("32ch", "32-ch")]:
        for s_key, s_lbl in [("snr_5db", "5 dB"), ("snr_10db", "10 dB"), ("snr_15db", "15 dB")]:
            e = d[m_key][s_key]
            # Bold best per metric group
            dles = [e["sloreta"]["dle_mm"]["mean"], e["static_gbf"]["dle_mm"]["mean"], e["geomode_fm"]["dle_mm"]["mean"]]
            pccs = [e["sloreta"]["time_pcc"]["mean"], e["static_gbf"]["time_pcc"]["mean"], e["geomode_fm"]["time_pcc"]["mean"]]
            aucs = [e["sloreta"]["roc_auc"]["mean"], e["static_gbf"]["roc_auc"]["mean"], e["geomode_fm"]["roc_auc"]["mean"]]

            def _fmt(val, is_best, fmt_s):
                s = fmt_s.format(val)
                return f"\\textbf{{{s}}}" if is_best else s

            b_dle = int(np.argmin(dles))
            b_pcc = int(np.argmax(pccs))
            b_auc = int(np.argmax(aucs))

            row_vals = [
                _fmt(dles[0], b_dle == 0, "{:.2f}"), _fmt(dles[1], b_dle == 1, "{:.2f}"), _fmt(dles[2], b_dle == 2, "{:.2f}"),
                _fmt(pccs[0], b_pcc == 0, "{:.3f}"), _fmt(pccs[1], b_pcc == 1, "{:.3f}"), _fmt(pccs[2], b_pcc == 2, "{:.3f}"),
                _fmt(aucs[0], b_auc == 0, "{:.3f}"), _fmt(aucs[1], b_auc == 1, "{:.3f}"), _fmt(aucs[2], b_auc == 2, "{:.3f}"),
            ]
            lines.append(f"{m_lbl} & {s_lbl} & " + " & ".join(row_vals) + r" \\")
        if m_key == "19ch":
            lines.append(r"\midrule")
    lines += [
        r"\bottomrule",
        r"\end{tabular}%",
        r"}",
        r"\end{table*}",
    ]
    open("paper_ieee_tmi/tables/tab_source_imaging.tex", "w").write("\n".join(lines) + "\n")
    print("Saved paper_ieee_tmi/tables/tab_source_imaging.tex")


def plot_fig8(d):
    os.makedirs("paper_ieee_tmi/figures", exist_ok=True)
    os.makedirs("results/figures", exist_ok=True)

    snrs = [5, 10, 15]
    skeys = ["snr_5db", "snr_10db", "snr_15db"]

    fig, axes = plt.subplots(1, 3, figsize=(183 * MM, 55 * MM), dpi=300)
    fig.subplots_adjust(left=0.07, right=0.985, top=0.84, bottom=0.20, wspace=0.36)

    styles = [
        ("geomode_fm", "GeoMode-FM (ours, 19ch)", "#E64B35", "o", "-"),
        ("static_gbf", "Static-GBF (19ch)",       "#8491B4", "s", "--"),
        ("sloreta",    "sLORETA (19ch)",          "#00A087", "^", ":"),
        ("geomode_fm", "GeoMode-FM (ours, 32ch)", "#B91C1C", "D", "-"),
        ("static_gbf", "Static-GBF (32ch)",       "#3C5488", "v", "--"),
    ]

    # Panel a: Source Temporal Waveform Recovery (Time-PCC)
    ax = axes[0]
    for m_k, lbl, col, mk, ls in styles:
        mont = "19ch" if "19ch" in lbl else "32ch"
        ys = [d[mont][sk][m_k]["time_pcc"]["mean"] for sk in skeys]
        ax.plot(snrs, ys, marker=mk, ms=4.2, lw=1.35, color=col, ls=ls, label=lbl)
    ax.set_xticks(snrs); ax.set_xticklabels(["5 dB", "10 dB", "15 dB"])
    ax.set_xlabel("Input scalp SNR")
    ax.set_ylabel("Source Time-PCC $\\uparrow$")
    ax.set_title("Temporal waveform recovery", fontweight="bold")
    ax.set_ylim(0.54, 0.98)
    ax.legend(frameon=False, loc="lower right", fontsize=4.8)
    style_ax(ax)
    ax.text(-0.20, 1.12, "a", transform=ax.transAxes, fontsize=8.5, fontweight="bold", va="top")

    # Panel b: Active-Cortex Spatial ROC-AUC
    ax = axes[1]
    for m_k, lbl, col, mk, ls in styles:
        mont = "19ch" if "19ch" in lbl else "32ch"
        ys = [d[mont][sk][m_k]["roc_auc"]["mean"] for sk in skeys]
        ax.plot(snrs, ys, marker=mk, ms=4.2, lw=1.35, color=col, ls=ls, label=lbl)
    ax.set_xticks(snrs); ax.set_xticklabels(["5 dB", "10 dB", "15 dB"])
    ax.set_xlabel("Input scalp SNR")
    ax.set_ylabel("Spatial ROC-AUC $\\uparrow$")
    ax.set_title("Active-cortex spatial detection", fontweight="bold")
    ax.set_ylim(0.65, 0.95)
    style_ax(ax)
    ax.text(-0.20, 1.12, "b", transform=ax.transAxes, fontsize=8.5, fontweight="bold", va="top")

    # Panel c: High-SNR Dipole Localization Error (15 dB, 19ch & 32ch bar comparison)
    ax = axes[2]
    xs = np.array([0, 1])
    w = 0.25
    v_slo = [d["19ch"]["snr_15db"]["sloreta"]["dle_mm"]["mean"], d["32ch"]["snr_15db"]["sloreta"]["dle_mm"]["mean"]]
    v_gbf = [d["19ch"]["snr_15db"]["static_gbf"]["dle_mm"]["mean"], d["32ch"]["snr_15db"]["static_gbf"]["dle_mm"]["mean"]]
    v_geo = [d["19ch"]["snr_15db"]["geomode_fm"]["dle_mm"]["mean"], d["32ch"]["snr_15db"]["geomode_fm"]["dle_mm"]["mean"]]
    b1 = ax.bar(xs - w, v_slo, width=w, color="#00A087", edgecolor="black", lw=0.4, label="sLORETA")
    b2 = ax.bar(xs,     v_gbf, width=w, color="#8491B4", edgecolor="black", lw=0.4, label="Static-GBF")
    b3 = ax.bar(xs + w, v_geo, width=w, color="#E64B35", edgecolor="black", lw=0.4, label="GeoMode-FM")
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.5, f"{h:.1f}", ha="center", va="bottom", fontsize=5.1)
    ax.set_xticks(xs); ax.set_xticklabels(["19-ch (15 dB)", "32-ch (15 dB)"])
    ax.set_ylabel("Dipole Loc. Error (mm) $\\downarrow$")
    ax.set_title("Localization error (15 dB)", fontweight="bold")
    ax.set_ylim(0, 34)
    ax.legend(frameon=False, loc="upper right", fontsize=5.1)
    style_ax(ax)
    ax.text(-0.20, 1.12, "c", transform=ax.transAxes, fontsize=8.5, fontweight="bold", va="top")

    for d_out in ("paper_ieee_tmi/figures", "results/figures"):
        fig.savefig(os.path.join(d_out, "fig8_source_imaging_tmi.pdf"), dpi=300)
        fig.savefig(os.path.join(d_out, "fig8_source_imaging_tmi.png"), dpi=300)
    plt.close(fig)
    print("Saved fig8_source_imaging_tmi.{pdf,png}")


def main():
    d = json.load(open("results/summary/source_imaging_tmi.json"))
    make_table4(d)
    plot_fig8(d)


if __name__ == "__main__":
    main()
