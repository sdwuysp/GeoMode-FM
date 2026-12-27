"""
Figure 7: Real fsaverage5 Cortical Attribution Maps & Mode-Truncation Scaling Law (S=64 vs S=128).
100% data-driven from results/summary/attributions/*_m64_attr.npy, main_stats.json, and mechanistic_eval*.json.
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
    "font.size": 6.6,
    "axes.titlesize": 7.2,
    "axes.labelsize": 6.6,
    "xtick.labelsize": 6.0,
    "ytick.labelsize": 6.0,
    "legend.fontsize": 5.8,
    "axes.linewidth": 0.65,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def style_ax(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(direction="out", length=2.6, width=0.6)


def main():
    os.makedirs("results/figures", exist_ok=True)
    os.makedirs("paper/figures", exist_ok=True)

    d = np.load("data/physics/fsaverage_eigenmodes.npz")
    Psi64 = d["Psi"][:, :64]
    rr_mni = d["rr_mni"] * 1000.0

    stats = json.load(open("results/summary/main_stats.json"))["summary"]
    mech64 = json.load(open("results/summary/mechanistic_eval.json"))
    mech128 = json.load(open("results/summary/mechanistic_eval_m128.json"))

    fig = plt.figure(figsize=(183 * MM, 112 * MM), dpi=300)
    gs = fig.add_gridspec(
        2, 6, left=0.075, right=0.905, top=0.90, bottom=0.11,
        wspace=0.65, hspace=0.40, height_ratios=[1.15, 1.0]
    )

    # --- Top Row (Panels a, b, c): Real fsaverage5 Cortical Attribution Maps ---
    order = np.argsort(rr_mni[:, 2])
    x_d, y_d = rr_mni[order, 0], rr_mni[order, 1]

    tasks = [
        ("ad65", "a", "Alzheimer's disease\n(AD65, 19-ch)"),
        ("pd60", "b", "Parkinson's disease\n(PD60, 60-ch)"),
        ("physionet_mi", "c", "Motor imagery\n(PhysioNet-MI, 64-ch)"),
    ]
    last_sc = None
    for idx, (ds, label, title) in enumerate(tasks):
        ax = fig.add_subplot(gs[0, idx * 2 : idx * 2 + 2])
        g = np.load(f"results/summary/attributions/{ds}_m64_attr.npy")
        a_v = np.sqrt(np.sum((Psi64 * g[None, :]) ** 2, axis=1))
        lo, hi = np.percentile(a_v, 5), np.percentile(a_v, 99)
        a_norm = np.clip((a_v - lo) / (hi - lo + 1e-12), 0.0, 1.0)
        v_ord = a_norm[order]

        last_sc = ax.scatter(
            x_d, y_d, c=v_ord, cmap="inferno", vmin=0.0, vmax=1.0,
            s=2.4, linewidths=0, rasterized=True
        )
        ax.set_aspect("equal")
        ax.axis("off")
        ax.set_title(title, fontsize=6.8, fontweight="bold", pad=5)
        ax.text(-0.24, 1.15, label, transform=ax.transAxes, fontsize=8.8, fontweight="bold", va="top")
        if idx == 0:
            ax.text(0.5, -0.06, "Posterior (dorsal view)", transform=ax.transAxes, ha="center", va="top", fontsize=5.4, color="#555555")
            ax.text(-0.06, 0.5, "L", transform=ax.transAxes, ha="right", va="center", fontsize=5.8, fontweight="bold", color="#555555")
            ax.text(1.06, 0.5, "R", transform=ax.transAxes, ha="left", va="center", fontsize=5.8, fontweight="bold", color="#555555")

    # Shared compact colorbar with generous right margin
    cbar_ax = fig.add_axes([0.920, 0.57, 0.013, 0.28])
    cb = fig.colorbar(last_sc, cax=cbar_ax)
    cb.set_label("Norm. cortical\nsensitivity", fontsize=5.8, labelpad=3)
    cb.ax.tick_params(labelsize=5.4, length=2)

    # --- Panel d: Leadfield Spatial-Nyquist Mode-Truncation Scaling Law (S=64 vs S=128) ---
    ax_d = fig.add_subplot(gs[1, 0:3])
    labels_d, v64_d, v128_d = [], [], []

    pcc64 = mech64["super_resolution"]["19ch_to_64ch"]["metrics"]["pcc"]["geomode_mean"]
    pcc128 = mech128["super_resolution"]["19ch_to_64ch"]["metrics"]["pcc"]["geomode_mean"]
    labels_d.append("SR 19→64\n(PCC)")
    v64_d.append(pcc64)
    v128_d.append(pcc128)

    mi_in = stats["physionet_mi"]["in_montage"]
    mi_cm = stats["physionet_mi"]["cross_montage_19ch"]
    m128_mi_key = "geomode_v3_m128_static_w" if "geomode_v3_m128_static_w" in mi_in else "geomode_v3_static_w"
    labels_d.append("MI 64ch\n(AUROC)")
    v64_d.append(mi_in["geomode_v2_full"]["auroc"]["mean"])
    v128_d.append(mi_in[m128_mi_key]["auroc"]["mean"])

    labels_d.append("MI 19ch\n(AUROC)")
    v64_d.append(mi_cm["geomode_v2_full"]["auroc"]["mean"])
    v128_d.append(mi_cm[m128_mi_key]["auroc"]["mean"])

    for ds_key, nice in [("ad65", "AD65\n(AUROC)"), ("ad_ftd_cn", "AD/FTD\n(AUROC)")]:
        sc = stats[ds_key]["in_montage"]
        if "geomode_v3_m128_static_w" in sc:
            labels_d.append(nice)
            v64_d.append(sc["geomode_v2_full"]["auroc"]["mean"])
            v128_d.append(sc["geomode_v3_m128_static_w"]["auroc"]["mean"])

    xs = np.arange(len(labels_d))
    w = 0.35
    b1 = ax_d.bar(xs - w / 2, v64_d, width=w, color="#E64B35", edgecolor="none", label="$S=64, \\beta=0.10$ (optimal)")
    b2 = ax_d.bar(xs + w / 2, v128_d, width=w, color="#3C5488", edgecolor="none", alpha=0.88, label="$S=128, \\beta=0.03$ (over-resolved)")
    for bars, dx in ((b1, -0.02), (b2, 0.02)):
        for bar in bars:
            h = bar.get_height()
            ax_d.text(bar.get_x() + bar.get_width() / 2 + dx, h + 0.007, f"{h:.3f}", ha="center", va="bottom", fontsize=4.9)
    ax_d.set_xticks(xs)
    ax_d.set_xticklabels(labels_d, fontsize=5.6)
    ax_d.set_ylim(0.55, 0.99)
    ax_d.set_ylabel("Score (PCC / AUROC)")
    ax_d.set_title("Mode-truncation scaling ($S=64$ vs. $128$)", fontweight="bold", pad=5)
    ax_d.legend(frameon=False, loc="upper left", fontsize=5.3)
    style_ax(ax_d)
    ax_d.text(-0.18, 1.12, "d", transform=ax_d.transAxes, fontsize=8.8, fontweight="bold", va="top")

    # --- Panel e: Static Scalar Decoupling vs Uncertainty-Aware Per-Sample Gating ---
    ax_e = fig.add_subplot(gs[1, 3:6])
    gate_tasks = [
        ("ad65", "in_montage", "AD65\n(19ch)"),
        ("ad_ftd_cn", "in_montage", "AD/FTD\n(3-cls)"),
        ("physionet_mi", "in_montage", "MI\n(64ch)"),
        ("physionet_mi", "cross_montage_19ch", "MI\n(19ch)"),
        ("pd60", "in_montage", "PD60\n(60ch)"),
    ]
    g_labels, v_stat, v_gate = [], [], []
    for ds_k, scope_k, lbl in gate_tasks:
        sc = stats[ds_k][scope_k]
        if "geomode_v3_m64_static_w" in sc and "geomode_v3_m64_uncert_gate" in sc:
            g_labels.append(lbl)
            v_stat.append(sc["geomode_v3_m64_static_w"]["auroc"]["mean"])
            v_gate.append(sc["geomode_v3_m64_uncert_gate"]["auroc"]["mean"])

    xg = np.arange(len(g_labels))
    w2 = 0.36
    b3 = ax_e.bar(xg - w2 / 2, v_stat, width=w2, color="#00A087", edgecolor="none", label="Static scalar $w$ ($\\gamma=0$)")
    b4 = ax_e.bar(xg + w2 / 2, v_gate, width=w2, color="#F39B7F", edgecolor="none", label="Uncertainty gate $\\alpha(x)$")
    for bars, dx in ((b3, -0.03), (b4, 0.03)):
        for bar in bars:
            h = bar.get_height()
            ax_e.text(bar.get_x() + bar.get_width() / 2 + dx, h + 0.007, f"{h:.2f}", ha="center", va="bottom", fontsize=5.1)
    ax_e.set_xticks(xg)
    ax_e.set_xticklabels(g_labels, fontsize=5.6)
    ax_e.set_ylim(0.55, 0.96)
    ax_e.set_ylabel("AUROC ($S=64$)")
    ax_e.set_title("Decoupled fusion: static $w$ vs. entropy gating", fontweight="bold", pad=5)
    ax_e.legend(frameon=False, loc="upper right", fontsize=5.5)
    style_ax(ax_e)
    ax_e.text(-0.14, 1.12, "e", transform=ax_e.transAxes, fontsize=8.8, fontweight="bold", va="top")

    for d_out in ("results/figures", "paper/figures"):
        fig.savefig(os.path.join(d_out, "fig7_cortical_attributions_scaling.pdf"), dpi=300)
        fig.savefig(os.path.join(d_out, "fig7_cortical_attributions_scaling.png"), dpi=300)
    plt.close(fig)
    print("Saved polished fig7_cortical_attributions_scaling.{pdf,png}")


if __name__ == "__main__":
    main()