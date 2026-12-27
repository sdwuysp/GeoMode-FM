"""
Figure 1 (Technical Master Edition):
CVPR / Nature Machine Intelligence 2-tier vector technical architecture diagram
with real embedded EEG waveforms, fsaverage5 cortical eigenmodes, attribution maps,
and exact mathematical operators.
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Polygon, FancyArrowPatch

MM = 1.0 / 25.4
plt.rcParams.update({
    "font.family": "STIXGeneral",
    "mathtext.fontset": "stix",
    "font.size": 7.0,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

# Palette matched to high-craft academic vector diagram aesthetic
C_BLUE_BG   = "#EEF5FC"
C_BLUE_BD   = "#4A7EBB"
C_BLUE_BOX  = "#DAE8F7"
C_ROSE_BG   = "#FDF0F0"
C_ROSE_BD   = "#C95B5B"
C_ROSE_BOX  = "#FADCDC"
C_AMB_BG    = "#FFF7E6"
C_AMB_BD    = "#D98A2B"
C_AMB_BOX   = "#FDE8BF"
C_MINT_BG   = "#EDF8F3"
C_MINT_BD   = "#2E8B6E"
C_MINT_BOX  = "#D2EFE3"
C_GRAY_BD   = "#475569"
C_TEXT      = "#1E293B"
C_SUB       = "#475569"


def rbox(ax, x, y, w, h, fc="white", ec=C_GRAY_BD, lw=0.85, ls="-", r=0.012, z=3, alpha=1.0):
    p = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.002,rounding_size={r}",
        facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=z, alpha=alpha
    )
    ax.add_patch(p)
    return p


def stacked_box(ax, x, y, w, h, fc, ec, title, subtitle="", n=3, dx=0.0045, dy=-0.006, z=4):
    for i in range(n - 1, -1, -1):
        rbox(ax, x + i * dx, y + i * dy, w, h, fc=fc, ec=ec, lw=0.85, r=0.010, z=z + (n - 1 - i) * 0.1)
    ax.text(x + w / 2, y + h * (0.64 if subtitle else 0.50), title,
            ha="center", va="center", fontsize=6.6, fontweight="bold", color=C_TEXT, zorder=z + 2)
    if subtitle:
        ax.text(x + w / 2, y + h * 0.25, subtitle,
                ha="center", va="center", fontsize=5.5, color=C_SUB, zorder=z + 2)


def trap_box(ax, x, y, w, h, left_scale=1.0, right_scale=0.65, fc=C_BLUE_BOX, ec=C_BLUE_BD, label="", z=4):
    dl = h * (1 - left_scale) / 2
    dr = h * (1 - right_scale) / 2
    pts = [(x, y + dl), (x + w, y + dr), (x + w, y + h - dr), (x, y + h - dl)]
    ax.add_patch(Polygon(pts, closed=True, facecolor=fc, edgecolor=ec, linewidth=0.9, zorder=z))
    if label:
        ax.text(x + w / 2, y + h / 2, label, ha="center", va="center",
                fontsize=6.2, fontweight="bold", color=C_TEXT, zorder=z + 1)


def op_circle(ax, cx, cy, sym, rad=0.012, fc="white", ec=C_TEXT, fs=7.5, z=6):
    ax.add_patch(FancyBboxPatch((cx - rad * 0.72, cy - rad), rad * 1.44, rad * 2.0,
                                boxstyle=f"round,pad=0.0,rounding_size={rad}",
                                facecolor=fc, edgecolor=ec, linewidth=0.85, zorder=z))
    ax.text(cx, cy - 0.0005, sym, ha="center", va="center", fontsize=fs, fontweight="bold", color=ec, zorder=z + 1)


def arrow(ax, x1, y1, x2, y2, col=C_TEXT, lw=0.9, ls="-", rad=0.0, z=5, head=5.5):
    p = FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle=f"-|>,head_length={head*0.55},head_width={head*0.35}",
        color=col, linewidth=lw, linestyle=ls,
        connectionstyle=f"arc3,rad={rad}", zorder=z
    )
    ax.add_patch(p)


def draw_eeg_thumb(fig, rect, eeg_seg, title="", border_col=C_GRAY_BD):
    ax = fig.add_axes(rect)
    ax.set_facecolor("#F8FAFC")
    t = np.linspace(0, 1, eeg_seg.shape[1])
    cols = ["#3B82F6", "#1D4ED8", "#0F766E", "#DC2626", "#7C3AED"]
    for i in range(min(5, eeg_seg.shape[0])):
        s = eeg_seg[i]
        s = (s - s.mean()) / (s.std() + 1e-6)
        ax.plot(t, s * 0.22 + (4 - i) * 0.8, color=cols[i % len(cols)], lw=0.55)
    ax.set_xlim(0, 1)
    ax.set_ylim(-0.6, 3.8)
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_edgecolor(border_col); sp.set_linewidth(0.75)
    if title:
        ax.set_xlabel(title, fontsize=6.0, labelpad=1.5, color=C_TEXT)
    return ax


def draw_brain_thumb(fig, rect, rr_mni, vals, cmap="RdBu_r", sym=True, title="", border_col=C_GRAY_BD):
    ax = fig.add_axes(rect)
    ax.set_facecolor("white")
    order = np.argsort(rr_mni[:, 2])[::2]
    x, y, v = rr_mni[order, 0], rr_mni[order, 1], vals[order]
    if sym:
        vm = np.percentile(np.abs(v), 98) + 1e-8
        ax.scatter(x, y, c=v, cmap=cmap, vmin=-vm, vmax=vm, s=0.55, linewidths=0, rasterized=True)
    else:
        lo, hi = np.percentile(v, 5), np.percentile(v, 99)
        vn = np.clip((v - lo) / (hi - lo + 1e-12), 0, 1)
        ax.scatter(x, y, c=vn, cmap=cmap, vmin=0, vmax=1, s=0.6, linewidths=0, rasterized=True)
    ax.set_aspect("equal")
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_edgecolor(border_col); sp.set_linewidth(0.65)
    if title:
        ax.set_xlabel(title, fontsize=5.6, labelpad=1.0, color=C_TEXT)
    return ax


def main():
    os.makedirs("paper/figures", exist_ok=True)
    os.makedirs("results/figures", exist_ok=True)

    eig = np.load("data/physics/fsaverage_eigenmodes.npz")
    Psi64 = eig["Psi"][:, :64]
    evals64 = eig["evals"][:64]
    rr_mni = eig["rr_mni"] * 1000.0
    sr = np.load("data/processed/physionet_sr_eval.npz")
    eeg_sample = sr["X"][0, :5, :200]
    attr_mi = np.load("results/summary/attributions/physionet_mi_m64_attr.npy")
    attr_cortex = np.sqrt(np.sum((Psi64 * attr_mi[None, :]) ** 2, axis=1))

    fig = plt.figure(figsize=(190 * MM, 118 * MM), dpi=300)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # =========================================================================
    # TOP TIER: END-TO-END ARCHITECTURE OVERVIEW (y: 0.54 -> 0.96)
    # =========================================================================
    ax.plot([0.234, 0.234, 0.855, 0.855], [0.860, 0.945, 0.945, 0.785],
            color=C_GRAY_BD, lw=0.9, ls="--", zorder=2)
    arrow(ax, 0.855, 0.795, 0.855, 0.778, col=C_GRAY_BD, lw=0.9, ls="-")
    ax.text(0.545, 0.956,
            r"Direct Montage-Agnostic Residual Skip: $\mathbf{r}_{\perp}(t) = (\mathbf{I} - \mathbf{L}_{\mathcal{M}}\mathbf{W}_{\mathcal{M}})\mathbf{Y}_{\mathcal{M}}$ & 20-Parcel $\mathbf{P}_{20}(\mathcal{M})$",
            ha="center", va="bottom", fontsize=6.4, fontweight="bold", color=C_TEXT)

    # 1. Input EEG thumbnail
    draw_eeg_thumb(fig, [0.014, 0.72, 0.072, 0.115], eeg_sample, title="", border_col=C_GRAY_BD)
    ax.text(0.050, 0.703, "Arbitrary EEG\n" + r"$\mathbf{Y}_{\mathcal{M}}$ (19–128 ch)",
            ha="center", va="top", fontsize=6.2, fontweight="bold", color=C_TEXT)

    # 2. Physics Front-End box
    rbox(ax, 0.106, 0.715, 0.088, 0.125, fc=C_BLUE_BG, ec=C_BLUE_BD, lw=0.95, r=0.010)
    ax.text(0.150, 0.805, "Physics Front-End", ha="center", va="center", fontsize=6.4, fontweight="bold", color=C_TEXT)
    ax.text(0.150, 0.768, "4-Shell Maxwell\n+ fsaverage5 LB", ha="center", va="center", fontsize=5.6, color=C_SUB)
    ax.text(0.150, 0.731, r"$\mathbf{L}_{\mathcal{M}} = \mathbf{K}(\mathcal{M})\mathbf{\Psi}$",
            ha="center", va="center", fontsize=5.8, color=C_BLUE_BD, fontweight="bold")
    arrow(ax, 0.088, 0.778, 0.104, 0.778, col=C_TEXT)

    # 3. Real physical map thumbnails
    draw_brain_thumb(fig, [0.212, 0.790, 0.044, 0.068], rr_mni, Psi64[:, 2], cmap="RdBu_r", sym=True, border_col=C_BLUE_BD)
    ax.text(0.234, 0.778, r"$\hat{\boldsymbol{\theta}}$ ($S\!=\!64$)", ha="center", va="top", fontsize=5.8, fontweight="bold", color=C_TEXT)

    draw_brain_thumb(fig, [0.207, 0.675, 0.025, 0.044], rr_mni, Psi64[:, 5], cmap="RdBu_r", sym=True, border_col=C_GRAY_BD)
    draw_brain_thumb(fig, [0.236, 0.675, 0.025, 0.044], rr_mni, Psi64[:, 11], cmap="RdBu_r", sym=True, border_col=C_GRAY_BD)
    draw_brain_thumb(fig, [0.207, 0.610, 0.025, 0.044], rr_mni, np.abs(Psi64[:, 23]), cmap="inferno", sym=False, border_col=C_MINT_BD)
    ax_p20 = fig.add_axes([0.236, 0.610, 0.025, 0.044])
    rng = np.random.default_rng(42)
    mat = np.abs(np.outer(np.linspace(0.3, 1.0, 10), np.sin(np.linspace(0.2, 3.0, 10))))
    ax_p20.imshow(mat, cmap="viridis", aspect="auto")
    ax_p20.set_xticks([]); ax_p20.set_yticks([])
    for sp in ax_p20.spines.values():
        sp.set_edgecolor(C_MINT_BD); sp.set_linewidth(0.65)
    ax.text(0.219, 0.664, r"$\psi_6$", ha="center", va="center", fontsize=5.2, color=C_TEXT)
    ax.text(0.248, 0.664, r"$\psi_{12}$", ha="center", va="center", fontsize=5.2, color=C_TEXT)
    ax.text(0.219, 0.598, r"$\mathbf{r}_{\perp}$", ha="center", va="center", fontsize=5.4, color=C_MINT_BD, fontweight="bold")
    ax.text(0.248, 0.598, r"$\mathbf{P}_{20}$", ha="center", va="center", fontsize=5.4, color=C_MINT_BD, fontweight="bold")

    arrow(ax, 0.196, 0.805, 0.210, 0.822, col=C_BLUE_BD)
    arrow(ax, 0.196, 0.745, 0.205, 0.680, col=C_MINT_BD)

    # 4. Stage 1 Container: VM-SSL
    rbox(ax, 0.295, 0.748, 0.485, 0.175, fc=C_BLUE_BG, ec=C_BLUE_BD, lw=0.95, ls="--", r=0.014, z=1)
    ax.text(0.538, 0.908, r"Stage 1: Virtual-Montage Forward-Projection Pretraining (VM-SSL, $N\!=\!69$ Unlabeled)",
            ha="center", va="center", fontsize=6.6, fontweight="bold", color="#1E40AF")

    trap_box(ax, 0.306, 0.785, 0.046, 0.095, left_scale=1.0, right_scale=0.68,
             fc=C_BLUE_BOX, ec=C_BLUE_BD, label="Patch\nEnc.", z=4)
    arrow(ax, 0.258, 0.824, 0.304, 0.832, col=C_BLUE_BD)

    stacked_box(ax, 0.375, 0.785, 0.155, 0.098, fc=C_BLUE_BOX, ec=C_BLUE_BD,
                title="Factorized Eigenmode\nTransformer (×6)",
                subtitle=r"$O(P^2S + PS^2)$, $40\%$ Mask", n=3, z=4)
    arrow(ax, 0.354, 0.832, 0.373, 0.832, col=C_BLUE_BD)

    rbox(ax, 0.560, 0.768, 0.208, 0.122, fc=C_AMB_BG, ec=C_AMB_BD, lw=0.9, r=0.010, z=4)
    ax.text(0.664, 0.874, "Maxwell Forward-Projection Loss", ha="center", va="center",
            fontsize=6.0, fontweight="bold", color="#92400E", zorder=5)
    rbox(ax, 0.570, 0.780, 0.088, 0.075, fc=C_AMB_BOX, ec=C_AMB_BD, lw=0.75, r=0.008, z=5)
    ax.text(0.614, 0.830, r"$\tilde{\boldsymbol{\theta}} = \hat{\boldsymbol{\theta}} + \Delta\boldsymbol{\theta}_\phi$",
            ha="center", va="center", fontsize=5.8, fontweight="bold", color=C_TEXT, zorder=6)
    ax.text(0.614, 0.798, "Zero-Init Refine", ha="center", va="center", fontsize=5.2, color=C_SUB, zorder=6)

    rbox(ax, 0.672, 0.780, 0.086, 0.075, fc="white", ec=C_AMB_BD, lw=0.75, r=0.008, z=5)
    ax.text(0.715, 0.832, r"$\mathbf{L}_{\mathcal{M}_2}\tilde{\boldsymbol{\theta}} \approx \mathbf{Y}_{\mathcal{M}_2}$",
            ha="center", va="center", fontsize=5.8, fontweight="bold", color="#92400E", zorder=6)
    ax.text(0.715, 0.798, r"$\mathcal{L}_{\mathrm{SL1}} + 0.5\,\mathcal{L}_{\mathrm{spec}}$",
            ha="center", va="center", fontsize=5.3, color=C_SUB, zorder=6)
    arrow(ax, 0.538, 0.832, 0.558, 0.832, col=C_AMB_BD)
    arrow(ax, 0.659, 0.818, 0.671, 0.818, col=C_AMB_BD)

    # 5. Stage 2 Container: Decoupled Dual-View Adaptation
    rbox(ax, 0.295, 0.542, 0.485, 0.175, fc=C_ROSE_BG, ec=C_ROSE_BD, lw=0.95, ls="--", r=0.014, z=1)
    ax.text(0.538, 0.701, "Stage 2: Decoupled Dual-View Adaptation (GeoMode-FM v2, Zero Gradient Entanglement)",
            ha="center", va="center", fontsize=6.6, fontweight="bold", color="#991B1B")

    arrow(ax, 0.452, 0.778, 0.452, 0.672, col=C_BLUE_BD, lw=1.05)
    ax.text(0.459, 0.733, "Pretrained Weights", ha="left", va="center", fontsize=5.1,
            color=C_BLUE_BD, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.12", facecolor="white", edgecolor="none", alpha=0.9), zorder=6)

    stacked_box(ax, 0.345, 0.568, 0.205, 0.100, fc=C_ROSE_BOX, ec=C_ROSE_BD,
                title="View 1: Cortical Mode Expert",
                subtitle=r"Hemisphere Pool ($\mathbf{z}_L, \mathbf{z}_R, \mathbf{z}_L\!-\!\mathbf{z}_R$)", n=3, z=4)

    rbox(ax, 0.568, 0.578, 0.042, 0.080, fc="#FEF2F2", ec="#DC2626", lw=1.0, ls=":", r=0.008, z=5)
    ax.text(0.589, 0.633, r"$\oslash$", ha="center", va="center", fontsize=10.0, fontweight="bold", color="#DC2626", zorder=6)
    ax.text(0.589, 0.597, "Stop\nGrad", ha="center", va="center", fontsize=5.2, fontweight="bold", color="#DC2626", zorder=6)

    rbox(ax, 0.622, 0.568, 0.146, 0.100, fc=C_MINT_BOX, ec=C_MINT_BD, lw=0.9, r=0.010, z=4)
    ax.text(0.695, 0.635, "View 2: Residual Expert", ha="center", va="center", fontsize=6.2, fontweight="bold", color=C_TEXT, zorder=5)
    ax.text(0.695, 0.594, "20-Parcel 540-D\nL2-LR + RBF-SVM", ha="center", va="center", fontsize=5.5, color=C_SUB, zorder=5)

    arrow(ax, 0.264, 0.632, 0.343, 0.618, col=C_ROSE_BD, ls="--")

    # 6. Right Output: Decoupled Fusion Box + Real Cortical Attribution Output
    rbox(ax, 0.812, 0.638, 0.086, 0.135, fc=C_MINT_BG, ec=C_MINT_BD, lw=0.95, r=0.010, z=4)
    ax.text(0.855, 0.744, "Decoupled\nLogit Fusion", ha="center", va="center", fontsize=6.4, fontweight="bold", color=C_TEXT, zorder=5)
    ax.text(0.855, 0.690, r"$w\,\tilde{\mathbf{z}}_{\mathrm{mode}}$" + "\n" + r"$+(1\!-\!w)\tilde{\mathbf{z}}_{\mathrm{res}}$",
            ha="center", va="center", fontsize=5.8, color="#065F46", fontweight="bold", zorder=5)
    ax.text(0.855, 0.652, "Inner-Val Calib.", ha="center", va="center", fontsize=5.2, color=C_SUB, zorder=5)

    arrow(ax, 0.782, 0.655, 0.810, 0.695, col=C_ROSE_BD)
    arrow(ax, 0.770, 0.618, 0.810, 0.675, col=C_MINT_BD)

    draw_brain_thumb(fig, [0.918, 0.662, 0.068, 0.105], rr_mni, attr_cortex, cmap="inferno", sym=False, border_col=C_GRAY_BD)
    arrow(ax, 0.900, 0.708, 0.916, 0.712, col=C_TEXT)
    ax.text(0.952, 0.648, "Decoded Output\n& Cortical Map " + r"$a_v$",
            ha="center", va="top", fontsize=6.0, fontweight="bold", color=C_TEXT)

    # =========================================================================
    # FAINT ZOOM CALLOUT TRAPEZOIDS
    # =========================================================================
    ax.add_patch(Polygon([(0.34, 0.748), (0.53, 0.748), (0.485, 0.488), (0.015, 0.488)],
                         closed=True, facecolor=C_BLUE_BG, edgecolor="none", alpha=0.35, zorder=0))
    ax.add_patch(Polygon([(0.56, 0.542), (0.86, 0.542), (0.985, 0.488), (0.515, 0.488)],
                         closed=True, facecolor=C_MINT_BG, edgecolor="none", alpha=0.35, zorder=0))

    # =========================================================================
    # BOTTOM-LEFT CALLOUT (a): ORTHOGONAL DECOMPOSITION & VM-SSL MECHANISM
    # =========================================================================
    rbox(ax, 0.015, 0.075, 0.472, 0.412, fc=C_BLUE_BG, ec=C_BLUE_BD, lw=0.95, r=0.014, z=1)
    ax.text(0.251, 0.062, "(a) Physics-Guided Orthogonal Decomposition & Factorized Eigenmode Backbone",
            ha="center", va="top", fontsize=6.9, fontweight="bold", color=C_TEXT)

    rbox(ax, 0.028, 0.285, 0.228, 0.185, fc="white", ec=C_BLUE_BD, lw=0.8, r=0.010, z=3)
    ax.text(0.142, 0.453, "Exact Orthogonal Decomposition", ha="center", va="center",
            fontsize=6.2, fontweight="bold", color="#1E40AF", zorder=4)
    ax.text(0.142, 0.415, r"$\hat{\boldsymbol{\theta}}(t) = (\mathbf{L}_{\mathcal{M}}^{\top}\mathbf{L}_{\mathcal{M}} + \mathbf{\Sigma}^{-1})^{-1}\mathbf{L}_{\mathcal{M}}^{\top}\mathbf{y}(t)$",
            ha="center", va="center", fontsize=5.8, color=C_TEXT, zorder=4)
    ax.text(0.142, 0.372, r"$\mathbf{r}_{\perp}(t) = \mathbf{y}(t) \ominus \mathbf{L}_{\mathcal{M}}\hat{\boldsymbol{\theta}}(t)$",
            ha="center", va="center", fontsize=6.0, fontweight="bold", color=C_MINT_BD, zorder=4)
    ax.text(0.142, 0.330, r"$\mathbf{\Sigma}^{-1}_{kk} = \beta\,[0.1 + 0.9\,\tilde{\lambda}_k^{0.75}]$",
            ha="center", va="center", fontsize=5.7, color=C_SUB, zorder=4)
    ax.text(0.142, 0.299, "Spatial-Nyquist Optimal: $S=64, \\beta=0.10$",
            ha="center", va="center", fontsize=5.4, fontweight="bold", color="#991B1B", zorder=4)

    rbox(ax, 0.268, 0.285, 0.206, 0.185, fc="white", ec=C_BLUE_BD, lw=0.8, r=0.010, z=3)
    ax.text(0.371, 0.453, "fsaverage5 Spectrum & Nyquist Limit", ha="center", va="center",
            fontsize=6.1, fontweight="bold", color="#1E40AF", zorder=4)
    ax_sp = fig.add_axes([0.288, 0.322, 0.168, 0.108])
    ks = np.arange(1, 65)
    lam_n = (evals64 - evals64.min()) / (evals64.max() - evals64.min() + 1e-12)
    prec = 0.1 * (0.1 + 0.9 * (lam_n ** 0.75))
    ax_sp.plot(ks, lam_n, color=C_BLUE_BD, lw=1.1, label=r"$\tilde{\lambda}_k$")
    ax_sp.plot(ks, prec * 8.0, color=C_ROSE_BD, lw=1.1, ls="--", label=r"$\Sigma^{-1}_{kk}$")
    ax_sp.axvline(64, color="#DC2626", lw=0.7, ls=":")
    ax_sp.fill_between(ks, 0, lam_n, color=C_BLUE_BG, alpha=0.5)
    ax_sp.set_xlim(1, 65); ax_sp.set_ylim(0, 1.15)
    ax_sp.set_xticks([1, 32, 64]); ax_sp.set_yticks([])
    ax_sp.tick_params(labelsize=5.0, length=2)
    ax_sp.set_xlabel("Mode index $k$ (rank $\\leq C_{\\mathcal{M}}$)", fontsize=5.2, labelpad=1)
    ax_sp.legend(frameon=False, loc="upper left", fontsize=5.0, handlelength=1.4)
    ax_sp.spines["top"].set_visible(False); ax_sp.spines["right"].set_visible(False)

    rbox(ax, 0.028, 0.090, 0.125, 0.172, fc="white", ec=C_BLUE_BD, lw=0.8, r=0.010, z=3)
    ax.text(0.090, 0.242, "Phase-Preserving\nPatch Encoder", ha="center", va="center",
            fontsize=5.9, fontweight="bold", color=C_TEXT, zorder=4)
    rbox(ax, 0.036, 0.180, 0.109, 0.030, fc=C_BLUE_BOX, ec=C_BLUE_BD, lw=0.6, r=0.005, z=4)
    ax.text(0.090, 0.195, "Linear Time Proj.", ha="center", va="center", fontsize=5.2, color=C_TEXT, zorder=5)
    rbox(ax, 0.036, 0.142, 0.109, 0.030, fc=C_BLUE_BOX, ec=C_BLUE_BD, lw=0.6, r=0.005, z=4)
    ax.text(0.090, 0.157, "Strided Conv1D (k=15)", ha="center", va="center", fontsize=5.2, color=C_TEXT, zorder=5)
    rbox(ax, 0.036, 0.104, 0.109, 0.030, fc=C_AMB_BOX, ec=C_AMB_BD, lw=0.6, r=0.005, z=4)
    ax.text(0.090, 0.119, "log|rFFT| + Fourier PE", ha="center", va="center", fontsize=5.2, color=C_TEXT, zorder=5)

    rbox(ax, 0.172, 0.090, 0.168, 0.172, fc="white", ec=C_BLUE_BD, lw=0.8, r=0.010, z=3)
    ax.text(0.256, 0.244, "Factorized Attention (×6)", ha="center", va="center",
            fontsize=6.0, fontweight="bold", color=C_TEXT, zorder=4)
    ax_att = fig.add_axes([0.181, 0.145, 0.042, 0.068])
    att_m = np.eye(6) * 0.7 + rng.uniform(0.05, 0.35, (6, 6))
    ax_att.imshow(att_m, cmap="Blues", aspect="equal")
    ax_att.set_xticks([]); ax_att.set_yticks([])
    for sp in ax_att.spines.values():
        sp.set_edgecolor(C_BLUE_BD); sp.set_linewidth(0.6)
    ax.text(0.283, 0.196, "Temp-MHSA\n" + r"$O(P^2 S)$", ha="center", va="center", fontsize=5.5, color=C_TEXT, zorder=4)
    ax.text(0.283, 0.142, "Mode-MHSA\n" + r"$O(P S^2)$", ha="center", va="center", fontsize=5.5, color=C_BLUE_BD, fontweight="bold", zorder=4)
    ax.text(0.256, 0.104, r"Constant $O(S)$ vs. $C_{\mathcal{M}}$", ha="center", va="center",
            fontsize=5.3, fontweight="bold", color="#065F46", zorder=4)

    rbox(ax, 0.360, 0.090, 0.114, 0.172, fc=C_AMB_BG, ec=C_AMB_BD, lw=0.85, r=0.010, z=3)
    ax.text(0.417, 0.242, "VM-SSL Forward", ha="center", va="center", fontsize=5.9, fontweight="bold", color="#92400E", zorder=4)
    op_circle(ax, 0.382, 0.195, "+", rad=0.010, fc="white", ec=C_AMB_BD, fs=7.0, z=5)
    ax.text(0.432, 0.195, r"$\hat{\boldsymbol{\theta}} + \Delta\boldsymbol{\theta}_\phi$",
            ha="center", va="center", fontsize=5.7, color=C_TEXT, zorder=4)
    op_circle(ax, 0.382, 0.148, "×", rad=0.010, fc="white", ec=C_AMB_BD, fs=6.8, z=5)
    ax.text(0.432, 0.148, r"$\mathbf{L}_{\mathcal{M}_2}\tilde{\boldsymbol{\theta}}$",
            ha="center", va="center", fontsize=5.7, fontweight="bold", color="#92400E", zorder=4)
    ax.text(0.417, 0.108, "Held-Out $\\mathcal{M}_2$ SR", ha="center", va="center", fontsize=5.3, color=C_SUB, zorder=4)

    arrow(ax, 0.155, 0.176, 0.170, 0.176, col=C_BLUE_BD)
    arrow(ax, 0.342, 0.176, 0.358, 0.176, col=C_AMB_BD)

    # =========================================================================
    # BOTTOM-RIGHT CALLOUT (b): DECOUPLED DUAL-VIEW ADAPTATION & ATTRIBUTION
    # =========================================================================
    rbox(ax, 0.513, 0.075, 0.472, 0.412, fc=C_MINT_BG, ec=C_MINT_BD, lw=0.95, r=0.014, z=1)
    ax.text(0.749, 0.062, "(b) Decoupled Dual-View Adaptation, Gradient Barrier & Cortical Attribution",
            ha="center", va="top", fontsize=6.9, fontweight="bold", color=C_TEXT)

    rbox(ax, 0.526, 0.305, 0.335, 0.165, fc="white", ec=C_ROSE_BD, lw=0.85, r=0.010, z=3)
    ax.text(0.693, 0.453, "View 1: Hemisphere-Lateralized Cortical Expert (Fine-Tuned)",
            ha="center", va="center", fontsize=6.0, fontweight="bold", color="#991B1B", zorder=4)
    rbox(ax, 0.535, 0.320, 0.098, 0.112, fc=C_ROSE_BOX, ec=C_ROSE_BD, lw=0.7, r=0.008, z=4)
    ax.text(0.584, 0.394, "LH / RH\nAttn. Pool", ha="center", va="center", fontsize=5.6, fontweight="bold", color=C_TEXT, zorder=5)
    ax.text(0.584, 0.344, r"$[\mathbf{z}_L,\mathbf{z}_R,\mathbf{z}_L\!-\!\mathbf{z}_R]$",
            ha="center", va="center", fontsize=5.2, color=C_SUB, zorder=5)

    op_circle(ax, 0.652, 0.376, "+", rad=0.010, fc="white", ec=C_ROSE_BD, fs=7.0, z=5)
    rbox(ax, 0.672, 0.320, 0.088, 0.112, fc="#FFF1F2", ec=C_ROSE_BD, lw=0.7, r=0.008, z=4)
    ax.text(0.716, 0.392, "5-Band Skip\n+ Linear Head", ha="center", va="center", fontsize=5.5, fontweight="bold", color=C_TEXT, zorder=5)
    ax.text(0.716, 0.344, r"$\tilde{\mathbf{z}}_{\mathrm{mode}} = \mathbf{z}_1/\sigma_1$",
            ha="center", va="center", fontsize=5.4, color="#991B1B", zorder=5)

    draw_brain_thumb(fig, [0.778, 0.326, 0.072, 0.104], rr_mni, attr_cortex, cmap="inferno", sym=False, border_col=C_ROSE_BD)
    ax.text(0.814, 0.314, r"$a_v = \|\bar{\mathbf{g}}\!\odot\!\boldsymbol{\psi}_v\|_2$",
            ha="center", va="center", fontsize=5.1, color=C_TEXT, zorder=5)
    arrow(ax, 0.635, 0.376, 0.642, 0.376, col=C_ROSE_BD)
    arrow(ax, 0.662, 0.376, 0.671, 0.376, col=C_ROSE_BD)
    arrow(ax, 0.762, 0.376, 0.776, 0.376, col=C_ROSE_BD, ls=":")

    ax.plot([0.526, 0.861], [0.285, 0.285], color="#DC2626", lw=1.1, ls="--", zorder=4)
    rbox(ax, 0.583, 0.270, 0.220, 0.030, fc="#FEF2F2", ec="#DC2626", lw=0.85, r=0.008, z=5)
    ax.text(0.693, 0.285, r"$\oslash$ Stop-Gradient Barrier (Zero Entanglement)",
            ha="center", va="center", fontsize=5.4, fontweight="bold", color="#DC2626", zorder=6)

    rbox(ax, 0.526, 0.090, 0.335, 0.172, fc="white", ec=C_MINT_BD, lw=0.85, r=0.010, z=3)
    ax.text(0.693, 0.245, "View 2: Montage-Agnostic 20-Parcel Residual Expert",
            ha="center", va="center", fontsize=6.0, fontweight="bold", color="#065F46", zorder=4)
    rbox(ax, 0.535, 0.106, 0.098, 0.118, fc=C_MINT_BOX, ec=C_MINT_BD, lw=0.7, r=0.008, z=4)
    ax.text(0.584, 0.185, "Welch 9-Desc.\n" + r"$(\mathbf{r}_{\perp}, \mathbf{Y}_{\mathcal{M}})$",
            ha="center", va="center", fontsize=5.5, fontweight="bold", color=C_TEXT, zorder=5)
    ax.text(0.584, 0.130, r"$\delta,\theta,\alpha,\beta,\gamma$, Hjorth", ha="center", va="center", fontsize=5.0, color=C_SUB, zorder=5)

    rbox(ax, 0.648, 0.106, 0.096, 0.118, fc="#ECFDF5", ec=C_MINT_BD, lw=0.7, r=0.008, z=4)
    ax.text(0.696, 0.185, r"$\mathbf{P}_{20}(\mathcal{M})$ Proj." + "\n+ LH−RH Asym.",
            ha="center", va="center", fontsize=5.5, fontweight="bold", color=C_TEXT, zorder=5)
    ax.text(0.696, 0.130, "Fixed 540-D Space", ha="center", va="center", fontsize=5.1, color="#065F46", zorder=5)

    rbox(ax, 0.759, 0.106, 0.094, 0.118, fc=C_MINT_BOX, ec=C_MINT_BD, lw=0.7, r=0.008, z=4)
    ax.text(0.806, 0.185, "L2-LR +\nRBF-SVM", ha="center", va="center", fontsize=5.6, fontweight="bold", color=C_TEXT, zorder=5)
    ax.text(0.806, 0.130, r"$\tilde{\mathbf{z}}_{\mathrm{res}} = \mathbf{z}_2/\sigma_2$",
            ha="center", va="center", fontsize=5.4, color="#065F46", zorder=5)

    arrow(ax, 0.635, 0.165, 0.646, 0.165, col=C_MINT_BD)
    arrow(ax, 0.746, 0.165, 0.757, 0.165, col=C_MINT_BD)

    rbox(ax, 0.875, 0.090, 0.098, 0.380, fc="white", ec=C_MINT_BD, lw=0.85, r=0.010, z=3)
    ax.text(0.924, 0.448, "Inner-Val\nCalib. Fusion", ha="center", va="center",
            fontsize=5.8, fontweight="bold", color="#065F46", zorder=4)
    op_circle(ax, 0.924, 0.376, "⊙", rad=0.011, fc=C_ROSE_BOX, ec=C_ROSE_BD, fs=7.0, z=5)
    ax.text(0.910, 0.335, r"$w$", ha="right", va="center", fontsize=6.4, fontweight="bold", color=C_ROSE_BD, zorder=5)
    op_circle(ax, 0.924, 0.285, "+", rad=0.012, fc="white", ec=C_TEXT, fs=7.5, z=5)
    ax.text(0.910, 0.236, r"$1\!-\!w$", ha="right", va="center", fontsize=6.0, fontweight="bold", color=C_MINT_BD, zorder=5)
    op_circle(ax, 0.924, 0.195, "⊙", rad=0.011, fc=C_MINT_BOX, ec=C_MINT_BD, fs=7.0, z=5)

    arrow(ax, 0.862, 0.376, 0.912, 0.376, col=C_ROSE_BD)
    arrow(ax, 0.862, 0.195, 0.912, 0.195, col=C_MINT_BD)
    arrow(ax, 0.924, 0.363, 0.924, 0.299, col=C_ROSE_BD)
    arrow(ax, 0.924, 0.208, 0.924, 0.271, col=C_MINT_BD)

    ax.text(0.924, 0.145, "Task-Adaptive $w$", ha="center", va="center", fontsize=5.1, fontweight="bold", color=C_TEXT, zorder=5)
    ax.add_patch(FancyBboxPatch((0.886, 0.120), 0.076, 0.012, boxstyle="round,pad=0,rounding_size=0.003",
                                facecolor=C_MINT_BOX, edgecolor=C_MINT_BD, lw=0.5, zorder=4))
    ax.add_patch(FancyBboxPatch((0.886, 0.120), 0.018, 0.012, boxstyle="round,pad=0,rounding_size=0.003",
                                facecolor=C_ROSE_BD, edgecolor="none", zorder=5))
    ax.text(0.924, 0.105, "PD→Res | MI→Mode", ha="center", va="center", fontsize=4.8, color=C_SUB, zorder=5)

    # =========================================================================
    # BOTTOM LEGEND STRIP
    # =========================================================================
    rbox(ax, 0.015, 0.005, 0.970, 0.028, fc="#F8FAFC", ec="#CBD5E1", lw=0.7, r=0.008, z=2)
    leg_y = 0.019
    arrow(ax, 0.030, leg_y, 0.058, leg_y, col=C_BLUE_BD, lw=1.0)
    ax.text(0.064, leg_y, "Physics Lift / VM-SSL", va="center", ha="left", fontsize=5.5, color=C_TEXT)

    arrow(ax, 0.186, leg_y, 0.214, leg_y, col=C_ROSE_BD, lw=1.0)
    ax.text(0.220, leg_y, "View 1 (Cortical Modes)", va="center", ha="left", fontsize=5.5, color=C_TEXT)

    arrow(ax, 0.352, leg_y, 0.380, leg_y, col=C_MINT_BD, lw=1.0)
    ax.text(0.386, leg_y, "View 2 (20-Parcel Residual)", va="center", ha="left", fontsize=5.5, color=C_TEXT)

    arrow(ax, 0.532, leg_y, 0.560, leg_y, col=C_GRAY_BD, lw=0.9, ls="--")
    ax.text(0.566, leg_y, "Montage-Agnostic Skip", va="center", ha="left", fontsize=5.5, color=C_TEXT)

    ax.text(0.692, leg_y, r"$\oslash$", va="center", ha="center", fontsize=7.5, fontweight="bold", color="#DC2626")
    ax.text(0.703, leg_y, "Stop-Grad", va="center", ha="left", fontsize=5.5, color=C_TEXT)

    op_circle(ax, 0.772, leg_y, "+", rad=0.008, fc="white", ec=C_TEXT, fs=6.0)
    ax.text(0.783, leg_y, "Add", va="center", ha="left", fontsize=5.5, color=C_TEXT)

    op_circle(ax, 0.825, leg_y, "−", rad=0.008, fc="white", ec=C_MINT_BD, fs=6.0)
    ax.text(0.836, leg_y, "Residual", va="center", ha="left", fontsize=5.5, color=C_TEXT)

    op_circle(ax, 0.892, leg_y, "×", rad=0.008, fc="white", ec=C_AMB_BD, fs=5.8)
    ax.text(0.903, leg_y, "MatMul", va="center", ha="left", fontsize=5.5, color=C_TEXT)

    op_circle(ax, 0.952, leg_y, "⊙", rad=0.008, fc="white", ec=C_ROSE_BD, fs=5.8)
    ax.text(0.963, leg_y, "Gate", va="center", ha="left", fontsize=5.5, color=C_TEXT)

    for d_out in ("paper/figures", "results/figures"):
        fig.savefig(os.path.join(d_out, "fig1_framework_overview.pdf"), dpi=300)
        fig.savefig(os.path.join(d_out, "fig1_framework_overview.png"), dpi=300)
    plt.close(fig)
    print("Saved technical master fig1_framework_overview.{pdf,png}")


if __name__ == "__main__":
    main()
