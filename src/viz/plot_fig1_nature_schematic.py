"""
Nature-Grade Academic Framework Figure (Figure 1) for GeoMode-FM.

Built strictly in the visual grammar of Nature / Nature Biomedical Engineering / Nature Machine Intelligence:
  - Pure white canvas, generous whitespace, NO heavy PPT-style colored panel boxes
  - Real scalp 2D electrode cap topographies (64-ch full, 19-ch M1 input vs 45-ch M2 held-out)
  - Real multi-channel EEG waveforms from PhysioNet (unseen subject S077)
  - Real folded fsaverage5 cortical surface eigenmodes (psi_3, psi_6, psi_12) & 20-parcel cortical atlas
  - Real cortical eigenmode trajectory heatmap & masked token grid
  - Minimalist layered neural modules, clean vector typography, muted NPG palette
"""

import os
import sys
import numpy as np
import mne
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Ellipse, FancyBboxPatch, FancyArrowPatch, Polygon, Arc
from mpl_toolkits.axes_grid1.inset_locator import inset_axes

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from src.physics.cortical_eigenmodes import compute_montage_operators, _canonicalize_ch_name
from src.data.prepare_datasets import STANDARD_19_CH

MM = 1.0 / 25.4


def setup_style():
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "DejaVu Sans", "Helvetica"],
        "font.size": 6.5,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def project_2d_scalp(coords_3d):
    """Azimuthal equidistant projection of 3D head electrode coords onto unit circle."""
    c = coords_3d - np.mean(coords_3d, axis=0, keepdims=True)
    r = np.linalg.norm(c, axis=1, keepdims=True) + 1e-8
    u = c / r
    # x = left-right, y = posterior-anterior, z = inferior-superior
    theta = np.arccos(np.clip(u[:, 2], -1.0, 1.0))  # colatitude from top
    phi = np.arctan2(u[:, 1], u[:, 0])
    rad = theta / (np.pi * 0.62)
    return rad * np.cos(phi), rad * np.sin(phi)


def draw_scalp_cap(ax, x2d, y2d, colors, sizes=8.0, edge_col="#334155"):
    """Draw a clean Nature-style 2D EEG head outline (circle + nose + ears) with electrodes."""
    head = Circle((0, 0), 1.0, facecolor="#FAFAFA", edgecolor=edge_col, lw=0.85, zorder=1)
    ax.add_patch(head)
    # Nose triangle
    nose = Polygon([[-0.11, 0.99], [0.0, 1.15], [0.11, 0.99]], closed=False,
                   facecolor="none", edgecolor=edge_col, lw=0.85, zorder=1)
    ax.add_patch(nose)
    # Ears
    ear_l = Arc((-1.0, 0.0), 0.14, 0.36, angle=0, theta1=90, theta2=270, color=edge_col, lw=0.8)
    ear_r = Arc((1.0, 0.0), 0.14, 0.36, angle=0, theta1=270, theta2=90, color=edge_col, lw=0.8)
    ax.add_patch(ear_l)
    ax.add_patch(ear_r)
    ax.scatter(x2d, y2d, c=colors, s=sizes, edgecolor="white", linewidths=0.25, zorder=4)
    ax.set_xlim(-1.18, 1.18)
    ax.set_ylim(-1.15, 1.24)
    ax.set_aspect("equal")
    ax.axis("off")


def draw_module(ax, x, y, w, h, title, subtitle="", fc="#F1F5F9", ec="#475569", tc="#0F172A", lw=0.75, stack=0):
    """Draw a sleek minimalist Nature-style module card (optionally 3D-stacked for multi-layer blocks)."""
    for k in range(stack, 0, -1):
        off = k * 0.006
        bg = FancyBboxPatch((x + off, y + off), w, h, boxstyle="round,pad=0.004,rounding_size=0.010",
                            fc="#FFFFFF", ec=ec, lw=lw * 0.75, alpha=0.85, zorder=2)
        ax.add_patch(bg)
    box = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.004,rounding_size=0.010",
                         fc=fc, ec=ec, lw=lw, zorder=3)
    ax.add_patch(box)
    if subtitle:
        ax.text(x + w / 2, y + h * 0.64, title, ha="center", va="center", fontsize=5.8, fontweight="bold", color=tc, zorder=4)
        ax.text(x + w / 2, y + h * 0.28, subtitle, ha="center", va="center", fontsize=5.0, color="#475569", zorder=4)
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center", fontsize=5.7, fontweight="bold", color=tc, zorder=4)


def arrow(ax, x1, y1, x2, y2, color="#475569", lw=0.85, rad=0.0, ls="-"):
    arr = FancyArrowPatch((x1, y1), (x2, y2),
                          arrowstyle="-|>,head_length=3.6,head_width=2.1",
                          connectionstyle=f"arc3,rad={rad}",
                          color=color, lw=lw, ls=ls, zorder=6)
    ax.add_patch(arr)


def plot_fig1_nature(eigen_cache, sr_npz, out_dir):
    setup_style()

    # Load real fsaverage5 cortical geometry & real EEG sample
    ed = np.load(eigen_cache)
    Psi = ed["Psi"][:, :64]
    rr_mni = ed["rr_mni"] * 1000.0
    hemi = ed["hemi_idx"]

    # Compute 20 parcels on fsaverage5 for real anatomical parcel visualization
    y_edges = np.quantile(rr_mni[:, 1], [0.2, 0.4, 0.6, 0.8])
    z_med = np.median(rr_mni[:, 2])
    parcels = np.array([int(hemi[i]) * 10 + int(np.searchsorted(y_edges, rr_mni[i, 1])) * 2 + (1 if rr_mni[i, 2] >= z_med else 0)
                        for i in range(len(rr_mni))])

    npz = np.load(sr_npz, allow_pickle=True)
    X_sample = npz["X"][5]  # (64, 800) real unseen resting-state EEG
    ch_names = list(npz["ch_names"])
    ops64 = compute_montage_operators(ch_names, eigen_cache, n_modes=64, beta=0.1)
    x2d, y2d = project_2d_scalp(ops64["ch_coords"])
    ch_to_idx = {c: i for i, c in enumerate(ch_names)}
    set19 = set(ch_to_idx[c] for c in STANDARD_19_CH if c in ch_to_idx)

    # Real cortical eigenmode trajectory theta_hat (64, 400) & residual r_perp (64, 400)
    theta_hat = ops64["W_M"] @ X_sample[:, :400]
    r_perp = X_sample[:, :400] - ops64["L_M"] @ theta_hat

    # Create pure-white Nature double-column canvas (183 mm x 118 mm)
    fig = plt.figure(figsize=(183 * MM, 118 * MM), dpi=300, facecolor="white")
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0], facecolor="white")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # Subtle Nature-style horizontal & vertical hairline separators (NO ugly boxes!)
    ax.plot([0.02, 0.98], [0.475, 0.475], color="#CBD5E1", lw=0.75, ls="--", zorder=1)
    ax.plot([0.50, 0.50], [0.03, 0.455], color="#CBD5E1", lw=0.75, ls="--", zorder=1)

    # =========================================================================
    # PANEL a (Top full width, y = 0.49 .. 0.98): Physics-Guided Orthogonal Decomposition
    # =========================================================================
    ax.text(0.018, 0.975, "a", fontsize=9.5, fontweight="bold", va="top", color="#0F172A")
    ax.text(0.038, 0.973, "Physics-guided orthogonal decomposition of arbitrary-montage scalp EEG", fontsize=7.6, fontweight="bold", va="top", color="#0F172A")

    # a.1 Real 64-ch scalp cap
    ax_cap_a = fig.add_axes([0.015, 0.72, 0.115, 0.21])
    draw_scalp_cap(ax_cap_a, x2d, y2d, colors="#3C5488", sizes=7.0)
    ax.text(0.072, 0.715, "Arbitrary montage $\\mathcal{M}$\n(19–128 channels)", ha="center", va="top", fontsize=5.4, color="#334155")

    # a.2 Real 5-channel EEG traces
    ax_eeg = fig.add_axes([0.020, 0.525, 0.105, 0.145])
    t = np.linspace(0, 2.0, 400)
    for k, ci in enumerate([0, 8, 16, 24, 32]):
        ax_eeg.plot(t, X_sample[ci, :400] * 0.22 + k, color="#3C5488", lw=0.55)
    ax_eeg.set_xlim(0, 2.0)
    ax_eeg.set_ylim(-0.7, 4.7)
    ax_eeg.axis("off")
    ax.text(0.072, 0.522, "Scalp EEG $\\mathbf{Y}\\in\\mathbb{R}^{C_{\\mathcal{M}}\\times T}$", ha="center", va="top", fontsize=5.3, color="#334155")

    # a.3 Canonical fsaverage5 cortical geometry (3 stacked real eigenmode brains!)
    order_z = np.argsort(rr_mni[:, 2])
    xr, yr, hr = rr_mni[order_z, 0], rr_mni[order_z, 1], hemi[order_z]
    for idx, (mk, bx, by) in enumerate([(2, 0.175, 0.76), (5, 0.235, 0.76), (11, 0.295, 0.76)]):
        ax_br = fig.add_axes([bx, by, 0.068, 0.145])
        v = Psi[order_z, mk]
        act = 0 if np.sum(Psi[hemi == 0, mk] ** 2) >= np.sum(Psi[hemi == 1, mk] ** 2) else 1
        inact = (hr != act)
        ax_br.scatter(xr[inact], yr[inact], c="#E2E8F0", s=0.9, linewidths=0, rasterized=True)
        vm = np.percentile(np.abs(v[~inact]), 98) + 1e-8
        ax_br.scatter(xr[~inact], yr[~inact], c=v[~inact], cmap="RdBu_r", vmin=-vm, vmax=vm, s=1.4, linewidths=0, rasterized=True)
        ax_br.set_aspect("equal")
        ax_br.axis("off")
        ax_br.set_title(f"$\\psi_{{{mk+1}}}$", fontsize=5.3, pad=0.5)
    ax.text(0.268, 0.752, "fsaverage5 Laplace–Beltrami eigenmodes $\\mathbf{\\Psi}$", ha="center", va="top", fontsize=5.2, color="#334155")

    # a.4 4-Shell Maxwell Leadfield L_M heatmap + formula
    ax_lm = fig.add_axes([0.195, 0.565, 0.145, 0.115])
    L_show = ops64["L_M"][:32, :32]
    vm_l = np.percentile(np.abs(L_show), 98)
    ax_lm.imshow(L_show, aspect="auto", cmap="PuOr_r", vmin=-vm_l, vmax=vm_l, interpolation="nearest")
    ax_lm.set_xticks([]); ax_lm.set_yticks([])
    for sp in ax_lm.spines.values():
        sp.set_edgecolor("#94A3B8"); sp.set_linewidth(0.5)
    ax.text(0.268, 0.692, "4-shell Maxwell leadfield $\\mathbf{L}_{\\mathcal{M}} = \\mathbf{K}(\\mathcal{M})\\mathbf{\\Psi}$", ha="center", va="bottom", fontsize=5.2, color="#334155")
    ax.text(0.268, 0.555, "GBF-MAP lift: $\\mathbf{W}_{\\mathcal{M}} = (\\mathbf{L}_{\\mathcal{M}}^\\top\\mathbf{L}_{\\mathcal{M}} + \\boldsymbol{\\Sigma}^{-1})^{-1}\\mathbf{L}_{\\mathcal{M}}^\\top$", ha="center", va="top", fontsize=5.0, color="#64748B")

    # Arrows from EEG -> Lift -> Two Orthogonal Streams
    arrow(ax, 0.132, 0.69, 0.188, 0.635, color="#3C5488")
    arrow(ax, 0.348, 0.645, 0.430, 0.795, color="#E64B35", rad=-0.12)
    arrow(ax, 0.348, 0.605, 0.430, 0.585, color="#00A087", rad=0.10)

    # a.5 TOP STREAM: Real Cortical Eigenmode Trajectory Heatmap theta_hat(t)
    ax_th = fig.add_axes([0.440, 0.735, 0.195, 0.155])
    vm_th = np.percentile(np.abs(theta_hat), 97)
    ax_th.imshow(theta_hat, aspect="auto", cmap="RdBu_r", vmin=-vm_th, vmax=vm_th, interpolation="bilinear")
    ax_th.set_ylabel("Modes ($S=64$)", fontsize=5.0, labelpad=1.5)
    ax_th.set_xticks([]); ax_th.set_yticks([0, 31, 63]); ax_th.set_yticklabels(["1", "32", "64"], fontsize=4.8)
    for sp in ax_th.spines.values():
        sp.set_edgecolor("#E64B35"); sp.set_linewidth(0.75)
    ax.text(0.538, 0.902, "Cortical eigenmode trajectory $\\hat{\\boldsymbol{\\theta}}(t) = \\mathbf{W}_{\\mathcal{M}}\\mathbf{y}(t)$", ha="center", va="bottom", fontsize=5.6, fontweight="bold", color="#B91C1C")
    ax.text(0.538, 0.725, "Montage-invariant $O(S)$ cortical dynamics", ha="center", va="top", fontsize=5.0, color="#64748B")

    # a.6 BOTTOM STREAM: Orthogonal Physics Residual -> Real 20-Parcel Cortical Map
    ax_res = fig.add_axes([0.440, 0.535, 0.125, 0.125])
    for k, ci in enumerate([0, 12, 24, 36]):
        ax_res.plot(t, r_perp[ci, :400] * 0.25 + k, color="#00A087", lw=0.55)
    ax_res.set_xlim(0, 2.0); ax_res.set_ylim(-0.7, 3.7); ax_res.axis("off")
    ax.text(0.502, 0.668, "Orthogonal residual $\\mathbf{r}_{\\perp} = \\mathbf{y} - \\mathbf{L}_{\\mathcal{M}}\\hat{\\boldsymbol{\\theta}}$", ha="center", va="bottom", fontsize=5.5, fontweight="bold", color="#0F766E")

    arrow(ax, 0.570, 0.598, 0.618, 0.598, color="#00A087")
    ax.text(0.594, 0.614, "$\\mathbf{P}_{20}$", ha="center", va="bottom", fontsize=5.3, fontweight="bold", color="#0F766E")

    # Real 20-parcel cortical atlas rendered on fsaverage5!
    ax_p20 = fig.add_axes([0.620, 0.515, 0.095, 0.165])
    ax_p20.scatter(xr, yr, c=parcels[order_z], cmap="tab20", s=1.5, linewidths=0, rasterized=True)
    ax_p20.set_aspect("equal"); ax_p20.axis("off")
    ax.text(0.668, 0.512, "20 cortical parcels\n(540-d montage-free)", ha="center", va="top", fontsize=5.0, color="#0F766E")

    # a.7 Right summary callout of orthogonal decomposition properties (clean minimalist badges)
    draw_module(ax, 0.745, 0.765, 0.230, 0.110, "Constant $O(S)$ Cortical Space",
                "64 geometric modes ($4.3\\times$ lower VRAM)", fc="#FEF2F2", ec="#E64B35", tc="#991B1B")
    draw_module(ax, 0.745, 0.545, 0.230, 0.110, "Zero Source-Space Dilution",
                "Preserves broadband & focal residual", fc="#ECFDF5", ec="#00A087", tc="#115E59")
    arrow(ax, 0.642, 0.818, 0.740, 0.818, color="#E64B35")
    arrow(ax, 0.715, 0.598, 0.740, 0.598, color="#00A087")

    # =========================================================================
    # PANEL b (Bottom-Left, x = 0.01..0.48, y = 0.02..0.46): VM-SSL Pretraining
    # =========================================================================
    ax.text(0.018, 0.455, "b", fontsize=9.5, fontweight="bold", va="top", color="#0F172A")
    ax.text(0.038, 0.453, "Virtual-montage forward-projection pretraining (VM-SSL)", fontsize=7.2, fontweight="bold", va="top", color="#0F172A")

    # b.1 Disjoint virtual split cap (Red = M1 input 19ch, Navy = M2 held-out 45ch)
    ax_vm = fig.add_axes([0.015, 0.20, 0.115, 0.205])
    vm_cols = ["#E64B35" if i in set19 else "#94A3B8" for i in range(len(ch_names))]
    vm_sz = [12.0 if i in set19 else 5.0 for i in range(len(ch_names))]
    draw_scalp_cap(ax_vm, x2d, y2d, colors=vm_cols, sizes=vm_sz)
    ax.text(0.072, 0.192, "$\\mathcal{M}_1$ input (red, +3.5 mm)\n$\\mathcal{M}_2$ held-out (grey)", ha="center", va="top", fontsize=4.9, color="#334155")

    # b.2 Masked eigenmode token grid + Factorized Transformer stack
    ax_mask = fig.add_axes([0.145, 0.255, 0.075, 0.115])
    rng = np.random.default_rng(7)
    grid = rng.uniform(0.15, 0.85, size=(8, 8))
    mask = rng.random((8, 8)) < 0.4
    grid_vis = np.where(mask, np.nan, grid)
    cmap_m = plt.cm.OrRd.copy()
    cmap_m.set_bad("#E2E8F0")
    ax_mask.imshow(grid_vis, cmap=cmap_m, aspect="auto", vmin=0, vmax=1)
    ax_mask.set_xticks([]); ax_mask.set_yticks([])
    for sp in ax_mask.spines.values():
        sp.set_edgecolor("#94A3B8"); sp.set_linewidth(0.5)
    ax.text(0.182, 0.246, "40% masked\n$(P\\times S)$", ha="center", va="top", fontsize=4.9, color="#475569")

    draw_module(ax, 0.242, 0.235, 0.125, 0.150, "Factorized\nEigenmode\nTransformer",
                "6L · Time + Mode Attn\n$\\log(1+\\lambda_k)$ PE", fc="#FEF2F2", ec="#E64B35", tc="#991B1B", stack=2)

    # b.3 Physics-anchored residual refinement + forward-projection waveform supervision
    ax_sup = fig.add_axes([0.392, 0.245, 0.095, 0.130])
    # Real ground-truth vs smooth reconstructed target signal on held-out channel
    sig_gt = X_sample[10, :200]
    sig_pr = (ops64["L_M"] @ theta_hat)[10, :200]
    t2 = np.linspace(0, 1.0, 200)
    ax_sup.plot(t2, sig_gt, color="#0F172A", lw=0.75, label="GT $\\mathbf{Y}_{\\mathcal{M}_2}$")
    ax_sup.plot(t2, sig_pr, color="#E64B35", lw=0.75, alpha=0.85, label="$\\mathbf{L}_{\\mathcal{M}_2}\\tilde{\\boldsymbol{\\theta}}$")
    ax_sup.set_xticks([]); ax_sup.set_yticks([])
    for sp in ["top", "right"]:
        ax_sup.spines[sp].set_visible(False)
    for sp in ["left", "bottom"]:
        ax_sup.spines[sp].set_color("#94A3B8"); ax_sup.spines[sp].set_linewidth(0.5)
    ax.text(0.440, 0.385, "Unseen $\\mathcal{M}_2$ supervision", ha="center", va="bottom", fontsize=5.0, fontweight="bold", color="#3C5488")
    ax.text(0.440, 0.235, "$\\mathbf{L}_{\\mathcal{M}_2}(\\hat{\\boldsymbol{\\theta}}_{\\mathcal{M}_1}+\\Delta\\boldsymbol{\\theta}_\\phi)$", ha="center", va="top", fontsize=5.0, color="#B91C1C")

    arrow(ax, 0.125, 0.312, 0.142, 0.312, color="#E64B35")
    arrow(ax, 0.222, 0.312, 0.239, 0.312, color="#E64B35")
    arrow(ax, 0.373, 0.312, 0.390, 0.312, color="#3C5488")

    # Compact loss bar at bottom of Panel b
    ax.text(0.250, 0.088, "$\\mathcal{L}_{\\mathrm{VM\\text{-}SSL}} = \\mathcal{L}_{\\mathrm{SL1}}(\\tilde{\\boldsymbol{\\theta}}, \\hat{\\boldsymbol{\\theta}}_{\\mathrm{full}}) + \\mathcal{L}_{\\mathrm{SL1}}(\\mathbf{L}_{\\mathcal{M}_2}\\tilde{\\boldsymbol{\\theta}}, \\mathbf{Y}_{\\mathcal{M}_2}) + 0.5\\,\\mathcal{L}_{\\mathrm{spec}}$",
            ha="center", va="center", fontsize=5.4, color="#1E293B",
            bbox=dict(boxstyle="round,pad=0.35", fc="#FFFBEB", ec="#D97706", lw=0.6))
    ax.text(0.250, 0.032, "Unlabeled pretraining ($N=69$ subjects) $\\rightarrow$ zero-shot dynamic super-resolution", ha="center", va="center", fontsize=5.0, color="#64748B")

    # =========================================================================
    # PANEL c (Bottom-Right, x = 0.51..0.99, y = 0.02..0.46): Decoupled Dual-View (v2)
    # =========================================================================
    ax.text(0.515, 0.455, "c", fontsize=9.5, fontweight="bold", va="top", color="#0F172A")
    ax.text(0.535, 0.453, "Decoupled dual-view adaptation (GeoMode-FM v2)", fontsize=7.2, fontweight="bold", va="top", color="#0F172A")

    # View 1 (Top branch): Hemisphere-lateralized Cortical Eigenmode Expert
    draw_module(ax, 0.525, 0.285, 0.195, 0.125, "View 1: Cortical Expert $f_{\\mathrm{mode}}$",
                "Pretrained backbone (fine-tuned)\nLH / RH / (LH$-$RH) + 5-band skip",
                fc="#FEF2F2", ec="#E64B35", tc="#991B1B")

    # Stop-Gradient Barrier
    ax.plot([0.525, 0.720], [0.242, 0.242], color="#DC2626", lw=0.9, ls="--")
    ax.text(0.622, 0.242, "  Stop-Gradient Barrier  ", ha="center", va="center", fontsize=4.9, fontweight="bold",
            color="#DC2626", bbox=dict(fc="white", ec="none", pad=0.3))

    # View 2 (Bottom branch): Montage-Agnostic 20-Parcel Residual Spectral Expert
    draw_module(ax, 0.525, 0.085, 0.195, 0.125, "View 2: Residual Expert $f_{\\mathrm{res}}$",
                "540-d 20-parcel spectrum + asym.\nRegularized L2-LR + RBF-SVM",
                fc="#ECFDF5", ec="#00A087", tc="#115E59")

    # Circular Fusion Node
    circ = Circle((0.790, 0.242), 0.036, fc="#EFF6FF", ec="#3C5488", lw=0.95, zorder=4)
    ax.add_patch(circ)
    ax.text(0.790, 0.242, "$w$", ha="center", va="center", fontsize=8.0, fontweight="bold", color="#1E3A8A", zorder=5)
    ax.text(0.790, 0.178, "Inner-val\nlogit fusion\n$w\\tilde{\\mathbf{z}}_1+(1-w)\\tilde{\\mathbf{z}}_2$", ha="center", va="top", fontsize=4.9, color="#334155")

    # Downstream Task Pills (Right)
    draw_module(ax, 0.865, 0.315, 0.118, 0.072, "Clinical EEG", "AD · FTD · PD", fc="#F8FAFC", ec="#3C5488", tc="#1E3A8A")
    draw_module(ax, 0.865, 0.208, 0.118, 0.072, "Motor Imagery", "64 $\\rightarrow$ 19-ch 0-shot", fc="#F8FAFC", ec="#E64B35", tc="#991B1B")
    draw_module(ax, 0.865, 0.100, 0.118, 0.072, "Super-Res.", "19 $\\rightarrow$ 64-ch ($p<10^{-4}$)", fc="#F8FAFC", ec="#00A087", tc="#115E59")

    arrow(ax, 0.724, 0.345, 0.758, 0.268, color="#E64B35")
    arrow(ax, 0.724, 0.145, 0.758, 0.216, color="#00A087")
    arrow(ax, 0.828, 0.258, 0.862, 0.345, color="#3C5488")
    arrow(ax, 0.828, 0.242, 0.862, 0.242, color="#E64B35")
    arrow(ax, 0.828, 0.226, 0.862, 0.136, color="#00A087")

    for ext in ["pdf", "png"]:
        fig.savefig(os.path.join(out_dir, f"fig1_framework_overview.{ext}"), dpi=300, facecolor="white")
    plt.close(fig)
    print("Saved Nature-grade Figure 1 to", out_dir)


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--eigen_cache", type=str, default="data/physics/fsaverage_eigenmodes.npz")
    p.add_argument("--sr_npz", type=str, default="data/processed/physionet_sr_eval.npz")
    p.add_argument("--out_dir", type=str, default="results/figures")
    args = p.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    plot_fig1_nature(args.eigen_cache, args.sr_npz, args.out_dir)
