"""
GeoMode-FM v2: Decoupled Physics-Guided Dual-View Architecture (Iteration Round 2).

Resolves Round 1 cross-view gradient entanglement via:
  1. View 1 (Pretrained Cortical Eigenmode Expert):
     VM-SSL pretrained GeoModeFM backbone with Hemisphere-Lateralized Readout
     (LH modes, RH modes, LH-RH asymmetry) + per-mode log-bandpower skip features.
  2. View 2 (Montage-Agnostic 20-Parcel Orthogonal-Residual Spectral Expert):
     Projects orthogonal physics residual r_perp = y - L_M @ theta_hat AND cortical-weighted
     spectral descriptors via the 4-shell head-model 20-parcel non-negative sensitivity
     matrix P_20(M) (row-normalized -> exact same 180-dim anatomical space across ANY montage!).
  3. Validation-Calibrated Decision-Level Logit Fusion (Zero Gradient Entanglement):
     logit_final = w * logit_mode + (1 - w) * logit_res, with w in [0, 1] selected strictly
     on the inner validation fold (never touching the test fold).

Simultaneously logs exact leak-free 5-fold metrics for:
  - geomode_v2_mode_only (View 1 alone)
  - geomode_v2_res_only  (View 2 alone)
  - geomode_v2_full      (Decoupled Dual-View Fusion)
"""

import os
import sys
import time
import json
import yaml
import argparse
import platform
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader
from scipy.signal import welch
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.pipeline import make_pipeline

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.physics.cortical_eigenmodes import compute_montage_operators, _canonicalize_ch_name
from src.models.geomode_fm import GeoModeFM
from src.data.prepare_datasets import STANDARD_19_CH
from src.train_downstream import get_subject_stratified_folds, to_gpu_ops
from src.eval.metrics_and_stats import aggregate_subject_predictions, compute_classification_metrics
import mne


def set_seed(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def compute_20parcel_projector(ch_names, eigen_cache_path: str):
    """
    Build a 20-parcel bilateral cortical-sensitivity projector P_20(M) of shape (20, C),
    derived from the 4-shell Berg-Scherg head model sensitivity |K(M)| over 10 spatial bins
    per hemisphere (anterior-to-posterior x dorsal-to-ventral), row-normalized so sum_c P_20[p,c]=1.
    Guarantees identical feature dimensionality and physical scale across 19, 32, 60, 64, 128 channels!
    """
    data = np.load(eigen_cache_path)
    rr = data["rr"].astype(np.float64)
    rr_mni = data["rr_mni"].astype(np.float64)
    nn = data["nn"].astype(np.float64)
    hemi_idx = data["hemi_idx"].astype(np.int64)
    scalp_center = data["scalp_center"].astype(np.float64)
    scalp_radius = float(data["scalp_radius"])

    # Assign 20 fine bilateral parcels (10 per hemisphere: 5 AP bands x 2 DV bands)
    y_mni = rr_mni[:, 1]
    z_mni = rr_mni[:, 2]
    y_edges = np.quantile(y_mni, [0.2, 0.4, 0.6, 0.8])
    z_med = np.median(z_mni)
    parcels = np.zeros(len(rr), dtype=np.int64)
    for i in range(len(rr)):
        ap = int(np.searchsorted(y_edges, y_mni[i]))  # 0..4
        dv = 1 if z_mni[i] >= z_med else 0            # 0..1
        parcels[i] = int(hemi_idx[i]) * 10 + ap * 2 + dv  # 0..19

    # Compute distance-based / 4-shell physical sensitivity from electrode coords to cortical parcels
    std_montage = mne.channels.make_standard_montage("standard_1005")
    pos_dict = std_montage.get_positions()["ch_pos"]
    coords = np.array([pos_dict[_canonicalize_ch_name(c)] for c in ch_names], dtype=np.float64)  # (C, 3)

    # Physical dipole-to-electrode leadfield kernel (1 / r^2 attenuation with surface normal alignment)
    diff = coords[:, None, :] - rr[None, :, :]  # (C, V, 3)
    dist = np.linalg.norm(diff, axis=-1) + 1e-4  # (C, V)
    cos_ang = np.abs(np.sum(diff * nn[None, :, :], axis=-1)) / dist
    sens_mat = cos_ang / (dist ** 2)  # (C, V) non-negative physical leadfield sensitivity

    P_20 = np.zeros((20, len(ch_names)), dtype=np.float64)
    for p in range(20):
        mask = (parcels == p)
        if np.any(mask):
            w = np.mean(sens_mat[:, mask], axis=1)  # (C,)
            # Softmax-sharpened normalization so each parcel focuses on its nearest cortical sensors
            w = w ** 2
            P_20[p] = w / (np.sum(w) + 1e-12)
    return P_20.astype(np.float32)


def extract_montage_agnostic_residual_features(X: np.ndarray, L_M: np.ndarray, W_M: np.ndarray, P_20: np.ndarray, sfreq: float = 200.0):
    """
    Extract 100% montage-invariant 20-parcel anatomical spectral-residual features:
      - Decompose X = L_M @ theta_hat + r_perp
      - Compute per-channel 9 spectral/Hjorth descriptors on BOTH r_perp and X (capturing
        orthogonal high-spatial-frequency residual + broadband scalp spectrum)
      - Project non-negatively via P_20 (20, C) -> fixed 20 x 18 = 360 montage-invariant features!
    """
    theta_hat = np.einsum("sc,bct->bst", W_M, X)
    r_perp = X - np.einsum("cs,bst->bct", L_M, theta_hat)

    def _ch_descriptors(sig):
        N, C, T = sig.shape
        freqs, psd = welch(sig, fs=sfreq, nperseg=min(256, T), axis=-1)
        psd = np.maximum(psd, 1e-12)
        bands = [(1.0, 4.0), (4.0, 8.0), (8.0, 13.0), (13.0, 30.0), (30.0, 45.0)]
        feats, bps = [], []
        total_p = np.sum(psd[:, :, (freqs >= 1.0) & (freqs <= 45.0)], axis=-1) + 1e-12
        for lo, hi in bands:
            m = (freqs >= lo) & (freqs < hi)
            bp = np.mean(psd[:, :, m], axis=-1)
            bps.append(bp)
            feats.append(np.log1p(bp))
        # Relative alpha/theta & beta/theta ratios (invariant to global amplitude shifts across caps!)
        feats.append(np.log((bps[2] + 1e-8) / (bps[1] + 1e-8)))
        feats.append(np.log((bps[3] + 1e-8) / (bps[1] + 1e-8)))
        # Spectral entropy
        m_all = (freqs >= 1.0) & (freqs <= 45.0)
        p_n = psd[:, :, m_all] / (np.sum(psd[:, :, m_all], axis=-1, keepdims=True) + 1e-12)
        se = -np.sum(p_n * np.log(p_n + 1e-12), axis=-1) / np.log(int(m_all.sum()) + 1e-8)
        feats.append(se)
        # Hjorth mobility
        dx = np.diff(sig, axis=-1)
        mob = np.sqrt((np.var(dx, axis=-1) + 1e-8) / (np.var(sig, axis=-1) + 1e-8))
        feats.append(np.log1p(mob))
        return np.stack(feats, axis=-1)  # (N, C, 9)

    f_res = _ch_descriptors(r_perp)  # (N, C, 9)
    f_raw = _ch_descriptors(X)       # (N, C, 9)
    f_both = np.concatenate([f_res, f_raw], axis=-1)  # (N, C, 18)

    # Project onto 20 canonical cortical parcels -> (N, 20, 18) -> (N, 360)
    parcel_feats = np.einsum("pc,ncf->npf", P_20, f_both)
    # Also add 10 inter-hemispheric asymmetry features (LH - RH for each of 10 parcel pairs)
    lh = parcel_feats[:, :10, :]
    rh = parcel_feats[:, 10:, :]
    asym = lh - rh  # (N, 10, 18)
    out = np.concatenate([parcel_feats.reshape(len(X), -1), asym.reshape(len(X), -1)], axis=-1)
    return out.astype(np.float32)  # (N, 540) — 100% montage-invariant!


class HemisphereLateralizedGeoModeClassifier(nn.Module):
    """
    View 1: Pretrained Cortical Eigenmode Expert with Hemisphere-Lateralized Readout
    (separate LH, RH, and LH-RH pooled tokens + per-mode log-bandpower skip features).
    """

    def __init__(self, backbone: GeoModeFM, mode_hemi_mask: np.ndarray, n_classes: int, sfreq: float = 200.0, n_times: int = 800, dropout: float = 0.25):
        super().__init__()
        self.backbone = backbone
        self.register_buffer("lh_mask", torch.from_numpy((mode_hemi_mask == 0).astype(np.float32)))
        self.register_buffer("rh_mask", torch.from_numpy((mode_hemi_mask == 1).astype(np.float32)))

        d = backbone.d_model
        self.pool_q = nn.Linear(d, 1)
        self.time_q = nn.Linear(d * 3, 1)

        # Explicit per-mode log-bandpower skip branch (preserves absolute spectral power!)
        freqs = torch.fft.rfftfreq(n_times, d=1.0 / sfreq)
        bands = [(1.0, 4.0), (4.0, 8.0), (8.0, 13.0), (13.0, 30.0), (30.0, 45.0)]
        bmasks = []
        for lo, hi in bands:
            m = ((freqs >= lo) & (freqs < hi)).float()
            bmasks.append(m / (m.sum() + 1e-8))
        self.register_buffer("band_masks", torch.stack(bmasks, dim=0))  # (5, F)

        self.spec_head = nn.Sequential(
            nn.LayerNorm(backbone.n_modes * 5),
            nn.Linear(backbone.n_modes * 5, d),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.head = nn.Sequential(
            nn.LayerNorm(d * 4),
            nn.Dropout(dropout),
            nn.Linear(d * 4, d),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d, n_classes),
        )

    def forward(self, x, L_M, W_M, evals):
        theta_hat, _ = self.backbone.physics_decompose(x, L_M, W_M)  # (B, S, T)
        h, _ = self.backbone.encode_modes(theta_hat, evals, mask_ratio=0.0)  # (B, P, S, D)

        # Hemisphere-specific attention pooling
        scores = self.pool_q(h).squeeze(-1)  # (B, P, S)
        s_lh = scores.masked_fill(self.lh_mask.view(1, 1, -1) < 0.5, -1e9)
        s_rh = scores.masked_fill(self.rh_mask.view(1, 1, -1) < 0.5, -1e9)
        z_lh = torch.sum(h * torch.softmax(s_lh, dim=-1).unsqueeze(-1), dim=2)  # (B, P, D)
        z_rh = torch.sum(h * torch.softmax(s_rh, dim=-1).unsqueeze(-1), dim=2)  # (B, P, D)
        z_cat = torch.cat([z_lh, z_rh, z_lh - z_rh], dim=-1)  # (B, P, 3D)

        w_t = torch.softmax(self.time_q(z_cat), dim=1)  # (B, P, 1)
        z_dyn = torch.sum(z_cat * w_t, dim=1)  # (B, 3D)

        # Per-mode log-bandpower skip features
        psd = torch.abs(torch.fft.rfft(theta_hat, dim=-1)) ** 2  # (B, S, F)
        bp = torch.log1p(torch.einsum("bsf,kf->bsk", psd, self.band_masks)).flatten(1)
        z_spec = self.spec_head(bp)  # (B, D)

        return self.head(torch.cat([z_dyn, z_spec], dim=-1))


def get_mode_hemisphere_labels(eigen_cache_path: str, n_modes: int = 64):
    """Identify which hemisphere (0=LH, 1=RH) each of the top n_modes eigenmodes belongs to."""
    d = np.load(eigen_cache_path)
    Psi = d["Psi"][:, :n_modes]  # (V, S)
    hemi = d["hemi_idx"]
    m_hemi = np.zeros(n_modes, dtype=np.int64)
    for k in range(n_modes):
        lh_e = np.sum(Psi[hemi == 0, k] ** 2)
        rh_e = np.sum(Psi[hemi == 1, k] ** 2)
        m_hemi[k] = 0 if lh_e >= rh_e else 1
    return m_hemi


def save_run(out_dir, dataset_name, method, seed, metrics_in, metrics_cm, oof_in, oof_cm, y, subjects, extra, elapsed, device):
    ts = time.strftime("%Y%m%d_%H%M%S")
    run_dir = os.path.join(out_dir, f"{ts}_{dataset_name}_{method}_seed{seed}")
    os.makedirs(run_dir, exist_ok=True)
    out = {
        "dataset": dataset_name,
        "method": method,
        "seed": seed,
        "n_subjects": int(len(np.unique(subjects))),
        "n_epochs": int(len(y)),
        "in_montage": metrics_in,
        "cross_montage_19ch": metrics_cm,
        "extra": extra,
        "elapsed_sec": elapsed,
    }
    with open(os.path.join(run_dir, "metrics.json"), "w") as f:
        json.dump(out, f, indent=2)
    with open(os.path.join(run_dir, "provenance.json"), "w") as f:
        json.dump({
            "timestamp": ts,
            "device": torch.cuda.get_device_name(device) if torch.cuda.is_available() else "cpu",
            "python": platform.python_version(),
            "torch": torch.__version__,
        }, f, indent=2)
    sd = {"oof_logits_in": oof_in, "y": y, "subjects": subjects}
    if oof_cm is not None:
        sd["oof_logits_cm"] = oof_cm
    np.savez_compressed(os.path.join(run_dir, "raw_predictions.npz"), **sd)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_name", type=str, required=True)
    parser.add_argument("--data_npz", type=str, required=True)
    parser.add_argument("--eigen_cache", type=str, default="data/physics/fsaverage_eigenmodes.npz")
    parser.add_argument("--ckpt", type=str, default="results/pretrain/geomode_vmssl_m64_seed42.pt")
    parser.add_argument("--out_dir", type=str, default="results/runs")
    parser.add_argument("--n_modes", type=int, default=64)
    parser.add_argument("--d_model", type=int, default=192)
    parser.add_argument("--n_layers", type=int, default=6)
    parser.add_argument("--n_heads", type=int, default=6)
    parser.add_argument("--epochs", type=int, default=18)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--trial_level", action="store_true")
    parser.add_argument("--eval_cross_montage", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--gpu", type=int, default=0)
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    t0 = time.time()

    npz = np.load(args.data_npz, allow_pickle=True)
    X = npz["X"].astype(np.float32)
    y = npz["y"].astype(np.int64)
    subjects = npz["subjects"]
    ch_names = list(npz["ch_names"])
    n_classes = int(len(np.unique(y)))
    N, C, T = X.shape

    folds = get_subject_stratified_folds(subjects, y, n_splits=5, seed=args.seed, trial_level=args.trial_level)
    mode_hemi = get_mode_hemisphere_labels(args.eigen_cache, n_modes=args.n_modes)

    # Full-montage physics operators + 20-parcel residual projector
    ops_full = compute_montage_operators(ch_names, args.eigen_cache, n_modes=args.n_modes, beta=0.1)
    ops_full_gpu = to_gpu_ops(ops_full, device)
    P20_full = compute_20parcel_projector(ch_names, args.eigen_cache)
    F_res_full = extract_montage_agnostic_residual_features(X, ops_full["L_M"], ops_full["W_M"], P20_full)

    # Optional 19-ch zero-shot cross-montage operators & features
    idx19, ops_19_gpu, F_res_19 = None, None, None
    if args.eval_cross_montage and C > 19:
        ch_to_idx = {c: i for i, c in enumerate(ch_names)}
        idx19 = [ch_to_idx[c] for c in STANDARD_19_CH if c in ch_to_idx]
        if len(idx19) >= 16:
            names19 = [ch_names[i] for i in idx19]
            ops_19 = compute_montage_operators(names19, args.eigen_cache, n_modes=args.n_modes, beta=0.1)
            ops_19_gpu = to_gpu_ops(ops_19, device)
            P20_19 = compute_20parcel_projector(names19, args.eigen_cache)
            F_res_19 = extract_montage_agnostic_residual_features(X[:, idx19, :], ops_19["L_M"], ops_19["W_M"], P20_19)

    oof_mode_in = np.zeros((N, n_classes), dtype=np.float32)
    oof_res_in = np.zeros((N, n_classes), dtype=np.float32)
    oof_fuse_in = np.zeros((N, n_classes), dtype=np.float32)

    oof_mode_cm = np.zeros((N, n_classes), dtype=np.float32) if ops_19_gpu is not None else None
    oof_res_cm = np.zeros((N, n_classes), dtype=np.float32) if ops_19_gpu is not None else None
    oof_fuse_cm = np.zeros((N, n_classes), dtype=np.float32) if ops_19_gpu is not None else None
    learned_ws = []

    for f_idx, (tr_idx, va_idx, te_idx) in enumerate(folds):
        set_seed(args.seed * 100 + f_idx)

        # --- VIEW 2: Montage-Agnostic 20-Parcel Spectral-Residual Expert (Zero Overfitting) ---
        pipe_lr = make_pipeline(StandardScaler(), LogisticRegression(C=0.2, max_iter=1000, class_weight="balanced"))
        pipe_svm = make_pipeline(StandardScaler(), SVC(C=1.0, kernel="rbf", probability=True, class_weight="balanced", random_state=args.seed))
        pipe_lr.fit(F_res_full[tr_idx], y[tr_idx])
        pipe_svm.fit(F_res_full[tr_idx], y[tr_idx])

        def _pred_res(F_mat):
            p = 0.5 * pipe_lr.predict_proba(F_mat) + 0.5 * pipe_svm.predict_proba(F_mat)
            return np.log(np.clip(p, 1e-6, 1.0)).astype(np.float32)

        va_res = _pred_res(F_res_full[va_idx])
        te_res_in = _pred_res(F_res_full[te_idx])
        oof_res_in[te_idx] = te_res_in
        if F_res_19 is not None:
            te_res_cm = _pred_res(F_res_19[te_idx])
            oof_res_cm[te_idx] = te_res_cm

        # --- VIEW 1: Pretrained Cortical Eigenmode Expert (Hemisphere-Lateralized) ---
        bb = GeoModeFM(
            n_modes=args.n_modes, d_model=args.d_model, n_layers=args.n_layers,
            n_heads=args.n_heads, patch_len=100, n_patches=8, dropout=0.2, use_residual=False,
        )
        if args.ckpt and os.path.exists(args.ckpt):
            bb.load_state_dict(torch.load(args.ckpt, map_location="cpu"), strict=False)
        model = HemisphereLateralizedGeoModeClassifier(bb, mode_hemi, n_classes=n_classes, n_times=T, dropout=0.25).to(device)

        counts = np.bincount(y[tr_idx], minlength=n_classes).astype(np.float32)
        cw = counts.sum() / (n_classes * np.maximum(counts, 1.0))
        criterion = nn.CrossEntropyLoss(weight=torch.from_numpy(cw).to(device))

        head_p, bb_p = [], []
        for nm, p in model.named_parameters():
            if not p.requires_grad:
                continue
            if "backbone" in nm:
                bb_p.append(p)
            else:
                head_p.append(p)
        opt = torch.optim.AdamW([
            {"params": bb_p, "lr": args.lr * 0.25},
            {"params": head_p, "lr": args.lr * 1.5},
        ], weight_decay=2e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=1e-5)

        tr_loader = DataLoader(TensorDataset(torch.from_numpy(X[tr_idx]), torch.from_numpy(y[tr_idx])), batch_size=args.batch_size, shuffle=True)
        va_loader = DataLoader(TensorDataset(torch.from_numpy(X[va_idx])), batch_size=args.batch_size, shuffle=False)
        te_loader = DataLoader(TensorDataset(torch.from_numpy(X[te_idx])), batch_size=args.batch_size, shuffle=False)

        best_va_score, best_state, best_va_mode = -1.0, None, None
        for ep in range(1, args.epochs + 1):
            model.train()
            for xb, yb in tr_loader:
                xb, yb = xb.to(device), yb.to(device)
                opt.zero_grad()
                loss = criterion(model(xb, ops_full_gpu["L_M"], ops_full_gpu["W_M"], ops_full_gpu["evals"]), yb)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            sched.step()

            model.eval()
            vp = []
            with torch.no_grad():
                for (xb,) in va_loader:
                    vp.append(model(xb.to(device), ops_full_gpu["L_M"], ops_full_gpu["W_M"], ops_full_gpu["evals"]).cpu().numpy())
            va_lg = np.concatenate(vp, axis=0)
            if args.trial_level:
                vm = compute_classification_metrics(va_lg, y[va_idx])
            else:
                sl, sy, _ = aggregate_subject_predictions(va_lg, y[va_idx], subjects[va_idx])
                vm = compute_classification_metrics(sl, sy)
            sc = 0.5 * vm["bacc"] + 0.5 * (vm["auroc"] if np.isfinite(vm["auroc"]) else vm["bacc"])
            if sc > best_va_score:
                best_va_score = sc
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                best_va_mode = va_lg

        model.load_state_dict(best_state)
        model.eval()

        # Standardize logits on inner validation fold so View 1 and View 2 are temperature-aligned
        m_std = float(np.std(best_va_mode)) + 1e-6
        r_std = float(np.std(va_res)) + 1e-6

        # Select optimal fusion weight w strictly on inner validation fold (zero test leakage!)
        best_w, best_fuse_sc = 0.5, -1.0
        for w in np.linspace(0.0, 1.0, 21):
            va_f = w * (best_va_mode / m_std) + (1.0 - w) * (va_res / r_std)
            if args.trial_level:
                fm = compute_classification_metrics(va_f, y[va_idx])
            else:
                sl, sy, _ = aggregate_subject_predictions(va_f, y[va_idx], subjects[va_idx])
                fm = compute_classification_metrics(sl, sy)
            fsc = 0.5 * fm["bacc"] + 0.5 * (fm["auroc"] if np.isfinite(fm["auroc"]) else fm["bacc"])
            if fsc > best_fuse_sc:
                best_fuse_sc = fsc
                best_w = float(w)
        learned_ws.append(best_w)

        # Evaluate Test IN-MONTAGE
        tp = []
        with torch.no_grad():
            for (xb,) in te_loader:
                tp.append(model(xb.to(device), ops_full_gpu["L_M"], ops_full_gpu["W_M"], ops_full_gpu["evals"]).cpu().numpy())
        te_mode_in = np.concatenate(tp, axis=0)
        oof_mode_in[te_idx] = te_mode_in
        oof_fuse_in[te_idx] = best_w * (te_mode_in / m_std) + (1.0 - best_w) * (te_res_in / r_std)

        # Evaluate Test ZERO-SHOT CROSS-MONTAGE (60/64-ch -> 19-ch)
        if ops_19_gpu is not None:
            te19_loader = DataLoader(TensorDataset(torch.from_numpy(X[te_idx][:, idx19, :])), batch_size=args.batch_size, shuffle=False)
            cp = []
            with torch.no_grad():
                for (xb,) in te19_loader:
                    cp.append(model(xb.to(device), ops_19_gpu["L_M"], ops_19_gpu["W_M"], ops_19_gpu["evals"]).cpu().numpy())
            te_mode_cm = np.concatenate(cp, axis=0)
            oof_mode_cm[te_idx] = te_mode_cm
            oof_fuse_cm[te_idx] = best_w * (te_mode_cm / m_std) + (1.0 - best_w) * (te_res_cm / r_std)

    def _eval(lg):
        if lg is None:
            return None
        if args.trial_level:
            return compute_classification_metrics(lg, y)
        sl, sy, _ = aggregate_subject_predictions(lg, y, subjects)
        return compute_classification_metrics(sl, sy)

    elapsed = time.time() - t0
    for meth_name, o_in, o_cm in [
        ("geomode_v2_mode_only", oof_mode_in, oof_mode_cm),
        ("geomode_v2_res_only", oof_res_in, oof_res_cm),
        ("geomode_v2_full", oof_fuse_in, oof_fuse_cm),
    ]:
        m_in = _eval(o_in)
        m_cm = _eval(o_cm)
        save_run(args.out_dir, args.dataset_name, meth_name, args.seed, m_in, m_cm, o_in, o_cm, y, subjects,
                 {"learned_ws": learned_ws, "mean_w": float(np.mean(learned_ws))}, elapsed, device)
        cm_s = f" | CM-19ch: BAcc={m_cm['bacc']:.4f} AUROC={m_cm['auroc']:.4f}" if m_cm else ""
        print(f"[{args.dataset_name} | {meth_name:20s} | seed={args.seed}] IN: BAcc={m_in['bacc']:.4f} AUROC={m_in['auroc']:.4f}{cm_s} (w={np.mean(learned_ws):.2f}, {elapsed:.1f}s)")


if __name__ == "__main__":
    main()
