"""
GeoMode-FM v3: High-Resolution Cortical Eigenmodes (S=128, beta=0.03) +
Uncertainty-Aware Per-Sample Decoupled Gating + Cortical Attribution Extraction (Round 3).

Simultaneously logs exact leak-free 5-fold metrics for:
  - geomode_v3_mode_only    (View 1: S=128 Hemisphere-Lateralized Cortical Expert)
  - geomode_v3_res_only     (View 2: 20-Parcel Montage-Agnostic Residual Spectral Expert)
  - geomode_v3_static_w     (Decoupled Fusion with static inner-val w, gamma=0)
  - geomode_v3_uncert_gate  (Decoupled Fusion with Uncertainty-Aware Per-Sample Gating alpha(x))

Also saves per-mode input-gradient cortical attributions `mode_attributions` (S,) on seed 42
for direct projection onto the fsaverage5 cortical surface (Psi @ mode_attributions).
"""

import os
import sys
import time
import json
import argparse
import platform
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.pipeline import make_pipeline

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.physics.cortical_eigenmodes import compute_montage_operators
from src.models.geomode_fm import GeoModeFM
from src.data.prepare_datasets import STANDARD_19_CH
from src.train_downstream import get_subject_stratified_folds, to_gpu_ops
from src.train_geomode_v2 import (
    set_seed,
    compute_20parcel_projector,
    extract_montage_agnostic_residual_features,
    HemisphereLateralizedGeoModeClassifier,
    get_mode_hemisphere_labels,
    save_run,
)
from src.eval.metrics_and_stats import aggregate_subject_predictions, compute_classification_metrics


def normalized_predictive_entropy(logits: np.ndarray) -> np.ndarray:
    """Compute normalized Shannon entropy u(x) in [0, 1] per sample from temperature-scaled logits."""
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    probs = np.exp(shifted)
    probs = probs / np.sum(probs, axis=1, keepdims=True)
    K = probs.shape[1]
    ent = -np.sum(probs * np.log(np.clip(probs, 1e-12, 1.0)), axis=1)
    return (ent / (np.log(K) + 1e-12)).astype(np.float32)


def uncertainty_gated_fusion(z1: np.ndarray, z2: np.ndarray, w0: float, gamma: float):
    """
    Zero-entanglement per-sample uncertainty-aware logit fusion:
      alpha(x) = w0 * exp(-gamma * u1(x)) / [w0 * exp(-gamma * u1(x)) + (1 - w0) * exp(-gamma * u2(x))]
      z_final(x) = alpha(x) * z1(x) + (1 - alpha(x)) * z2(x)
    Reduces exactly to static scalar fusion w0 when gamma = 0.
    """
    if gamma <= 1e-8:
        alpha = np.full((len(z1), 1), w0, dtype=np.float32)
    else:
        u1 = normalized_predictive_entropy(z1)
        u2 = normalized_predictive_entropy(z2)
        a1 = w0 * np.exp(-gamma * u1)
        a2 = (1.0 - w0) * np.exp(-gamma * u2)
        alpha = (a1 / (a1 + a2 + 1e-12))[:, None].astype(np.float32)
    return alpha * z1 + (1.0 - alpha) * z2, alpha.squeeze(-1)


def compute_cortical_mode_attribution(model, X_te, ops_gpu, device, batch_size=32):
    """
    Compute mean |d logit_pred / d theta_hat| across test epochs to obtain
    anatomically interpretable cortical eigenmode sensitivity vector (S,).
    """
    model.eval()
    attr_sum = None
    n_tot = 0
    for i in range(0, len(X_te), batch_size):
        xb = torch.from_numpy(X_te[i:i + batch_size]).to(device)
        with torch.enable_grad():
            theta_hat, _ = model.backbone.physics_decompose(xb, ops_gpu["L_M"], ops_gpu["W_M"])
            theta_hat = theta_hat.detach().requires_grad_(True)
            h, _ = model.backbone.encode_modes(theta_hat, ops_gpu["evals"], mask_ratio=0.0)
            scores = model.pool_q(h).squeeze(-1)
            s_lh = scores.masked_fill(model.lh_mask.view(1, 1, -1) < 0.5, -1e9)
            s_rh = scores.masked_fill(model.rh_mask.view(1, 1, -1) < 0.5, -1e9)
            z_lh = torch.sum(h * torch.softmax(s_lh, dim=-1).unsqueeze(-1), dim=2)
            z_rh = torch.sum(h * torch.softmax(s_rh, dim=-1).unsqueeze(-1), dim=2)
            z_cat = torch.cat([z_lh, z_rh, z_lh - z_rh], dim=-1)
            w_t = torch.softmax(model.time_q(z_cat), dim=1)
            z_dyn = torch.sum(z_cat * w_t, dim=1)
            psd = torch.abs(torch.fft.rfft(theta_hat, dim=-1)) ** 2
            bp = torch.log1p(torch.einsum("bsf,kf->bsk", psd, model.band_masks)).flatten(1)
            z_spec = model.spec_head(bp)
            logits = model.head(torch.cat([z_dyn, z_spec], dim=-1))
            # Attribution for predicted class margin
            top_logits = logits.max(dim=1).values.sum()
            grad_th = torch.autograd.grad(top_logits, theta_hat)[0]  # (B, S, T)
            # Mean absolute sensitivity per mode
            m_attr = grad_th.abs().mean(dim=-1).sum(dim=0).detach().cpu().numpy()  # (S,)
        attr_sum = m_attr if attr_sum is None else (attr_sum + m_attr)
        n_tot += len(xb)
    return (attr_sum / max(1, n_tot)).astype(np.float32)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_name", type=str, required=True)
    parser.add_argument("--data_npz", type=str, required=True)
    parser.add_argument("--eigen_cache", type=str, default="data/physics/fsaverage_eigenmodes.npz")
    parser.add_argument("--ckpt", type=str, default="results/pretrain/geomode_vmssl_m128_seed42.pt")
    parser.add_argument("--out_dir", type=str, default="results/runs")
    parser.add_argument("--n_modes", type=int, default=128)
    parser.add_argument("--beta", type=float, default=0.03)
    parser.add_argument("--d_model", type=int, default=192)
    parser.add_argument("--n_layers", type=int, default=6)
    parser.add_argument("--n_heads", type=int, default=6)
    parser.add_argument("--epochs", type=int, default=18)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--trial_level", action="store_true")
    parser.add_argument("--eval_cross_montage", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--prefix", default="geomode_v3")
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

    # Full-montage S=128, beta=0.03 physics operators + 20-parcel residual projector
    ops_full = compute_montage_operators(ch_names, args.eigen_cache, n_modes=args.n_modes, beta=args.beta)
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
            ops_19 = compute_montage_operators(names19, args.eigen_cache, n_modes=args.n_modes, beta=args.beta)
            ops_19_gpu = to_gpu_ops(ops_19, device)
            P20_19 = compute_20parcel_projector(names19, args.eigen_cache)
            F_res_19 = extract_montage_agnostic_residual_features(X[:, idx19, :], ops_19["L_M"], ops_19["W_M"], P20_19)

    oof_mode_in = np.zeros((N, n_classes), dtype=np.float32)
    oof_res_in = np.zeros((N, n_classes), dtype=np.float32)
    oof_stat_in = np.zeros((N, n_classes), dtype=np.float32)
    oof_gate_in = np.zeros((N, n_classes), dtype=np.float32)

    oof_mode_cm = np.zeros((N, n_classes), dtype=np.float32) if ops_19_gpu is not None else None
    oof_res_cm = np.zeros((N, n_classes), dtype=np.float32) if ops_19_gpu is not None else None
    oof_stat_cm = np.zeros((N, n_classes), dtype=np.float32) if ops_19_gpu is not None else None
    oof_gate_cm = np.zeros((N, n_classes), dtype=np.float32) if ops_19_gpu is not None else None

    learned_static_ws, learned_gate_params = [], []
    fold_attributions = []

    for f_idx, (tr_idx, va_idx, te_idx) in enumerate(folds):
        set_seed(args.seed * 100 + f_idx)

        # --- VIEW 2: Montage-Agnostic 20-Parcel Spectral-Residual Expert ---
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

        # --- VIEW 1: S=128 Pretrained Cortical Eigenmode Expert ---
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
            (bb_p if "backbone" in nm else head_p).append(p)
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

        # Extract real cortical eigenmode attributions on seed 42
        if args.seed == 42:
            fold_attributions.append(compute_cortical_mode_attribution(model, X[te_idx], ops_full_gpu, device, batch_size=args.batch_size))

        # Standardize logits on inner validation fold
        m_std = float(np.std(best_va_mode)) + 1e-6
        r_std = float(np.std(va_res)) + 1e-6
        va_m_n = best_va_mode / m_std
        va_r_n = va_res / r_std

        def _val_score(z_va):
            if args.trial_level:
                fm = compute_classification_metrics(z_va, y[va_idx])
            else:
                sl, sy, _ = aggregate_subject_predictions(z_va, y[va_idx], subjects[va_idx])
                fm = compute_classification_metrics(sl, sy)
            return 0.5 * fm["bacc"] + 0.5 * (fm["auroc"] if np.isfinite(fm["auroc"]) else fm["bacc"])

        # 1. Static scalar w0 (gamma = 0)
        best_w_stat, best_sc_stat = 0.5, -1.0
        for w0 in np.linspace(0.0, 1.0, 21):
            zf, _ = uncertainty_gated_fusion(va_m_n, va_r_n, float(w0), 0.0)
            sc = _val_score(zf)
            if sc > best_sc_stat:
                best_sc_stat, best_w_stat = sc, float(w0)
        learned_static_ws.append(best_w_stat)

        # 2. Uncertainty-Aware Per-Sample Dynamic Gating (w0, gamma) strictly on inner val!
        best_w_g, best_gam, best_sc_g = best_w_stat, 0.0, best_sc_stat
        for w0 in np.linspace(0.1, 0.9, 9):
            for gam in [0.5, 1.0, 2.0, 4.0, 6.0]:
                zf, _ = uncertainty_gated_fusion(va_m_n, va_r_n, float(w0), float(gam))
                sc = _val_score(zf)
                if sc > best_sc_g:
                    best_sc_g, best_w_g, best_gam = sc, float(w0), float(gam)
        learned_gate_params.append({"w0": best_w_g, "gamma": best_gam})

        # Evaluate Test IN-MONTAGE
        tp = []
        with torch.no_grad():
            for (xb,) in te_loader:
                tp.append(model(xb.to(device), ops_full_gpu["L_M"], ops_full_gpu["W_M"], ops_full_gpu["evals"]).cpu().numpy())
        te_mode_in = np.concatenate(tp, axis=0)
        oof_mode_in[te_idx] = te_mode_in
        oof_stat_in[te_idx], _ = uncertainty_gated_fusion(te_mode_in / m_std, te_res_in / r_std, best_w_stat, 0.0)
        oof_gate_in[te_idx], _ = uncertainty_gated_fusion(te_mode_in / m_std, te_res_in / r_std, best_w_g, best_gam)

        # Evaluate Test ZERO-SHOT CROSS-MONTAGE (60/64-ch -> 19-ch)
        if ops_19_gpu is not None:
            te19_loader = DataLoader(TensorDataset(torch.from_numpy(X[te_idx][:, idx19, :])), batch_size=args.batch_size, shuffle=False)
            cp = []
            with torch.no_grad():
                for (xb,) in te19_loader:
                    cp.append(model(xb.to(device), ops_19_gpu["L_M"], ops_19_gpu["W_M"], ops_19_gpu["evals"]).cpu().numpy())
            te_mode_cm = np.concatenate(cp, axis=0)
            oof_mode_cm[te_idx] = te_mode_cm
            oof_stat_cm[te_idx], _ = uncertainty_gated_fusion(te_mode_cm / m_std, te_res_cm / r_std, best_w_stat, 0.0)
            oof_gate_cm[te_idx], _ = uncertainty_gated_fusion(te_mode_cm / m_std, te_res_cm / r_std, best_w_g, best_gam)

    if fold_attributions:
        os.makedirs("results/summary/attributions", exist_ok=True)
        mean_attr = np.mean(np.stack(fold_attributions, axis=0), axis=0)
        np.save(f"results/summary/attributions/{args.dataset_name}_m{args.n_modes}_attr.npy", mean_attr)

    def _eval(lg):
        if lg is None:
            return None
        if args.trial_level:
            return compute_classification_metrics(lg, y)
        sl, sy, _ = aggregate_subject_predictions(lg, y, subjects)
        return compute_classification_metrics(sl, sy)

    elapsed = time.time() - t0
    for meth_name, o_in, o_cm in [
        (f"{args.prefix}_mode_only", oof_mode_in, oof_mode_cm),
        (f"{args.prefix}_res_only", oof_res_in, oof_res_cm),
        (f"{args.prefix}_static_w", oof_stat_in, oof_stat_cm),
        (f"{args.prefix}_uncert_gate", oof_gate_in, oof_gate_cm),
    ]:
        m_in = _eval(o_in)
        m_cm = _eval(o_cm)
        save_run(args.out_dir, args.dataset_name, meth_name, args.seed, m_in, m_cm, o_in, o_cm, y, subjects,
                 {"n_modes": args.n_modes, "beta": args.beta, "static_ws": learned_static_ws, "gate_params": learned_gate_params},
                 elapsed, device)
        cm_s = f" | CM-19ch: BAcc={m_cm['bacc']:.4f} AUROC={m_cm['auroc']:.4f}" if m_cm else ""
        print(f"[{args.dataset_name} | {meth_name:22s} | seed={args.seed}] IN: BAcc={m_in['bacc']:.4f} AUROC={m_in['auroc']:.4f}{cm_s} ({elapsed:.1f}s)")


if __name__ == "__main__":
    main()
