"""
Downstream Evaluation & Cross-Montage Zero-Shot Transfer Script (Phase 2.3 — E2, E3, E4).

Guarantees:
  - Strict subject-stratified 5-fold CV (all epochs of a subject strictly in one fold)
  - Automated anti-leakage assertions on every fold
  - Inner validation split carved strictly from training subjects (never touches test fold!)
  - Evaluates both IN-MONTAGE performance and ZERO-SHOT CROSS-MONTAGE (64-ch -> 19-ch) transfer
  - Supports GeoMode-FM (full & ablations), classical PSD+LR/SVM, EEGNet, Static-GBF, sLORETA-ROI,
    and parameter-matched REVE-Style / LUNA-Style / CBraMod-Style FMs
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
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.pipeline import make_pipeline

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.physics.cortical_eigenmodes import compute_montage_operators
from src.models.geomode_fm import GeoModeFM, GeoModeClassifier
from src.models.baselines import (
    extract_scalp_psd_features,
    EEGNet,
    SpectralSourceMLP,
    REVEStyleFM,
    LUNAStyleFM,
    CBraModStyleFM,
    SensorFMClassifier,
)
from src.data.prepare_datasets import STANDARD_19_CH
from src.eval.metrics_and_stats import aggregate_subject_predictions, compute_classification_metrics


def set_seed(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_subject_stratified_folds(subjects: np.ndarray, y: np.ndarray, n_splits: int = 5, seed: int = 42, trial_level: bool = False):
    """
    Create strictly subject-disjoint stratified folds.
    Returns list of (tr_idx, va_idx, te_idx) epoch index arrays with anti-leakage assertions.
    """
    uniq_s = np.unique(subjects)
    if trial_level:
        # For Motor Imagery where every subject has both classes, split subjects evenly across 5 folds
        rng = np.random.default_rng(seed)
        perm = rng.permutation(uniq_s)
        fold_subjs = np.array_split(perm, n_splits)
        folds = []
        for f in range(n_splits):
            te_s = set(fold_subjs[f].tolist())
            rem_s = [s for i, grp in enumerate(fold_subjs) if i != f for s in grp.tolist()]
            n_va = max(1, int(0.15 * len(rem_s)))
            va_s = set(rem_s[:n_va])
            tr_s = set(rem_s[n_va:])
            assert len(tr_s & va_s) == 0 and len(tr_s & te_s) == 0 and len(va_s & te_s) == 0
            tr_idx = np.where(np.isin(subjects, list(tr_s)))[0]
            va_idx = np.where(np.isin(subjects, list(va_s)))[0]
            te_idx = np.where(np.isin(subjects, list(te_s)))[0]
            folds.append((tr_idx, va_idx, te_idx))
        return folds

    # Clinical subject-level stratification
    s_labels = []
    for s in uniq_s:
        m = (subjects == s)
        vals, cnts = np.unique(y[m], return_counts=True)
        s_labels.append(vals[np.argmax(cnts)])
    s_labels = np.asarray(s_labels, dtype=np.int64)

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    folds = []
    for trval_si, te_si in skf.split(uniq_s, s_labels):
        te_s = set(uniq_s[te_si].tolist())
        # Inner stratified split for validation (20% of train-val subjects)
        inner_skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed + 1)
        tr_rel, va_rel = next(inner_skf.split(uniq_s[trval_si], s_labels[trval_si]))
        tr_s = set(uniq_s[trval_si[tr_rel]].tolist())
        va_s = set(uniq_s[trval_si[va_rel]].tolist())

        # Hard Anti-Leakage Assertion
        assert len(tr_s & va_s) == 0, "LEAKAGE: train & val subjects overlap!"
        assert len(tr_s & te_s) == 0, "LEAKAGE: train & test subjects overlap!"
        assert len(va_s & te_s) == 0, "LEAKAGE: val & test subjects overlap!"

        tr_idx = np.where(np.isin(subjects, list(tr_s)))[0]
        va_idx = np.where(np.isin(subjects, list(va_s)))[0]
        te_idx = np.where(np.isin(subjects, list(te_s)))[0]
        folds.append((tr_idx, va_idx, te_idx))
    return folds


def run_classical_psd_baseline(X, y, subjects, folds, n_classes, clf_type="lr", trial_level=False):
    """Run leak-free Scalp Welch PSD + LR or RBF-SVM baseline."""
    feats = extract_scalp_psd_features(X, sfreq=200.0)
    oof_logits = np.zeros((len(y), n_classes), dtype=np.float32)

    for tr_idx, va_idx, te_idx in folds:
        tr_all = np.concatenate([tr_idx, va_idx])
        if clf_type == "lr":
            pipe = make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=1000, class_weight="balanced"))
        else:
            pipe = make_pipeline(StandardScaler(), SVC(C=1.0, kernel="rbf", probability=True, class_weight="balanced", random_state=42))
        pipe.fit(feats[tr_all], y[tr_all])
        probs = pipe.predict_proba(feats[te_idx])
        oof_logits[te_idx] = np.log(np.clip(probs, 1e-6, 1.0))

    if trial_level:
        return compute_classification_metrics(oof_logits, y), oof_logits
    s_logits, s_y, _ = aggregate_subject_predictions(oof_logits, y, subjects)
    return compute_classification_metrics(s_logits, s_y), oof_logits


def build_neural_model(args, n_channels, n_times, n_classes, device):
    if args.method.startswith("geomode"):
        use_res = (args.method in ("geomode_full", "geomode_no_ssl", "geomode_res_only"))
        res_only = (args.method == "geomode_res_only")
        bb = GeoModeFM(
            n_modes=args.n_modes, d_model=args.d_model, n_layers=args.n_layers,
            n_heads=args.n_heads, patch_len=100, n_patches=8,
            dropout=args.dropout, use_residual=use_res, residual_only=res_only,
        )
        if args.ckpt and args.method not in ("geomode_no_ssl", "geomode_res_only"):
            sd = torch.load(args.ckpt, map_location="cpu")
            bb.load_state_dict(sd, strict=False)
        return GeoModeClassifier(bb, n_classes=n_classes, dropout=args.dropout).to(device)

    elif args.method == "static_gbf":
        return SpectralSourceMLP(n_sources=args.n_modes, n_classes=n_classes, n_times=n_times, dropout=args.dropout).to(device)

    elif args.method == "sloreta_roi":
        return SpectralSourceMLP(n_sources=10, n_classes=n_classes, n_times=n_times, dropout=args.dropout).to(device)

    elif args.method == "eegnet":
        return EEGNet(n_channels=n_channels, n_times=n_times, n_classes=n_classes, dropout=args.dropout).to(device)

    elif args.method in ("reve_style", "luna_style", "cbramod_style"):
        if args.method == "reve_style":
            bb = REVEStyleFM(d_model=args.d_model, n_layers=args.n_layers, n_heads=args.n_heads, dropout=args.dropout)
        elif args.method == "luna_style":
            bb = LUNAStyleFM(d_model=args.d_model, n_layers=args.n_layers, n_heads=args.n_heads, dropout=args.dropout)
        else:
            bb = CBraModStyleFM(d_model=args.d_model, n_layers=args.n_layers, n_heads=args.n_heads, dropout=args.dropout)
        if args.ckpt:
            sd = torch.load(args.ckpt, map_location="cpu")
            bb.load_state_dict(sd, strict=False)
        return SensorFMClassifier(bb, n_classes=n_classes, dropout=args.dropout).to(device)

    raise ValueError(f"Unknown method: {args.method}")


def forward_model(model, method, xb, ops_gpu):
    if method.startswith("geomode"):
        return model(xb, ops_gpu["L_M"], ops_gpu["W_M"], ops_gpu["P_lobe"], ops_gpu["evals"])
    elif method == "static_gbf":
        return model(xb, ops_gpu["W_M"])
    elif method == "sloreta_roi":
        return model(xb, ops_gpu["W_sloreta"])
    elif method == "eegnet":
        return model(xb)
    else:
        return model(xb, ops_gpu["ch_coords"])


def to_gpu_ops(ops, device):
    return {
        k: torch.from_numpy(v).to(device)
        for k, v in ops.items()
        if isinstance(v, np.ndarray)
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_name", type=str, required=True)
    parser.add_argument("--data_npz", type=str, required=True)
    parser.add_argument("--eigen_cache", type=str, default="data/physics/fsaverage_eigenmodes.npz")
    parser.add_argument("--method", type=str, required=True, choices=[
        "geomode_full", "geomode_no_res", "geomode_no_ssl", "geomode_res_only",
        "static_gbf", "sloreta_roi", "eegnet", "psd_lr", "psd_svm",
        "reve_style", "luna_style", "cbramod_style",
    ])
    parser.add_argument("--ckpt", type=str, default="")
    parser.add_argument("--out_dir", type=str, default="results/runs")
    parser.add_argument("--n_modes", type=int, default=64)
    parser.add_argument("--d_model", type=int, default=192)
    parser.add_argument("--n_layers", type=int, default=6)
    parser.add_argument("--n_heads", type=int, default=6)
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--trial_level", action="store_true")
    parser.add_argument("--eval_cross_montage", action="store_true",
                        help="Also evaluate zero-shot 64-ch -> 19-ch transfer on test folds")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--amp", action="store_true", help="Enable FP16 mixed precision for 2-3x Tensor Core speedup")
    parser.add_argument("--skip_existing", action="store_true", help="Skip if (dataset, method, seed) already completed")
    args = parser.parse_args()

    if args.skip_existing:
        import glob
        existing = glob.glob(os.path.join(args.out_dir, f"*_{args.dataset_name}_{args.method}_seed{args.seed}", "metrics.json"))
        if existing:
            print(f"[Skip] {args.dataset_name} | {args.method} | seed={args.seed} already exists.")
            return

    set_seed(args.seed)
    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")

    ts = time.strftime("%Y%m%d_%H%M%S")
    run_dir = os.path.join(args.out_dir, f"{ts}_{args.dataset_name}_{args.method}_seed{args.seed}")
    os.makedirs(run_dir, exist_ok=True)
    with open(os.path.join(run_dir, "config.yaml"), "w") as f:
        yaml.safe_dump(vars(args), f)

    npz = np.load(args.data_npz, allow_pickle=True)
    X = npz["X"].astype(np.float32)  # (N, C, T)
    y = npz["y"].astype(np.int64)
    subjects = npz["subjects"]
    ch_names = list(npz["ch_names"])
    n_classes = int(len(np.unique(y)))
    N, C, T = X.shape

    folds = get_subject_stratified_folds(subjects, y, n_splits=5, seed=args.seed, trial_level=args.trial_level)
    t0 = time.time()

    # Classical baselines (montage-bound -> cannot do zero-shot 64->19ch transfer)
    if args.method in ("psd_lr", "psd_svm"):
        clf_type = "lr" if args.method == "psd_lr" else "svm"
        metrics_in, oof_in = run_classical_psd_baseline(X, y, subjects, folds, n_classes, clf_type=clf_type, trial_level=args.trial_level)
        out = {
            "dataset": args.dataset_name,
            "method": args.method,
            "seed": args.seed,
            "n_subjects": int(len(np.unique(subjects))),
            "n_epochs": int(N),
            "in_montage": metrics_in,
            "cross_montage_19ch": None,  # montage-bound
            "elapsed_sec": time.time() - t0,
        }
        with open(os.path.join(run_dir, "metrics.json"), "w") as f:
            json.dump(out, f, indent=2)
        np.savez_compressed(os.path.join(run_dir, "raw_predictions.npz"), oof_logits_in=oof_in, y=y, subjects=subjects)
        print(f"[{args.dataset_name} | {args.method} | seed={args.seed}] IN: BAcc={metrics_in['bacc']:.4f} AUROC={metrics_in['auroc']:.4f}")
        return

    # Physics operators for full montage
    ops_full = compute_montage_operators(ch_names, args.eigen_cache, n_modes=args.n_modes, beta=0.1)
    ops_full_gpu = to_gpu_ops(ops_full, device)

    # Optional 19-ch subset operators for ZERO-SHOT cross-montage transfer
    idx19 = None
    ops_19_gpu = None
    if args.eval_cross_montage and C > 19 and args.method != "eegnet":
        ch_to_idx = {c: i for i, c in enumerate(ch_names)}
        idx19 = [ch_to_idx[c] for c in STANDARD_19_CH if c in ch_to_idx]
        if len(idx19) >= 16:
            names19 = [ch_names[i] for i in idx19]
            ops_19 = compute_montage_operators(names19, args.eigen_cache, n_modes=args.n_modes, beta=0.1)
            ops_19_gpu = to_gpu_ops(ops_19, device)

    oof_logits_in = np.zeros((N, n_classes), dtype=np.float32)
    oof_logits_cm = np.zeros((N, n_classes), dtype=np.float32) if ops_19_gpu is not None else None
    fold_metrics_in, fold_metrics_cm = [], []
    mode_importances = []

    for f_idx, (tr_idx, va_idx, te_idx) in enumerate(folds):
        set_seed(args.seed * 100 + f_idx)
        model = build_neural_model(args, C, T, n_classes, device)

        # Class-balanced cross-entropy weights computed STRICTLY on training fold
        counts = np.bincount(y[tr_idx], minlength=n_classes).astype(np.float32)
        cw = (counts.sum() / (n_classes * np.maximum(counts, 1.0)))
        criterion = nn.CrossEntropyLoss(weight=torch.from_numpy(cw).to(device))

        # Differential LR: slightly smaller LR for pretrained backbone, full LR for head/residual
        if args.ckpt and args.method in ("geomode_full", "geomode_no_res", "reve_style", "luna_style", "cbramod_style"):
            head_params, bb_params = [], []
            for name, p in model.named_parameters():
                if not p.requires_grad:
                    continue
                if "head" in name or "res_encoder" in name or "fusion_gate" in name or "fused_norm" in name:
                    head_params.append(p)
                else:
                    bb_params.append(p)
            opt = torch.optim.AdamW([
                {"params": bb_params, "lr": args.lr * 0.3},
                {"params": head_params, "lr": args.lr * 1.5},
            ], weight_decay=1e-2)
        else:
            opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)

        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=1e-5)

        tr_loader = DataLoader(TensorDataset(torch.from_numpy(X[tr_idx]), torch.from_numpy(y[tr_idx])),
                               batch_size=args.batch_size, shuffle=True, drop_last=False)
        va_loader = DataLoader(TensorDataset(torch.from_numpy(X[va_idx]), torch.from_numpy(y[va_idx])),
                               batch_size=args.batch_size, shuffle=False)
        te_loader = DataLoader(TensorDataset(torch.from_numpy(X[te_idx]), torch.from_numpy(y[te_idx])),
                               batch_size=args.batch_size, shuffle=False)

        best_va_score = -1.0
        best_state = None
        scaler = torch.cuda.amp.GradScaler(enabled=(args.amp and torch.cuda.is_available()))
        for ep in range(1, args.epochs + 1):
            model.train()
            for xb, yb in tr_loader:
                xb, yb = xb.to(device), yb.to(device)
                opt.zero_grad()
                with torch.cuda.amp.autocast(enabled=(args.amp and torch.cuda.is_available())):
                    logits = forward_model(model, args.method, xb, ops_full_gpu)
                    loss = criterion(logits, yb)
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
            sched.step()

            # Inner validation selection (never touches test fold!)
            model.eval()
            va_preds = []
            with torch.no_grad(), torch.cuda.amp.autocast(enabled=(args.amp and torch.cuda.is_available())):
                for xb, _ in va_loader:
                    va_preds.append(forward_model(model, args.method, xb.to(device), ops_full_gpu).float().cpu().numpy())
            va_logits = np.concatenate(va_preds, axis=0)
            if args.trial_level:
                va_m = compute_classification_metrics(va_logits, y[va_idx])
            else:
                sl, sy, _ = aggregate_subject_predictions(va_logits, y[va_idx], subjects[va_idx])
                va_m = compute_classification_metrics(sl, sy)
            va_score = 0.5 * va_m["bacc"] + 0.5 * (va_m["auroc"] if np.isfinite(va_m["auroc"]) else va_m["bacc"])
            if va_score > best_va_score:
                best_va_score = va_score
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        model.load_state_dict(best_state)
        model.eval()

        # Test IN-MONTAGE
        te_preds = []
        with torch.no_grad():
            for xb, _ in te_loader:
                xb_gpu = xb.to(device)
                if args.method == "geomode_full":
                    lg, m_imp = model(xb_gpu, ops_full_gpu["L_M"], ops_full_gpu["W_M"], ops_full_gpu["P_lobe"], ops_full_gpu["evals"], return_mode_weights=True)
                    te_preds.append(lg.cpu().numpy())
                    mode_importances.append(m_imp.cpu().numpy())
                else:
                    te_preds.append(forward_model(model, args.method, xb_gpu, ops_full_gpu).cpu().numpy())
        te_logits = np.concatenate(te_preds, axis=0)
        oof_logits_in[te_idx] = te_logits
        if args.trial_level:
            fold_metrics_in.append(compute_classification_metrics(te_logits, y[te_idx]))
        else:
            sl, sy, _ = aggregate_subject_predictions(te_logits, y[te_idx], subjects[te_idx])
            fold_metrics_in.append(compute_classification_metrics(sl, sy))

        # Test ZERO-SHOT CROSS-MONTAGE (64-ch -> 19-ch, zero retraining!)
        if ops_19_gpu is not None:
            X_te19 = X[te_idx][:, idx19, :]
            te19_loader = DataLoader(TensorDataset(torch.from_numpy(X_te19)), batch_size=args.batch_size, shuffle=False)
            cm_preds = []
            with torch.no_grad():
                for (xb,) in te19_loader:
                    cm_preds.append(forward_model(model, args.method, xb.to(device), ops_19_gpu).cpu().numpy())
            cm_logits = np.concatenate(cm_preds, axis=0)
            oof_logits_cm[te_idx] = cm_logits
            if args.trial_level:
                fold_metrics_cm.append(compute_classification_metrics(cm_logits, y[te_idx]))
            else:
                sl, sy, _ = aggregate_subject_predictions(cm_logits, y[te_idx], subjects[te_idx])
                fold_metrics_cm.append(compute_classification_metrics(sl, sy))

    if args.trial_level:
        metrics_in = compute_classification_metrics(oof_logits_in, y)
        metrics_cm = compute_classification_metrics(oof_logits_cm, y) if oof_logits_cm is not None else None
    else:
        sl, sy, _ = aggregate_subject_predictions(oof_logits_in, y, subjects)
        metrics_in = compute_classification_metrics(sl, sy)
        if oof_logits_cm is not None:
            sl_cm, sy_cm, _ = aggregate_subject_predictions(oof_logits_cm, y, subjects)
            metrics_cm = compute_classification_metrics(sl_cm, sy_cm)
        else:
            metrics_cm = None

    out = {
        "dataset": args.dataset_name,
        "method": args.method,
        "seed": args.seed,
        "n_subjects": int(len(np.unique(subjects))),
        "n_epochs": int(N),
        "n_channels": int(C),
        "in_montage": metrics_in,
        "cross_montage_19ch": metrics_cm,
        "fold_metrics_in": fold_metrics_in,
        "fold_metrics_cm": fold_metrics_cm,
        "elapsed_sec": time.time() - t0,
    }
    with open(os.path.join(run_dir, "metrics.json"), "w") as f:
        json.dump(out, f, indent=2)
    with open(os.path.join(run_dir, "provenance.json"), "w") as f:
        json.dump({
            "timestamp": ts,
            "device": torch.cuda.get_device_name(device) if torch.cuda.is_available() else "cpu",
            "python": platform.python_version(),
            "torch": torch.__version__,
            "ckpt": args.ckpt,
        }, f, indent=2)

    save_dict = {"oof_logits_in": oof_logits_in, "y": y, "subjects": subjects}
    if oof_logits_cm is not None:
        save_dict["oof_logits_cm"] = oof_logits_cm
    if mode_importances:
        save_dict["mode_importances"] = np.concatenate(mode_importances, axis=0)
    np.savez_compressed(os.path.join(run_dir, "raw_predictions.npz"), **save_dict)

    cm_str = f" | CM-19ch: BAcc={metrics_cm['bacc']:.4f} AUROC={metrics_cm['auroc']:.4f}" if metrics_cm else ""
    print(f"[{args.dataset_name} | {args.method} | seed={args.seed}] IN: BAcc={metrics_in['bacc']:.4f} AUROC={metrics_in['auroc']:.4f}{cm_str} ({time.time()-t0:.1f}s)")


if __name__ == "__main__":
    main()
