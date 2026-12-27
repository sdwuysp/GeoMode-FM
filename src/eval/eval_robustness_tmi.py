import os, sys, json, time
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import roc_auc_score, balanced_accuracy_score
import mne

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.train_geomode_v4 import (
    FocalCorticalParcelNet, compute_exact_leadfield_parcel_operator, get_eigenmodes
)
from src.models.baselines import EEGNet
from src.train_downstream import get_subject_stratified_folds
from src.train_geomode_v2 import set_seed

def compute_jittered_parcel_operator(ch_names, jitter_mm=0.0, seed=42, reg=0.05):
    eig = get_eigenmodes()
    rr = eig["rr_mni"]
    hemi = eig["hemi_idx"]
    montage = mne.channels.make_standard_montage("standard_1005")
    pos_dict = montage.get_positions()["ch_pos"]
    pos_lower = {k.lower(): v for k, v in pos_dict.items()}
    rng = np.random.default_rng(seed)
    ch_pos = {}
    for ch in ch_names:
        c_clean = ch.strip().rstrip(".")
        p = pos_dict[c_clean] if c_clean in pos_dict else pos_lower.get(c_clean.lower(), pos_dict["Cz"])
        p = np.array(p, dtype=np.float64)
        if jitter_mm > 0.0:
            p = p + rng.normal(0.0, jitter_mm / 1000.0, size=3)
        ch_pos[ch] = p

    info = mne.create_info(ch_names=list(ch_names), sfreq=200.0, ch_types="eeg")
    info.set_montage(mne.channels.make_dig_montage(ch_pos=ch_pos, coord_frame="head"))

    parcel_rr = []
    for h in (0, 1):
        idx_h = np.where(hemi == h)[0]
        y_h = rr[idx_h, 1]
        y_qs = np.quantile(y_h, [0.0, 0.25, 0.50, 0.75, 1.0])
        for iy in range(4):
            idx_y = idx_h[(y_h >= y_qs[iy]) & (y_h <= y_qs[iy + 1] + 1e-9)]
            z_med = np.median(rr[idx_y, 2])
            for iz in (0, 1):
                idx_yz = idx_y[rr[idx_y, 2] <= z_med] if iz == 0 else idx_y[rr[idx_y, 2] > z_med]
                if len(idx_yz) < 4: idx_yz = idx_y
                x_med = np.median(np.abs(rr[idx_yz, 0]))
                for ix in (0, 1):
                    idx_p = idx_yz[np.abs(rr[idx_yz, 0]) <= x_med] if ix == 0 else idx_yz[np.abs(rr[idx_yz, 0]) > x_med]
                    if len(idx_p) == 0: idx_p = idx_yz
                    parcel_rr.append(rr[idx_p].mean(axis=0))
    parcel_rr = np.asarray(parcel_rr, dtype=np.float64)
    r_elec = np.array([ch_pos[c] for c in ch_names])
    r0 = np.array([0.0, 0.0, 0.04])
    rad = float(np.median(np.linalg.norm(r_elec - r0, axis=1)))
    sphere = mne.make_sphere_model(r0=r0, head_radius=rad,
                                   relative_radii=(0.82, 0.85, 0.92, 1.0),
                                   sigmas=(0.33, 1.0, 0.0042, 0.33), verbose=False)
    d_vec = parcel_rr - r0[None, :]
    d_norm = np.linalg.norm(d_vec, axis=1, keepdims=True) + 1e-8
    max_r = 0.78 * rad
    parcel_rr_in = np.where(d_norm > max_r, r0[None, :] + d_vec * (max_r / d_norm), parcel_rr)
    parcel_nn = (d_vec / d_norm).astype(np.float64)
    src = mne.setup_volume_source_space(pos={"rr": parcel_rr_in, "nn": parcel_nn}, verbose=False)
    fwd = mne.make_forward_solution(info, trans=None, src=src, bem=sphere, meg=False, eeg=True, verbose=False)
    fwd_fixed = mne.convert_forward_solution(fwd, force_fixed=True, use_cps=False, verbose=False)
    L_parc = fwd_fixed["sol"]["data"]
    C_M = L_parc.shape[0]
    H_car = np.eye(C_M) - np.ones((C_M, C_M)) / C_M
    L_parc = H_car @ L_parc
    L_parc = L_parc / (np.linalg.norm(L_parc, axis=0, keepdims=True) + 1e-8)
    gram = L_parc @ L_parc.T
    alpha = reg * (np.trace(gram) / max(C_M, 1) + 1e-8)
    G_K = L_parc.T @ np.linalg.inv(gram + alpha * np.eye(C_M))
    G_K = G_K / (np.linalg.norm(G_K, axis=1, keepdims=True) + 1e-8)
    return G_K.astype(np.float32)

def znorm_epoch(Z):
    return (Z - Z.mean(axis=-1, keepdims=True)) / (Z.std(axis=-1, keepdims=True) + 1e-6)

def train_model(model, X_tr, y_tr, X_va, y_va, device, epochs=35, lr=1e-3, bs=64):
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    crit = nn.CrossEntropyLoss()
    dl = DataLoader(TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(y_tr)), batch_size=bs, shuffle=True)
    best_auc, best_sd = -1.0, None
    for ep in range(epochs):
        model.train()
        for xb, yb in dl:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            loss = crit(model(xb), yb)
            loss.backward()
            opt.step()
        sched.step()
        model.eval()
        with torch.no_grad():
            lg = model(torch.from_numpy(X_va).to(device)).cpu().numpy()
        p = np.exp(lg[:, 1] - np.logaddexp(lg[:, 0], lg[:, 1]))
        auc = roc_auc_score(y_va, p)
        if auc > best_auc:
            best_auc = auc
            best_sd = {k: v.cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_sd)
    model.eval()
    return model

def eval_logits(model, X_te, device):
    model.eval()
    with torch.no_grad():
        return model(torch.from_numpy(X_te.astype(np.float32)).to(device)).cpu().numpy()

def main():
    t0 = time.time()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    data = np.load("data/processed/physionet_mi_eval.npz", allow_pickle=True)
    X = data["X"].astype(np.float32)
    y = data["y"].astype(np.int64)
    subjects = data["subjects"]
    ch_names = [str(c) for c in data["ch_names"]]
    C = len(ch_names)

    G32_full = compute_exact_leadfield_parcel_operator(ch_names, n_parcels_per_hemi=16, reg=0.05)
    Z_full = znorm_epoch(np.einsum("kc,nct->nkt", G32_full, X).astype(np.float32))

    drop_rates = [0.0, 0.10, 0.25, 0.50]
    jitter_mms = [0.0, 3.0, 5.0, 10.0]
    snrs = [None, 15.0, 10.0, 5.0, 0.0]
    n_draws = 3

    drop_ops = {r: [] for r in drop_rates}
    for r in drop_rates:
        for d in range(n_draws if r > 0 else 1):
            rng = np.random.default_rng(1000 + int(r*100) + d)
            n_keep = max(8, int(round(C * (1.0 - r))))
            keep_idx = np.sort(rng.choice(C, size=n_keep, replace=False))
            keep_ch = [ch_names[i] for i in keep_idx]
            G_sub = compute_exact_leadfield_parcel_operator(keep_ch, n_parcels_per_hemi=16, reg=0.05)
            drop_ops[r].append((keep_idx, G_sub))

    jitter_ops = {jm: [] for jm in jitter_mms}
    for jm in jitter_mms:
        for d in range(n_draws if jm > 0 else 1):
            G_jit = compute_jittered_parcel_operator(ch_names, jitter_mm=jm, seed=2000 + int(jm*10) + d)
            jitter_ops[jm].append(G_jit)

    set_seed(42)
    folds = get_subject_stratified_folds(subjects, y, n_splits=5, seed=42)

    oof_drop_geo = {r: [np.zeros((len(y), 2), dtype=np.float32) for _ in drop_ops[r]] for r in drop_rates}
    oof_drop_eeg = {r: [np.zeros((len(y), 2), dtype=np.float32) for _ in drop_ops[r]] for r in drop_rates}
    oof_snr_geo = {str(s): np.zeros((len(y), 2), dtype=np.float32) for s in snrs}
    oof_snr_eeg = {str(s): np.zeros((len(y), 2), dtype=np.float32) for s in snrs}
    oof_jit_geo = {jm: [np.zeros((len(y), 2), dtype=np.float32) for _ in jitter_ops[jm]] for jm in jitter_mms}

    for fold_idx, (in_tr, in_va, te_idx) in enumerate(folds):

        set_seed(42 + fold_idx)
        m_geo = FocalCorticalParcelNet(n_parcels=32, n_classes=2).to(device)
        m_geo = train_model(m_geo, Z_full[in_tr], y[in_tr], Z_full[in_va], y[in_va], device, epochs=35)

        set_seed(42 + fold_idx)
        m_eeg = EEGNet(n_channels=C, n_classes=2, n_times=X.shape[-1]).to(device)
        m_eeg = train_model(m_eeg, X[in_tr], y[in_tr], X[in_va], y[in_va], device, epochs=35)

        X_te = X[te_idx]
        for r in drop_rates:
            for d_i, (keep_idx, G_sub) in enumerate(drop_ops[r]):
                Z_te_sub = znorm_epoch(np.einsum("kc,nct->nkt", G_sub, X_te[:, keep_idx, :]).astype(np.float32))
                oof_drop_geo[r][d_i][te_idx] = eval_logits(m_geo, Z_te_sub, device)
                X_te_zero = np.zeros_like(X_te)
                X_te_zero[:, keep_idx, :] = X_te[:, keep_idx, :]
                oof_drop_eeg[r][d_i][te_idx] = eval_logits(m_eeg, X_te_zero, device)

        rng_n = np.random.default_rng(3000 + fold_idx)
        sig_std = np.std(X_te, axis=(1, 2), keepdims=True) + 1e-6
        for s in snrs:
            if s is None:
                X_noisy = X_te
            else:
                n_std = sig_std / (10.0 ** (s / 20.0))
                X_noisy = X_te + rng_n.normal(0.0, 1.0, size=X_te.shape).astype(np.float32) * n_std
            Z_noisy = znorm_epoch(np.einsum("kc,nct->nkt", G32_full, X_noisy).astype(np.float32))
            oof_snr_geo[str(s)][te_idx] = eval_logits(m_geo, Z_noisy, device)
            oof_snr_eeg[str(s)][te_idx] = eval_logits(m_eeg, X_noisy, device)

        for jm in jitter_mms:
            for d_i, G_jit in enumerate(jitter_ops[jm]):
                Z_jit = znorm_epoch(np.einsum("kc,nct->nkt", G_jit, X_te).astype(np.float32))
                oof_jit_geo[jm][d_i][te_idx] = eval_logits(m_geo, Z_jit, device)

    def score_lg(lg):
        p = np.exp(lg[:, 1] - np.logaddexp(lg[:, 0], lg[:, 1]))
        return float(roc_auc_score(y, p)), float(balanced_accuracy_score(y, lg.argmax(axis=1)))

    res = {"dropout": {}, "noise_snr": {}, "electrode_jitter": {}}
    print("=== 1. ELECTRODE DROPOUT (ZERO-SHOT) ===")
    for r in drop_rates:
        g_aucs = [score_lg(lg)[0] for lg in oof_drop_geo[r]]
        e_aucs = [score_lg(lg)[0] for lg in oof_drop_eeg[r]]
        res["dropout"][str(r)] = {
            "geomode_v4_auroc_mean": float(np.mean(g_aucs)), "geomode_v4_auroc_sd": float(np.std(g_aucs)),
            "eegnet_auroc_mean": float(np.mean(e_aucs)), "eegnet_auroc_sd": float(np.std(e_aucs)),
        }
        print(f"  drop {int(r*100):2d}%: GeoMode-FM v4={np.mean(g_aucs):.3f}±{np.std(g_aucs):.3f} | EEGNet={np.mean(e_aucs):.3f}±{np.std(e_aucs):.3f}")

    print("=== 2. ADDITIVE SENSOR NOISE (ZERO-SHOT) ===")
    for s in snrs:
        g_a, g_b = score_lg(oof_snr_geo[str(s)])
        e_a, e_b = score_lg(oof_snr_eeg[str(s)])
        res["noise_snr"][str(s)] = {"geomode_v4_auroc": g_a, "geomode_v4_bacc": g_b, "eegnet_auroc": e_a, "eegnet_bacc": e_b}
        print(f"  SNR={str(s):>4s} dB: GeoMode-FM v4={g_a:.3f} | EEGNet={e_a:.3f}")

    print("=== 3. 3D ELECTRODE MISREGISTRATION JITTER (ZERO-SHOT) ===")
    for jm in jitter_mms:
        g_aucs = [score_lg(lg)[0] for lg in oof_jit_geo[jm]]
        res["electrode_jitter"][str(jm)] = {"geomode_v4_auroc_mean": float(np.mean(g_aucs)), "geomode_v4_auroc_sd": float(np.std(g_aucs))}
        print(f"  jitter {jm:4.1f} mm: GeoMode-FM v4={np.mean(g_aucs):.3f}±{np.std(g_aucs):.3f}")

    with open("results/summary/robustness_tmi.json", "w") as f:
        json.dump(res, f, indent=2)
    print(f"Done robustness suite in {time.time()-t0:.1f}s")

if __name__ == "__main__":
    main()
