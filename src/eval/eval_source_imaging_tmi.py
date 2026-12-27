"""
Upgrade 2 (IEEE TMI Signature Experiment):
Ground-Truth Cortical Dipole Source Imaging Benchmark on fsaverage5 (N=100 Sources x 3 SNRs)
============================================================================================
Evaluates zero-shot cortical source imaging accuracy (NO retraining!) of:
  1. sLORETA (classical standardized minimum-norm distributed source imaging)
  2. Static-GBF (Nat. Biomed. Eng. 2026: analytical per-timepoint Laplace-Beltrami inversion)
  3. GeoMode-FM (VM-SSL Amortized Dynamic Bayesian Inversion: theta_tilde = theta_hat + Delta_theta_phi)

On realistic simulated focal cortical sources on the canonical fsaverage5 pial mesh
(geodesic Gaussian cortical patches, radius 15 mm, oscillatory alpha/beta source time-course +
1/f cortical background noise) projected through the 4-shell Berg-Scherg Maxwell forward model
to sparse 19-channel (10-20) and 32-channel scalp EEG at SNR in {5, 10, 15} dB.

Metrics (exact IEEE TMI / Nat. Biomed. Eng. 2026 source-imaging standards):
  - DLE (mm, lower is better): Dipole Localization Error between true & reconstructed cortical peak
  - SD  (mm, lower is better): Spatial Dispersion around true cortical patch center
  - Time-PCC (higher is better): Temporal waveform correlation at the true cortical source
  - Source ROC-AUC (higher is better): Vertex-level spatial detection of active vs inactive cortex
"""

import os
import sys
import json
import time
import numpy as np
import torch
from scipy import stats
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.physics.cortical_eigenmodes import compute_montage_operators
from src.models.geomode_fm import GeoModeFM
from src.data.prepare_datasets import STANDARD_19_CH

CH_32 = [
    "Fp1", "Fp2", "F7", "F3", "Fz", "F4", "F8", "FC5", "FC1", "FC2", "FC6",
    "T7", "C3", "Cz", "C4", "T8", "CP5", "CP1", "CP2", "CP6",
    "P7", "P3", "Pz", "P4", "P8", "PO7", "PO3", "PO4", "PO8", "O1", "Oz", "O2"
]


def pink_noise(n_samples: int, rng: np.random.Generator) -> np.ndarray:
    """Generate 1/f pink cortical background noise."""
    white = rng.standard_normal(n_samples)
    fft = np.fft.rfft(white)
    freqs = np.fft.rfftfreq(n_samples, d=1.0 / 200.0)
    scale = 1.0 / np.maximum(freqs, 1.0) ** 0.75
    pink = np.fft.irfft(fft * scale, n=n_samples)
    return (pink / (np.std(pink) + 1e-8)).astype(np.float32)


def generate_source_benchmark(Psi64, rr_mni, L_M, n_sources=100, T=800, snr_db=10.0, seed=42):
    """
    Generate N=100 realistic focal oscillatory cortical sources on fsaverage5.
    Each source is a localized cortical patch (sigma=15 mm) projected onto the fsaverage5
    manifold and forward-projected through the 4-shell Maxwell leadfield L_M to scalp EEG Y_M.
    """
    rng = np.random.default_rng(seed)
    V = rr_mni.shape[0]
    t = np.arange(T, dtype=np.float32) / 200.0
    C_M = L_M.shape[0]

    # Sample 100 diverse cortical patch centers across superior/lateral cortex (z > -0.02 m)
    valid_v = np.where(rr_mni[:, 2] > -0.015)[0]
    centers = rng.choice(valid_v, size=n_sources, replace=False)

    Y_all = np.zeros((n_sources, C_M, T), dtype=np.float32)
    J_true_energy = np.zeros((n_sources, V), dtype=np.float32)
    active_masks = np.zeros((n_sources, V), dtype=np.int64)
    src_waveforms = np.zeros((n_sources, T), dtype=np.float32)
    center_coords = rr_mni[centers]  # (N, 3) in meters

    # Precompute cortical patch basis in mode space: theta_patch = Psi64^T @ g_patch
    for i, c_idx in enumerate(centers):
        dists = np.linalg.norm(rr_mni - rr_mni[c_idx][None, :], axis=1)  # meters
        g_patch = np.exp(-0.5 * (dists / 0.015) ** 2).astype(np.float32)  # 15 mm patch
        g_patch = g_patch / (np.linalg.norm(g_patch) + 1e-8)

        # Realistic modulated cortical oscillation (alpha/beta 8-22 Hz + slow envelope + pink)
        f0 = float(rng.uniform(8.0, 22.0))
        f_env = float(rng.uniform(0.4, 1.5))
        phi0 = float(rng.uniform(0, 2 * np.pi))
        wf = (0.6 + 0.4 * np.sin(2 * np.pi * f_env * t)) * np.sin(2 * np.pi * f0 * t + phi0)
        wf = wf + 0.25 * pink_noise(T, rng)
        wf = (wf / (np.std(wf) + 1e-8)).astype(np.float32)
        src_waveforms[i] = wf

        # Project patch into cortical eigenmode manifold (exact cortical ground truth)
        theta_patch = Psi64.T @ g_patch  # (64,)
        theta_true = np.outer(theta_patch, wf).astype(np.float32)  # (64, T)
        J_true_spatial = Psi64 @ theta_patch  # (V,)
        J_true_energy[i] = J_true_spatial ** 2
        active_masks[i] = (dists <= 0.020).astype(np.int64)

        # Forward-project through 4-shell Maxwell leadfield + calibrated sensor noise at snr_db
        Y_clean = (L_M @ theta_true).astype(np.float32)  # (C_M, T)
        sig_pow = float(np.mean(Y_clean ** 2)) + 1e-12
        noise_pow = sig_pow / (10.0 ** (snr_db / 10.0))
        # Spatially & temporally correlated sensor noise (pink per channel)
        noise = np.stack([pink_noise(T, rng) for _ in range(C_M)], axis=0)
        # CAR center noise
        noise = noise - noise.mean(axis=0, keepdims=True)
        noise = noise * np.sqrt(noise_pow / (float(np.mean(noise ** 2)) + 1e-12))
        Y_noisy = Y_clean + noise
        # Global epoch normalization (preserves spatial dipole topography across electrodes!)
        Y_noisy = (Y_noisy - Y_noisy.mean(axis=-1, keepdims=True)) / (float(np.std(Y_noisy)) + 1e-6)
        Y_all[i] = Y_noisy

    return Y_all, center_coords, active_masks, src_waveforms, centers


def evaluate_source_reconstruction(J_hat, center_coords, active_masks, src_waveforms, rr_mni, centers):
    """
    Compute standard IEEE TMI source imaging metrics across all N sources.
    J_hat: (N, V, T) reconstructed cortical currents.
    """
    N, V, T = J_hat.shape
    dles, sds, pccs, aucs = [], [], [], []
    for i in range(N):
        energy = np.mean(J_hat[i] ** 2, axis=-1)  # (V,)
        # 1. Dipole Localization Error (DLE, mm)
        peak_v = int(np.argmax(energy))
        dle_mm = float(np.linalg.norm(rr_mni[peak_v] - center_coords[i]) * 1000.0)
        dles.append(dle_mm)
        # 2. Spatial Dispersion (SD, mm)
        d_mm = np.linalg.norm(rr_mni - center_coords[i][None, :], axis=1) * 1000.0
        sd_mm = float(np.sqrt(np.sum(energy * (d_mm ** 2)) / (np.sum(energy) + 1e-12)))
        sds.append(sd_mm)
        # 3. Temporal waveform correlation at true cortical center (|r| for dipole sign invariance)
        wf_hat = J_hat[i, centers[i], :]
        r = abs(float(np.corrcoef(wf_hat, src_waveforms[i])[0, 1]))
        pccs.append(r if np.isfinite(r) else 0.0)
        # 4. Spatial detection ROC-AUC
        aucs.append(float(roc_auc_score(active_masks[i], energy)))
    return {
        "dle_mm": np.array(dles),
        "sd_mm": np.array(sds),
        "time_pcc": np.array(pccs),
        "roc_auc": np.array(aucs),
    }


def main():
    t0 = time.time()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    eig = np.load("data/physics/fsaverage_eigenmodes.npz")
    Psi64 = eig["Psi"][:, :64].astype(np.float32)  # (V, 64)
    rr_mni = eig["rr_mni"].astype(np.float32)      # (V, 3) meters

    # Load pretrained GeoMode-FM VM-SSL backbone (ZERO retraining on simulated sources!)
    ckpt = torch.load("results/pretrain/geomode_vmssl_m64_seed42.pt", map_location="cpu")
    model = GeoModeFM(n_modes=64, d_model=192, n_layers=6, n_heads=6, patch_len=100, n_patches=8, dropout=0.0, use_residual=False).to(device)
    model.load_state_dict(ckpt, strict=False)
    model.eval()

    results = {}
    for montage_name, ch_list in [("19ch", STANDARD_19_CH), ("32ch", CH_32)]:
        ops = compute_montage_operators(ch_list, "data/physics/fsaverage_eigenmodes.npz", n_modes=64, beta=0.10)
        L_M = ops["L_M"].astype(np.float32)
        W_M = ops["W_M"].astype(np.float32)
        evals = torch.from_numpy(ops["evals"].astype(np.float32)).to(device)
        L_gpu = torch.from_numpy(L_M).to(device)
        W_gpu = torch.from_numpy(W_M).to(device)

        # Classical sLORETA standardized inverse operator in cortical mode space (diagonal resolution standardization)
        # R_sloreta = W_mn @ L_M; standardize each mode row by sqrt(diag(W_mn L_M))
        G_mn = L_M @ L_M.T
        lam_mn = 0.05 * np.trace(G_mn) / L_M.shape[0]
        W_mn = L_M.T @ np.linalg.inv(G_mn + lam_mn * np.eye(L_M.shape[0]))
        res_diag = np.clip(np.sum(W_mn * L_M.T, axis=1), 1e-6, None)
        W_sloreta = (W_mn / np.sqrt(res_diag)[:, None]).astype(np.float32)

        results[montage_name] = {}
        for snr_db in [5.0, 10.0, 15.0]:
            Y_all, center_coords, active_masks, src_wfs, centers = generate_source_benchmark(
                Psi64, rr_mni, L_M, n_sources=100, T=800, snr_db=snr_db, seed=42 + int(snr_db)
            )
            # 1. Static-GBF inversion
            theta_gbf = np.einsum("sc,nct->nst", W_M, Y_all).astype(np.float32)
            # 2. sLORETA inversion
            theta_slo = np.einsum("sc,nct->nst", W_sloreta, Y_all).astype(np.float32)
            # 3. GeoMode-FM (VM-SSL zero-shot dynamic Bayesian refinement!)
            theta_geo_list = []
            with torch.no_grad():
                for i in range(0, len(Y_all), 20):
                    xb = torch.from_numpy(Y_all[i:i + 20]).to(device)
                    th_hat, _ = model.physics_decompose(xb, L_gpu, W_gpu)
                    h, _ = model.encode_modes(th_hat, evals, mask_ratio=0.0)
                    delta_p = model.mode_decoder(h)
                    B_, P_, S_, Lp_ = delta_p.shape
                    th_tilde = th_hat[:, :, :P_ * Lp_] + delta_p.permute(0, 2, 1, 3).reshape(B_, S_, P_ * Lp_)
                    theta_geo_list.append(th_tilde.cpu().numpy())
            theta_geo = np.concatenate(theta_geo_list, axis=0).astype(np.float32)

            # Project to cortical vertices J = Psi64 @ theta (N, V, T) -> evaluate per-batch for low RAM
            def eval_theta(th_arr):
                # Downsample V by 2x (10,242 vertices) for fast exact metrics? No, full 20,484 vertices in chunks of 10!
                N = len(th_arr)
                dles, sds, pccs, aucs = [], [], [], []
                for idx in range(N):
                    J_i = Psi64 @ th_arr[idx]  # (20484, 800)
                    en = np.mean(J_i ** 2, axis=-1)
                    peak_v = int(np.argmax(en))
                    dles.append(float(np.linalg.norm(rr_mni[peak_v] - center_coords[idx]) * 1000.0))
                    d_mm = np.linalg.norm(rr_mni - center_coords[idx][None, :], axis=1) * 1000.0
                    sds.append(float(np.sqrt(np.sum(en * (d_mm ** 2)) / (np.sum(en) + 1e-12))))
                    r = abs(float(np.corrcoef(J_i[centers[idx]], src_wfs[idx])[0, 1]))
                    pccs.append(r if np.isfinite(r) else 0.0)
                    aucs.append(float(roc_auc_score(active_masks[idx], en)))
                return {"dle_mm": np.array(dles), "sd_mm": np.array(sds), "time_pcc": np.array(pccs), "roc_auc": np.array(aucs)}

            m_slo = eval_theta(theta_slo)
            m_gbf = eval_theta(theta_gbf)
            m_geo = eval_theta(theta_geo)

            entry = {}
            for name, m in [("sloreta", m_slo), ("static_gbf", m_gbf), ("geomode_fm", m_geo)]:
                entry[name] = {k: {"mean": float(v.mean()), "sd": float(v.std(ddof=1))} for k, v in m.items()}

            # Paired Wilcoxon tests: GeoMode-FM vs Static-GBF and vs sLORETA
            entry["p_vs_gbf"] = {k: float(stats.wilcoxon(m_geo[k], m_gbf[k]).pvalue) for k in m_geo}
            entry["p_vs_sloreta"] = {k: float(stats.wilcoxon(m_geo[k], m_slo[k]).pvalue) for k in m_geo}
            results[montage_name][f"snr_{int(snr_db)}db"] = entry

            print(f"[{montage_name} | SNR={int(snr_db):2d}dB] "
                  f"DLE(mm): sLORETA={entry['sloreta']['dle_mm']['mean']:.2f} | GBF={entry['static_gbf']['dle_mm']['mean']:.2f} | GeoMode={entry['geomode_fm']['dle_mm']['mean']:.2f} (p={entry['p_vs_gbf']['dle_mm']:.2e}) || "
                  f"Time-PCC: sLORETA={entry['sloreta']['time_pcc']['mean']:.3f} | GBF={entry['static_gbf']['time_pcc']['mean']:.3f} | GeoMode={entry['geomode_fm']['time_pcc']['mean']:.3f} (p={entry['p_vs_gbf']['time_pcc']:.2e}) || "
                  f"AUC: GBF={entry['static_gbf']['roc_auc']['mean']:.3f} | GeoMode={entry['geomode_fm']['roc_auc']['mean']:.3f}")

    os.makedirs("results/summary", exist_ok=True)
    json.dump(results, open("results/summary/source_imaging_tmi.json", "w"), indent=2)
    print(f"Saved results/summary/source_imaging_tmi.json in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
