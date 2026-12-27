"""
Mechanistic Verification & Efficiency/Robustness Suite (Phase 2.3 — E5).

1. Zero-Shot Cross-Montage Dynamic EEG Super-Resolution (19-ch -> 45 unseen channels; 32-ch -> 32 unseen channels):
   Compares:
     - GeoMode-FM (VM-SSL): forward-projected L_out @ theta_tilde(t)
     - Static Analytical GBF (Wang et al., Nature BME 2026): L_out @ (W_in @ x_in(t))
     - MNE Spherical Spline Interpolation: S_interp @ x_in(t)
   Metrics: Held-out channel Pearson r (PCC), NRMSE, SNR (dB), 1-40 Hz log-PSD correlation,
            plus paired Wilcoxon / permutation p-values across held-out subjects.
2. Computational Efficiency & Scaling Audit (19, 32, 64, 128 channels):
   Measures parameter count, inference latency (ms/batch), and peak GPU VRAM for GeoMode-FM vs REVE-Style / LUNA-Style / CBraMod-Style.
"""

import os
import sys
import time
import json
import argparse
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.physics.cortical_eigenmodes import compute_montage_operators, compute_spherical_spline_operator
from src.models.geomode_fm import GeoModeFM
from src.models.baselines import REVEStyleFM, LUNAStyleFM, CBraModStyleFM
from src.data.prepare_datasets import STANDARD_19_CH
from src.eval.metrics_and_stats import compare_paired_methods


def compute_sr_metrics(pred: np.ndarray, target: np.ndarray, sfreq: float = 200.0):
    """
    pred, target: (N, C_out, T)
    Returns per-epoch mean PCC, NRMSE, SNR (dB), and log-PSD r across held-out channels.
    """
    # Zero-mean per channel
    p0 = pred - pred.mean(axis=-1, keepdims=True)
    t0 = target - target.mean(axis=-1, keepdims=True)
    num = np.sum(p0 * t0, axis=-1)
    den = np.sqrt(np.sum(p0 ** 2, axis=-1) * np.sum(t0 ** 2, axis=-1)) + 1e-8
    pcc = np.mean(num / den, axis=-1)  # (N,)

    err_pow = np.mean((pred - target) ** 2, axis=-1)
    sig_pow = np.mean(target ** 2, axis=-1) + 1e-8
    nrmse = np.mean(np.sqrt(err_pow / sig_pow), axis=-1)
    snr_db = np.mean(10.0 * np.log10(sig_pow / (err_pow + 1e-8)), axis=-1)

    # 1-40 Hz log-PSD correlation
    freqs = np.fft.rfftfreq(target.shape[-1], d=1.0 / sfreq)
    fmask = (freqs >= 1.0) & (freqs <= 40.0)
    pp = np.log1p(np.abs(np.fft.rfft(pred, axis=-1))[:, :, fmask])
    tp = np.log1p(np.abs(np.fft.rfft(target, axis=-1))[:, :, fmask])
    pp0 = pp - pp.mean(axis=-1, keepdims=True)
    tp0 = tp - tp.mean(axis=-1, keepdims=True)
    spec_r = np.mean(
        np.sum(pp0 * tp0, axis=-1) / (np.sqrt(np.sum(pp0 ** 2, axis=-1) * np.sum(tp0 ** 2, axis=-1)) + 1e-8),
        axis=-1,
    )
    return {"pcc": pcc, "nrmse": nrmse, "snr_db": snr_db, "spec_r": spec_r}


def eval_super_resolution(args, device):
    npz = np.load(args.sr_npz, allow_pickle=True)
    X = npz["X"].astype(np.float32)  # (N, C, 800)
    subjects = npz["subjects"]
    ch_names = list(npz["ch_names"])
    ch_to_idx = {c: i for i, c in enumerate(ch_names)}

    ops_full = compute_montage_operators(ch_names, args.eigen_cache, n_modes=args.n_modes, beta=args.beta)
    evals_gpu = torch.from_numpy(ops_full["evals"]).to(device)

    model = GeoModeFM(
        n_modes=args.n_modes, d_model=args.d_model, n_layers=args.n_layers,
        n_heads=args.n_heads, patch_len=100, n_patches=8, use_residual=True,
    ).to(device)
    model.load_state_dict(torch.load(args.ckpt, map_location="cpu"), strict=False)
    model.eval()

    # Two super-resolution regimes: 19-ch -> 45 unseen channels; 32-ch -> 32 unseen channels
    idx19 = sorted([ch_to_idx[c] for c in STANDARD_19_CH if c in ch_to_idx])
    rng = np.random.default_rng(42)
    rem_for_32 = [i for i in range(len(ch_names)) if i not in set(idx19)]
    idx32 = sorted(idx19 + rng.choice(rem_for_32, size=max(0, 32 - len(idx19)), replace=False).tolist())

    results = {}
    for regime_name, in_idx in [("19ch_to_64ch", idx19), ("32ch_to_64ch", idx32)]:
        out_idx = [i for i in range(len(ch_names)) if i not in set(in_idx)]
        in_names = [ch_names[i] for i in in_idx]
        out_names = [ch_names[i] for i in out_idx]

        ops_in = compute_montage_operators(in_names, args.eigen_cache, n_modes=args.n_modes, beta=args.beta)
        L_in = torch.from_numpy(ops_in["L_M"]).to(device)
        W_in = torch.from_numpy(ops_in["W_M"]).to(device)
        L_out = torch.from_numpy(ops_full["L_M"][out_idx]).to(device)
        S_spline = compute_spherical_spline_operator(in_names, out_names)  # (C_out, C_in)

        X_in = X[:, in_idx, :]
        X_out = X[:, out_idx, :]

        # Batched inference
        preds_geomode, preds_gbf = [], []
        bs = 64
        with torch.no_grad():
            for i in range(0, len(X_in), bs):
                xb = torch.from_numpy(X_in[i:i + bs]).to(device)
                theta_tilde, theta_static, _ = model.forward_ssl(xb, L_in, W_in, evals_gpu, mask_ratio=0.0)
                y_gm = torch.einsum("cs,bst->bct", L_out, theta_tilde).cpu().numpy()
                y_st = torch.einsum("cs,bst->bct", L_out, theta_static).cpu().numpy()
                preds_geomode.append(y_gm)
                preds_gbf.append(y_st)

        preds_geomode = np.concatenate(preds_geomode, axis=0)
        preds_gbf = np.concatenate(preds_gbf, axis=0)
        preds_spline = np.einsum("dc,bct->bdt", S_spline, X_in)

        m_gm = compute_sr_metrics(preds_geomode, X_out)
        m_gbf = compute_sr_metrics(preds_gbf, X_out)
        m_spl = compute_sr_metrics(preds_spline, X_out)

        # Subject-level paired statistical tests
        uniq_s = np.unique(subjects)
        subj_summary = {}
        for mkey in ["pcc", "nrmse", "snr_db", "spec_r"]:
            s_gm = np.array([m_gm[mkey][subjects == s].mean() for s in uniq_s])
            s_gbf = np.array([m_gbf[mkey][subjects == s].mean() for s in uniq_s])
            s_spl = np.array([m_spl[mkey][subjects == s].mean() for s in uniq_s])
            subj_summary[mkey] = {
                "geomode_mean": float(s_gm.mean()), "geomode_sd": float(s_gm.std(ddof=1)),
                "static_gbf_mean": float(s_gbf.mean()), "static_gbf_sd": float(s_gbf.std(ddof=1)),
                "spline_mean": float(s_spl.mean()), "spline_sd": float(s_spl.std(ddof=1)),
                "vs_static_gbf": compare_paired_methods(s_gm, s_gbf),
                "vs_spline": compare_paired_methods(s_gm, s_spl),
            }
        results[regime_name] = {"n_subjects": int(len(uniq_s)), "n_in": len(in_idx), "n_out": len(out_idx), "metrics": subj_summary}
        print(f"[SR:{regime_name}] PCC: GeoMode={subj_summary['pcc']['geomode_mean']:.4f} vs Static-GBF={subj_summary['pcc']['static_gbf_mean']:.4f} (p={subj_summary['pcc']['vs_static_gbf']['p_perm']:.4g}) vs Spline={subj_summary['pcc']['spline_mean']:.4f}")
        print(f"[SR:{regime_name}] NRMSE: GeoMode={subj_summary['nrmse']['geomode_mean']:.4f} vs Static-GBF={subj_summary['nrmse']['static_gbf_mean']:.4f} vs Spline={subj_summary['nrmse']['spline_mean']:.4f}")
    return results


def eval_efficiency_scaling(args, device):
    """Benchmark latency (ms) and peak GPU VRAM (MB) across C = 19, 32, 64, 128 channels."""
    models = {
        "geomode_fm": GeoModeFM(n_modes=args.n_modes, d_model=args.d_model, n_layers=args.n_layers, n_heads=args.n_heads).to(device).eval(),
        "reve_style": REVEStyleFM(d_model=args.d_model, n_layers=args.n_layers, n_heads=args.n_heads).to(device).eval(),
        "luna_style": LUNAStyleFM(d_model=args.d_model, n_layers=args.n_layers, n_heads=args.n_heads).to(device).eval(),
        "cbramod_style": CBraModStyleFM(d_model=args.d_model, n_layers=args.n_layers, n_heads=args.n_heads).to(device).eval(),
    }
    evals = torch.linspace(0.0, 10.0, args.n_modes, device=device)
    eff = {}
    for name, m in models.items():
        n_params = sum(p.numel() for p in m.parameters())
        eff[name] = {"n_params": int(n_params), "scaling": {}}
        for C in [19, 32, 64, 128]:
            xb = torch.randn(16, C, 800, device=device)
            coords = torch.randn(C, 3, device=device) * 0.08
            L_M = torch.randn(C, args.n_modes, device=device)
            W_M = torch.randn(args.n_modes, C, device=device)
            P_lobe = torch.softmax(torch.randn(10, C, device=device), dim=-1)
            torch.cuda.reset_peak_memory_stats(device)
            with torch.no_grad():
                for _ in range(3):
                    if name == "geomode_fm":
                        _ = m.extract_features(xb, L_M, W_M, P_lobe, evals)
                    else:
                        _ = m.extract_features(xb, coords)
                torch.cuda.synchronize(device)
                t0 = time.perf_counter()
                for _ in range(15):
                    if name == "geomode_fm":
                        _ = m.extract_features(xb, L_M, W_M, P_lobe, evals)
                    else:
                        _ = m.extract_features(xb, coords)
                torch.cuda.synchronize(device)
                dt_ms = (time.perf_counter() - t0) * 1000.0 / 15.0
                peak_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
            eff[name]["scaling"][str(C)] = {"latency_ms_b16": round(dt_ms, 2), "peak_vram_mb": round(peak_mb, 1)}
    return eff


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sr_npz", type=str, default="data/processed/physionet_sr_eval.npz")
    parser.add_argument("--eigen_cache", type=str, default="data/physics/fsaverage_eigenmodes.npz")
    parser.add_argument("--ckpt", type=str, required=True)
    parser.add_argument("--out_json", type=str, default="results/summary/mechanistic_eval.json")
    parser.add_argument("--n_modes", type=int, default=64)
    parser.add_argument("--beta", type=float, default=0.1)
    parser.add_argument("--d_model", type=int, default=192)
    parser.add_argument("--n_layers", type=int, default=6)
    parser.add_argument("--n_heads", type=int, default=6)
    parser.add_argument("--gpu", type=int, default=0)
    args = parser.parse_args()

    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    os.makedirs(os.path.dirname(args.out_json), exist_ok=True)
    sr_res = eval_super_resolution(args, device)
    eff_res = eval_efficiency_scaling(args, device)
    with open(args.out_json, "w") as f:
        json.dump({"super_resolution": sr_res, "efficiency": eff_res}, f, indent=2)
    print(f"Saved mechanistic & efficiency results to {args.out_json}")


if __name__ == "__main__":
    main()
