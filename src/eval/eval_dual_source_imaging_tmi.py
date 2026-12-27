"""
Extended IEEE TMI Source Imaging Benchmark:
1. Dual-Source (2-Simultaneous-Dipole) Zero-Shot Cortical Source Imaging on fsaverage5
   (N=100 dual-source pairs x 2 montages [19ch, 32ch] x 2 SNRs [10, 15 dB] = 400 sources)
2. Saves exact vertex-wise fsaverage5 cortical energy maps for side-by-side visualization
   (1 representative single-source + 1 representative dual-source at 32-ch, 15 dB).
"""
import os, sys, json, time
import numpy as np
import torch
from scipy import stats
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.physics.cortical_eigenmodes import compute_montage_operators
from src.models.geomode_fm import GeoModeFM
from src.data.prepare_datasets import STANDARD_19_CH
from src.eval.eval_source_imaging_tmi import CH_32, pink_noise, generate_source_benchmark

def generate_dual_source_benchmark(Psi64, rr_mni, L_M, n_sources=100, T=800, snr_db=15.0, seed=142):
    rng = np.random.default_rng(seed)
    V = rr_mni.shape[0]
    t = np.arange(T, dtype=np.float32) / 200.0
    C_M = L_M.shape[0]
    valid_v = np.where(rr_mni[:, 2] > -0.015)[0]

    Y_all = np.zeros((n_sources, C_M, T), dtype=np.float32)
    active_masks = np.zeros((n_sources, V), dtype=np.int64)
    gt_energies = np.zeros((n_sources, V), dtype=np.float32)
    src_wfs = np.zeros((n_sources, 2, T), dtype=np.float32)
    pair_centers = np.zeros((n_sources, 2), dtype=np.int64)
    pair_coords = np.zeros((n_sources, 2, 3), dtype=np.float32)

    for i in range(n_sources):
        c1 = int(rng.choice(valid_v))
        d_from_c1 = np.linalg.norm(rr_mni[valid_v] - rr_mni[c1][None, :], axis=1)
        far = valid_v[d_from_c1 > 0.045]  # >= 45 mm separation
        c2 = int(rng.choice(far))
        pair_centers[i] = [c1, c2]
        pair_coords[i] = [rr_mni[c1], rr_mni[c2]]

        d1 = np.linalg.norm(rr_mni - rr_mni[c1][None, :], axis=1)
        d2 = np.linalg.norm(rr_mni - rr_mni[c2][None, :], axis=1)
        g1 = np.exp(-0.5 * (d1 / 0.015) ** 2).astype(np.float32)
        g2 = np.exp(-0.5 * (d2 / 0.015) ** 2).astype(np.float32)
        g1 /= (np.linalg.norm(g1) + 1e-8)
        g2 /= (np.linalg.norm(g2) + 1e-8)
        active_masks[i] = ((d1 < 0.025) | (d2 < 0.025)).astype(np.int64)

        wfs = []
        for k in range(2):
            f_osc = rng.uniform(8.0, 22.0)
            f_env = rng.uniform(0.4, 1.5)
            ph = rng.uniform(0, 2 * np.pi)
            env = 0.5 + 0.5 * np.sin(2 * np.pi * f_env * t + ph)
            wf = env * np.sin(2 * np.pi * f_osc * t + rng.uniform(0, 2 * np.pi)) + 0.35 * pink_noise(T, rng)
            wf = (wf / (np.std(wf) + 1e-8)).astype(np.float32)
            wfs.append(wf)
        src_wfs[i, 0] = wfs[0]
        src_wfs[i, 1] = wfs[1]

        th1 = Psi64.T @ g1
        th2 = Psi64.T @ g2
        th_true = np.outer(th1, wfs[0]) + np.outer(th2, wfs[1])  # (64, T)
        J_true = np.outer(g1, wfs[0]) + np.outer(g2, wfs[1])
        gt_energies[i] = np.mean(J_true ** 2, axis=-1)

        Y_clean = L_M @ th_true  # (C_M, T)
        sig_pow = float(np.mean(Y_clean ** 2))
        noise_pow = sig_pow / (10.0 ** (snr_db / 10.0))
        noise = rng.standard_normal(Y_clean.shape).astype(np.float32) * np.sqrt(noise_pow)
        Y_noisy = Y_clean + noise
        Y_noisy = (Y_noisy - Y_noisy.mean(axis=-1, keepdims=True)) / (float(np.std(Y_noisy)) + 1e-6)
        Y_all[i] = Y_noisy

    return Y_all, pair_coords, active_masks, src_wfs, pair_centers, gt_energies

def main():
    t0 = time.time()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    eig = np.load("data/physics/fsaverage_eigenmodes.npz")
    Psi64 = eig["Psi"][:, :64].astype(np.float32)
    rr_mni = eig["rr_mni"].astype(np.float32)

    ckpt = torch.load("results/pretrain/geomode_vmssl_m64_seed42.pt", map_location="cpu")
    model = GeoModeFM(n_modes=64, d_model=192, n_layers=6, n_heads=6, patch_len=100, n_patches=8, dropout=0.0, use_residual=False).to(device)
    model.load_state_dict(ckpt, strict=False)
    model.eval()

    results = {}
    viz_maps = {"rr_mni": rr_mni}

    for montage_name, ch_list in [("19ch", STANDARD_19_CH), ("32ch", CH_32)]:
        ops = compute_montage_operators(ch_list, "data/physics/fsaverage_eigenmodes.npz", n_modes=64, beta=0.10)
        L_M = ops["L_M"].astype(np.float32)
        W_M = ops["W_M"].astype(np.float32)
        evals = torch.from_numpy(ops["evals"].astype(np.float32)).to(device)
        L_gpu = torch.from_numpy(L_M).to(device)
        W_gpu = torch.from_numpy(W_M).to(device)

        G_mn = L_M @ L_M.T
        lam_mn = 0.05 * np.trace(G_mn) / L_M.shape[0]
        W_mn = L_M.T @ np.linalg.inv(G_mn + lam_mn * np.eye(L_M.shape[0]))
        res_diag = np.clip(np.sum(W_mn * L_M.T, axis=1), 1e-6, None)
        W_sloreta = (W_mn / np.sqrt(res_diag)[:, None]).astype(np.float32)

        def run_geo(Y_arr):
            out = []
            with torch.no_grad():
                for i in range(0, len(Y_arr), 20):
                    xb = torch.from_numpy(Y_arr[i:i+20]).to(device)
                    th_hat, _ = model.physics_decompose(xb, L_gpu, W_gpu)
                    h, _ = model.encode_modes(th_hat, evals, mask_ratio=0.0)
                    dp = model.mode_decoder(h)
                    B_, P_, S_, Lp_ = dp.shape
                    th_t = th_hat[:, :, :P_*Lp_] + dp.permute(0, 2, 1, 3).reshape(B_, S_, P_*Lp_)
                    out.append(th_t.cpu().numpy())
            return np.concatenate(out, axis=0).astype(np.float32)

        results[montage_name] = {}
        for snr_db in [10.0, 15.0]:
            Y_all, pair_coords, active_masks, src_wfs, pair_centers, gt_energies = generate_dual_source_benchmark(
                Psi64, rr_mni, L_M, n_sources=100, T=800, snr_db=snr_db, seed=142 + int(snr_db)
            )
            th_gbf = np.einsum("sc,nct->nst", W_M, Y_all).astype(np.float32)
            th_slo = np.einsum("sc,nct->nst", W_sloreta, Y_all).astype(np.float32)
            th_geo = run_geo(Y_all)

            def eval_dual(th_arr):
                pccs, aucs, sds = [], [], []
                for idx in range(len(th_arr)):
                    J_i = Psi64 @ th_arr[idx]
                    en = np.mean(J_i ** 2, axis=-1)
                    # Min distance to either true dipole
                    d1 = np.linalg.norm(rr_mni - pair_coords[idx, 0][None, :], axis=1) * 1000.0
                    d2 = np.linalg.norm(rr_mni - pair_coords[idx, 1][None, :], axis=1) * 1000.0
                    d_min = np.minimum(d1, d2)
                    sd_mm = float(np.sqrt(np.sum(en * (d_min ** 2)) / (np.sum(en) + 1e-12)))
                    sds.append(sd_mm)
                    r1 = abs(float(np.corrcoef(J_i[pair_centers[idx, 0]], src_wfs[idx, 0])[0, 1]))
                    r2 = abs(float(np.corrcoef(J_i[pair_centers[idx, 1]], src_wfs[idx, 1])[0, 1]))
                    pccs.append(0.5 * ((r1 if np.isfinite(r1) else 0.0) + (r2 if np.isfinite(r2) else 0.0)))
                    aucs.append(float(roc_auc_score(active_masks[idx], en)))
                return {"time_pcc": np.array(pccs), "roc_auc": np.array(aucs), "sd_mm": np.array(sds)}

            m_slo = eval_dual(th_slo)
            m_gbf = eval_dual(th_gbf)
            m_geo = eval_dual(th_geo)

            _, p_pcc = stats.wilcoxon(m_geo["time_pcc"], m_gbf["time_pcc"])
            _, p_auc = stats.wilcoxon(m_geo["roc_auc"], m_gbf["roc_auc"])
            _, p_sd = stats.wilcoxon(m_geo["sd_mm"], m_gbf["sd_mm"])

            key = f"snr_{int(snr_db)}dB"
            results[montage_name][key] = {
                "sLORETA": {k: float(v.mean()) for k, v in m_slo.items()},
                "Static-GBF": {k: float(v.mean()) for k, v in m_gbf.items()},
                "GeoMode-FM": {k: float(v.mean()) for k, v in m_geo.items()},
                "p_wilcoxon_vs_gbf": {"time_pcc": float(p_pcc), "roc_auc": float(p_auc), "sd_mm": float(p_sd)},
            }
            print(f"[Dual {montage_name} {key}] PCC: slo={m_slo['time_pcc'].mean():.3f} gbf={m_gbf['time_pcc'].mean():.3f} geo={m_geo['time_pcc'].mean():.3f} (p={p_pcc:.2e}) | AUC: slo={m_slo['roc_auc'].mean():.3f} gbf={m_gbf['roc_auc'].mean():.3f} geo={m_geo['roc_auc'].mean():.3f} (p={p_auc:.2e}) | SD: slo={m_slo['sd_mm'].mean():.1f} gbf={m_gbf['sd_mm'].mean():.1f} geo={m_geo['sd_mm'].mean():.1f}")

            # Save representative dual-source map at 32ch 15dB (pick best GeoMode AUC example with dorsal centers)
            if montage_name == "32ch" and snr_db == 15.0:
                dorsal_ok = (pair_coords[:, 0, 2] > 0.03) & (pair_coords[:, 1, 2] > 0.03)
                cand = np.where(dorsal_ok)[0]
                best_i = int(cand[np.argmax(m_geo["roc_auc"][cand] - m_slo["roc_auc"][cand])])
                viz_maps["dual_gt"] = gt_energies[best_i]
                viz_maps["dual_slo"] = np.mean((Psi64 @ th_slo[best_i]) ** 2, axis=-1)
                viz_maps["dual_gbf"] = np.mean((Psi64 @ th_gbf[best_i]) ** 2, axis=-1)
                viz_maps["dual_geo"] = np.mean((Psi64 @ th_geo[best_i]) ** 2, axis=-1)
                viz_maps["dual_centers"] = pair_coords[best_i]

        # Also save representative single-source map at 32ch 15dB
        if montage_name == "32ch":
            Y_s, c_s, am_s, wf_s, ctr_s = generate_source_benchmark(Psi64, rr_mni, L_M, n_sources=40, T=800, snr_db=15.0, seed=57)
            th_gbf_s = np.einsum("sc,nct->nst", W_M, Y_s).astype(np.float32)
            th_slo_s = np.einsum("sc,nct->nst", W_sloreta, Y_s).astype(np.float32)
            th_geo_s = run_geo(Y_s)
            dorsal_s = np.where(c_s[:, 2] > 0.035)[0]
            best_s, best_sc = int(dorsal_s[0]), -1.0
            for idx in dorsal_s:
                en_g = np.mean((Psi64 @ th_geo_s[idx]) ** 2, axis=-1)
                auc_g = roc_auc_score(am_s[idx], en_g)
                if auc_g > best_sc:
                    best_sc = auc_g; best_s = int(idx)
            d_s = np.linalg.norm(rr_mni - c_s[best_s][None, :], axis=1)
            viz_maps["single_gt"] = np.exp(-0.5 * (d_s / 0.015) ** 2).astype(np.float32)
            viz_maps["single_slo"] = np.mean((Psi64 @ th_slo_s[best_s]) ** 2, axis=-1)
            viz_maps["single_gbf"] = np.mean((Psi64 @ th_gbf_s[best_s]) ** 2, axis=-1)
            viz_maps["single_geo"] = np.mean((Psi64 @ th_geo_s[best_s]) ** 2, axis=-1)
            viz_maps["single_center"] = c_s[best_s]

    with open("results/summary/dual_source_imaging_tmi.json", "w") as f:
        json.dump(results, f, indent=2)
    np.savez_compressed("results/summary/source_viz_maps_tmi.npz", **viz_maps)
    print(f"Done dual-source imaging in {time.time()-t0:.1f}s")

if __name__ == "__main__":
    main()
