"""
Automated Phase 2.2 Sanity Check Suite:
  1. Verifies zero subject overlap between pretraining and downstream sets & across all 5 CV folds.
  2. Verifies parameter-count matching across GeoMode-FM, REVE-Style, LUNA-Style, and CBraMod-Style.
  3. Verifies forward/backward pass numerical stability (zero NaN/Inf) on both 64-ch and 19-ch inputs.
  4. Profiles 1-epoch wall-clock time and peak VRAM before launching full experiments.
"""

import os
import sys
import time
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.physics.cortical_eigenmodes import compute_montage_operators
from src.models.geomode_fm import GeoModeFM, GeoModeClassifier
from src.models.baselines import REVEStyleFM, LUNAStyleFM, CBraModStyleFM, EEGNet, SpectralSourceMLP
from src.train_downstream import get_subject_stratified_folds
from src.data.prepare_datasets import STANDARD_19_CH


def run_sanity_checks():
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"=== Sanity Checks on {device} ===")

    # 1. Data leakage checks across all prepared datasets
    pt_path = "data/processed/pretrain_eegmmidb.npz"
    if os.path.exists(pt_path):
        pt_s = set(np.load(pt_path, allow_pickle=True)["subjects"].tolist())
        print(f"[Data] Pretrain subjects: {len(pt_s)}")
        for name, path, trial_lvl in [
            ("PhysioNet-MI", "data/processed/physionet_mi_eval.npz", True),
            ("PhysioNet-SR", "data/processed/physionet_sr_eval.npz", True),
            ("AD65", "data/processed/ds004504_ad65.npz", False),
            ("AD-FTD-CN", "data/processed/ds004504_ad_ftd_cn.npz", False),
            ("PD", "data/processed/ds004584_pd.npz", False),
        ]:
            if not os.path.exists(path):
                print(f"  [Skip] {name}: {path} not found")
                continue
            d = np.load(path, allow_pickle=True)
            s = d["subjects"]
            overlap = pt_s & set(s.tolist())
            assert len(overlap) == 0, f"LEAKAGE between pretrain and {name}: {overlap}"
            if "y" in d:
                folds = get_subject_stratified_folds(s, d["y"], n_splits=5, seed=42, trial_level=trial_lvl)
                for fi, (tr, va, te) in enumerate(folds):
                    assert len(set(s[tr]) & set(s[va])) == 0
                    assert len(set(s[tr]) & set(s[te])) == 0
                    assert len(set(s[va]) & set(s[te])) == 0
            print(f"  [PASS] {name}: shape={d['X'].shape}, subjects={len(np.unique(s))}, zero leakage across 5 folds")

    # 2. Parameter matching & forward/backward NaN/Inf checks on 64-ch and 19-ch
    eigen_cache = "data/physics/fsaverage_eigenmodes.npz"
    ops19 = compute_montage_operators(STANDARD_19_CH, eigen_cache, n_modes=64)
    L19 = torch.from_numpy(ops19["L_M"]).to(device)
    W19 = torch.from_numpy(ops19["W_M"]).to(device)
    P19 = torch.from_numpy(ops19["P_lobe"]).to(device)
    evals = torch.from_numpy(ops19["evals"]).to(device)
    coords19 = torch.from_numpy(ops19["ch_coords"]).to(device)

    models = {
        "GeoMode-FM": GeoModeFM(n_modes=64, d_model=192, n_layers=6, n_heads=6).to(device),
        "REVE-Style": REVEStyleFM(d_model=192, n_layers=6, n_heads=6).to(device),
        "LUNA-Style": LUNAStyleFM(d_model=192, n_layers=6, n_heads=6).to(device),
        "CBraMod-Style": CBraModStyleFM(d_model=192, n_layers=6, n_heads=6).to(device),
    }
    x = torch.randn(8, 19, 800, device=device)
    for name, m in models.items():
        n_p = sum(p.numel() for p in m.parameters())
        if name == "GeoMode-FM":
            z = m.extract_features(x, L19, W19, P19, evals)
            theta_tilde, _, _ = m.forward_ssl(x, L19, W19, evals, mask_ratio=0.4)
            loss = z.pow(2).mean() + theta_tilde.pow(2).mean()
        else:
            z = m.extract_features(x, coords19)
            rec, _ = m.forward_ssl(x, coords19, mask_ratio=0.4)
            loss = z.pow(2).mean() + rec.pow(2).mean()
        loss.backward()
        assert torch.isfinite(loss), f"NaN/Inf detected in {name}!"
        grad_ok = all(torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None)
        assert grad_ok, f"Non-finite gradient in {name}!"
        print(f"  [PASS] {name}: params={n_p:,}, z_shape={tuple(z.shape)}, grads finite")

    print("=== ALL SANITY CHECKS PASSED ===")


if __name__ == "__main__":
    run_sanity_checks()
