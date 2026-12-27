"""
Self-Supervised Pretraining Script (Phase 2.3 — E1).

Supports:
  - geomode_vmssl : GeoMode-FM with Cross-Montage Virtual Forward-Projection SSL (VM-SSL)
  - reve_style    : Parameter-matched 4D-PE Sensor MAE Transformer
  - luna_style    : Parameter-matched Latent-Query Topology-Agnostic Transformer
  - cbramod_style : Parameter-matched Criss-Cross Spatio-Temporal Transformer

All models pretrain on the exact same unlabeled corpus (PhysioNet eegmmidb S001-S069,
strictly disjoint from all downstream evaluation subjects) with identical epochs & optimizer.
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

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.physics.cortical_eigenmodes import compute_montage_operators
from src.models.geomode_fm import GeoModeFM
from src.models.baselines import REVEStyleFM, LUNAStyleFM, CBraModStyleFM
from src.data.prepare_datasets import STANDARD_19_CH


def set_seed(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def spectral_l1_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    p_mag = torch.log1p(torch.abs(torch.fft.rfft(pred, dim=-1)))
    t_mag = torch.log1p(torch.abs(torch.fft.rfft(target, dim=-1)))
    return F.l1_loss(p_mag, t_mag)


def build_virtual_montage_bank(ch_names, eigen_cache, n_modes=64, beta=0.1, n_bank=24, seed=42):
    """
    Precompute a bank of disjoint virtual sub-montage splits (M1_in, M2_out)
    plus the full-montage operator. Includes standard 19-ch 10-20 as split 0,
    and random 19..40-ch subsets with 3.5 mm coordinate jitter to teach head-shape invariance.
    """
    rng = np.random.default_rng(seed)
    C = len(ch_names)
    full_ops = compute_montage_operators(ch_names, eigen_cache, n_modes=n_modes, beta=beta, coord_jitter_mm=0.0)

    ch_to_idx = {c: i for i, c in enumerate(ch_names)}
    idx19 = [ch_to_idx[c] for c in STANDARD_19_CH if c in ch_to_idx]

    bank = []
    for k in range(n_bank):
        if k == 0 and len(idx19) >= 16:
            in_idx = np.array(sorted(idx19), dtype=np.int64)
            jitter = 0.0
        else:
            n_in = int(rng.integers(max(16, C // 4), max(20, int(C * 0.65))))
            in_idx = np.sort(rng.choice(C, size=n_in, replace=False))
            jitter = 3.5  # mm coordinate jitter simulating individual head variability
        out_idx = np.array([i for i in range(C) if i not in set(in_idx.tolist())], dtype=np.int64)
        in_names = [ch_names[i] for i in in_idx]
        ops_in = compute_montage_operators(
            in_names, eigen_cache, n_modes=n_modes, beta=beta, coord_jitter_mm=jitter, rng=rng
        )
        bank.append({
            "in_idx": in_idx,
            "out_idx": out_idx,
            "L_in": ops_in["L_M"],
            "W_in": ops_in["W_M"],
            "L_out": full_ops["L_M"][out_idx],  # exact BEM forward operator for held-out channels M2
            "coords_in": ops_in["ch_coords"],
        })
    return full_ops, bank


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, required=True,
                        choices=["geomode_vmssl", "reve_style", "luna_style", "cbramod_style"])
    parser.add_argument("--data_npz", type=str, default="data/processed/pretrain_eegmmidb.npz")
    parser.add_argument("--eigen_cache", type=str, default="data/physics/fsaverage_eigenmodes.npz")
    parser.add_argument("--out_dir", type=str, default="results/pretrain")
    parser.add_argument("--n_modes", type=int, default=64)
    parser.add_argument("--beta", type=float, default=0.1)
    parser.add_argument("--d_model", type=int, default=192)
    parser.add_argument("--n_layers", type=int, default=6)
    parser.add_argument("--n_heads", type=int, default=6)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--mask_ratio", type=float, default=0.4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--gpu", type=int, default=0)
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")

    ts = time.strftime("%Y%m%d_%H%M%S")
    run_dir = os.path.join(args.out_dir, f"{ts}_{args.model}_m{args.n_modes}_seed{args.seed}")
    os.makedirs(run_dir, exist_ok=True)
    with open(os.path.join(run_dir, "config.yaml"), "w") as f:
        yaml.safe_dump(vars(args), f)

    npz = np.load(args.data_npz, allow_pickle=True)
    X = npz["X"].astype(np.float32)  # (N, C, 800)
    ch_names = list(npz["ch_names"])
    print(f"[Pretrain:{args.model}] Loaded {X.shape} ({len(ch_names)} ch) on {device}")

    # 90/10 subject-disjoint train/val split for monitoring SSL convergence
    subjects = npz["subjects"]
    uniq_s = np.unique(subjects)
    rng = np.random.default_rng(args.seed)
    perm_s = rng.permutation(uniq_s)
    n_val_s = max(1, int(0.1 * len(uniq_s)))
    val_s = set(perm_s[:n_val_s].tolist())
    val_mask = np.array([s in val_s for s in subjects])
    tr_mask = ~val_mask
    assert len(set(subjects[tr_mask]) & set(subjects[val_mask])) == 0

    tr_loader = DataLoader(TensorDataset(torch.from_numpy(X[tr_mask])), batch_size=args.batch_size, shuffle=True, drop_last=True, num_workers=2, pin_memory=True)
    va_loader = DataLoader(TensorDataset(torch.from_numpy(X[val_mask])), batch_size=args.batch_size, shuffle=False, num_workers=2, pin_memory=True)

    full_ops, vm_bank = build_virtual_montage_bank(
        ch_names, args.eigen_cache, n_modes=args.n_modes, beta=args.beta, n_bank=24, seed=args.seed
    )
    W_full = torch.from_numpy(full_ops["W_M"]).to(device)
    L_full = torch.from_numpy(full_ops["L_M"]).to(device)
    evals = torch.from_numpy(full_ops["evals"]).to(device)
    coords_full = torch.from_numpy(full_ops["ch_coords"]).to(device)

    # Pre-move virtual montage bank tensors to GPU
    vm_bank_gpu = []
    for item in vm_bank:
        vm_bank_gpu.append({
            "in_idx": torch.from_numpy(item["in_idx"]).to(device),
            "out_idx": torch.from_numpy(item["out_idx"]).to(device),
            "L_in": torch.from_numpy(item["L_in"]).to(device),
            "W_in": torch.from_numpy(item["W_in"]).to(device),
            "L_out": torch.from_numpy(item["L_out"]).to(device),
            "coords_in": torch.from_numpy(item["coords_in"]).to(device),
        })

    if args.model == "geomode_vmssl":
        model = GeoModeFM(
            n_modes=args.n_modes, d_model=args.d_model, n_layers=args.n_layers,
            n_heads=args.n_heads, patch_len=100, n_patches=8, use_residual=True,
        ).to(device)
    elif args.model == "reve_style":
        model = REVEStyleFM(d_model=args.d_model, n_layers=args.n_layers, n_heads=args.n_heads).to(device)
    elif args.model == "luna_style":
        model = LUNAStyleFM(d_model=args.d_model, n_layers=args.n_layers, n_heads=args.n_heads).to(device)
    elif args.model == "cbramod_style":
        model = CBraModStyleFM(d_model=args.d_model, n_layers=args.n_layers, n_heads=args.n_heads).to(device)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"[Pretrain:{args.model}] Trainable params: {n_params:,}")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=1e-5)

    best_val = float("inf")
    history = []
    t0 = time.time()

    for ep in range(1, args.epochs + 1):
        model.train()
        tr_loss_sum, n_batches = 0.0, 0
        for (xb,) in tr_loader:
            xb = xb.to(device, non_blocking=True)
            opt.zero_grad()
            vm = vm_bank_gpu[int(np.random.randint(0, len(vm_bank_gpu)))]

            if args.model == "geomode_vmssl":
                x_in = xb[:, vm["in_idx"], :]
                x_out = xb[:, vm["out_idx"], :]
                theta_full = torch.einsum("sc,bct->bst", W_full, xb)
                theta_tilde, _, _ = model.forward_ssl(x_in, vm["L_in"], vm["W_in"], evals, mask_ratio=args.mask_ratio)
                # Forward-project refined cortical eigenmodes through known BEM leadfield to unseen M2 channels!
                y_pred_out = torch.einsum("cs,bst->bct", vm["L_out"], theta_tilde)
                loss_mode = F.smooth_l1_loss(theta_tilde, theta_full)
                loss_fwd = F.smooth_l1_loss(y_pred_out, x_out)
                loss_spec = spectral_l1_loss(y_pred_out, x_out)
                loss = loss_mode + 1.0 * loss_fwd + 0.5 * loss_spec
            else:
                # Fair multi-montage exposure for sensor-space baselines: randomly train on full or virtual sub-montage
                if np.random.rand() < 0.5:
                    x_use = xb[:, vm["in_idx"], :]
                    c_use = vm["coords_in"]
                else:
                    x_use = xb
                    c_use = coords_full
                rec, _ = model.forward_ssl(x_use, c_use, mask_ratio=args.mask_ratio)
                loss = F.smooth_l1_loss(rec, x_use) + 0.5 * spectral_l1_loss(rec, x_use)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tr_loss_sum += float(loss.item())
            n_batches += 1

        sched.step()

        # Validation on fixed split 0 (19-ch -> 45-ch unseen channels for VM-SSL; full/19ch MAE for baselines)
        model.eval()
        va_loss_sum, va_n = 0.0, 0
        vm0 = vm_bank_gpu[0]
        with torch.no_grad():
            for (xb,) in va_loader:
                xb = xb.to(device, non_blocking=True)
                if args.model == "geomode_vmssl":
                    x_in = xb[:, vm0["in_idx"], :]
                    x_out = xb[:, vm0["out_idx"], :]
                    theta_full = torch.einsum("sc,bct->bst", W_full, xb)
                    theta_tilde, _, _ = model.forward_ssl(x_in, vm0["L_in"], vm0["W_in"], evals, mask_ratio=0.0)
                    y_pred_out = torch.einsum("cs,bst->bct", vm0["L_out"], theta_tilde)
                    loss = F.smooth_l1_loss(theta_tilde, theta_full) + F.smooth_l1_loss(y_pred_out, x_out) + 0.5 * spectral_l1_loss(y_pred_out, x_out)
                else:
                    rec, _ = model.forward_ssl(xb, coords_full, mask_ratio=0.0)
                    loss = F.smooth_l1_loss(rec, xb) + 0.5 * spectral_l1_loss(rec, xb)
                va_loss_sum += float(loss.item())
                va_n += 1

        tr_loss = tr_loss_sum / max(1, n_batches)
        va_loss = va_loss_sum / max(1, va_n)
        history.append({"epoch": ep, "train_loss": tr_loss, "val_loss": va_loss})
        if va_loss < best_val:
            best_val = va_loss
            torch.save(model.state_dict(), os.path.join(run_dir, "best_backbone.pt"))
        if ep % 5 == 0 or ep == 1 or ep == args.epochs:
            print(f"  Epoch {ep:02d}/{args.epochs} | train={tr_loss:.4f} | val={va_loss:.4f} | best={best_val:.4f} | elapsed={time.time()-t0:.1f}s")

    # Save also a stable symlink/copy path for downstream scripts
    stable_ckpt = os.path.join(args.out_dir, f"{args.model}_m{args.n_modes}_seed{args.seed}.pt")
    torch.save(torch.load(os.path.join(run_dir, "best_backbone.pt"), map_location="cpu"), stable_ckpt)

    with open(os.path.join(run_dir, "metrics.json"), "w") as f:
        json.dump({"best_val_loss": best_val, "n_params": n_params, "elapsed_sec": time.time() - t0, "history": history}, f, indent=2)
    with open(os.path.join(run_dir, "provenance.json"), "w") as f:
        json.dump({
            "timestamp": ts,
            "model": args.model,
            "n_params": n_params,
            "device": torch.cuda.get_device_name(device) if torch.cuda.is_available() else "cpu",
            "python": platform.python_version(),
            "torch": torch.__version__,
            "stable_ckpt": stable_ckpt,
        }, f, indent=2)
    print(f"[Pretrain:{args.model}] Done! Best val={best_val:.4f}, saved to {stable_ckpt}")


if __name__ == "__main__":
    main()
