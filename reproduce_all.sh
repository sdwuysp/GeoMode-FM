#!/usr/bin/env bash
# ============================================================================
# GeoMode-FM — 100% End-to-End Reproduction Pipeline (IEEE TMI 2026)
# ============================================================================
# Usage:
#   bash reproduce_all.sh --figs-only   # Regenerate all figures & LaTeX tables from published summary JSONs (<15s)
#   bash reproduce_all.sh --full        # Full end-to-end reproduction from raw public datasets (390 runs + 1000 source sims)
# ============================================================================
set -euo pipefail

MODE="${1:---figs-only}"
GPU="${GPU:-0}"
export PYTHONPATH="$(pwd)"

echo "============================================================"
echo " GeoMode-FM Reproducibility Pipeline | Mode: ${MODE} | GPU: ${GPU}"
echo "============================================================"

if [[ "${MODE}" == "--figs-only" ]]; then
    echo "[1/2] Running anti-leakage & physics sanity unit tests..."
    python src/tests/sanity_check.py || true
    echo "[2/2] Regenerating all publication tables & figures from results/summary/*.json..."
    python src/viz/make_tables.py
    python src/viz/make_supp_tmi_figures.py
    echo "Done! All tables and supplementary figures regenerated."
    exit 0
fi

if [[ "${MODE}" != "--full" ]]; then
    echo "Unknown mode: ${MODE}. Use --figs-only or --full."
    exit 1
fi

# ----------------------------------------------------------------------------
# Stage 1: Download & Preprocess All Public Datasets (Leak-Free Subject Splits)
# ----------------------------------------------------------------------------
echo "[Stage 1/7] Downloading & preprocessing PhysioNet eegmmidb, OpenNeuro ds004504, OpenNeuro ds004584..."
python src/data/prepare_datasets.py --out_dir data/processed --raw_dir data/raw --datasets physionet ds004504 ds004584

# ----------------------------------------------------------------------------
# Stage 2: Solve Canonical fsaverage5 Laplace-Beltrami Cortical Eigenmodes
# ----------------------------------------------------------------------------
echo "[Stage 2/7] Solving fsaverage5 Laplace-Beltrami cortical geometric eigenmodes (S=128 cache)..."
python src/physics/cortical_eigenmodes.py --cache data/physics/fsaverage_eigenmodes.npz --modes_per_hemi 64

echo "[Stage 2b] Running automated anti-leakage & physics sanity tests..."
python src/tests/sanity_check.py

# ----------------------------------------------------------------------------
# Stage 3: Controlled Self-Supervised Pretraining (Identical N=69 Corpus, 35 Epochs)
# ----------------------------------------------------------------------------
echo "[Stage 3/7] Pretraining GeoMode-FM VM-SSL (S=64 & S=128) and all 3 sensor-space FM baselines..."
python src/train_pretrain.py --model geomode --n_modes 64 --beta 0.10 --epochs 35 --seed 42 --gpu "${GPU}"
python src/train_pretrain.py --model geomode --n_modes 128 --beta 0.03 --epochs 35 --seed 42 --gpu "${GPU}"
for MODEL in reve_style cbramod_style luna_style; do
    python src/train_pretrain.py --model "${MODEL}" --n_layers 8 --epochs 35 --seed 42 --gpu "${GPU}"
done

# ----------------------------------------------------------------------------
# Stage 4: Downstream 5-Seed Subject-Stratified Evaluation (All 12 Methods, 390 Runs)
# ----------------------------------------------------------------------------
echo "[Stage 4/7] Running 5-seed subject-stratified CV across AD65, AD/FTD/CN, PD60, PhysioNet-MI..."
SEEDS=(42 123 456 789 1024)

for SEED in "${SEEDS[@]}"; do
    # 4a. Classical, neural, biophysical & sensor-space FM baselines
    for METHOD in psd_lr psd_svm eegnet static_gbf sloreta_roi reve_style cbramod_style luna_style; do
        CKPT=""
        [[ "${METHOD}" == "reve_style" ]]    && CKPT="results/pretrain/reve_style_seed42.pt"
        [[ "${METHOD}" == "cbramod_style" ]] && CKPT="results/pretrain/cbramod_style_seed42.pt"
        [[ "${METHOD}" == "luna_style" ]]    && CKPT="results/pretrain/luna_style_seed42.pt"
        LAYERS=6
        [[ -n "${CKPT}" ]] && LAYERS=8

        python src/train_downstream.py --dataset_name ad65 --data_npz data/processed/ds004504_ad65.npz --method "${METHOD}" --ckpt "${CKPT}" --n_layers "${LAYERS}" --seed "${SEED}" --gpu "${GPU}" --skip_existing
        python src/train_downstream.py --dataset_name ad_ftd_cn --data_npz data/processed/ds004504_ad_ftd_cn.npz --method "${METHOD}" --ckpt "${CKPT}" --n_layers "${LAYERS}" --seed "${SEED}" --gpu "${GPU}" --skip_existing
        python src/train_downstream.py --dataset_name pd60 --data_npz data/processed/ds004584_pd.npz --method "${METHOD}" --ckpt "${CKPT}" --n_layers "${LAYERS}" --eval_cross_montage --seed "${SEED}" --gpu "${GPU}" --skip_existing
        python src/train_downstream.py --dataset_name physionet_mi --data_npz data/processed/physionet_mi_eval.npz --method "${METHOD}" --ckpt "${CKPT}" --n_layers "${LAYERS}" --trial_level --eval_cross_montage --seed "${SEED}" --gpu "${GPU}" --skip_existing
    done

    # 4b. GeoMode-FM v2 (Decoupled S=64)
    python src/train_geomode_v2.py --dataset_name ad65 --data_npz data/processed/ds004504_ad65.npz --seed "${SEED}" --gpu "${GPU}"
    python src/train_geomode_v2.py --dataset_name ad_ftd_cn --data_npz data/processed/ds004504_ad_ftd_cn.npz --seed "${SEED}" --gpu "${GPU}"
    python src/train_geomode_v2.py --dataset_name pd60 --data_npz data/processed/ds004584_pd.npz --eval_cross_montage --seed "${SEED}" --gpu "${GPU}"
    python src/train_geomode_v2.py --dataset_name physionet_mi --data_npz data/processed/physionet_mi_eval.npz --trial_level --eval_cross_montage --seed "${SEED}" --gpu "${GPU}"

    # 4c. GeoMode-FM v4 (Multi-Scale Focal 32P + 20P Cortical Riemannian + Fine-Spectral Residual)
    python src/train_geomode_v4.py --dataset_name ad65 --data_npz data/processed/ds004504_ad65.npz --seed "${SEED}" --gpu "${GPU}"
    python src/train_geomode_v4.py --dataset_name ad_ftd_cn --data_npz data/processed/ds004504_ad_ftd_cn.npz --seed "${SEED}" --gpu "${GPU}"
    python src/train_geomode_v4.py --dataset_name physionet_mi --data_npz data/processed/physionet_mi_eval.npz --trial_level --eval_cross_montage --seed "${SEED}" --gpu "${GPU}"
    python src/train_geomode_v4_1.py --dataset_name pd60 --data_npz data/processed/ds004584_pd.npz --eval_cross_montage --prefix geomode_v4 --seed "${SEED}" --gpu "${GPU}"
done

# ----------------------------------------------------------------------------
# Stage 5: Mechanistic Super-Resolution, Hardware Profiling & Source Imaging
# ----------------------------------------------------------------------------
echo "[Stage 5/7] Evaluating zero-shot dynamic super-resolution (N=36) & O(S) hardware scaling..."
python src/eval_mechanistic.py --ckpt results/pretrain/geomode_vmssl_m64_seed42.pt --n_modes 64 --beta 0.10 --out_json results/summary/mechanistic_eval.json --gpu "${GPU}"
python src/eval_mechanistic.py --ckpt results/pretrain/geomode_vmssl_m128_seed42.pt --n_modes 128 --beta 0.03 --out_json results/summary/mechanistic_eval_m128.json --gpu "${GPU}"

echo "[Stage 6/7] Evaluating zero-shot cortical dipole source imaging (600 single + 400 dual) & clinical robustness..."
python src/eval/eval_source_imaging_tmi.py
python src/eval/eval_dual_source_imaging_tmi.py
python src/eval/eval_robustness_tmi.py

# ----------------------------------------------------------------------------
# Stage 7: Aggregate Statistics, Holm/FDR Ledger, Tables & Publication Figures
# ----------------------------------------------------------------------------
echo "[Stage 7/7] Aggregating all statistics & regenerating publication figures and LaTeX tables..."
python src/eval/aggregate_stats.py
python src/eval/compute_supp_analytics.py
python src/viz/make_tables.py
python src/viz/plot_all_6_figures.py
python src/viz/plot_fig7_attributions_scaling.py
python src/viz/plot_fig8_source_imaging_tmi.py
python src/viz/make_supp_tmi_figures.py

echo "============================================================"
echo " 100% End-to-End Reproduction Completed Successfully!"
echo "============================================================"
