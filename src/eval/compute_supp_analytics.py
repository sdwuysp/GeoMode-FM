import os, glob, json
import numpy as np
from scipy import stats
from sklearn.metrics import confusion_matrix, roc_curve, f1_score

SEEDS = [42, 123, 456, 789, 1024]

def softmax(z):
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)

def subject_aggregate(logits, y, subjects):
    uniq = np.unique(subjects)
    s_logits, s_y = [], []
    for s in uniq:
        m = (subjects == s)
        s_logits.append(logits[m].mean(axis=0))
        s_y.append(y[m][0])
    return np.asarray(s_logits), np.asarray(s_y)

def compute_ece_brier(probs, y):
    n_classes = probs.shape[1]
    if n_classes == 2:
        p1 = probs[:, 1]
        brier = float(np.mean((p1 - y) ** 2))
        conf = np.maximum(p1, 1.0 - p1)
        pred = (p1 >= 0.5).astype(int)
    else:
        oh = np.eye(n_classes)[y]
        brier = float(np.mean(np.sum((probs - oh) ** 2, axis=1)))
        conf = probs.max(axis=1)
        pred = probs.argmax(axis=1)
    acc = (pred == y).astype(float)
    bins = np.linspace(0.0, 1.0, 11)
    ece = 0.0
    for i in range(10):
        m = (conf > bins[i]) & (conf <= bins[i+1]) if i > 0 else (conf >= bins[i]) & (conf <= bins[i+1])
        if m.sum() > 0:
            ece += (m.sum() / len(y)) * abs(acc[m].mean() - conf[m].mean())
    return float(ece), brier

def holm_bonferroni(pvals):
    n = len(pvals)
    idx = np.argsort(pvals)
    adj = np.empty(n, dtype=float)
    running_max = 0.0
    for rank, i in enumerate(idx):
        val = min(1.0, pvals[i] * (n - rank))
        running_max = max(running_max, val)
        adj[i] = running_max
    return adj

def bh_fdr(pvals):
    n = len(pvals)
    idx = np.argsort(pvals)
    adj = np.empty(n, dtype=float)
    running_min = 1.0
    for rank in range(n - 1, -1, -1):
        i = idx[rank]
        val = min(1.0, pvals[i] * n / (rank + 1))
        running_min = min(running_min, val)
        adj[i] = running_min
    return adj

with open("results/summary/main_stats.json") as f:
    ms = json.load(f)

summary = ms["summary"]

tasks = [
    ("ad65", "in_montage", "AD65 (19-ch)"),
    ("ad_ftd_cn", "in_montage", "AD/FTD/CN (19-ch)"),
    ("pd60", "in_montage", "PD60 (60-ch)"),
    ("pd60", "cross_montage_19ch", "PD60 (60->19)"),
    ("physionet_mi", "in_montage", "MI (64-ch)"),
    ("physionet_mi", "cross_montage_19ch", "MI (64->19)"),
]

# 1. Complete v4 3-view ablation table
v4_methods = ["geomode_v4_focal", "geomode_v4_riem", "geomode_v4_res", "geomode_v4_full"]
v4_ablation = {}
for m in v4_methods:
    v4_ablation[m] = {}
    for ds, regime, label in tasks:
        if m in summary[ds][regime]:
            d = summary[ds][regime][m]
            v4_ablation[m][label] = {
                "auroc_mean": d["auroc"]["mean"],
                "auroc_sd": d["auroc"]["sd"],
                "bacc_mean": d["bacc"]["mean"],
                "bacc_sd": d["bacc"]["sd"],
                "auprc_mean": d["auprc"]["mean"] if "auprc" in d and d["auprc"] else None,
                "ece_mean": d["ece"]["mean"] if "ece" in d and d["ece"] else None,
                "macro_f1_mean": d["macro_f1"]["mean"] if "macro_f1" in d and d["macro_f1"] else None,
            }

# 2. Full pairwise Holm-Bonferroni & BH-FDR statistical matrix
baselines = [
    "reve_style", "cbramod_style", "luna_style", "eegnet",
    "psd_svm", "psd_lr", "sloreta_roi", "static_gbf", "geomode_v2_full"
]
stat_matrix = {}
for ds, regime, label in tasks:
    v4_vals = np.array(summary[ds][regime]["geomode_v4_full"]["auroc"]["per_seed"], dtype=float)
    rows, pvals = [], []
    for b in baselines:
        if b not in summary[ds][regime]:
            continue
        b_vals = np.array(summary[ds][regime][b]["auroc"]["per_seed"], dtype=float)
        if len(b_vals) != len(v4_vals):
            continue
        diff = v4_vals - b_vals
        t_stat, p_val = stats.ttest_rel(v4_vals, b_vals)
        sd_diff = np.std(diff, ddof=1)
        cohen_d = float(np.mean(diff) / sd_diff) if sd_diff > 1e-12 else 0.0
        se = sd_diff / np.sqrt(len(diff))
        ci_half = float(stats.t.ppf(0.975, df=len(diff)-1) * se)
        rows.append({
            "baseline": b,
            "v4_mean": float(v4_vals.mean()),
            "base_mean": float(b_vals.mean()),
            "delta": float(diff.mean()),
            "ci_low": float(diff.mean() - ci_half),
            "ci_high": float(diff.mean() + ci_half),
            "p_raw": float(p_val),
            "cohen_d": cohen_d,
        })
        pvals.append(float(p_val))
    if pvals:
        p_holm = holm_bonferroni(pvals)
        q_fdr = bh_fdr(pvals)
        for r, ph, qf in zip(rows, p_holm, q_fdr):
            r["p_holm"] = float(ph)
            r["q_fdr"] = float(qf)
    stat_matrix[label] = rows

# 3. Clinical calibration, ROC curves, & AD/FTD/CN 3x3 confusion matrix
calibration = {}
for ds, is_subj in [("ad65", True), ("ad_ftd_cn", True), ("physionet_mi", False)]:
    for regime_key, npz_key in ([("in_montage", "oof_logits_in"), ("cross_montage_19ch", "oof_logits_cm")] if ds == "physionet_mi" else [("in_montage", "oof_logits_in")]):
        for model_key in ["geomode_v4_full", "reve_style"]:
            tag = f"{ds}_{regime_key}_{model_key}"
            eces, briers, f1s, cms = [], [], [], []
            mean_fpr = np.linspace(0, 1, 101)
            tprs = []
            for seed in SEEDS:
                dirs = sorted(glob.glob(f"results/runs/*_{ds}_{model_key}_seed{seed}"))
                if not dirs: continue
                p_path = os.path.join(dirs[-1], "raw_predictions.npz")
                if not os.path.exists(p_path): continue
                d = np.load(p_path, allow_pickle=True)
                if npz_key not in d:
                    continue
                logits, y, subs = d[npz_key], d["y"], d["subjects"]
                if is_subj:
                    logits, y = subject_aggregate(logits, y, subs)
                probs = softmax(logits)
                ece, brier = compute_ece_brier(probs, y)
                eces.append(ece); briers.append(brier)
                pred = probs.argmax(axis=1)
                f1s.append(float(f1_score(y, pred, average="macro")))
                cms.append(confusion_matrix(y, pred))
                if probs.shape[1] == 2:
                    fpr, tpr, _ = roc_curve(y, probs[:, 1])
                    tprs.append(np.interp(mean_fpr, fpr, tpr))
            if eces:
                entry = {
                    "n_seeds": len(eces),
                    "ece_mean": float(np.mean(eces)), "ece_sd": float(np.std(eces, ddof=1)) if len(eces)>1 else 0.0,
                    "brier_mean": float(np.mean(briers)), "brier_sd": float(np.std(briers, ddof=1)) if len(eces)>1 else 0.0,
                    "macro_f1_mean": float(np.mean(f1s)), "macro_f1_sd": float(np.std(f1s, ddof=1)) if len(eces)>1 else 0.0,
                    "cm_mean": np.mean(cms, axis=0).tolist(),
                }
                if tprs:
                    entry["roc_fpr"] = mean_fpr.tolist()
                    entry["roc_tpr_mean"] = np.mean(tprs, axis=0).tolist()
                    entry["roc_tpr_sd"] = np.std(tprs, axis=0, ddof=1).tolist() if len(tprs)>1 else [0.0]*len(mean_fpr)
                if ds == "ad_ftd_cn":
                    cm_avg = np.mean(cms, axis=0)
                    per_cls = {}
                    for ci, cname in enumerate(["AD", "FTD", "CN"]):
                        tp = cm_avg[ci, ci]
                        fn = cm_avg[ci, :].sum() - tp
                        fp = cm_avg[:, ci].sum() - tp
                        tn = cm_avg.sum() - tp - fn - fp
                        per_cls[cname] = {
                            "sens": float(tp / (tp + fn + 1e-12)),
                            "spec": float(tn / (tn + fp + 1e-12)),
                            "f1": float(2 * tp / (2 * tp + fp + fn + 1e-12)),
                        }
                    entry["per_class"] = per_cls
                calibration[tag] = entry

# Add summary-level ECE / AUPRC / Macro-F1 for PD60 as well
pd60_cal = {}
for reg in ["in_montage", "cross_montage_19ch"]:
    pd60_cal[reg] = {}
    for m in ["geomode_v4_full", "reve_style", "cbramod_style", "luna_style", "sloreta_roi"]:
        if m in summary["pd60"][reg]:
            d = summary["pd60"][reg][m]
            pd60_cal[reg][m] = {
                "auroc": d["auroc"]["mean"], "bacc": d["bacc"]["mean"],
                "macro_f1": d["macro_f1"]["mean"], "auprc": d["auprc"]["mean"], "ece": d["ece"]["mean"]
            }

out = {
    "v4_ablation": v4_ablation,
    "stat_matrix": stat_matrix,
    "calibration": calibration,
    "pd60_calibration": pd60_cal,
}
with open("results/summary/supp_analytics_tmi.json", "w") as f:
    json.dump(out, f, indent=2)

print("=== V4 3-VIEW ABLATION (AUROC) ===")
for m, d in v4_ablation.items():
    vals = [f"{k}:{v['auroc_mean']:.3f}" for k, v in d.items()]
    print(f"  {m:18s}: " + " | ".join(vals))
print("\n=== CALIBRATION (v4_full) ===")
for k, v in calibration.items():
    if "v4_full" in k:
        print(f"  {k:42s}: ECE={v['ece_mean']:.3f}, Brier={v['brier_mean']:.3f}, F1={v['macro_f1_mean']:.3f}")
        if "per_class" in v:
            print("    AD/FTD/CN per-class:", {c: {kk: round(vv,3) for kk,vv in dd.items()} for c,dd in v["per_class"].items()})
print("\n=== SIGNIFICANT COUNTS (p_raw < 0.05 / q_fdr < 0.05) ===")
for k, rows in stat_matrix.items():
    n_raw = sum(1 for r in rows if r["p_raw"] < 0.05 and r["delta"] > 0)
    n_fdr = sum(1 for r in rows if r["q_fdr"] < 0.05 and r["delta"] > 0)
    print(f"  {k:20s}: {n_raw}/{len(rows)} p<0.05, {n_fdr}/{len(rows)} FDR q<0.05")
