"""
Evaluation metrics, subject-level aggregation, and rigorous statistical testing
(Wilcoxon signed-rank, paired permutation test, Holm-Bonferroni correction,
bootstrap 95% CI, Cohen's d, Cliff's delta).
"""

import numpy as np
from sklearn.metrics import balanced_accuracy_score, roc_auc_score, f1_score, average_precision_score
from scipy.stats import wilcoxon, ttest_rel


def aggregate_subject_predictions(logits: np.ndarray, y_true: np.ndarray, subjects: np.ndarray):
    """
    Aggregate epoch-level logits to subject-level predictions (mean logit per subject)
    so every subject carries equal weight regardless of epoch count.
    """
    uniq_s = np.unique(subjects)
    s_logits = []
    s_y = []
    for s in uniq_s:
        m = (subjects == s)
        s_logits.append(np.mean(logits[m], axis=0))
        # All epochs of a subject have identical subject-level label in clinical cohorts
        # (For trial-level MI, use epoch-level metrics instead.)
        vals, cnts = np.unique(y_true[m], return_counts=True)
        s_y.append(vals[np.argmax(cnts)])
    return np.asarray(s_logits), np.asarray(s_y, dtype=np.int64), uniq_s


def compute_classification_metrics(logits: np.ndarray, y_true: np.ndarray):
    """Compute BAcc, AUROC, Macro-F1, AUPRC, and ECE from logits (N, C) and y_true (N,)."""
    # Numerically stable softmax
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    probs = np.exp(shifted)
    probs = probs / np.sum(probs, axis=1, keepdims=True)
    preds = np.argmax(probs, axis=1)
    n_classes = probs.shape[1]

    bacc = float(balanced_accuracy_score(y_true, preds))
    f1 = float(f1_score(y_true, preds, average="macro", zero_division=0))

    if n_classes == 2:
        try:
            auroc = float(roc_auc_score(y_true, probs[:, 1]))
        except ValueError:
            auroc = float("nan")
        try:
            auprc = float(average_precision_score(y_true, probs[:, 1]))
        except ValueError:
            auprc = float("nan")
    else:
        try:
            auroc = float(roc_auc_score(y_true, probs, multi_class="ovr", average="macro"))
        except ValueError:
            auroc = float("nan")
        auprc = float("nan")

    # 10-bin Expected Calibration Error (ECE)
    conf = np.max(probs, axis=1)
    acc = (preds == y_true).astype(np.float64)
    bins = np.linspace(0.0, 1.0, 11)
    ece = 0.0
    for i in range(10):
        m = (conf > bins[i]) & (conf <= bins[i + 1]) if i > 0 else (conf >= bins[i]) & (conf <= bins[i + 1])
        if np.any(m):
            ece += (np.sum(m) / len(conf)) * abs(np.mean(acc[m]) - np.mean(conf[m]))

    return {
        "bacc": bacc,
        "auroc": auroc,
        "macro_f1": f1,
        "auprc": auprc,
        "ece": float(ece),
    }


def paired_permutation_test(a: np.ndarray, b: np.ndarray, n_perm: int = 10000, seed: int = 42):
    """Two-sided exact/Monte Carlo paired permutation test on diff = a - b."""
    diff = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    obs = abs(np.mean(diff))
    rng = np.random.default_rng(seed)
    signs = rng.choice([-1.0, 1.0], size=(n_perm, len(diff)))
    perm_means = np.abs(np.mean(signs * diff[None, :], axis=1))
    p = float((np.sum(perm_means >= obs) + 1) / (n_perm + 1))
    return p


def paired_cohens_d(a: np.ndarray, b: np.ndarray):
    diff = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    sd = np.std(diff, ddof=1)
    return float(np.mean(diff) / sd) if sd > 1e-12 else 0.0


def cliffs_delta(a: np.ndarray, b: np.ndarray):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    diff = a[:, None] - b[None, :]
    return float((np.sum(diff > 0) - np.sum(diff < 0)) / (len(a) * len(b)))


def bootstrap_ci(values: np.ndarray, n_boot: int = 10000, alpha: float = 0.05, seed: int = 42):
    vals = np.asarray(values, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(vals), size=(n_boot, len(vals)))
    means = np.mean(vals[idx], axis=1)
    lo = float(np.percentile(means, 100 * (alpha / 2.0)))
    hi = float(np.percentile(means, 100 * (1.0 - alpha / 2.0)))
    return lo, hi


def holm_bonferroni(p_values):
    """Apply Holm-Bonferroni step-down FWER correction to a list of p-values."""
    m = len(p_values)
    order = np.argsort(p_values)
    adj = np.zeros(m, dtype=np.float64)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, p_values[idx] * (m - rank))
        running_max = max(running_max, val)
        adj[idx] = running_max
    return adj.tolist()


def compare_paired_methods(scores_ours: np.ndarray, scores_base: np.ndarray):
    """Return full paired statistical comparison dictionary."""
    a = np.asarray(scores_ours, dtype=np.float64)
    b = np.asarray(scores_base, dtype=np.float64)
    diff = a - b
    try:
        _, p_wilcoxon = wilcoxon(a, b, zero_method="wilcox")
        p_wilcoxon = float(p_wilcoxon)
    except Exception:
        p_wilcoxon = float("nan")
    try:
        _, p_ttest = ttest_rel(a, b)
        p_ttest = float(p_ttest)
    except Exception:
        p_ttest = float("nan")
    p_perm = paired_permutation_test(a, b)
    ci_lo, ci_hi = bootstrap_ci(diff)
    return {
        "mean_diff": float(np.mean(diff)),
        "sd_diff": float(np.std(diff, ddof=1)) if len(diff) > 1 else 0.0,
        "ci95_diff": [ci_lo, ci_hi],
        "p_perm": p_perm,
        "p_wilcoxon": p_wilcoxon,
        "p_ttest": p_ttest,
        "cohens_d": paired_cohens_d(a, b),
        "cliffs_delta": cliffs_delta(a, b),
    }
