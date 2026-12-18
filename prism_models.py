"""
BW-MOL-PRISM Core Models & Zero-Leakage Multi-Task Transfer Engine
==================================================================
Implements:
  1. Exact GPU Multi-View Ruzicka + Tanimoto + PhysChem-RBF + LM-Cosine Kernel Machine
     (GPU Kernel Ridge / GPU L-BFGS Kernel Logistic Regression)
  2. Strictly Leakage-Sanitized Cross-ADMET Multi-Task Transfer (PRISM-XTransfer)
     with hard SMILES + InChIKey-14 + Bemis-Murcko Scaffold test-set exclusion
  3. End-to-End Directed Message-Passing Molecular GNN (PRISM-DMPNN) in PyTorch
  4. Gated Multi-Modal Residual Fusion Network (PRISM-FusionNet) in PyTorch
  5. Metric-Aligned Multi-Modal GBDT Triad (CatBoost, LightGBM, XGBoost)
  6. Bemis-Murcko Scaffold-Grouped 5-Fold CV Meta-Stacker (PRISM-Stack)
"""

import math
import time
import warnings
from collections import defaultdict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from rdkit import Chem, RDLogger
from scipy.optimize import minimize
from scipy.special import expit, logit
from scipy.stats import rankdata, spearmanr
from sklearn.metrics import average_precision_score, mean_absolute_error, roc_auc_score
from sklearn.preprocessing import QuantileTransformer, RobustScaler, StandardScaler

RDLogger.DisableLog("rdApp.*")
warnings.filterwarnings("ignore")

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ==============================================================================
# 1. Bemis-Murcko Scaffold-Grouped K-Fold Splitter (Seeded)
# ==============================================================================
def make_scaffold_folds(scaffolds, y, n_splits=5, seed=1, is_clf=False):
    """Assign each molecule to a fold such that identical Murcko scaffolds never split."""
    rng = np.random.RandomState(seed * 1009 + 17)
    scaf_to_idx = defaultdict(list)
    for i, sc in enumerate(scaffolds):
        key = sc if (sc is not None and str(sc) != "") else f"__SINGLETON_{i}"
        scaf_to_idx[key].append(i)

    groups = list(scaf_to_idx.values())
    # Sort descending by size with random tie-break + slight jitter so different seeds yield varied folds
    order = sorted(
        range(len(groups)),
        key=lambda g: (len(groups[g]) + rng.uniform(-0.49, 0.49)),
        reverse=True,
    )
    fold_sizes = np.zeros(n_splits, dtype=np.int64)
    fold_pos = np.zeros(n_splits, dtype=np.float64)
    folds = np.zeros(len(scaffolds), dtype=np.int64)

    for gi in order:
        idxs = groups[gi]
        if is_clf:
            pos_cnt = float(np.sum(y[idxs] > 0.5))
            # Balance both total count and positive count
            scores = fold_sizes + 0.5 * fold_pos * (1.0 if pos_cnt > 0 else 0.0) + rng.uniform(0, 0.01, n_splits)
            f = int(np.argmin(scores))
            fold_pos[f] += pos_cnt
        else:
            f = int(np.argmin(fold_sizes + rng.uniform(0, 0.01, n_splits)))
        folds[idxs] = f
        fold_sizes[f] += len(idxs)
    return folds


# ==============================================================================
# 2. Exact Metric Helpers
# ==============================================================================
def compute_metric(y_true, y_pred, metric_name):
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    if metric_name == "roc-auc":
        return float(roc_auc_score(y_true, y_pred))
    elif metric_name == "pr-auc":
        return float(average_precision_score(y_true, y_pred))
    elif metric_name == "mae":
        return float(mean_absolute_error(y_true, y_pred))
    elif metric_name == "spearman":
        r = spearmanr(y_true, y_pred).statistic
        return float(r) if np.isfinite(r) else 0.0
    raise ValueError(f"Unknown metric: {metric_name}")


def higher_is_better(metric_name):
    return metric_name != "mae"


# ==============================================================================
# 3. GPU-Accelerated Exact Multi-View Ruzicka + Tanimoto + PhysChem + LM Kernels
# ==============================================================================
@torch.no_grad()
def ruzicka_kernel_gpu(X_a, X_b, chunk_size=1024):
    """Exact Ruzicka (continuous Tanimoto) similarity matrix K[i, j] = sum(min)/sum(max)."""
    A = torch.nan_to_num(torch.as_tensor(X_a, dtype=torch.float32, device=DEVICE), nan=0.0, posinf=0.0, neginf=0.0).clamp(min=0.0)
    B = torch.nan_to_num(torch.as_tensor(X_b, dtype=torch.float32, device=DEVICE), nan=0.0, posinf=0.0, neginf=0.0).clamp(min=0.0)
    n_a, n_b = A.shape[0], B.shape[0]
    out = torch.empty((n_a, n_b), dtype=torch.float32, device=DEVICE)
    sA = A.sum(dim=1, keepdim=True)
    sB = B.sum(dim=1, keepdim=True).T
    for i in range(0, n_a, chunk_size):
        ie = min(n_a, i + chunk_size)
        Ai = A[i:ie]
        sAi = sA[i:ie]
        for j in range(0, n_b, chunk_size):
            je = min(n_b, j + chunk_size)
            Bj = B[j:je]
            l1 = torch.cdist(Ai, Bj, p=1.0)
            tot = sAi + sB[:, j:je]
            num = (tot - l1).clamp(min=0.0)
            den = (tot + l1).clamp(min=1e-8)
            out[i:ie, j:je] = torch.nan_to_num(num / den, nan=0.0, posinf=1.0, neginf=0.0)
    return out


@torch.no_grad()
def tanimoto_binary_gpu(X_a, X_b):
    """Exact binary Tanimoto similarity matrix via matrix multiply on GPU."""
    A = torch.nan_to_num(torch.as_tensor((X_a > 0).astype(np.float32), device=DEVICE), nan=0.0)
    B = torch.nan_to_num(torch.as_tensor((X_b > 0).astype(np.float32), device=DEVICE), nan=0.0)
    dot = A @ B.T
    sA = A.sum(dim=1, keepdim=True)
    sB = B.sum(dim=1, keepdim=True).T
    den = (sA + sB - dot).clamp(min=1e-8)
    return torch.nan_to_num((dot / den).clamp(0.0, 1.0), nan=0.0)


@torch.no_grad()
def rbf_kernel_gpu(X_a, X_b, gamma=None):
    A = torch.nan_to_num(torch.as_tensor(X_a, dtype=torch.float32, device=DEVICE), nan=0.0, posinf=0.0, neginf=0.0)
    B = torch.nan_to_num(torch.as_tensor(X_b, dtype=torch.float32, device=DEVICE), nan=0.0, posinf=0.0, neginf=0.0)
    d2 = torch.cdist(A, B, p=2.0).pow(2).clamp(min=0.0, max=1e6)
    if gamma is None:
        gamma = 1.0 / max(1.0, float(A.shape[1]))
    return torch.nan_to_num(torch.exp(-gamma * d2), nan=0.0)


@torch.no_grad()
def cosine_rbf_kernel_gpu(X_a, X_b, scale=1.5):
    A = torch.nan_to_num(torch.as_tensor(X_a, dtype=torch.float32, device=DEVICE), nan=0.0, posinf=0.0, neginf=0.0)
    B = torch.nan_to_num(torch.as_tensor(X_b, dtype=torch.float32, device=DEVICE), nan=0.0, posinf=0.0, neginf=0.0)
    A = F.normalize(A, p=2, dim=1, eps=1e-6)
    B = F.normalize(B, p=2, dim=1, eps=1e-6)
    cos = (A @ B.T).clamp(-1.0, 1.0)
    return torch.nan_to_num(torch.exp(-scale * (1.0 - cos)), nan=0.0)


def build_multiview_kernels(bank, tr_idx, te_idx, phys_tr, phys_te, xfer_tr=None, xfer_te=None):
    """Returns dict of (K_tr_tr, K_te_tr) on CPU float32 for 5 orthogonal views."""
    # View 1: Circular ECFP4 + ECFP6 count Ruzicka
    ecfp_tr = np.hstack([bank["ecfp4"][tr_idx], bank["ecfp6"][tr_idx]])
    ecfp_te = np.hstack([bank["ecfp4"][te_idx], bank["ecfp6"][te_idx]])
    K_ecfp_tt = ruzicka_kernel_gpu(ecfp_tr, ecfp_tr).cpu().numpy()
    K_ecfp_et = ruzicka_kernel_gpu(ecfp_te, ecfp_tr).cpu().numpy()

    # View 2: Pharmacophore FCFP4 + AtomPair + TopologicalTorsion count Ruzicka
    ph_tr = np.hstack([bank["fcfp4"][tr_idx], bank["ap"][tr_idx], bank["tt"][tr_idx]])
    ph_te = np.hstack([bank["fcfp4"][te_idx], bank["ap"][te_idx], bank["tt"][te_idx]])
    K_ph_tt = ruzicka_kernel_gpu(ph_tr, ph_tr).cpu().numpy()
    K_ph_et = ruzicka_kernel_gpu(ph_te, ph_tr).cpu().numpy()

    # View 3: Avalon + MACCS binary Tanimoto + ErG RBF
    st_tr = np.hstack([bank["avalon"][tr_idx], bank["maccs"][tr_idx]])
    st_te = np.hstack([bank["avalon"][te_idx], bank["maccs"][te_idx]])
    K_st_tt = (
        0.65 * tanimoto_binary_gpu(st_tr, st_tr)
        + 0.35 * rbf_kernel_gpu(bank["erg"][tr_idx], bank["erg"][tr_idx], gamma=1.0 / 60.0)
    ).cpu().numpy()
    K_st_et = (
        0.65 * tanimoto_binary_gpu(st_te, st_tr)
        + 0.35 * rbf_kernel_gpu(bank["erg"][te_idx], bank["erg"][tr_idx], gamma=1.0 / 60.0)
    ).cpu().numpy()

    # View 4: 2D + 3D + MedChem (+ optional Cross-ADMET) RBF
    if xfer_tr is not None and xfer_tr.shape[1] > 0:
        d_tr = np.hstack([phys_tr, xfer_tr * 1.35])
        d_te = np.hstack([phys_te, xfer_te * 1.35])
    else:
        d_tr, d_te = phys_tr, phys_te
    gamma_p = 1.0 / max(1.0, float(d_tr.shape[1]) * 0.75)
    K_phys_tt = rbf_kernel_gpu(d_tr, d_tr, gamma=gamma_p).cpu().numpy()
    K_phys_et = rbf_kernel_gpu(d_te, d_tr, gamma=gamma_p).cpu().numpy()

    # View 5: Self-supervised SMILES LM Cosine-RBF (automatically handles ChemBERTa-77M-MLM or dual-LM)
    mf_active = float(np.std(bank["molformer"][tr_idx])) > 1e-4
    if mf_active:
        K_lm_tt = (
            0.65 * cosine_rbf_kernel_gpu(bank["molformer"][tr_idx], bank["molformer"][tr_idx], scale=2.0)
            + 0.35 * cosine_rbf_kernel_gpu(bank["chemberta"][tr_idx], bank["chemberta"][tr_idx], scale=2.0)
        ).cpu().numpy()
        K_lm_et = (
            0.65 * cosine_rbf_kernel_gpu(bank["molformer"][te_idx], bank["molformer"][tr_idx], scale=2.0)
            + 0.35 * cosine_rbf_kernel_gpu(bank["chemberta"][te_idx], bank["chemberta"][tr_idx], scale=2.0)
        ).cpu().numpy()
    else:
        K_lm_tt = cosine_rbf_kernel_gpu(bank["chemberta"][tr_idx], bank["chemberta"][tr_idx], scale=2.0).cpu().numpy()
        K_lm_et = cosine_rbf_kernel_gpu(bank["chemberta"][te_idx], bank["chemberta"][tr_idx], scale=2.0).cpu().numpy()

    return {
        "ecfp": (K_ecfp_tt, K_ecfp_et),
        "pharm": (K_ph_tt, K_ph_et),
        "struct": (K_st_tt, K_st_et),
        "phys": (K_phys_tt, K_phys_et),
        "lm": (K_lm_tt, K_lm_et),
    }


def solve_krr_gpu(K_tr, y_tr, K_va, lam=1.0):
    """Exact Kernel Ridge Regression solved on GPU via Cholesky / linear solve."""
    K_t = torch.as_tensor(K_tr, dtype=torch.float64, device=DEVICE)
    n = K_t.shape[0]
    K_t = K_t + lam * torch.eye(n, dtype=torch.float64, device=DEVICE)
    y_t = torch.as_tensor(y_tr, dtype=torch.float64, device=DEVICE).unsqueeze(1)
    try:
        L = torch.linalg.cholesky(K_t)
        alpha = torch.cholesky_solve(y_t, L)
    except Exception:
        alpha = torch.linalg.solve(K_t + 1e-4 * torch.eye(n, dtype=torch.float64, device=DEVICE), y_t)
    Kv = torch.as_tensor(K_va, dtype=torch.float64, device=DEVICE)
    pred = (Kv @ alpha).squeeze(1).cpu().numpy()
    return pred


def solve_klr_gpu(K_tr, y_tr, K_va, lam=1.0, steps=120):
    """Exact Kernel Logistic Regression via Newton-IRLS / L-BFGS on GPU."""
    K_t = torch.as_tensor(K_tr, dtype=torch.float32, device=DEVICE)
    Kv = torch.as_tensor(K_va, dtype=torch.float32, device=DEVICE)
    y_t = torch.as_tensor(y_tr, dtype=torch.float32, device=DEVICE)
    n = K_t.shape[0]
    pos_rate = float(np.clip(y_tr.mean(), 1e-4, 1.0 - 1e-4))
    bias = nn.Parameter(torch.tensor([math.log(pos_rate / (1.0 - pos_rate))], dtype=torch.float32, device=DEVICE))
    alpha = nn.Parameter(torch.zeros(n, dtype=torch.float32, device=DEVICE))

    opt = torch.optim.LBFGS([alpha, bias], lr=1.0, max_iter=steps, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        logits = K_t @ alpha + bias
        bce = F.binary_cross_entropy_with_logits(logits, y_t, reduction="sum")
        reg = 0.5 * lam * torch.dot(alpha, K_t @ alpha)
        loss = bce + reg
        loss.backward()
        return loss

    opt.step(closure)
    with torch.no_grad():
        val_logits = (Kv @ alpha + bias).cpu().numpy()
    return expit(val_logits)


def solve_k_l1_gpu(K_tr, y_tr, K_va, lam=0.5, steps=150):
    """Exact Kernel Huber/L1 Regression on GPU for MAE-optimal regression."""
    K_t = torch.as_tensor(K_tr, dtype=torch.float32, device=DEVICE)
    Kv = torch.as_tensor(K_va, dtype=torch.float32, device=DEVICE)
    y_t = torch.as_tensor(y_tr, dtype=torch.float32, device=DEVICE)
    n = K_t.shape[0]
    # Warm-start alpha from exact KRR on GPU for ultra-fast L-BFGS convergence
    med = float(np.median(y_tr))
    K_d = torch.as_tensor(K_tr, dtype=torch.float64, device=DEVICE)
    y_c = torch.as_tensor(y_tr - med, dtype=torch.float64, device=DEVICE).unsqueeze(1)
    try:
        alpha0 = torch.linalg.solve(K_d + max(lam, 0.2) * torch.eye(n, dtype=torch.float64, device=DEVICE), y_c).squeeze(1).float()
    except Exception:
        alpha0 = torch.zeros(n, dtype=torch.float32, device=DEVICE)
    bias = nn.Parameter(torch.tensor([med], dtype=torch.float32, device=DEVICE))
    alpha = nn.Parameter(alpha0)
    opt = torch.optim.LBFGS([alpha, bias], lr=1.0, max_iter=min(steps, 60), line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        pred = K_t @ alpha + bias
        # Smooth L1 (Huber with small beta=0.05 approximates exact MAE cleanly!)
        l1 = F.smooth_l1_loss(pred, y_t, beta=0.05, reduction="sum")
        reg = 0.5 * lam * torch.dot(alpha, K_t @ alpha)
        loss = l1 + reg
        loss.backward()
        return loss

    opt.step(closure)
    with torch.no_grad():
        return (Kv @ alpha + bias).cpu().numpy()


def fit_predict_multikernel_cv(bank, tr_idx, y_tr, te_idx, folds, task_type, metric_name, phys_tr, phys_te, xfer_tr=None, xfer_te=None):
    """
    Fits exact multi-view kernel machine with inner CV weight & lambda selection strictly on folds.
    Returns (oof_pred, test_pred, sim_oof_feats, sim_test_feats).
    """
    kernels = build_multiview_kernels(bank, tr_idx, te_idx, phys_tr, phys_te, xfer_tr, xfer_te)
    views = ["ecfp", "pharm", "struct", "phys", "lm"]

    if len(tr_idx) > 4500:
        weight_presets = [
            (0.28, 0.24, 0.14, 0.16, 0.18),
            (0.35, 0.30, 0.15, 0.10, 0.10),
        ]
        lam_grid = [0.4, 1.8] if task_type != "binary" else [0.8, 3.0]
    else:
        weight_presets = [
            (0.28, 0.24, 0.14, 0.16, 0.18),  # Balanced multi-view
            (0.35, 0.30, 0.15, 0.10, 0.10),  # Fingerprint-heavy (toxicity/CYP)
            (0.15, 0.15, 0.10, 0.35, 0.25),  # PhysChem+LM-heavy (Lipo/AqSol/Caco2/BBB)
            (0.20, 0.20, 0.10, 0.20, 0.30),  # LM-heavy (small-N generalization)
        ]
        lam_grid = [0.05, 0.2, 0.8, 3.0] if task_type != "binary" else [0.1, 0.5, 2.0, 8.0]

    # Target transform for Spearman
    y_work = y_tr.astype(np.float64).copy()
    if metric_name == "spearman":
        y_log = np.log1p(np.maximum(0.0, y_work))
        y_rank = rankdata(y_work) / float(len(y_work))
        y_fit = 0.5 * (y_log - y_log.mean()) / (y_log.std() + 1e-8) + 0.5 * (y_rank - 0.5) * 3.46
    else:
        y_fit = y_work

    n_tr = len(tr_idx)
    n_te = len(te_idx)
    n_folds = int(folds.max()) + 1

    # Also build per-view OOF predictions so we can both pick best combo AND expose OOF kernel-neighbor features
    best_score = -1e9 if higher_is_better(metric_name) else 1e9
    best_oof = None
    best_cfg = None

    for w in weight_presets:
        K_tt = sum(wi * kernels[v][0] for wi, v in zip(w, views))
        for lam in lam_grid:
            oof = np.zeros(n_tr, dtype=np.float64)
            for f in range(n_folds):
                va_m = folds == f
                tr_m = ~va_m
                K_f_tr = K_tt[np.ix_(tr_m, tr_m)]
                K_f_va = K_tt[np.ix_(va_m, tr_m)]
                if task_type == "binary":
                    oof[va_m] = solve_klr_gpu(K_f_tr, y_fit[tr_m], K_f_va, lam=lam, steps=45 if n_tr > 4500 else 80)
                elif metric_name == "mae":
                    oof[va_m] = solve_k_l1_gpu(K_f_tr, y_fit[tr_m], K_f_va, lam=lam, steps=40 if n_tr > 4500 else 80)
                else:
                    oof[va_m] = solve_krr_gpu(K_f_tr, y_fit[tr_m], K_f_va, lam=lam)
            sc = compute_metric(y_tr, oof, metric_name)
            is_better = (sc > best_score) if higher_is_better(metric_name) else (sc < best_score)
            if is_better:
                best_score = sc
                best_oof = oof.copy()
                best_cfg = (w, lam)

    # Fit best config across 5 folds + full train_val average for test prediction
    w_best, lam_best = best_cfg
    K_tt_best = sum(wi * kernels[v][0] for wi, v in zip(w_best, views))
    K_et_best = sum(wi * kernels[v][1] for wi, v in zip(w_best, views))

    test_preds = []
    for f in range(n_folds):
        tr_m = folds != f
        if task_type == "binary":
            p = solve_klr_gpu(K_tt_best[np.ix_(tr_m, tr_m)], y_fit[tr_m], K_et_best[:, tr_m], lam=lam_best, steps=100)
        elif metric_name == "mae":
            p = solve_k_l1_gpu(K_tt_best[np.ix_(tr_m, tr_m)], y_fit[tr_m], K_et_best[:, tr_m], lam=lam_best, steps=120)
        else:
            p = solve_krr_gpu(K_tt_best[np.ix_(tr_m, tr_m)], y_fit[tr_m], K_et_best[:, tr_m], lam=lam_best)
        test_preds.append(p)
    # Full train_val fit as well (blended 50/50 with 5-fold bag)
    if task_type == "binary":
        p_full = solve_klr_gpu(K_tt_best, y_fit, K_et_best, lam=lam_best, steps=120)
    elif metric_name == "mae":
        p_full = solve_k_l1_gpu(K_tt_best, y_fit, K_et_best, lam=lam_best, steps=140)
    else:
        p_full = solve_krr_gpu(K_tt_best, y_fit, K_et_best, lam=lam_best)
    test_pred = 0.5 * np.mean(test_preds, axis=0) + 0.5 * p_full

    # Build strictly out-of-fold local chemical-neighborhood similarity features for downstream GBDT/NN
    def _neigh_feats(K_q_tr, y_ref):
        # Top-k similarity weighted target + max/top5 mean similarity
        k5 = min(5, K_q_tr.shape[1])
        k15 = min(15, K_q_tr.shape[1])
        part5 = np.argpartition(-K_q_tr, k5 - 1, axis=1)[:, :k5]
        s5 = np.take_along_axis(K_q_tr, part5, axis=1)
        y5 = y_ref[part5]
        w5 = np.maximum(s5, 1e-6) ** 3
        pred5 = (w5 * y5).sum(axis=1) / w5.sum(axis=1)

        part15 = np.argpartition(-K_q_tr, k15 - 1, axis=1)[:, :k15]
        s15 = np.take_along_axis(K_q_tr, part15, axis=1)
        y15 = y_ref[part15]
        w15 = np.maximum(s15, 1e-6) ** 3
        pred15 = (w15 * y15).sum(axis=1) / w15.sum(axis=1)

        return np.column_stack([s5.max(axis=1), s5.mean(axis=1), pred5, pred15])

    sim_oof = np.zeros((n_tr, 8), dtype=np.float32)
    for f in range(n_folds):
        va_m = folds == f
        tr_m = ~va_m
        f_ecfp = _neigh_feats(kernels["ecfp"][0][np.ix_(va_m, tr_m)], y_fit[tr_m])
        f_lm = _neigh_feats(kernels["lm"][0][np.ix_(va_m, tr_m)], y_fit[tr_m])
        sim_oof[va_m] = np.hstack([f_ecfp, f_lm])

    sim_test = np.hstack([
        _neigh_feats(kernels["ecfp"][1], y_fit),
        _neigh_feats(kernels["lm"][1], y_fit),
    ]).astype(np.float32)

    return best_oof, test_pred, sim_oof, sim_test, best_score


# ==============================================================================
# 4. Strictly Leakage-Sanitized Cross-ADMET Transfer Bank (PRISM-XTransfer)
# ==============================================================================
def build_sanitized_cross_admet_features(
    target_name,
    target_tr_idx,
    target_te_idx,
    aux_datasets,
    bank,
    seed=1,
):
    """
    For target endpoint T, trains auxiliary ADMET predictors on every A != T AFTER
    removing EVERY molecule from A whose canonical SMILES, InChIKey-14, OR Bemis-Murcko
    scaffold overlaps with T's test set.
    Also uses 5-fold scaffold OOF predictions for any molecule in T's train_val that
    overlaps with A, eliminating train/test covariate shift and preventing leakage.
    Returns: (xfer_tr, xfer_te, audit_log)
    """
    te_canon = set(bank["canon"][target_te_idx].tolist())
    te_ik14 = set(bank["inchikey14"][target_te_idx].tolist())
    te_scaf = set(s for s in bank["scaffold"][target_te_idx].tolist() if s != "")

    xfer_tr_cols = []
    xfer_te_cols = []
    audit = {"target": target_name, "aux_tasks": {}}

    # Pre-normalize global phys features once on non-test bank subset (fit per aux task cleanly)
    tr_canon_arr = bank["canon"][target_tr_idx]
    tr_ik14_arr = bank["inchikey14"][target_tr_idx]
    tr_scaf_arr = bank["scaffold"][target_tr_idx]

    for aux_name, aux_info in aux_datasets.items():
        if aux_name == target_name:
            continue
        aux_idx = aux_info["idx"]
        aux_y = aux_info["y"]
        aux_type = aux_info["task_type"]

        # HARD ZERO-LEAKAGE FILTER: exclude any aux molecule sharing SMILES, InChIKey-14, or Murcko scaffold with T_test
        keep_mask = np.array(
            [
                (bank["canon"][i] not in te_canon)
                and (bank["inchikey14"][i] not in te_ik14)
                and (bank["scaffold"][i] == "" or bank["scaffold"][i] not in te_scaf)
                for i in aux_idx
            ],
            dtype=bool,
        )
        dropped = int((~keep_mask).sum())
        clean_idx = aux_idx[keep_mask]
        clean_y = aux_y[keep_mask]
        if len(clean_idx) < 80:
            continue

        # Assert zero leakage explicitly!
        assert len(set(bank["canon"][clean_idx].tolist()) & te_canon) == 0
        assert len(set(bank["inchikey14"][clean_idx].tolist()) & te_ik14) == 0
        assert len(set(s for s in bank["scaffold"][clean_idx].tolist() if s != "") & te_scaf) == 0

        # Subsample giant CYP datasets to max 4500 stratified for fast exact kernel auxiliary predictor
        if len(clean_idx) > 4500:
            rng = np.random.RandomState(seed * 97 + abs(hash(aux_name)) % 10000)
            sel = rng.choice(len(clean_idx), size=4500, replace=False)
            clean_idx = clean_idx[sel]
            clean_y = clean_y[sel]

        # Standardize auxiliary target
        y_a = clean_y.astype(np.float64).copy()
        if aux_info["metric"] == "spearman":
            y_a = np.log1p(np.maximum(0.0, y_a))
        if aux_type != "binary":
            y_a = (y_a - y_a.mean()) / (y_a.std() + 1e-8)

        # Build fast 3-view composite kernel (ECFP + LM + Phys) on clean_idx
        phys_all_a = np.hstack([bank["rdkit2d"][clean_idx], bank["medchem"][clean_idx]])
        sc = RobustScaler().fit(phys_all_a)
        p_a = np.clip(sc.transform(phys_all_a), -8, 8).astype(np.float32)
        p_tr = np.clip(sc.transform(np.hstack([bank["rdkit2d"][target_tr_idx], bank["medchem"][target_tr_idx]])), -8, 8).astype(np.float32)
        p_te = np.clip(sc.transform(np.hstack([bank["rdkit2d"][target_te_idx], bank["medchem"][target_te_idx]])), -8, 8).astype(np.float32)

        use_cb_lm = float(np.std(bank["molformer"][clean_idx])) < 1e-4
        lm_key = "chemberta" if use_cb_lm else "molformer"
        K_aa = (
            0.40 * ruzicka_kernel_gpu(bank["ecfp4"][clean_idx], bank["ecfp4"][clean_idx])
            + 0.35 * cosine_rbf_kernel_gpu(bank[lm_key][clean_idx], bank[lm_key][clean_idx], scale=2.0)
            + 0.25 * rbf_kernel_gpu(p_a, p_a, gamma=1.0 / max(1.0, p_a.shape[1]))
        ).cpu().numpy()
        K_tr_a = (
            0.40 * ruzicka_kernel_gpu(bank["ecfp4"][target_tr_idx], bank["ecfp4"][clean_idx])
            + 0.35 * cosine_rbf_kernel_gpu(bank[lm_key][target_tr_idx], bank[lm_key][clean_idx], scale=2.0)
            + 0.25 * rbf_kernel_gpu(p_tr, p_a, gamma=1.0 / max(1.0, p_a.shape[1]))
        ).cpu().numpy()
        K_te_a = (
            0.40 * ruzicka_kernel_gpu(bank["ecfp4"][target_te_idx], bank["ecfp4"][clean_idx])
            + 0.35 * cosine_rbf_kernel_gpu(bank[lm_key][target_te_idx], bank[lm_key][clean_idx], scale=2.0)
            + 0.25 * rbf_kernel_gpu(p_te, p_a, gamma=1.0 / max(1.0, p_a.shape[1]))
        ).cpu().numpy()

        # Predict T_test from full sanitized A
        if aux_type == "binary":
            pred_te = solve_klr_gpu(K_aa, y_a, K_te_a, lam=1.5, steps=60)
            pred_te = logit(np.clip(pred_te, 1e-4, 1.0 - 1e-4))
        else:
            pred_te = solve_krr_gpu(K_aa, y_a, K_te_a, lam=0.8)

        # Predict T_train_val strictly out-of-fold wrt A's scaffolds so overlapping molecules aren't overfit!
        a_folds = make_scaffold_folds(bank["scaffold"][clean_idx], y_a, n_splits=5, seed=seed, is_clf=(aux_type == "binary"))
        a_scaf_to_fold = {}
        a_ik_to_fold = {}
        for idx_pos, g_idx in enumerate(clean_idx):
            f_id = int(a_folds[idx_pos])
            sc_s = bank["scaffold"][g_idx]
            if sc_s != "":
                a_scaf_to_fold[sc_s] = f_id
            a_ik_to_fold[bank["inchikey14"][g_idx]] = f_id

        pred_tr = np.zeros(len(target_tr_idx), dtype=np.float64)
        assigned_fold = np.full(len(target_tr_idx), -1, dtype=np.int64)
        for j in range(len(target_tr_idx)):
            ik_j = tr_ik14_arr[j]
            sc_j = tr_scaf_arr[j]
            if ik_j in a_ik_to_fold:
                assigned_fold[j] = a_ik_to_fold[ik_j]
            elif sc_j in a_scaf_to_fold:
                assigned_fold[j] = a_scaf_to_fold[sc_j]

        # Non-overlapping T_train_val molecules predicted by full A; overlapping ones predicted by fold excluding their scaffold!
        non_ov = assigned_fold == -1
        if non_ov.any():
            if aux_type == "binary":
                p = solve_klr_gpu(K_aa, y_a, K_tr_a[non_ov], lam=1.5, steps=60)
                pred_tr[non_ov] = logit(np.clip(p, 1e-4, 1.0 - 1e-4))
            else:
                pred_tr[non_ov] = solve_krr_gpu(K_aa, y_a, K_tr_a[non_ov], lam=0.8)
        for f_id in range(5):
            ov_f = assigned_fold == f_id
            if ov_f.any():
                keep_a = a_folds != f_id
                if aux_type == "binary":
                    p = solve_klr_gpu(K_aa[np.ix_(keep_a, keep_a)], y_a[keep_a], K_tr_a[np.ix_(ov_f, keep_a)], lam=1.5, steps=60)
                    pred_tr[ov_f] = logit(np.clip(p, 1e-4, 1.0 - 1e-4))
                else:
                    pred_tr[ov_f] = solve_krr_gpu(K_aa[np.ix_(keep_a, keep_a)], y_a[keep_a], K_tr_a[np.ix_(ov_f, keep_a)], lam=0.8)

        # Standardize transfer column using train_val stats only
        mu, sd = float(pred_tr.mean()), float(pred_tr.std()) + 1e-6
        xfer_tr_cols.append(np.clip((pred_tr - mu) / sd, -5, 5))
        xfer_te_cols.append(np.clip((pred_te - mu) / sd, -5, 5))
        audit["aux_tasks"][aux_name] = {
            "raw_n": int(len(aux_idx)),
            "dropped_test_overlap": dropped,
            "clean_n": int(len(clean_idx)),
        }

    xfer_tr = np.column_stack(xfer_tr_cols).astype(np.float32) if xfer_tr_cols else np.zeros((len(target_tr_idx), 0), dtype=np.float32)
    xfer_te = np.column_stack(xfer_te_cols).astype(np.float32) if xfer_te_cols else np.zeros((len(target_te_idx), 0), dtype=np.float32)
    return xfer_tr, xfer_te, audit


# ==============================================================================
# 5. End-to-End Directed Message-Passing Molecular GNN (PRISM-DMPNN) in PyTorch
# ==============================================================================
ATOM_LIST = [6, 7, 8, 9, 15, 16, 17, 35, 53, 5, 14, 11, 12, 19, 20, 26, 30]
HYB_LIST = [
    Chem.rdchem.HybridizationType.SP,
    Chem.rdchem.HybridizationType.SP2,
    Chem.rdchem.HybridizationType.SP3,
    Chem.rdchem.HybridizationType.SP3D,
    Chem.rdchem.HybridizationType.SP3D2,
]
BOND_TYPES = [
    Chem.rdchem.BondType.SINGLE,
    Chem.rdchem.BondType.DOUBLE,
    Chem.rdchem.BondType.TRIPLE,
    Chem.rdchem.BondType.AROMATIC,
]


def _one_hot(val, choices):
    vec = [0.0] * (len(choices) + 1)
    try:
        vec[choices.index(val)] = 1.0
    except ValueError:
        vec[-1] = 1.0
    return vec


def smiles_to_mol_graph(smi):
    mol = Chem.MolFromSmiles(smi)
    if mol is None or mol.GetNumAtoms() == 0:
        return {
            "x": np.zeros((1, 34), dtype=np.float32),
            "e_src": np.zeros((0,), dtype=np.int64),
            "e_dst": np.zeros((0,), dtype=np.int64),
            "e_attr": np.zeros((0, 9), dtype=np.float32),
            "e_rev": np.zeros((0,), dtype=np.int64),
        }

    x_list = []
    for a in mol.GetAtoms():
        f = (
            _one_hot(a.GetAtomicNum(), ATOM_LIST)
            + _one_hot(a.GetHybridization(), HYB_LIST)
            + [
                min(a.GetTotalDegree(), 6) / 6.0,
                max(-2, min(2, a.GetFormalCharge())) / 2.0,
                min(a.GetTotalNumHs(), 4) / 4.0,
                1.0 if a.GetIsAromatic() else 0.0,
                1.0 if a.IsInRing() else 0.0,
                1.0 if a.IsInRingSize(5) else 0.0,
                1.0 if a.IsInRingSize(6) else 0.0,
                a.GetMass() / 100.0,
                1.0 if a.GetChiralTag() != Chem.rdchem.ChiralType.CHI_UNSPECIFIED else 0.0,
                min(a.GetImplicitValence(), 4) / 4.0,
            ]
        )
        x_list.append(f)

    e_src, e_dst, e_attr, e_rev = [], [], [], []
    for b in mol.GetBonds():
        u, v = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        bf = (
            _one_hot(b.GetBondType(), BOND_TYPES)
            + [
                1.0 if b.GetIsConjugated() else 0.0,
                1.0 if b.IsInRing() else 0.0,
                1.0 if b.GetStereo() != Chem.rdchem.BondStereo.STEREONONE else 0.0,
                1.0 if b.GetIsAromatic() else 0.0,
            ]
        )
        idx_uv = len(e_src)
        e_src.extend([u, v])
        e_dst.extend([v, u])
        e_attr.extend([bf, bf])
        e_rev.extend([idx_uv + 1, idx_uv])

    return {
        "x": np.asarray(x_list, dtype=np.float32),
        "e_src": np.asarray(e_src, dtype=np.int64),
        "e_dst": np.asarray(e_dst, dtype=np.int64),
        "e_attr": np.asarray(e_attr, dtype=np.float32) if e_attr else np.zeros((0, 9), dtype=np.float32),
        "e_rev": np.asarray(e_rev, dtype=np.int64),
    }


def collate_mol_graphs(graphs, globals_arr, y_arr=None):
    xs, srcs, dsts, eattrs, revs, batch_idx = [], [], [], [], [], []
    node_off = 0
    edge_off = 0
    for gi, g in enumerate(graphs):
        n = g["x"].shape[0]
        m = g["e_src"].shape[0]
        xs.append(g["x"])
        batch_idx.append(np.full(n, gi, dtype=np.int64))
        if m > 0:
            srcs.append(g["e_src"] + node_off)
            dsts.append(g["e_dst"] + node_off)
            eattrs.append(g["e_attr"])
            revs.append(g["e_rev"] + edge_off)
        node_off += n
        edge_off += m

    out = {
        "x": torch.as_tensor(np.vstack(xs), dtype=torch.float32, device=DEVICE),
        "batch": torch.as_tensor(np.concatenate(batch_idx), dtype=torch.long, device=DEVICE),
        "n_graphs": len(graphs),
        "glob": torch.as_tensor(globals_arr, dtype=torch.float32, device=DEVICE),
    }
    if srcs:
        out["e_src"] = torch.as_tensor(np.concatenate(srcs), dtype=torch.long, device=DEVICE)
        out["e_dst"] = torch.as_tensor(np.concatenate(dsts), dtype=torch.long, device=DEVICE)
        out["e_attr"] = torch.as_tensor(np.vstack(eattrs), dtype=torch.float32, device=DEVICE)
        out["e_rev"] = torch.as_tensor(np.concatenate(revs), dtype=torch.long, device=DEVICE)
    else:
        out["e_src"] = torch.zeros((0,), dtype=torch.long, device=DEVICE)
        out["e_dst"] = torch.zeros((0,), dtype=torch.long, device=DEVICE)
        out["e_attr"] = torch.zeros((0, 9), dtype=torch.float32, device=DEVICE)
        out["e_rev"] = torch.zeros((0,), dtype=torch.long, device=DEVICE)
    if y_arr is not None:
        out["y"] = torch.as_tensor(y_arr, dtype=torch.float32, device=DEVICE)
    return out


class PrismDMPNN(nn.Module):
    """Directed Bond Message-Passing GNN + Attentive Readout + Gated Global Fusion."""

    def __init__(self, node_dim, edge_dim, glob_dim, hidden=192, depth=3, dropout=0.20):
        super().__init__()
        self.depth = depth
        self.e_init = nn.Sequential(
            nn.Linear(node_dim + edge_dim, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
        )
        self.msg_layers = nn.ModuleList([nn.Linear(hidden, hidden) for _ in range(depth)])
        self.msg_norms = nn.ModuleList([nn.LayerNorm(hidden) for _ in range(depth)])
        self.node_out = nn.Sequential(
            nn.Linear(node_dim + hidden, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Dropout(dropout),
        )
        self.att_gate = nn.Sequential(nn.Linear(hidden, hidden // 2), nn.Tanh(), nn.Linear(hidden // 2, 1))
        self.glob_enc = nn.Sequential(
            nn.Linear(glob_dim, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
        )
        self.fusion_gate = nn.Linear(hidden * 3, hidden * 3)
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden * 3, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(hidden, 1),
        )
        self.drop = nn.Dropout(dropout)

    def forward(self, batch_dict):
        x = batch_dict["x"]
        e_src = batch_dict["e_src"]
        e_dst = batch_dict["e_dst"]
        e_attr = batch_dict["e_attr"]
        e_rev = batch_dict["e_rev"]
        b_idx = batch_dict["batch"]
        n_graphs = batch_dict["n_graphs"]
        n_nodes = x.shape[0]
        H = self.msg_layers[0].in_features

        if e_src.numel() > 0:
            h0 = self.e_init(torch.cat([x[e_src], e_attr], dim=-1))
            h = h0
            for t in range(self.depth):
                # Aggregate incoming directed edge messages per node
                node_sum = torch.zeros((n_nodes, H), device=x.device, dtype=h.dtype)
                node_sum.index_add_(0, e_dst, h)
                # Subtract reverse edge message (Chemprop directed non-backtracking!)
                msg = node_sum[e_src] - h[e_rev]
                h = self.msg_norms[t](h + self.drop(F.silu(self.msg_layers[t](msg) + h0)))
            node_in = torch.zeros((n_nodes, H), device=x.device, dtype=h.dtype)
            node_in.index_add_(0, e_dst, h)
        else:
            node_in = torch.zeros((n_nodes, H), device=x.device, dtype=x.dtype)

        h_node = self.node_out(torch.cat([x, node_in], dim=-1))

        # Attentive + Mean graph readout
        att_logits = self.att_gate(h_node).squeeze(-1)
        # Segment-wise softmax stabilization
        max_per_g = torch.full((n_graphs,), -1e9, device=x.device, dtype=h_node.dtype)
        max_per_g.scatter_reduce_(0, b_idx, att_logits, reduce="amax", include_self=True)
        att_exp = torch.exp((att_logits - max_per_g[b_idx]).clamp(-20, 20))
        att_den = torch.zeros((n_graphs,), device=x.device, dtype=h_node.dtype)
        att_den.index_add_(0, b_idx, att_exp)
        att_w = (att_exp / att_den[b_idx].clamp(min=1e-8)).unsqueeze(-1)

        g_att = torch.zeros((n_graphs, H), device=x.device, dtype=h_node.dtype)
        g_att.index_add_(0, b_idx, h_node * att_w)

        g_cnt = torch.zeros((n_graphs, 1), device=x.device, dtype=h_node.dtype)
        g_cnt.index_add_(0, b_idx, torch.ones((n_nodes, 1), device=x.device, dtype=h_node.dtype))
        g_mean = torch.zeros((n_graphs, H), device=x.device, dtype=h_node.dtype)
        g_mean.index_add_(0, b_idx, h_node)
        g_mean = g_mean / g_cnt.clamp(min=1.0)

        g_glob = self.glob_enc(batch_dict["glob"])
        fused = torch.cat([g_att, g_mean, g_glob], dim=-1)
        fused = fused * torch.sigmoid(self.fusion_gate(fused))
        return self.head(fused).squeeze(-1)


def _pairwise_rank_loss(pred, target):
    """Differentiable pairwise ranking loss directly aligned with Spearman rank correlation."""
    diff_t = target.unsqueeze(1) - target.unsqueeze(0)
    diff_p = pred.unsqueeze(1) - pred.unsqueeze(0)
    mask = diff_t > 1e-4
    if mask.sum() == 0:
        return F.smooth_l1_loss(pred, target)
    rank_loss = F.softplus(-3.0 * diff_p[mask]).mean()
    return 0.65 * rank_loss + 0.35 * F.smooth_l1_loss(pred, target, beta=0.5)


def train_predict_dmpnn_cv(graphs_tr, graphs_te, glob_tr, glob_te, y_tr, folds, task_type, metric_name, seed=1):
    """5-fold scaffold-CV training of PRISM-DMPNN on GPU."""
    torch.manual_seed(seed * 313 + 7)
    np.random.seed(seed * 313 + 7)

    n_tr = len(graphs_tr)
    n_te = len(graphs_te)
    n_folds = int(folds.max()) + 1

    # Target scaling for neural training
    y_work = y_tr.astype(np.float32).copy()
    y_mu, y_sd = 0.0, 1.0
    if task_type != "binary":
        if metric_name == "spearman":
            y_work = np.log1p(np.maximum(0.0, y_work))
        y_mu, y_sd = float(y_work.mean()), float(y_work.std()) + 1e-6
        y_work = (y_work - y_mu) / y_sd

    oof = np.zeros(n_tr, dtype=np.float64)
    te_preds = []

    epochs = 42 if n_tr < 2500 else (28 if n_tr < 6500 else 22)
    bs = 64 if n_tr < 2500 else (128 if n_tr < 5500 else 256)

    for f in range(n_folds):
        torch.manual_seed(seed * 1000 + f * 37)
        va_idx = np.where(folds == f)[0]
        tr_idx = np.where(folds != f)[0]

        model = PrismDMPNN(node_dim=34, edge_dim=9, glob_dim=glob_tr.shape[1], hidden=160, depth=3, dropout=0.22).to(DEVICE)
        opt = torch.optim.AdamW(model.parameters(), lr=1.2e-3, weight_decay=2e-3)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=5e-5)

        best_val_loss = 1e9
        best_va_pred = None
        best_state = None
        rng = np.random.RandomState(seed * 500 + f)

        for ep in range(epochs):
            model.train()
            perm = rng.permutation(tr_idx)
            for i in range(0, len(perm), bs):
                b_ids = perm[i : i + bs]
                if len(b_ids) < 2:
                    continue
                b = collate_mol_graphs([graphs_tr[k] for k in b_ids], glob_tr[b_ids], y_work[b_ids])
                opt.zero_grad()
                out = model(b)
                if task_type == "binary":
                    yt = b["y"] * 0.96 + 0.02
                    loss = F.binary_cross_entropy_with_logits(out, yt)
                elif metric_name == "mae":
                    loss = F.smooth_l1_loss(out, b["y"], beta=0.05)
                elif metric_name == "spearman":
                    loss = _pairwise_rank_loss(out, b["y"])
                else:
                    loss = F.mse_loss(out, b["y"])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
            sched.step()

            # Checkpoint strictly on smooth validation LOSS (eliminates OOF metric optimism bias!)
            if ep >= 6 or ep == epochs - 1:
                model.eval()
                vp_t = []
                with torch.no_grad():
                    for i in range(0, len(va_idx), 256):
                        b_ids = va_idx[i : i + 256]
                        b = collate_mol_graphs([graphs_tr[k] for k in b_ids], glob_tr[b_ids])
                        vp_t.append(model(b))
                vp_all = torch.cat(vp_t, dim=0)
                y_va_t = torch.as_tensor(y_work[va_idx], dtype=torch.float32, device=DEVICE)
                if task_type == "binary":
                    vloss = float(F.binary_cross_entropy_with_logits(vp_all, y_va_t).item())
                elif metric_name == "mae":
                    vloss = float(F.l1_loss(vp_all, y_va_t).item())
                elif metric_name == "spearman":
                    vloss = float(_pairwise_rank_loss(vp_all, y_va_t).item())
                else:
                    vloss = float(F.mse_loss(vp_all, y_va_t).item())
                if vloss < best_val_loss:
                    best_val_loss = vloss
                    vp_np = vp_all.cpu().numpy()
                    best_va_pred = expit(vp_np) if task_type == "binary" else (vp_np * y_sd + y_mu)
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        oof[va_idx] = best_va_pred
        model.load_state_dict(best_state)
        model.eval()
        tp = []
        with torch.no_grad():
            for i in range(0, n_te, 256):
                b_ids = np.arange(i, min(n_te, i + 256))
                b = collate_mol_graphs([graphs_te[k] for k in b_ids], glob_te[b_ids])
                tp.append(model(b).cpu().numpy())
        tp = np.concatenate(tp)
        te_preds.append(expit(tp) if task_type == "binary" else (tp * y_sd + y_mu))

    return oof, np.mean(te_preds, axis=0)


# ==============================================================================
# 6. Gated Multi-Modal Residual Fusion Network (PRISM-FusionNet) in PyTorch
# ==============================================================================
class PrismFusionNet(nn.Module):
    """5-branch cross-gated residual MLP with modality dropout for out-of-scaffold robustness."""

    def __init__(self, dims, hidden=192, dropout=0.25):
        super().__init__()
        self.dims = dims
        self.branches = nn.ModuleList([
            nn.Sequential(
                nn.Linear(d, hidden),
                nn.LayerNorm(hidden),
                nn.SiLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden, hidden),
                nn.LayerNorm(hidden),
                nn.SiLU(),
            )
            for d in dims
        ])
        self.gate_net = nn.Sequential(
            nn.Linear(hidden * len(dims), hidden),
            nn.SiLU(),
            nn.Linear(hidden, len(dims)),
        )
        self.res_block = nn.Sequential(
            nn.Linear(hidden, hidden * 2),
            nn.GLU(dim=-1),
            nn.Dropout(dropout),
            nn.LayerNorm(hidden),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
        )
        self.head = nn.Sequential(
            nn.Dropout(dropout * 0.5),
            nn.Linear(hidden, 1),
        )

    def forward(self, xs, mod_drop=0.15):
        hs = [br(x) for br, x in zip(self.branches, xs)]
        H = torch.stack(hs, dim=1)  # (B, M, D)
        if self.training and mod_drop > 0:
            # Randomly drop individual branches (never all) to force multi-modal generalization
            keep = (torch.rand((H.shape[0], H.shape[1], 1), device=H.device) > mod_drop).float()
            all_zero = (keep.sum(dim=1, keepdim=True) == 0).float()
            keep = torch.clamp(keep + all_zero, 0.0, 1.0)
            H = H * keep
        flat = H.reshape(H.shape[0], -1)
        w = F.softmax(self.gate_net(flat), dim=-1).unsqueeze(-1)  # (B, M, 1)
        pooled = (H * w).sum(dim=1)
        pooled = pooled + self.res_block(pooled)
        return self.head(pooled).squeeze(-1)


def train_predict_fusionnet_cv(mod_tr_list, mod_te_list, y_tr, folds, task_type, metric_name, seed=1):
    """5-fold scaffold-CV training of PRISM-FusionNet on GPU."""
    torch.manual_seed(seed * 701 + 11)
    np.random.seed(seed * 701 + 11)

    n_tr = len(y_tr)
    n_te = len(mod_te_list[0])
    n_folds = int(folds.max()) + 1
    dims = [m.shape[1] for m in mod_tr_list]

    y_work = y_tr.astype(np.float32).copy()
    y_mu, y_sd = 0.0, 1.0
    if task_type != "binary":
        if metric_name == "spearman":
            y_work = np.log1p(np.maximum(0.0, y_work))
        y_mu, y_sd = float(y_work.mean()), float(y_work.std()) + 1e-6
        y_work = (y_work - y_mu) / y_sd

    Xtr_t = [torch.as_tensor(m, dtype=torch.float32, device=DEVICE) for m in mod_tr_list]
    Xte_t = [torch.as_tensor(m, dtype=torch.float32, device=DEVICE) for m in mod_te_list]
    y_t = torch.as_tensor(y_work, dtype=torch.float32, device=DEVICE)

    oof = np.zeros(n_tr, dtype=np.float64)
    te_preds = []
    epochs = 65 if n_tr < 2500 else 40
    bs = 64 if n_tr < 2500 else 128

    for f in range(n_folds):
        torch.manual_seed(seed * 2000 + f * 53)
        va_idx = np.where(folds == f)[0]
        tr_idx = np.where(folds != f)[0]

        model = PrismFusionNet(dims=dims, hidden=192, dropout=0.28).to(DEVICE)
        opt = torch.optim.AdamW(model.parameters(), lr=1.0e-3, weight_decay=3e-3)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=3e-5)

        best_val_loss = 1e9
        best_va_pred = None
        best_state = None
        rng = np.random.RandomState(seed * 900 + f)

        for ep in range(epochs):
            model.train()
            perm = rng.permutation(tr_idx)
            for i in range(0, len(perm), bs):
                b = perm[i : i + bs]
                if len(b) < 2:
                    continue
                opt.zero_grad()
                xs = [x[b] for x in Xtr_t]
                out = model(xs, mod_drop=0.18)
                if task_type == "binary":
                    yt = y_t[b] * 0.96 + 0.02
                    loss = F.binary_cross_entropy_with_logits(out, yt)
                elif metric_name == "mae":
                    loss = F.smooth_l1_loss(out, y_t[b], beta=0.05)
                elif metric_name == "spearman":
                    loss = _pairwise_rank_loss(out, y_t[b])
                else:
                    loss = F.mse_loss(out, y_t[b])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
            sched.step()

            # Checkpoint strictly on smooth validation LOSS (eliminates OOF metric optimism bias!)
            if ep >= 8 or ep == epochs - 1:
                model.eval()
                with torch.no_grad():
                    vp_all = model([x[va_idx] for x in Xtr_t], mod_drop=0.0)
                    if task_type == "binary":
                        vloss = float(F.binary_cross_entropy_with_logits(vp_all, y_t[va_idx]).item())
                    elif metric_name == "mae":
                        vloss = float(F.l1_loss(vp_all, y_t[va_idx]).item())
                    elif metric_name == "spearman":
                        vloss = float(_pairwise_rank_loss(vp_all, y_t[va_idx]).item())
                    else:
                        vloss = float(F.mse_loss(vp_all, y_t[va_idx]).item())
                if vloss < best_val_loss:
                    best_val_loss = vloss
                    vp_np = vp_all.cpu().numpy()
                    best_va_pred = expit(vp_np) if task_type == "binary" else (vp_np * y_sd + y_mu)
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        oof[va_idx] = best_va_pred
        model.load_state_dict(best_state)
        model.eval()
        with torch.no_grad():
            tp = model(Xte_t, mod_drop=0.0).cpu().numpy()
        te_preds.append(expit(tp) if task_type == "binary" else (tp * y_sd + y_mu))

    return oof, np.mean(te_preds, axis=0)


# ==============================================================================
# 7. Metric-Aligned GBDT Triad (CatBoost, LightGBM, XGBoost)
# ==============================================================================
def train_predict_gbdts_cv(X_tr, X_te, y_tr, folds, task_type, metric_name, seed=1):
    """Trains CatBoost, LightGBM, and XGBoost on identical 5-fold scaffold split."""
    from catboost import CatBoostClassifier, CatBoostRegressor
    import lightgbm as lgb
    import xgboost as xgb

    n_tr, n_te = len(y_tr), len(X_te)
    n_folds = int(folds.max()) + 1

    # For Spearman, train on log1p(y) to prevent heavy-tail outliers from dominating splits
    if metric_name == "spearman":
        y_fit = np.log1p(np.maximum(0.0, y_tr.astype(np.float64)))
    else:
        y_fit = y_tr.astype(np.float64)

    res = {}
    for name in ("catboost", "lightgbm", "xgboost"):
        oof = np.zeros(n_tr, dtype=np.float64)
        te_list = []

        for f in range(n_folds):
            tr_m = folds != f
            va_m = folds == f
            X_f_tr, y_f_tr = X_tr[tr_m], y_fit[tr_m]
            X_f_va, y_f_va = X_tr[va_m], y_fit[va_m]
            f_seed = int(seed * 100 + f * 13 + 7)

            if name == "catboost":
                use_gpu = torch.cuda.is_available() and (n_tr >= 1200)
                if task_type == "binary":
                    cb_kw = dict(
                        iterations=1100,
                        learning_rate=0.04,
                        depth=6,
                        l2_leaf_reg=6.0,
                        random_seed=f_seed,
                        eval_metric="Logloss",
                        verbose=0,
                    )
                    if use_gpu:
                        cb_kw["task_type"] = "GPU"
                    else:
                        cb_kw["rsm"] = 0.20
                        cb_kw["thread_count"] = 12
                    mdl = CatBoostClassifier(**cb_kw)
                    mdl.fit(X_f_tr, y_f_tr, eval_set=(X_f_va, y_f_va), early_stopping_rounds=80, verbose=False)
                    oof[va_m] = mdl.predict_proba(X_f_va)[:, 1]
                    te_list.append(mdl.predict_proba(X_te)[:, 1])
                else:
                    loss_fn = "MAE" if metric_name == "mae" else "RMSE"
                    cb_kw = dict(
                        iterations=1200,
                        learning_rate=0.04,
                        depth=6,
                        l2_leaf_reg=6.0,
                        loss_function=loss_fn,
                        random_seed=f_seed,
                        verbose=0,
                    )
                    if use_gpu:
                        cb_kw["task_type"] = "GPU"
                    else:
                        cb_kw["rsm"] = 0.20
                        cb_kw["thread_count"] = 12
                    mdl = CatBoostRegressor(**cb_kw)
                    mdl.fit(X_f_tr, y_f_tr, eval_set=(X_f_va, y_f_va), early_stopping_rounds=80, verbose=False)
                    oof[va_m] = mdl.predict(X_f_va)
                    te_list.append(mdl.predict(X_te))

            elif name == "lightgbm":
                common = dict(
                    n_estimators=1600,
                    learning_rate=0.025,
                    num_leaves=31 if n_tr >= 1500 else 15,
                    min_child_samples=15 if n_tr >= 1000 else 8,
                    subsample=0.8,
                    subsample_freq=1,
                    colsample_bytree=0.25,
                    reg_alpha=1.0,
                    reg_lambda=5.0,
                    random_state=f_seed,
                    n_jobs=12,
                    verbosity=-1,
                )
                if task_type == "binary":
                    mdl = lgb.LGBMClassifier(objective="binary", **common)
                    mdl.fit(
                        X_f_tr, y_f_tr,
                        eval_set=[(X_f_va, y_f_va)],
                        callbacks=[lgb.early_stopping(100, verbose=False)],
                    )
                    oof[va_m] = mdl.predict_proba(X_f_va)[:, 1]
                    te_list.append(mdl.predict_proba(X_te)[:, 1])
                else:
                    obj = "regression_l1" if metric_name == "mae" else "regression"
                    mdl = lgb.LGBMRegressor(objective=obj, **common)
                    mdl.fit(
                        X_f_tr, y_f_tr,
                        eval_set=[(X_f_va, y_f_va)],
                        callbacks=[lgb.early_stopping(100, verbose=False)],
                    )
                    oof[va_m] = mdl.predict(X_f_va)
                    te_list.append(mdl.predict(X_te))

            elif name == "xgboost":
                common = dict(
                    n_estimators=1600,
                    learning_rate=0.025,
                    max_depth=5 if n_tr >= 1500 else 4,
                    min_child_weight=5 if n_tr >= 1000 else 2,
                    subsample=0.8,
                    colsample_bytree=0.22,
                    reg_alpha=1.0,
                    reg_lambda=5.0,
                    tree_method="hist",
                    device="cuda" if torch.cuda.is_available() else "cpu",
                    early_stopping_rounds=100,
                    random_state=f_seed,
                    n_jobs=12,
                )
                if task_type == "binary":
                    mdl = xgb.XGBClassifier(objective="binary:logistic", eval_metric="auc" if metric_name == "roc-auc" else "aucpr", **common)
                    mdl.fit(X_f_tr, y_f_tr, eval_set=[(X_f_va, y_f_va)], verbose=False)
                    oof[va_m] = mdl.predict_proba(X_f_va)[:, 1]
                    te_list.append(mdl.predict_proba(X_te)[:, 1])
                else:
                    obj = "reg:absoluteerror" if metric_name == "mae" else "reg:squarederror"
                    mdl = xgb.XGBRegressor(objective=obj, **common)
                    mdl.fit(X_f_tr, y_f_tr, eval_set=[(X_f_va, y_f_va)], verbose=False)
                    oof[va_m] = mdl.predict(X_f_va)
                    te_list.append(mdl.predict(X_te))

        res[name] = (oof, np.mean(te_list, axis=0))
    return res


# ==============================================================================
# 8. Regularized Simplex Meta-Stacker on Scaffold OOF Predictions
# ==============================================================================
def optimize_prism_ensemble(oof_dict, te_dict, y_tr, metric_name, task_type):
    """
    Learns non-negative simplex weights strictly on scaffold-grouped OOF predictions
    with L2 shrinkage toward uniform weights to prevent small-N weight overfitting.
    """
    names = list(oof_dict.keys())
    M = len(names)
    oofs = np.column_stack([oof_dict[k] for k in names])
    tes = np.column_stack([te_dict[k] for k in names])

    # For rank-based metrics (AUROC & Spearman), rank-normalize each model's predictions
    # on a shared CDF scale so calibration differences never distort ensemble ranking!
    if metric_name in ("roc-auc", "spearman"):
        oofs_s = np.column_stack([rankdata(oofs[:, j]) / float(len(y_tr)) for j in range(M)])
        tes_s = np.column_stack([rankdata(tes[:, j]) / float(len(tes)) for j in range(M)])
    elif metric_name == "pr-auc":
        # Logit-space blending preserves extreme tail precision (crucial for AUPRC!)
        oofs_s = np.column_stack([logit(np.clip(oofs[:, j], 1e-4, 1.0 - 1e-4)) for j in range(M)])
        tes_s = np.column_stack([logit(np.clip(tes[:, j], 1e-4, 1.0 - 1e-4)) for j in range(M)])
    else:
        oofs_s, tes_s = oofs, tes

    # Stronger L2 shrinkage toward uniform weights prevents small-N OOF weight overfitting
    shrink = 0.035 if len(y_tr) < 1200 else 0.012
    u = np.ones(M) / float(M)

    def obj(raw_w):
        w = np.exp(raw_w - np.max(raw_w))
        w = w / w.sum()
        pred = oofs_s @ w
        if metric_name == "pr-auc":
            pred = expit(pred)
        sc = compute_metric(y_tr, pred, metric_name)
        reg = shrink * float(np.sum((w - u) ** 2))
        return (-sc + reg) if higher_is_better(metric_name) else (sc + reg)

    # Start from uniform and from best single model + random Dirichlet restarts
    best_x = np.zeros(M)
    best_f = obj(best_x)
    rng = np.random.RandomState(42)
    starts = [np.zeros(M)]
    for j in range(M):
        v = np.full(M, -1.5)
        v[j] = 1.5
        starts.append(v)
    for _ in range(15):
        starts.append(rng.normal(0, 0.8, size=M))

    for s0 in starts:
        r = minimize(obj, s0, method="Nelder-Mead", options={"maxiter": 350, "xatol": 1e-3, "fatol": 1e-5})
        if r.fun < best_f:
            best_f = r.fun
            best_x = r.x

    w_opt = np.exp(best_x - np.max(best_x))
    w_opt = w_opt / w_opt.sum()

    oof_ens = oofs_s @ w_opt
    te_ens = tes_s @ w_opt
    if metric_name == "pr-auc":
        oof_ens = expit(oof_ens)
        te_ens = expit(te_ens)

    oof_score = compute_metric(y_tr, oof_ens, metric_name)
    return oof_ens, te_ens, {k: float(w_opt[i]) for i, k in enumerate(names)}, oof_score
