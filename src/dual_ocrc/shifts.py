"""Unsupervised covariate-shift, label-shift, and domain-separability estimators."""

from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import normalize


def effective_sample_size(weights: np.ndarray) -> float:
    """Compute Kish's effective sample size for non-negative importance weights."""
    w = np.asarray(weights, dtype=np.float64)
    total = float(np.sum(w))
    denom = float(np.sum(w * w))
    if total <= 0.0 or denom <= 0.0:
        return 0.0
    return (total * total) / denom


def estimate_domain_auc(
    source_embeddings: np.ndarray,
    target_embeddings: np.ndarray,
    *,
    c: float = 1.0,
    n_splits: int = 5,
    seed: int = 42,
) -> float:
    """Compute cross-validated ROC-AUC separating source from target embeddings.

    AUC near 0.5 indicates negligible covariate shift; AUC near 1.0 indicates
    severe shift where importance weights may suffer low effective sample size.
    """
    z_src = normalize(np.asarray(source_embeddings, dtype=np.float64), norm="l2")
    z_tgt = normalize(np.asarray(target_embeddings, dtype=np.float64), norm="l2")
    n_src, n_tgt = z_src.shape[0], z_tgt.shape[0]
    if n_src < 2 or n_tgt < 2:
        return 0.5

    x_all = np.vstack([z_src, z_tgt])
    d_all = np.concatenate([np.zeros(n_src, dtype=int), np.ones(n_tgt, dtype=int)])
    k_folds = max(2, min(n_splits, n_src, n_tgt))
    skf = StratifiedKFold(n_splits=k_folds, shuffle=True, random_state=seed)
    oof = np.empty(n_src + n_tgt, dtype=np.float64)
    for tr, va in skf.split(x_all, d_all):
        clf = LogisticRegression(C=c, max_iter=1000, solver="lbfgs")
        clf.fit(x_all[tr], d_all[tr])
        oof[va] = clf.predict_proba(x_all[va])[:, 1]
    return float(roc_auc_score(d_all, oof))


def estimate_covariate_weights(
    source_embeddings: np.ndarray,
    target_embeddings: np.ndarray,
    *,
    c: float = 1.0,
    w_min: float = 0.2,
    w_max: float = 5.0,
    n_splits_oof: int = 5,
    eps: float = 1e-4,
    seed: int = 42,
) -> tuple[np.ndarray, float]:
    """Estimate clipped density-ratio weights p_tgt(z) / p_src(z) via out-of-fold odds.

    Uses L2-normalized frozen embeddings and a regularized binary domain classifier
    (D=0 for source, D=1 for unlabeled target). Under Bayes' rule:
        w(z) = (n_src / n_tgt) * p(D=1 | z) / (1 - p(D=1 | z)).
    """
    z_src = normalize(np.asarray(source_embeddings, dtype=np.float64), norm="l2")
    z_tgt = normalize(np.asarray(target_embeddings, dtype=np.float64), norm="l2")
    n_src, n_tgt = z_src.shape[0], z_tgt.shape[0]

    if n_src < 2 or n_tgt < 2:
        ones = np.ones(n_src, dtype=np.float64)
        return ones, float(n_src)

    x_all = np.vstack([z_src, z_tgt])
    d_all = np.concatenate([np.zeros(n_src, dtype=int), np.ones(n_tgt, dtype=int)])

    n_splits = max(2, min(n_splits_oof, n_src, n_tgt))
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    probs_oof = np.empty(n_src, dtype=np.float64)

    for train_idx, val_idx in skf.split(x_all, d_all):
        src_val = val_idx[val_idx < n_src]
        if src_val.size == 0:
            continue
        clf = LogisticRegression(C=c, max_iter=1000, solver="lbfgs")
        clf.fit(x_all[train_idx], d_all[train_idx])
        probs_oof[src_val] = clf.predict_proba(x_all[src_val])[:, 1]

    probs_oof = np.clip(probs_oof, eps, 1.0 - eps)
    odds = (n_src / n_tgt) * (probs_oof / (1.0 - probs_oof))
    weights = np.clip(odds, w_min, w_max)
    return weights, effective_sample_size(weights)


def estimate_target_priors_em(
    target_probs: np.ndarray,
    source_priors: np.ndarray,
    *,
    max_iter: int = 100,
    tol: float = 1e-6,
    eps: float = 1e-6,
) -> np.ndarray:
    """Estimate target class priors under label shift via Saerens, Latinne, and Decaestecker (2002) EM."""
    probs = np.clip(np.asarray(target_probs, dtype=np.float64), eps, 1.0)
    probs = probs / probs.sum(axis=1, keepdims=True)
    pi_src = np.clip(np.asarray(source_priors, dtype=np.float64), eps, 1.0)
    pi_src = pi_src / pi_src.sum()

    pi_tgt = pi_src.copy()
    for _ in range(max_iter):
        ratios = pi_tgt / pi_src
        weighted = probs * ratios[None, :]
        denom = weighted.sum(axis=1, keepdims=True)
        post = weighted / np.clip(denom, eps, None)
        pi_new = post.mean(axis=0)
        pi_new = np.clip(pi_new, eps, 1.0)
        pi_new = pi_new / pi_new.sum()
        if np.max(np.abs(pi_new - pi_tgt)) < tol:
            pi_tgt = pi_new
            break
        pi_tgt = pi_new

    return pi_tgt


def estimate_target_priors_bbse(
    source_probs: np.ndarray,
    source_labels: np.ndarray,
    target_probs: np.ndarray,
    *,
    ridge: float = 1e-3,
    eps: float = 1e-6,
) -> np.ndarray:
    """Estimate target class priors via soft Black Box Shift Estimation (BBSE).

    Solves C @ w = mu_tgt where C[j, k] = E_src[p(j|x) | y=k] and
    mu_tgt = E_tgt[p(.|x)], then converts importance ratios w into target priors.
    """
    p_src = np.clip(np.asarray(source_probs, dtype=np.float64), eps, 1.0)
    p_src = p_src / p_src.sum(axis=1, keepdims=True)
    p_tgt = np.clip(np.asarray(target_probs, dtype=np.float64), eps, 1.0)
    p_tgt = p_tgt / p_tgt.sum(axis=1, keepdims=True)
    y_src = np.asarray(source_labels, dtype=int)
    k = p_src.shape[1]

    conf = np.zeros((k, k), dtype=np.float64)
    pi_src = np.zeros(k, dtype=np.float64)
    for c in range(k):
        idx = y_src == c
        pi_src[c] = float(np.mean(idx))
        if np.any(idx):
            conf[:, c] = p_src[idx].mean(axis=0)
        else:
            conf[c, c] = 1.0

    mu_tgt = p_tgt.mean(axis=0)
    lhs = conf.T @ conf + ridge * np.eye(k)
    rhs = conf.T @ mu_tgt
    w_est = np.linalg.solve(lhs, rhs)
    w_est = np.clip(w_est, eps, None)
    pi_tgt = w_est * np.clip(pi_src, eps, None)
    return pi_tgt / pi_tgt.sum()
