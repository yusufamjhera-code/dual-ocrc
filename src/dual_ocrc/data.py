"""Dataset loading, retinal fundus preprocessing, degradation, and synthetic generator."""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import softmax


@dataclass(frozen=True)
class CohortData:
    """Validated retinal DR cohort container loaded from compact .npz or simulator."""

    name: str
    embeddings: np.ndarray        # (N, D) float64
    logits: np.ndarray            # (N, K) float64
    probs: np.ndarray             # (N, K) float64
    labels: np.ndarray            # (N,) int64 in {0..K-1}
    quality_scores: np.ndarray    # (N,) float64 in [0, 1]
    image_ids: np.ndarray | None = None


def load_cohort_npz(path: str | Path, *, name: str | None = None, keep_ungradable: bool = False) -> CohortData:
    """Load and validate an exported .npz cohort file produced by kaggle_extract_embeddings.py."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Cohort file not found: {p}")
    raw = np.load(p, allow_pickle=False)
    required = {"embeddings", "logits", "labels"}
    missing = required - set(raw.files)
    if missing:
        raise ValueError(f"{p.name} missing required keys: {sorted(missing)}")

    embeddings = np.asarray(raw["embeddings"], dtype=np.float64)
    logits = np.asarray(raw["logits"], dtype=np.float64)
    labels = np.asarray(raw["labels"], dtype=np.int64)
    if "quality_scores" in raw.files:
        quality = np.clip(np.asarray(raw["quality_scores"], dtype=np.float64), 0.0, 1.0)
    else:
        quality = np.ones(labels.shape[0], dtype=np.float64)
    image_ids = raw["image_ids"] if "image_ids" in raw.files else None

    if not (embeddings.shape[0] == logits.shape[0] == labels.shape[0] == quality.shape[0]):
        raise ValueError(f"{p.name} has mismatched row counts across arrays")
    if not (np.all(np.isfinite(embeddings)) and np.all(np.isfinite(logits)) and np.all(np.isfinite(quality))):
        raise ValueError(f"{p.name} contains NaN or Inf values")

    if not keep_ungradable:
        valid = labels >= 0
        embeddings = embeddings[valid]
        logits = logits[valid]
        labels = labels[valid]
        quality = quality[valid]
        if image_ids is not None:
            image_ids = image_ids[valid]

    probs = softmax(logits, axis=1)
    return CohortData(
        name=name or p.stem,
        embeddings=embeddings,
        logits=logits,
        probs=probs,
        labels=labels,
        quality_scores=quality,
        image_ids=image_ids,
    )


def ben_graham_preprocess(image_rgb: np.ndarray, *, out_size: int = 224, sigma_frac: float = 0.1) -> np.ndarray:
    """Apply circular crop, resize, and Ben Graham illumination normalization to fundus RGB."""
    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
    mask = gray > 7
    if np.any(mask):
        ys, xs = np.nonzero(mask)
        crop = image_rgb[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]
    else:
        crop = image_rgb
    resized = cv2.resize(crop, (out_size, out_size), interpolation=cv2.INTER_AREA)
    sigma = max(1.0, out_size * sigma_frac)
    blur = cv2.GaussianBlur(resized, (0, 0), sigmaX=sigma)
    enhanced = cv2.addWeighted(resized, 4.0, blur, -4.0, 128.0)
    circle = np.zeros((out_size, out_size), dtype=np.uint8)
    cv2.circle(circle, (out_size // 2, out_size // 2), int(out_size * 0.48), 1, -1)
    return (enhanced * circle[:, :, None]).astype(np.uint8)


def apply_synthetic_degradation(
    image_rgb: np.ndarray,
    *,
    blur_sigma: float = 0.0,
    brightness: float = 1.0,
    noise_std: float = 0.0,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Simulate camera defocus, low illumination, and sensor noise for robustness sweeps."""
    out = image_rgb.astype(np.float32)
    if blur_sigma > 0.0:
        out = cv2.GaussianBlur(out, (0, 0), sigmaX=blur_sigma)
    if brightness != 1.0:
        out = out * float(brightness)
    if noise_std > 0.0:
        gen = rng if rng is not None else np.random.default_rng(0)
        out = out + gen.normal(0.0, noise_std, size=out.shape).astype(np.float32)
    return np.clip(out, 0, 255).astype(np.uint8)


def simulate_clinic_cohort(
    name: str,
    n: int,
    priors: np.ndarray,
    *,
    shift_vec: np.ndarray,
    noise_scale: float,
    ungradable_frac: float,
    seed: int = 42,
    dim: int = 16,
    bimodal_frac: float = 0.08,
) -> CohortData:
    """Generate a synthetic ordinal DR cohort with optional domain shift and ungradable scans."""
    rng = np.random.default_rng(seed)
    p_arr = np.asarray(priors, dtype=np.float64)
    p_arr = p_arr / p_arr.sum()
    k = p_arr.shape[0]
    labels = rng.choice(k, size=n, p=p_arr)

    centers = np.zeros((k, dim), dtype=np.float64)
    for c in range(k):
        centers[c, c] = 2.0
        if c + k < dim:
            centers[c, c + k] = 0.65 * c

    emb = centers[labels] + np.asarray(shift_vec, dtype=np.float64)[None, :] + rng.normal(0.0, noise_scale, size=(n, dim))
    quality = np.clip(rng.normal(0.86, 0.11, size=n), 0.0, 1.0)
    if ungradable_frac > 0.0:
        bad = rng.random(n) < ungradable_frac
        quality[bad] = rng.uniform(0.05, 0.42, size=int(np.sum(bad)))
        emb[bad] += rng.normal(0.0, 1.4, size=(int(np.sum(bad)), dim))

    dists = np.linalg.norm(emb[:, None, :] - centers[None, :, :], axis=2)
    temp = 0.72 + 0.65 * (1.0 - quality[:, None])
    logits = -dists / temp

    # Inject realistic borderline / bimodal logits on a subset of ambiguous cases
    if bimodal_frac > 0.0 and k >= 5:
        bm = rng.random(n) < bimodal_frac
        for i in np.flatnonzero(bm):
            logits[i, 0] += 1.6
            logits[i, 4] += 1.55

    probs = softmax(logits, axis=1)
    ids = np.array([f"{name}_{i:05d}" for i in range(n)])
    return CohortData(
        name=name,
        embeddings=emb,
        logits=logits,
        probs=probs,
        labels=labels,
        quality_scores=quality,
        image_ids=ids,
    )


def compute_capped_class_weights(labels: np.ndarray, *, num_classes: int = 5, w_min: float = 0.5, w_max: float = 8.0) -> np.ndarray:
    """Compute the same capped inverse-frequency class weights used in train_backbone.py."""
    counts = np.bincount(np.asarray(labels, dtype=int), minlength=num_classes).astype(np.float64)
    return np.clip(counts.sum() / (float(num_classes) * np.maximum(counts, 1.0)), w_min, w_max)


def apply_source_logit_debiasing(
    source: CohortData,
    target: CohortData,
    class_weights: np.ndarray,
    *,
    temperature_scale: bool = True,
) -> tuple[CohortData, CohortData, float]:
    """Remove training-time class-weight logit bias strictly using source knowledge.

    Subtracts log(class_weights) from both source and target logits (post-hoc logit
    adjustment; zero target labels touched), then optionally fits scalar temperature T*
    by minimizing NLL on the source calibration split only.
    """
    log_w = np.log(np.clip(np.asarray(class_weights, dtype=np.float64), 1e-12, None))
    src_logits = source.logits - log_w[None, :]
    tgt_logits = target.logits - log_w[None, :]
    t_star = 1.0
    if temperature_scale:
        y_src = source.labels

        def nll(temp: float) -> float:
            p = softmax(src_logits / temp, axis=1)
            return float(-np.mean(np.log(np.clip(p[np.arange(len(y_src)), y_src], 1e-12, 1.0))))

        t_star = float(minimize_scalar(nll, bounds=(0.15, 8.0), method="bounded").x)
    src_adj = replace(source, logits=src_logits / t_star, probs=softmax(src_logits / t_star, axis=1))
    tgt_adj = replace(target, logits=tgt_logits / t_star, probs=softmax(tgt_logits / t_star, axis=1))
    return src_adj, tgt_adj, t_star
