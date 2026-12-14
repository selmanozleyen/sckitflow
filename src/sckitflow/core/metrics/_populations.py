"""Scores of whole populations: numpy in, a float out, no state.

Ported so validation and offline evaluation share one implementation:

* how plausible predictions are next to real cells, from CITESeq-Imputation: :func:`c2st`, :func:`ilisi`,
  :func:`kbet`, and how much they depend on their source cells, :func:`source_dependence`;
* CellFlow's Sinkhorn divergence, :func:`sinkhorn_divergence` (its E-distance, MMD and R² are the torch functions
  next door);
* the pseudobulk delta metrics of cf-train: :func:`wmse`, :func:`weighted_r2`, :func:`variance_recovery`.
"""

import numpy as np
import ot as pot
import pandas as pd
from scipy.stats import chi2
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import r2_score
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_predict, cross_val_score
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

__all__ = [
    "c2st",
    "ilisi",
    "kbet",
    "source_dependence",
    "sinkhorn_divergence",
    "wmse",
    "weighted_r2",
    "variance_recovery",
]


def _balanced(x: np.ndarray, y: np.ndarray, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """``x`` and ``y`` pooled, as many rows of each, and which rows came from ``x``."""
    rng = np.random.default_rng(seed)
    n = min(len(x), len(y))
    pooled = np.concatenate([x[rng.permutation(len(x))[:n]], y[rng.permutation(len(y))[:n]]])
    return pooled, np.r_[np.ones(n), np.zeros(n)]


def c2st(x: np.ndarray, y: np.ndarray, *, cv: int = 5, seed: int = 0) -> float:
    """Classifier two-sample test of ``x`` against ``y``.

    The cross-validated accuracy of a logistic regression telling their rows apart, as many of each. 0.5:
    linearly indistinguishable, 1: apart. NaN with fewer than ``cv`` rows on a side.
    """
    if min(len(x), len(y)) < cv:
        return float("nan")
    X, labels = _balanced(x, y, seed)
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    return float(cross_val_score(model, X, labels, cv=StratifiedKFold(cv, shuffle=True, random_state=seed)).mean())


def _inverse_simpson(X: np.ndarray, batches: np.ndarray, k: int) -> np.ndarray:
    """Per row inverse Simpson index of ``batches`` among its ``k`` nearest neighbours.

    Gaussian weighted to perplexity a third of the neighbours found: scib-metrics' ``lisi_knn``, NaN where the
    weights vanish instead of -1.
    """
    d, idx = NearestNeighbors(n_neighbors=min(k, len(X) - 1)).fit(X).kneighbors()  # without X, no self edges
    beta, lo, hi = np.ones(len(d)), np.full(len(d), -np.inf), np.full(len(d), np.inf)
    target = np.log(d.shape[1] // 3)
    for tries in range(51):  # a binary search on beta per row, as theirs: at most 50 steps, tolerance 1e-5
        P = np.exp(-d * beta[:, None])
        total = P.sum(1)
        with np.errstate(divide="ignore", invalid="ignore"):
            diff = np.where(total > 0, np.log(total) + beta * (d * P).sum(1) / total, 0) - target
        go = np.abs(diff) >= 1e-5
        if tries == 50 or not go.any():
            break
        up, down = go & (diff > 0), go & (diff <= 0)
        lo, hi = np.where(up, beta, lo), np.where(down, beta, hi)
        beta = np.where(up, np.where(np.isinf(hi), beta * 2, (beta + hi) / 2), beta)
        beta = np.where(down, np.where(np.isinf(lo), beta / 2, (beta + lo) / 2), beta)
    with np.errstate(divide="ignore", invalid="ignore"):
        P /= total[:, None]
    near = batches[idx]
    return 1 / sum(((P * (near == b)).sum(1)) ** 2 for b in np.unique(batches))


def ilisi(x: np.ndarray, y: np.ndarray, *, k: int = 90, seed: int = 0) -> float:
    """scib-metrics' scaled iLISI of ``x`` and ``y`` pooled, as many rows of each.

    The median per row inverse Simpson index of ``x`` vs ``y`` among ``k`` neighbours, minus 1. 1: perfectly
    mixed, 0: apart.
    """
    if k < 3:
        raise ValueError(f"k must be at least 3, for a perplexity of k // 3; got {k}.")
    X, batches = _balanced(x, y, seed)
    return float(np.nanmedian(_inverse_simpson(X, batches, k)) - 1)


def kbet(
    x: np.ndarray, y: np.ndarray, *, k: int = 50, alpha: float = 0.05, balance: bool = True, seed: int = 0
) -> float:
    """The kBET acceptance rate of ``x`` and ``y`` pooled, among ``k`` neighbours.

    The share of rows whose neighbourhood a chi² test at ``alpha`` does not tell from the pooled mix. Higher is
    better mixed. With ``balance``, as many rows of each, drawn with ``seed``; otherwise every row.
    """
    if balance:
        X, batches = _balanced(x, y, seed)
    else:
        X, batches = np.concatenate([x, y]), np.r_[np.ones(len(x)), np.zeros(len(y))]
    idx = NearestNeighbors(n_neighbors=min(k, len(X) - 1)).fit(X).kneighbors(return_distance=False)
    codes = pd.factorize(batches)[0]
    n = codes.max() + 1
    expected = np.bincount(codes, minlength=n) / len(codes) * idx.shape[1]
    observed = np.stack([(codes[idx] == b).sum(1) for b in range(n)], axis=1)
    return float((chi2.sf(((observed - expected) ** 2 / expected).sum(1), n - 1) >= alpha).mean())


def source_dependence(
    pred: np.ndarray, source: np.ndarray, *, cv: int = 5, n_permutations: int = 20, seed: int = 0
) -> float:
    """How much predictions depend on their source cells.

    The cross-validated R² of a linear model of ``pred`` on ``source`` (row by row) above its mean with the
    rows of ``pred`` shuffled. 0: they ignore their source.

    CITESeq-Imputation's ``evaluate_multivariate_layer_dependence`` as validation runs it, its ``r2_drop_mean``.
    """
    rng = np.random.default_rng(seed)

    def r2(Y: np.ndarray) -> float:
        folds = KFold(cv, shuffle=True, random_state=int(rng.integers(2**31 - 1)))
        return float(r2_score(Y, cross_val_predict(LinearRegression(), source, Y, cv=folds)))

    observed = r2(pred)
    return observed - float(np.mean([r2(pred[rng.permutation(len(pred))]) for _ in range(n_permutations)]))


def sinkhorn_divergence(x: np.ndarray, y: np.ndarray, *, epsilon: float = 1e-2) -> float:
    """Debiased Sinkhorn divergence on squared Euclidean costs, CellFlow's ``compute_sinkhorn_div``."""
    x, y = np.asarray(x, np.float64), np.asarray(y, np.float64)
    return float(pot.bregman.empirical_sinkhorn_divergence(x, y, epsilon, method="sinkhorn_log", warn=False))


def wmse(delta: np.ndarray, delta_hat: np.ndarray, w: np.ndarray) -> float:
    """``sum_g w_g (delta_g - delta_hat_g)^2`` over features ``g``, the weights summing to 1. 0 is perfect.

    The same on raw profiles as on deltas: a shared reference cancels. cf-train's WMSE.
    """
    return float(np.sum(w * (delta - delta_hat) ** 2))


def weighted_r2(delta: np.ndarray, delta_hat: np.ndarray, w: np.ndarray) -> float:
    """R² of ``delta_hat`` against ``delta`` across features, weighted by ``w``; cf-train's R²_w(Δ).

    With deltas against the mean over all perturbed cells no feature-constant prediction scores above 0, so a
    positive value beats every uninformed predictor. NaN where the truth has no weighted variance: a condition
    without effect, where R² is undefined, not bad.
    """
    tot = float(w.sum())
    if tot <= 0:
        return float("nan")
    ss_tot = float(np.sum(w * (delta - np.sum(w * delta) / tot) ** 2))
    if not np.isfinite(ss_tot) or ss_tot <= 0:
        return float("nan")
    return 1.0 - float(np.sum(w * (delta - delta_hat) ** 2)) / ss_tot


def variance_recovery(deltas: np.ndarray, deltas_hat: np.ndarray) -> float:
    """Share of the across-condition variance of the pseudobulks the predictions reproduce; cf-train's VR.

    Both are ``(n_conditions, n_features)``. ~0 for a model predicting one profile for every condition.

    A diversity measure, not an accuracy one: read it beside WMSE or R², and against the control mean, which
    scores above 0 when each condition draws its own controls.
    """
    if deltas.shape != deltas_hat.shape or len(deltas) < 2:
        return float("nan")
    denom = float(deltas.var(axis=0, ddof=1).sum())
    if not np.isfinite(denom) or denom <= 0:
        return float("nan")
    return float(deltas_hat.var(axis=0, ddof=1).sum()) / denom
