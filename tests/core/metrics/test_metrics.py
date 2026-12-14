import numpy as np
import pytest
import torch
from sklearn.metrics import pairwise_distances

pytest.importorskip("torchmetrics")

from sckitflow.core import metrics as M
from sckitflow.core.metrics._metrics import EnergyDistance, MaximumMeanDiscrepancy


def _compute_energy_distance_sklearn(pred: np.ndarray, target: np.ndarray) -> float:
    """Reference implementation using sklearn pairwise distances."""
    # Energy distance formula: 2 * E[||X-Y||] - E[||X-X'||] - E[||Y-Y'||]
    pred_pred_dist = pairwise_distances(pred, pred, metric="euclidean")
    target_target_dist = pairwise_distances(target, target, metric="euclidean")
    pred_target_dist = pairwise_distances(pred, target, metric="euclidean")

    sigma_pred = pred_pred_dist.mean()
    sigma_target = target_target_dist.mean()
    delta = pred_target_dist.mean()

    return 2.0 * delta - sigma_pred - sigma_target


def _compute_maximum_mean_discrepancy_sklearn(pred: np.ndarray, target: np.ndarray, gamma: float) -> float:
    """Reference implementation using sklearn pairwise distances."""

    def rbf_kernel(x1, x2, gamma):
        sq_dists = pairwise_distances(x1, x2, metric="sqeuclidean")
        return np.exp(-gamma * sq_dists)

    xx = rbf_kernel(pred, pred, gamma=gamma).mean()
    yy = rbf_kernel(target, target, gamma=gamma).mean()
    xy = rbf_kernel(pred, target, gamma=gamma).mean()
    return xx + yy - 2 * xy


def test_energy_distance_vs_sklearn():
    """Test that batched EnergyDistance matches sklearn reference on concatenated data."""
    n_samples = 100
    n_features = 50
    # Set seed for reproducibility
    torch.manual_seed(42)

    metric = EnergyDistance()
    pred = torch.randn(n_samples, n_features)
    target = torch.randn(n_samples, n_features)
    metric.update(pred, target)
    result = metric.compute().item()
    result_sklean = _compute_energy_distance_sklearn(pred.numpy(), target.numpy())

    # Compare results (use relative tolerance due to floating point arithmetic)
    assert np.isclose(result, result_sklean, rtol=1e-3, atol=1e-5), (
        f"Batched result {result} does not match sklearn result {result_sklean}"
    )


@pytest.mark.parametrize("metric", [EnergyDistance, MaximumMeanDiscrepancy])
def test_capped_metrics_approximate_the_full_ones(metric):
    rng = np.random.default_rng(0)
    pred, target = torch.tensor(rng.normal(size=(5000, 3))), torch.tensor(rng.normal(1.0, size=(300, 3)))
    full, capped, small = metric(), metric(max_samples=1000), metric(max_samples=1000)
    full.update(pred, target)
    capped.update(pred, target)
    assert capped.compute() == pytest.approx(full.compute().item(), rel=0.05)

    exact = metric()  # fewer rows than the cap: exact
    exact.update(pred[:500], target)
    small.update(pred[:500], target)
    assert small.compute() == exact.compute()


def test_maximum_mean_discrepancy_vs_sklearn():
    """Test that batched MaximumMeanDiscrepancy matches sklearn reference on concatenated data."""
    n_samples = 100
    n_features = 50

    # Set seed for reproducibility
    torch.manual_seed(42)

    metric = MaximumMeanDiscrepancy(gammas=[1.0])
    pred = torch.randn(n_samples, n_features)
    target = torch.randn(n_samples, n_features)
    metric.update(pred, target)

    result = metric.compute().item()
    result_sklearn = _compute_maximum_mean_discrepancy_sklearn(pred.numpy(), target.numpy(), gamma=1.0)

    assert np.isclose(result, result_sklearn, rtol=1e-3, atol=1e-5), (
        f"Batched result {result} does not match sklearn result {result_sklearn}"
    )


def test_squared_energy_distance_is_cellflows_e_distance():
    rng = np.random.default_rng(0)
    pred, target = rng.normal(size=(40, 6)).astype(np.float32), rng.normal(1.0, size=(50, 6)).astype(np.float32)
    sq = lambda a, b: pairwise_distances(a, b, metric="sqeuclidean").mean()
    expected = 2 * sq(pred, target) - sq(pred, pred) - sq(target, target)
    metric = EnergyDistance(squared=True)
    metric.update(torch.from_numpy(pred), torch.from_numpy(target))
    np.testing.assert_allclose(float(metric.compute()), expected, rtol=1e-4)


def test_mean_aggregated_r_squared_is_cellflows_r_squared():
    from sklearn.metrics import r2_score

    from sckitflow.core.metrics import METRICS_REGISTRY

    rng = np.random.default_rng(1)
    groups = [(rng.normal(size=(30, 8)), rng.normal(0.5, size=(20, 8))) for _ in range(3)]
    metric = METRICS_REGISTRY["r_squared"]()
    for pred, target in groups:
        metric.update(torch.tensor(pred, dtype=torch.float32), torch.tensor(target, dtype=torch.float32))
    expected = np.mean([r2_score(target.mean(0), pred.mean(0)) for pred, target in groups])
    np.testing.assert_allclose(float(metric.compute()), expected, rtol=1e-4)


def _clouds():
    rng = np.random.default_rng(0)
    return rng.normal(size=(200, 4)), rng.normal(size=(200, 4)), rng.normal(4, 1, size=(200, 4))


@pytest.mark.parametrize(("score", "same", "apart"), [(M.c2st, 0.5, 1.0), (M.ilisi, 1.0, 0.0), (M.kbet, 1.0, 0.0)])
def test_mixing_scores_tell_same_from_apart(score, same, apart):
    x, y, z = _clouds()
    assert abs(score(x, y) - same) < 0.15
    assert abs(score(x, z) - apart) < 0.05


def test_sinkhorn_divergence_grows_with_the_shift():
    x, y, z = _clouds()
    assert 0 <= M.sinkhorn_divergence(x, y) < M.sinkhorn_divergence(x, z)


def test_source_dependence():
    x, y, _ = _clouds()
    assert M.source_dependence(2 * x + 0.1 * y, x) > 0.9
    assert abs(M.source_dependence(y, x)) < 0.1


def test_pseudobulk_metrics_by_hand():
    delta, w = np.array([1.0, -1.0, 0.0]), np.array([0.5, 0.25, 0.25])
    assert M.wmse(delta, np.zeros(3), w) == pytest.approx(0.75)
    assert M.weighted_r2(delta, delta, w) == 1.0
    # weighted mean 0.25, weighted variance 0.6875; zero prediction: 1 - 0.75 / 0.6875
    assert M.weighted_r2(delta, np.zeros(3), w) == pytest.approx(1 - 0.75 / 0.6875)
    assert np.isnan(M.weighted_r2(np.ones(3), np.zeros(3), w))  # no effect: undefined
    deltas = np.array([[1.0, 0.0], [-1.0, 2.0]])
    assert M.variance_recovery(deltas, deltas / 2) == pytest.approx(0.25)
    assert M.variance_recovery(deltas, np.zeros_like(deltas)) == 0.0


def test_ilisi_and_kbet_match_scib_metrics():
    """Values scib-metrics 0.6.2 gives here, ``ilisi_knn`` on 90 and ``kbet`` on 50 sklearn neighbours."""
    rng = np.random.default_rng(1)
    x, y = rng.normal(size=(300, 5)), rng.normal(0.5, 1, size=(300, 5))
    assert M.ilisi(x, y) == pytest.approx(0.737867, abs=1e-5)
    assert M.kbet(x, y) == pytest.approx(0.395)


def test_metric_components_build_their_metric():
    metric = M.MetricConfig.model_validate({"type": "sckitflow.metrics.energy_distance", "version": 1, "squared": True})
    assert isinstance(metric, M.EnergyDistanceConfig)
    built = metric.build()
    assert isinstance(built, EnergyDistance) and built.squared
    assert isinstance(
        M.MetricConfig.model_validate({"type": "sckitflow.metrics.r_squared", "version": 1}).build(),
        M.MeanAggregatedRSquared,
    )


def test_c2st_is_nan_with_fewer_rows_than_folds():
    x, y, _ = _clouds()
    assert np.isnan(M.c2st(x[:3], y[:3]))


def test_ilisi_needs_three_neighbours():
    x, y, _ = _clouds()
    with pytest.raises(ValueError, match="at least 3"):
        M.ilisi(x, y, k=2)


def test_ilisi_perplexity_follows_the_neighbours_found():
    """With fewer rows than ``k``, the perplexity is a third of the neighbours found, so the score stays the same
    for any ``k`` beyond them, as scib-metrics' ``lisi_knn`` takes it from the neighbour graph."""
    x, y, _ = _clouds()
    assert M.ilisi(x[:20], y[:20], k=60) == M.ilisi(x[:20], y[:20], k=39)


def test_kbet_unbalanced_scores_every_row():
    x, y, _ = _clouds()
    assert M.kbet(x[:150], y, balance=False) != M.kbet(x[:150], y)  # the balanced one drops 50 rows of y
    assert M.kbet(x, y, balance=False) == M.kbet(x, y)  # as many rows of each: the same rows, reordered


def test_mmd_config_passes_its_gammas():
    assert M.MaximumMeanDiscrepancyConfig(gammas=(1.0,)).build().gammas == (1.0,)
