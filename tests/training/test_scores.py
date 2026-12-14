import numpy as np
import pytest
import torch

from sckitflow.core.metrics import _populations as P
from sckitflow.core.metrics import r_squared
from sckitflow.training import SCORES_REGISTRY, Group, _scores, per_group, pooled, pseudobulk


def _groups(rng=None):
    """Two groups of 30 cells on 3 features, each prediction twice its own source cell."""
    rng = rng or np.random.default_rng(0)
    groups = []
    for i, name in enumerate(("a", "b")):
        source = rng.normal(i, 1, size=(30, 3))
        groups.append(Group((name,), pred=2 * source, target=rng.normal(2 * i, 1, size=(30, 3)), source=source))
    return groups


def test_pooled_on_source_keeps_the_pairs():
    paired = pooled(lambda pred, source: float(np.allclose(pred, 2 * source)), on="source", max_cells=40)
    assert paired(_groups()) == 1.0


def test_pooled_needs_sources():
    groups = [Group(("a",), pred=np.zeros((2, 1)), target=np.zeros((2, 1)))]
    with pytest.raises(ValueError, match="source cells"):
        pooled(lambda pred, source: 0.0, on="source")(groups)


def test_per_group_averages_over_groups():
    groups = [Group((i,), pred=np.full((2, 1), i), target=np.zeros((2, 1))) for i in (1.0, 2.0, 6.0)]
    assert per_group(lambda pred, target: pred.mean())(groups) == 3.0


def test_pseudobulk_deltas_are_against_the_mean_of_every_target_cell():
    groups = _groups()
    reference = np.concatenate([g.target for g in groups]).mean(0)
    expected = np.median(
        [P.weighted_r2(g.target.mean(0) - reference, g.pred.mean(0) - reference, np.full(3, 1 / 3)) for g in groups]
    )
    assert SCORES_REGISTRY["r2_delta"].build()(groups) == pytest.approx(expected)


def test_pseudobulk_uses_each_groups_weights():
    groups = _groups()
    reference = np.concatenate([g.target for g in groups]).mean(0)
    weights = {("a",): np.array([1.0, 0, 0]), ("b",): np.array([0, 0, 1.0])}
    expected = np.mean(
        [P.wmse(g.target.mean(0) - reference, g.pred.mean(0) - reference, weights[g.group]) for g in groups]
    )
    assert pseudobulk(P.wmse, weights, aggregate=np.mean)(groups) == pytest.approx(expected)
    with pytest.raises(KeyError, match="no weights for the groups"):
        pseudobulk(P.wmse, {"a": np.ones(3)})(groups)  # keyed by value tuples, not values


def test_delta_r_squared_is_against_each_groups_source_mean():
    groups = _groups()
    expected = np.mean(
        [
            float(r_squared(*(torch.as_tensor(a - g.source.mean(0), dtype=torch.float32) for a in (g.pred, g.target))))
            for g in groups
        ]
    )
    assert SCORES_REGISTRY["delta_r_squared"].build()(groups) == pytest.approx(expected)


@pytest.mark.parametrize(
    ("config", "target", "expected"),
    [
        (_scores.C2STScoreConfig(cv=3, seed=1), "c2st", {"cv": 3, "seed": 1}),
        (_scores.ILISIScoreConfig(k=9, seed=1), "ilisi", {"k": 9, "seed": 1}),
        (_scores.KBETScoreConfig(k=7, alpha=0.1, seed=1), "kbet", {"k": 7, "alpha": 0.1, "seed": 1}),
        (_scores.SinkhornDivergenceScoreConfig(epsilon=0.5), "sinkhorn_divergence", {"epsilon": 0.5}),
    ],
)
def test_score_configs_pass_their_fields(monkeypatch, config, target, expected):
    seen = {}
    monkeypatch.setattr(P, target, lambda x, y, **kwargs: seen.update(kwargs) or 0.0)
    config.build()(_groups())
    assert seen == expected


def test_source_dependence_config_passes_its_fields(monkeypatch):
    seen = {}
    monkeypatch.setattr(P, "source_dependence", lambda pred, source, **kwargs: seen.update(kwargs) or 0.0)
    _scores.SourceDependenceScoreConfig(cv=3, n_permutations=4, seed=1).build()(_groups())
    assert seen == {"cv": 3, "n_permutations": 4, "seed": 1}


@pytest.mark.parametrize(
    ("config", "target", "expected"),
    [
        (_scores.EnergyDistanceScoreConfig(squared=False), "energy_distance", {"squared": False}),
        (_scores.MMDScoreConfig(gammas=(1.0,)), "maximum_mean_discrepancy", {"gammas": (1.0,)}),
    ],
)
def test_torch_score_configs_pass_their_fields(monkeypatch, config, target, expected):
    seen = {}
    monkeypatch.setattr(_scores, target, lambda x, y, **kwargs: seen.update(kwargs) or torch.tensor(0.0))
    config.build()(_groups())
    assert seen == expected


def test_registry_holds_default_configs():
    assert all(isinstance(c, _scores.ScoreConfig) for c in SCORES_REGISTRY.values())
