"""Validation scores that need more than one batch: a Lightning callback over the plan's validation outputs.

Streaming metrics -- one batch is enough -- are torchmetrics handed to :class:`~sckitflow.training.TrainingPlan`.
Everything else is a :data:`Score`: a function of every group a validation pass saw, run by
:class:`ValidationScores` on the predictions it keeps from :class:`~sckitflow.training.ValidationOutput`. Scores
log through the plan, so ``ModelCheckpoint`` and ``EarlyStopping`` can monitor them.
"""

from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING

import lightning.pytorch as pl
import numpy as np
import torch
from modelbinder.registry import ComponentConfig, component

from sckitflow.core.metrics import _populations as P
from sckitflow.core.metrics._metrics import _GAMMAS, energy_distance, maximum_mean_discrepancy, r_squared
from sckitflow.training._plan import ValidationOutput

if TYPE_CHECKING:
    from sckitflow.data import FlowDataModule

__all__ = [
    "Group",
    "Score",
    "ScoreConfig",
    "ValidationScores",
    "pooled",
    "per_group",
    "pseudobulk",
    "SCORES_REGISTRY",
    "C2STScoreConfig",
    "ILISIScoreConfig",
    "KBETScoreConfig",
    "SourceDependenceScoreConfig",
    "EnergyDistanceScoreConfig",
    "MMDScoreConfig",
    "RSquaredScoreConfig",
    "DeltaRSquaredScoreConfig",
    "SinkhornDivergenceScoreConfig",
    "WMSEScoreConfig",
    "R2DeltaScoreConfig",
    "VarianceRecoveryScoreConfig",
]


@dataclass(frozen=True)
class Group:
    """The kept validation rows of one group.

    ``pred``, ``source`` and ``source_row`` have a row per prediction sample, row-aligned; ``target`` and
    ``target_row`` one per target cell.
    """

    group: tuple | None
    pred: np.ndarray
    target: np.ndarray
    source: np.ndarray | None = None
    source_row: np.ndarray | None = None
    target_row: np.ndarray | None = None


Score = Callable[[Sequence[Group]], float]
"""A score of a validation set from its groups."""


def _cap(x: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
    return x[rng.permutation(len(x))[:n]] if len(x) > n else x


def pooled(fn: Callable[..., float], *, on: str = "target", max_cells: int = 4096, seed: int = 0) -> Score:
    """``fn(pred, other)`` on every group's rows pooled, at most ``max_cells`` of each.

    ``on`` is ``"target"``, or ``"source"`` to score predictions against their own source cells, keeping the
    pairs.
    """

    def score(groups: Sequence[Group]) -> float:
        if on == "source":
            _need_sources(groups)
        pred, other = (np.concatenate([getattr(g, k) for g in groups]) for k in ("pred", on))
        rng = np.random.default_rng(seed)
        if on == "source":  # row-aligned: keep the pairs
            rows = rng.permutation(len(pred))[:max_cells]
            return fn(pred[rows], other[rows])
        return fn(_cap(pred, max_cells, rng), _cap(other, max_cells, rng))

    return score


def _need_sources(groups: Sequence[Group]) -> None:
    if any(g.source is None for g in groups):
        raise ValueError("this score needs each prediction's source cells, and the validation batches have none.")


def per_group(fn: Callable[[np.ndarray, np.ndarray], float]) -> Score:
    """``fn(pred, target)`` per group, averaged over groups -- CellFlow's mean over conditions."""
    return lambda groups: float(np.nanmean([fn(g.pred, g.target) for g in groups]))


def _torch(fn: Callable[..., torch.Tensor], **kwargs) -> Callable[[np.ndarray, np.ndarray], float]:
    return lambda x, y: float(
        fn(torch.as_tensor(x, dtype=torch.float32), torch.as_tensor(y, dtype=torch.float32), **kwargs)
    )


def _deltas(groups: Sequence[Group]) -> tuple[np.ndarray, np.ndarray]:
    """Each group's target and predicted mean less the mean of every kept target cell, ``(n_groups, n_features)``."""
    reference = np.concatenate([g.target for g in groups]).mean(0)
    return (
        np.stack([g.target.mean(0) for g in groups]) - reference,
        np.stack([g.pred.mean(0) for g in groups]) - reference,
    )


def pseudobulk(
    fn: Callable[[np.ndarray, np.ndarray, np.ndarray], float],
    weights: Mapping[tuple, np.ndarray] | None = None,
    *,
    aggregate: Callable[[np.ndarray], float] = np.nanmedian,
) -> Score:
    """``fn(delta, delta_hat, w)`` per group, aggregated over groups: cf-train's weighted metrics.

    Deltas are the group means less the mean of all target cells; ``weights`` maps every group, by its
    ``group_by`` value tuple, to its per-feature weights (e.g. scperteval's); ``None``: uniform.
    """

    def score(groups: Sequence[Group]) -> float:
        deltas, deltas_hat = _deltas(groups)
        if weights is None:
            ws = [np.full(deltas.shape[1], 1 / deltas.shape[1])] * len(groups)
        elif missing := [g.group for g in groups if g.group not in weights]:
            raise KeyError(f"no weights for the groups {missing}; `weights` is keyed by `group_by` value tuples.")
        else:
            ws = [np.asarray(weights[g.group]) for g in groups]
        return float(aggregate(np.array([fn(d, dh, w) for d, dh, w in zip(deltas, deltas_hat, ws, strict=True)])))

    return score


def _variance_recovery(groups: Sequence[Group]) -> float:
    return P.variance_recovery(*_deltas(groups))


def _delta_r_squared(pred: np.ndarray, target: np.ndarray, source: np.ndarray) -> float:
    return float(r_squared(*(torch.as_tensor(a - source.mean(0), dtype=torch.float32) for a in (pred, target))))


def _per_group_delta_r_squared(groups: Sequence[Group]) -> float:
    _need_sources(groups)
    return float(np.nanmean([_delta_r_squared(g.pred, g.target, g.source) for g in groups]))


class ScoreConfig(ComponentConfig):
    """Family base of the whole-pass validation scores, as specs: ``build`` gives the :data:`Score`.

    ``build`` gets the fit's datamodule (``trainer.datamodule``, ``None`` without one), for a score that reads data
    when it is built, e.g. obs labels through :attr:`Group.target_row` or per-group feature weights. Another package
    adds one with ``@component("<package>.scores.<name>")`` on a subclass, and its ``modelbinder.components`` entry
    point.
    """

    def build(self, datamodule: "FlowDataModule | None" = None) -> Score:
        raise NotImplementedError


class _PooledScoreConfig(ScoreConfig):
    max_cells: int = 4096
    seed: int = 0


@component("sckitflow.scores.c2st")
class C2STScoreConfig(_PooledScoreConfig):
    """:func:`~sckitflow.core.metrics.c2st` of every group pooled against the target cells."""

    cv: int = 5

    def build(self, datamodule: "FlowDataModule | None" = None) -> Score:
        return pooled(partial(P.c2st, cv=self.cv, seed=self.seed), max_cells=self.max_cells, seed=self.seed)


@component("sckitflow.scores.ilisi")
class ILISIScoreConfig(_PooledScoreConfig):
    """:func:`~sckitflow.core.metrics.ilisi` of every group pooled against the target cells."""

    k: int = 90

    def build(self, datamodule: "FlowDataModule | None" = None) -> Score:
        return pooled(partial(P.ilisi, k=self.k, seed=self.seed), max_cells=self.max_cells, seed=self.seed)


@component("sckitflow.scores.kbet")
class KBETScoreConfig(_PooledScoreConfig):
    """:func:`~sckitflow.core.metrics.kbet` of every group pooled against the target cells."""

    k: int = 50
    alpha: float = 0.05

    def build(self, datamodule: "FlowDataModule | None" = None) -> Score:
        fn = partial(P.kbet, k=self.k, alpha=self.alpha, seed=self.seed)
        return pooled(fn, max_cells=self.max_cells, seed=self.seed)


@component("sckitflow.scores.source_dependence")
class SourceDependenceScoreConfig(_PooledScoreConfig):
    """:func:`~sckitflow.core.metrics.source_dependence` of every group's predictions on their source cells."""

    cv: int = 5
    n_permutations: int = 20

    def build(self, datamodule: "FlowDataModule | None" = None) -> Score:
        fn = partial(P.source_dependence, cv=self.cv, n_permutations=self.n_permutations, seed=self.seed)
        return pooled(fn, on="source", max_cells=self.max_cells, seed=self.seed)


@component("sckitflow.scores.energy_distance")
class EnergyDistanceScoreConfig(ScoreConfig):
    """The energy distance per group, averaged over groups; ``squared``: CellFlow's E-distance."""

    squared: bool = True

    def build(self, datamodule: "FlowDataModule | None" = None) -> Score:
        return per_group(_torch(energy_distance, squared=self.squared))


@component("sckitflow.scores.mmd")
class MMDScoreConfig(ScoreConfig):
    """The MMD per group, averaged over groups."""

    gammas: tuple[float, ...] = _GAMMAS

    def build(self, datamodule: "FlowDataModule | None" = None) -> Score:
        return per_group(_torch(maximum_mean_discrepancy, gammas=self.gammas))


@component("sckitflow.scores.r_squared")
class RSquaredScoreConfig(ScoreConfig):
    """R² of the mean profiles per group, averaged over groups."""

    def build(self, datamodule: "FlowDataModule | None" = None) -> Score:
        return per_group(_torch(r_squared))


@component("sckitflow.scores.delta_r_squared")
class DeltaRSquaredScoreConfig(ScoreConfig):
    """R² of the mean changes from each group's source mean, averaged over groups."""

    def build(self, datamodule: "FlowDataModule | None" = None) -> Score:
        return _per_group_delta_r_squared


@component("sckitflow.scores.sinkhorn_divergence")
class SinkhornDivergenceScoreConfig(ScoreConfig):
    """:func:`~sckitflow.core.metrics.sinkhorn_divergence` per group, averaged over groups."""

    epsilon: float = 1e-2

    def build(self, datamodule: "FlowDataModule | None" = None) -> Score:
        return per_group(partial(P.sinkhorn_divergence, epsilon=self.epsilon))


@component("sckitflow.scores.wmse")
class WMSEScoreConfig(ScoreConfig):
    """:func:`~sckitflow.core.metrics.wmse` of the pseudobulk deltas, uniform weights, averaged over groups.

    For per-group weights, ``pseudobulk(wmse, weights)``.
    """

    def build(self, datamodule: "FlowDataModule | None" = None) -> Score:
        return pseudobulk(P.wmse, aggregate=np.nanmean)


@component("sckitflow.scores.r2_delta")
class R2DeltaScoreConfig(ScoreConfig):
    """:func:`~sckitflow.core.metrics.weighted_r2` of the pseudobulk deltas, uniform weights, median over groups."""

    def build(self, datamodule: "FlowDataModule | None" = None) -> Score:
        return pseudobulk(P.weighted_r2)


@component("sckitflow.scores.variance_recovery")
class VarianceRecoveryScoreConfig(ScoreConfig):
    """:func:`~sckitflow.core.metrics.variance_recovery` across the groups' pseudobulk deltas."""

    def build(self, datamodule: "FlowDataModule | None" = None) -> Score:
        return _variance_recovery


SCORES_REGISTRY: dict[str, ScoreConfig] = {
    # CITESeq-Imputation: every group pooled against the real cells, or the predictions against their sources
    "c2st": C2STScoreConfig(),
    "ilisi": ILISIScoreConfig(),
    "kbet": KBETScoreConfig(),
    "source_dependence": SourceDependenceScoreConfig(),
    # CellFlow: per group, averaged over groups
    "e-dist-sq": EnergyDistanceScoreConfig(),
    "mmd": MMDScoreConfig(),
    "r_squared": RSquaredScoreConfig(),
    "sinkhorn_div": SinkhornDivergenceScoreConfig(),
    "delta_r_squared": DeltaRSquaredScoreConfig(),
    # cf-train: pseudobulk deltas across groups
    "wmse": WMSEScoreConfig(),
    "r2_delta": R2DeltaScoreConfig(),
    "variance_recovery": VarianceRecoveryScoreConfig(),
}
"""Short names for the default configs of sckitflow's scores."""


class ValidationScores(pl.Callback):
    """Scores each validation set from the predictions of every group it saw.

    Runs on every validation of a fit and on ``trainer.validate`` (e.g. of the best checkpoint), and logs
    ``{val_name}/{name}`` through the plan. With a held-out ``FlowDataModule(test_split=...)``,
    ``trainer.test`` evaluates the same scores as ``test/{name}``. For global population scores,
    use one evaluation device: distributed logging averages the scores computed on each rank.

    .. code-block:: python

        scores = ValidationScores(["c2st", "e-dist-sq", "variance_recovery"])
        pl.Trainer(callbacks=[scores, ModelCheckpoint(monitor="val/c2st")]).fit(plan, datamodule=dmod)

    It scores every validation, so ``ModelCheckpoint`` and ``EarlyStopping`` see a new value each time; to score
    less often, validate less often (``check_val_every_n_epoch``, ``val_check_interval``). To score differently --
    many scalars from one call, figures -- override :meth:`score`; a subclass that skips validations leaves the
    last value in ``trainer.callback_metrics``, so do not monitor what it skips.

    :param scores: Names from :data:`SCORES_REGISTRY`, or ``{name: score}``, a score being a :class:`ScoreConfig`,
        its spec (``{"type": "sckitflow.scores.kbet", "version": 1, "k": 30}``, another package's types too), or a
        :data:`Score` itself, e.g. ``pseudobulk(wmse, weights)``. Configs are built in ``setup``, with the fit's
        datamodule.
    :param max_cells: Keep at most this many cells per group, each with every prediction sample.
    """

    def __init__(self, scores: Sequence[str] | Mapping[str, Score] = (), *, max_cells: int = 4096) -> None:
        if isinstance(scores, str):
            scores = [scores]
        if not isinstance(scores, Mapping):
            scores = {name: SCORES_REGISTRY[name] for name in scores}
        self.scores: dict[str, ScoreConfig | Score] = {
            name: ScoreConfig.model_validate(score) if isinstance(score, Mapping) else score
            for name, score in scores.items()
        }
        self._built: dict[str, Score] = {}
        self.max_cells = max_cells
        self.validations = 0  # finished validations of a fit, sanity checks and `trainer.validate` not counted
        self._kept: dict[str, dict[tuple | None, dict[str, list[np.ndarray]]]] = {}

    def setup(self, trainer: pl.Trainer, pl_module: pl.LightningModule, stage: str) -> None:
        """Builds the configs with the fit's datamodule, and has the plan return its validation batches."""
        metrics = getattr(pl_module, "metrics", None)
        if metrics is not None and (clash := sorted(set(self.scores) & {n for m in metrics.values() for n in m})):
            raise ValueError(f"{clash} name both a plan metric and a score, and both log `{{val_name}}/{{name}}`.")
        pl_module.validation_outputs = True
        datamodule = getattr(trainer, "datamodule", None)
        self._built = {
            name: score.build(datamodule) if isinstance(score, ScoreConfig) else score
            for name, score in self.scores.items()
        }

    def on_validation_epoch_start(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
        self._kept = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))

    def on_validation_batch_end(  # noqa: PLR0917  # Lightning's hook
        self,
        trainer: pl.Trainer,
        pl_module: pl.LightningModule,
        outputs: ValidationOutput | None,
        batch: object,
        batch_idx: int,
        dataloader_idx: int = 0,
    ) -> None:
        if outputs is None or trainer.sanity_checking:
            return
        kept = self._kept[outputs["val_name"]][outputs["group"]]
        n = len(outputs["target"])
        take = min(n, self.max_cells - sum(map(len, kept["target"])))
        if take <= 0:
            return
        for key, value in outputs.items():
            if isinstance(value, torch.Tensor):  # per cell (n rows), or per sample and cell, sample-major
                value = value.detach().cpu()
                value = (
                    value[:take] if len(value) == n else value.reshape(-1, n, *value.shape[1:])[:, :take].flatten(0, 1)
                )
                kept[key].append((value.float() if value.is_floating_point() else value).numpy())

    on_test_epoch_start = on_validation_epoch_start
    on_test_batch_end = on_validation_batch_end

    def on_validation_epoch_end(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
        self._log_scores(trainer, pl_module)
        if not trainer.sanity_checking and trainer.state.fn == "fit":
            self.validations += 1

    def on_test_epoch_end(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
        self._log_scores(trainer, pl_module)

    def _log_scores(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
        kept, self._kept = self._kept, {}
        if not trainer.sanity_checking:
            for val_name, groups in kept.items():
                groups = [
                    Group(group, **{k: np.concatenate(v) for k, v in arrays.items()})
                    for group, arrays in groups.items()
                ]
                for name, value in self.score(val_name, groups, trainer, pl_module).items():
                    pl_module.log(f"{val_name}/{name}", float(value), sync_dist=True)

    def score(
        self, val_name: str, groups: Sequence[Group], trainer: pl.Trainer, pl_module: pl.LightningModule
    ) -> Mapping[str, float]:
        """The scores of one validation set, ``{name: value}``, logged as ``{val_name}/{name}``.

        ``self.validations`` counts the validations before this one; ``trainer.state.fn == "validate"`` marks a
        ``trainer.validate`` run.
        """
        return {name: score(groups) for name, score in self._built.items()}

    def state_dict(self) -> dict[str, int]:
        return {"validations": self.validations}

    def load_state_dict(self, state_dict: dict[str, int]) -> None:
        self.validations = state_dict["validations"]
