"""Validation scores that need more than one batch: a Lightning callback over the plan's validation outputs.

Streaming metrics -- one batch is enough -- are torchmetrics handed to :class:`~sckitflow.training.TrainingPlan`.
Everything else is a :data:`Score`: a function of every group a validation pass saw, run by
:class:`ValidationScores` on the predictions it keeps from :class:`~sckitflow.training.ValidationOutput`. Scores
log through the plan, so ``ModelCheckpoint`` and ``EarlyStopping`` can monitor them.
"""

from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

import lightning.pytorch as pl
import numpy as np
import torch

from sckitflow.core.metrics import _populations as P
from sckitflow.core.metrics._metrics import energy_distance, maximum_mean_discrepancy, r_squared
from sckitflow.training._plan import ValidationOutput

__all__ = ["Group", "Score", "ValidationScores", "pooled", "per_group", "pseudobulk", "SCORES_REGISTRY"]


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
        _need_sources(groups, on)
        pred, other = (np.concatenate([getattr(g, k) for g in groups]) for k in ("pred", on))
        rng = np.random.default_rng(seed)
        if on == "source":  # row-aligned: keep the pairs
            rows = rng.permutation(len(pred))[:max_cells]
            return fn(pred[rows], other[rows])
        return fn(_cap(pred, max_cells, rng), _cap(other, max_cells, rng))

    return score


def _need_sources(groups: Sequence[Group], on: str = "source") -> None:
    if on == "source" and any(g.source is None for g in groups):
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

    Deltas are the group means less the mean of all target cells; ``weights`` maps a group to its per-feature
    weights (e.g. scperteval's), uniform where ``None`` or missing.
    """

    def score(groups: Sequence[Group]) -> float:
        deltas, deltas_hat = _deltas(groups)
        uniform = np.full(deltas.shape[1], 1 / deltas.shape[1])
        ws = [uniform if weights is None else np.asarray(weights.get(g.group, uniform)) for g in groups]
        return float(aggregate(np.array([fn(d, dh, w) for d, dh, w in zip(deltas, deltas_hat, ws, strict=True)])))

    return score


def _variance_recovery(groups: Sequence[Group]) -> float:
    return P.variance_recovery(*_deltas(groups))


def _delta_r_squared(pred: np.ndarray, target: np.ndarray, source: np.ndarray) -> float:
    return float(r_squared(*(torch.as_tensor(a - source.mean(0), dtype=torch.float32) for a in (pred, target))))


def _per_group_delta_r_squared(groups: Sequence[Group]) -> float:
    _need_sources(groups)
    return float(np.nanmean([_delta_r_squared(g.pred, g.target, g.source) for g in groups]))


SCORES_REGISTRY: dict[str, Score] = {
    # CITESeq-Imputation: every group pooled against the real cells, or the predictions against their sources
    "c2st": pooled(P.c2st),
    "ilisi": pooled(P.ilisi),
    "kbet": pooled(P.kbet),
    "source_dependence": pooled(P.source_dependence, on="source"),
    # CellFlow: per group, averaged over groups
    "e-dist-sq": per_group(_torch(energy_distance, squared=True)),
    "mmd": per_group(_torch(maximum_mean_discrepancy)),
    "r_squared": per_group(_torch(r_squared)),
    "sinkhorn_div": per_group(P.sinkhorn_divergence),
    "delta_r_squared": _per_group_delta_r_squared,  # the mean change from the control mean
    # cf-train: pseudobulk deltas across groups; weighted with `pseudobulk(P.wmse, weights)`
    "wmse": pseudobulk(P.wmse, aggregate=np.nanmean),
    "r2_delta": pseudobulk(P.weighted_r2),
    "variance_recovery": _variance_recovery,
}


class ValidationScores(pl.Callback):
    """Scores each validation set from the predictions of every group it saw.

    Runs every ``every`` validations and on ``trainer.validate`` (e.g. of the best checkpoint), and logs
    ``{val_name}/{name}`` through the plan.

    .. code-block:: python

        scores = ValidationScores(["c2st", "e-dist-sq", "variance_recovery"])
        pl.Trainer(callbacks=[scores, ModelCheckpoint(monitor="val/c2st")]).fit(plan, datamodule=dmod)

    To score differently -- many scalars from one call, figures, schedules of its own -- override :meth:`score`.

    :param scores: Names from :data:`SCORES_REGISTRY`, or ``{name: Score}`` -- e.g.
        ``{"wmse_w": pseudobulk(wmse, weights)}``, or a function of :class:`Group` reading obs labels through
        ``target_row``.
    :param every: Score every this many validations; the others keep nothing.
    :param max_cells: Keep at most this many cells per group, each with every prediction sample.
    """

    def __init__(
        self, scores: Sequence[str] | Mapping[str, Score] = (), *, every: int = 1, max_cells: int = 4096
    ) -> None:
        self.scores = dict(scores) if isinstance(scores, Mapping) else {name: SCORES_REGISTRY[name] for name in scores}
        self.every, self.max_cells = every, max_cells
        self.validations = 0  # finished validations of a fit, sanity checks and `trainer.validate` not counted
        self._kept: dict[str, dict[tuple | None, dict[str, list[np.ndarray]]]] = {}

    def _due(self, trainer: pl.Trainer) -> bool:
        if trainer.sanity_checking:
            return False
        return trainer.state.fn == "validate" or self.validations % self.every == 0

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
        if outputs is None or not self._due(trainer):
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

    def on_validation_epoch_end(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
        due = self._due(trainer)
        kept, self._kept = self._kept, {}
        if due:
            for val_name, groups in kept.items():
                groups = [
                    Group(group, **{k: np.concatenate(v) for k, v in arrays.items()})
                    for group, arrays in groups.items()
                ]
                for name, value in self.score(val_name, groups, trainer, pl_module).items():
                    pl_module.log(f"{val_name}/{name}", float(value), sync_dist=True)
        if not trainer.sanity_checking and trainer.state.fn != "validate":
            self.validations += 1

    def score(
        self, val_name: str, groups: Sequence[Group], trainer: pl.Trainer, pl_module: pl.LightningModule
    ) -> Mapping[str, float]:
        """The scores of one validation set, ``{name: value}``, logged as ``{val_name}/{name}``.

        ``self.validations`` counts the validations before this one; ``trainer.state.fn == "validate"`` marks a
        ``trainer.validate`` run.
        """
        return {name: score(groups) for name, score in self.scores.items()}
