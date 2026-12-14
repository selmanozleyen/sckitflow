from typing import Any

import torch
from modelbinder.registry import ComponentConfig, component
from torchmetrics import Metric

__all__ = [
    "rbf_kernel_torch",
    "energy_distance",
    "maximum_mean_discrepancy",
    "r_squared",
    "EnergyDistance",
    "MaximumMeanDiscrepancy",
    "MeanAggregatedRSquared",
    "MetricConfig",
    "EnergyDistanceConfig",
    "MaximumMeanDiscrepancyConfig",
    "MeanAggregatedRSquaredConfig",
]


def _subsample(x: torch.Tensor, max_samples: int | None) -> torch.Tensor:
    """At most ``max_samples`` rows of ``x``, drawn at random with a fixed seed."""
    if max_samples is None or len(x) <= max_samples:
        return x
    generator = torch.Generator(device=x.device).manual_seed(0)
    return x[torch.randperm(len(x), generator=generator, device=x.device)[:max_samples]]


def rbf_kernel_torch(x1: torch.Tensor, x2: torch.Tensor, gamma: float = 1.0):
    return torch.exp(-gamma * torch.cdist(x1, x2) ** 2)


_GAMMAS = (2, 1, 0.5, 0.1, 0.01, 0.005)


def energy_distance(pred: torch.Tensor, target: torch.Tensor, *, squared: bool = False) -> torch.Tensor:
    """Energy distance between two point clouds.

    With ``squared``, on squared Euclidean distances: the E-distance of scPerturb and CellFlow
    (``cellflow.metrics.compute_e_distance``).
    """
    power = 2 if squared else 1
    sigma_pred = torch.cdist(pred, pred).pow(power).mean()
    sigma_target = torch.cdist(target, target).pow(power).mean()
    return 2.0 * torch.cdist(pred, target).pow(power).mean() - sigma_pred - sigma_target


def maximum_mean_discrepancy(
    pred: torch.Tensor, target: torch.Tensor, gammas: tuple[float, ...] = _GAMMAS
) -> torch.Tensor:
    """MMD with RBF kernels, averaged over ``gammas`` (NaN ones left out)."""
    mmds = [
        rbf_kernel_torch(pred, pred, g).mean()
        + rbf_kernel_torch(target, target, g).mean()
        - 2 * rbf_kernel_torch(pred, target, g).mean()
        for g in gammas
    ]
    return torch.nanmean(torch.stack(mmds))


def r_squared(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """R² of the predicted mean profile against the target's, across features.

    The target is the truth: CellFlow's ``compute_r_squared``, ``r2_score(target.mean(0), pred.mean(0))``.
    """
    pred_mean, target_mean = pred.mean(dim=0), target.mean(dim=0)
    ss_res = (target_mean - pred_mean).pow(2).sum()
    return 1.0 - ss_res / (target_mean - target_mean.mean()).pow(2).sum().clamp_min(1e-12)


class EnergyDistance(Metric):
    """Energy distance between predictions and targets, averaged over updates.

    :param max_samples: Score at most this many rows of ``pred`` and of ``target`` per update, drawn
        at random with a fixed seed. The cost is quadratic in the rows, and validation scores every
        sample of every cell. ``None`` scores all rows.
    :param squared: Use squared Euclidean distances, the E-distance of scPerturb and CellFlow
        (``cellflow.metrics.compute_e_distance``); the default is the energy distance on Euclidean ones.
    """

    def __init__(self, dist_sync_on_step=False, max_samples: int | None = None, squared: bool = False):
        super().__init__(dist_sync_on_step=dist_sync_on_step)
        self.max_samples = max_samples
        self.squared = squared

        self.add_state("energy_distance_raw", default=torch.tensor(0.0, dtype=torch.float32), dist_reduce_fx="sum")
        self.add_state("total", default=torch.tensor(0.0, dtype=torch.float32), dist_reduce_fx="sum")

    def update(self, pred: torch.Tensor, target: torch.Tensor):
        pred, target = _subsample(pred, self.max_samples), _subsample(target, self.max_samples)
        self.energy_distance_raw += energy_distance(pred, target, squared=self.squared)
        self.total += 1

    def compute(self) -> Any:
        return self.energy_distance_raw / self.total


class MaximumMeanDiscrepancy(Metric):
    """MMD between predictions and targets with RBF kernels, averaged over gammas and updates.

    :param max_samples: As for :class:`EnergyDistance`.
    """

    def __init__(self, gammas: list[float] = None, dist_sync_on_step=False, max_samples: int | None = None):
        super().__init__(dist_sync_on_step=dist_sync_on_step)
        self.max_samples = max_samples
        self.gammas = _GAMMAS if gammas is None else tuple(gammas)

        self.add_state("mmd_raw", default=torch.tensor(0.0, dtype=torch.float32), dist_reduce_fx="sum")
        self.add_state("total", default=torch.tensor(0.0, dtype=torch.float32), dist_reduce_fx="sum")

    def update(self, pred: torch.Tensor, target: torch.Tensor):
        pred, target = _subsample(pred, self.max_samples), _subsample(target, self.max_samples)
        self.mmd_raw += maximum_mean_discrepancy(pred, target, self.gammas).to(self.mmd_raw)
        self.total += 1

    def compute(self) -> Any:
        return self.mmd_raw / self.total


class MeanAggregatedRSquared(Metric):
    """R² of the predicted mean profile against the target's, averaged over updates (groups).

    Each population is reduced to its mean over cells, ``(n_features,)``, and R² is taken across features with
    the target as the truth: CellFlow's ``compute_r_squared``, ``r2_score(target.mean(0), pred.mean(0))``. It needs
    no pairing of cells, and it sees only the means.
    """

    def __init__(self, dist_sync_on_step=False):
        super().__init__(dist_sync_on_step=dist_sync_on_step)
        self.add_state("r2_sum", default=torch.tensor(0.0, dtype=torch.float32), dist_reduce_fx="sum")
        self.add_state("total", default=torch.tensor(0.0, dtype=torch.float32), dist_reduce_fx="sum")

    def update(self, pred: torch.Tensor, target: torch.Tensor):
        self.r2_sum += r_squared(pred, target)
        self.total += 1

    def compute(self) -> Any:
        return self.r2_sum / self.total


class MetricConfig(ComponentConfig):
    """Family base of the streaming validation metrics, as specs.

    ``build`` gives the ``torchmetrics`` metric the :class:`~sckitflow.training.TrainingPlan` updates on every
    validation batch.

    Another package adds one with ``@component("<package>.metrics.<name>")`` on a subclass, and its
    ``modelbinder.components`` entry point.
    """

    def build(self) -> Metric:
        raise NotImplementedError


@component("sckitflow.metrics.energy_distance")
class EnergyDistanceConfig(MetricConfig):
    """:class:`EnergyDistance`; ``squared=True`` is CellFlow's and scPerturb's E-distance."""

    max_samples: int | None = None
    squared: bool = False

    def build(self) -> EnergyDistance:
        return EnergyDistance(max_samples=self.max_samples, squared=self.squared)


@component("sckitflow.metrics.mmd")
class MaximumMeanDiscrepancyConfig(MetricConfig):
    """:class:`MaximumMeanDiscrepancy`."""

    gammas: tuple[float, ...] = _GAMMAS
    max_samples: int | None = None

    def build(self) -> MaximumMeanDiscrepancy:
        return MaximumMeanDiscrepancy(gammas=list(self.gammas), max_samples=self.max_samples)


@component("sckitflow.metrics.r_squared")
class MeanAggregatedRSquaredConfig(MetricConfig):
    """:class:`MeanAggregatedRSquared`."""

    def build(self) -> MeanAggregatedRSquared:
        return MeanAggregatedRSquared()
