from functools import partial

from sckitflow.core.metrics._metrics import (
    EnergyDistance,
    EnergyDistanceConfig,
    MaximumMeanDiscrepancy,
    MaximumMeanDiscrepancyConfig,
    MeanAggregatedRSquared,
    MeanAggregatedRSquaredConfig,
    MetricConfig,
    energy_distance,
    maximum_mean_discrepancy,
    r_squared,
    rbf_kernel_torch,
)
from sckitflow.core.metrics._populations import (
    c2st,
    ilisi,
    kbet,
    sinkhorn_divergence,
    source_dependence,
    variance_recovery,
    weighted_r2,
    wmse,
)

METRICS_REGISTRY = {
    "e-dist": EnergyDistance,
    "e-dist-sq": partial(EnergyDistance, squared=True),  # scPerturb's and CellFlow's E-distance
    "mmd": MaximumMeanDiscrepancy,
    "r_squared": MeanAggregatedRSquared,
}

__all__ = [
    "EnergyDistance",
    "EnergyDistanceConfig",
    "MaximumMeanDiscrepancyConfig",
    "MeanAggregatedRSquaredConfig",
    "MetricConfig",
    "MaximumMeanDiscrepancy",
    "MeanAggregatedRSquared",
    "METRICS_REGISTRY",
    "c2st",
    "energy_distance",
    "ilisi",
    "kbet",
    "maximum_mean_discrepancy",
    "r_squared",
    "rbf_kernel_torch",
    "sinkhorn_divergence",
    "source_dependence",
    "variance_recovery",
    "weighted_r2",
    "wmse",
]
