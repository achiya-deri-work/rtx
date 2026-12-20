"""Offline end-to-end throughput selection across explicit training configurations."""

import math
from collections.abc import Iterable
from dataclasses import dataclass
from statistics import median


@dataclass(frozen=True)
class TrainingMeasurement:
    """One synchronized, warmed training workload.

    The caller defines a work unit (e.g. non-padding tokens) and a fixed
    workload family. Include model, optimizer, persistent scratch, allocator
    reserve and non-allocator headroom in peak_bytes. Never mix estimates
    with measurements or arithmetic policies without explicit approval.
    """

    name: str
    units: int
    peak_bytes: int
    step_ms: tuple[float, ...]

    def __post_init__(self):
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("expected a nonempty configuration name")
        if any(type(n) is not int or n <= 0 for n in (self.units, self.peak_bytes)):
            raise ValueError("units and peak_bytes must be positive integers")
        samples = tuple(self.step_ms)
        if not samples or any(type(t) not in (float, int) or not math.isfinite(t) or t <= 0 for t in samples):
            raise ValueError("expected positive finite step times in ms")
        object.__setattr__(self, "step_ms", samples)

    @property
    def throughput(self):
        return 1000 * self.units / median(self.step_ms)


def select_training_plan(
    measurements: Iterable[TrainingMeasurement],
    budget_bytes: int,
    *,
    reserve_bytes: int = 0,
    throughput_tolerance: float = 0.0,
) -> TrainingMeasurement | None:
    """Select the fastest measured plan that fits, outside the compiled step.

    Supply only configurations that have already passed the caller's
    correctness and quality gates. A nonzero tolerance prefers the lowest
    peak within that fractional loss from the best throughput. The reserve
    is additional headroom for unmeasured costs such as an input pipeline.
    A miss returns None. No trial, allocation or precision change is implicit.
    """
    if (
        type(budget_bytes) is not int
        or budget_bytes <= 0
        or type(reserve_bytes) is not int
        or reserve_bytes < 0
    ):
        raise ValueError("expected a positive integer budget and nonnegative integer reserve")
    if type(throughput_tolerance) not in (int, float) or not 0 <= throughput_tolerance < 1:
        raise ValueError("throughput_tolerance must be in [0,1)")
    fits = []
    seen = set()
    for row in measurements:
        if not isinstance(row, TrainingMeasurement):
            raise TypeError("expected TrainingMeasurement records")
        key = (row.name, row.units)
        if key in seen:
            raise ValueError("duplicate measurement, pool the samples first")
        seen.add(key)
        if row.peak_bytes <= budget_bytes - reserve_bytes:
            fits.append(row)
    if not fits:
        return None
    floor = (1 - throughput_tolerance) * max(row.throughput for row in fits)
    return min(
        (row for row in fits if row.throughput >= floor),
        key=lambda row: (row.peak_bytes, -row.throughput, row.name, row.units),
    )
