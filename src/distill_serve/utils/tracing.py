"""High-resolution step latency tracing and percentile statistics."""

from __future__ import annotations

import time
from collections.abc import Sequence
from contextlib import contextmanager

import numpy as np

from distill_serve.schemas import LatencyPercentileSummary, StepLatencyTrace


class StepTimer:
    """Records wall-clock latency (in milliseconds) for named pipeline steps."""

    def __init__(self) -> None:
        self._timings_ms: dict[str, float] = {}

    @contextmanager
    def measure(self, step_name: str):
        """Measure elapsed time in milliseconds for a code block."""
        start_ns = time.perf_counter_ns()
        try:
            yield
        finally:
            elapsed_ms = (time.perf_counter_ns() - start_ns) / 1_000_000.0
            self._timings_ms[step_name] = round(elapsed_ms, 4)

    def record_manual(self, step_name: str, duration_ms: float) -> None:
        """Record an explicitly measured duration in milliseconds."""
        self._timings_ms[step_name] = round(max(0.0, float(duration_ms)), 4)

    @property
    def timings(self) -> dict[str, float]:
        return dict(self._timings_ms)


def compute_percentile_summary(values_ms: Sequence[float]) -> LatencyPercentileSummary:
    """Compute mean, p50, p95, p99, min, and max latency in milliseconds."""
    if not values_ms:
        return LatencyPercentileSummary(
            mean_ms=0.0,
            p50_ms=0.0,
            p95_ms=0.0,
            p99_ms=0.0,
            min_ms=0.0,
            max_ms=0.0,
        )
    arr = np.asarray(values_ms, dtype=np.float64)
    return LatencyPercentileSummary(
        mean_ms=round(float(np.mean(arr)), 4),
        p50_ms=round(float(np.percentile(arr, 50)), 4),
        p95_ms=round(float(np.percentile(arr, 95)), 4),
        p99_ms=round(float(np.percentile(arr, 99)), 4),
        min_ms=round(float(np.min(arr)), 4),
        max_ms=round(float(np.max(arr)), 4),
    )


def summarize_step_traces(
    traces: Sequence[StepLatencyTrace],
) -> dict[str, LatencyPercentileSummary]:
    """Aggregate a sequence of per-request StepLatencyTrace records by step name."""
    return {
        "prompt_build_ms": compute_percentile_summary([t.prompt_build_ms for t in traces]),
        "inference_ms": compute_percentile_summary([t.inference_ms for t in traces]),
        "parse_validate_ms": compute_percentile_summary([t.parse_validate_ms for t in traces]),
        "db_log_ms": compute_percentile_summary([t.db_log_ms for t in traces]),
        "total_e2e_ms": compute_percentile_summary([t.total_e2e_ms for t in traces]),
    }
