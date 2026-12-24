"""In-process metrics registry with percentile helpers and Prometheus text exposition.

Everything here is measured, never synthesized. When the gateway runs with the offline
deterministic stub, the numbers describe *gateway overhead + stub compute* and are labelled
as such via the ``distill_serve_is_synthetic_stub`` gauge — never presented as model latency.
"""

from __future__ import annotations

import math
import threading
from dataclasses import dataclass, field
from typing import Any


def percentile(values: list[float], pct: float) -> float:
    """Nearest-rank percentile (``pct`` in 0..100) over ``values``; 0.0 when empty."""
    if not values:
        return 0.0
    ordered = sorted(values)
    if pct <= 0:
        return round(ordered[0], 4)
    if pct >= 100:
        return round(ordered[-1], 4)
    rank = math.ceil((pct / 100.0) * len(ordered)) - 1
    return round(ordered[max(0, min(rank, len(ordered) - 1))], 4)


@dataclass
class MetricsRegistry:
    """Thread-safe counters, gauges, and latency reservoirs for one gateway process."""

    max_samples: int = 5000
    counters: dict[str, float] = field(default_factory=dict)
    gauges: dict[str, float] = field(default_factory=dict)
    latencies: dict[str, list[float]] = field(default_factory=dict)
    _lock: threading.Lock = field(default_factory=threading.Lock)

    # ------------------------------------------------------------------ writes
    def incr(self, name: str, value: float = 1.0) -> None:
        """Increment a named counter."""
        with self._lock:
            self.counters[name] = self.counters.get(name, 0.0) + value

    def set_gauge(self, name: str, value: float) -> None:
        """Set a named gauge to an absolute value."""
        with self._lock:
            self.gauges[name] = value

    def observe(self, name: str, value_ms: float) -> None:
        """Record one latency sample (milliseconds) in a bounded reservoir."""
        with self._lock:
            samples = self.latencies.setdefault(name, [])
            samples.append(float(value_ms))
            if len(samples) > self.max_samples:
                del samples[: len(samples) - self.max_samples]

    # ------------------------------------------------------------------- reads
    def snapshot(self) -> dict[str, Any]:
        """Return a JSON-serializable snapshot including p50/p95/p99 per latency series."""
        with self._lock:
            counters = dict(self.counters)
            gauges = dict(self.gauges)
            latencies = {k: list(v) for k, v in self.latencies.items()}

        latency_summary = {
            name: {
                "count": len(samples),
                "p50": percentile(samples, 50),
                "p95": percentile(samples, 95),
                "p99": percentile(samples, 99),
                "max": round(max(samples), 4) if samples else 0.0,
                "mean": round(sum(samples) / len(samples), 4) if samples else 0.0,
            }
            for name, samples in latencies.items()
        }

        total = counters.get("http_requests_total", 0.0)
        fallbacks = counters.get("triage_fallback_total", 0.0)
        invalid = counters.get("triage_schema_failures_total", 0.0)
        return {
            "counters": counters,
            "gauges": gauges,
            "latency_ms": latency_summary,
            "derived": {
                "total_requests": int(total),
                "fallback_rate": round(fallbacks / total, 4) if total else 0.0,
                "schema_failure_rate": round(invalid / total, 4) if total else 0.0,
            },
        }

    def prometheus(self) -> str:
        """Render counters, gauges, and latency percentiles in Prometheus text format."""
        snap = self.snapshot()
        lines: list[str] = []

        for name, value in sorted(snap["counters"].items()):
            lines.append(f"# TYPE distill_serve_{name} counter")
            lines.append(f"distill_serve_{name} {value:g}")

        for name, value in sorted(snap["gauges"].items()):
            lines.append(f"# TYPE distill_serve_{name} gauge")
            lines.append(f"distill_serve_{name} {value:g}")

        for name, stats in sorted(snap["latency_ms"].items()):
            safe = name.replace(".", "_")
            base = safe if safe.endswith("_ms") else f"{safe}_ms"
            lines.append(f"# TYPE distill_serve_{base} summary")
            for quantile, key in (("0.5", "p50"), ("0.95", "p95"), ("0.99", "p99")):
                lines.append(f'distill_serve_{base}{{quantile="{quantile}"}} {stats[key]:g}')
            lines.append(f"distill_serve_{base}_count {stats['count']}")
            lines.append(f"distill_serve_{base}_sum {round(stats['mean'] * stats['count'], 4):g}")

        return "\n".join(lines) + "\n"
