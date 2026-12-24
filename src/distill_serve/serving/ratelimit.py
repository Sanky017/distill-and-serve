"""In-process token-bucket rate limiting and concurrency guards for the inference gateway.

The gateway is a single-process HTTP server (stdlib ``ThreadingHTTPServer``). Multi-process
deployments (gunicorn / k8s replicas) should terminate rate limiting at the ingress instead;
this module keeps the local/preview deployment honest and safe without adding dependencies.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field


@dataclass
class _Bucket:
    """Mutable token bucket state for a single client key."""

    tokens: float
    last_refill_s: float


@dataclass
class TokenBucketLimiter:
    """Thread-safe token-bucket limiter keyed by client identity (API key or client IP).

    Args:
        capacity: Maximum burst size (tokens).
        refill_per_second: Sustained request rate allowed per key.
        clock: Monotonic clock function (injectable for deterministic tests).
    """

    capacity: float = 60.0
    refill_per_second: float = 2.0
    clock: object = time.monotonic
    _buckets: dict[str, _Bucket] = field(default_factory=dict)
    _lock: threading.Lock = field(default_factory=threading.Lock)

    def allow(self, key: str, cost: float = 1.0) -> tuple[bool, float]:
        """Consume ``cost`` tokens for ``key``.

        Returns:
            ``(True, 0.0)`` when allowed, else ``(False, retry_after_seconds)``.
        """
        now = float(self.clock())  # type: ignore[operator]
        with self._lock:
            bucket = self._buckets.get(key)
            if bucket is None:
                bucket = _Bucket(tokens=self.capacity, last_refill_s=now)
                self._buckets[key] = bucket

            elapsed = max(0.0, now - bucket.last_refill_s)
            bucket.tokens = min(
                self.capacity, bucket.tokens + elapsed * self.refill_per_second
            )
            bucket.last_refill_s = now

            if bucket.tokens >= cost:
                bucket.tokens -= cost
                return True, 0.0

            deficit = cost - bucket.tokens
            retry_after = deficit / self.refill_per_second if self.refill_per_second else 1.0
            return False, round(max(retry_after, 0.001), 3)

    def reset(self) -> None:
        """Drop all bucket state (used by tests)."""
        with self._lock:
            self._buckets.clear()
