"""Formula 1 pit-wall triage service: deterministic offline oracle or live vLLM student.

Backends:
    * ``stub``  — deterministic race-engineering oracle. Always labelled
      ``is_synthetic_stub=True`` and ``backend="deterministic_oracle_stub"``.
    * ``vllm``  — the fine-tuned F1 student served by vLLM with ``guided_json`` constrained
      decoding. Failures raise :class:`F1BackendError` (HTTP 502 upstream) instead of silently
      substituting the oracle, so measured numbers can never be confused with stub output.
"""

from __future__ import annotations

import json
import os
from typing import Any

from distill_serve.f1_motorsport import (
    F1RaceEventInput,
    F1TriagePrediction,
    build_f1_prompt_messages,
    deterministic_f1_oracle_triage,
    get_f1_guided_json_schema,
)
from distill_serve.schemas import StepLatencyTrace
from distill_serve.utils.tracing import StepTimer


class F1BackendError(RuntimeError):
    """Raised when the live F1 student backend is unreachable or returns invalid JSON."""


def resolve_f1_backend(backend: str | None = None) -> str:
    """Resolve the F1 backend: explicit argument, then ``F1_BACKEND``, then global mode."""
    if backend:
        return backend
    explicit = os.environ.get("F1_BACKEND")
    if explicit:
        return explicit
    return "vllm" if os.environ.get("DISTILL_SERVE_MODE", "offline") == "live" else "stub"


class F1PitWallService:
    """Serve Formula 1 pit-wall triage with per-step latency tracing."""

    def __init__(self, backend: str | None = None, db: Any | None = None) -> None:
        self.backend = resolve_f1_backend(backend)
        self.db = db
        self.total_events = 0
        self.backend_errors = 0

    # ------------------------------------------------------------------ internals
    def _generate_stub(self, event: F1RaceEventInput) -> tuple[dict[str, Any], float, float]:
        timer = StepTimer()
        with timer.measure("prompt_build_ms"):
            build_f1_prompt_messages(event)  # prompt construction is timed even for the oracle
        with timer.measure("inference_ms"):
            prediction = deterministic_f1_oracle_triage(event)
            raw = json.dumps(prediction.model_dump(mode="json"), sort_keys=True)
        with timer.measure("parse_validate_ms"):
            validated = F1TriagePrediction.model_validate_json(raw)
        return (
            validated.model_dump(mode="json"),
            timer.timings["prompt_build_ms"],
            timer.timings["inference_ms"] + timer.timings["parse_validate_ms"],
        )

    def _generate_live(self, event: F1RaceEventInput) -> tuple[dict[str, Any], float, float]:
        try:
            import httpx
        except ImportError as exc:  # pragma: no cover - httpx is a core dependency
            raise F1BackendError("httpx is required for the live F1 backend") from exc

        timer = StepTimer()
        base_url = os.environ.get("VLLM_BASE_URL", "http://localhost:8000/v1").rstrip("/")
        api_key = os.environ.get("VLLM_API_KEY", "EMPTY")
        model_name = os.environ.get("VLLM_F1_SERVED_MODEL_NAME", "qwen2.5-1.5b-f1-awq")
        timeout = float(os.environ.get("VLLM_TIMEOUT_SECONDS", "10"))

        with timer.measure("prompt_build_ms"):
            payload = {
                "model": model_name,
                "messages": build_f1_prompt_messages(event),
                "temperature": 0.0,
                "max_tokens": 260,
                "guided_json": get_f1_guided_json_schema(),
            }

        with timer.measure("inference_ms"):
            try:
                with httpx.Client(timeout=timeout) as client:
                    resp = client.post(
                        f"{base_url}/chat/completions",
                        headers={
                            "Authorization": f"Bearer {api_key}",
                            "Content-Type": "application/json",
                        },
                        json=payload,
                    )
                    resp.raise_for_status()
                    body = resp.json()
            except Exception as exc:  # noqa: BLE001 - surfaced as an upstream error
                raise F1BackendError(f"live F1 student backend failed: {exc}") from exc

        raw_text = body["choices"][0]["message"]["content"]

        with timer.measure("parse_validate_ms"):
            try:
                validated = F1TriagePrediction.model_validate_json(raw_text)
            except Exception as exc:  # noqa: BLE001
                raise F1BackendError(
                    f"live F1 student returned schema-invalid JSON: {exc}"
                ) from exc

        return (
            validated.model_dump(mode="json"),
            timer.timings["prompt_build_ms"],
            timer.timings["inference_ms"] + timer.timings["parse_validate_ms"],
        )

    # -------------------------------------------------------------------- public
    def triage_event(self, event: F1RaceEventInput) -> dict[str, Any]:
        """Triage one trackside event and persist a latency-traced telemetry record."""
        self.total_events += 1
        is_stub = self.backend == "stub"
        timer = StepTimer()
        try:
            if is_stub:
                prediction, prompt_ms, model_ms = self._generate_stub(event)
                model_id, backend_name = "f1-pitwall-oracle-stub", "deterministic_oracle_stub"
            else:
                prediction, prompt_ms, model_ms = self._generate_live(event)
                model_id = os.environ.get("VLLM_F1_SERVED_MODEL_NAME", "qwen2.5-1.5b-f1-awq")
                backend_name = "vllm_guided_json"
        except F1BackendError:
            self.backend_errors += 1
            raise

        trace = StepLatencyTrace(
            prompt_build_ms=round(prompt_ms, 4),
            inference_ms=round(model_ms, 4),
            parse_validate_ms=0.0,
            db_log_ms=0.0,
            total_e2e_ms=round(prompt_ms + model_ms, 4),
        )

        log_id: int | None = None
        if self.db is not None:
            with timer.measure("db_log_ms"):
                log_id = self.db.log_domain_event(
                    domain="f1_pitwall",
                    event_id=event.event_id,
                    model_id=model_id,
                    payload=prediction,
                    latency_trace=trace.model_copy(update={"db_log_ms": 0.0}),
                    is_synthetic_stub=is_stub,
                )
            db_ms = timer.timings["db_log_ms"]
            trace = trace.model_copy(
                update={
                    "db_log_ms": round(db_ms, 4),
                    "total_e2e_ms": round(trace.total_e2e_ms + db_ms, 4),
                }
            )

        return {
            "domain": "f1_pitwall",
            "log_id": log_id,
            "event_id": event.event_id,
            "backend": backend_name,
            "model_used": model_id,
            "is_synthetic_stub": is_stub,
            "prediction": prediction,
            "latency_trace_ms": trace.model_dump(mode="json"),
        }

    def health(self) -> dict[str, Any]:
        """Describe the configured F1 backend for ``/healthz``."""
        return {
            "backend": self.backend,
            "is_synthetic_stub": self.backend == "stub",
            "total_events": self.total_events,
            "backend_errors": self.backend_errors,
        }
