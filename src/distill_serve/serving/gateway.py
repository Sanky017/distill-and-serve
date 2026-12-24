"""Production-shaped inference gateway (stdlib only, no FastAPI/uvicorn required).

Responsibilities
----------------
* Routing for the console, API docs, OpenAPI contract, health/readiness, Prometheus metrics,
  single + batch triage, the Formula 1 pit-wall pack, and the feedback flywheel.
* Bearer-token auth (enabled when ``GATEWAY_API_KEY`` is set), per-client token-bucket rate
  limiting, an in-flight concurrency guard, body-size limits, and request IDs.
* Structured JSON access logs plus per-step latency telemetry into the database.

The transport (``ThreadingHTTPServer``) is a thin adapter around :class:`Gateway.handle`, so
the entire request/response contract is unit-testable without opening a socket.
"""

from __future__ import annotations

import json
import os
import threading
import time
import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Any
from urllib.parse import parse_qs, urlparse

from pydantic import BaseModel, ValidationError

from distill_serve.f1_motorsport import (
    F1RaceEventInput,
    F1TriagePrediction,
    get_f1_guided_json_schema,
)
from distill_serve.models.stubs import DeterministicOfflineLLMStub
from distill_serve.prompts import get_guided_json_schema
from distill_serve.schemas import TicketInput, TriagePrediction
from distill_serve.serving.console import render_console_html
from distill_serve.serving.f1_service import F1BackendError, F1PitWallService
from distill_serve.serving.metrics import MetricsRegistry
from distill_serve.serving.openapi import build_openapi_spec, render_docs_html
from distill_serve.serving.presets import load_f1_presets, load_support_presets
from distill_serve.serving.ratelimit import TokenBucketLimiter
from distill_serve.serving.service import TriageInferenceService
from distill_serve.storage.db import create_database

GATEWAY_VERSION = "0.2.0"
MAX_BODY_BYTES = 262_144
PROTECTED_PREFIXES = (
    "/v1/triage",
    "/v1/feedback",
    "/v1/logs",
    "/v1/metrics/summary",
    "/v1/models",
)


@dataclass
class GatewayConfig:
    """Runtime configuration resolved from environment variables (all optional)."""

    api_key: str | None = None
    rate_limit_capacity: float = 300.0
    rate_limit_per_second: float = 50.0
    max_inflight: int = 32
    max_batch_size: int = 50
    cors_origin: str | None = None
    log_requests: bool = True

    @classmethod
    def from_env(cls) -> "GatewayConfig":
        """Build configuration from ``GATEWAY_*`` environment variables."""
        key = os.environ.get("GATEWAY_API_KEY", "").strip()
        cors = os.environ.get("GATEWAY_CORS_ORIGIN", "").strip() or None
        return cls(
            api_key=key or None,
            rate_limit_capacity=float(os.environ.get("GATEWAY_RATE_LIMIT_CAPACITY", "300")),
            rate_limit_per_second=float(os.environ.get("GATEWAY_RATE_LIMIT_PER_SECOND", "50")),
            max_inflight=int(os.environ.get("GATEWAY_MAX_INFLIGHT", "32")),
            max_batch_size=int(os.environ.get("GATEWAY_MAX_BATCH_SIZE", "50")),
            cors_origin=cors,
            log_requests=os.environ.get("GATEWAY_LOG_REQUESTS", "1") not in {"0", "false", "no"},
        )


@dataclass
class GatewayResponse:
    """Transport-agnostic response object returned by :meth:`Gateway.handle`."""

    status: int
    body: bytes
    content_type: str = "application/json"
    headers: dict[str, str] = field(default_factory=dict)

    @classmethod
    def json(cls, status: int, payload: Any, headers: dict[str, str] | None = None) -> "GatewayResponse":
        """Serialize ``payload`` as compact JSON."""
        return cls(
            status=status,
            body=json.dumps(payload, sort_keys=True, default=str).encode("utf-8"),
            content_type="application/json",
            headers=headers or {},
        )

    @classmethod
    def text(cls, status: int, text: str, content_type: str = "text/plain; charset=utf-8") -> "GatewayResponse":
        """Return a plain/HTML text body."""
        return cls(status=status, body=text.encode("utf-8"), content_type=content_type)


def _enum_options(annotation: Any) -> list[str] | None:
    origin = getattr(annotation, "__origin__", None)
    candidates = [annotation]
    if origin is not None:  # Optional[...] / Union[...]
        candidates = list(getattr(annotation, "__args__", []) or [])
    for cand in candidates:
        if isinstance(cand, type) and issubclass(cand, Enum):
            return [member.value for member in cand]
    return None


def describe_model(model_cls: type[BaseModel], textarea_fields: set[str] | None = None) -> list[dict[str, Any]]:
    """Describe pydantic fields (enum options, bools, text widgets) for UI clients."""
    textarea_fields = textarea_fields or set()
    described: list[dict[str, Any]] = []
    for name, info in model_cls.model_fields.items():
        options = _enum_options(info.annotation)
        ann = info.annotation
        if options is not None:
            kind = "enum"
        elif ann is bool:
            kind = "bool"
        elif ann is int:
            kind = "int"
        else:
            kind = "textarea" if name in textarea_fields else "text"
        described.append(
            {
                "name": name,
                "kind": kind,
                "options": options or [],
                "required": info.is_required(),
            }
        )
    return described


class Gateway:
    """Holds services, metrics, and configuration; routes one request at a time."""

    def __init__(
        self,
        service: TriageInferenceService | None = None,
        f1_service: F1PitWallService | None = None,
        config: GatewayConfig | None = None,
        db: Any | None = None,
    ) -> None:
        self.config = config or GatewayConfig.from_env()
        self.db = db or create_database()
        self.service = service or TriageInferenceService(db=self.db)
        self.f1_service = f1_service or F1PitWallService(db=self.db)
        self.metrics = MetricsRegistry()
        self.limiter = TokenBucketLimiter(
            capacity=self.config.rate_limit_capacity,
            refill_per_second=self.config.rate_limit_per_second,
        )
        self._inflight = threading.BoundedSemaphore(self.config.max_inflight)
        self.started_at = time.time()
        self._log_lock = threading.Lock()
        self._support_presets = load_support_presets()
        self._f1_presets = load_f1_presets()

    # ------------------------------------------------------------------ helpers
    @property
    def is_synthetic_stub(self) -> bool:
        """True when the student client is a deterministic offline stub."""
        return bool(getattr(self.service.student_client, "is_synthetic_stub", True))

    @property
    def mode(self) -> str:
        """``offline`` or ``live`` depending on the resolved student client."""
        return "offline" if self.is_synthetic_stub else "live"

    def _error(
        self,
        status: int,
        code: str,
        message: str,
        request_id: str,
        details: Any = None,
    ) -> GatewayResponse:
        payload: dict[str, Any] = {
            "error": {"code": code, "message": message, "request_id": request_id}
        }
        if details is not None:
            payload["error"]["details"] = details
        self.metrics.incr("http_errors_total")
        return GatewayResponse.json(status, payload)

    def _check_auth(self, headers: dict[str, str]) -> bool:
        if not self.config.api_key:
            return True
        header = headers.get("authorization") or headers.get("Authorization") or ""
        token = header[7:].strip() if header.lower().startswith("bearer ") else ""
        if token == self.config.api_key:
            return True
        self.metrics.incr("auth_failures_total")
        return False

    def _cors_headers(self) -> dict[str, str]:
        if not self.config.cors_origin:
            return {}
        return {
            "Access-Control-Allow-Origin": self.config.cors_origin,
            "Access-Control-Allow-Headers": "Authorization, Content-Type, X-Request-ID",
            "Access-Control-Allow-Methods": "GET, POST, OPTIONS",
        }

    def _log_access(
        self,
        request_id: str,
        method: str,
        path: str,
        status: int,
        duration_ms: float,
        client_ip: str,
    ) -> None:
        if not self.config.log_requests:
            return
        record = {
            "ts": round(time.time(), 3),
            "request_id": request_id,
            "method": method,
            "path": path,
            "status": status,
            "duration_ms": round(duration_ms, 3),
            "client": client_ip,
            "mode": self.mode,
        }
        with self._log_lock:
            print(json.dumps(record, sort_keys=True), flush=True)

    def domain_catalogue(self) -> dict[str, Any]:
        """Describe both domain packs for UI clients (enums, widgets, presets)."""
        return {
            "mode": self.mode,
            "is_synthetic_stub": self.is_synthetic_stub,
            "student_model": self.service.student_client.model_id,
            "fallback_teacher_model": getattr(self.service.fallback_teacher_client, "model_id", None),
            "domains": [
                {
                    "id": "support",
                    "label": "SaaS Support Triage",
                    "description": (
                        "B2B SaaS / cloud support tickets -> category, urgency, routing team, "
                        "sentiment, escalation flag, affected component, rationale."
                    ),
                    "endpoint": "/v1/triage",
                    "input_fields": describe_model(TicketInput, {"body"}),
                    "output_fields": describe_model(TriagePrediction, {"summary_rationale"}),
                    "presets": self._support_presets,
                },
                {
                    "id": "f1_pitwall",
                    "label": "Formula 1 Pit Wall",
                    "description": (
                        "Driver radio / ECU telemetry / FIA race-control messages -> incident "
                        "category, urgency, engineering routing, driver tone, box-or-stay-out call."
                    ),
                    "endpoint": "/v1/triage/f1",
                    "backend": self.f1_service.backend,
                    "input_fields": describe_model(F1RaceEventInput, {"body"}),
                    "output_fields": describe_model(F1TriagePrediction, {"pitwall_call_summary"}),
                    "presets": self._f1_presets,
                },
            ],
        }

    # ---------------------------------------------------------------- dispatch
    def handle(
        self,
        method: str,
        path: str,
        query: dict[str, list[str]] | None = None,
        headers: dict[str, str] | None = None,
        body: bytes = b"",
        client_ip: str = "127.0.0.1",
    ) -> GatewayResponse:
        """Route one HTTP request and return a :class:`GatewayResponse`."""
        started = time.perf_counter()
        request_id = (headers or {}).get("x-request-id") or uuid.uuid4().hex[:16]
        if "?" in path and not query:
            path, query = parse_query(path)
        query = query or {}
        headers = headers or {}
        metrics = self.metrics
        metrics.incr("http_requests_total")

        try:
            response = self._route(method, path, query, headers, body, request_id, client_ip)
        except Exception as exc:  # noqa: BLE001 - last-resort guard, never leak a traceback
            response = self._error(
                500, "internal_error", f"{type(exc).__name__}: {exc}", request_id
            )

        duration_ms = (time.perf_counter() - started) * 1000.0
        metrics.observe("http_request_ms", duration_ms)
        response.headers.setdefault("X-Request-ID", request_id)
        response.headers.setdefault("X-Gateway-Version", GATEWAY_VERSION)
        for k, v in self._cors_headers().items():
            response.headers.setdefault(k, v)
        self._log_access(request_id, method, path, response.status, duration_ms, client_ip)
        return response

    def _route(
        self,
        method: str,
        path: str,
        query: dict[str, list[str]],
        headers: dict[str, str],
        body: bytes,
        request_id: str,
        client_ip: str = "127.0.0.1",
    ) -> GatewayResponse:
        if method == "OPTIONS":
            return GatewayResponse.json(204, {})

        # ---------------------------------------------------------- public reads
        if path == "/" and method == "GET":
            return GatewayResponse.text(200, render_console_html(), "text/html; charset=utf-8")
        if path == "/docs" and method == "GET":
            spec = build_openapi_spec(
                version=GATEWAY_VERSION, mode=self.mode, is_synthetic_stub=self.is_synthetic_stub
            )
            return GatewayResponse.text(200, render_docs_html(spec), "text/html; charset=utf-8")
        if path == "/openapi.json" and method == "GET":
            return GatewayResponse.json(
                200,
                build_openapi_spec(
                    version=GATEWAY_VERSION,
                    mode=self.mode,
                    is_synthetic_stub=self.is_synthetic_stub,
                ),
            )
        if path == "/favicon.ico":
            return GatewayResponse(status=204, body=b"")

        # ----------------------------------------------------- auth & rate limit
        protected = any(path.startswith(p) for p in PROTECTED_PREFIXES)
        if protected and not self._check_auth(headers):
            return self._error(401, "unauthorized", "Missing or invalid bearer token", request_id)

        forwarded = (headers.get("x-forwarded-for") or "").split(",")[0].strip()
        client_key = self.config.api_key or forwarded or client_ip or "anonymous"
        cost = 1.0
        if path == "/v1/triage/batch":
            cost = float(max(1, min(self.config.max_batch_size, len(body) // 120 + 1)))
        allowed, retry_after = self.limiter.allow(client_key, cost=cost)
        if not allowed:
            self.metrics.incr("rate_limited_total")
            return self._error(
                429,
                "rate_limited",
                f"Rate limit exceeded; retry in {retry_after}s",
                request_id,
            )

        # ------------------------------------------------------------- ops reads
        if path == "/healthz" and method == "GET":
            return GatewayResponse.json(
                200,
                {
                    "status": "ok" if self.db.health_check() else "degraded",
                    "version": GATEWAY_VERSION,
                    "mode": self.mode,
                    "is_synthetic_stub": self.is_synthetic_stub,
                    "uptime_seconds": round(time.time() - self.started_at, 3),
                    "support": self.service.health(),
                    "f1_pitwall": self.f1_service.health(),
                },
            )
        if path == "/readyz" and method == "GET":
            ready = bool(self.db.health_check())
            return GatewayResponse.json(
                200 if ready else 503,
                {
                    "ready": ready,
                    "checks": {"database": ready, "model_client": True},
                    "mode": self.mode,
                },
            )
        if path == "/metrics" and method == "GET":
            self.metrics.set_gauge("inflight_requests", self._inflight_value())
            self.metrics.set_gauge("uptime_seconds", round(time.time() - self.started_at, 3))
            self.metrics.set_gauge("is_synthetic_stub", 1.0 if self.is_synthetic_stub else 0.0)
            return GatewayResponse.text(200, self.metrics.prometheus())
        if path == "/v1/metrics/summary" and method == "GET":
            snapshot = self.metrics.snapshot()
            snapshot["gauges"]["inflight_requests"] = self._inflight_value()
            snapshot["model"] = {
                "mode": self.mode,
                "student_model": self.service.student_client.model_id,
                "is_synthetic_stub": self.is_synthetic_stub,
                "f1_backend": self.f1_service.backend,
            }
            return GatewayResponse.json(200, snapshot)
        if path == "/v1/models" and method == "GET":
            return GatewayResponse.json(
                200,
                {
                    "active": self.service.student_client.model_id,
                    "mode": self.mode,
                    "profiles": list(DeterministicOfflineLLMStub.SUPPORTED_PROFILES)
                    + ["live-teacher", "live-vllm-student"],
                },
            )
        if path == "/v1/domains" and method == "GET":
            return GatewayResponse.json(200, self.domain_catalogue())
        if path == "/v1/schema" and method == "GET":
            return GatewayResponse.json(200, get_guided_json_schema())
        if path == "/v1/schema/f1" and method == "GET":
            return GatewayResponse.json(200, get_f1_guided_json_schema())
        if path == "/v1/logs" and method == "GET":
            limit = _int_param(query, "limit", 50, minimum=1, maximum=500)
            return GatewayResponse.json(200, {"logs": self.db.get_prediction_logs(limit=limit)})
        if path == "/v1/feedback" and method == "GET":
            limit = _int_param(query, "limit", 50, minimum=1, maximum=500)
            domain = (query.get("domain") or [None])[0]
            rows = self.db.get_feedback(limit=limit, domain=domain)
            accepted = sum(1 for r in rows if r.get("verdict") == "accept")
            return GatewayResponse.json(
                200,
                {
                    "feedback": rows,
                    "count": len(rows),
                    "accept_rate": round(accepted / len(rows), 4) if rows else 0.0,
                },
            )

        # -------------------------------------------------------- inference writes
        if path == "/v1/triage" and method == "POST":
            return self._post_triage(body, request_id)
        if path == "/v1/triage/batch" and method == "POST":
            return self._post_batch(body, request_id)
        if path == "/v1/triage/f1" and method == "POST":
            return self._post_f1(body, request_id)
        if path == "/v1/feedback" and method == "POST":
            return self._post_feedback(body, request_id)

        return self._error(404, "not_found", f"No route for {method} {path}", request_id)

    def _inflight_value(self) -> int:
        return max(0, self.config.max_inflight - getattr(self._inflight, "_value", 0))

    # ------------------------------------------------------------ write handlers
    def _post_triage(self, body: bytes, request_id: str) -> GatewayResponse:
        ticket, err = _parse_model(TicketInput, body, request_id, self.metrics)
        if err is not None:
            return err
        assert ticket is not None
        if not self._acquire():
            return self._error(503, "overloaded", "Too many in-flight requests", request_id)
        try:
            result = self.service.triage_ticket(ticket)
        finally:
            self._inflight.release()
        self._record_triage_metrics(result)
        return GatewayResponse.json(200, result)

    def _post_batch(self, body: bytes, request_id: str) -> GatewayResponse:
        try:
            payload = json.loads(body or b"{}")
        except json.JSONDecodeError as exc:
            return self._error(400, "invalid_json", f"Malformed JSON: {exc.msg}", request_id)
        tickets = payload.get("tickets") if isinstance(payload, dict) else None
        if not isinstance(tickets, list) or not tickets:
            return self._error(
                422, "invalid_payload", "'tickets' must be a non-empty array", request_id
            )
        if len(tickets) > self.config.max_batch_size:
            return self._error(
                413,
                "batch_too_large",
                f"Batch size {len(tickets)} exceeds limit {self.config.max_batch_size}",
                request_id,
            )

        started = time.perf_counter()
        results: list[dict[str, Any]] = []
        failed = 0
        for idx, raw in enumerate(tickets):
            try:
                ticket = TicketInput.model_validate(raw)
            except ValidationError as exc:
                failed += 1
                results.append(
                    {
                        "index": idx,
                        "ok": False,
                        "error": {"code": "validation_error", "details": _validation_details(exc)},
                    }
                )
                continue
            try:
                result = self.service.triage_ticket(ticket)
                self._record_triage_metrics(result)
                results.append({"index": idx, "ok": True, **result})
            except Exception as exc:  # noqa: BLE001 - isolate per-item failures
                failed += 1
                results.append(
                    {"index": idx, "ok": False, "error": {"code": "inference_error", "message": str(exc)}}
                )

        elapsed = round((time.perf_counter() - started) * 1000.0, 3)
        self.metrics.incr("batch_requests_total")
        return GatewayResponse.json(
            200,
            {
                "count": len(results),
                "failed": failed,
                "succeeded": len(results) - failed,
                "wall_ms": elapsed,
                "is_synthetic_stub": self.is_synthetic_stub,
                "results": results,
            },
        )

    def _post_f1(self, body: bytes, request_id: str) -> GatewayResponse:
        event, err = _parse_model(F1RaceEventInput, body, request_id, self.metrics)
        if err is not None:
            return err
        assert event is not None
        if not self._acquire():
            return self._error(503, "overloaded", "Too many in-flight requests", request_id)
        try:
            result = self.f1_service.triage_event(event)
        except F1BackendError as exc:
            return self._error(502, "f1_backend_error", str(exc), request_id)
        finally:
            self._inflight.release()
        self.metrics.incr("f1_requests_total")
        self.metrics.observe("f1_total_ms", result["latency_trace_ms"]["total_e2e_ms"])
        return GatewayResponse.json(200, result)

    def _post_feedback(self, body: bytes, request_id: str) -> GatewayResponse:
        try:
            payload = json.loads(body or b"{}")
        except json.JSONDecodeError as exc:
            return self._error(400, "invalid_json", f"Malformed JSON: {exc.msg}", request_id)
        if not isinstance(payload, dict):
            return self._error(422, "invalid_payload", "Expected a JSON object", request_id)

        domain = payload.get("domain")
        event_id = payload.get("event_id")
        verdict = payload.get("verdict")
        if domain not in {"support", "f1_pitwall"}:
            return self._error(
                422, "invalid_payload", "domain must be 'support' or 'f1_pitwall'", request_id
            )
        if not isinstance(event_id, str) or not event_id.strip():
            return self._error(422, "invalid_payload", "event_id is required", request_id)
        if verdict not in {"accept", "reject", "correct"}:
            return self._error(
                422, "invalid_payload", "verdict must be accept, reject, or correct", request_id
            )

        corrected = payload.get("corrected")
        if corrected is not None:
            model = TriagePrediction if domain == "support" else F1TriagePrediction
            try:
                model.model_validate(corrected)
            except ValidationError as exc:
                return self._error(
                    422,
                    "invalid_correction",
                    "corrected payload does not satisfy the domain schema",
                    request_id,
                    details=_validation_details(exc),
                )
            verdict = "correct"

        note = payload.get("note")
        row_id = self.db.log_feedback(
            domain=domain,
            event_id=event_id,
            input_payload=payload.get("input"),
            prediction=payload.get("prediction"),
            corrected=corrected,
            verdict=verdict,
            note=note if isinstance(note, str) else None,
        )
        self.metrics.incr("feedback_total")
        return GatewayResponse.json(
            201,
            {
                "id": row_id,
                "domain": domain,
                "event_id": event_id,
                "verdict": verdict,
                "message": "Feedback stored. Export with `distill-serve export-feedback`.",
            },
        )

    # ------------------------------------------------------------------ metrics
    def _record_triage_metrics(self, result: dict[str, Any]) -> None:
        self.metrics.incr("triage_requests_total")
        if result.get("fallback_used"):
            self.metrics.incr("triage_fallback_total")
        if result.get("prediction") is None:
            self.metrics.incr("triage_schema_failures_total")
        trace = result.get("latency_trace_ms") or {}
        self.metrics.observe("triage_total_ms", float(trace.get("total_e2e_ms", 0.0)))
        for step in ("prompt_build_ms", "inference_ms", "parse_validate_ms", "db_log_ms"):
            self.metrics.observe(f"triage_{step}", float(trace.get(step, 0.0)))

    def _acquire(self) -> bool:
        return self._inflight.acquire(blocking=False)


# ---------------------------------------------------------------- module helpers
def _int_param(
    query: dict[str, list[str]], name: str, default: int, minimum: int = 0, maximum: int = 1000
) -> int:
    raw = (query.get(name) or [None])[0]
    try:
        value = int(raw) if raw is not None else default
    except (TypeError, ValueError):
        value = default
    return max(minimum, min(maximum, value))


def _validation_details(exc: ValidationError) -> Any:
    try:
        return json.loads(exc.json())
    except Exception:  # noqa: BLE001
        return [{"msg": str(exc)}]


def _parse_model(
    model_cls: type[BaseModel],
    body: bytes,
    request_id: str,
    metrics: MetricsRegistry,
) -> tuple[Any | None, GatewayResponse | None]:
    if not body:
        metrics.incr("http_errors_total")
        return None, GatewayResponse.json(
            400,
            {
                "error": {
                    "code": "empty_body",
                    "message": "Request body is required",
                    "request_id": request_id,
                }
            },
        )
    try:
        return model_cls.model_validate_json(body), None
    except ValidationError as exc:
        metrics.incr("http_errors_total")
        return None, GatewayResponse.json(
            422,
            {
                "error": {
                    "code": "validation_error",
                    "message": f"Payload does not satisfy {model_cls.__name__}",
                    "request_id": request_id,
                    "details": _validation_details(exc),
                }
            },
        )


def parse_query(raw_path: str) -> tuple[str, dict[str, list[str]]]:
    """Split a raw request target into ``(path, parsed_query)``."""
    parsed = urlparse(raw_path)
    return parsed.path or "/", parse_qs(parsed.query)
