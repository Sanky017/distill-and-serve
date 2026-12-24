"""End-to-end tests for the product surface: console, gateway contract, auth, rate limits,
batch isolation, F1 pack, metrics, and the feedback -> SFT export loop.

All tests run against the transport-agnostic ``Gateway.handle`` or a live loopback server, so
they exercise the exact code path the browser and Docker container use, with zero network egress.
"""

from __future__ import annotations

import json
import threading
from pathlib import Path

import httpx

from distill_serve.f1_motorsport import F1RaceEventInput
from distill_serve.pipeline.feedback_export import export_feedback_to_sft
from distill_serve.schemas import CustomerTier, IntakeChannel, TicketInput
from distill_serve.serving.gateway import Gateway, GatewayConfig
from distill_serve.serving.http_app import create_http_server
from distill_serve.serving.ratelimit import TokenBucketLimiter
from distill_serve.serving.service import TriageInferenceService
from distill_serve.storage.db import InMemoryDatabaseStub


def make_gateway(**config_overrides: object) -> Gateway:
    db = InMemoryDatabaseStub()
    service = TriageInferenceService(db=db)
    kwargs: dict[str, object] = {"api_key": None, "log_requests": False}
    kwargs.update(config_overrides)
    config = GatewayConfig(**kwargs)  # type: ignore[arg-type]
    return Gateway(service=service, config=config, db=db)


def ticket_payload(ticket_id: str = "PROD-001") -> dict[str, object]:
    return TicketInput(
        ticket_id=ticket_id,
        customer_tier=CustomerTier.ENTERPRISE,
        channel=IntakeChannel.PAGER_WEBHOOK,
        subject="Production ingestion API returning 503 across all regions",
        body="Every call to /v2/ingest has failed since 09:12 UTC and orders are not being written.",
    ).model_dump(mode="json")


def f1_payload(event_id: str = "PROD-F1-01") -> dict[str, object]:
    return F1RaceEventInput(
        event_id=event_id,
        session_phase="race_critical",
        channel="driver_radio",
        lap_number=34,
        subject="DRIVER RADIO: rear tyres completely gone",
        body="Rear tyres are completely gone in Sector 2, huge oversteer. We need to box right now!",
    ).model_dump(mode="json")


def call(gateway: Gateway, method: str, path: str, body: dict | None = None, headers: dict | None = None):
    raw = json.dumps(body).encode() if body is not None else b""
    return gateway.handle(method, path, headers=headers or {}, body=raw)


def test_console_and_docs_and_openapi_are_served() -> None:
    gateway = make_gateway()
    console = call(gateway, "GET", "/")
    assert console.status == 200
    assert console.content_type.startswith("text/html")
    html = console.body.decode()
    # The console must be self-contained (no external assets) and offline-honest.
    assert "http://" not in html.replace("http://127.0.0.1", "")[:2000]
    assert "cdn" not in html.lower()
    assert "SaaS Support Triage" in html and "F1 Pit Wall" in html
    assert "is_synthetic_stub" in html

    docs = call(gateway, "GET", "/docs")
    assert docs.status == 200 and "/v1/triage" in docs.body.decode()

    spec = json.loads(call(gateway, "GET", "/openapi.json").body)
    assert spec["openapi"].startswith("3.1")
    assert {"/v1/triage", "/v1/triage/f1", "/v1/feedback", "/metrics"} <= set(spec["paths"])


def test_domain_catalogue_exposes_enums_and_presets_for_the_ui() -> None:
    gateway = make_gateway()
    catalogue = json.loads(call(gateway, "GET", "/v1/domains").body)
    assert catalogue["mode"] == "offline"
    assert catalogue["is_synthetic_stub"] is True

    domains = {d["id"]: d for d in catalogue["domains"]}
    assert set(domains) == {"support", "f1_pitwall"}

    support = domains["support"]
    tiers = next(f for f in support["input_fields"] if f["name"] == "customer_tier")
    assert tiers["kind"] == "enum"
    assert "enterprise" in tiers["options"]
    urgency = next(f for f in support["output_fields"] if f["name"] == "urgency")
    assert urgency["options"] == ["p0_critical", "p1_high", "p2_medium", "p3_low"]
    assert support["presets"], "console needs at least one preset per domain"
    # Presets carry inputs only - never pre-computed labels that could fake a model.
    assert "label" in support["presets"][0]
    assert "prediction" not in json.dumps(support["presets"])
    assert domains["f1_pitwall"]["presets"]


def test_triage_endpoint_returns_typed_prediction_and_telemetry() -> None:
    gateway = make_gateway()
    response = call(gateway, "POST", "/v1/triage", ticket_payload())
    assert response.status == 200
    body = json.loads(response.body)
    assert body["ticket_id"] == "PROD-001"
    assert body["is_synthetic_stub"] is True
    assert set(body["prediction"]) == {
        "category",
        "urgency",
        "routing_team",
        "sentiment",
        "requires_escalation",
        "affected_component",
        "summary_rationale",
    }
    assert body["latency_trace_ms"]["total_e2e_ms"] >= 0
    assert response.headers["X-Request-ID"]

    logs = json.loads(call(gateway, "GET", "/v1/logs?limit=5").body)["logs"]
    assert len(logs) == 1 and logs[0]["ticket_id"] == "PROD-001"

    summary = json.loads(call(gateway, "GET", "/v1/metrics/summary").body)
    assert summary["derived"]["total_requests"] >= 1
    assert summary["latency_ms"]["triage_total_ms"]["count"] == 1


def test_validation_errors_are_422_with_structured_details() -> None:
    gateway = make_gateway()
    bad = ticket_payload()
    bad["channel"] = "carrier_pigeon"
    response = call(gateway, "POST", "/v1/triage", bad)
    assert response.status == 422
    payload = json.loads(response.body)["error"]
    assert payload["code"] == "validation_error"
    assert payload["details"]
    assert payload["request_id"]

    empty = gateway.handle("POST", "/v1/triage", body=b"")
    assert empty.status == 400 and json.loads(empty.body)["error"]["code"] == "empty_body"

    missing = call(gateway, "GET", "/v1/does-not-exist")
    assert missing.status == 404 and json.loads(missing.body)["error"]["code"] == "not_found"


def test_batch_isolates_per_item_failures() -> None:
    gateway = make_gateway()
    bad = ticket_payload("PROD-BAD")
    bad["body"] = "too short"
    response = call(
        gateway,
        "POST",
        "/v1/triage/batch",
        {"tickets": [ticket_payload("PROD-A"), bad, ticket_payload("PROD-B")]},
    )
    assert response.status == 200
    body = json.loads(response.body)
    assert body["count"] == 3
    assert body["succeeded"] == 2
    assert body["failed"] == 1
    assert body["results"][1]["ok"] is False
    assert body["results"][1]["error"]["code"] == "validation_error"
    assert body["results"][0]["ok"] is True and body["results"][2]["ok"] is True

    too_many = call(
        gateway,
        "POST",
        "/v1/triage/batch",
        {"tickets": [ticket_payload(f"PROD-{i}") for i in range(60)]},
    )
    assert too_many.status == 413


def test_api_key_auth_protects_inference_routes() -> None:
    gateway = make_gateway(api_key="secret-token")
    assert call(gateway, "POST", "/v1/triage", ticket_payload()).status == 401
    assert (
        call(gateway, "POST", "/v1/triage", ticket_payload(), {"authorization": "Bearer nope"}).status
        == 401
    )
    ok = call(gateway, "POST", "/v1/triage", ticket_payload(), {"authorization": "Bearer secret-token"})
    assert ok.status == 200
    # Public surfaces stay reachable so the console and probes still work.
    assert call(gateway, "GET", "/").status == 200
    assert call(gateway, "GET", "/healthz").status == 200
    assert gateway.metrics.snapshot()["counters"]["auth_failures_total"] == 2


def test_rate_limiter_allows_burst_then_429() -> None:
    gateway = make_gateway(rate_limit_capacity=3, rate_limit_per_second=0.001)
    statuses = [call(gateway, "POST", "/v1/triage", ticket_payload(f"RL-{i}")).status for i in range(6)]
    assert statuses[:3] == [200, 200, 200]
    assert 429 in statuses[3:]
    blocked = call(gateway, "POST", "/v1/triage", ticket_payload("RL-X"))
    assert blocked.status == 429
    assert "rate_limited" in blocked.body.decode()
    assert gateway.metrics.snapshot()["counters"]["rate_limited_total"] >= 3


def test_token_bucket_refills_over_time() -> None:
    now = {"t": 0.0}
    limiter = TokenBucketLimiter(capacity=2, refill_per_second=1.0, clock=lambda: now["t"])
    assert limiter.allow("k")[0] is True
    assert limiter.allow("k")[0] is True
    allowed, retry_after = limiter.allow("k")
    assert allowed is False and retry_after > 0
    now["t"] = 2.1  # two tokens refilled
    assert limiter.allow("k")[0] is True
    # Buckets are per key: a different client is unaffected.
    assert limiter.allow("other")[0] is True


def test_f1_endpoint_returns_pit_call_and_is_labelled_stub() -> None:
    gateway = make_gateway()
    response = call(gateway, "POST", "/v1/triage/f1", f1_payload())
    assert response.status == 200
    body = json.loads(response.body)
    assert body["domain"] == "f1_pitwall"
    assert body["backend"] == "deterministic_oracle_stub"
    assert body["is_synthetic_stub"] is True
    assert body["prediction"]["pit_stop_required"] is True
    assert body["prediction"]["category"] == "tyre_and_pit_strategy"
    assert body["prediction"]["urgency"] == "box_this_lap_p0"
    assert len(body["prediction"]["pitwall_call_summary"]) >= 12

    events = json.loads(call(gateway, "GET", "/v1/feedback?domain=f1_pitwall").body)
    assert events["count"] == 0


def test_feedback_capture_validation_and_sft_export(tmp_path: Path) -> None:
    gateway = make_gateway()
    ticket = ticket_payload("FB-001")
    prediction = json.loads(call(gateway, "POST", "/v1/triage", ticket).body)["prediction"]

    accepted = call(
        gateway,
        "POST",
        "/v1/feedback",
        {
            "domain": "support",
            "event_id": "FB-001",
            "verdict": "accept",
            "input": ticket,
            "prediction": prediction,
        },
    )
    assert accepted.status == 201

    bad_correction = call(
        gateway,
        "POST",
        "/v1/feedback",
        {
            "domain": "support",
            "event_id": "FB-001",
            "verdict": "correct",
            "input": ticket,
            "corrected": {"category": "not_a_real_category"},
        },
    )
    assert bad_correction.status == 422
    assert json.loads(bad_correction.body)["error"]["code"] == "invalid_correction"

    corrected = dict(prediction)
    corrected["urgency"] = "p0_critical"
    fixed = call(
        gateway,
        "POST",
        "/v1/feedback",
        {
            "domain": "support",
            "event_id": "FB-001",
            "verdict": "correct",
            "note": "should be P0 for an enterprise outage",
            "input": ticket,
            "corrected": corrected,
        },
    )
    assert fixed.status == 201 and json.loads(fixed.body)["verdict"] == "correct"

    listed = json.loads(call(gateway, "GET", "/v1/feedback?limit=10").body)
    assert listed["count"] == 2
    assert listed["accept_rate"] == 0.5

    # f1 feedback row (with input) so both domain exporters are exercised
    event = f1_payload("FB-F1-01")
    f1_pred = json.loads(call(gateway, "POST", "/v1/triage/f1", event).body)["prediction"]
    call(
        gateway,
        "POST",
        "/v1/feedback",
        {"domain": "f1_pitwall", "event_id": "FB-F1-01", "verdict": "accept", "input": event, "prediction": f1_pred},
    )

    out = tmp_path / "human_feedback.jsonl"
    report = export_feedback_to_sft(gateway.db, out_path=out)
    assert report["exported"] == 3
    assert report["invalid_rows"] == 0
    rows = [json.loads(line) for line in out.read_text().splitlines() if line.strip()]
    assert len(rows) == 3
    for row in rows:
        assert row["synthetic"] is False
        assert row["data_origin"] == "human_feedback"
        assert row["messages"][-1]["role"] == "assistant"
        json.loads(row["messages"][-1]["content"])  # assistant target must be valid JSON

    support_only = export_feedback_to_sft(gateway.db, out_path=tmp_path / "s.jsonl", domain="support")
    assert support_only["exported"] == 2


def test_health_readiness_metrics_and_request_ids() -> None:
    gateway = make_gateway()
    health = json.loads(call(gateway, "GET", "/healthz").body)
    assert health["status"] == "ok"
    assert health["mode"] == "offline"
    assert health["support"]["student_model"]
    assert health["f1_pitwall"]["backend"] == "stub"

    ready = call(gateway, "GET", "/readyz")
    assert ready.status == 200 and json.loads(ready.body)["ready"] is True

    call(gateway, "POST", "/v1/triage", ticket_payload("METRIC-1"))
    prometheus = call(gateway, "GET", "/metrics").body.decode()
    assert "distill_serve_http_requests_total" in prometheus
    assert "distill_serve_triage_total_ms" in prometheus
    assert 'distill_serve_triage_total_ms{quantile="0.95"}' in prometheus

    first = call(gateway, "GET", "/healthz")
    second = call(gateway, "GET", "/healthz")
    assert first.headers["X-Request-ID"] != second.headers["X-Request-ID"]
    pinned = call(gateway, "GET", "/healthz", headers={"x-request-id": "trace-abc"})
    assert pinned.headers["X-Request-ID"] == "trace-abc"


def test_live_loopback_server_serves_console_and_api() -> None:
    gateway = make_gateway()
    server = create_http_server(host="127.0.0.1", port=0, gateway=gateway)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        base = f"http://127.0.0.1:{port}"
        with httpx.Client(timeout=5.0) as client:
            page = client.get(f"{base}/")
            assert page.status_code == 200 and "Distill &amp; Serve" in page.text

            triage = client.post(f"{base}/v1/triage", json=ticket_payload("HTTP-PROD-1"))
            assert triage.status_code == 200
            assert triage.headers["X-Request-ID"]

            f1 = client.post(f"{base}/v1/triage/f1", json=f1_payload("HTTP-F1-1"))
            assert f1.status_code == 200
            assert f1.json()["prediction"]["pit_stop_required"] is True

            feedback = client.post(
                f"{base}/v1/feedback",
                json={"domain": "support", "event_id": "HTTP-PROD-1", "verdict": "accept"},
            )
            assert feedback.status_code == 201
    finally:
        server.shutdown()
        server.server_close()
