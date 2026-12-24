"""Unit and integration tests for DatabaseProtocol, TriageInferenceService, and HTTP Gateway."""

from __future__ import annotations

import threading
from pathlib import Path

import httpx

from distill_serve.models.clients import get_model_client
from distill_serve.schemas import CustomerTier, IntakeChannel, TicketInput
from distill_serve.serving.http_app import create_http_server
from distill_serve.serving.service import TriageInferenceService
from distill_serve.storage.db import InMemoryDatabaseStub, SQLiteDatabase


def make_test_ticket(ticket_id: str = "TKT-9001") -> TicketInput:
    return TicketInput(
        ticket_id=ticket_id,
        customer_tier=CustomerTier.ENTERPRISE,
        channel=IntakeChannel.SLACK_CONNECT,
        subject="Okta SAML SSO login failing after certificate update",
        body="All 250 engineers are blocked from signing into the dashboard via Okta SAML SSO login.",
        synthetic=True,
    )


def test_sqlite_and_inmemory_database_implementations(tmp_path: Path) -> None:
    for db in [InMemoryDatabaseStub(), SQLiteDatabase(tmp_path / "test_telemetry.db")]:
        assert db.health_check() is True
        svc = TriageInferenceService(
            student_client=get_model_client("student-lora-filtered-stub"),
            fallback_teacher_client=get_model_client("teacher-frontier-stub"),
            db=db,
        )
        out = svc.triage_ticket(make_test_ticket())
        assert out["fallback_used"] is False
        assert out["prediction"]["category"] == "auth_and_sso"
        logs = db.get_prediction_logs(limit=10)
        assert len(logs) == 1
        assert logs[0]["ticket_id"] == "TKT-9001"


def test_triage_service_triggers_teacher_fallback_on_malformed_student() -> None:
    db = InMemoryDatabaseStub()
    svc = TriageInferenceService(
        student_client=get_model_client("student-regressed-stub"),
        fallback_teacher_client=get_model_client("teacher-frontier-stub"),
        db=db,
    )
    # Run across tickets until one hits the broken-JSON bucket of student-regressed-stub
    fallback_seen = False
    for i in range(1, 20):
        res = svc.triage_ticket(make_test_ticket(f"FALLBACK-TEST-{i:03d}"))
        assert res["prediction"] is not None
        if res["fallback_used"]:
            fallback_seen = True
            assert res["model_used"] == "teacher-frontier-stub"
            break
    assert fallback_seen is True
    assert svc.fallback_triggered_count >= 1


def test_http_gateway_server_endpoints() -> None:
    svc = TriageInferenceService(
        student_client=get_model_client("student-lora-awq-int4-stub"),
        fallback_teacher_client=get_model_client("teacher-frontier-stub"),
        db=InMemoryDatabaseStub(),
    )
    server = create_http_server(host="127.0.0.1", port=0, service=svc)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
        base_url = f"http://127.0.0.1:{port}"
        with httpx.Client(timeout=5.0) as client:
            health = client.get(f"{base_url}/healthz")
            assert health.status_code == 200
            assert health.json()["status"] == "ok"

            schema_resp = client.get(f"{base_url}/v1/schema")
            assert schema_resp.status_code == 200
            assert "properties" in schema_resp.json()

            ticket = make_test_ticket("HTTP-101")
            triage_resp = client.post(
                f"{base_url}/v1/triage",
                json=ticket.model_dump(mode="json"),
            )
            assert triage_resp.status_code == 200
            body = triage_resp.json()
            assert body["ticket_id"] == "HTTP-101"
            assert body["prediction"]["category"] == "auth_and_sso"
            assert "total_e2e_ms" in body["latency_trace_ms"]

            logs_resp = client.get(f"{base_url}/v1/logs")
            assert logs_resp.status_code == 200
            assert len(logs_resp.json()["logs"]) == 1
    finally:
        server.shutdown()
        server.server_close()
