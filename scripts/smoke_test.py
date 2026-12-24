#!/usr/bin/env python3
"""Boot the real gateway on a loopback port and smoke-test every product surface.

Used by ``make smoke`` and by CI. Exits non-zero if any surface fails, so a broken console or a
regressed API contract blocks the merge rather than reaching a demo.

    python3 scripts/smoke_test.py
"""

from __future__ import annotations

import json
import sys
import threading
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from distill_serve.serving.gateway import Gateway, GatewayConfig  # noqa: E402
from distill_serve.serving.http_app import create_http_server  # noqa: E402
from distill_serve.storage.db import InMemoryDatabaseStub  # noqa: E402

CHECKS: list[tuple[str, bool, str]] = []


def get(base: str, path: str) -> tuple[int, str]:
    try:
        with urllib.request.urlopen(f"{base}{path}", timeout=10) as response:
            return response.status, response.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read().decode("utf-8", "replace")


def post(base: str, path: str, payload: dict) -> tuple[int, str]:
    request = urllib.request.Request(
        f"{base}{path}",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=10) as response:
            return response.status, response.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read().decode("utf-8", "replace")


def check(name: str, condition: bool, detail: str = "") -> None:
    CHECKS.append((name, bool(condition), detail))


def main() -> int:
    db = InMemoryDatabaseStub()
    gateway = Gateway(config=GatewayConfig(log_requests=False), db=db)
    server = create_http_server(host="127.0.0.1", port=0, gateway=gateway)
    port = server.server_address[1]
    base = f"http://127.0.0.1:{port}"
    threading.Thread(target=server.serve_forever, daemon=True).start()

    ticket = {
        "ticket_id": "SMOKE-001",
        "customer_tier": "enterprise",
        "channel": "pager_webhook",
        "subject": "Ingestion API returning 503 across all regions",
        "body": "Every call to /v2/ingest returns 503 since 09:12 UTC and orders are not being written.",
    }
    event = {
        "event_id": "SMOKE-F1-01",
        "session_phase": "race_critical",
        "channel": "driver_radio",
        "lap_number": 34,
        "subject": "DRIVER RADIO: rear tyres completely gone",
        "body": "Rear tyres are completely gone in Sector 2, huge oversteer. We need to box right now!",
    }

    try:
        status, html = get(base, "/")
        check("console served", status == 200 and "Distill &amp; Serve" in html)
        check("console is self-contained", "cdn" not in html.lower() and "src=\"http" not in html)

        status, docs = get(base, "/docs")
        check("api docs served", status == 200 and "/v1/triage" in docs)

        status, spec_raw = get(base, "/openapi.json")
        check("openapi contract", status == 200 and "/v1/triage/f1" in json.loads(spec_raw)["paths"])

        status, health_raw = get(base, "/healthz")
        health = json.loads(health_raw)
        check("healthz", status == 200 and health["status"] == "ok")
        check("mode is labelled", health["is_synthetic_stub"] is True)

        status, _ = get(base, "/readyz")
        check("readyz", status == 200)

        status, prom = get(base, "/metrics")
        check("prometheus metrics", status == 200 and "distill_serve_http_requests_total" in prom)

        status, domains_raw = get(base, "/v1/domains")
        domains = json.loads(domains_raw)
        check("domain catalogue", status == 200 and len(domains["domains"]) == 2)

        status, triage_raw = post(base, "/v1/triage", ticket)
        triage = json.loads(triage_raw)
        check("support triage", status == 200 and triage["prediction"] is not None)
        check("support triage telemetry", triage["latency_trace_ms"]["total_e2e_ms"] >= 0)

        status, f1_raw = post(base, "/v1/triage/f1", event)
        f1 = json.loads(f1_raw)
        check("f1 triage", status == 200 and f1["prediction"]["pit_stop_required"] is True)

        status, batch_raw = post(
            base, "/v1/triage/batch", {"tickets": [ticket, dict(ticket, ticket_id="SMOKE-002")]}
        )
        check("batch triage", status == 200 and json.loads(batch_raw)["succeeded"] == 2)

        status, fb_raw = post(
            base,
            "/v1/feedback",
            {
                "domain": "support",
                "event_id": "SMOKE-001",
                "verdict": "accept",
                "input": ticket,
                "prediction": triage["prediction"],
            },
        )
        check("feedback capture", status == 201)

        status, fb_list = get(base, "/v1/feedback?limit=5")
        check("feedback listing", status == 200 and json.loads(fb_list)["count"] == 1)

        status, logs = get(base, "/v1/logs?limit=5")
        check("telemetry logs", status == 200 and len(json.loads(logs)["logs"]) >= 3)

        status, bad = post(base, "/v1/triage", {"ticket_id": "x"})
        check("validation error path", status == 422 and json.loads(bad)["error"]["code"] == "validation_error")

        status, _ = get(base, "/no-such-route")
        check("404 path", status == 404)
    finally:
        server.shutdown()
        server.server_close()

    print("Distill & Serve — product smoke test\n")
    failures = 0
    for name, ok, detail in CHECKS:
        mark = "PASS" if ok else "FAIL"
        if not ok:
            failures += 1
        print(f"  [{mark}] {name}{(' — ' + detail) if detail else ''}")
    print(f"\n{len(CHECKS) - failures}/{len(CHECKS)} surfaces healthy")
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
