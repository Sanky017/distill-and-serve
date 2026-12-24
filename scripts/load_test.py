#!/usr/bin/env python3
"""Concurrent load test for the Distill & Serve gateway (stdlib only, no dependencies).

Usage
-----
    python3 scripts/load_test.py --url http://127.0.0.1:8080 --requests 300 --concurrency 16

Honesty note
------------
This script measures *wall-clock latency of the running deployment*, whatever that deployment
is. When the gateway is running with the offline deterministic stub (the default, and the only
mode available without a GPU), the numbers describe **gateway overhead + stub compute on CPU** —
they are not model latency. The report records ``backend_is_synthetic_stub`` so the label travels
with the numbers. Run it against a vLLM-backed deployment for real serving latency.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

TICKETS: list[dict[str, Any]] = [
    {
        "ticket_id": "LOAD-0001",
        "customer_tier": "enterprise",
        "channel": "pager_webhook",
        "subject": "Ingestion API returning 503 across all regions",
        "body": "Every call to /v2/ingest returns 503 since 09:12 UTC. Roughly 40k failed requests, order pipeline blocked.",
    },
    {
        "ticket_id": "LOAD-0002",
        "customer_tier": "pro",
        "channel": "email",
        "subject": "Invoice shows 3x expected egress charges",
        "body": "October invoice lists 14.2 TB egress but our dashboards show 4.8 TB. Requesting a billing review.",
    },
    {
        "ticket_id": "LOAD-0003",
        "customer_tier": "business",
        "channel": "slack_connect",
        "subject": "Okta SAML login failing after certificate rotation",
        "body": "All 250 engineers are locked out of the dashboard after the IdP certificate rotation this morning.",
    },
    {
        "ticket_id": "LOAD-0004",
        "customer_tier": "free",
        "channel": "web_form",
        "subject": "How do I rotate an API key without downtime?",
        "body": "Docs mention dual-key overlap but I cannot find the setting in the console on the free tier.",
    },
]

F1_EVENTS: list[dict[str, Any]] = [
    {
        "event_id": "LOAD-F1-01",
        "session_phase": "race_critical",
        "channel": "driver_radio",
        "lap_number": 34,
        "subject": "DRIVER RADIO: rear tyres completely gone",
        "body": "Rear tyres are completely gone in Sector 2, huge oversteer. We need to box right now or we lose three seconds a lap!",
    },
    {
        "event_id": "LOAD-F1-02",
        "session_phase": "race_critical",
        "channel": "fia_race_control",
        "lap_number": 51,
        "subject": "SAFETY CAR DEPLOYED with rain cell inbound",
        "body": "FIA Race Control: safety car deployed. Meteo radar shows Intensity-3 rain arriving at Turn 14 in 90 seconds.",
    },
]


def pct(values: list[float], p: float) -> float:
    """Nearest-rank percentile over a list of latencies (milliseconds)."""
    if not values:
        return 0.0
    ordered = sorted(values)
    rank = max(0, min(len(ordered) - 1, int(round((p / 100.0) * (len(ordered) - 1)))))
    return round(ordered[rank], 3)


def post(url: str, payload: dict[str, Any], api_key: str | None) -> tuple[float, int, dict[str, Any] | None]:
    """POST one JSON payload, returning (latency_ms, status, parsed_body)."""
    data = json.dumps(payload).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    request = urllib.request.Request(url, data=data, headers=headers, method="POST")
    started = time.perf_counter()
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            body = response.read()
            status = response.status
    except urllib.error.HTTPError as exc:  # noqa: PERF203 - per-request isolation
        body = exc.read()
        status = exc.code
    except Exception:  # noqa: BLE001 - network errors are data here
        return ((time.perf_counter() - started) * 1000.0, 0, None)
    latency_ms = (time.perf_counter() - started) * 1000.0
    try:
        parsed = json.loads(body) if body else None
    except json.JSONDecodeError:
        parsed = None
    return (latency_ms, status, parsed)


def main() -> int:
    parser = argparse.ArgumentParser(description="Load test the Distill & Serve gateway")
    parser.add_argument("--url", default="http://127.0.0.1:8080", help="Gateway base URL")
    parser.add_argument("--requests", type=int, default=200, help="Total requests per endpoint mix")
    parser.add_argument("--concurrency", type=int, default=16, help="Worker threads")
    parser.add_argument("--api-key", default=None, help="Bearer token if auth is enabled")
    parser.add_argument(
        "--out", default="data/artifacts/load_test_report.json", help="Report output path"
    )
    args = parser.parse_args()

    base = args.url.rstrip("/")
    try:
        with urllib.request.urlopen(f"{base}/healthz", timeout=5) as health:
            health_body = json.loads(health.read())
    except Exception as exc:  # noqa: BLE001
        print(f"Cannot reach gateway at {base}: {exc}", file=sys.stderr)
        return 2

    is_stub = bool(health_body.get("is_synthetic_stub", True))
    print(f"Target     : {base}")
    print(f"Mode       : {health_body.get('mode')} (is_synthetic_stub={is_stub})")
    print(f"Load       : {args.requests} requests @ concurrency {args.concurrency}")
    if is_stub:
        print(
            "NOTE       : offline stub backend -> these numbers measure gateway overhead + "
            "stub compute, NOT model latency.\n"
        )
    else:
        print("")

    latencies: list[float] = []
    statuses: dict[int, int] = {}
    lock = threading.Lock()

    def one(i: int) -> None:
        if i % 5 == 0:
            url, payload = f"{base}/v1/triage/f1", F1_EVENTS[i % len(F1_EVENTS)]
        else:
            url, payload = f"{base}/v1/triage", TICKETS[i % len(TICKETS)]
        latency, status, _ = post(url, payload, args.api_key)
        with lock:
            latencies.append(latency)
            statuses[status] = statuses.get(status, 0) + 1

    started = time.perf_counter()
    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        list(pool.map(one, range(args.requests)))
    wall_s = time.perf_counter() - started

    ok = statuses.get(200, 0)
    throttled = statuses.get(429, 0)
    server_errors = sum(v for k, v in statuses.items() if k == 0 or k >= 500)
    served = [v for v in latencies]
    report = {
        "execution_mode": "LOCAL_SANDBOX_STUB" if is_stub else "LIVE_MEASURED",
        "backend_is_synthetic_stub": is_stub,
        "note": (
            "Latency of the locally running gateway. With the deterministic stub backend this "
            "measures gateway overhead + stub compute on CPU, not model inference."
            if is_stub
            else "Measured against a live model backend."
        ),
        "target": base,
        "requests": args.requests,
        "concurrency": args.concurrency,
        "duration_s": round(wall_s, 3),
        "throughput_rps": round(args.requests / wall_s, 2) if wall_s > 0 else 0.0,
        "success": ok,
        "success_rate": round(ok / args.requests, 4) if args.requests else 0.0,
        "throttled_429": throttled,
        "server_or_network_errors": server_errors,
        "status_codes": {str(k): v for k, v in sorted(statuses.items())},
        "latency_ms": {
            "mean": round(statistics.fmean(latencies), 3) if latencies else 0.0,
            "p50": pct(latencies, 50),
            "p90": pct(latencies, 90),
            "p95": pct(latencies, 95),
            "p99": pct(latencies, 99),
            "max": round(max(latencies), 3) if latencies else 0.0,
        },
    }

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    print(f"duration   : {report['duration_s']} s")
    print(f"throughput : {report['throughput_rps']} req/s")
    print(f"success    : {ok}/{args.requests} ({report['success_rate'] * 100:.1f}%)")
    if throttled:
        print(
            f"throttled  : {throttled} x HTTP 429 from the gateway's own token bucket — raise "
            f"GATEWAY_RATE_LIMIT_PER_SECOND to measure raw throughput"
        )
    print(f"statuses   : {report['status_codes']}")
    print(f"latency ms : p50={report['latency_ms']['p50']} p95={report['latency_ms']['p95']} "
          f"p99={report['latency_ms']['p99']} max={report['latency_ms']['max']}")
    print(f"report     : {out}")
    # A load test fails on server/network errors, not on the gateway correctly shedding load.
    return 0 if server_errors == 0 and ok > 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
