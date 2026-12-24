"""Curated console presets for both domain packs (support triage and F1 pit wall).

Presets are just *inputs* the demo can pre-fill — never pre-computed labels — so a reviewer
clicking a preset still exercises the real serving path end to end.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

SUPPORT_PRESETS: list[dict[str, Any]] = [
    {
        "label": "P0 API outage — Enterprise",
        "input": {
            "ticket_id": "TCK-9001",
            "customer_tier": "enterprise",
            "channel": "email",
            "subject": "Production API returning 503s across all regions",
            "body": (
                "Since 09:12 UTC every call to /v2/ingest returns 503 Service Unavailable. "
                "We are an enterprise customer on the committed-spend plan and this is "
                "blocking our entire order pipeline. ~40k failed requests so far."
            ),
        },
    },
    {
        "label": "Billing overage dispute",
        "input": {
            "ticket_id": "TCK-9002",
            "customer_tier": "pro",
            "channel": "slack_connect",
            "subject": "Invoice shows 3x expected egress charges",
            "body": (
                "Our October invoice lists 14.2 TB egress but our dashboards show 4.8 TB. "
                "No new exporters were deployed. Requesting a billing review before renewal."
            ),
        },
    },
    {
        "label": "Self-serve config question",
        "input": {
            "ticket_id": "TCK-9003",
            "customer_tier": "free",
            "channel": "web_form",
            "subject": "How do I rotate an API key without downtime?",
            "body": (
                "Docs mention dual-key overlap but I cannot find the setting in the console. "
                "On the free tier — is rotation available here or do I need to upgrade?"
            ),
        },
    },
]


def _fallback_support_presets() -> list[dict[str, Any]]:
    """Return curated presets when the gold dataset file is unavailable."""
    return SUPPORT_PRESETS


def load_support_presets(gold_path: str | Path = "data/gold/support_tickets_gold.jsonl") -> list[dict[str, Any]]:
    """Load up to four support presets from the gold set, falling back to curated ones."""
    path = Path(gold_path)
    if not path.exists():
        return _fallback_support_presets()
    presets: list[dict[str, Any]] = []
    try:
        with path.open("r", encoding="utf-8") as fh:
            for line in fh:
                if len(presets) >= 4:
                    break
                line = line.strip()
                if not line:
                    continue
                record = json.loads(line)
                ticket = record.get("ticket") or {}
                if not ticket:
                    continue
                presets.append(
                    {
                        "label": f"{ticket.get('customer_tier', 'unknown')} · {str(ticket.get('subject', ''))[:52]}",
                        "input": {
                            "ticket_id": ticket.get("ticket_id", "TCK-GOLD"),
                            "customer_tier": ticket.get("customer_tier", "free"),
                            "channel": ticket.get("channel", "email"),
                            "subject": ticket.get("subject", ""),
                            "body": ticket.get("body", ""),
                        },
                    }
                )
    except (json.JSONDecodeError, OSError):
        return _fallback_support_presets()
    return presets or _fallback_support_presets()


def load_f1_presets(limit: int = 5) -> list[dict[str, Any]]:
    """Build pit-wall presets from the curated F1 gold scenarios (inputs only)."""
    from distill_serve.f1_motorsport import F1_GOLD_SCENARIOS

    presets: list[dict[str, Any]] = []
    for ev_id, phase, chan, lap, subject, body in F1_GOLD_SCENARIOS[:limit]:
        presets.append(
            {
                "label": f"Lap {lap} · {subject[:46]}",
                "input": {
                    "event_id": ev_id,
                    "session_phase": phase.value,
                    "channel": chan.value,
                    "lap_number": lap,
                    "subject": subject,
                    "body": body,
                },
            }
        )
    return presets
