"""Prompt templates and ChatML formatters for Teacher, Base, and Distilled Student models."""

from __future__ import annotations

import json
from typing import Any

from distill_serve.schemas import LabeledTicketExample, TicketInput, TriagePrediction

TEACHER_SYSTEM_PROMPT = """You are a Principal Cloud Support Triage Architect.
Analyze the incoming B2B SaaS / Cloud Infrastructure support ticket and emit ONLY a valid JSON object matching the exact schema below. Do not wrap the response in markdown fences.

Allowed enum values:
- category: ["billing_and_invoicing", "auth_and_sso", "api_and_rate_limits", "data_pipeline_outage", "security_and_compliance", "feature_request", "sdk_and_integration", "account_management"]
- urgency: ["p0_critical", "p1_high", "p2_medium", "p3_low"]
- routing_team: ["sre_oncall", "iam_security", "platform_api", "data_eng", "billing_ops", "product_triage", "customer_success", "solutions_eng"]
- sentiment: ["critical_frustrated", "negative", "neutral", "positive"]
- requires_escalation: boolean (true/false)
- affected_component: ["auth_service", "ingestion_api", "webhook_dispatcher", "billing_engine", "terraform_provider", "dashboard_ui", "audit_logs", "none"]
- summary_rationale: concise 1-sentence technical triage rationale (12-240 characters)

Triage Rules:
1. Production outages (`data_pipeline_outage` with complete data loss/5xx or `security_and_compliance` active breach/token leak) are `p0_critical` and require `requires_escalation: true`.
2. Enterprise or Business customers blocked on `auth_and_sso` or hitting severe `api_and_rate_limits` in production are at least `p1_high`.
3. `feature_request` tickets are `p3_low` (or `p2_medium` for enterprise roadmap requests) and route to `product_triage` with `requires_escalation: false`.
"""

STUDENT_COMPACT_SYSTEM_PROMPT = (
    "Triage the support ticket into strict JSON with keys: "
    "category, urgency, routing_team, sentiment, requires_escalation, "
    "affected_component, summary_rationale."
)

FEW_SHOT_DEMONSTRATIONS = [
    {
        "ticket": {
            "ticket_id": "DEMO-01",
            "customer_tier": "enterprise",
            "channel": "pager_webhook",
            "subject": "PROD DOWN: Kafka ingestion API returning HTTP 503 across us-east-1",
            "body": "All event ingestion pipelines in us-east-1 started failing with 503 Service Unavailable at 04:12 UTC. Zero events landing in warehouse. Immediate SRE intervention needed.",
        },
        "output": {
            "category": "data_pipeline_outage",
            "urgency": "p0_critical",
            "routing_team": "sre_oncall",
            "sentiment": "critical_frustrated",
            "requires_escalation": True,
            "affected_component": "ingestion_api",
            "summary_rationale": "Production ingestion API 503 outage in us-east-1 blocking enterprise event flow; page SRE on-call immediately.",
        },
    },
    {
        "ticket": {
            "ticket_id": "DEMO-02",
            "customer_tier": "business",
            "channel": "email",
            "subject": "Duplicate charge on October invoice INV-2026-8841",
            "body": "Our finance team noticed our corporate card was billed twice ($4,200 x 2) for invoice INV-2026-8841. Please refund the duplicate charge and send a revised receipt.",
        },
        "output": {
            "category": "billing_and_invoicing",
            "urgency": "p2_medium",
            "routing_team": "billing_ops",
            "sentiment": "negative",
            "requires_escalation": False,
            "affected_component": "billing_engine",
            "summary_rationale": "Duplicate credit card charge on business invoice INV-2026-8841 requiring refund verification by Billing Ops.",
        },
    },
    {
        "ticket": {
            "ticket_id": "DEMO-03",
            "customer_tier": "pro",
            "channel": "web_form",
            "subject": "Feature request: dark mode export for dashboard PDF reports",
            "body": "We love the new analytics dashboard! Could you add an option to export scheduled PDF reports using the dark theme palette?",
        },
        "output": {
            "category": "feature_request",
            "urgency": "p3_low",
            "routing_team": "product_triage",
            "sentiment": "positive",
            "requires_escalation": False,
            "affected_component": "dashboard_ui",
            "summary_rationale": "Constructive feature request for dark-mode PDF report exports on Dashboard UI; route to Product Triage.",
        },
    },
]


def format_user_ticket_payload(ticket: TicketInput) -> str:
    """Format a TicketInput into a structured user message."""
    return (
        f"ticket_id: {ticket.ticket_id}\n"
        f"customer_tier: {ticket.customer_tier.value}\n"
        f"channel: {ticket.channel.value}\n"
        f"subject: {ticket.subject}\n"
        f"body: {ticket.body}"
    )


def build_prompt_messages(
    ticket: TicketInput,
    mode: str = "distilled",
) -> list[dict[str, str]]:
    """Construct chat messages for teacher, zero-shot base, few-shot base, or distilled student."""
    user_content = format_user_ticket_payload(ticket)

    if mode == "teacher":
        return [
            {"role": "system", "content": TEACHER_SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
        ]
    if mode == "zeroshot":
        return [
            {"role": "system", "content": TEACHER_SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
        ]
    if mode == "fewshot":
        messages: list[dict[str, str]] = [
            {"role": "system", "content": TEACHER_SYSTEM_PROMPT},
        ]
        for demo in FEW_SHOT_DEMONSTRATIONS:
            t_dict = demo["ticket"]
            demo_user = (
                f"ticket_id: {t_dict['ticket_id']}\n"
                f"customer_tier: {t_dict['customer_tier']}\n"
                f"channel: {t_dict['channel']}\n"
                f"subject: {t_dict['subject']}\n"
                f"body: {t_dict['body']}"
            )
            messages.append({"role": "user", "content": demo_user})
            messages.append(
                {"role": "assistant", "content": json.dumps(demo["output"], sort_keys=True)}
            )
        messages.append({"role": "user", "content": user_content})
        return messages

    # Default: "distilled" compact prompt used during LoRA training and vLLM student serving
    return [
        {"role": "system", "content": STUDENT_COMPACT_SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]


def to_chatml_sft_record(example: LabeledTicketExample) -> dict[str, Any]:
    """Convert a LabeledTicketExample into a HuggingFace TRL SFTTrainer ChatML record."""
    assistant_json = json.dumps(example.label.model_dump(mode="json"), sort_keys=True)
    return {
        "ticket_id": example.ticket.ticket_id,
        "synthetic": example.synthetic,
        "data_origin": example.data_origin,
        "messages": [
            {"role": "system", "content": STUDENT_COMPACT_SYSTEM_PROMPT},
            {"role": "user", "content": format_user_ticket_payload(example.ticket)},
            {"role": "assistant", "content": assistant_json},
        ],
    }


def get_guided_json_schema() -> dict[str, Any]:
    """Return the JSON Schema used by vLLM's guided_json decoding backend."""
    return TriagePrediction.model_json_schema()
