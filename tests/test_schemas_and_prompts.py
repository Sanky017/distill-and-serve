"""Unit tests for Pydantic schemas, prompt builders, and ChatML SFT conversion."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from distill_serve.models.stubs import deterministic_oracle_triage
from distill_serve.prompts import (
    build_prompt_messages,
    get_guided_json_schema,
    to_chatml_sft_record,
)
from distill_serve.schemas import (
    AffectedComponent,
    CustomerSentiment,
    CustomerTier,
    IntakeChannel,
    LabeledTicketExample,
    RoutingTeam,
    TicketCategory,
    TicketInput,
    TriagePrediction,
    UrgencyLevel,
)


def make_sample_ticket() -> TicketInput:
    return TicketInput(
        ticket_id="TEST-0001",
        customer_tier=CustomerTier.ENTERPRISE,
        channel=IntakeChannel.PAGER_WEBHOOK,
        subject="PROD DOWN: Kafka ingestion API returning 503 Service Unavailable",
        body="All us-east-1 event streams are failing with HTTP 503 and zero events landing in warehouse.",
        synthetic=True,
    )


def test_triage_prediction_strict_schema_forbids_extra_keys() -> None:
    valid_payload = {
        "category": "data_pipeline_outage",
        "urgency": "p0_critical",
        "routing_team": "sre_oncall",
        "sentiment": "critical_frustrated",
        "requires_escalation": True,
        "affected_component": "ingestion_api",
        "summary_rationale": "Critical production ingestion outage requiring immediate SRE paging.",
    }
    pred = TriagePrediction.model_validate(valid_payload)
    assert pred.category == TicketCategory.DATA_PIPELINE_OUTAGE
    assert pred.urgency == UrgencyLevel.P0_CRITICAL
    assert pred.routing_team == RoutingTeam.SRE_ONCALL
    assert pred.sentiment == CustomerSentiment.CRITICAL_FRUSTRATED
    assert pred.requires_escalation is True
    assert pred.affected_component == AffectedComponent.INGESTION_API

    # Extra hallucinated keys must be rejected
    with pytest.raises(ValidationError):
        TriagePrediction.model_validate({**valid_payload, "hallucinated_key": 123})


def test_prompt_builders_and_token_reduction() -> None:
    ticket = make_sample_ticket()
    teacher_msgs = build_prompt_messages(ticket, mode="teacher")
    fewshot_msgs = build_prompt_messages(ticket, mode="fewshot")
    distilled_msgs = build_prompt_messages(ticket, mode="distilled")

    assert len(teacher_msgs) == 2
    assert len(fewshot_msgs) == 8  # system + 3 user/assistant pairs + user
    assert len(distilled_msgs) == 2

    # Distilled student prompt must be substantially more compact than teacher or few-shot
    distilled_chars = sum(len(m["content"]) for m in distilled_msgs)
    teacher_chars = sum(len(m["content"]) for m in teacher_msgs)
    fewshot_chars = sum(len(m["content"]) for m in fewshot_msgs)
    assert distilled_chars < teacher_chars
    assert teacher_chars < fewshot_chars


def test_chatml_sft_record_and_guided_json_schema() -> None:
    ticket = make_sample_ticket()
    label = deterministic_oracle_triage(ticket)
    ex = LabeledTicketExample(ticket=ticket, label=label, synthetic=True)
    record = to_chatml_sft_record(ex)

    assert record["ticket_id"] == "TEST-0001"
    assert record["synthetic"] is True
    assert len(record["messages"]) == 3
    assert record["messages"][2]["role"] == "assistant"

    # Assistant message must parse cleanly back into TriagePrediction
    roundtrip = TriagePrediction.model_validate_json(record["messages"][2]["content"])
    assert roundtrip == label

    schema = get_guided_json_schema()
    assert schema["type"] == "object"
    assert "category" in schema["properties"]
    assert schema.get("additionalProperties") is False
