"""Exact-match, JSON validity, schema compliance, and multi-head F1 calculation."""

from __future__ import annotations

import json
from collections.abc import Sequence

from pydantic import ValidationError
from sklearn.metrics import f1_score

from distill_serve.schemas import (
    AffectedComponent,
    CustomerSentiment,
    RoutingTeam,
    TicketCategory,
    TriagePrediction,
    UrgencyLevel,
)


def parse_and_validate_triage_json(
    raw_text: str,
) -> tuple[bool, bool, TriagePrediction | None]:
    """Parse raw LLM output and validate against TriagePrediction schema.

    Returns:
        (is_valid_json, is_schema_compliant, parsed_prediction_or_none)
    """
    stripped = raw_text.strip()
    if not stripped.startswith("{"):
        return False, False, None

    try:
        parsed_obj = json.loads(stripped)
    except json.JSONDecodeError:
        return False, False, None

    if not isinstance(parsed_obj, dict):
        return False, False, None

    try:
        prediction = TriagePrediction.model_validate(parsed_obj)
        return True, True, prediction
    except ValidationError:
        return True, False, None


def is_exact_structured_match(pred: TriagePrediction | None, gold: TriagePrediction) -> bool:
    """Return True if all 6 structured classification heads match gold simultaneously."""
    if pred is None:
        return False
    return (
        pred.category == gold.category
        and pred.urgency == gold.urgency
        and pred.routing_team == gold.routing_team
        and pred.sentiment == gold.sentiment
        and pred.requires_escalation == gold.requires_escalation
        and pred.affected_component == gold.affected_component
    )


def compute_macro_f1_for_field(
    y_true: Sequence[str],
    y_pred: Sequence[str],
    valid_labels: Sequence[str],
) -> float:
    """Compute macro-F1 across `valid_labels` (penalizing `__INVALID__` predictions)."""
    if not y_true:
        return 0.0
    score = f1_score(
        y_true,
        y_pred,
        labels=list(valid_labels),
        average="macro",
        zero_division=0,
    )
    return round(float(score), 4)


def compute_all_head_f1_scores(
    gold_labels: Sequence[TriagePrediction],
    predictions: Sequence[TriagePrediction | None],
) -> dict[str, float]:
    """Compute macro-F1 for each classification head and the overall mean macro-F1."""
    cat_true = [g.category.value for g in gold_labels]
    cat_pred = [p.category.value if p else "__INVALID__" for p in predictions]

    urg_true = [g.urgency.value for g in gold_labels]
    urg_pred = [p.urgency.value if p else "__INVALID__" for p in predictions]

    team_true = [g.routing_team.value for g in gold_labels]
    team_pred = [p.routing_team.value if p else "__INVALID__" for p in predictions]

    sent_true = [g.sentiment.value for g in gold_labels]
    sent_pred = [p.sentiment.value if p else "__INVALID__" for p in predictions]

    esc_true = [str(g.requires_escalation) for g in gold_labels]
    esc_pred = [str(p.requires_escalation) if p else "__INVALID__" for p in predictions]

    comp_true = [g.affected_component.value for g in gold_labels]
    comp_pred = [p.affected_component.value if p else "__INVALID__" for p in predictions]

    category_f1 = compute_macro_f1_for_field(
        cat_true, cat_pred, [c.value for c in TicketCategory]
    )
    urgency_f1 = compute_macro_f1_for_field(
        urg_true, urg_pred, [u.value for u in UrgencyLevel]
    )
    routing_f1 = compute_macro_f1_for_field(
        team_true, team_pred, [r.value for r in RoutingTeam]
    )
    sentiment_f1 = compute_macro_f1_for_field(
        sent_true, sent_pred, [s.value for s in CustomerSentiment]
    )
    escalation_f1 = compute_macro_f1_for_field(esc_true, esc_pred, ["True", "False"])
    component_f1 = compute_macro_f1_for_field(
        comp_true,
        comp_pred,
        sorted({g.affected_component.value for g in gold_labels}),
    )

    overall_f1 = round(
        (
            category_f1
            + urgency_f1
            + routing_f1
            + sentiment_f1
            + escalation_f1
            + component_f1
        )
        / 6.0,
        4,
    )

    return {
        "overall_macro_f1": overall_f1,
        "category_macro_f1": category_f1,
        "urgency_macro_f1": urgency_f1,
        "routing_team_macro_f1": routing_f1,
        "sentiment_macro_f1": sentiment_f1,
        "escalation_f1": escalation_f1,
        "affected_component_macro_f1": component_f1,
    }
