"""Multi-stage quality filter and gold-set decontamination for synthetic teacher data."""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from distill_serve.prompts import to_chatml_sft_record
from distill_serve.schemas import (
    FilterStageMetrics,
    LabeledTicketExample,
    RoutingTeam,
    TicketCategory,
    TicketInput,
    TriagePrediction,
    UrgencyLevel,
)
from distill_serve.utils.tracing import StepTimer

ALLOWED_CATEGORY_TEAMS: dict[TicketCategory, set[RoutingTeam]] = {
    TicketCategory.DATA_PIPELINE_OUTAGE: {RoutingTeam.SRE_ONCALL, RoutingTeam.DATA_ENG},
    TicketCategory.SECURITY_AND_COMPLIANCE: {
        RoutingTeam.IAM_SECURITY,
        RoutingTeam.SRE_ONCALL,
    },
    TicketCategory.AUTH_AND_SSO: {RoutingTeam.IAM_SECURITY, RoutingTeam.PLATFORM_API},
    TicketCategory.API_AND_RATE_LIMITS: {
        RoutingTeam.PLATFORM_API,
        RoutingTeam.SRE_ONCALL,
    },
    TicketCategory.BILLING_AND_INVOICING: {
        RoutingTeam.BILLING_OPS,
        RoutingTeam.CUSTOMER_SUCCESS,
    },
    TicketCategory.SDK_AND_INTEGRATION: {
        RoutingTeam.SOLUTIONS_ENG,
        RoutingTeam.PLATFORM_API,
    },
    TicketCategory.FEATURE_REQUEST: {
        RoutingTeam.PRODUCT_TRIAGE,
        RoutingTeam.CUSTOMER_SUCCESS,
    },
    TicketCategory.ACCOUNT_MANAGEMENT: {
        RoutingTeam.CUSTOMER_SUCCESS,
        RoutingTeam.BILLING_OPS,
    },
}

PROMPT_LEAK_PATTERNS = (
    "ignore previous instructions",
    "system prompt",
    "you are a principal cloud support",
)


def _tokenize_for_jaccard(text: str) -> frozenset[str]:
    """Normalize text into a set of alphanumeric tokens (excluding synthetic case IDs)."""
    cleaned = re.sub(r"\[case-\d+\]", "", text.lower())
    cleaned = re.sub(r"ws_\d+", "ws_id", cleaned)
    tokens = re.findall(r"[a-z0-9_]{3,}", cleaned)
    return frozenset(tokens)


def jaccard_similarity(a: frozenset[str], b: frozenset[str]) -> float:
    """Compute Jaccard similarity between two token sets."""
    if not a or not b:
        return 0.0
    intersection = len(a & b)
    union = len(a | b)
    return intersection / union if union else 0.0


def is_domain_consistent(prediction: TriagePrediction) -> bool:
    """Verify domain business rules between category, urgency, escalation, and routing team."""
    # Rule 1: P0 critical incidents must trigger escalation
    if prediction.urgency == UrgencyLevel.P0_CRITICAL and not prediction.requires_escalation:
        return False

    # Rule 2: Feature requests cannot be P0/P1 or trigger paging escalation
    if prediction.category == TicketCategory.FEATURE_REQUEST:
        if prediction.urgency in (UrgencyLevel.P0_CRITICAL, UrgencyLevel.P1_HIGH):
            return False
        if prediction.requires_escalation:
            return False

    # Rule 3: Routing team must be compatible with the ticket category
    allowed_teams = ALLOWED_CATEGORY_TEAMS.get(prediction.category, set())
    if allowed_teams and prediction.routing_team not in allowed_teams:
        return False

    return True


class SyntheticQualityFilter:
    """6-stage quality filter for synthetic teacher outputs with step latency tracing."""

    def __init__(
        self,
        min_teacher_confidence: float = 0.80,
        max_jaccard_similarity: float = 0.82,
        max_per_category: int = 30,
        val_fraction: float = 0.15,
    ) -> None:
        self.min_teacher_confidence = min_teacher_confidence
        self.max_jaccard_similarity = max_jaccard_similarity
        self.max_per_category = max_per_category
        self.val_fraction = val_fraction

    def filter_candidates(
        self,
        raw_records: list[dict[str, Any]],
        gold_examples: list[LabeledTicketExample] | None = None,
        train_out_path: str | Path | None = None,
        val_out_path: str | Path | None = None,
        report_out_path: str | Path | None = None,
    ) -> tuple[list[LabeledTicketExample], list[LabeledTicketExample], FilterStageMetrics]:
        """Run all 6 filtering stages and return (train_split, val_split, FilterStageMetrics)."""
        timer = StepTimer()

        rejected_schema = 0
        rejected_hygiene = 0
        rejected_domain = 0
        rejected_confidence = 0
        rejected_dedup_or_leakage = 0
        rejected_rebalance = 0

        # Stage 1 & 2: Schema validation + input hygiene
        stage1_passed: list[tuple[TicketInput, TriagePrediction, dict[str, Any]]] = []
        with timer.measure("stage1_2_schema_and_hygiene_ms"):
            for rec in raw_records:
                try:
                    ticket = TicketInput.model_validate(rec["ticket"])
                except ValidationError:
                    rejected_hygiene += 1
                    continue

                combined_lower = f"{ticket.subject} {ticket.body}".lower()
                if len(ticket.body.strip()) < 35 or any(
                    pat in combined_lower for pat in PROMPT_LEAK_PATTERNS
                ):
                    rejected_hygiene += 1
                    continue

                raw_out = str(rec.get("raw_teacher_output", "")).strip()
                if not raw_out.startswith("{"):
                    rejected_schema += 1
                    continue

                try:
                    pred = TriagePrediction.model_validate_json(raw_out)
                except ValidationError:
                    rejected_schema += 1
                    continue

                stage1_passed.append((ticket, pred, rec))

        # Stage 3 & 4: Domain consistency + Teacher confidence threshold
        stage3_passed: list[tuple[TicketInput, TriagePrediction, dict[str, Any]]] = []
        with timer.measure("stage3_4_domain_and_confidence_ms"):
            for ticket, pred, rec in stage1_passed:
                if not is_domain_consistent(pred):
                    rejected_domain += 1
                    continue
                conf = float(rec.get("teacher_confidence", 0.0))
                if conf < self.min_teacher_confidence:
                    rejected_confidence += 1
                    continue
                stage3_passed.append((ticket, pred, rec))

        # Stage 5: Gold-set decontamination & near-duplicate rejection
        stage5_passed: list[LabeledTicketExample] = []
        with timer.measure("stage5_decontamination_and_dedup_ms"):
            gold_token_sets: list[frozenset[str]] = []
            if gold_examples:
                for g in gold_examples:
                    gold_token_sets.append(
                        _tokenize_for_jaccard(f"{g.ticket.subject} {g.ticket.body}")
                    )

            accepted_token_sets: list[frozenset[str]] = []
            for ticket, pred, rec in stage3_passed:
                cand_tokens = _tokenize_for_jaccard(f"{ticket.subject} {ticket.body}")

                # Check overlap against gold set first
                leaked = any(
                    jaccard_similarity(cand_tokens, g_tokens) >= self.max_jaccard_similarity
                    for g_tokens in gold_token_sets
                )
                if leaked:
                    rejected_dedup_or_leakage += 1
                    continue

                # Check near-duplicate against already accepted training examples
                is_dup = any(
                    jaccard_similarity(cand_tokens, acc_tokens) >= self.max_jaccard_similarity
                    for acc_tokens in accepted_token_sets
                )
                if is_dup:
                    rejected_dedup_or_leakage += 1
                    continue

                accepted_token_sets.append(cand_tokens)
                stage5_passed.append(
                    LabeledTicketExample(
                        ticket=ticket,
                        label=pred,
                        synthetic=True,
                        data_origin=str(rec.get("data_origin", "synthetic_teacher_stub")),
                        teacher_confidence=float(rec.get("teacher_confidence", 0.94)),
                        raw_teacher_json=str(rec.get("raw_teacher_output", "")),
                    )
                )

        # Stage 6: Class rebalancing + Stratified Train/Val split
        accepted_final: list[LabeledTicketExample] = []
        train_split: list[LabeledTicketExample] = []
        val_split: list[LabeledTicketExample] = []
        cat_counts: Counter[str] = Counter()
        urg_counts: Counter[str] = Counter()

        with timer.measure("stage6_rebalance_and_split_ms"):
            by_cat: dict[str, list[LabeledTicketExample]] = {}
            for ex in stage5_passed:
                cat_key = ex.label.category.value
                current_bucket = by_cat.setdefault(cat_key, [])
                if len(current_bucket) >= self.max_per_category:
                    rejected_rebalance += 1
                    continue
                current_bucket.append(ex)
                accepted_final.append(ex)
                cat_counts[cat_key] += 1
                urg_counts[ex.label.urgency.value] += 1

            for _cat_key, group in sorted(by_cat.items()):
                n_val = max(1, int(round(len(group) * self.val_fraction))) if len(group) > 1 else 0
                val_split.extend(group[:n_val])
                train_split.extend(group[n_val:])

        total_raw = len(raw_records)
        total_acc = len(accepted_final)
        acceptance_rate = round(total_acc / total_raw, 4) if total_raw > 0 else 0.0

        metrics = FilterStageMetrics(
            total_raw_candidates=total_raw,
            rejected_invalid_json_or_schema=rejected_schema,
            rejected_input_hygiene_or_length=rejected_hygiene,
            rejected_domain_inconsistency=rejected_domain,
            rejected_low_teacher_confidence=rejected_confidence,
            rejected_gold_leakage_or_near_duplicate=rejected_dedup_or_leakage,
            rejected_class_rebalance_cap=rejected_rebalance,
            total_accepted=total_acc,
            train_split_count=len(train_split),
            val_split_count=len(val_split),
            acceptance_rate=acceptance_rate,
            category_distribution=dict(sorted(cat_counts.items())),
            urgency_distribution=dict(sorted(urg_counts.items())),
            step_latency_ms=timer.timings,
        )

        if train_out_path is not None:
            _write_sft_jsonl(train_split, Path(train_out_path))
        if val_out_path is not None:
            _write_sft_jsonl(val_split, Path(val_out_path))
        if report_out_path is not None:
            rep_path = Path(report_out_path)
            rep_path.parent.mkdir(parents=True, exist_ok=True)
            rep_path.write_text(
                json.dumps(metrics.model_dump(mode="json"), indent=2, sort_keys=True),
                encoding="utf-8",
            )

        return train_split, val_split, metrics


def _write_sft_jsonl(examples: list[LabeledTicketExample], path: Path) -> None:
    """Write examples in ChatML SFT format along with original structured fields."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for ex in examples:
            chatml = to_chatml_sft_record(ex)
            chatml["ticket"] = ex.ticket.model_dump(mode="json")
            chatml["label"] = ex.label.model_dump(mode="json")
            fh.write(json.dumps(chatml, sort_keys=True) + "\n")
