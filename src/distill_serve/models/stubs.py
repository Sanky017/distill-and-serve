"""Deterministic offline model stubs for zero-key, zero-network testing and evaluation.

HONESTY NOTICE:
All classes in this module set `is_synthetic_stub = True`. They provide deterministic,
hash-seeded behavior so `pytest`, the evaluation harness, the ablation runner, and the
CI regression gate run 100% offline. They do NOT represent live GPU or API measurements.
"""

from __future__ import annotations

import hashlib
import json

from distill_serve.interfaces import LLMClientProtocol
from distill_serve.prompts import build_prompt_messages
from distill_serve.schemas import (
    AffectedComponent,
    CustomerSentiment,
    CustomerTier,
    GenerationResponse,
    IntakeChannel,
    RoutingTeam,
    TicketCategory,
    TicketInput,
    TriagePrediction,
    UrgencyLevel,
)
from distill_serve.utils.tracing import StepTimer

CATEGORY_ROUTING_MAP: dict[TicketCategory, tuple[RoutingTeam, AffectedComponent]] = {
    TicketCategory.DATA_PIPELINE_OUTAGE: (
        RoutingTeam.SRE_ONCALL,
        AffectedComponent.INGESTION_API,
    ),
    TicketCategory.SECURITY_AND_COMPLIANCE: (
        RoutingTeam.IAM_SECURITY,
        AffectedComponent.AUDIT_LOGS,
    ),
    TicketCategory.AUTH_AND_SSO: (
        RoutingTeam.IAM_SECURITY,
        AffectedComponent.AUTH_SERVICE,
    ),
    TicketCategory.API_AND_RATE_LIMITS: (
        RoutingTeam.PLATFORM_API,
        AffectedComponent.WEBHOOK_DISPATCHER,
    ),
    TicketCategory.BILLING_AND_INVOICING: (
        RoutingTeam.BILLING_OPS,
        AffectedComponent.BILLING_ENGINE,
    ),
    TicketCategory.SDK_AND_INTEGRATION: (
        RoutingTeam.SOLUTIONS_ENG,
        AffectedComponent.TERRAFORM_PROVIDER,
    ),
    TicketCategory.ACCOUNT_MANAGEMENT: (
        RoutingTeam.CUSTOMER_SUCCESS,
        AffectedComponent.DASHBOARD_UI,
    ),
    TicketCategory.FEATURE_REQUEST: (
        RoutingTeam.PRODUCT_TRIAGE,
        AffectedComponent.DASHBOARD_UI,
    ),
}

ALL_CATEGORIES = list(TicketCategory)
ALL_URGENCIES = list(UrgencyLevel)
ALL_ROUTING_TEAMS = list(RoutingTeam)


def _deterministic_bucket(seed_key: str, modulo: int = 100) -> int:
    """Return a deterministic integer in [0, modulo - 1] from a string seed."""
    digest = hashlib.sha256(seed_key.encode("utf-8")).hexdigest()
    return int(digest[:8], 16) % modulo


def deterministic_oracle_triage(ticket: TicketInput) -> TriagePrediction:
    """Canonical domain rules classifier mapping a TicketInput to its reference TriagePrediction."""
    text = f"{ticket.subject} {ticket.body}".lower()

    # 1. Determine primary category from domain signals
    if any(
        kw in text
        for kw in [
            "503 service unavailable",
            "pipeline outage",
            "kafka ingestion",
            "zero events",
            "ingestion lag",
            "data loss",
            "prod down",
            "warehouse sync halted",
        ]
    ):
        category = TicketCategory.DATA_PIPELINE_OUTAGE
    elif any(
        kw in text
        for kw in [
            "cve-",
            "token leak",
            "unauthorized access",
            "soc2",
            "penetration test",
            "compromised key",
            "audit log tamper",
            "gdpr deletion",
        ]
    ):
        category = TicketCategory.SECURITY_AND_COMPLIANCE
    elif any(
        kw in text
        for kw in [
            "saml",
            "oidc",
            "okta",
            "sso login",
            "mfa loop",
            "scim provisioning",
            "invalid_grant",
            "jwt signature",
        ]
    ):
        category = TicketCategory.AUTH_AND_SSO
    elif any(
        kw in text
        for kw in [
            "http 429",
            "rate limit",
            "too many requests",
            "webhook timeout",
            "graphql quota",
            "burst throttle",
            "api gateway 504",
        ]
    ):
        category = TicketCategory.API_AND_RATE_LIMITS
    elif any(
        kw in text
        for kw in [
            "invoice",
            "duplicate charge",
            "credit card",
            "overage fee",
            "vat tax",
            "refund",
            "wire transfer",
            "proration",
        ]
    ):
        category = TicketCategory.BILLING_AND_INVOICING
    elif any(
        kw in text
        for kw in [
            "terraform provider",
            "python sdk",
            "go client",
            "typescript sdk",
            "helm chart",
            "state lock",
            "grpc stub",
        ]
    ):
        category = TicketCategory.SDK_AND_INTEGRATION
    elif any(
        kw in text
        for kw in [
            "feature request",
            "dark mode",
            "roadmap",
            "would love to see",
            "enhancement",
            "custom color",
            "export csv option",
        ]
    ):
        category = TicketCategory.FEATURE_REQUEST
    else:
        category = TicketCategory.ACCOUNT_MANAGEMENT

    routing_team, affected_component = CATEGORY_ROUTING_MAP[category]

    # Fine-tune affected_component when specific subsystem keywords appear
    if "webhook" in text:
        affected_component = AffectedComponent.WEBHOOK_DISPATCHER
    elif "ingestion" in text or "kafka" in text:
        affected_component = AffectedComponent.INGESTION_API
    elif "terraform" in text:
        affected_component = AffectedComponent.TERRAFORM_PROVIDER
    elif "audit" in text:
        affected_component = AffectedComponent.AUDIT_LOGS
    elif "dashboard" in text or "ui" in text:
        affected_component = AffectedComponent.DASHBOARD_UI
    elif "invoice" in text or "billing" in text or "charge" in text:
        affected_component = AffectedComponent.BILLING_ENGINE
    elif "saml" in text or "sso" in text or "okta" in text or "mfa" in text:
        affected_component = AffectedComponent.AUTH_SERVICE

    # 2. Determine urgency & escalation
    if category in (
        TicketCategory.DATA_PIPELINE_OUTAGE,
        TicketCategory.SECURITY_AND_COMPLIANCE,
    ) and (
        ticket.customer_tier in (CustomerTier.ENTERPRISE, CustomerTier.BUSINESS)
        or ticket.channel == IntakeChannel.PAGER_WEBHOOK
        or "prod down" in text
        or "compromised" in text
        or "token leak" in text
    ):
        urgency = UrgencyLevel.P0_CRITICAL
        requires_escalation = True
    elif category in (
        TicketCategory.DATA_PIPELINE_OUTAGE,
        TicketCategory.SECURITY_AND_COMPLIANCE,
        TicketCategory.AUTH_AND_SSO,
        TicketCategory.API_AND_RATE_LIMITS,
    ) and ticket.customer_tier in (CustomerTier.ENTERPRISE, CustomerTier.BUSINESS):
        urgency = UrgencyLevel.P1_HIGH
        requires_escalation = ticket.customer_tier == CustomerTier.ENTERPRISE
    elif category == TicketCategory.FEATURE_REQUEST:
        urgency = UrgencyLevel.P3_LOW
        requires_escalation = False
    elif ticket.customer_tier == CustomerTier.FREE and category in (
        TicketCategory.ACCOUNT_MANAGEMENT,
        TicketCategory.SDK_AND_INTEGRATION,
    ):
        urgency = UrgencyLevel.P3_LOW
        requires_escalation = False
    else:
        urgency = UrgencyLevel.P2_MEDIUM
        requires_escalation = False

    # 3. Determine customer sentiment
    if urgency == UrgencyLevel.P0_CRITICAL or any(
        kw in text
        for kw in ["unacceptable", "prod down", "immediately", "sla breach", "escalate"]
    ):
        sentiment = CustomerSentiment.CRITICAL_FRUSTRATED
    elif any(
        kw in text
        for kw in ["love", "great", "thank you", "appreciate", "helpful", "fan of"]
    ):
        sentiment = CustomerSentiment.POSITIVE
    elif any(
        kw in text
        for kw in ["frustrated", "broken", "twice", "failed", "failing", "blocked", "error"]
    ):
        sentiment = CustomerSentiment.NEGATIVE
    else:
        sentiment = CustomerSentiment.NEUTRAL

    summary_rationale = (
        f"Triaged {ticket.customer_tier.value} {category.value} issue impacting "
        f"{affected_component.value}; assigned {urgency.value} to {routing_team.value}."
    )

    return TriagePrediction(
        category=category,
        urgency=urgency,
        routing_team=routing_team,
        sentiment=sentiment,
        requires_escalation=requires_escalation,
        affected_component=affected_component,
        summary_rationale=summary_rationale,
    )


class DeterministicOfflineLLMStub(LLMClientProtocol):
    """Configurable deterministic offline LLM stub supporting teacher, base, and student profiles."""

    SUPPORTED_PROFILES = (
        "teacher-frontier-stub",
        "base-1.5b-zeroshot-stub",
        "base-1.5b-fewshot-stub",
        "student-lora-unfiltered-stub",
        "student-lora-filtered-stub",
        "student-lora-awq-int4-stub",
        "student-regressed-stub",
    )

    def __init__(self, profile: str = "student-lora-filtered-stub") -> None:
        if profile not in self.SUPPORTED_PROFILES:
            raise ValueError(
                f"Unknown stub profile '{profile}'. Supported: {self.SUPPORTED_PROFILES}"
            )
        self._profile = profile

    @property
    def model_id(self) -> str:
        return self._profile

    @property
    def is_synthetic_stub(self) -> bool:
        return True

    def _prompt_mode(self) -> str:
        if self._profile == "teacher-frontier-stub":
            return "teacher"
        if self._profile == "base-1.5b-zeroshot-stub":
            return "zeroshot"
        if self._profile == "base-1.5b-fewshot-stub":
            return "fewshot"
        return "distilled"

    def generate_triage(self, ticket: TicketInput) -> GenerationResponse:
        timer = StepTimer()
        with timer.measure("prompt_build_ms"):
            messages = build_prompt_messages(ticket, mode=self._prompt_mode())
            prompt_chars = sum(len(m["content"]) for m in messages)
            prompt_tokens = max(32, prompt_chars // 4)

        with timer.measure("inference_ms"):
            oracle = deterministic_oracle_triage(ticket)
            payload_dict = oracle.model_dump(mode="json")
            bucket = _deterministic_bucket(f"{self._profile}:{ticket.ticket_id}", 100)
            raw_text = self._apply_profile_behavior(ticket, payload_dict, bucket)
            completion_tokens = max(24, len(raw_text) // 4)

        return GenerationResponse(
            model_id=self._profile,
            raw_text=raw_text,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            prompt_build_ms=timer.timings["prompt_build_ms"],
            inference_ms=timer.timings["inference_ms"],
            is_synthetic_stub=True,
        )

    def _apply_profile_behavior(
        self,
        ticket: TicketInput,
        payload: dict[str, object],
        bucket: int,
    ) -> str:
        """Deterministically perturb oracle output according to the model profile."""
        data = dict(payload)
        cat_idx = ALL_CATEGORIES.index(TicketCategory(str(data["category"])))
        urg_idx = ALL_URGENCIES.index(UrgencyLevel(str(data["urgency"])))
        team_idx = ALL_ROUTING_TEAMS.index(RoutingTeam(str(data["routing_team"])))

        if self._profile == "teacher-frontier-stub":
            # Frontier teacher: 100% valid JSON, ~96% exact oracle match, minor nuance on 4%
            if bucket == 99:
                data["urgency"] = ALL_URGENCIES[(urg_idx + 1) % len(ALL_URGENCIES)].value
            return json.dumps(data, sort_keys=True)

        if self._profile == "base-1.5b-zeroshot-stub":
            # Un-distilled 1.5B zero-shot:
            # - 10% malformed JSON (markdown fences / truncated)
            # - 5% invalid enum value (schema violation)
            # - 38% classification errors across category/urgency/routing
            if bucket < 10:
                return f"```json\n{json.dumps(data)}\n```"
            if 10 <= bucket < 15:
                data["urgency"] = "critical_high_priority"  # Invalid enum
                return json.dumps(data, sort_keys=True)
            if 15 <= bucket < 52:
                data["category"] = ALL_CATEGORIES[(cat_idx + 1) % len(ALL_CATEGORIES)].value
                data["urgency"] = ALL_URGENCIES[(urg_idx + 1) % len(ALL_URGENCIES)].value
                data["routing_team"] = ALL_ROUTING_TEAMS[
                    (team_idx + 1) % len(ALL_ROUTING_TEAMS)
                ].value
                data["requires_escalation"] = not bool(data["requires_escalation"])
            return json.dumps(data, sort_keys=True)

        if self._profile == "base-1.5b-fewshot-stub":
            # 3-shot prompted 1.5B base:
            # - 4% markdown wrapper error
            # - 3% schema extra-key hallucination
            # - 23% classification errors
            if bucket < 4:
                return f"Here is the JSON triage:\n{json.dumps(data)}"
            if 4 <= bucket < 7:
                data["confidence_score"] = 0.88  # extra forbidden field
                return json.dumps(data, sort_keys=True)
            if 7 <= bucket < 30:
                data["urgency"] = ALL_URGENCIES[(urg_idx + 1) % len(ALL_URGENCIES)].value
                if bucket < 20:
                    data["category"] = ALL_CATEGORIES[
                        (cat_idx + 1) % len(ALL_CATEGORIES)
                    ].value
                    data["routing_team"] = ALL_ROUTING_TEAMS[
                        (team_idx + 1) % len(ALL_ROUTING_TEAMS)
                    ].value
            return json.dumps(data, sort_keys=True)

        if self._profile == "student-lora-unfiltered-stub":
            # Distilled on raw unfiltered synthetic data:
            # - 2% schema error from noisy teacher examples
            # - 16% urgency/escalation/category drift from unfiltered noise
            if bucket < 2:
                data["urgency"] = "p0_urgent"
                return json.dumps(data, sort_keys=True)
            if 2 <= bucket < 18:
                data["urgency"] = ALL_URGENCIES[(urg_idx + 1) % len(ALL_URGENCIES)].value
                data["requires_escalation"] = not bool(data["requires_escalation"])
                if bucket < 10:
                    data["category"] = ALL_CATEGORIES[
                        (cat_idx + 1) % len(ALL_CATEGORIES)
                    ].value
                    data["routing_team"] = ALL_ROUTING_TEAMS[
                        (team_idx + 1) % len(ALL_ROUTING_TEAMS)
                    ].value
            return json.dumps(data, sort_keys=True)

        if self._profile == "student-lora-filtered-stub":
            # Distilled on quality-filtered synthetic data (r=16, alpha=32):
            # - 100% valid JSON and schema compliance
            # - High agreement with teacher & gold labels (~93% macro-F1)
            if bucket >= 93:
                data["urgency"] = ALL_URGENCIES[(urg_idx + 1) % len(ALL_URGENCIES)].value
                if bucket >= 97:
                    data["category"] = ALL_CATEGORIES[
                        (cat_idx + 1) % len(ALL_CATEGORIES)
                    ].value
            return json.dumps(data, sort_keys=True)

        if self._profile == "student-lora-awq-int4-stub":
            # 4-bit AWQ quantized + vLLM guided JSON decoding:
            # - 100% valid JSON & schema compliance (enforced by guided_json)
            # - ~92% macro-F1 (within ~1% of FP16 LoRA)
            if bucket >= 92:
                data["urgency"] = ALL_URGENCIES[(urg_idx + 1) % len(ALL_URGENCIES)].value
                if bucket >= 96:
                    data["category"] = ALL_CATEGORIES[
                        (cat_idx + 1) % len(ALL_CATEGORIES)
                    ].value
            return json.dumps(data, sort_keys=True)

        # Profile: "student-regressed-stub" (intentionally broken for CI gate verification)
        if bucket < 22:
            return "{broken_json_output: true"
        if 22 <= bucket < 68:
            data["category"] = ALL_CATEGORIES[(cat_idx + 2) % len(ALL_CATEGORIES)].value
            data["urgency"] = ALL_URGENCIES[(urg_idx + 2) % len(ALL_URGENCIES)].value
            data["routing_team"] = ALL_ROUTING_TEAMS[
                (team_idx + 2) % len(ALL_ROUTING_TEAMS)
            ].value
        return json.dumps(data, sort_keys=True)
