"""Pydantic v2 schemas for Support-Ticket Triage, Latency Tracing, Evaluation & Benchmarks."""

from __future__ import annotations

from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class CustomerTier(str, Enum):
    FREE = "free"
    PRO = "pro"
    BUSINESS = "business"
    ENTERPRISE = "enterprise"


class IntakeChannel(str, Enum):
    EMAIL = "email"
    WEB_FORM = "web_form"
    SLACK_CONNECT = "slack_connect"
    PAGER_WEBHOOK = "pager_webhook"


class TicketCategory(str, Enum):
    BILLING_AND_INVOICING = "billing_and_invoicing"
    AUTH_AND_SSO = "auth_and_sso"
    API_AND_RATE_LIMITS = "api_and_rate_limits"
    DATA_PIPELINE_OUTAGE = "data_pipeline_outage"
    SECURITY_AND_COMPLIANCE = "security_and_compliance"
    FEATURE_REQUEST = "feature_request"
    SDK_AND_INTEGRATION = "sdk_and_integration"
    ACCOUNT_MANAGEMENT = "account_management"


class UrgencyLevel(str, Enum):
    P0_CRITICAL = "p0_critical"
    P1_HIGH = "p1_high"
    P2_MEDIUM = "p2_medium"
    P3_LOW = "p3_low"


class RoutingTeam(str, Enum):
    SRE_ONCALL = "sre_oncall"
    IAM_SECURITY = "iam_security"
    PLATFORM_API = "platform_api"
    DATA_ENG = "data_eng"
    BILLING_OPS = "billing_ops"
    PRODUCT_TRIAGE = "product_triage"
    CUSTOMER_SUCCESS = "customer_success"
    SOLUTIONS_ENG = "solutions_eng"


class CustomerSentiment(str, Enum):
    CRITICAL_FRUSTRATED = "critical_frustrated"
    NEGATIVE = "negative"
    NEUTRAL = "neutral"
    POSITIVE = "positive"


class AffectedComponent(str, Enum):
    AUTH_SERVICE = "auth_service"
    INGESTION_API = "ingestion_api"
    WEBHOOK_DISPATCHER = "webhook_dispatcher"
    BILLING_ENGINE = "billing_engine"
    TERRAFORM_PROVIDER = "terraform_provider"
    DASHBOARD_UI = "dashboard_ui"
    AUDIT_LOGS = "audit_logs"
    NONE = "none"


class TicketInput(BaseModel):
    """Raw support ticket payload entering the triage system."""

    model_config = ConfigDict(extra="ignore")

    ticket_id: str = Field(..., min_length=3, description="Unique ticket identifier")
    customer_tier: CustomerTier = Field(..., description="Customer subscription tier")
    channel: IntakeChannel = Field(..., description="Support intake channel")
    subject: str = Field(..., min_length=5, max_length=300, description="Ticket subject line")
    body: str = Field(..., min_length=15, max_length=8000, description="Ticket body and logs")
    synthetic: bool = Field(
        default=True,
        description="Explicit flag marking whether this ticket record is synthetic data",
    )


class TriagePrediction(BaseModel):
    """Structured JSON output schema produced by Teacher and Distilled Student models.

    This exact JSON Schema is passed to vLLM's `guided_json` decoding parameter at inference
    time to guarantee valid structure when served in production.
    """

    model_config = ConfigDict(extra="forbid")

    category: TicketCategory = Field(..., description="Primary issue classification category")
    urgency: UrgencyLevel = Field(..., description="Operational severity / SLA priority level")
    routing_team: RoutingTeam = Field(..., description="Target engineering or ops queue")
    sentiment: CustomerSentiment = Field(..., description="Detected customer tone/sentiment")
    requires_escalation: bool = Field(
        ..., description="True if immediate paging or manager escalation is required"
    )
    affected_component: AffectedComponent = Field(
        ..., description="Primary platform subsystem impacted"
    )
    summary_rationale: str = Field(
        ...,
        min_length=12,
        max_length=240,
        description="Concise 1-sentence technical triage summary and routing rationale",
    )


class LabeledTicketExample(BaseModel):
    """A ticket paired with a ground-truth or teacher-generated structured label."""

    ticket: TicketInput
    label: TriagePrediction
    synthetic: bool = True
    data_origin: str = Field(
        default="synthetic_teacher_stub",
        description="Provenance tag (e.g., synthetic_gold_v1, synthetic_teacher_stub, live_teacher)",
    )
    teacher_confidence: float = Field(default=0.95, ge=0.0, le=1.0)
    raw_teacher_json: str | None = None


class StepLatencyTrace(BaseModel):
    """Per-request latency breakdown across pipeline execution steps (in milliseconds)."""

    prompt_build_ms: float = Field(..., ge=0.0)
    inference_ms: float = Field(..., ge=0.0)
    parse_validate_ms: float = Field(..., ge=0.0)
    db_log_ms: float = Field(default=0.0, ge=0.0)
    total_e2e_ms: float = Field(..., ge=0.0)


class LatencyPercentileSummary(BaseModel):
    """Statistical distribution of latency (in milliseconds) for a single step or e2e."""

    mean_ms: float
    p50_ms: float
    p95_ms: float
    p99_ms: float
    min_ms: float
    max_ms: float


class GenerationResponse(BaseModel):
    """Raw output from an LLMClientProtocol call before/during schema parsing."""

    model_id: str
    raw_text: str
    prompt_tokens: int
    completion_tokens: int
    prompt_build_ms: float
    inference_ms: float
    is_synthetic_stub: bool = True


class FilterStageMetrics(BaseModel):
    """Detailed accounting for synthetic dataset quality filtering."""

    total_raw_candidates: int
    rejected_invalid_json_or_schema: int
    rejected_input_hygiene_or_length: int
    rejected_domain_inconsistency: int
    rejected_low_teacher_confidence: int
    rejected_gold_leakage_or_near_duplicate: int
    rejected_class_rebalance_cap: int
    total_accepted: int
    train_split_count: int
    val_split_count: int
    acceptance_rate: float
    category_distribution: dict[str, int]
    urgency_distribution: dict[str, int]
    step_latency_ms: dict[str, float]
    synthetic_data_warning: str = (
        "SYNTHETIC_DATASET: Generated via teacher distillation pipeline. "
        "Verified zero overlap against gold evaluation set."
    )


class EvaluationMetrics(BaseModel):
    """Comprehensive evaluation metrics on the held-out gold evaluation set."""

    model_profile: str
    is_synthetic_stub: bool
    num_examples: int
    json_validity_rate: float
    schema_compliance_rate: float
    exact_match_rate: float
    overall_macro_f1: float
    category_macro_f1: float
    urgency_macro_f1: float
    routing_team_macro_f1: float
    sentiment_macro_f1: float
    escalation_f1: float
    affected_component_macro_f1: float
    teacher_agreement_exact_match: float
    teacher_category_agreement: float
    delta_f1_vs_teacher: float
    delta_f1_vs_zeroshot_base: float
    latency_by_step: dict[str, LatencyPercentileSummary]


class GateCheckItem(BaseModel):
    """Single assertion evaluated by the CI Regression Gate."""

    check_name: str
    measured_value: float
    threshold_value: float
    operator: Literal[">=", "<="]
    passed: bool
    message: str


class GateReport(BaseModel):
    """Result of running the CI Regression Gate against an EvaluationMetrics report."""

    gate_name: str
    model_profile: str
    passed: bool
    checks: list[GateCheckItem]


class BenchmarkModelRow(BaseModel):
    """Single row in the Quality vs Latency vs Cost ($/1k requests) benchmark."""

    model_name: str
    serving_stack: str
    is_synthetic_stub: bool
    json_validity_rate: float
    overall_macro_f1: float
    exact_match_rate: float
    p50_latency_ms: float
    p95_latency_ms: float
    p99_latency_ms: float
    mean_prompt_tokens: float
    mean_completion_tokens: float
    estimated_throughput_rps: float
    cost_per_1k_requests_usd: float
    cost_reduction_vs_teacher_x: float
    step_p95_breakdown_ms: dict[str, float]


class BenchmarkReport(BaseModel):
    """Full benchmark output with explicit provenance honesty tags."""

    execution_mode: Literal["OFFLINE_DETERMINISTIC_STUB", "LIVE_MEASURED"]
    honesty_notice: str
    gold_set_size: int
    teacher_baseline_model: str
    models: list[BenchmarkModelRow]
