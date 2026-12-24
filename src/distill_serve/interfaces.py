"""Explicit interfaces (Protocols) isolating external dependencies (LLMs, Models, DB)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from distill_serve.schemas import (
    EvaluationMetrics,
    GenerationResponse,
    StepLatencyTrace,
    TicketInput,
    TriagePrediction,
)


@runtime_checkable
class LLMClientProtocol(Protocol):
    """Interface for Teacher Frontier APIs, vLLM endpoints, and Offline Model Stubs."""

    @property
    def model_id(self) -> str:
        """Identifier of the underlying model or deterministic stub profile."""
        ...

    @property
    def is_synthetic_stub(self) -> bool:
        """True if this client is a deterministic offline stub, False for live API/vLLM."""
        ...

    def generate_triage(self, ticket: TicketInput) -> GenerationResponse:
        """Generate raw triage JSON string and token/latency metadata for a ticket."""
        ...


@runtime_checkable
class DatabaseProtocol(Protocol):
    """Interface for Telemetry, Audit Logging, and Evaluation Run persistence."""

    def health_check(self) -> bool:
        """Verify database connectivity."""
        ...

    def log_prediction(
        self,
        ticket_id: str,
        model_id: str,
        raw_output: str,
        parsed_prediction: TriagePrediction | None,
        is_valid_json: bool,
        is_schema_compliant: bool,
        latency_trace: StepLatencyTrace,
        is_synthetic_stub: bool,
    ) -> int:
        """Persist an inference telemetry record and return its row/record ID."""
        ...

    def get_prediction_logs(self, limit: int = 100) -> list[dict[str, Any]]:
        """Retrieve recent inference telemetry records."""
        ...

    def save_eval_run(self, metrics: EvaluationMetrics) -> int:
        """Persist an evaluation harness summary report."""
        ...

    def get_latest_eval_run(self, model_profile: str) -> dict[str, Any] | None:
        """Fetch the most recent evaluation run for a given model profile."""
        ...

    def log_domain_event(
        self,
        domain: str,
        event_id: str,
        model_id: str,
        payload: dict[str, Any],
        latency_trace: StepLatencyTrace,
        is_synthetic_stub: bool,
    ) -> int:
        """Persist a prediction from any domain pack (e.g. ``support``, ``f1_pitwall``)."""
        ...

    def get_domain_events(
        self, limit: int = 50, domain: str | None = None
    ) -> list[dict[str, Any]]:
        """Retrieve recent domain-pack predictions, newest first."""
        ...

    def log_feedback(
        self,
        domain: str,
        event_id: str,
        input_payload: dict[str, Any] | None,
        prediction: dict[str, Any] | None,
        corrected: dict[str, Any] | None,
        verdict: str,
        note: str | None = None,
    ) -> int:
        """Persist a human accept/reject/correction signal for a served prediction."""
        ...

    def get_feedback(self, limit: int = 100, domain: str | None = None) -> list[dict[str, Any]]:
        """Retrieve recent human feedback records, newest first."""
        ...


@runtime_checkable
class ModelTrainerProtocol(Protocol):
    """Interface for LoRA Supervised Fine-Tuning (PEFT/TRL or Offline Stub)."""

    def train(
        self,
        config: dict[str, Any],
        train_path: Path,
        val_path: Path,
        output_dir: Path,
    ) -> dict[str, Any]:
        """Run LoRA fine-tuning and write adapter artifacts + training manifest."""
        ...


@runtime_checkable
class ModelQuantizerProtocol(Protocol):
    """Interface for Post-Training Quantization (AWQ / NF4 / GGUF or Offline Stub)."""

    def quantize(
        self,
        config: dict[str, Any],
        adapter_dir: Path,
        output_dir: Path,
    ) -> dict[str, Any]:
        """Merge LoRA adapter and export quantized model artifacts + manifest."""
        ...
