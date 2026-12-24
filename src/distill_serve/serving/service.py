"""TriageInferenceService with schema validation, teacher fallback, and step latency tracing."""

from __future__ import annotations

from typing import Any

from distill_serve.eval.metrics import parse_and_validate_triage_json
from distill_serve.interfaces import DatabaseProtocol, LLMClientProtocol
from distill_serve.models.clients import get_model_client
from distill_serve.schemas import StepLatencyTrace, TicketInput
from distill_serve.storage.db import create_database
from distill_serve.utils.tracing import StepTimer


class TriageInferenceService:
    """Application service orchestrating Student inference, Teacher fallback, and DB telemetry."""

    def __init__(
        self,
        student_client: LLMClientProtocol | None = None,
        fallback_teacher_client: LLMClientProtocol | None = None,
        db: DatabaseProtocol | None = None,
    ) -> None:
        self.student_client = student_client or get_model_client(
            "student-lora-awq-int4-stub"
        )
        self.fallback_teacher_client = fallback_teacher_client or get_model_client(
            "teacher-frontier-stub"
        )
        self.db = db or create_database()
        self.total_requests = 0
        self.fallback_triggered_count = 0

    def health(self) -> dict[str, Any]:
        return {
            "status": "ok" if self.db.health_check() else "degraded",
            "student_model": self.student_client.model_id,
            "fallback_teacher_model": (
                self.fallback_teacher_client.model_id
                if self.fallback_teacher_client
                else None
            ),
            "is_synthetic_stub": self.student_client.is_synthetic_stub,
            "total_requests": self.total_requests,
            "fallback_triggered_count": self.fallback_triggered_count,
        }

    def triage_ticket(self, ticket: TicketInput) -> dict[str, Any]:
        """Run structured triage on `ticket` with automatic teacher fallback on schema failure."""
        self.total_requests += 1
        timer = StepTimer()

        gen_resp = self.student_client.generate_triage(ticket)
        timer.record_manual("prompt_build_ms", gen_resp.prompt_build_ms)
        timer.record_manual("inference_ms", gen_resp.inference_ms)
        model_used = self.student_client.model_id
        fallback_used = False

        with timer.measure("parse_validate_ms"):
            is_json, is_schema, parsed = parse_and_validate_triage_json(gen_resp.raw_text)

        if (not is_schema or parsed is None) and self.fallback_teacher_client is not None:
            self.fallback_triggered_count += 1
            fallback_used = True
            fb_resp = self.fallback_teacher_client.generate_triage(ticket)
            timer.record_manual(
                "prompt_build_ms",
                timer.timings["prompt_build_ms"] + fb_resp.prompt_build_ms,
            )
            timer.record_manual(
                "inference_ms",
                timer.timings["inference_ms"] + fb_resp.inference_ms,
            )
            with timer.measure("fallback_parse_ms"):
                is_json, is_schema, parsed = parse_and_validate_triage_json(fb_resp.raw_text)
            timer.record_manual(
                "parse_validate_ms",
                timer.timings["parse_validate_ms"] + timer.timings["fallback_parse_ms"],
            )
            model_used = self.fallback_teacher_client.model_id
            gen_resp = fb_resp

        prelim_trace = StepLatencyTrace(
            prompt_build_ms=timer.timings["prompt_build_ms"],
            inference_ms=timer.timings["inference_ms"],
            parse_validate_ms=timer.timings["parse_validate_ms"],
            db_log_ms=0.0,
            total_e2e_ms=round(
                timer.timings["prompt_build_ms"]
                + timer.timings["inference_ms"]
                + timer.timings["parse_validate_ms"],
                4,
            ),
        )

        with timer.measure("db_log_ms"):
            log_id = self.db.log_prediction(
                ticket_id=ticket.ticket_id,
                model_id=model_used,
                raw_output=gen_resp.raw_text,
                parsed_prediction=parsed,
                is_valid_json=is_json,
                is_schema_compliant=is_schema,
                latency_trace=prelim_trace,
                is_synthetic_stub=gen_resp.is_synthetic_stub,
            )

        final_trace = StepLatencyTrace(
            prompt_build_ms=timer.timings["prompt_build_ms"],
            inference_ms=timer.timings["inference_ms"],
            parse_validate_ms=timer.timings["parse_validate_ms"],
            db_log_ms=timer.timings["db_log_ms"],
            total_e2e_ms=round(
                timer.timings["prompt_build_ms"]
                + timer.timings["inference_ms"]
                + timer.timings["parse_validate_ms"]
                + timer.timings["db_log_ms"],
                4,
            ),
        )

        return {
            "log_id": log_id,
            "ticket_id": ticket.ticket_id,
            "model_used": model_used,
            "fallback_used": fallback_used,
            "is_synthetic_stub": gen_resp.is_synthetic_stub,
            "prediction": parsed.model_dump(mode="json") if parsed else None,
            "latency_trace_ms": final_trace.model_dump(mode="json"),
        }
