"""Evaluation harness comparing a candidate model against Gold, Teacher, and Zero-Shot Base."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

from distill_serve.eval.metrics import (
    compute_all_head_f1_scores,
    is_exact_structured_match,
    parse_and_validate_triage_json,
)
from distill_serve.interfaces import DatabaseProtocol, LLMClientProtocol
from distill_serve.models.clients import get_model_client
from distill_serve.schemas import (
    EvaluationMetrics,
    LabeledTicketExample,
    StepLatencyTrace,
    TriagePrediction,
)
from distill_serve.storage.db import InMemoryDatabaseStub
from distill_serve.utils.tracing import StepTimer, summarize_step_traces


def _evaluate_raw_predictions(
    client: LLMClientProtocol,
    gold_examples: Sequence[LabeledTicketExample],
    db: DatabaseProtocol,
) -> tuple[
    list[TriagePrediction | None],
    int,
    int,
    list[StepLatencyTrace],
]:
    """Run `client` across `gold_examples`, logging to `db` and tracing step latencies."""
    predictions: list[TriagePrediction | None] = []
    valid_json_count = 0
    schema_compliant_count = 0
    traces: list[StepLatencyTrace] = []

    for ex in gold_examples:
        timer = StepTimer()
        gen_resp = client.generate_triage(ex.ticket)
        timer.record_manual("prompt_build_ms", gen_resp.prompt_build_ms)
        timer.record_manual("inference_ms", gen_resp.inference_ms)

        with timer.measure("parse_validate_ms"):
            is_json, is_schema, parsed = parse_and_validate_triage_json(gen_resp.raw_text)

        if is_json:
            valid_json_count += 1
        if is_schema and parsed is not None:
            schema_compliant_count += 1
        predictions.append(parsed)

        # Measure DB telemetry logging step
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
            db.log_prediction(
                ticket_id=ex.ticket.ticket_id,
                model_id=client.model_id,
                raw_output=gen_resp.raw_text,
                parsed_prediction=parsed,
                is_valid_json=is_json,
                is_schema_compliant=is_schema,
                latency_trace=prelim_trace,
                is_synthetic_stub=client.is_synthetic_stub,
            )

        total_ms = round(
            timer.timings["prompt_build_ms"]
            + timer.timings["inference_ms"]
            + timer.timings["parse_validate_ms"]
            + timer.timings["db_log_ms"],
            4,
        )
        traces.append(
            StepLatencyTrace(
                prompt_build_ms=timer.timings["prompt_build_ms"],
                inference_ms=timer.timings["inference_ms"],
                parse_validate_ms=timer.timings["parse_validate_ms"],
                db_log_ms=timer.timings["db_log_ms"],
                total_e2e_ms=total_ms,
            )
        )

    return predictions, valid_json_count, schema_compliant_count, traces


class EvaluationHarness:
    """Runs evaluation of a target model against the labelled gold set, teacher, and base."""

    def __init__(
        self,
        db: DatabaseProtocol | None = None,
        teacher_client: LLMClientProtocol | None = None,
        base_zeroshot_client: LLMClientProtocol | None = None,
    ) -> None:
        self._db = db or InMemoryDatabaseStub()
        self._teacher = teacher_client or get_model_client("teacher-frontier-stub")
        self._base_zeroshot = base_zeroshot_client or get_model_client(
            "base-1.5b-zeroshot-stub"
        )

    def evaluate(
        self,
        candidate_client: LLMClientProtocol,
        gold_examples: Sequence[LabeledTicketExample],
        output_json_path: str | Path | None = None,
    ) -> EvaluationMetrics:
        if not gold_examples:
            raise ValueError("gold_examples cannot be empty")

        gold_labels = [ex.label for ex in gold_examples]
        n = len(gold_examples)

        # 1. Run candidate model
        cand_preds, valid_json_cnt, schema_cnt, cand_traces = _evaluate_raw_predictions(
            candidate_client, gold_examples, self._db
        )
        cand_f1s = compute_all_head_f1_scores(gold_labels, cand_preds)
        exact_matches = sum(
            1 for p, g in zip(cand_preds, gold_labels, strict=True) if is_exact_structured_match(p, g)
        )

        # 2. Run or reuse teacher predictions for fidelity/agreement comparison
        if candidate_client.model_id == self._teacher.model_id:
            teacher_preds = cand_preds
            teacher_f1s = cand_f1s
        else:
            teacher_preds, _, _, _ = _evaluate_raw_predictions(
                self._teacher, gold_examples, InMemoryDatabaseStub()
            )
            teacher_f1s = compute_all_head_f1_scores(gold_labels, teacher_preds)

        # 3. Run or reuse zero-shot 1.5B base predictions for lift comparison
        if candidate_client.model_id == self._base_zeroshot.model_id:
            base_f1s = cand_f1s
        else:
            base_preds, _, _, _ = _evaluate_raw_predictions(
                self._base_zeroshot, gold_examples, InMemoryDatabaseStub()
            )
            base_f1s = compute_all_head_f1_scores(gold_labels, base_preds)

        # 4. Compute student-teacher agreement rates
        teacher_exact_agree = sum(
            1
            for cp, tp in zip(cand_preds, teacher_preds, strict=True)
            if cp is not None and tp is not None and is_exact_structured_match(cp, tp)
        )
        teacher_cat_agree = sum(
            1
            for cp, tp in zip(cand_preds, teacher_preds, strict=True)
            if cp is not None and tp is not None and cp.category == tp.category
        )

        metrics = EvaluationMetrics(
            model_profile=candidate_client.model_id,
            is_synthetic_stub=candidate_client.is_synthetic_stub,
            num_examples=n,
            json_validity_rate=round(valid_json_cnt / n, 4),
            schema_compliance_rate=round(schema_cnt / n, 4),
            exact_match_rate=round(exact_matches / n, 4),
            overall_macro_f1=cand_f1s["overall_macro_f1"],
            category_macro_f1=cand_f1s["category_macro_f1"],
            urgency_macro_f1=cand_f1s["urgency_macro_f1"],
            routing_team_macro_f1=cand_f1s["routing_team_macro_f1"],
            sentiment_macro_f1=cand_f1s["sentiment_macro_f1"],
            escalation_f1=cand_f1s["escalation_f1"],
            affected_component_macro_f1=cand_f1s["affected_component_macro_f1"],
            teacher_agreement_exact_match=round(teacher_exact_agree / n, 4),
            teacher_category_agreement=round(teacher_cat_agree / n, 4),
            delta_f1_vs_teacher=round(
                cand_f1s["overall_macro_f1"] - teacher_f1s["overall_macro_f1"], 4
            ),
            delta_f1_vs_zeroshot_base=round(
                cand_f1s["overall_macro_f1"] - base_f1s["overall_macro_f1"], 4
            ),
            latency_by_step=summarize_step_traces(cand_traces),
        )

        self._db.save_eval_run(metrics)

        if output_json_path is not None:
            out_path = Path(output_json_path)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(
                json.dumps(metrics.model_dump(mode="json"), indent=2, sort_keys=True),
                encoding="utf-8",
            )

        return metrics
