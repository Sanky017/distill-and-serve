"""Unit tests for EvaluationHarness, Latency Tracing, Ablations, and CI Regression Gate."""

from __future__ import annotations

from pathlib import Path

from distill_serve.eval.ablations import run_ablation_suite
from distill_serve.eval.ci_gate import evaluate_ci_gate
from distill_serve.eval.harness import EvaluationHarness
from distill_serve.models.clients import get_model_client
from distill_serve.pipeline.gold_dataset import build_curated_gold_dataset


def test_evaluation_harness_and_step_latency_tracing(tmp_path: Path) -> None:
    gold = build_curated_gold_dataset()
    harness = EvaluationHarness()
    student = get_model_client("student-lora-filtered-stub")

    out_file = tmp_path / "eval_report.json"
    metrics = harness.evaluate(student, gold, output_json_path=out_file)

    assert out_file.exists()
    assert metrics.num_examples == 60
    assert metrics.is_synthetic_stub is True
    assert metrics.json_validity_rate == 1.0
    assert metrics.schema_compliance_rate == 1.0
    assert metrics.overall_macro_f1 > 0.90
    assert metrics.delta_f1_vs_zeroshot_base > 0.25

    # Verify all 5 pipeline steps are traced
    expected_steps = {
        "prompt_build_ms",
        "inference_ms",
        "parse_validate_ms",
        "db_log_ms",
        "total_e2e_ms",
    }
    assert set(metrics.latency_by_step.keys()) == expected_steps
    for step_stats in metrics.latency_by_step.values():
        assert step_stats.p95_ms >= step_stats.p50_ms >= 0.0


def test_ablation_suite_ordering_and_attributions(tmp_path: Path) -> None:
    gold = build_curated_gold_dataset()
    report = run_ablation_suite(gold, output_json_path=tmp_path / "ablations.json")
    profs = report["profiles"]

    zs_f1 = profs["base-1.5b-zeroshot-stub"]["overall_macro_f1"]
    fs_f1 = profs["base-1.5b-fewshot-stub"]["overall_macro_f1"]
    unfilt_f1 = profs["student-lora-unfiltered-stub"]["overall_macro_f1"]
    filt_f1 = profs["student-lora-filtered-stub"]["overall_macro_f1"]

    # Verify strict progression: zero-shot < few-shot < unfiltered LoRA < quality-filtered LoRA
    assert zs_f1 < fs_f1 < unfilt_f1 < filt_f1
    assert (
        report["ablation_attributions"]["quality_filter_over_unfiltered_lora"][
            "delta_overall_macro_f1"
        ]
        > 0.05
    )


def test_ci_regression_gate_passes_distilled_and_fails_regressed() -> None:
    gold = build_curated_gold_dataset()
    harness = EvaluationHarness()

    # 1. Distilled student must PASS all CI gate checks
    distilled_metrics = harness.evaluate(
        get_model_client("student-lora-filtered-stub"), gold
    )
    pass_gate = evaluate_ci_gate(distilled_metrics, "configs/ci_gate_thresholds.yaml")
    assert pass_gate.passed is True
    assert all(c.passed for c in pass_gate.checks)

    # 2. Quantized AWQ student must also PASS all CI gate checks
    awq_metrics = harness.evaluate(
        get_model_client("student-lora-awq-int4-stub"), gold
    )
    awq_gate = evaluate_ci_gate(awq_metrics, "configs/ci_gate_thresholds.yaml")
    assert awq_gate.passed is True

    # 3. Regressed checkpoint must FAIL the CI gate
    regressed_metrics = harness.evaluate(
        get_model_client("student-regressed-stub"), gold
    )
    fail_gate = evaluate_ci_gate(regressed_metrics, "configs/ci_gate_thresholds.yaml")
    assert fail_gate.passed is False
    failed_names = {c.check_name for c in fail_gate.checks if not c.passed}
    assert "json_validity_rate" in failed_names
    assert "overall_macro_f1" in failed_names
