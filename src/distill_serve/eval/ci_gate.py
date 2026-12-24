"""CI Regression Gate enforcing quality, fidelity, and latency thresholds."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from distill_serve.pipeline.train_lora import load_yaml_config
from distill_serve.schemas import EvaluationMetrics, GateCheckItem, GateReport


def evaluate_ci_gate(
    metrics: EvaluationMetrics,
    gate_config_path: str | Path = "configs/ci_gate_thresholds.yaml",
) -> GateReport:
    """Evaluate `metrics` against all thresholds in `gate_config_path`."""
    cfg: dict[str, Any] = load_yaml_config(gate_config_path)
    gate_name = str(cfg.get("gate_name", "default-ci-gate"))
    q_thresh = cfg.get("quality_thresholds", {})
    c_thresh = cfg.get("comparative_thresholds", {})
    l_thresh = cfg.get("latency_thresholds", {})

    checks: list[GateCheckItem] = []

    def add_min_check(name: str, measured: float, threshold: float) -> None:
        passed = measured >= threshold
        checks.append(
            GateCheckItem(
                check_name=name,
                measured_value=round(measured, 4),
                threshold_value=round(threshold, 4),
                operator=">=",
                passed=passed,
                message=(
                    f"PASS: {name} ({measured:.4f} >= {threshold:.4f})"
                    if passed
                    else f"FAIL: {name} regressed ({measured:.4f} < {threshold:.4f})"
                ),
            )
        )

    def add_max_check(name: str, measured: float, threshold: float) -> None:
        passed = measured <= threshold
        checks.append(
            GateCheckItem(
                check_name=name,
                measured_value=round(measured, 4),
                threshold_value=round(threshold, 4),
                operator="<=",
                passed=passed,
                message=(
                    f"PASS: {name} ({measured:.4f} <= {threshold:.4f})"
                    if passed
                    else f"FAIL: {name} exceeded ceiling ({measured:.4f} > {threshold:.4f})"
                ),
            )
        )

    # 1. Quality checks
    add_min_check(
        "json_validity_rate",
        metrics.json_validity_rate,
        float(q_thresh.get("min_json_validity_rate", 0.98)),
    )
    add_min_check(
        "schema_compliance_rate",
        metrics.schema_compliance_rate,
        float(q_thresh.get("min_schema_compliance_rate", 0.98)),
    )
    add_min_check(
        "overall_macro_f1",
        metrics.overall_macro_f1,
        float(q_thresh.get("min_overall_macro_f1", 0.85)),
    )
    add_min_check(
        "category_macro_f1",
        metrics.category_macro_f1,
        float(q_thresh.get("min_category_macro_f1", 0.85)),
    )
    add_min_check(
        "urgency_macro_f1",
        metrics.urgency_macro_f1,
        float(q_thresh.get("min_urgency_macro_f1", 0.82)),
    )
    add_min_check(
        "routing_team_macro_f1",
        metrics.routing_team_macro_f1,
        float(q_thresh.get("min_routing_team_macro_f1", 0.85)),
    )
    add_min_check(
        "exact_match_rate",
        metrics.exact_match_rate,
        float(q_thresh.get("min_exact_match_rate", 0.72)),
    )

    # 2. Comparative checks vs Base and Teacher
    add_min_check(
        "f1_lift_over_zeroshot_base",
        metrics.delta_f1_vs_zeroshot_base,
        float(c_thresh.get("min_f1_lift_over_zeroshot_base", 0.20)),
    )
    f1_drop_vs_teacher = max(0.0, -metrics.delta_f1_vs_teacher)
    add_max_check(
        "f1_drop_vs_teacher",
        f1_drop_vs_teacher,
        float(c_thresh.get("max_f1_drop_vs_teacher", 0.08)),
    )
    add_min_check(
        "teacher_category_agreement",
        metrics.teacher_category_agreement,
        float(c_thresh.get("min_teacher_category_agreement", 0.85)),
    )

    # 3. Step-level latency checks
    prompt_p95 = metrics.latency_by_step["prompt_build_ms"].p95_ms
    parse_p95 = metrics.latency_by_step["parse_validate_ms"].p95_ms
    add_max_check(
        "prompt_build_p95_ms",
        prompt_p95,
        float(l_thresh.get("max_prompt_build_p95_ms", 10.0)),
    )
    add_max_check(
        "parse_validate_p95_ms",
        parse_p95,
        float(l_thresh.get("max_parse_validate_p95_ms", 10.0)),
    )

    all_passed = all(c.passed for c in checks)
    return GateReport(
        gate_name=gate_name,
        model_profile=metrics.model_profile,
        passed=all_passed,
        checks=checks,
    )
