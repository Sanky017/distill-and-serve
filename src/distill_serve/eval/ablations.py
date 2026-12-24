"""Ablation study runner quantifying the impact of prompting, LoRA SFT, quality filtering, and AWQ."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from distill_serve.eval.harness import EvaluationHarness
from distill_serve.models.clients import get_model_client
from distill_serve.schemas import EvaluationMetrics, LabeledTicketExample

DEFAULT_ABLATION_PROFILES = (
    "teacher-frontier-stub",
    "base-1.5b-zeroshot-stub",
    "base-1.5b-fewshot-stub",
    "student-lora-unfiltered-stub",
    "student-lora-filtered-stub",
    "student-lora-awq-int4-stub",
)


def run_ablation_suite(
    gold_examples: Sequence[LabeledTicketExample],
    profiles: Sequence[str] = DEFAULT_ABLATION_PROFILES,
    output_json_path: str | Path | None = None,
) -> dict[str, Any]:
    """Run evaluation across all ablation profiles and compute component attributions."""
    harness = EvaluationHarness()
    results_by_profile: dict[str, EvaluationMetrics] = {}

    for prof in profiles:
        client = get_model_client(prof)
        metrics = harness.evaluate(client, gold_examples)
        results_by_profile[prof] = metrics

    # Compute key ablation deltas when standard profiles are present
    attributions: dict[str, Any] = {}
    if (
        "base-1.5b-zeroshot-stub" in results_by_profile
        and "base-1.5b-fewshot-stub" in results_by_profile
    ):
        zs = results_by_profile["base-1.5b-zeroshot-stub"]
        fs = results_by_profile["base-1.5b-fewshot-stub"]
        attributions["fewshot_over_zeroshot"] = {
            "delta_overall_macro_f1": round(fs.overall_macro_f1 - zs.overall_macro_f1, 4),
            "delta_exact_match_rate": round(fs.exact_match_rate - zs.exact_match_rate, 4),
            "delta_schema_compliance_rate": round(
                fs.schema_compliance_rate - zs.schema_compliance_rate, 4
            ),
        }

    if (
        "student-lora-unfiltered-stub" in results_by_profile
        and "student-lora-filtered-stub" in results_by_profile
    ):
        unfilt = results_by_profile["student-lora-unfiltered-stub"]
        filt = results_by_profile["student-lora-filtered-stub"]
        attributions["quality_filter_over_unfiltered_lora"] = {
            "delta_overall_macro_f1": round(
                filt.overall_macro_f1 - unfilt.overall_macro_f1, 4
            ),
            "delta_exact_match_rate": round(
                filt.exact_match_rate - unfilt.exact_match_rate, 4
            ),
            "delta_schema_compliance_rate": round(
                filt.schema_compliance_rate - unfilt.schema_compliance_rate, 4
            ),
        }

    if (
        "student-lora-filtered-stub" in results_by_profile
        and "student-lora-awq-int4-stub" in results_by_profile
    ):
        fp16 = results_by_profile["student-lora-filtered-stub"]
        awq = results_by_profile["student-lora-awq-int4-stub"]
        attributions["awq_int4_vs_fp16_lora"] = {
            "delta_overall_macro_f1": round(
                awq.overall_macro_f1 - fp16.overall_macro_f1, 4
            ),
            "delta_exact_match_rate": round(
                awq.exact_match_rate - fp16.exact_match_rate, 4
            ),
        }

    report = {
        "execution_mode": "OFFLINE_DETERMINISTIC_STUB",
        "honesty_notice": (
            "Ablation study executed against deterministic offline model stubs (`is_synthetic_stub=True`). "
            "See README.md and docs/RESULTS_TABLE_TEMPLATE.md to populate live GPU/API measurements."
        ),
        "gold_set_size": len(gold_examples),
        "profiles": {
            k: v.model_dump(mode="json") for k, v in results_by_profile.items()
        },
        "ablation_attributions": attributions,
    }

    if output_json_path is not None:
        out_path = Path(output_json_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            json.dumps(report, indent=2, sort_keys=True), encoding="utf-8"
        )

    return report
