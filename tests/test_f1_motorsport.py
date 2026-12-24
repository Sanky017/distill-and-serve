"""Unit tests for the Formula 1 / Motorsport Pit-Wall Triage domain pack."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from distill_serve.f1_motorsport import (
    F1TriagePrediction,
    run_f1_pitwall_demo,
)


def test_f1_motorsport_demo_and_schema(tmp_path: Path) -> None:
    gold_file = tmp_path / "f1_gold.jsonl"
    report = run_f1_pitwall_demo(out_gold_path=gold_file)

    assert gold_file.exists()
    assert report["domain"] == "formula_1_motorsport_pitwall_triage"
    assert report["is_synthetic_stub"] is True
    assert report["num_events_triaged"] == 8
    assert report["schema_compliance_rate"] == 1.0

    # Verify strict schema rejects hallucinated keys
    with pytest.raises(ValidationError):
        F1TriagePrediction.model_validate(
            {
                "category": "power_unit_and_ers",
                "urgency": "box_this_lap_p0",
                "routing_group": "power_unit_systems",
                "driver_tone": "panicked_urgent",
                "pit_stop_required": True,
                "car_subsystem": "mgu_k_ers",
                "pitwall_call_summary": "Box immediately for MGU-K reset.",
                "extra_forbidden_field": "invalid",
            }
        )
