"""Unit tests for SyntheticDataGenerator and 6-Stage SyntheticQualityFilter."""

from __future__ import annotations

from pathlib import Path

from distill_serve.models.clients import get_model_client
from distill_serve.pipeline.gold_dataset import build_curated_gold_dataset
from distill_serve.pipeline.quality_filter import (
    SyntheticQualityFilter,
    _tokenize_for_jaccard,
    jaccard_similarity,
)
from distill_serve.pipeline.synthetic_gen import SyntheticDataGenerator


def test_gold_dataset_size_and_synthetic_provenance() -> None:
    gold = build_curated_gold_dataset()
    assert len(gold) == 60
    assert all(ex.synthetic is True for ex in gold)
    assert all(ex.ticket.synthetic is True for ex in gold)
    assert all(ex.data_origin == "synthetic_gold_curated_v1" for ex in gold)


def test_quality_filter_rejects_all_defect_classes_and_prevents_gold_leakage(
    tmp_path: Path,
) -> None:
    gold = build_curated_gold_dataset()
    teacher = get_model_client("teacher-frontier-stub")
    gen = SyntheticDataGenerator(teacher)

    raw_records, timings = gen.generate_raw_candidates(
        count=120,
        output_jsonl_path=tmp_path / "raw.jsonl",
    )
    assert len(raw_records) == 120
    assert timings["teacher_generation_total_ms"] >= 0.0

    qfilter = SyntheticQualityFilter(max_per_category=25)
    train_split, val_split, report = qfilter.filter_candidates(
        raw_records=raw_records,
        gold_examples=gold,
        train_out_path=tmp_path / "train.jsonl",
        val_out_path=tmp_path / "val.jsonl",
        report_out_path=tmp_path / "report.json",
    )

    # Every injected defect class must be caught
    assert report.rejected_invalid_json_or_schema > 0
    assert report.rejected_input_hygiene_or_length > 0
    assert report.rejected_domain_inconsistency > 0
    assert report.rejected_low_teacher_confidence > 0
    assert report.rejected_gold_leakage_or_near_duplicate > 0
    assert report.total_accepted == len(train_split) + len(val_split)
    assert len(train_split) > 40
    assert len(val_split) >= 8

    # Verify zero contamination against gold set
    gold_token_sets = [
        _tokenize_for_jaccard(f"{g.ticket.subject} {g.ticket.body}") for g in gold
    ]
    for ex in train_split + val_split:
        ex_tokens = _tokenize_for_jaccard(f"{ex.ticket.subject} {ex.ticket.body}")
        max_sim = max(jaccard_similarity(ex_tokens, gt) for gt in gold_token_sets)
        assert max_sim < qfilter.max_jaccard_similarity
