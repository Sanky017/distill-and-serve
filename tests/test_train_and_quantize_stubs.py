"""Unit tests for LoRA training and AWQ quantization offline stubs."""

from __future__ import annotations

from pathlib import Path

from distill_serve.models.clients import get_model_client
from distill_serve.pipeline.gold_dataset import build_curated_gold_dataset
from distill_serve.pipeline.quality_filter import SyntheticQualityFilter
from distill_serve.pipeline.quantize import OfflineDeterministicQuantizerStub
from distill_serve.pipeline.synthetic_gen import SyntheticDataGenerator
from distill_serve.pipeline.train_lora import (
    OfflineDeterministicTrainerStub,
    load_yaml_config,
)


def test_offline_lora_trainer_and_quantizer_end_to_end(tmp_path: Path) -> None:
    gold = build_curated_gold_dataset()
    teacher = get_model_client("teacher-frontier-stub")
    raw_records, _ = SyntheticDataGenerator(teacher).generate_raw_candidates(count=60)

    train_jsonl = tmp_path / "train.jsonl"
    val_jsonl = tmp_path / "val.jsonl"
    SyntheticQualityFilter().filter_candidates(
        raw_records=raw_records,
        gold_examples=gold,
        train_out_path=train_jsonl,
        val_out_path=val_jsonl,
    )

    lora_cfg = load_yaml_config("configs/lora_train.yaml")
    adapter_dir = tmp_path / "lora_adapter"
    trainer = OfflineDeterministicTrainerStub()
    train_manifest = trainer.train(
        config=lora_cfg,
        train_path=train_jsonl,
        val_path=val_jsonl,
        output_dir=adapter_dir,
    )

    assert train_manifest["is_synthetic_stub_artifact"] is True
    assert train_manifest["lora_rank"] == 16
    assert train_manifest["trainable_parameters"] == 18_464_768
    assert (adapter_dir / "adapter_config.json").exists()
    assert (adapter_dir / "training_manifest.json").exists()

    quant_cfg = load_yaml_config("configs/quantize_awq.yaml")
    quant_cfg["quantization"]["calibration_data_path"] = str(train_jsonl)
    quant_dir = tmp_path / "quantized_awq"
    quantizer = OfflineDeterministicQuantizerStub()
    q_manifest = quantizer.quantize(
        config=quant_cfg,
        adapter_dir=adapter_dir,
        output_dir=quant_dir,
    )

    assert q_manifest["is_synthetic_stub_artifact"] is True
    assert q_manifest["quantization_method"] == "awq"
    assert q_manifest["w_bit"] == 4
    assert q_manifest["compression_ratio_x"] > 3.0
    assert (quant_dir / "quantization_manifest.json").exists()
    assert (quant_dir / "config.json").exists()
