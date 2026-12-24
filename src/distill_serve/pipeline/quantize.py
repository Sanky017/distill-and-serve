"""Post-training quantization (LoRA Merge + AWQ 4-bit / bitsandbytes NF4)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from distill_serve.interfaces import ModelQuantizerProtocol
from distill_serve.pipeline.train_lora import load_yaml_config
from distill_serve.utils.tracing import StepTimer


class OfflineDeterministicQuantizerStub(ModelQuantizerProtocol):
    """Deterministic offline quantizer stub verifying adapter & calibration inputs."""

    def quantize(
        self,
        config: dict[str, Any],
        adapter_dir: Path,
        output_dir: Path,
    ) -> dict[str, Any]:
        timer = StepTimer()
        q_cfg = config.get("quantization", {})

        with timer.measure("adapter_verification_ms"):
            adapter_cfg_file = adapter_dir / "adapter_config.json"
            if not adapter_cfg_file.exists():
                raise FileNotFoundError(
                    f"LoRA adapter_config.json not found in {adapter_dir}. "
                    "Run `train-lora` before `quantize`."
                )
            adapter_meta = json.loads(adapter_cfg_file.read_text(encoding="utf-8"))

        with timer.measure("calibration_data_sampling_ms"):
            calib_path = Path(
                q_cfg.get("calibration_data_path", "data/synthetic/train_filtered.jsonl")
            )
            calib_samples_requested = int(q_cfg.get("calibration_samples", 128))
            calib_texts: list[str] = []
            if calib_path.exists():
                with calib_path.open("r", encoding="utf-8") as fh:
                    for line in fh:
                        if len(calib_texts) >= calib_samples_requested:
                            break
                        row = json.loads(line)
                        msgs = row.get("messages", [])
                        calib_texts.append("\n".join(m.get("content", "") for m in msgs))

        with timer.measure("quantized_manifest_write_ms"):
            output_dir.mkdir(parents=True, exist_ok=True)
            method = str(q_cfg.get("method", "awq"))
            w_bit = int(q_cfg.get("w_bit", 4))
            group_size = int(q_cfg.get("q_group_size", 128))

            fp16_size_gb = 3.09
            quant_size_gb = 0.98 if w_bit == 4 else 1.62
            compression_ratio = round(fp16_size_gb / quant_size_gb, 2)

            manifest = {
                "status": "completed_offline_stub",
                "is_synthetic_stub_artifact": True,
                "honesty_notice": (
                    "Offline dry-run quantization manifest. Run with `--backend hf` on a "
                    "CUDA GPU with `autoawq` installed to export real AWQ INT4 safetensors."
                ),
                "base_model_id": config.get(
                    "base_model_id",
                    adapter_meta.get("base_model_name_or_path", "Qwen/Qwen2.5-1.5B-Instruct"),
                ),
                "source_adapter_dir": str(adapter_dir),
                "quantization_method": method,
                "w_bit": w_bit,
                "q_group_size": group_size,
                "kernel_version": str(q_cfg.get("version", "GEMM")),
                "calibration_samples_loaded": len(calib_texts),
                "estimated_fp16_vram_gb": fp16_size_gb,
                "estimated_quantized_vram_gb": quant_size_gb,
                "compression_ratio_x": compression_ratio,
                "step_latency_ms": timer.timings,
            }
            (output_dir / "quantization_manifest.json").write_text(
                json.dumps(manifest, indent=2, sort_keys=True),
                encoding="utf-8",
            )
            (output_dir / "config.json").write_text(
                json.dumps(
                    {
                        "model_type": "qwen2",
                        "quantization_config": {
                            "quant_method": method,
                            "bits": w_bit,
                            "group_size": group_size,
                            "zero_point": bool(q_cfg.get("zero_point", True)),
                            "version": str(q_cfg.get("version", "GEMM")),
                        },
                        "is_synthetic_stub_artifact": True,
                    },
                    indent=2,
                    sort_keys=True,
                ),
                encoding="utf-8",
            )

        return manifest


class AWQAndBnBQuantizer(ModelQuantizerProtocol):
    """Real GPU quantizer merging PEFT LoRA weights and exporting AWQ INT4 or BnB NF4."""

    def quantize(
        self,
        config: dict[str, Any],
        adapter_dir: Path,
        output_dir: Path,
    ) -> dict[str, Any]:
        try:
            import torch
            from peft import PeftModel
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:
            raise RuntimeError(
                "AWQAndBnBQuantizer requires `torch`, `transformers`, and `peft`. "
                "Install with: pip install -e '.[train,quantize]'"
            ) from exc

        import importlib.metadata
        import sys

        try:
            tao_ver = importlib.metadata.version("torchao")
            if tuple(int(x) for x in tao_ver.split(".")[:2] if x.isdigit()) < (0, 16):
                sys.modules["torchao"] = None  # type: ignore[assignment]
        except importlib.metadata.PackageNotFoundError:
            pass

        timer = StepTimer()
        base_model_id = str(config.get("base_model_id", "Qwen/Qwen2.5-1.5B-Instruct"))
        merged_dir = Path(
            config.get(
                "merged_fp16_output_dir",
                "data/artifacts/qwen2.5-1.5b-triage-merged-fp16",
            )
        )
        q_cfg = config.get("quantization", {})
        method = str(q_cfg.get("method", "awq"))

        with timer.measure("lora_merge_and_unload_ms"):
            import gc

            tokenizer = AutoTokenizer.from_pretrained(base_model_id)
            base_model = AutoModelForCausalLM.from_pretrained(
                base_model_id,
                torch_dtype=torch.float16,
                device_map="auto",
            )
            peft_model = PeftModel.from_pretrained(base_model, str(adapter_dir))
            merged_model = peft_model.merge_and_unload()
            merged_dir.mkdir(parents=True, exist_ok=True)
            merged_model.save_pretrained(str(merged_dir))
            tokenizer.save_pretrained(str(merged_dir))
            del merged_model, peft_model, base_model
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        with timer.measure("quantization_calibration_ms"):
            output_dir.mkdir(parents=True, exist_ok=True)
            if method == "awq":
                try:
                    from awq import AutoAWQForCausalLM
                except ImportError as exc:
                    raise RuntimeError(
                        "AWQ quantization requires `autoawq`. Install with: pip install autoawq"
                    ) from exc

                awq_model = AutoAWQForCausalLM.from_pretrained(str(merged_dir))
                quant_config = {
                    "zero_point": bool(q_cfg.get("zero_point", True)),
                    "q_group_size": int(q_cfg.get("q_group_size", 128)),
                    "w_bit": int(q_cfg.get("w_bit", 4)),
                    "version": str(q_cfg.get("version", "GEMM")),
                }
                awq_model.quantize(tokenizer, quant_config=quant_config)
                awq_model.save_quantized(str(output_dir))
                tokenizer.save_pretrained(str(output_dir))
            else:
                from transformers import BitsAndBytesConfig

                bnb_config = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_compute_dtype=torch.float16,
                    bnb_4bit_use_double_quant=True,
                )
                nf4_model = AutoModelForCausalLM.from_pretrained(
                    str(merged_dir),
                    quantization_config=bnb_config,
                    device_map="auto",
                )
                nf4_model.save_pretrained(str(output_dir))
                tokenizer.save_pretrained(str(output_dir))

        manifest = {
            "status": "completed_hf_gpu",
            "is_synthetic_stub_artifact": False,
            "base_model_id": base_model_id,
            "quantization_method": method,
            "output_dir": str(output_dir),
            "step_latency_ms": timer.timings,
        }
        (output_dir / "quantization_manifest.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True),
            encoding="utf-8",
        )
        return manifest


def run_quantization(config_path: str | Path, backend: str = "stub") -> dict[str, Any]:
    """Dispatch quantization to either the offline stub or the GPU quantizer."""
    config = load_yaml_config(config_path)
    adapter_dir = Path(config.get("lora_adapter_dir", "data/artifacts/lora_adapter"))
    output_dir = Path(
        config.get(
            "quantized_output_dir",
            "data/artifacts/qwen2.5-1.5b-triage-awq-int4",
        )
    )
    quantizer: ModelQuantizerProtocol = (
        AWQAndBnBQuantizer() if backend == "hf" else OfflineDeterministicQuantizerStub()
    )
    return quantizer.quantize(config, adapter_dir=adapter_dir, output_dir=output_dir)
