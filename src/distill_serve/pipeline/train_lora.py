"""LoRA Supervised Fine-Tuning (PEFT + TRL) with deterministic offline stub & HF GPU backend."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import yaml

from distill_serve.interfaces import ModelTrainerProtocol
from distill_serve.utils.tracing import StepTimer


def load_yaml_config(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def _load_and_validate_chatml_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(f"SFT dataset file not found: {path}")
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for idx, line in enumerate(fh, start=1):
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            messages = obj.get("messages")
            if not isinstance(messages, list) or len(messages) < 3:
                raise ValueError(f"Invalid ChatML messages at {path}:{idx}")
            records.append(obj)
    return records


class OfflineDeterministicTrainerStub(ModelTrainerProtocol):
    """Deterministic offline trainer stub that validates ChatML data and emits adapter metadata.

    Explicitly marks output manifests with `"is_synthetic_stub_artifact": true` so offline
    dry-run outputs are never mistaken for GPU-trained checkpoints.
    """

    def train(
        self,
        config: dict[str, Any],
        train_path: Path,
        val_path: Path,
        output_dir: Path,
    ) -> dict[str, Any]:
        timer = StepTimer()

        with timer.measure("dataset_validation_ms"):
            train_records = _load_and_validate_chatml_jsonl(train_path)
            val_records = _load_and_validate_chatml_jsonl(val_path)

        with timer.measure("parameter_accounting_ms"):
            lora_cfg = config.get("lora", {})
            rank = int(lora_cfg.get("r", 16))
            alpha = int(lora_cfg.get("lora_alpha", 32))
            target_modules = list(
                lora_cfg.get(
                    "target_modules",
                    [
                        "q_proj",
                        "k_proj",
                        "v_proj",
                        "o_proj",
                        "gate_proj",
                        "up_proj",
                        "down_proj",
                    ],
                )
            )
            # Qwen2.5-1.5B has 28 layers, hidden_size=1536, kv_dim=256, intermediate_size=8960
            # Per layer with all 7 target modules, (in_features + out_features) = 41,216
            trainable_params = rank * 28 * 41216 * len(target_modules) // 7
            base_params = 1_543_714_304
            trainable_pct = round((trainable_params / base_params) * 100.0, 4)

        with timer.measure("artifact_write_ms"):
            output_dir.mkdir(parents=True, exist_ok=True)
            adapter_config = {
                "base_model_name_or_path": config.get("model", {}).get(
                    "base_model_id", "Qwen/Qwen2.5-1.5B-Instruct"
                ),
                "peft_type": "LORA",
                "task_type": lora_cfg.get("task_type", "CAUSAL_LM"),
                "r": rank,
                "lora_alpha": alpha,
                "lora_dropout": float(lora_cfg.get("lora_dropout", 0.05)),
                "target_modules": target_modules,
                "bias": lora_cfg.get("bias", "none"),
            }
            (output_dir / "adapter_config.json").write_text(
                json.dumps(adapter_config, indent=2, sort_keys=True),
                encoding="utf-8",
            )

            manifest = {
                "status": "completed_offline_stub",
                "is_synthetic_stub_artifact": True,
                "honesty_notice": (
                    "Offline dry-run verification artifact. Run with `--backend hf` on a "
                    "CUDA GPU to produce real LoRA safetensors weights."
                ),
                "base_model_id": adapter_config["base_model_name_or_path"],
                "train_samples": len(train_records),
                "val_samples": len(val_records),
                "lora_rank": rank,
                "lora_alpha": alpha,
                "target_modules": target_modules,
                "base_parameters": base_params,
                "trainable_parameters": trainable_params,
                "trainable_percent": trainable_pct,
                "step_latency_ms": timer.timings,
            }
            (output_dir / "training_manifest.json").write_text(
                json.dumps(manifest, indent=2, sort_keys=True),
                encoding="utf-8",
            )

        return manifest


class HuggingFacePEFTTrainer(ModelTrainerProtocol):
    """Real GPU LoRA fine-tuning implementation using transformers, peft, and trl.SFTTrainer."""

    def train(
        self,
        config: dict[str, Any],
        train_path: Path,
        val_path: Path,
        output_dir: Path,
    ) -> dict[str, Any]:
        import inspect

        try:
            import torch
            from datasets import load_dataset
            from peft import LoraConfig
            from transformers import AutoModelForCausalLM, AutoTokenizer
            from trl import SFTConfig, SFTTrainer
        except ImportError as exc:
            raise RuntimeError(
                "HuggingFacePEFTTrainer requires optional training dependencies. "
                "Install with: pip install -e '.[train]'"
            ) from exc

        # Guard against Google Colab's pre-installed legacy torchao (<0.16.0) conflicting with PEFT
        import importlib.metadata
        import sys

        try:
            tao_ver = importlib.metadata.version("torchao")
            if tuple(int(x) for x in tao_ver.split(".")[:2] if x.isdigit()) < (0, 16):
                sys.modules["torchao"] = None  # type: ignore[assignment]
        except importlib.metadata.PackageNotFoundError:
            pass

        timer = StepTimer()
        model_cfg = config.get("model", {})
        lora_cfg = config.get("lora", {})
        train_cfg = config.get("training", {})
        data_cfg = config.get("data", {})

        base_model_id = model_cfg.get("base_model_id", "Qwen/Qwen2.5-1.5B-Instruct")

        with timer.measure("dataset_load_ms"):
            dataset = load_dataset(
                "json",
                data_files={"train": str(train_path), "validation": str(val_path)},
            )
            # Keep only the ChatML `messages` column for clean SFTTrainer formatting
            for split_name in list(dataset.keys()):
                if "messages" in dataset[split_name].column_names:
                    dataset[split_name] = dataset[split_name].select_columns(["messages"])

        with timer.measure("model_and_tokenizer_init_ms"):
            has_sm80_plus = bool(
                torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 8
            )
            if torch.cuda.is_available() and not has_sm80_plus:
                try:
                    import trl.kernels.chunked_logprob as clp

                    clp._MM_OUT_DTYPE = False
                except Exception:
                    pass

            use_bf16 = bool(train_cfg.get("bf16", True)) and has_sm80_plus
            use_fp16 = bool(torch.cuda.is_available() and not use_bf16)
            dtype = torch.bfloat16 if use_bf16 else torch.float16

            tokenizer = AutoTokenizer.from_pretrained(base_model_id)
            if tokenizer.pad_token is None:
                tokenizer.pad_token = tokenizer.eos_token

            model = AutoModelForCausalLM.from_pretrained(
                base_model_id,
                torch_dtype=dtype,
                attn_implementation=model_cfg.get("attn_implementation", "sdpa"),
                device_map="auto",
            )

            peft_config = LoraConfig(
                r=int(lora_cfg.get("r", 16)),
                lora_alpha=int(lora_cfg.get("lora_alpha", 32)),
                lora_dropout=float(lora_cfg.get("lora_dropout", 0.05)),
                bias=str(lora_cfg.get("bias", "none")),
                task_type=str(lora_cfg.get("task_type", "CAUSAL_LM")),
                target_modules=list(lora_cfg.get("target_modules", ["q_proj", "v_proj"])),
            )

        with timer.measure("sft_training_loop_ms"):
            sft_sig_params = set(inspect.signature(SFTConfig.__init__).parameters.keys())
            candidate_sft_kwargs: dict[str, Any] = {
                "output_dir": str(output_dir),
                "num_train_epochs": float(train_cfg.get("num_train_epochs", 3)),
                "per_device_train_batch_size": int(
                    train_cfg.get("per_device_train_batch_size", 4)
                ),
                "per_device_eval_batch_size": int(
                    train_cfg.get("per_device_eval_batch_size", 4)
                ),
                "gradient_accumulation_steps": int(
                    train_cfg.get("gradient_accumulation_steps", 4)
                ),
                "learning_rate": float(train_cfg.get("learning_rate", 2e-4)),
                "weight_decay": float(train_cfg.get("weight_decay", 0.01)),
                "warmup_steps": int(train_cfg.get("warmup_steps", 5)),
                "lr_scheduler_type": str(train_cfg.get("lr_scheduler_type", "cosine")),
                "logging_steps": int(train_cfg.get("logging_steps", 10)),
                "eval_strategy": str(train_cfg.get("eval_strategy", "steps")),
                "eval_steps": int(train_cfg.get("eval_steps", 25)),
                "save_strategy": str(train_cfg.get("save_strategy", "steps")),
                "save_steps": int(train_cfg.get("save_steps", 50)),
                "bf16": use_bf16,
                "fp16": use_fp16,
                "gradient_checkpointing": bool(
                    train_cfg.get("gradient_checkpointing", True)
                ),
                "packing": bool(data_cfg.get("packing", False)),
                "report_to": str(train_cfg.get("report_to", "none")),
            }
            max_seq_len = int(data_cfg.get("max_seq_length", 1024))
            if "max_length" in sft_sig_params:
                candidate_sft_kwargs["max_length"] = max_seq_len
            elif "max_seq_length" in sft_sig_params:
                candidate_sft_kwargs["max_seq_length"] = max_seq_len

            filtered_sft_kwargs = {
                k: v for k, v in candidate_sft_kwargs.items() if k in sft_sig_params
            }
            sft_args = SFTConfig(**filtered_sft_kwargs)

            trainer_sig_params = set(
                inspect.signature(SFTTrainer.__init__).parameters.keys()
            )
            trainer_kwargs: dict[str, Any] = {
                "model": model,
                "args": sft_args,
                "train_dataset": dataset["train"],
                "eval_dataset": dataset["validation"],
                "peft_config": peft_config,
            }
            if "processing_class" in trainer_sig_params:
                trainer_kwargs["processing_class"] = tokenizer
            elif "tokenizer" in trainer_sig_params:
                trainer_kwargs["tokenizer"] = tokenizer

            trainer = SFTTrainer(**trainer_kwargs)
            train_result = trainer.train()

        with timer.measure("checkpoint_save_ms"):
            output_dir.mkdir(parents=True, exist_ok=True)
            trainer.model.save_pretrained(str(output_dir))
            tokenizer.save_pretrained(str(output_dir))
            manifest = {
                "status": "completed_hf_gpu",
                "is_synthetic_stub_artifact": False,
                "gpu_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
                "base_model_id": base_model_id,
                "train_loss": float(train_result.training_loss),
                "step_latency_ms": timer.timings,
            }
            (output_dir / "training_manifest.json").write_text(
                json.dumps(manifest, indent=2, sort_keys=True),
                encoding="utf-8",
            )

        return manifest


def run_lora_training(config_path: str | Path, backend: str = "stub") -> dict[str, Any]:
    """Dispatch LoRA SFT training to either the offline stub or HuggingFace GPU trainer."""
    config = load_yaml_config(config_path)
    data_cfg = config.get("data", {})
    train_cfg = config.get("training", {})

    train_path = Path(data_cfg.get("train_jsonl_path", "data/synthetic/train_filtered.jsonl"))
    val_path = Path(data_cfg.get("val_jsonl_path", "data/synthetic/val_filtered.jsonl"))
    output_dir = Path(train_cfg.get("output_dir", "data/artifacts/lora_adapter"))

    trainer: ModelTrainerProtocol = (
        HuggingFacePEFTTrainer() if backend == "hf" else OfflineDeterministicTrainerStub()
    )
    return trainer.train(config, train_path=train_path, val_path=val_path, output_dir=output_dir)
