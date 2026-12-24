# Technical Case Study Template: Distilling a Frontier LLM into a 1.5B LoRA Student Served on vLLM

> **Instructions:** Replace `{placeholders}` with your measured numbers from `data/artifacts/eval_report.json`, `data/artifacts/ablation_report.json`, and `data/artifacts/benchmark_report.json` after executing the live GPU + Teacher API runbook in `README.md`.

---

## Executive Summary

Frontier LLMs (`{teacher_model_name}`) achieve strong zero-shot accuracy (`{teacher_macro_f1}` overall macro-F1, `{teacher_exact_match_pct}%` 6-field exact match) on B2B SaaS support-ticket triage into structured JSON, but incur **`{teacher_p95_ms}` ms p95 latency** and **`${teacher_cost_per_1k}` per 1,000 requests** (`~{teacher_mean_prompt_tokens}` prompt tokens per request). Conversely, deploying an off-the-shelf 1.5B open model (`Qwen/Qwen2.5-1.5B-Instruct`) in zero-shot mode results in `{base_zs_schema_fail_pct}%` JSON schema failures and a `{base_zs_f1_drop}` drop in macro-F1 (`{base_zs_macro_f1}`).

In **Distill & Serve**, I built an end-to-end distillation, evaluation, and serving system that:
1. Generates synthetic support tickets labeled by `{teacher_model_name}` and filters them through a **6-stage quality and decontamination pipeline** (`{filter_acceptance_rate_pct}%` acceptance rate, `0` gold-set overlap).
2. Fine-tunes `Qwen/Qwen2.5-1.5B-Instruct` with **LoRA (`r=16, alpha=32`)** via `PEFT` and `TRL SFTTrainer` (`18.46M` trainable parameters, `1.20%` of base weights), compressing the system prompt by **`{prompt_token_reduction_pct}%`** (`{teacher_mean_prompt_tokens}` -> `{student_mean_prompt_tokens}` tokens).
3. Merges and quantizes the student to **4-bit AWQ (`g128`, `0.98 GB` VRAM)** and serves it on **vLLM** with `outlines` **guided JSON schema decoding** (`guided_json`) behind a resilient inference gateway with automatic teacher fallback.
4. Recovers **`{awq_vs_teacher_f1_retention_pct}%`** of the frontier teacher's macro-F1 (`{awq_macro_f1}` vs. `{teacher_macro_f1}`, lifting zero-shot base F1 by **`+{awq_f1_lift_over_base}`**), achieves **`{awq_schema_compliance_pct}%` JSON schema compliance**, cuts p95 latency by **`{latency_speedup_x}x`** (`{teacher_p95_ms}` ms -> `{awq_p95_ms}` ms), and reduces inference cost by **`{cost_reduction_x}x`** (`${teacher_cost_per_1k}` -> `${awq_cost_per_1k}` per 1k requests on `{gpu_instance_type}`).

---

## 1. Problem Formulation & Why Narrow-Task Distillation Wins

Support-ticket triage at high-volume B2B SaaS platforms requires mapping noisy text (stack traces, HTTP 503/429 logs, SAML errors, invoice disputes) plus metadata (`customer_tier`, `channel`) into a strict 7-field JSON payload (`TriagePrediction`):
- `category` (8 classes)
- `urgency` (`p0_critical` to `p3_low`)
- `routing_team` (8 engineering/ops queues)
- `sentiment` (4 classes)
- `requires_escalation` (boolean paging flag)
- `affected_component` (8 platform subsystems)
- `summary_rationale` (concise 1-sentence routing summary)

### Why Not Just Prompt the Base 1.5B Model?
Our baseline ablations on `Qwen/Qwen2.5-1.5B-Instruct` revealed two distinct bottlenecks:
1. **Zero-Shot Prompting (`base-1.5b-zeroshot`):** Achieved only `{base_zs_schema_pct}%` schema compliance (frequently wrapping JSON in markdown fences or inventing enum labels like `"urgent"`) and `{base_zs_macro_f1}` macro-F1 (`{base_zs_exact_match_pct}%` 6-head exact match).
2. **3-Shot In-Context Prompting (`base-1.5b-fewshot`):** Improved macro-F1 to `{base_fs_macro_f1}`, but doubled prompt length to `{base_fs_prompt_tokens}` tokens per call, increasing KV-cache pressure and prefill latency (`{base_fs_p95_ms}` ms p95) while still failing on `{base_fs_exact_match_error_pct}%` of multi-head predictions.

Distillation bakes both the **output JSON schema** and the **domain routing rules** directly into the LoRA adapter weights, allowing inference with a 24-token system prompt (`{student_mean_prompt_tokens}` total prompt tokens).

---

## 2. Synthetic Data Pipeline & 6-Stage Quality Filtering

A common failure mode in synthetic distillation is training on unverified teacher outputs ("garbage in, garbage out") or accidentally leaking evaluation examples into the training set.

I implemented `SyntheticQualityFilter` (`src/distill_serve/pipeline/quality_filter.py`) with 6 explicit gates:
1. **Strict JSON & Pydantic Schema Validation (`extra="forbid"`):** Rejected `{rej_schema_count}` candidates (`{rej_schema_pct}%`).
2. **Input Hygiene & Prompt-Leakage Detection:** Rejected `{rej_hygiene_count}` candidates (`{rej_hygiene_pct}%`).
3. **Domain Business-Rule Consistency:** Enforced operational invariants (e.g., `p0_critical` must set `requires_escalation=true`; `feature_request` cannot page on-call or take `p0/p1` urgency). Rejected `{rej_domain_count}` contradictory teacher labels (`{rej_domain_pct}%`).
4. **Teacher Confidence Threshold (`>= 0.80`):** Rejected `{rej_conf_count}` ambiguous candidates (`{rej_conf_pct}%`).
5. **Gold-Set Decontamination & Near-Duplicate Filter (`Jaccard < 0.82`):** Computed normalized token-set Jaccard similarity against every held-out gold ticket (`N = {gold_set_size}`) and previously accepted training example, rejecting `{rej_dedup_count}` records (`{rej_dedup_pct}%`) and guaranteeing zero train/eval overlap.
6. **Stratified Class Rebalancing:** Capped per-category examples to maintain balanced representation across all 8 categories (`{accepted_train_count}` train / `{accepted_val_count}` validation examples).

### Ablation: Did Quality Filtering Actually Matter?
Training the exact same LoRA configuration (`r=16, alpha=32`) on **unfiltered** raw synthetic teacher outputs vs. **quality-filtered** synthetic data improved overall macro-F1 by **`+{quality_filter_f1_lift}`** (`{lora_unfilt_macro_f1}` -> `{lora_filt_macro_f1}`) and 6-head exact match by **`+{quality_filter_em_lift_pct}%`** (`{lora_unfilt_em_pct}%` -> `{lora_filt_em_pct}%`), with the largest gain on `urgency` F1 (`{lora_unfilt_urg_f1}` -> `{lora_filt_urg_f1}`).

---

## 3. LoRA Fine-Tuning, AWQ Quantization & vLLM Serving

### LoRA SFT (`PEFT` + `TRL`)
- Targeted all 7 attention and MLP linear projections (`q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj`) with `r=16, lora_alpha=32, lora_dropout=0.05`.
- Trained in `bfloat16` for `{num_train_epochs}` epochs (`lr=2e-4`, cosine schedule) in `{training_wall_clock_minutes}` minutes on `{gpu_hardware_used}`.

### Post-Training Quantization (`AWQ INT4`)
- Merged LoRA adapters into base weights and ran activation-aware quantization (`w_bit=4, q_group_size=128, GEMM`) calibrated on `128` filtered SFT examples.
- Compressed model VRAM footprint by **`3.15x`** (`3.09 GB` FP16 -> `0.98 GB` AWQ INT4) while retaining `{awq_vs_fp16_f1_retention_pct}%` of FP16 LoRA macro-F1 (`{awq_macro_f1}` vs `{lora_filt_macro_f1}`).

### Defense-in-Depth Serving Architecture
In production (`configs/vllm_serve.yaml` + `src/distill_serve/serving/service.py`), we combine two reliability layers:
1. **vLLM Guided Decoding (`guided_json`):** Constrains token sampling at inference time to `TriagePrediction.model_json_schema()` via the `outlines` FSM backend.
2. **Gateway Schema Verification + Teacher Fallback:** `TriageInferenceService` traces latency across every step (`prompt_build_ms`, `inference_ms`, `parse_validate_ms`, `db_log_ms`). If a response ever violates schema validation, the gateway transparently falls back to `{teacher_model_name}` and logs the incident to SQLite/Postgres telemetry.

---

## 4. Engineering Rigor: Offline Determinism & CI Regression Gate

To ensure the repository is testable in CI without GPU runners or live API keys:
- Every external dependency (`LLMClientProtocol`, `DatabaseProtocol`, `ModelTrainerProtocol`, `ModelQuantizerProtocol`) has a deterministic offline stub.
- GitHub Actions CI runs `distill-serve eval --check-gate`, enforcing `configs/ci_gate_thresholds.yaml` (minimum JSON validity, schema compliance, per-head macro-F1, lift over zero-shot base, maximum drop vs. teacher, and p95 step latency ceilings). Any regression fails the build with exit code `1`.
