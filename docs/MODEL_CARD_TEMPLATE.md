---
language:
  - en
license: mit
library_name: peft
base_model: Qwen/Qwen2.5-1.5B-Instruct
pipeline_tag: text-generation
tags:
  - text-generation
  - text-classification
  - knowledge-distillation
  - lora
  - peft
  - trl
  - sft
  - vllm
  - awq
  - structured-output
  - support-ticket-triage
datasets:
  - custom-synthetic-teacher-distilled
---

# Model Card: `{hf_username}/qwen2.5-1.5b-support-triage-lora`

## Model Summary

`{hf_username}/qwen2.5-1.5b-support-triage-lora` is a parameter-efficient fine-tuned (**LoRA**, `r=16, alpha=32`) version of [`Qwen/Qwen2.5-1.5B-Instruct`](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct) distilled from a frontier teacher LLM (`{teacher_model_name}`, e.g., `gpt-4o-2024-08-06`) for **single-pass B2B SaaS / Cloud Infrastructure Support-Ticket Triage into strict JSON**.

- **Hugging Face Tasks:** `Text Generation` (schema-constrained JSON generation), `Text Classification` (6-head multi-task classification extracted from JSON: `category`, `urgency`, `routing_team`, `sentiment`, `requires_escalation`, `affected_component`).
- **Base Model:** `Qwen/Qwen2.5-1.5B-Instruct` (1.54B parameters)
- **Trainable Parameters (LoRA):** `18,464,768` (`1.20%` of total parameters across `q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj`)
- **Post-Training Quantization:** 4-bit Activation-Aware Weight Quantization (**AWQ INT4**, `g128`, `GEMM` kernel, `~0.98 GB` VRAM footprint)
- **Production Serving Engine:** **vLLM** (`--quantization awq --guided-decoding-backend outlines`) with JSON Schema enforcement (`guided_json`).

---

## Intended Use & Schema

### Input Format
The model expects the compact system prompt and structured user ticket fields:

```text
System:
Triage the support ticket into strict JSON with keys: category, urgency, routing_team, sentiment, requires_escalation, affected_component, summary_rationale.

User:
ticket_id: TKT-1042
customer_tier: enterprise
channel: pager_webhook
subject: PROD DOWN: Kafka ingestion API returning HTTP 503 across us-east-1
body: All event ingestion pipelines in us-east-1 started failing with 503 Service Unavailable at 04:12 UTC. Zero events landing in warehouse.
```

### Output Schema (`TriagePrediction`)
```json
{
  "affected_component": "ingestion_api",
  "category": "data_pipeline_outage",
  "requires_escalation": true,
  "routing_team": "sre_oncall",
  "sentiment": "critical_frustrated",
  "summary_rationale": "Production ingestion API 503 outage in us-east-1 blocking enterprise event flow; page SRE on-call immediately.",
  "urgency": "p0_critical"
}
```

### Out-of-Scope Use
- Open-ended conversational chat or multi-turn customer support replies.
- Domains outside B2B SaaS / Cloud Infrastructure without re-running the synthetic distillation pipeline.

---

## Training Data & 6-Stage Quality Filtering

> **Provenance & Synthetic Data Disclosure:**
> The training split was generated synthetically using `{teacher_model_name}` and filtered through `SyntheticQualityFilter` (`src/distill_serve/pipeline/quality_filter.py`). Every record is explicitly tagged with `"synthetic": true`.

1. **Stage 1 — JSON & Strict Pydantic Schema Validation:** Rejects markdown-wrapped outputs, malformed JSON, Invalid enum values, and extra keys (`extra="forbid"`).
2. **Stage 2 — Input Hygiene & Prompt-Leakage Filter:** Rejects short/truncated bodies (`< 35` chars) and prompt-injection strings.
3. **Stage 3 — Domain Consistency Verification:** Enforces operational invariants (e.g., `p0_critical` must set `requires_escalation=true`; `feature_request` cannot be `p0_critical`/`p1_high` or page on-call; `routing_team` must align with `category`).
4. **Stage 4 — Teacher Confidence Gate:** Rejects examples below `min_teacher_confidence = 0.80`.
5. **Stage 5 — Gold-Set Decontamination & Jaccard Deduplication:** Rejects any candidate whose token-level Jaccard similarity is `>= 0.82` against the held-out gold evaluation set (`data/gold/support_tickets_gold.jsonl`) or prior training examples.
6. **Stage 6 — Class Distribution Rebalancing:** Caps per-category volume to maintain uniform balance across all 8 ticket categories.

- **Raw Teacher Candidates Generated:** `{raw_candidate_count}`
- **Accepted Filtered SFT Dataset Size:** `{filtered_train_count}` train / `{filtered_val_count}` validation (`{filter_acceptance_rate_pct}%` acceptance rate)

---

## Evaluation Results (Held-Out Gold Set, `N = {gold_set_size}`)

> Populate `{placeholders}` below after running `make eval` and `make benchmark` against live GPU/API endpoints.

| Model / Configuration | JSON Valid (%) | Schema Compliant (%) | Overall Macro-F1 | Exact Match (6 Heads) | Teacher Cat. Agreement | p95 Latency (ms) | Cost / 1k Reqs ($) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Frontier Teacher (`{teacher_model_name}`)** | `{teacher_json_valid_pct}%` | `{teacher_schema_pct}%` | `{teacher_macro_f1}` | `{teacher_exact_match}` | `100.0%` | `{teacher_p95_ms}` | `${teacher_cost_1k}` |
| **Base `Qwen2.5-1.5B` (Zero-Shot)** | `{base_zs_json_valid_pct}%` | `{base_zs_schema_pct}%` | `{base_zs_macro_f1}` | `{base_zs_exact_match}` | `{base_zs_teacher_agree}%` | `{base_zs_p95_ms}` | `${base_zs_cost_1k}` |
| **Base `Qwen2.5-1.5B` (3-Shot)** | `{base_fs_json_valid_pct}%` | `{base_fs_schema_pct}%` | `{base_fs_macro_f1}` | `{base_fs_exact_match}` | `{base_fs_teacher_agree}%` | `{base_fs_p95_ms}` | `${base_fs_cost_1k}` |
| **Distilled `1.5B` + LoRA (Unfiltered SFT)** | `{lora_unfilt_json_valid_pct}%` | `{lora_unfilt_schema_pct}%` | `{lora_unfilt_macro_f1}` | `{lora_unfilt_exact_match}` | `{lora_unfilt_teacher_agree}%` | `{lora_unfilt_p95_ms}` | `${lora_unfilt_cost_1k}` |
| **Distilled `1.5B` + LoRA (Filtered SFT, FP16)** | `{lora_filt_json_valid_pct}%` | `{lora_filt_schema_pct}%` | `{lora_filt_macro_f1}` | `{lora_filt_exact_match}` | `{lora_filt_teacher_agree}%` | `{lora_filt_p95_ms}` | `${lora_filt_cost_1k}` |
| **Distilled `1.5B` + LoRA + AWQ INT4 + vLLM Guided JSON** | `{awq_json_valid_pct}%` | `{awq_schema_pct}%` | `{awq_macro_f1}` | `{awq_exact_match}` | `{awq_teacher_agree}%` | `{awq_p95_ms}` | `${awq_cost_1k}` |

---

## Training Hyperparameters

- **Framework:** Hugging Face `transformers` + `peft` + `trl.SFTTrainer`
- **Precision:** `bfloat16`
- **LoRA Config:** `r=16`, `lora_alpha=32`, `lora_dropout=0.05`, `bias="none"`
- **Optimizer:** `adamw_torch`, `lr=2.0e-4`, cosine schedule, `warmup_ratio=0.05`, `weight_decay=0.01`
- **Batch Size:** `per_device_train_batch_size=4`, `gradient_accumulation_steps=4` (effective batch size `16`)
- **Epochs:** `{num_train_epochs}`
- **Hardware Used:** `{gpu_hardware_used}` (training duration: `{training_wall_clock_minutes}` mins)

---

## Limitations, Risks & Mitigations

1. **Multi-Intent Tickets:** When a single ticket combines a billing complaint with a critical SSO outage, single-label `category` classification must pick the highest-severity issue. Mitigation: Our teacher prompt and quality filter prioritize `p0_critical`/`p1_high` operational outages over administrative queries.
2. **Schema Drift / Malformed Output Risk:** Even fine-tuned 1.5B models can occasionally emit invalid tokens under unusual inputs. Mitigation: Production serving uses **vLLM `guided_json` decoding** (`outlines` backend) plus an automatic **Teacher API fallback** in `TriageInferenceService` if schema validation fails.
