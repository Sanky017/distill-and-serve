# Resume Bullets Template — Distill & Serve Portfolio Project

> **Instructions:** Select 2–4 bullets below depending on the target role (AI Engineer, ML Systems / Inference Engineer, or Applied LLM Engineer) and replace `{placeholders}` with your measured numbers from `data/artifacts/eval_report.json` and `data/artifacts/benchmark_report.json`. Never list unmeasured or synthetic stub numbers on your resume.

---

## Option A: High-Impact 3-Bullet Project Block (Recommended for AI Engineer Roles)

**Distill & Serve — Frontier-to-1.5B LLM Distillation & vLLM Inference Pipeline** | *Python, PyTorch, PEFT/LoRA, TRL, AWQ, vLLM, Docker, GitHub Actions*
- **Distilled `{teacher_model_name}` into `Qwen2.5-1.5B-Instruct` via LoRA (`r=16, alpha=32`)** for multi-head JSON support-ticket triage, recovering **`{awq_vs_teacher_f1_retention_pct}%` of frontier teacher macro-F1** (`{awq_macro_f1}` vs. `{teacher_macro_f1}`) and improving over the zero-shot 1.5B baseline by **`+{awq_f1_lift_over_base}` macro-F1** (`+{awq_em_lift_over_base_pct}%` 6-field exact match) across a `{gold_set_size}`-example evaluation suite.
- **Engineered a 6-stage synthetic data quality filter and decontamination pipeline** (Pydantic schema validation, domain-rule consistency checks, confidence gating, and token-Jaccard deduplication `< 0.82` against held-out gold data), lifting downstream student LoRA macro-F1 by **`+{quality_filter_f1_lift}`** compared to training on unfiltered teacher outputs.
- **Compressed model memory `3.15x` (`3.09 GB` -> `0.98 GB`) with 4-bit AWQ quantization** and deployed on **vLLM** with `outlines` guided JSON decoding and automatic teacher fallback, achieving **`{awq_schema_compliance_pct}%` schema validity**, reducing **p95 latency by `{latency_speedup_x}x` (`{teacher_p95_ms}` ms -> `{awq_p95_ms}` ms)**, and cutting inference cost by **`{cost_reduction_x}x` (`${teacher_cost_per_1k}` -> `${awq_cost_per_1k}` per 1k requests)**.

---

## Option B: Single-Line Condensed Bullet (For Tight 1-Page Resumes)

- **Distill & Serve (LLM Distillation & Serving):** Distilled `{teacher_model_name}` into a 4-bit AWQ-quantized `Qwen2.5-1.5B` LoRA model (`PEFT`/`TRL`) served on `vLLM` with guided JSON decoding, retaining **`{awq_vs_teacher_f1_retention_pct}%` of teacher macro-F1** (`{awq_macro_f1}`) while reducing p95 latency from **`{teacher_p95_ms}` ms to `{awq_p95_ms}` ms (`{latency_speedup_x}x` faster)** and cost from **`${teacher_cost_per_1k}` to `${awq_cost_per_1k}` / 1k requests (`{cost_reduction_x}x` cheaper)**.

---

## Option C: Role-Specific Emphasis Bullets

### Emphasis 1: Evaluation Harness, Ablations & CI Reliability (SWE Rigor)
- Architected a deterministic, zero-network evaluation harness and GitHub Actions **CI regression gate** behind `Protocol` interfaces, tracing sub-millisecond step latencies (`prompt_build`, `inference`, `parse_validate`, `db_log`) and enforcing automated release gates across 6 ablation profiles (`>= {gate_min_json_valid_pct}%` JSON validity, `>= {gate_min_f1}` macro-F1).

### Emphasis 2: Inference Optimization, Quantization & Unit Economics
- Reduced prompt token overhead by **`{prompt_token_reduction_pct}%`** (`{teacher_mean_prompt_tokens}` -> `{student_mean_prompt_tokens}` tokens/req) by baking complex triage rubrics into LoRA weights (`18.46M` trainable params), and combined 4-bit AWQ quantization with vLLM prefix caching to reach **`{awq_throughput_rps}` req/s** at **`${awq_cost_per_1k}` / 1k requests** on a single `{gpu_instance_type}` GPU.

### Emphasis 3: Data-Centric AI & Synthetic Curation
- Built an automated teacher-student synthetic data pipeline with Jaccard decontamination against held-out gold sets (`0` leaked examples across `{raw_candidate_count}` candidates); proved via controlled ablation that filtering domain-inconsistent teacher labels (`{rej_domain_pct}%` of raw outputs) improved student `urgency` F1 from **`{lora_unfilt_urg_f1}` to `{lora_filt_urg_f1}`**.

### Emphasis 4: Product & Serving Engineering (what makes it a product, not a notebook)
- Shipped the distilled model as a **complete, runnable product surface**: a zero-dependency web console (two domain packs), a 10-endpoint REST API with **OpenAPI 3.1** docs, Prometheus metrics, `/healthz` + `/readyz`, request IDs, optional bearer auth, per-client token-bucket rate limiting, and body-size/concurrency guards — **27 pytest tests** and an **18-surface smoke gate** in CI.
- Closed the **serve → retrain loop**: 👍/👎 (and corrected-JSON) feedback is persisted with request context, exported as ChatML SFT rows (`make export-feedback`), and fed back into the next LoRA run, with the CI regression gate as the only promotion path.
- Found and fixed two production-class defects **using a concurrent load test I wrote**: a shared-`sqlite3` connection corrupting under thread-pool concurrency (`InterfaceError`, 6% of requests) and `socketserver`'s default listen backlog of 5 causing ~1 s TCP stalls — after fixes, **400/400 requests at p95 18.5 ms** in the local (stub-backend) measurement.

> Citing the local load-test numbers is fair **only** if labelled as gateway overhead with the deterministic stub backend (`execution_mode: LOCAL_SANDBOX_STUB`). For model latency, use your own vLLM measurement: `{awq_p95_ms}` ms at `{awq_throughput_rps}` req/s.
