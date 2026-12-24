# Product Status — Distill & Serve

An honest, capability-by-capability audit. **"Complete working prototype" means every item in
*Runs now* is real, tested, and reproducible with `make test`, `make smoke`, and `make demo`.**
Nothing in *Needs hardware/keys* is claimed as measured, and nothing in *Out of scope* is pretended
to exist.

Legend: ✅ verified in this repo/sandbox · ⚠️ implemented, requires GPU/API key/Docker to verify ·
❌ deliberately not built.

---

## 1. Runs now (zero keys, zero GPU, zero network)

| Capability | Evidence |
| :--- | :--- |
| ✅ Web console (2 domain packs, presets, latency waterfall, feedback buttons, ops tab) | `src/distill_serve/serving/console.py`; `scripts/smoke_test.py` "console served" / "console is self-contained" |
| ✅ REST API — single, batch, F1, feedback, logs, domains, schemas, models | `tests/test_gateway_product.py` (12 tests) |
| ✅ OpenAPI 3.1 contract + rendered docs page (no CDN) | `serving/openapi.py`; smoke check "openapi contract" |
| ✅ Strict Pydantic validation with structured 422 errors | `test_validation_errors_are_422_with_structured_details` |
| ✅ Batch endpoint with per-item failure isolation | `test_batch_isolates_per_item_failures` |
| ✅ Optional bearer auth on `/v1/*` | `test_api_key_auth_protects_inference_routes` |
| ✅ Token-bucket rate limiting (per client, burst + refill) | `test_rate_limiter_allows_burst_then_429`, `test_token_bucket_refills_over_time` |
| ✅ In-flight concurrency cap + body-size limit + request IDs | `gateway.py`, `http_app.py` |
| ✅ Prometheus `/metrics` + JSON `/v1/metrics/summary` (p50/p95/p99 per step) | `test_health_readiness_metrics_and_request_ids` |
| ✅ Structured JSON access logs | `gateway._log_access` (stderr, one JSON object per request) |
| ✅ SQLite telemetry that survives concurrent threads | `storage/db.py` (`RLock`, WAL, `synchronous=NORMAL`); load test went from 500s to 0 errors |
| ✅ Feedback capture → ChatML SFT export (`make export-feedback`) | `test_feedback_capture_validation_and_sft_export` |
| ✅ Teacher fallback on malformed student JSON | `test_triage_service_triggers_teacher_fallback_on_malformed_student` |
| ✅ 6-stage synthetic quality filter with decontamination report | `test_quality_filter_rejects_all_defect_classes_and_prevents_gold_leakage` |
| ✅ Eval harness, 6-profile ablations, CI regression gate (exit 1 on regression) | `test_ci_regression_gate_passes_distilled_and_fails_regressed` |
| ✅ Benchmark: quality vs p95 latency vs $/1k requests | `test_benchmark_runner_honesty_tags_and_cost_math` |
| ✅ F1 pit-wall domain pack (schemas, oracle, gold set, UI, API) | `tests/test_f1_motorsport.py`, `test_f1_endpoint_returns_pit_call_and_is_labelled_stub` |
| ✅ Local load test with honesty labels | `data/artifacts/load_test_report.json` (`execution_mode: LOCAL_SANDBOX_STUB`) |

**Test totals:** 27 `pytest` tests green; 18/18 product smoke surfaces green.

---

## 2. Implemented, but needs hardware or credentials (not claimed as measured)

| Capability | Why it can't run here | What exists | How to verify |
| :--- | :--- | :--- | :--- |
| ⚠️ Live teacher generation (`gpt-4o-2024-08-06`) | Needs `TEACHER_API_KEY` + outbound network | `OpenAICompatibleTeacherClient` with retries/timeouts, prompt builders, JSON-mode request | Step 3 of the README runbook |
| ⚠️ Real LoRA SFT on GPU | Needs CUDA GPU | `HuggingFacePEFTTrainer`; **Tesla T4 run verified in a real Colab session** — loss `1.6117 → 0.8344`, token accuracy `80.91%`, `142.4 s` | `make train-lora BACKEND=hf` |
| ⚠️ Real 4-bit quantization | Needs GPU | `AWQAndBnBQuantizer`; T4 NF4 export measured (`merge 32.2 s`, `quantize 33.8 s`) | `make quantize BACKEND=hf` |
| ⚠️ Live vLLM serving with `guided_json` | Needs GPU + served checkpoint | `VLLMStudentClient`, `configs/vllm_serve.yaml`, compose `gpu` profile | `docker compose --profile gpu up -d` |
| ⚠️ Model-quality metrics (macro-F1, latency) for the real student | Requires the two items above | Harness, gold set, gate thresholds, results-table placeholders | `distill-serve eval --profile live-vllm-student --check-gate` |
| ⚠️ `docker build` / `docker compose up` | No Docker daemon in this sandbox | Multi-stage `Dockerfile` (non-root, healthcheck on `/readyz`), `docker-compose.yml` | `docker build --target gateway -t distill-serve .` |
| ⚠️ Live F1 backend (`F1_BACKEND=vllm`) | Needs a served F1 checkpoint | `F1PitWallService` live path returns HTTP 502 on failure instead of silently faking output | Set `F1_BACKEND=vllm` + `VLLM_F1_SERVED_MODEL_NAME` |

Every one of these is exercised by *contract tests* (the client code paths, error envelopes, and
fallbacks are unit-tested with fakes) — they are simply not measured against real weights.

---

## 3. Deliberately out of scope (a prototype, not a SaaS)

| ❌ Not built | Why, and what a production build would use |
| :--- | :--- |
| Multi-tenant auth / API-key issuance / SSO | Single optional bearer token only; production needs an IdP (OIDC), scoped keys, revocation |
| Postgres + migrations | SQLite is single-node; production needs Postgres with a migration tool and retention policy |
| Horizontal scaling / HA | One in-process gateway; production needs replicas + shared rate-limit state (Redis) + ingress |
| Kubernetes manifests / Helm / autoscaling | Compose only; production needs HPA on queue depth and GPU node pools |
| Distributed tracing (OTel) | Request IDs + structured logs only; production needs spans exported to a collector |
| PII redaction / data residency | Ticket bodies are processed as-is; production needs redaction before logging and per-region storage |
| Billing / quotas / dashboards | Not a commercial product surface |
| Continuous retraining automation | Feedback export is a manual `make` target; production needs a scheduled job + eval gate + promotion |

---

## 4. Known limitations, stated plainly

1. **Offline numbers are stub-vs-stub.** The ablation progression (`0.6826 → 0.9733`) demonstrates that the harness, filter, and gate are wired correctly. It does **not** measure a trained model.
2. **The F1 oracle is rule-based.** In offline mode the F1 pack is a deterministic keyword/policy oracle — useful for exercising the pipeline end-to-end, not evidence of a trained F1 model.
3. **Rate limiting is per-process.** Two gateway replicas would allow double the configured rate.
4. **SQLite is a single writer.** Correct under concurrency thanks to serialization, but throughput-bound; Postgres is the answer beyond a demo.
5. **The console has no authentication of its own.** If `GATEWAY_API_KEY` is set, the UI prompts for the token, but the page itself is public — put it behind your ingress/VPN.
6. **No prompt-injection defence at serving time.** The 6-stage filter screens *training* data for injection hygiene; request-time screening is out of scope here.

---

## 5. If I had one more week

1. Serve the real AWQ checkpoint on a rented L4/A10G, run `eval --profile live-vllm-student`, and replace every `{placeholder}` in `docs/RESULTS_TABLE_TEMPLATE.md` with measured macro-F1 and p95.
2. Add a second gold set written by a human (not the teacher) to measure true agreement with human labels.
3. Swap SQLite for Postgres and move rate limiting to Redis so the gateway can run as >1 replica.
4. Add OTel spans and a Grafana dashboard on the Prometheus metrics already exposed.
5. Automate the flywheel: nightly feedback export → LoRA delta → eval gate → promotion, with the gate as the only path to production.
