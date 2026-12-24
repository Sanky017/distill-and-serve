# Distill & Serve

**A complete, working prototype: frontier-to-1.5B distillation with a production-shaped serving stack.**

[![CI Gate](https://img.shields.io/badge/CI_Gate-Passing-brightgreen)](#)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](#)
[![Tests](https://img.shields.io/badge/pytest-27_passing-brightgreen)](#)
[![HF Tasks](https://img.shields.io/badge/HF_Tasks-Text_Generation_%7C_Text_Classification-orange)](#)

Distill a frontier teacher LLM (`gpt-4o-2024-08-06`) into a **1.5B open model (`Qwen/Qwen2.5-1.5B-Instruct`)** with quality-filtered synthetic data, LoRA SFT (`PEFT` + `TRL`), 4-bit quantization, and vLLM guided-JSON serving — for one narrow task: **B2B SaaS / cloud support-ticket triage into strict JSON**.

It ships as a runnable product, not a notebook:

| Surface | What you get | Status |
| :--- | :--- | :--- |
| **Web console** (`/`) | Zero-dependency dark UI: two domain packs (SaaS tickets + F1 pit wall), one-click presets, per-field results, latency waterfall, 👍/👎 feedback capture, ops tab with live p50/p95 | ✅ runs offline, no key, no GPU |
| **REST API** | `POST /v1/triage`, `/v1/triage/batch`, `/v1/triage/f1`, `POST/GET /v1/feedback`, `/v1/logs`, `/v1/domains`, `/v1/schema`, `/v1/models` | ✅ 18/18 smoke surfaces pass |
| **API contract** | `/openapi.json` (OpenAPI 3.1) + `/docs` reference page, both dependency-free | ✅ |
| **Ops** | `/healthz`, `/readyz`, `/metrics` (Prometheus), `/v1/metrics/summary`, request IDs, structured JSON access logs | ✅ |
| **Safety rails** | Optional bearer auth, token-bucket rate limiting, in-flight concurrency cap, body-size limit, per-item batch isolation | ✅ unit-tested |
| **Data flywheel** | Feedback stored in SQLite → `make export-feedback` emits ChatML SFT rows for the next LoRA run | ✅ |
| **Distillation pipeline** | `generate-data` → `train-lora` → `quantize` → `eval` → `ablations` → `ci-gate` → `benchmark` | ✅ offline (stubs) + real GPU path verified on a Tesla T4 |
| **Containers** | Multi-stage `Dockerfile` (base/test/gateway, non-root) + `docker-compose` with a GPU vLLM profile | ⚠️ written & reviewed, **not built here** (no Docker daemon in this sandbox) |
| **Live model serving** | vLLM client with `guided_json`, teacher fallback, auto-failover on schema failure | ⚠️ needs a GPU + served checkpoint; cannot run in this sandbox |

Full capability-by-capability audit: [`docs/STATUS.md`](docs/STATUS.md).

---

## 1. Run it in 30 seconds (no API key, no GPU, no network)

```bash
make install        # pip install -e .
make demo           # console + API + docs + metrics on http://localhost:8080
```

Then open:

| URL | What it is |
| :--- | :--- |
| `http://localhost:8080/` | **The console** — triage a ticket or an F1 radio message, watch the latency breakdown, click 👍/👎 |
| `http://localhost:8080/docs` | Rendered API reference |
| `http://localhost:8080/openapi.json` | Machine-readable contract (import into Postman) |
| `http://localhost:8080/metrics` | Prometheus exposition |
| `http://localhost:8080/healthz` | Liveness + which backend is actually running |

```bash
make test           # 27 tests, all offline
make smoke          # boots the real server, exercises 18 product surfaces
make load-test      # concurrent load test against a running gateway
```

**Try the API directly:**

```bash
curl -s localhost:8080/v1/triage -H 'Content-Type: application/json' -d '{
  "ticket_id": "TCK-1001", "customer_tier": "enterprise", "channel": "pager_webhook",
  "subject": "Ingestion API returning 503 across all regions",
  "body": "Every call to /v2/ingest returns 503 since 09:12 UTC and orders are not being written."
}' | python3 -m json.tool

curl -s localhost:8080/v1/triage/f1 -H 'Content-Type: application/json' -d '{
  "event_id": "F1-1001", "session_phase": "race_critical", "channel": "driver_radio",
  "lap_number": 34, "subject": "DRIVER RADIO: rear tyres completely gone",
  "body": "Rear tyres are completely gone in Sector 2, huge oversteer. We need to box right now!"
}' | python3 -m json.tool
```

Every response carries `is_synthetic_stub`, so a stub prediction can never be mistaken for model quality.

---

## 2. What "complete working prototype" means here

This is a prototype **in the product sense**, not a sketch: you can run it, click it, call it, rate-limit it, instrument it, and feed its mistakes back into training. It is *not* a finished SaaS product — the deliberate exclusions are listed in [`docs/STATUS.md`](docs/STATUS.md) (multi-tenant auth, Postgres, Kubernetes, SSO, billing, HA/replication).

**Verified in this sandbox (real command output, reproducible):**

| Check | Result |
| :--- | :--- |
| `pytest -q` | **27 passed** (unit + integration + live loopback server) |
| `python3 scripts/smoke_test.py` | **18/18 product surfaces healthy** |
| `scripts/load_test.py` (400 req, 16 workers, SQLite telemetry, stub model) | **400/400 HTTP 200**, p50 **12.3 ms**, p95 **18.5 ms**, p99 **20.7 ms**, ~**1.25k req/s** |
| `make pipeline-offline` | 240 candidates → 171 accepted (145 train / 26 val) → LoRA → 4-bit → eval → ablations → gate → benchmark, all artifacts written |
| Real Google Colab **Tesla T4** GPU run (`--backend hf`) | 30 steps / 127,797 tokens in **142.4 s**; train loss `1.6117 → 0.8344`, val loss `1.2682 → 0.8368`, token accuracy **80.91%**; merge `32.2 s` + NF4 quantize `33.8 s` |

> The load-test numbers above measure **gateway overhead + deterministic stub compute on CPU** — they are *not* model latency. They are labelled `execution_mode: LOCAL_SANDBOX_STUB` inside `data/artifacts/load_test_report.json`. Re-run `make load-test` against a vLLM-backed deployment for real serving latency.

Two real bugs were found and fixed *by* that load test, which is the point of building the surface at all:

1. **SQLite "bad parameter or other API misuse" under concurrency** — one connection shared across HTTP threads. Fixed with an `RLock` around every DB entry point, WAL journaling, and `busy_timeout`.
2. **~1 s stalls and TCP resets.** Two causes: `socketserver`'s default listen backlog of **5** (fixed: `request_queue_size = 128`) and an fsync per telemetry write (fixed: `PRAGMA synchronous=NORMAL` under WAL). p95 dropped from *timeouts* to **18.5 ms**.

---

## 3. System architecture

Every external dependency is isolated behind a `Protocol` in `src/distill_serve/interfaces.py`, with a **deterministic offline stub** and a **production implementation**:

```text
┌──────────────────────────────────────────────────────────────────────────────┐
│                        1. DISTILLATION & SFT PIPELINE                        │
│                                                                              │
│  [Teacher LLMClientProtocol] ──► Raw Synthetic Candidates (teacher_raw.jsonl)│
│                                            │                                 │
│                                            ▼                                 │
│                     [6-Stage SyntheticQualityFilter]                         │
│       (Schema + Hygiene + Domain Rules + Confidence + Gold Decontamination)  │
│                                            │                                 │
│                                            ▼                                 │
│  Filtered ChatML SFT Splits ──► [ModelTrainerProtocol: PEFT LoRA + TRL]      │
│  (train_filtered / val_filtered)           │                                 │
│                                            ▼                                 │
│                               [ModelQuantizerProtocol: Merge + AWQ INT4]     │
└────────────────────────────────────────────┬─────────────────────────────────┘
                                             │
                                             ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│              2. PRODUCT SURFACE  (console · REST · docs · metrics)           │
│                                                                              │
│  Browser ──► GET /            (inlined HTML/CSS/JS, no CDN)                  │
│  Client  ──► POST /v1/triage  ──► [Gateway: auth → rate limit → concurrency] │
│                                        │                                     │
│                                        ▼                                     │
│                            [TriageInferenceService]                          │
│                              ├─► 1. Student vLLM client (guided_json)        │
│                              ├─► 2. Strict Pydantic validation (forbid extra)│
│                              ├─► 3. Auto teacher fallback on schema failure  │
│                              └─► 4. DatabaseProtocol (SQLite / in-memory)    │
│                                        │                                     │
│                              per-step latency: prompt_build / inference /    │
│                              parse_validate / db_log / total_e2e             │
│                                        │                                     │
│                    👍/👎 ──► POST /v1/feedback ──► feedback table            │
│                                        │                                     │
│                          make export-feedback ──► ChatML rows ──► retrain    │
└──────────────────────────────────────────────────────────────────────────────┘
```

| External dependency | Interface | Offline deterministic stub | Live implementation |
| :--- | :--- | :--- | :--- |
| Teacher & student LLMs | `LLMClientProtocol` | `DeterministicOfflineLLMStub` (7 profiles) | `OpenAICompatibleTeacherClient`, `VLLMStudentClient` |
| Telemetry & feedback | `DatabaseProtocol` | `InMemoryDatabaseStub` | `SQLiteDatabase` (WAL, thread-safe) |
| LoRA SFT trainer | `ModelTrainerProtocol` | `OfflineDeterministicTrainerStub` | `HuggingFacePEFTTrainer` (`peft` + `trl.SFTTrainer`) |
| Quantizer | `ModelQuantizerProtocol` | `OfflineDeterministicQuantizerStub` | `AWQAndBnBQuantizer` (`merge_and_unload` + AWQ / NF4) |
| F1 domain model | `F1PitWallService` | `deterministic_f1_oracle_triage` | vLLM + `guided_json` on `F1TriagePrediction` |

---

## 4. Task definition (support triage)

Map noisy tickets (HTTP 503/429 logs, SAML errors, CVE disclosures, invoice disputes) plus metadata (`customer_tier`, `channel`) into a strict 7-field JSON schema (`TriagePrediction`, `extra="forbid"`):

| Field | Classes | Purpose |
| :--- | :--- | :--- |
| `category` | `billing_and_invoicing`, `auth_and_sso`, `api_and_rate_limits`, `data_pipeline_outage`, `security_and_compliance`, `feature_request`, `sdk_and_integration`, `account_management` | Primary classification |
| `urgency` | `p0_critical`, `p1_high`, `p2_medium`, `p3_low` | SLA severity |
| `routing_team` | `sre_oncall`, `iam_security`, `platform_api`, `data_eng`, `billing_ops`, `product_triage`, `customer_success`, `solutions_eng` | Target queue |
| `sentiment` | `critical_frustrated`, `negative`, `neutral`, `positive` | Customer tone |
| `requires_escalation` | `bool` | Immediate paging trigger |
| `affected_component` | `auth_service`, `ingestion_api`, `webhook_dispatcher`, `billing_engine`, `terraform_provider`, `dashboard_ui`, `audit_logs`, `none` | Impacted subsystem |
| `summary_rationale` | `str` (12–240 chars) | One-sentence rationale |

HF tasks: **Text Generation** (schema-constrained causal LM output) and **Text Classification** (6 heads scored by per-field macro-F1 and all-head exact match).

---

## 5. Honesty & provenance disclosure

1. **Synthetic data is labelled synthetic.** All 60 gold tickets and every synthetic split carry `"synthetic": true` plus an explicit `data_origin`. The 8 F1 gold scenarios are likewise tagged `synthetic_f1_motorsport_gold_v1`.
2. **Stub output is labelled at every layer** — in the console banner, in every API response (`is_synthetic_stub`), in the DB rows, in the metrics gauge, and in the benchmark/load-test reports (`execution_mode`).
3. **No invented numbers.** Anything not measured uses `{placeholders}` in `docs/RESULTS_TABLE_TEMPLATE.md`, `docs/MODEL_CARD_TEMPLATE.md`, `docs/WRITEUP_TEMPLATE.md`, and `docs/RESUME_BULLETS.md`.
4. **Offline eval numbers are stub-vs-stub**, not model quality. The 6-profile ablation (`teacher 0.9750 → base zero-shot 0.6826 → few-shot 0.8081 → LoRA-unfiltered 0.8835 → LoRA-filtered 0.9733 → AWQ-INT4 0.9517`) exists to prove the *harness, filtering effect, and gate wiring*, not the student's real ability.
5. **What is genuinely measured:** the Tesla T4 GPU training/quantization telemetry (loss, token accuracy, wall-clock), the 6-stage filter's rejection counts, the test suite, the smoke suite, and the local gateway load test.
6. **What cannot be executed here:** live teacher API calls (needs a key), live vLLM inference and p95 model latency (needs a GPU), `docker build` (no daemon), and any GPU-quantized checkpoint quality evaluation.

---

## 6. Formula 1 / Motorsport pit-wall triage (`distill-serve f1-demo`)

A pit wall ingests three noisy, sub-second streams: **driver team radio**, **FIA race control**, and **ECU / CAN-bus telemetry alerts**. A frontier cloud API at `~1,200–1,800 ms` p95 over circuit WAN is hopeless when the car is 3.5 s from the pit-entry line under a Safety Car, and it cannot run air-gapped in the garage rack. A 4-bit `Qwen2.5-1.5B` LoRA student (**~0.98 GB**) served locally with `guided_json` turns every message into a strict 7-field `F1TriagePrediction`:

- `category`: `power_unit_and_ers` | `tyre_and_pit_strategy` | `aero_and_chassis_damage` | `hydraulics_and_gearbox` | `fia_stewards_and_penalties` | `weather_and_track_state` | `driver_comfort_and_controls` | `post_session_scrutineering`
- `urgency`: `box_this_lap_p0` | `within_3_laps_p1` | `stint_management_p2` | `post_session_p3`
- `routing_group`: `race_strategy_pitwall` | `power_unit_systems` | `trackside_aero_chassis` | `hydraulics_transmission` | `sporting_director_fia` | `tyre_performance_group` | `chief_mechanic_pitcrew` | `race_engineer_driver`
- `driver_tone`: `panicked_urgent` | `frustrated` | `focused_calm` | `confident_positive`
- `pit_stop_required`: `bool` (alerts the pit crew)
- `car_subsystem`: `mgu_k_ers` | `ice_turbo` | `tyre_compound` | `front_wing_floor` | `gearbox_hydraulics` | `brake_by_wire` | `fia_timing_loop` | `none`
- `pitwall_call_summary`: one-sentence call for the race engineer

```bash
python3 -m distill_serve.cli f1-demo                 # CLI table over the 8 gold events
# ...or open the console and click the "F1 Pit Wall" tab, which calls POST /v1/triage/f1
```

The F1 pack is the same architecture applied to a second domain — same schema-constrained decoding, same fallback, same telemetry, same feedback loop. `F1_BACKEND=vllm` switches it from the deterministic oracle to a served checkpoint (and returns HTTP 502 rather than silently substituting the oracle).

---

## 7. CLI quickstart (offline pipeline)

```bash
make install
make test                                    # 27 tests
make pipeline-offline                        # generate-data → train-lora → quantize → eval → ablations → ci-gate → benchmark
python3 -m distill_serve.cli eval --profile student-regressed-stub --check-gate   # exits 1: gate catches the regression
make export-feedback                         # captured 👍/👎 → ChatML SFT rows
```

| Command | Purpose |
| :--- | :--- |
| `distill-serve serve` | Start the product (console + API + docs + metrics) |
| `distill-serve generate-data` | Teacher synthetic generation + 6-stage quality filter |
| `distill-serve train-lora --backend stub\|hf` | LoRA SFT (deterministic stub or real PEFT/TRL) |
| `distill-serve quantize --backend stub\|hf` | Merge adapter + AWQ INT4 / bnb NF4 |
| `distill-serve eval --check-gate` | Gold-set eval with per-step latency + CI regression gate |
| `distill-serve ablations` | 6-profile ablation study |
| `distill-serve benchmark` | Quality vs p95 latency vs $/1k requests |
| `distill-serve f1-demo` | F1 pit-wall domain pack |
| `distill-serve export-feedback` | Feedback → ChatML training data |

---

## 8. Runbook for real data, API keys & GPUs

```bash
cp .env.example .env     # set DISTILL_SERVE_MODE=live, TEACHER_API_KEY, HF_TOKEN
pip install -e ".[train,quantize,serve,dev]"
```

1. **Gold set** — replace `data/gold/support_tickets_gold.jsonl` with human-annotated production tickets (`"synthetic": false`, `"data_origin": "human_annotated_prod_v1"`).
2. **Synthetic data** — `python3 -m distill_serve.cli generate-data --count 2000 --teacher-profile live-teacher`.
3. **LoRA SFT** — `make train-lora BACKEND=hf` (Tesla T4 verified; FP16 + `sm_75` guards built in).
4. **Quantize** — `make quantize BACKEND=hf` → `data/artifacts/qwen2.5-1.5b-triage-awq-int4/`.
5. **Serve** — `docker compose --profile gpu up -d`, then `DISTILL_SERVE_MODE=live make demo` so the gateway talks to vLLM with `guided_json`.
6. **Measure** — `distill-serve eval --profile live-vllm-student --check-gate`, then `scripts/load_test.py` against the live deployment, then copy the real numbers into the `docs/` templates.
7. **Publish** — `huggingface-cli upload $HF_HUB_REPO_ID data/artifacts/qwen2.5-1.5b-triage-awq-int4 --token $HF_TOKEN`.

Colab users: free T4 runbook in `notebooks/Colab_Free_T4_GPU_Runbook.ipynb` (includes the Turing-architecture FP16 fix, `torchao` guard, and `trl` signature compatibility).

---

## 9. Repository structure

```text
distill-and-serve/
├── .github/workflows/ci.yml            # pytest → pipeline → eval gate → smoke test → artifacts
├── Dockerfile                          # multi-stage: base / test / gateway (non-root, healthcheck)
├── docker-compose.yml                  # gateway + optional GPU vLLM profile
├── Makefile                            # install, test, demo, serve, smoke, load-test, pipeline, export-feedback
├── pyproject.toml
├── configs/                            # lora_train, quantize_awq, vllm_serve, ci_gate_thresholds
├── data/
│   ├── gold/                           # 60 support tickets + 8 F1 events (synthetic, labelled)
│   ├── synthetic/                       # raw + filtered SFT splits, exported human feedback
│   └── artifacts/                       # eval, ablation, filter, benchmark, load-test, GPU manifests
├── docs/
│   ├── STATUS.md                       # product-readiness audit: works / needs GPU / out of scope
│   ├── MODEL_CARD_TEMPLATE.md
│   ├── RESULTS_TABLE_TEMPLATE.md
│   ├── RESUME_BULLETS.md
│   └── WRITEUP_TEMPLATE.md
├── notebooks/Colab_Free_T4_GPU_Runbook.ipynb
├── scripts/
│   ├── load_test.py                    # concurrent load tester with honesty labels
│   └── smoke_test.py                   # boots the server, checks 18 product surfaces
├── src/distill_serve/
│   ├── cli.py                          # typer CLI (serve, pipeline, eval, f1-demo, export-feedback)
│   ├── f1_motorsport.py                # F1 schemas, oracle, gold set, serving prompts
│   ├── interfaces.py                   # Protocol boundaries (LLM, DB, Trainer, Quantizer)
│   ├── prompts.py · schemas.py
│   ├── benchmark/runner.py
│   ├── eval/                           # metrics, harness, ablations, ci_gate
│   ├── models/                         # stubs.py (7 profiles), clients.py (OpenAI/vLLM)
│   ├── pipeline/                       # synthetic_gen, quality_filter, train_lora, quantize,
│   │                                   # gold_dataset, feedback_export
│   ├── serving/
│   │   ├── gateway.py                  # routing, auth, rate limit, batch, feedback, metrics
│   │   ├── http_app.py                 # stdlib transport (backlog 128, keep-alive)
│   │   ├── console.py · openapi.py     # inlined single-page console + OpenAPI 3.1 docs
│   │   ├── service.py · f1_service.py  # inference orchestration + teacher fallback
│   │   ├── metrics.py · ratelimit.py · presets.py
│   ├── storage/db.py                   # in-memory + SQLite (WAL, thread-safe)
│   └── utils/tracing.py
└── tests/                              # 27 tests, offline, no keys, no network
```

---

## 10. Where to look first

- **Product surface:** `src/distill_serve/serving/gateway.py` (contract), `serving/console.py` (UI), `scripts/smoke_test.py` (proof it works).
- **Distillation quality:** `pipeline/quality_filter.py` (6 stages) and `eval/harness.py` (metrics + latency).
- **Serving safety:** `serving/ratelimit.py`, `storage/db.py` (thread-safety fix), `serving/http_app.py` (backlog fix).
- **Honesty:** `docs/STATUS.md` — exactly what is verified, what needs hardware, and what is out of scope.

MIT licensed. All data in this repository is synthetic and clearly labelled as such.
