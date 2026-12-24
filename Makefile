.PHONY: help install test lint generate-data train-lora quantize eval ablations ci-gate benchmark serve demo load-test export-feedback smoke pipeline-offline clean

PYTHON ?= python3
BACKEND ?= stub
PROFILE ?= student-lora-filtered-stub

help:
	@echo "Distill & Serve — Makefile Targets"
	@echo "  make install           Install package in editable mode"
	@echo "  make test              Run full pytest suite (offline, zero keys)"
	@echo "  make generate-data     Generate synthetic teacher tickets + run quality filter"
	@echo "  make train-lora        Run LoRA SFT pipeline (BACKEND=stub|hf)"
	@echo "  make quantize          Merge LoRA & quantize to AWQ 4-bit (BACKEND=stub|hf)"
	@echo "  make eval              Evaluate model profile on gold set + trace step latencies"
	@echo "  make ablations         Run full ablation study across 6 model configurations"
	@echo "  make ci-gate           Run evaluation + enforce CI regression gate thresholds"
	@echo "  make benchmark         Run quality vs p95 latency vs \$$/1k requests benchmark"
	@echo "  make pipeline-offline  Execute complete offline end-to-end verification pipeline"
	@echo "  make serve             Start the product: console, REST API, docs, metrics (port 8080)"
	@echo "  make demo              Start the product with a seeded SQLite DB and print URLs"
	@echo "  make load-test         Concurrent load test against a running gateway"
	@echo "  make export-feedback   Export captured human feedback as ChatML SFT records"
	@echo "  make clean             Remove temporary build/test artifacts"

install:
	$(PYTHON) -m pip install --no-build-isolation --no-deps -e .

test:
	$(PYTHON) -m pytest -v

generate-data:
	$(PYTHON) -m distill_serve.cli generate-data \
		--count 240 \
		--raw-out data/synthetic/teacher_raw.jsonl \
		--filtered-out data/synthetic/train_filtered.jsonl \
		--val-out data/synthetic/val_filtered.jsonl \
		--report-out data/artifacts/filter_report.json

train-lora:
	$(PYTHON) -m distill_serve.cli train-lora \
		--config configs/lora_train.yaml \
		--backend $(BACKEND)

quantize:
	$(PYTHON) -m distill_serve.cli quantize \
		--config configs/quantize_awq.yaml \
		--backend $(BACKEND)

eval:
	$(PYTHON) -m distill_serve.cli eval \
		--gold-path data/gold/support_tickets_gold.jsonl \
		--profile $(PROFILE) \
		--output data/artifacts/eval_report.json

ablations:
	$(PYTHON) -m distill_serve.cli ablations \
		--gold-path data/gold/support_tickets_gold.jsonl \
		--output data/artifacts/ablation_report.json

ci-gate:
	$(PYTHON) -m distill_serve.cli eval \
		--gold-path data/gold/support_tickets_gold.jsonl \
		--profile $(PROFILE) \
		--output data/artifacts/eval_report.json \
		--check-gate \
		--gate-config configs/ci_gate_thresholds.yaml

benchmark:
	$(PYTHON) -m distill_serve.cli benchmark \
		--gold-path data/gold/support_tickets_gold.jsonl \
		--output data/artifacts/benchmark_report.json

pipeline-offline: generate-data train-lora quantize eval ablations ci-gate benchmark

serve:
	$(PYTHON) -m distill_serve.cli serve --host 0.0.0.0 --port 8080

demo:
	DATABASE_URL=sqlite:///data/artifacts/telemetry.db \
		$(PYTHON) -m distill_serve.cli serve --host 0.0.0.0 --port 8080

load-test:
	$(PYTHON) scripts/load_test.py --url http://127.0.0.1:8080 --requests 200 --concurrency 16

export-feedback:
	$(PYTHON) -m distill_serve.cli export-feedback --out data/synthetic/human_feedback.jsonl

smoke:
	$(PYTHON) scripts/smoke_test.py

clean:
	rm -rf build/ dist/ *.egg-info .pytest_cache .ruff_cache .mypy_cache
	find . -name "__pycache__" -type d -exec rm -rf {} +
