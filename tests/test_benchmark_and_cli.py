"""Unit tests for BenchmarkRunner and CLI commands (including CI gate exit code)."""

from __future__ import annotations

from pathlib import Path

from typer.testing import CliRunner

from distill_serve.benchmark.runner import run_benchmark_suite
from distill_serve.cli import app
from distill_serve.pipeline.gold_dataset import build_curated_gold_dataset

runner = CliRunner()


def test_benchmark_runner_honesty_tags_and_cost_math(tmp_path: Path) -> None:
    gold = build_curated_gold_dataset()
    out_file = tmp_path / "benchmark.json"
    report = run_benchmark_suite(gold, output_json_path=out_file)

    assert out_file.exists()
    assert report.execution_mode == "OFFLINE_DETERMINISTIC_STUB"
    assert "OFFLINE_DETERMINISTIC_STUB" in report.honesty_notice
    assert len(report.models) == 5

    teacher_row = report.models[0]
    awq_row = report.models[-1]
    assert teacher_row.is_synthetic_stub is True
    assert awq_row.is_synthetic_stub is True
    assert awq_row.cost_per_1k_requests_usd < teacher_row.cost_per_1k_requests_usd
    assert awq_row.cost_reduction_vs_teacher_x > 10.0


def test_cli_eval_check_gate_exit_codes(tmp_path: Path) -> None:
    # 1. Passing profile returns exit_code == 0
    pass_res = runner.invoke(
        app,
        [
            "eval",
            "--profile",
            "student-lora-filtered-stub",
            "--output",
            str(tmp_path / "pass_eval.json"),
            "--check-gate",
        ],
    )
    assert pass_res.exit_code == 0
    assert "CI Regression Gate PASSED" in pass_res.stdout

    # 2. Regressed profile returns exit_code == 1
    fail_res = runner.invoke(
        app,
        [
            "eval",
            "--profile",
            "student-regressed-stub",
            "--output",
            str(tmp_path / "fail_eval.json"),
            "--check-gate",
        ],
    )
    assert fail_res.exit_code == 1
    assert "CI Regression Gate FAILED" in fail_res.stdout
