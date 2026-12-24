"""Command-line interface for the Distill & Serve pipeline."""

from __future__ import annotations

from pathlib import Path

import typer
from rich.console import Console
from rich.table import Table

from distill_serve.benchmark.runner import run_benchmark_suite
from distill_serve.eval.ablations import run_ablation_suite
from distill_serve.eval.ci_gate import evaluate_ci_gate
from distill_serve.eval.harness import EvaluationHarness
from distill_serve.f1_motorsport import run_f1_pitwall_demo
from distill_serve.models.clients import get_model_client
from distill_serve.pipeline.gold_dataset import load_gold_dataset
from distill_serve.pipeline.quality_filter import SyntheticQualityFilter
from distill_serve.pipeline.quantize import run_quantization
from distill_serve.pipeline.synthetic_gen import SyntheticDataGenerator
from distill_serve.pipeline.train_lora import run_lora_training
from distill_serve.pipeline.feedback_export import export_feedback_to_sft
from distill_serve.serving.gateway import GATEWAY_VERSION, Gateway, GatewayConfig
from distill_serve.serving.http_app import create_http_server
from distill_serve.storage.db import create_database

app = typer.Typer(
    name="distill-serve",
    help="Distill a frontier teacher LLM into a 1.5B LoRA student and serve with vLLM.",
    add_completion=False,
)
console = Console()


@app.command("generate-data")
def cmd_generate_data(
    count: int = typer.Option(240, "--count", help="Number of raw synthetic teacher candidates"),
    teacher_profile: str = typer.Option(
        "teacher-frontier-stub", "--teacher-profile", help="Teacher client profile"
    ),
    gold_path: Path = typer.Option(
        Path("data/gold/support_tickets_gold.jsonl"),
        "--gold-path",
        help="Path to gold evaluation JSONL for decontamination check",
    ),
    raw_out: Path = typer.Option(
        Path("data/synthetic/teacher_raw.jsonl"), "--raw-out", help="Raw teacher output JSONL"
    ),
    filtered_out: Path = typer.Option(
        Path("data/synthetic/train_filtered.jsonl"),
        "--filtered-out",
        help="Filtered train split JSONL",
    ),
    val_out: Path = typer.Option(
        Path("data/synthetic/val_filtered.jsonl"),
        "--val-out",
        help="Filtered validation split JSONL",
    ),
    report_out: Path = typer.Option(
        Path("data/artifacts/filter_report.json"),
        "--report-out",
        help="Filter report JSON output path",
    ),
) -> None:
    """Generate synthetic teacher tickets and execute the 6-stage quality filter."""
    gold_examples = load_gold_dataset(gold_path)
    teacher = get_model_client(teacher_profile)
    generator = SyntheticDataGenerator(teacher)
    raw_records, gen_timings = generator.generate_raw_candidates(
        count=count, output_jsonl_path=raw_out
    )

    qfilter = SyntheticQualityFilter()
    _train, _val, report = qfilter.filter_candidates(
        raw_records=raw_records,
        gold_examples=gold_examples,
        train_out_path=filtered_out,
        val_out_path=val_out,
        report_out_path=report_out,
    )

    table = Table(title="Synthetic Data Generation & 6-Stage Quality Filter Summary")
    table.add_column("Metric / Stage", style="cyan")
    table.add_column("Value", justify="right", style="green")
    table.add_row("Raw Teacher Candidates", str(report.total_raw_candidates))
    table.add_row("Rejected: Invalid JSON / Schema", str(report.rejected_invalid_json_or_schema))
    table.add_row("Rejected: Input Hygiene / Length", str(report.rejected_input_hygiene_or_length))
    table.add_row("Rejected: Domain Inconsistency", str(report.rejected_domain_inconsistency))
    table.add_row("Rejected: Low Teacher Confidence", str(report.rejected_low_teacher_confidence))
    table.add_row(
        "Rejected: Gold Leakage / Near-Duplicate",
        str(report.rejected_gold_leakage_or_near_duplicate),
    )
    table.add_row("Rejected: Class Rebalance Cap", str(report.rejected_class_rebalance_cap))
    table.add_row("Accepted Total (Train / Val)", f"{report.total_accepted} ({report.train_split_count} / {report.val_split_count})")
    table.add_row("Acceptance Rate", f"{report.acceptance_rate * 100:.1f}%")
    table.add_row(
        "Teacher Generation Latency (ms)",
        f"{gen_timings.get('teacher_generation_total_ms', 0.0):.2f}",
    )
    console.print(table)


@app.command("train-lora")
def cmd_train_lora(
    config: Path = typer.Option(
        Path("configs/lora_train.yaml"), "--config", help="Path to LoRA training YAML config"
    ),
    backend: str = typer.Option(
        "stub", "--backend", help="Training backend: 'stub' (offline dry-run) or 'hf' (GPU PEFT/TRL)"
    ),
) -> None:
    """Run LoRA supervised fine-tuning (PEFT + TRL SFTTrainer or deterministic offline stub)."""
    manifest = run_lora_training(config_path=config, backend=backend)
    table = Table(title=f"LoRA Fine-Tuning Manifest (backend={backend})")
    table.add_column("Property", style="cyan")
    table.add_column("Value", style="green")
    for k, v in manifest.items():
        table.add_row(str(k), str(v))
    console.print(table)


@app.command("quantize")
def cmd_quantize(
    config: Path = typer.Option(
        Path("configs/quantize_awq.yaml"), "--config", help="Path to quantization YAML config"
    ),
    backend: str = typer.Option(
        "stub", "--backend", help="Quantization backend: 'stub' (offline) or 'hf' (GPU AWQ/NF4)"
    ),
) -> None:
    """Merge LoRA adapter and quantize to 4-bit AWQ / NF4."""
    manifest = run_quantization(config_path=config, backend=backend)
    table = Table(title=f"Post-Training Quantization Manifest (backend={backend})")
    table.add_column("Property", style="cyan")
    table.add_column("Value", style="green")
    for k, v in manifest.items():
        table.add_row(str(k), str(v))
    console.print(table)


@app.command("eval")
def cmd_eval(
    gold_path: Path = typer.Option(
        Path("data/gold/support_tickets_gold.jsonl"),
        "--gold-path",
        help="Path to gold evaluation JSONL",
    ),
    profile: str = typer.Option(
        "student-lora-filtered-stub", "--profile", help="Model profile to evaluate"
    ),
    output: Path = typer.Option(
        Path("data/artifacts/eval_report.json"),
        "--output",
        help="Path to write evaluation report JSON",
    ),
    check_gate: bool = typer.Option(
        False, "--check-gate", help="Enforce CI regression gate thresholds"
    ),
    gate_config: Path = typer.Option(
        Path("configs/ci_gate_thresholds.yaml"),
        "--gate-config",
        help="Path to CI regression gate YAML config",
    ),
) -> None:
    """Evaluate a model profile on the labelled gold set with per-step latency tracing."""
    gold_examples = load_gold_dataset(gold_path)
    client = get_model_client(profile)
    harness = EvaluationHarness()
    metrics = harness.evaluate(
        candidate_client=client,
        gold_examples=gold_examples,
        output_json_path=output,
    )

    q_table = Table(title=f"Gold Evaluation Metrics — {metrics.model_profile}")
    q_table.add_column("Metric", style="cyan")
    q_table.add_column("Score", justify="right", style="green")
    q_table.add_row("Examples Evaluated", str(metrics.num_examples))
    q_table.add_row("Synthetic Stub Mode", str(metrics.is_synthetic_stub))
    q_table.add_row("JSON Validity Rate", f"{metrics.json_validity_rate:.4f}")
    q_table.add_row("Schema Compliance Rate", f"{metrics.schema_compliance_rate:.4f}")
    q_table.add_row("Exact Match Rate (All 6 Heads)", f"{metrics.exact_match_rate:.4f}")
    q_table.add_row("Overall Macro-F1", f"{metrics.overall_macro_f1:.4f}")
    q_table.add_row("Category Macro-F1", f"{metrics.category_macro_f1:.4f}")
    q_table.add_row("Urgency Macro-F1", f"{metrics.urgency_macro_f1:.4f}")
    q_table.add_row("Routing Team Macro-F1", f"{metrics.routing_team_macro_f1:.4f}")
    q_table.add_row("Sentiment Macro-F1", f"{metrics.sentiment_macro_f1:.4f}")
    q_table.add_row("Escalation F1", f"{metrics.escalation_f1:.4f}")
    q_table.add_row("Affected Component Macro-F1", f"{metrics.affected_component_macro_f1:.4f}")
    q_table.add_row("Teacher Category Agreement", f"{metrics.teacher_category_agreement:.4f}")
    q_table.add_row("Delta F1 vs Teacher", f"{metrics.delta_f1_vs_teacher:+.4f}")
    q_table.add_row("Delta F1 vs Zero-Shot Base", f"{metrics.delta_f1_vs_zeroshot_base:+.4f}")
    console.print(q_table)

    l_table = Table(title="Step-Level Latency Trace (ms)")
    l_table.add_column("Pipeline Step", style="cyan")
    l_table.add_column("Mean (ms)", justify="right")
    l_table.add_column("p50 (ms)", justify="right")
    l_table.add_column("p95 (ms)", justify="right")
    l_table.add_column("p99 (ms)", justify="right")
    for step_name, stats in metrics.latency_by_step.items():
        l_table.add_row(
            step_name,
            f"{stats.mean_ms:.4f}",
            f"{stats.p50_ms:.4f}",
            f"{stats.p95_ms:.4f}",
            f"{stats.p99_ms:.4f}",
        )
    console.print(l_table)

    if check_gate:
        gate_report = evaluate_ci_gate(metrics, gate_config_path=gate_config)
        g_table = Table(title=f"CI Regression Gate — {gate_report.gate_name}")
        g_table.add_column("Check", style="cyan")
        g_table.add_column("Measured", justify="right")
        g_table.add_column("Rule", justify="center")
        g_table.add_column("Threshold", justify="right")
        g_table.add_column("Status", justify="center")
        for item in gate_report.checks:
            status_str = "[bold green]PASS[/bold green]" if item.passed else "[bold red]FAIL[/bold red]"
            g_table.add_row(
                item.check_name,
                f"{item.measured_value:.4f}",
                item.operator,
                f"{item.threshold_value:.4f}",
                status_str,
            )
        console.print(g_table)
        if not gate_report.passed:
            console.print("[bold red]CI Regression Gate FAILED![/bold red]")
            raise typer.Exit(code=1)
        console.print("[bold green]CI Regression Gate PASSED![/bold green]")


@app.command("ablations")
def cmd_ablations(
    gold_path: Path = typer.Option(
        Path("data/gold/support_tickets_gold.jsonl"),
        "--gold-path",
        help="Path to gold evaluation JSONL",
    ),
    output: Path = typer.Option(
        Path("data/artifacts/ablation_report.json"),
        "--output",
        help="Path to write ablation report JSON",
    ),
) -> None:
    """Run the 6-model ablation study (Teacher, Zero-Shot, Few-Shot, Unfiltered LoRA, Filtered LoRA, AWQ)."""
    gold_examples = load_gold_dataset(gold_path)
    report = run_ablation_suite(gold_examples=gold_examples, output_json_path=output)

    table = Table(title="Ablation Study Results (Gold Evaluation Set)")
    table.add_column("Model Profile", style="cyan")
    table.add_column("JSON Valid", justify="right")
    table.add_column("Schema OK", justify="right")
    table.add_column("Exact Match", justify="right")
    table.add_column("Macro-F1", justify="right", style="green")
    table.add_column("Category F1", justify="right")
    table.add_column("Urgency F1", justify="right")
    table.add_column("vs Base F1", justify="right")

    for prof, m in report["profiles"].items():
        table.add_row(
            prof,
            f"{m['json_validity_rate']:.4f}",
            f"{m['schema_compliance_rate']:.4f}",
            f"{m['exact_match_rate']:.4f}",
            f"{m['overall_macro_f1']:.4f}",
            f"{m['category_macro_f1']:.4f}",
            f"{m['urgency_macro_f1']:.4f}",
            f"{m['delta_f1_vs_zeroshot_base']:+.4f}",
        )
    console.print(table)


@app.command("benchmark")
def cmd_benchmark(
    gold_path: Path = typer.Option(
        Path("data/gold/support_tickets_gold.jsonl"),
        "--gold-path",
        help="Path to gold evaluation JSONL",
    ),
    output: Path = typer.Option(
        Path("data/artifacts/benchmark_report.json"),
        "--output",
        help="Path to write benchmark report JSON",
    ),
) -> None:
    """Run Quality vs p95 Latency vs $/1k Requests benchmark against the Frontier API baseline."""
    gold_examples = load_gold_dataset(gold_path)
    report = run_benchmark_suite(gold_examples=gold_examples, output_json_path=output)

    console.print(f"[bold yellow]Execution Mode:[/bold yellow] {report.execution_mode}")
    console.print(f"[dim]{report.honesty_notice}[/dim]\n")

    table = Table(title="Benchmark: Quality vs Latency vs $/1k Requests")
    table.add_column("Serving Stack", style="cyan")
    table.add_column("JSON Valid", justify="right")
    table.add_column("Macro-F1", justify="right", style="green")
    table.add_column("Exact Match", justify="right")
    table.add_column("Prompt Tok", justify="right")
    table.add_column("Stub p95 (ms)", justify="right")
    table.add_column("$/1k Reqs", justify="right", style="magenta")
    table.add_column("Cost Reduction", justify="right", style="bold green")

    for row in report.models:
        table.add_row(
            row.serving_stack,
            f"{row.json_validity_rate:.4f}",
            f"{row.overall_macro_f1:.4f}",
            f"{row.exact_match_rate:.4f}",
            f"{row.mean_prompt_tokens:.1f}",
            f"{row.p95_latency_ms:.4f}",
            f"${row.cost_per_1k_requests_usd:.4f}",
            f"{row.cost_reduction_vs_teacher_x:.2f}x",
        )
    console.print(table)


@app.command("f1-demo")
def cmd_f1_demo(
    gold_out: Path = typer.Option(
        Path("data/gold/f1_motorsport_gold.jsonl"),
        "--gold-out",
        help="Output path for the Formula 1 Motorsport Gold JSONL set",
    ),
) -> None:
    """Run the Formula 1 / Motorsport Pit-Wall Radio & Telemetry Triage domain pack."""
    report = run_f1_pitwall_demo(out_gold_path=gold_out)
    table = Table(title="Formula 1 / Motorsport Pit-Wall Triage (Guided JSON Schema)")
    table.add_column("Event ID", style="cyan")
    table.add_column("Lap", justify="right")
    table.add_column("Channel")
    table.add_column("Category", style="green")
    table.add_column("Urgency", style="yellow")
    table.add_column("Routing Group", style="magenta")
    table.add_column("Box?", justify="center")
    table.add_column("Subsystem")

    for row in report["sample_predictions"]:
        table.add_row(
            str(row["event_id"]),
            str(row["lap"]),
            str(row["channel"]),
            str(row["category"]),
            str(row["urgency"]),
            str(row["routing_group"]),
            "BOX" if row["pit_stop_required"] else "STAY OUT",
            str(row["car_subsystem"]),
        )
    console.print(table)


@app.command("serve")
def cmd_serve(
    host: str = typer.Option("0.0.0.0", "--host", help="Bind host"),
    port: int = typer.Option(8080, "--port", help="Bind port"),
    api_key: str = typer.Option(None, "--api-key", help="Require this bearer token on protected routes"),
    student: str = typer.Option(
        None, "--student", help="Student profile: a *-stub profile or 'live-vllm-student'"
    ),
    f1_backend: str = typer.Option(None, "--f1-backend", help="F1 backend: 'stub' or 'vllm'"),
) -> None:
    """Start the full gateway: web console, REST API, docs, metrics, and feedback loop."""
    from distill_serve.serving.f1_service import F1PitWallService
    from distill_serve.serving.service import TriageInferenceService

    db = create_database()
    student_client = get_model_client(student) if student else None
    service = TriageInferenceService(student_client=student_client, db=db)
    f1_service = F1PitWallService(backend=f1_backend, db=db)
    config = GatewayConfig.from_env()
    if api_key:
        config.api_key = api_key
    gateway = Gateway(service=service, f1_service=f1_service, config=config, db=db)
    server = create_http_server(host=host, port=port, gateway=gateway)

    console.print(f"[bold green]Distill & Serve v{GATEWAY_VERSION}[/bold green]")
    console.print(f"  console   http://{host}:{port}/")
    console.print(f"  api docs  http://{host}:{port}/docs")
    console.print(f"  openapi   http://{host}:{port}/openapi.json")
    console.print(f"  metrics   http://{host}:{port}/metrics")
    console.print(
        f"  mode      [yellow]{gateway.mode}[/yellow] "
        f"(is_synthetic_stub={gateway.is_synthetic_stub}) · student={gateway.service.student_client.model_id} "
        f"· f1_backend={gateway.f1_service.backend}"
    )
    if gateway.config.api_key:
        console.print("  auth      bearer token required on /v1/* (GATEWAY_API_KEY)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        console.print("[dim]shutting down[/dim]")
        server.server_close()


@app.command("serve-gateway")
def cmd_serve_gateway(
    host: str = typer.Option("0.0.0.0", "--host", help="Bind host"),
    port: int = typer.Option(8080, "--port", help="Bind port"),
) -> None:
    """Alias for `serve` (kept for backwards compatibility)."""
    cmd_serve(host=host, port=port, api_key=None, student=None, f1_backend=None)


@app.command("export-feedback")
def cmd_export_feedback(
    out: Path = typer.Option(
        Path("data/synthetic/human_feedback.jsonl"),
        "--out",
        help="Output ChatML JSONL for the next SFT run",
    ),
    domain: str = typer.Option(None, "--domain", help="Filter to 'support' or 'f1_pitwall'"),
    limit: int = typer.Option(5000, "--limit", help="Max feedback rows to read"),
) -> None:
    """Export captured human feedback as ChatML SFT records (closes serve -> retrain loop)."""
    db = create_database()
    report = export_feedback_to_sft(db, out_path=out, domain=domain, limit=limit)
    table = Table(title="Human Feedback Export")
    table.add_column("Metric", style="cyan")
    table.add_column("Value", style="green")
    for key in ("exported", "skipped_no_label", "invalid_rows", "total_feedback_rows", "domain", "output_path"):
        table.add_row(key, str(report[key]))
    console.print(table)
    console.print(f"[dim]{report['note']}[/dim]")


if __name__ == "__main__":
    app()
