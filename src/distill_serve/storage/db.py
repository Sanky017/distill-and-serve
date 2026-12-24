"""Implementation of DatabaseProtocol with InMemoryDatabaseStub and SQLiteDatabase."""

from __future__ import annotations

import functools
import json
import os
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from distill_serve.interfaces import DatabaseProtocol
from distill_serve.schemas import EvaluationMetrics, StepLatencyTrace, TriagePrediction


def _synchronized(method):  # type: ignore[no-untyped-def]
    """Serialize access to a shared connection under concurrent HTTP threads.

    ``sqlite3.Connection`` objects are not safe for concurrent use across threads; the stdlib
    gateway serves requests on a thread pool, so every database entry point takes the instance
    lock. WAL + ``busy_timeout`` keep reader/writer contention cheap for the demo workload.
    """

    @functools.wraps(method)
    def wrapper(self, *args, **kwargs):  # type: ignore[no-untyped-def]
        with self._lock:
            return method(self, *args, **kwargs)

    return wrapper


class InMemoryDatabaseStub(DatabaseProtocol):
    """Deterministic offline in-memory database stub requiring zero filesystem or network IO."""

    def __init__(self) -> None:
        self._predictions: list[dict[str, Any]] = []
        self._eval_runs: list[dict[str, Any]] = []
        self._domain_events: list[dict[str, Any]] = []
        self._feedback: list[dict[str, Any]] = []
        self._lock = threading.RLock()

    @_synchronized
    def health_check(self) -> bool:
        return True

    @_synchronized
    def log_prediction(
        self,
        ticket_id: str,
        model_id: str,
        raw_output: str,
        parsed_prediction: TriagePrediction | None,
        is_valid_json: bool,
        is_schema_compliant: bool,
        latency_trace: StepLatencyTrace,
        is_synthetic_stub: bool,
    ) -> int:
        row_id = len(self._predictions) + 1
        record = {
            "id": row_id,
            "ticket_id": ticket_id,
            "model_id": model_id,
            "raw_output": raw_output,
            "parsed_prediction": (
                parsed_prediction.model_dump(mode="json") if parsed_prediction else None
            ),
            "is_valid_json": is_valid_json,
            "is_schema_compliant": is_schema_compliant,
            "latency_trace": latency_trace.model_dump(mode="json"),
            "is_synthetic_stub": is_synthetic_stub,
            "created_at": "2026-10-22T00:00:00Z",
        }
        self._predictions.append(record)
        return row_id

    @_synchronized
    def get_prediction_logs(self, limit: int = 100) -> list[dict[str, Any]]:
        return list(reversed(self._predictions[-limit:]))

    @_synchronized
    def save_eval_run(self, metrics: EvaluationMetrics) -> int:
        run_id = len(self._eval_runs) + 1
        record = {
            "id": run_id,
            "model_profile": metrics.model_profile,
            "is_synthetic_stub": metrics.is_synthetic_stub,
            "overall_macro_f1": metrics.overall_macro_f1,
            "exact_match_rate": metrics.exact_match_rate,
            "json_validity_rate": metrics.json_validity_rate,
            "payload": metrics.model_dump(mode="json"),
            "created_at": "2026-10-22T00:00:00Z",
        }
        self._eval_runs.append(record)
        return run_id

    @_synchronized
    def get_latest_eval_run(self, model_profile: str) -> dict[str, Any] | None:
        for run in reversed(self._eval_runs):
            if run["model_profile"] == model_profile:
                return run["payload"]
        return None

    # ------------------------------------------------- domain events & feedback
    @_synchronized
    def log_domain_event(
        self,
        domain: str,
        event_id: str,
        model_id: str,
        payload: dict[str, Any],
        latency_trace: StepLatencyTrace,
        is_synthetic_stub: bool,
    ) -> int:
        row_id = len(self._domain_events) + 1
        self._domain_events.append(
            {
                "id": row_id,
                "domain": domain,
                "event_id": event_id,
                "model_id": model_id,
                "payload": payload,
                "latency_trace": latency_trace.model_dump(mode="json"),
                "is_synthetic_stub": is_synthetic_stub,
                "created_at": "2026-10-22T00:00:00Z",
            }
        )
        return row_id

    @_synchronized
    def get_domain_events(
        self, limit: int = 50, domain: str | None = None
    ) -> list[dict[str, Any]]:
        rows = [r for r in self._domain_events if domain is None or r["domain"] == domain]
        return list(reversed(rows[-limit:]))

    @_synchronized
    def log_feedback(
        self,
        domain: str,
        event_id: str,
        input_payload: dict[str, Any] | None,
        prediction: dict[str, Any] | None,
        corrected: dict[str, Any] | None,
        verdict: str,
        note: str | None = None,
    ) -> int:
        row_id = len(self._feedback) + 1
        self._feedback.append(
            {
                "id": row_id,
                "domain": domain,
                "event_id": event_id,
                "input": input_payload,
                "prediction": prediction,
                "corrected": corrected,
                "verdict": verdict,
                "note": note,
                "created_at": "2026-10-22T00:00:00Z",
            }
        )
        return row_id

    @_synchronized
    def get_feedback(self, limit: int = 100, domain: str | None = None) -> list[dict[str, Any]]:
        rows = [r for r in self._feedback if domain is None or r["domain"] == domain]
        return list(reversed(rows[-limit:]))


class SQLiteDatabase(DatabaseProtocol):
    """Lightweight SQLite implementation of DatabaseProtocol for local and Docker runs."""

    def __init__(self, db_path: str | Path = ":memory:") -> None:
        self.db_path = str(db_path)
        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(self.db_path, check_same_thread=False, timeout=10.0)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            try:
                self._conn.execute("PRAGMA journal_mode=WAL")
            except sqlite3.Error:  # in-memory databases ignore WAL
                pass
            # Telemetry is append-only audit data: WAL + NORMAL keeps commits durable across
            # application crashes without paying an fsync storm per request under concurrency.
            self._conn.execute("PRAGMA synchronous=NORMAL")
            self._conn.execute("PRAGMA busy_timeout=10000")
        self._init_schema()

    def _init_schema(self) -> None:
        with self._conn:
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS prediction_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ticket_id TEXT NOT NULL,
                    model_id TEXT NOT NULL,
                    raw_output TEXT NOT NULL,
                    parsed_prediction_json TEXT,
                    is_valid_json INTEGER NOT NULL,
                    is_schema_compliant INTEGER NOT NULL,
                    prompt_build_ms REAL NOT NULL,
                    inference_ms REAL NOT NULL,
                    parse_validate_ms REAL NOT NULL,
                    db_log_ms REAL NOT NULL,
                    total_e2e_ms REAL NOT NULL,
                    is_synthetic_stub INTEGER NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS eval_runs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    model_profile TEXT NOT NULL,
                    is_synthetic_stub INTEGER NOT NULL,
                    overall_macro_f1 REAL NOT NULL,
                    exact_match_rate REAL NOT NULL,
                    json_validity_rate REAL NOT NULL,
                    payload_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS domain_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    domain TEXT NOT NULL,
                    event_id TEXT NOT NULL,
                    model_id TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    prompt_build_ms REAL NOT NULL,
                    inference_ms REAL NOT NULL,
                    parse_validate_ms REAL NOT NULL,
                    db_log_ms REAL NOT NULL,
                    total_e2e_ms REAL NOT NULL,
                    is_synthetic_stub INTEGER NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS feedback (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    domain TEXT NOT NULL,
                    event_id TEXT NOT NULL,
                    input_json TEXT,
                    prediction_json TEXT,
                    corrected_json TEXT,
                    verdict TEXT NOT NULL,
                    note TEXT,
                    created_at TEXT NOT NULL
                )
                """
            )

    @_synchronized
    def health_check(self) -> bool:
        try:
            cur = self._conn.execute("SELECT 1")
            return cur.fetchone() is not None
        except sqlite3.Error:
            return False

    @_synchronized
    def log_prediction(
        self,
        ticket_id: str,
        model_id: str,
        raw_output: str,
        parsed_prediction: TriagePrediction | None,
        is_valid_json: bool,
        is_schema_compliant: bool,
        latency_trace: StepLatencyTrace,
        is_synthetic_stub: bool,
    ) -> int:
        now_iso = datetime.now(timezone.utc).isoformat()
        parsed_json = (
            json.dumps(parsed_prediction.model_dump(mode="json"), sort_keys=True)
            if parsed_prediction
            else None
        )
        with self._conn:
            cur = self._conn.execute(
                """
                INSERT INTO prediction_logs (
                    ticket_id, model_id, raw_output, parsed_prediction_json,
                    is_valid_json, is_schema_compliant,
                    prompt_build_ms, inference_ms, parse_validate_ms, db_log_ms, total_e2e_ms,
                    is_synthetic_stub, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    ticket_id,
                    model_id,
                    raw_output,
                    parsed_json,
                    int(is_valid_json),
                    int(is_schema_compliant),
                    latency_trace.prompt_build_ms,
                    latency_trace.inference_ms,
                    latency_trace.parse_validate_ms,
                    latency_trace.db_log_ms,
                    latency_trace.total_e2e_ms,
                    int(is_synthetic_stub),
                    now_iso,
                ),
            )
            return int(cur.lastrowid or 0)

    @_synchronized
    def get_prediction_logs(self, limit: int = 100) -> list[dict[str, Any]]:
        cur = self._conn.execute(
            "SELECT * FROM prediction_logs ORDER BY id DESC LIMIT ?", (limit,)
        )
        rows = []
        for r in cur.fetchall():
            rows.append(
                {
                    "id": r["id"],
                    "ticket_id": r["ticket_id"],
                    "model_id": r["model_id"],
                    "raw_output": r["raw_output"],
                    "parsed_prediction": (
                        json.loads(r["parsed_prediction_json"])
                        if r["parsed_prediction_json"]
                        else None
                    ),
                    "is_valid_json": bool(r["is_valid_json"]),
                    "is_schema_compliant": bool(r["is_schema_compliant"]),
                    "latency_trace": {
                        "prompt_build_ms": r["prompt_build_ms"],
                        "inference_ms": r["inference_ms"],
                        "parse_validate_ms": r["parse_validate_ms"],
                        "db_log_ms": r["db_log_ms"],
                        "total_e2e_ms": r["total_e2e_ms"],
                    },
                    "is_synthetic_stub": bool(r["is_synthetic_stub"]),
                    "created_at": r["created_at"],
                }
            )
        return rows

    @_synchronized
    def save_eval_run(self, metrics: EvaluationMetrics) -> int:
        now_iso = datetime.now(timezone.utc).isoformat()
        payload_json = json.dumps(metrics.model_dump(mode="json"), sort_keys=True)
        with self._conn:
            cur = self._conn.execute(
                """
                INSERT INTO eval_runs (
                    model_profile, is_synthetic_stub, overall_macro_f1,
                    exact_match_rate, json_validity_rate, payload_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    metrics.model_profile,
                    int(metrics.is_synthetic_stub),
                    metrics.overall_macro_f1,
                    metrics.exact_match_rate,
                    metrics.json_validity_rate,
                    payload_json,
                    now_iso,
                ),
            )
            return int(cur.lastrowid or 0)

    @_synchronized
    def get_latest_eval_run(self, model_profile: str) -> dict[str, Any] | None:
        cur = self._conn.execute(
            "SELECT payload_json FROM eval_runs WHERE model_profile = ? ORDER BY id DESC LIMIT 1",
            (model_profile,),
        )
        row = cur.fetchone()
        if not row:
            return None
        return json.loads(row["payload_json"])

    # ------------------------------------------------- domain events & feedback
    @_synchronized
    def log_domain_event(
        self,
        domain: str,
        event_id: str,
        model_id: str,
        payload: dict[str, Any],
        latency_trace: StepLatencyTrace,
        is_synthetic_stub: bool,
    ) -> int:
        now_iso = datetime.now(timezone.utc).isoformat()
        with self._conn:
            cur = self._conn.execute(
                """
                INSERT INTO domain_events (
                    domain, event_id, model_id, payload_json,
                    prompt_build_ms, inference_ms, parse_validate_ms, db_log_ms, total_e2e_ms,
                    is_synthetic_stub, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    domain,
                    event_id,
                    model_id,
                    json.dumps(payload, sort_keys=True),
                    latency_trace.prompt_build_ms,
                    latency_trace.inference_ms,
                    latency_trace.parse_validate_ms,
                    latency_trace.db_log_ms,
                    latency_trace.total_e2e_ms,
                    int(is_synthetic_stub),
                    now_iso,
                ),
            )
            return int(cur.lastrowid or 0)

    @_synchronized
    def get_domain_events(
        self, limit: int = 50, domain: str | None = None
    ) -> list[dict[str, Any]]:
        if domain is None:
            cur = self._conn.execute(
                "SELECT * FROM domain_events ORDER BY id DESC LIMIT ?", (limit,)
            )
        else:
            cur = self._conn.execute(
                "SELECT * FROM domain_events WHERE domain = ? ORDER BY id DESC LIMIT ?",
                (domain, limit),
            )
        rows: list[dict[str, Any]] = []
        for r in cur.fetchall():
            rows.append(
                {
                    "id": r["id"],
                    "domain": r["domain"],
                    "event_id": r["event_id"],
                    "model_id": r["model_id"],
                    "payload": json.loads(r["payload_json"]),
                    "latency_trace": {
                        "prompt_build_ms": r["prompt_build_ms"],
                        "inference_ms": r["inference_ms"],
                        "parse_validate_ms": r["parse_validate_ms"],
                        "db_log_ms": r["db_log_ms"],
                        "total_e2e_ms": r["total_e2e_ms"],
                    },
                    "is_synthetic_stub": bool(r["is_synthetic_stub"]),
                    "created_at": r["created_at"],
                }
            )
        return rows

    @_synchronized
    def log_feedback(
        self,
        domain: str,
        event_id: str,
        input_payload: dict[str, Any] | None,
        prediction: dict[str, Any] | None,
        corrected: dict[str, Any] | None,
        verdict: str,
        note: str | None = None,
    ) -> int:
        now_iso = datetime.now(timezone.utc).isoformat()
        with self._conn:
            cur = self._conn.execute(
                """
                INSERT INTO feedback (
                    domain, event_id, input_json, prediction_json, corrected_json,
                    verdict, note, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    domain,
                    event_id,
                    json.dumps(input_payload, sort_keys=True) if input_payload else None,
                    json.dumps(prediction, sort_keys=True) if prediction else None,
                    json.dumps(corrected, sort_keys=True) if corrected else None,
                    verdict,
                    note,
                    now_iso,
                ),
            )
            return int(cur.lastrowid or 0)

    @_synchronized
    def get_feedback(self, limit: int = 100, domain: str | None = None) -> list[dict[str, Any]]:
        if domain is None:
            cur = self._conn.execute("SELECT * FROM feedback ORDER BY id DESC LIMIT ?", (limit,))
        else:
            cur = self._conn.execute(
                "SELECT * FROM feedback WHERE domain = ? ORDER BY id DESC LIMIT ?",
                (domain, limit),
            )
        rows: list[dict[str, Any]] = []
        for r in cur.fetchall():
            rows.append(
                {
                    "id": r["id"],
                    "domain": r["domain"],
                    "event_id": r["event_id"],
                    "input": json.loads(r["input_json"]) if r["input_json"] else None,
                    "prediction": json.loads(r["prediction_json"]) if r["prediction_json"] else None,
                    "corrected": json.loads(r["corrected_json"]) if r["corrected_json"] else None,
                    "verdict": r["verdict"],
                    "note": r["note"],
                    "created_at": r["created_at"],
                }
            )
        return rows


def create_database(database_url: str | None = None) -> DatabaseProtocol:
    """Factory returning an InMemoryDatabaseStub or SQLiteDatabase from a URL."""
    url = database_url or os.environ.get("DATABASE_URL", "memory://")
    if url.startswith("memory://") or url == ":memory:":
        return InMemoryDatabaseStub()
    if url.startswith("sqlite:///"):
        db_file = url.replace("sqlite:///", "", 1)
        return SQLiteDatabase(db_file)
    return InMemoryDatabaseStub()
