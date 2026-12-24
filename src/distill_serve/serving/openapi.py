"""Hand-written OpenAPI 3.1 description plus a dependency-free docs renderer.

The gateway intentionally avoids FastAPI/Swagger-UI so that the demo runs on a bare Python
install (and inside sandboxed iframes with no CDN access). ``/openapi.json`` is a real,
machine-readable contract that can be imported into Postman, Insomnia, or a typed client
generator; ``/docs`` renders it as static HTML.
"""

from __future__ import annotations

from typing import Any


def build_openapi_spec(
    *,
    version: str = "0.2.0",
    mode: str = "offline",
    is_synthetic_stub: bool = True,
) -> dict[str, Any]:
    """Return the OpenAPI 3.1 document served at ``/openapi.json``."""
    return {
        "openapi": "3.1.0",
        "info": {
            "title": "Distill & Serve Gateway",
            "version": version,
            "description": (
                "Structured-output inference gateway for the distilled 1.5B Qwen2.5 LoRA student. "
                "Serves two domain packs (B2B SaaS support triage and Formula 1 pit-wall triage) "
                "with schema-validated JSON, teacher fallback, per-step latency telemetry, and a "
                "human-feedback flywheel.\n\n"
                f"**Current mode:** `{mode}` (is_synthetic_stub={is_synthetic_stub}). When "
                "`is_synthetic_stub` is true, predictions come from a deterministic offline stub "
                "behind `LLMClientProtocol` and must never be reported as model quality."
            ),
            "license": {"name": "MIT"},
        },
        "servers": [{"url": "/", "description": "This gateway"}],
        "tags": [
            {"name": "triage", "description": "Domain-pack inference endpoints"},
            {"name": "feedback", "description": "Human-in-the-loop correction capture"},
            {"name": "ops", "description": "Health, telemetry, and audit surfaces"},
        ],
        "paths": {
            "/v1/triage": {
                "post": {
                    "tags": ["triage"],
                    "summary": "Triage one B2B SaaS / cloud support ticket",
                    "requestBody": {
                        "required": True,
                        "content": {"application/json": {"schema": {"$ref": "#/components/schemas/TicketInput"}}},
                    },
                    "responses": {
                        "200": {
                            "description": "Schema-valid triage prediction",
                            "content": {
                                "application/json": {
                                    "schema": {"$ref": "#/components/schemas/TriageResponse"}
                                }
                            },
                        },
                        "422": {"description": "Invalid TicketInput payload"},
                        "429": {"description": "Rate limited"},
                    },
                }
            },
            "/v1/triage/batch": {
                "post": {
                    "tags": ["triage"],
                    "summary": "Triage up to N tickets in one call",
                    "description": "Per-item results; a failing item never fails the whole batch.",
                    "requestBody": {
                        "required": True,
                        "content": {
                            "application/json": {
                                "schema": {
                                    "type": "object",
                                    "required": ["tickets"],
                                    "properties": {
                                        "tickets": {
                                            "type": "array",
                                            "items": {"$ref": "#/components/schemas/TicketInput"},
                                        }
                                    },
                                }
                            }
                        },
                    },
                    "responses": {"200": {"description": "Batch results"}},
                }
            },
            "/v1/triage/f1": {
                "post": {
                    "tags": ["triage"],
                    "summary": "Triage one Formula 1 pit-wall event",
                    "requestBody": {
                        "required": True,
                        "content": {"application/json": {"schema": {"$ref": "#/components/schemas/F1RaceEventInput"}}},
                    },
                    "responses": {
                        "200": {"description": "Pit-wall call with box/stay-out decision"},
                        "502": {"description": "Live F1 student backend unavailable or invalid"},
                    },
                }
            },
            "/v1/feedback": {
                "post": {
                    "tags": ["feedback"],
                    "summary": "Record an accept/reject/correction for a served prediction",
                    "requestBody": {
                        "required": True,
                        "content": {
                            "application/json": {
                                "schema": {"$ref": "#/components/schemas/FeedbackRequest"}
                            }
                        },
                    },
                    "responses": {"201": {"description": "Feedback stored"}},
                },
                "get": {
                    "tags": ["feedback"],
                    "summary": "List recent feedback",
                    "parameters": [
                        {"name": "limit", "in": "query", "schema": {"type": "integer", "default": 50}},
                        {"name": "domain", "in": "query", "schema": {"type": "string"}},
                    ],
                    "responses": {"200": {"description": "Feedback records"}},
                },
            },
            "/v1/domains": {
                "get": {
                    "tags": ["triage"],
                    "summary": "Domain-pack catalogue (schemas, enums, presets) for UI clients",
                    "responses": {"200": {"description": "Domain descriptors"}},
                }
            },
            "/v1/schema": {
                "get": {
                    "tags": ["triage"],
                    "summary": "JSON Schema used for guided decoding (support domain)",
                    "responses": {"200": {"description": "JSON Schema"}},
                }
            },
            "/v1/models": {
                "get": {
                    "tags": ["ops"],
                    "summary": "Resolvable model profiles and the active one",
                    "responses": {"200": {"description": "Model catalogue"}},
                }
            },
            "/healthz": {
                "get": {"tags": ["ops"], "summary": "Liveness + backend identity", "responses": {"200": {"description": "OK"}}}
            },
            "/readyz": {
                "get": {"tags": ["ops"], "summary": "Readiness (database reachable)", "responses": {"200": {"description": "Ready"}}}
            },
            "/metrics": {
                "get": {
                    "tags": ["ops"],
                    "summary": "Prometheus exposition (counters, gauges, latency quantiles)",
                    "responses": {"200": {"description": "Prometheus text format"}},
                }
            },
            "/v1/metrics/summary": {
                "get": {"tags": ["ops"], "summary": "JSON metrics summary for dashboards", "responses": {"200": {"description": "Metrics"}}}
            },
            "/v1/logs": {
                "get": {
                    "tags": ["ops"],
                    "summary": "Recent prediction telemetry",
                    "parameters": [{"name": "limit", "in": "query", "schema": {"type": "integer", "default": 50}}],
                    "responses": {"200": {"description": "Telemetry rows"}},
                }
            },
        },
        "components": {
            "securitySchemes": {
                "bearerAuth": {"type": "http", "scheme": "bearer", "description": "GATEWAY_API_KEY"}
            },
            "schemas": {
                "TicketInput": {
                    "type": "object",
                    "required": ["ticket_id", "customer_tier", "channel", "subject", "body"],
                    "properties": {
                        "ticket_id": {"type": "string", "examples": ["TCK-1001"]},
                        "customer_tier": {"type": "string", "enum": ["free", "pro", "business", "enterprise"]},
                        "channel": {
                            "type": "string",
                            "enum": ["email", "web_form", "slack_connect", "pager_webhook"],
                        },
                        "subject": {"type": "string", "minLength": 5, "maxLength": 300},
                        "body": {"type": "string", "minLength": 15, "maxLength": 8000},
                    },
                },
                "TriagePrediction": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": [
                        "category",
                        "urgency",
                        "routing_team",
                        "sentiment",
                        "requires_escalation",
                        "affected_component",
                        "summary_rationale",
                    ],
                    "properties": {
                        "category": {
                            "type": "string",
                            "enum": [
                                "billing_and_invoicing",
                                "auth_and_sso",
                                "api_and_rate_limits",
                                "data_pipeline_outage",
                                "security_and_compliance",
                                "feature_request",
                                "sdk_and_integration",
                                "account_management",
                            ],
                        },
                        "urgency": {
                            "type": "string",
                            "enum": ["p0_critical", "p1_high", "p2_medium", "p3_low"],
                        },
                        "routing_team": {
                            "type": "string",
                            "enum": [
                                "sre_oncall",
                                "iam_security",
                                "platform_api",
                                "data_eng",
                                "billing_ops",
                                "product_triage",
                                "customer_success",
                                "solutions_eng",
                            ],
                        },
                        "sentiment": {
                            "type": "string",
                            "enum": ["critical_frustrated", "negative", "neutral", "positive"],
                        },
                        "requires_escalation": {"type": "boolean"},
                        "affected_component": {
                            "type": "string",
                            "enum": [
                                "auth_service",
                                "ingestion_api",
                                "webhook_dispatcher",
                                "billing_engine",
                                "terraform_provider",
                                "dashboard_ui",
                                "audit_logs",
                                "none",
                            ],
                        },
                        "summary_rationale": {"type": "string"},
                    },
                },
                "TriageResponse": {
                    "type": "object",
                    "properties": {
                        "log_id": {"type": "integer"},
                        "ticket_id": {"type": "string"},
                        "model_used": {"type": "string"},
                        "fallback_used": {"type": "boolean"},
                        "is_synthetic_stub": {"type": "boolean"},
                        "prediction": {"$ref": "#/components/schemas/TriagePrediction"},
                        "latency_trace_ms": {"type": "object"},
                    },
                },
                "F1RaceEventInput": {
                    "type": "object",
                    "required": ["event_id", "session_phase", "channel", "lap_number", "subject", "body"],
                    "properties": {
                        "event_id": {"type": "string"},
                        "session_phase": {
                            "type": "string",
                            "enum": ["race_critical", "qualifying_q3", "sprint_race", "free_practice"],
                        },
                        "channel": {
                            "type": "string",
                            "enum": [
                                "driver_radio",
                                "ecu_telemetry_alert",
                                "fia_race_control",
                                "pit_crew_sensor",
                            ],
                        },
                        "lap_number": {"type": "integer", "minimum": 1, "maximum": 100},
                        "subject": {"type": "string"},
                        "body": {"type": "string"},
                    },
                },
                "FeedbackRequest": {
                    "type": "object",
                    "required": ["domain", "event_id", "verdict"],
                    "properties": {
                        "domain": {"type": "string", "enum": ["support", "f1_pitwall"]},
                        "event_id": {"type": "string"},
                        "verdict": {"type": "string", "enum": ["accept", "reject", "correct"]},
                        "note": {"type": "string", "nullable": True},
                        "input": {"type": "object", "nullable": True},
                        "prediction": {"type": "object", "nullable": True},
                        "corrected": {"type": "object", "nullable": True},
                    },
                },
            },
        },
    }


def render_docs_html(spec: dict[str, Any]) -> str:
    """Render the OpenAPI document as a self-contained HTML reference page."""
    rows: list[str] = []
    for path, ops in spec["paths"].items():
        for method, op in ops.items():
            badge_class = "post" if method.lower() == "post" else "get"
            params = op.get("parameters") or []
            param_html = ""
            if params:
                items = "".join(
                    f"<li><code>{p['name']}</code> <span class='muted'>({p.get('in', 'query')})</span></li>"
                    for p in params
                )
                param_html = f"<div class='sub'>Query params</div><ul>{items}</ul>"
            responses = "".join(
                f"<span class='status'>{code}</span> <span class='muted'>{meta.get('description', '')}</span><br/>"
                for code, meta in op.get("responses", {}).items()
            )
            rows.append(
                f"""
                <div class="endpoint">
                  <div class="line"><span class="badge {badge_class}">{method.upper()}</span>
                    <code class="path">{path}</code></div>
                  <div class="summary">{op.get("summary", "")}</div>
                  {param_html}
                  <div class="sub">Responses</div>
                  <div class="responses">{responses}</div>
                </div>"""
            )

    schema_blocks = "".join(
        f"<details><summary><code>{name}</code></summary><pre>{_pretty(value)}</pre></details>"
        for name, value in spec["components"]["schemas"].items()
    )

    info = spec["info"]
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>{info['title']} — API reference</title>
<style>
 :root{{--bg:#0b0f17;--panel:#121826;--line:#1e293b;--ink:#e6edf7;--muted:#8b9bb4;--dim:#5b6b85;--accent:#22d3ee}}
 *{{box-sizing:border-box}}
 body{{margin:0;background:radial-gradient(900px 500px at 10% -10%,rgba(34,211,238,.12),transparent 60%),var(--bg);
   color:var(--ink);font:15px/1.6 ui-sans-serif,-apple-system,"Segoe UI",Roboto,sans-serif}}
 .wrap{{max-width:1000px;margin:0 auto;padding:30px 22px 70px}}
 h1{{font-size:22px;margin:0 0 6px}} h2{{font-size:13px;letter-spacing:.12em;text-transform:uppercase;
   color:var(--dim);margin:30px 0 12px}}
 .muted{{color:var(--muted)}} code{{font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:12.5px}}
 .desc{{color:var(--muted);white-space:pre-wrap;font-size:13.5px;border-left:2px solid var(--line);padding-left:14px}}
 .endpoint{{background:linear-gradient(180deg,var(--panel),#0f1522);border:1px solid var(--line);
   border-radius:12px;padding:14px 16px;margin-bottom:11px}}
 .line{{display:flex;gap:10px;align-items:center}}
 .badge{{font-size:10.5px;font-weight:800;letter-spacing:.08em;padding:3px 8px;border-radius:6px}}
 .badge.post{{background:rgba(52,211,153,.15);color:#6ee7b7;border:1px solid rgba(52,211,153,.35)}}
 .badge.get{{background:rgba(34,211,238,.13);color:#7dd3fc;border:1px solid rgba(34,211,238,.35)}}
 .path{{color:#c9f7ff}} .summary{{font-size:13.5px;margin:7px 0 4px}}
 .sub{{font-size:10.5px;letter-spacing:.1em;text-transform:uppercase;color:var(--dim);margin:10px 0 3px;font-weight:700}}
 ul{{margin:3px 0 0;padding-left:18px}} .responses{{font-size:12.5px}}
 .status{{display:inline-block;min-width:34px;color:var(--accent);font-weight:700}}
 details{{background:#0a0f1a;border:1px solid var(--line);border-radius:10px;padding:10px 12px;margin-bottom:8px}}
 summary{{cursor:pointer}}
 pre{{background:#070b12;border:1px solid var(--line);border-radius:8px;padding:11px;overflow:auto;font-size:12px;max-height:320px}}
 a{{color:var(--accent)}}
</style></head><body><div class="wrap">
<h1>{info['title']}</h1>
<div class="muted">version {info['version']} · <a href="/openapi.json">openapi.json</a> ·
 <a href="/">console</a> · <a href="/metrics">metrics</a></div>
<div class="desc" style="margin-top:14px">{info['description']}</div>
<h2>Endpoints</h2>
{''.join(rows)}
<h2>Schemas</h2>
{schema_blocks}
</div></body></html>"""


def _pretty(value: Any) -> str:
    """Deterministic JSON rendering with HTML-escaped angle brackets."""
    import json

    text = json.dumps(value, indent=2, sort_keys=True)
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
