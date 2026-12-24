"""Self-contained single-page console for the Distill & Serve gateway.

Everything (CSS, JS, icons) is inlined so the page renders inside a sandboxed iframe with
no network access, and so the Docker image needs no CDN or node toolchain. The page talks to
the same origin it is served from (`/v1/...`), which the gateway also serves.
"""

from __future__ import annotations

CONSOLE_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Distill &amp; Serve — Inference Console</title>
<style>
  :root{
    --bg:#0b0f17; --panel:#121826; --panel2:#0f1522; --line:#1e293b;
    --ink:#e6edf7; --muted:#8b9bb4; --dim:#5b6b85;
    --accent:#22d3ee; --accent2:#34d399; --gold:#fbbf24; --danger:#f87171;
    --radius:14px;
  }
  *{box-sizing:border-box}
  html,body{margin:0;padding:0}
  body{
    background:
      radial-gradient(1100px 600px at 12% -10%, rgba(34,211,238,.13), transparent 60%),
      radial-gradient(900px 520px at 92% 0%, rgba(52,211,153,.10), transparent 55%),
      var(--bg);
    color:var(--ink);
    font:15px/1.55 ui-sans-serif,-apple-system,"Segoe UI",Roboto,Helvetica,Arial,sans-serif;
    -webkit-font-smoothing:antialiased;
    min-height:100vh;
  }
  .mono{font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,"Liberation Mono",monospace}
  a{color:var(--accent);text-decoration:none}
  .wrap{max-width:1280px;margin:0 auto;padding:22px 22px 60px}

  header.top{display:flex;align-items:center;gap:14px;flex-wrap:wrap;padding-bottom:16px}
  .mark{width:40px;height:40px;border-radius:12px;display:grid;place-items:center;
    background:linear-gradient(140deg,rgba(34,211,238,.22),rgba(52,211,153,.18));
    border:1px solid rgba(34,211,238,.35)}
  .brand h1{font-size:17px;margin:0;letter-spacing:.2px}
  .brand p{margin:1px 0 0;color:var(--muted);font-size:12.5px}
  .spacer{flex:1}
  .pill{font-size:11.5px;padding:5px 10px;border-radius:999px;border:1px solid var(--line);
    color:var(--muted);background:var(--panel);white-space:nowrap}
  .pill.ok{color:var(--accent2);border-color:rgba(52,211,153,.4);background:rgba(52,211,153,.08)}
  .pill.stub{color:var(--gold);border-color:rgba(251,191,36,.4);background:rgba(251,191,36,.08)}
  .pill.live{color:var(--accent);border-color:rgba(34,211,238,.4);background:rgba(34,211,238,.08)}
  .pill.bad{color:var(--danger);border-color:rgba(248,113,113,.4);background:rgba(248,113,113,.08)}
  .keyinput{background:var(--panel);border:1px solid var(--line);color:var(--ink);
    border-radius:10px;padding:7px 10px;font-size:12.5px;width:190px}

  .banner{display:flex;gap:10px;align-items:flex-start;padding:12px 14px;border-radius:12px;
    border:1px solid rgba(251,191,36,.32);background:rgba(251,191,36,.07);
    color:#fde68a;font-size:13px;margin-bottom:16px}
  .banner b{color:#fbbf24}
  .banner.liveok{border-color:rgba(52,211,153,.32);background:rgba(52,211,153,.07);color:#bbf7d0}
  .banner.liveok b{color:#34d399}

  .tabs{display:flex;gap:6px;border-bottom:1px solid var(--line);margin-bottom:18px;flex-wrap:wrap}
  .tab{background:none;border:0;border-bottom:2px solid transparent;color:var(--muted);
    padding:10px 14px;font-size:13.5px;cursor:pointer;font-weight:600;letter-spacing:.2px}
  .tab:hover{color:var(--ink)}
  .tab.active{color:var(--ink);border-bottom-color:var(--accent)}
  .tab.active.f1{border-bottom-color:var(--gold)}

  .grid{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1.05fr);gap:18px;align-items:start}
  @media (max-width:1040px){.grid{grid-template-columns:1fr}}

  .card{background:linear-gradient(180deg,var(--panel),var(--panel2));border:1px solid var(--line);
    border-radius:var(--radius);padding:16px 16px 18px;box-shadow:0 18px 40px -28px rgba(0,0,0,.9)}
  .card h2{font-size:12px;letter-spacing:.14em;text-transform:uppercase;color:var(--dim);
    margin:0 0 12px;font-weight:700}

  label.field{display:block;margin-bottom:11px}
  label.field span{display:block;font-size:11.5px;letter-spacing:.08em;text-transform:uppercase;
    color:var(--dim);margin-bottom:5px;font-weight:700}
  input,select,textarea{width:100%;background:#0a0f1a;border:1px solid var(--line);color:var(--ink);
    border-radius:10px;padding:9px 11px;font-size:13.5px;font-family:inherit}
  textarea{resize:vertical;min-height:96px;line-height:1.5}
  input:focus,select:focus,textarea:focus{outline:none;border-color:rgba(34,211,238,.55);
    box-shadow:0 0 0 3px rgba(34,211,238,.10)}
  .row2{display:grid;grid-template-columns:1fr 1fr;gap:10px}
  .row3{display:grid;grid-template-columns:1fr 1fr 1fr;gap:10px}

  .btn{appearance:none;border:1px solid rgba(34,211,238,.35);border-radius:10px;cursor:pointer;
    background:linear-gradient(180deg,rgba(34,211,238,.20),rgba(34,211,238,.10));
    color:#c9f7ff;font-weight:700;font-size:13.5px;padding:10px 16px;font-family:inherit}
  .btn:hover{border-color:rgba(34,211,238,.7)}
  .btn:disabled{opacity:.55;cursor:progress}
  .btn.ghost{background:var(--panel);border-color:var(--line);color:var(--muted);font-weight:600}
  .btn.gold{background:linear-gradient(180deg,rgba(251,191,36,.20),rgba(251,191,36,.08));
    border-color:rgba(251,191,36,.4);color:#fde68a}
  .btn.sm{padding:6px 11px;font-size:12px;border-radius:8px}
  .actions{display:flex;gap:9px;align-items:center;margin-top:6px;flex-wrap:wrap}

  .chips{display:flex;gap:7px;flex-wrap:wrap;margin-bottom:14px}
  .chip{font-size:11.5px;padding:5px 10px;border-radius:999px;background:rgba(34,211,238,.07);
    border:1px solid rgba(34,211,238,.22);color:#a5f3fc;cursor:pointer;font-family:inherit}
  .chip:hover{background:rgba(34,211,238,.14)}
  .chip.f1{background:rgba(251,191,36,.07);border-color:rgba(251,191,36,.25);color:#fde68a}
  .chip.f1:hover{background:rgba(251,191,36,.14)}

  .out{min-height:220px}
  .empty{color:var(--dim);font-size:13px;text-align:center;padding:54px 10px;border:1px dashed var(--line);
    border-radius:12px}
  .headrow{display:flex;gap:10px;align-items:center;flex-wrap:wrap;margin-bottom:12px}
  .kv{display:grid;grid-template-columns:1fr 1fr;gap:9px;margin-bottom:12px}
  @media (max-width:620px){.kv{grid-template-columns:1fr}}
  .kv .cell{background:#0a0f1a;border:1px solid var(--line);border-radius:10px;padding:9px 11px}
  .kv .k{font-size:10.5px;letter-spacing:.1em;text-transform:uppercase;color:var(--dim);font-weight:700}
  .kv .v{font-size:13.5px;margin-top:3px;word-break:break-word}
  .v.accent{color:var(--accent)}
  .v.gold{color:var(--gold)}
  .v.green{color:var(--accent2)}
  .big{font-size:19px;font-weight:800;letter-spacing:.3px}

  .bars{display:grid;gap:7px;margin:12px 0 4px}
  .bar{display:grid;grid-template-columns:118px 1fr 66px;gap:9px;align-items:center;font-size:11.5px;color:var(--muted)}
  .bar .track{height:8px;background:#0a0f1a;border-radius:999px;overflow:hidden;border:1px solid var(--line)}
  .bar .fill{height:100%;background:linear-gradient(90deg,rgba(34,211,238,.55),rgba(52,211,153,.65))}
  .bar .fill.f1{background:linear-gradient(90deg,rgba(251,191,36,.55),rgba(248,113,113,.6))}
  .bar .num{text-align:right;color:var(--ink);font-family:ui-monospace,monospace}

  pre.json{background:#070b12;border:1px solid var(--line);border-radius:10px;padding:12px;
    font-size:12px;line-height:1.5;overflow:auto;max-height:260px;margin:10px 0 0;color:#b8e6ff}
  .sectionlabel{font-size:11px;letter-spacing:.12em;text-transform:uppercase;color:var(--dim);
    font-weight:700;margin:14px 0 6px}

  .fb{display:flex;gap:8px;align-items:center;flex-wrap:wrap;margin-top:16px;padding-top:14px;
    border-top:1px solid var(--line)}
  .fb .note{flex:1;min-width:150px}
  .fbstatus{font-size:12.5px;color:var(--accent2)}

  .stats{display:grid;grid-template-columns:repeat(4,1fr);gap:12px;margin-bottom:16px}
  @media (max-width:800px){.stats{grid-template-columns:1fr 1fr}}
  .stat{background:linear-gradient(180deg,var(--panel),var(--panel2));border:1px solid var(--line);
    border-radius:12px;padding:13px 15px}
  .stat .lab{font-size:10.5px;letter-spacing:.1em;text-transform:uppercase;color:var(--dim);font-weight:700}
  .stat .val{font-size:24px;font-weight:800;margin-top:5px;letter-spacing:-.4px}
  .stat .sub{font-size:11.5px;color:var(--muted);margin-top:2px}

  table{width:100%;border-collapse:collapse;font-size:12.5px}
  th{text-align:left;color:var(--dim);font-size:10.5px;letter-spacing:.1em;text-transform:uppercase;
    padding:8px 10px;border-bottom:1px solid var(--line);font-weight:700;white-space:nowrap}
  td{padding:9px 10px;border-bottom:1px solid rgba(30,41,59,.6);vertical-align:top}
  tr:hover td{background:rgba(34,211,238,.03)}
  .tag{font-size:10.5px;padding:2px 7px;border-radius:6px;border:1px solid var(--line);color:var(--muted);white-space:nowrap}
  .tag.ok{color:var(--accent2);border-color:rgba(52,211,153,.35)}
  .tag.warn{color:var(--gold);border-color:rgba(251,191,36,.35)}
  .tag.bad{color:var(--danger);border-color:rgba(248,113,113,.35)}

  footer{margin-top:26px;color:var(--dim);font-size:12px;display:flex;gap:14px;flex-wrap:wrap}
  code.k{background:#0a0f1a;border:1px solid var(--line);border-radius:6px;padding:1px 6px;font-size:11.5px}
</style>
</head>
<body>
<div class="wrap">
  <header class="top">
    <div class="mark" aria-hidden="true">
      <svg width="21" height="21" viewBox="0 0 24 24" fill="none" stroke="#22d3ee" stroke-width="1.9"
           stroke-linecap="round" stroke-linejoin="round">
        <path d="M4 7h6l3 5 3-5h4"/><path d="M4 17h6l3-5"/><path d="M16 17h4"/>
      </svg>
    </div>
    <div class="brand">
      <h1>Distill &amp; Serve</h1>
      <p>frontier teacher → 1.5B LoRA student · guided-JSON serving console</p>
    </div>
    <div class="spacer"></div>
    <input id="apiKey" class="keyinput" type="password" placeholder="Gateway API key (if enabled)" autocomplete="off" />
    <span id="modePill" class="pill">connecting…</span>
    <a class="pill" href="/docs" target="_self">API docs</a>
  </header>

  <div id="banner" class="banner" hidden></div>

  <div class="tabs" id="tabs">
    <button class="tab active" data-tab="support">SaaS Support Triage</button>
    <button class="tab f1" data-tab="f1">F1 Pit Wall</button>
    <button class="tab" data-tab="ops">Ops Dashboard</button>
  </div>

  <!-- ======================= SUPPORT ======================= -->
  <section id="tab-support">
    <div class="grid">
      <div class="card">
        <h2>Ticket input</h2>
        <div class="chips" id="supportPresets"></div>
        <form id="supportForm" autocomplete="off">
          <div class="row2">
            <label class="field"><span>Ticket ID</span><input name="ticket_id" value="TCK-1001" required /></label>
            <label class="field"><span>Customer tier</span>
              <select name="customer_tier">
                <option value="free">free</option>
                <option value="pro" selected>pro</option>
                <option value="business">business</option>
                <option value="enterprise">enterprise</option>
              </select>
            </label>
          </div>
          <div class="row2">
            <label class="field"><span>Intake channel</span>
              <select name="channel">
                <option value="email">email</option>
                <option value="web_form">web_form</option>
                <option value="slack_connect" selected>slack_connect</option>
                <option value="pager_webhook">pager_webhook</option>
              </select>
            </label>
            <label class="field"><span>Mode</span>
              <select id="supportStream"><option value="single">single request</option></select>
            </label>
          </div>
          <label class="field"><span>Subject</span>
            <input name="subject" value="Checkout latency spiked after last deploy" required />
          </label>
          <label class="field"><span>Body</span>
            <textarea name="body" required>Since the 14:20 deploy our checkout p95 jumped from 380ms to 4.1s. Roughly 12% of payment attempts are timing out. We already rolled back our own service, no change. Need this looked at urgently, revenue impact is material.</textarea>
          </label>
          <div class="actions">
            <button class="btn" type="submit" id="supportRun">Run triage</button>
            <button class="btn ghost sm" type="button" id="supportClear">Reset</button>
            <span class="pill" id="supportClock">—</span>
          </div>
        </form>
      </div>
      <div class="card out" id="supportOut">
        <h2>Prediction</h2>
        <div class="empty">Run a ticket to see structured triage, per-step latency, and capture feedback.</div>
      </div>
    </div>
  </section>

  <!-- ========================= F1 ========================== -->
  <section id="tab-f1" hidden>
    <div class="grid">
      <div class="card">
        <h2>Pit-wall event</h2>
        <div class="chips" id="f1Presets"></div>
        <form id="f1Form" autocomplete="off">
          <div class="row3">
            <label class="field"><span>Event ID</span><input name="event_id" value="F1-EVT-1001" required /></label>
            <label class="field"><span>Session</span>
              <select name="session_phase">
                <option value="race_critical" selected>race_critical</option>
                <option value="qualifying_q3">qualifying_q3</option>
                <option value="sprint_race">sprint_race</option>
                <option value="free_practice">free_practice</option>
              </select>
            </label>
            <label class="field"><span>Lap</span><input name="lap_number" type="number" min="1" max="100" value="34" required /></label>
          </div>
          <label class="field"><span>Channel</span>
            <select name="channel">
              <option value="driver_radio" selected>driver_radio</option>
              <option value="ecu_telemetry_alert">ecu_telemetry_alert</option>
              <option value="fia_race_control">fia_race_control</option>
              <option value="pit_crew_sensor">pit_crew_sensor</option>
            </select>
          </label>
          <label class="field"><span>Subject</span>
            <input name="subject" value="DRIVER RADIO: rear tyres completely gone, huge oversteer" required />
          </label>
          <label class="field"><span>Body</span>
            <textarea name="body" required>Radio transcript: "Rear tyres are completely gone in Sector 2, huge oversteer at Pouhon, I have zero traction. We need to box right now or we lose three seconds a lap!" Telemetry: rear-left surface 128C, degradation 0.14s per lap.</textarea>
          </label>
          <div class="actions">
            <button class="btn gold" type="submit" id="f1Run">Triage pit-wall event</button>
            <span class="pill" id="f1Clock">—</span>
          </div>
        </form>
      </div>
      <div class="card out" id="f1Out">
        <h2>Pit-wall call</h2>
        <div class="empty">Send a radio transcript, ECU alert, or FIA message to get a box/stay-out decision.</div>
      </div>
    </div>
  </section>

  <!-- ========================= OPS ========================= -->
  <section id="tab-ops" hidden>
    <div class="stats" id="opsStats"></div>
    <div class="grid">
      <div class="card">
        <h2>Per-step latency (this process)</h2>
        <table id="opsLatency"><thead><tr><th>Step</th><th>p50</th><th>p95</th><th>p99</th><th>n</th></tr></thead><tbody></tbody></table>
        <div class="sectionlabel">Counters</div>
        <table id="opsCounters"><thead><tr><th>Counter</th><th>Value</th></tr></thead><tbody></tbody></table>
      </div>
      <div class="card">
        <h2>Recent requests</h2>
        <div class="actions" style="margin-bottom:10px">
          <button class="btn ghost sm" id="opsRefresh">Refresh</button>
          <label class="pill" style="display:flex;gap:6px;align-items:center;cursor:pointer">
            <input type="checkbox" id="opsAuto" checked style="width:auto" /> auto-refresh 5s
          </label>
          <span class="pill" id="opsStamp">—</span>
        </div>
        <table id="opsLogs"><thead><tr><th>ID</th><th>Ticket</th><th>Model</th><th>Total ms</th><th>Valid</th></tr></thead><tbody></tbody></table>
        <div class="sectionlabel">Feedback captured</div>
        <table id="opsFeedback"><thead><tr><th>ID</th><th>Domain</th><th>Event</th><th>Verdict</th></tr></thead><tbody></tbody></table>
      </div>
    </div>
  </section>

  <footer>
    <span>Offline mode runs a deterministic stub behind every external dependency — no keys, no network, no GPU.</span>
    <span>Switch to a real model with <code class="k">DISTILL_SERVE_MODE=live</code> + a vLLM endpoint.</span>
    <span>Stub outputs are always labelled <code class="k">is_synthetic_stub</code>.</span>
  </footer>
</div>

<script>
(function () {
  "use strict";

  var state = { mode: "offline", isStub: true, domains: [], tab: "support", lastSupport: null, lastF1: null };

  function $(id) { return document.getElementById(id); }
  function el(tag, cls, text) {
    var n = document.createElement(tag);
    if (cls) n.className = cls;
    if (text !== undefined && text !== null) n.textContent = String(text);
    return n;
  }
  function esc(s) {
    return String(s === undefined || s === null ? "" : s)
      .replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }
  function ms(v) {
    var n = Number(v || 0);
    return (n >= 100 ? n.toFixed(1) : n.toFixed(2)) + " ms";
  }
  function pct(v) { return (Number(v || 0) * 100).toFixed(1) + "%"; }

  function apiKey() { return $("apiKey").value.trim(); }

  function api(path, opts) {
    opts = opts || {};
    var headers = { "Content-Type": "application/json" };
    var k = apiKey();
    if (k) headers["Authorization"] = "Bearer " + k;
    return fetch(path, {
      method: opts.method || "GET",
      headers: headers,
      body: opts.body ? JSON.stringify(opts.body) : undefined
    }).then(function (r) {
      return r.text().then(function (t) {
        var data;
        try { data = t ? JSON.parse(t) : {}; } catch (e) { data = { raw: t }; }
        if (!r.ok) {
          var msg = (data && data.error && data.error.message) || (data.error || r.statusText);
          var err = new Error(typeof msg === "string" ? msg : JSON.stringify(msg));
          err.status = r.status; throw err;
        }
        return data;
      });
    });
  }

  /* ---------------------------------------------------------------- bootstrap */
  api("/v1/domains").then(function (d) {
    state.mode = d.mode; state.isStub = d.is_synthetic_stub; state.domains = d.domains || [];
    var pill = $("modePill");
    pill.className = "pill " + (state.isStub ? "stub" : "live");
    pill.textContent = state.isStub ? "OFFLINE · deterministic stub" : "LIVE · " + (d.student_model || "model");
    var b = $("banner");
    b.hidden = false;
    if (state.isStub) {
      b.className = "banner";
      b.innerHTML = "<b>Offline deterministic stub.</b> Every prediction below comes from a rule-based stub " +
        "behind the <code class='k'>LLMClientProtocol</code>, not from trained weights — it exercises the full " +
        "serving path (schema validation, guided-JSON, fallback, telemetry) but the labels are not model quality. " +
        "Point <code class='k'>VLLM_BASE_URL</code> at a served checkpoint and restart with " +
        "<code class='k'>DISTILL_SERVE_MODE=live</code> for measured numbers.";
    } else {
      b.className = "banner liveok";
      b.innerHTML = "<b>Live backend.</b> Student: <code class='k'>" + esc(d.student_model || "") +
        "</code> · teacher fallback: <code class='k'>" + esc(d.fallback_teacher_model || "disabled") + "</code>";
    }
    renderPresets();
  }).catch(function (e) {
    var pill = $("modePill");
    pill.className = "pill bad"; pill.textContent = "gateway error";
    var b = $("banner"); b.hidden = false;
    b.innerHTML = "<b>Could not reach the gateway.</b> " + esc(e.message);
  });

  function domain(id) {
    for (var i = 0; i < state.domains.length; i++) if (state.domains[i].id === id) return state.domains[i];
    return null;
  }

  function renderPresets() {
    var s = domain("support"), f = domain("f1");
    var sp = $("supportPresets"), fp = $("f1Presets");
    sp.innerHTML = ""; fp.innerHTML = "";
    if (s) (s.presets || []).forEach(function (p) {
      var c = el("button", "chip", p.label);
      c.type = "button";
      c.onclick = function () { fillForm("supportForm", p.input); };
      sp.appendChild(c);
    });
    if (f) (f.presets || []).forEach(function (p) {
      var c = el("button", "chip f1", p.label);
      c.type = "button";
      c.onclick = function () { fillForm("f1Form", p.input); };
      fp.appendChild(c);
    });
  }

  function fillForm(formId, input) {
    var form = $(formId);
    Object.keys(input).forEach(function (k) {
      var field = form.elements[k];
      if (field) field.value = input[k];
    });
  }

  /* ------------------------------------------------------------------ tabs */
  Array.prototype.forEach.call(document.querySelectorAll(".tab"), function (t) {
    t.onclick = function () {
      state.tab = t.getAttribute("data-tab");
      Array.prototype.forEach.call(document.querySelectorAll(".tab"), function (x) {
        x.classList.remove("active");
      });
      t.classList.add("active");
      $("tab-support").hidden = state.tab !== "support";
      $("tab-f1").hidden = state.tab !== "f1";
      $("tab-ops").hidden = state.tab !== "ops";
      if (state.tab === "ops") refreshOps();
    };
  });

  /* -------------------------------------------------------- shared rendering */
  function latencyBars(trace, tone) {
    var order = [
      ["prompt_build_ms", "prompt build"],
      ["inference_ms", "model inference"],
      ["parse_validate_ms", "parse + validate"],
      ["db_log_ms", "telemetry write"]
    ];
    var max = 0.0001;
    order.forEach(function (o) { max = Math.max(max, Number(trace[o[0]] || 0)); });
    var wrap = el("div", "bars");
    order.forEach(function (o) {
      var v = Number(trace[o[0]] || 0);
      var row = el("div", "bar");
      row.appendChild(el("div", null, o[1]));
      var track = el("div", "track");
      var fill = el("div", "fill" + (tone === "f1" ? " f1" : ""));
      fill.style.width = Math.max(v > 0 ? 3 : 0, (v / max) * 100) + "%";
      track.appendChild(fill);
      row.appendChild(track);
      var num = el("div", "num", ms(v));
      row.appendChild(num);
      wrap.appendChild(row);
    });
    return wrap;
  }

  function kvGrid(pairs) {
    var g = el("div", "kv");
    pairs.forEach(function (p) {
      var cell = el("div", "cell");
      cell.appendChild(el("div", "k", p[0]));
      var v = el("div", "v " + (p[2] || ""), p[1]);
      cell.appendChild(v);
      g.appendChild(cell);
    });
    return g;
  }

  function preBlock(obj) {
    var pre = el("pre", "json");
    try { pre.textContent = JSON.stringify(obj, null, 2); } catch (e) { pre.textContent = String(obj); }
    return pre;
  }

  function copyBtn(getText) {
    var b = el("button", "btn ghost sm", "Copy JSON");
    b.type = "button";
    b.onclick = function () {
      var text = getText();
      if (navigator.clipboard && navigator.clipboard.writeText) {
        navigator.clipboard.writeText(text).then(function () { b.textContent = "Copied"; },
          function () { b.textContent = "Copy failed"; });
      } else { b.textContent = "Clipboard unavailable"; }
      setTimeout(function () { b.textContent = "Copy JSON"; }, 1600);
    };
    return b;
  }

  function feedbackBar(domainId, eventId, input, prediction, container) {
    var bar = el("div", "fb");
    var up = el("button", "btn ghost sm", "👍 Correct");
    var down = el("button", "btn ghost sm", "👎 Wrong");
    var note = el("input", "note", "");
    note.placeholder = "optional note (what should it have said?)";
    var status = el("span", "fbstatus", "");
    var result = el("span", "pill", "");

    function send(verdict) {
      status.textContent = "saving…";
      api("/v1/feedback", {
        method: "POST",
        body: {
          domain: domainId, event_id: eventId, verdict: verdict, note: note.value || null,
          input: input, prediction: prediction
        }
      }).then(function (r) {
        status.textContent = "thanks — captured as feedback #" + r.id;
      }).catch(function (e) {
        status.textContent = "feedback failed: " + e.message;
      });
    }
    up.onclick = function () { send("accept"); };
    down.onclick = function () { send("reject"); };
    bar.appendChild(up); bar.appendChild(down); bar.appendChild(note); bar.appendChild(status);
    container.appendChild(bar);
    return result;
  }

  /* -------------------------------------------------------------- support run */
  var supportForm = $("supportForm");
  supportForm.onsubmit = function (ev) {
    ev.preventDefault();
    var payload = {};
    ["ticket_id", "customer_tier", "channel", "subject", "body"].forEach(function (k) {
      payload[k] = supportForm.elements[k].value;
    });
    var btn = $("supportRun"); btn.disabled = true; btn.textContent = "Running…";
    $("supportClock").textContent = "…";
    var t0 = performance.now();
    api("/v1/triage", { method: "POST", body: payload }).then(function (res) {
      $("supportClock").textContent = "round-trip " + (performance.now() - t0).toFixed(1) + " ms";
      renderSupport(res, payload);
    }).catch(function (e) {
      $("supportClock").textContent = "error";
      renderError("supportOut", e);
    }).then(function () {
      btn.disabled = false; btn.textContent = "Run triage";
    });
  };
  $("supportClear").onclick = function () { supportForm.reset(); };

  function renderSupport(res, input) {
    state.lastSupport = res;
    var out = $("supportOut");
    out.innerHTML = "";
    out.appendChild(el("h2", null, "Prediction"));
    var head = el("div", "headrow");
    head.appendChild(el("span", "pill ok", res.model_used));
    if (res.fallback_used) head.appendChild(el("span", "pill warn", "teacher fallback used"));
    if (res.is_synthetic_stub) head.appendChild(el("span", "pill stub", "synthetic stub"));
    head.appendChild(el("span", "pill", "total " + ms(res.latency_trace_ms.total_e2e_ms)));
    out.appendChild(head);

    var p = res.prediction || {};
    out.appendChild(kvGrid([
      ["category", p.category, "accent"],
      ["urgency", p.urgency, p.urgency === "p0_critical" ? "gold" : ""],
      ["routing_team", p.routing_team, ""],
      ["sentiment", p.sentiment, ""],
      ["requires_escalation", String(p.requires_escalation), p.requires_escalation ? "gold" : "green"],
      ["affected_component", p.affected_component, ""]
    ]));

    if (p.summary_rationale) {
      var s = el("div", "kv");
      var cell = el("div", "cell");
      cell.style.gridColumn = "1 / -1";
      cell.appendChild(el("div", "k", "summary_rationale"));
      cell.appendChild(el("div", "v", p.summary_rationale));
      s.appendChild(cell);
      out.appendChild(s);
    }

    out.appendChild(el("div", "sectionlabel", "Per-step latency"));
    out.appendChild(latencyBars(res.latency_trace_ms));
    out.appendChild(el("div", "sectionlabel", "Raw JSON (schema-validated)"));
    out.appendChild(preBlock(res.prediction));

    var acts = el("div", "actions");
    acts.style.marginTop = "12px";
    acts.appendChild(copyBtn(function () { return JSON.stringify(res.prediction, null, 2); }));
    out.appendChild(acts);

    feedbackBar("support", input.ticket_id, input, res.prediction, out);
  }

  function renderError(containerId, e) {
    var out = $(containerId);
    out.innerHTML = "";
    out.appendChild(el("h2", null, "Error"));
    var b = el("div", "banner");
    b.style.borderColor = "rgba(248,113,113,.4)";
    b.style.background = "rgba(248,113,113,.08)";
    b.style.color = "#fecaca";
    b.innerHTML = "<b>Request failed" + (e.status ? " (HTTP " + e.status + ")" : "") + ":</b> " + esc(e.message);
    out.appendChild(b);
  }

  /* --------------------------------------------------------------- f1 run */
  var f1Form = $("f1Form");
  f1Form.onsubmit = function (ev) {
    ev.preventDefault();
    var payload = {
      event_id: f1Form.elements.event_id.value,
      session_phase: f1Form.elements.session_phase.value,
      channel: f1Form.elements.channel.value,
      lap_number: Number(f1Form.elements.lap_number.value),
      subject: f1Form.elements.subject.value,
      body: f1Form.elements.body.value
    };
    var btn = $("f1Run"); btn.disabled = true; btn.textContent = "Triaging…";
    $("f1Clock").textContent = "…";
    var t0 = performance.now();
    api("/v1/triage/f1", { method: "POST", body: payload }).then(function (res) {
      $("f1Clock").textContent = "round-trip " + (performance.now() - t0).toFixed(1) + " ms";
      renderF1(res, payload);
    }).catch(function (e) {
      $("f1Clock").textContent = "error";
      renderError("f1Out", e);
    }).then(function () {
      btn.disabled = false; btn.textContent = "Triage pit-wall event";
    });
  };

  function renderF1(res, input) {
    state.lastF1 = res;
    var out = $("f1Out");
    out.innerHTML = "";
    out.appendChild(el("h2", null, "Pit-wall call"));
    var p = res.prediction || {};
    var box = p.pit_stop_required === true;

    var call = el("div", "cell");
    call.style.border = "1px solid " + (box ? "rgba(248,113,113,.45)" : "rgba(52,211,153,.4)");
    call.style.background = box ? "rgba(248,113,113,.08)" : "rgba(52,211,153,.07)";
    call.style.borderRadius = "12px";
    call.style.padding = "14px 16px";
    call.style.marginBottom = "14px";
    call.appendChild(el("div", "k", "pit call · lap " + input.lap_number));
    var big = el("div", "big " + (box ? "gold" : "green"), box ? "BOX THIS LAP" : "STAY OUT");
    big.style.marginTop = "4px";
    call.appendChild(big);
    var sub = el("div", "v", p.pitwall_call_summary || "");
    sub.style.marginTop = "6px";
    sub.style.color = "var(--muted)";
    call.appendChild(sub);
    out.appendChild(call);

    var head = el("div", "headrow");
    head.appendChild(el("span", "pill " + (res.is_synthetic_stub ? "stub" : "live"), res.model_used));
    head.appendChild(el("span", "pill", "total " + ms(res.latency_trace_ms.total_e2e_ms)));
    out.appendChild(head);

    out.appendChild(kvGrid([
      ["category", p.category, "gold"],
      ["urgency", p.urgency, p.urgency === "box_this_lap_p0" ? "gold" : ""],
      ["routing_group", p.routing_group, ""],
      ["driver_tone", p.driver_tone, ""],
      ["car_subsystem", p.car_subsystem, ""],
      ["pit_stop_required", String(box), box ? "gold" : "green"]
    ]));

    out.appendChild(el("div", "sectionlabel", "Per-step latency"));
    out.appendChild(latencyBars(res.latency_trace_ms, "f1"));
    out.appendChild(el("div", "sectionlabel", "Raw JSON (guided-json schema)"));
    out.appendChild(preBlock(res.prediction));

    var acts = el("div", "actions");
    acts.style.marginTop = "12px";
    acts.appendChild(copyBtn(function () { return JSON.stringify(res.prediction, null, 2); }));
    out.appendChild(acts);
    feedbackBar("f1_pitwall", input.event_id, input, res.prediction, out);
  }

  /* ------------------------------------------------------------------- ops */
  function tile(label, value, sub) {
    var d = el("div", "stat");
    d.appendChild(el("div", "lab", label));
    d.appendChild(el("div", "val", value));
    if (sub) d.appendChild(el("div", "sub", sub));
    return d;
  }

  function refreshOps() {
    api("/v1/metrics/summary").then(function (m) {
      var stats = $("opsStats");
      stats.innerHTML = "";
      var d = m.derived || {};
      var lat = m.latency_ms || {};
      var e2e = lat["triage_total_ms"] || { p50: 0, p95: 0, count: 0 };
      stats.appendChild(tile("Requests", d.total_requests || 0, "since process start"));
      stats.appendChild(tile("p95 end-to-end", ms(e2e.p95), "n=" + (e2e.count || 0)));
      stats.appendChild(tile("Teacher fallback", pct(d.fallback_rate), "schema-failure escape hatch"));
      stats.appendChild(tile("Schema failures", pct(d.schema_failure_rate), "invalid JSON / schema"));

      var lbody = $("opsLatency").querySelector("tbody");
      lbody.innerHTML = "";
      Object.keys(lat).sort().forEach(function (name) {
        var s = lat[name];
        var tr = el("tr");
        tr.appendChild(el("td", "mono", name));
        tr.appendChild(el("td", null, ms(s.p50)));
        tr.appendChild(el("td", null, ms(s.p95)));
        tr.appendChild(el("td", null, ms(s.p99)));
        tr.appendChild(el("td", null, s.count));
        lbody.appendChild(tr);
      });
      if (!lbody.children.length) {
        var tr0 = el("tr"); var td0 = el("td", null, "no samples yet"); td0.colSpan = 5; tr0.appendChild(td0); lbody.appendChild(tr0);
      }

      var cbody = $("opsCounters").querySelector("tbody");
      cbody.innerHTML = "";
      var counters = m.counters || {};
      Object.keys(counters).sort().forEach(function (k) {
        var tr = el("tr");
        tr.appendChild(el("td", "mono", k));
        tr.appendChild(el("td", null, counters[k]));
        cbody.appendChild(tr);
      });
      if (!cbody.children.length) {
        var ctr = el("tr"); var ctd = el("td", null, "no counters yet"); ctd.colSpan = 2; ctr.appendChild(ctd); cbody.appendChild(ctr);
      }
      $("opsStamp").textContent = "updated " + new Date().toLocaleTimeString();
    }).catch(function (e) {
      $("opsStamp").textContent = "metrics error: " + e.message;
    });

    api("/v1/logs?limit=15").then(function (d) {
      var body = $("opsLogs").querySelector("tbody");
      body.innerHTML = "";
      (d.logs || []).forEach(function (r) {
        var tr = el("tr");
        tr.appendChild(el("td", null, r.id));
        tr.appendChild(el("td", "mono", r.ticket_id));
        tr.appendChild(el("td", null, r.model_id));
        tr.appendChild(el("td", null, ms(r.latency_trace.total_e2e_ms)));
        var td = el("td");
        var tag = el("span", "tag " + (r.is_schema_compliant ? "ok" : "bad"),
          r.is_schema_compliant ? "valid" : "invalid");
        td.appendChild(tag);
        tr.appendChild(td);
        body.appendChild(tr);
      });
      if (!body.children.length) {
        var tr0 = el("tr"); var td0 = el("td", null, "no requests yet — run a ticket"); td0.colSpan = 5; tr0.appendChild(td0); body.appendChild(tr0);
      }
    });

    api("/v1/feedback?limit=10").then(function (d) {
      var body = $("opsFeedback").querySelector("tbody");
      body.innerHTML = "";
      (d.feedback || []).forEach(function (r) {
        var tr = el("tr");
        tr.appendChild(el("td", null, r.id));
        tr.appendChild(el("td", null, r.domain));
        tr.appendChild(el("td", "mono", r.event_id));
        var td = el("td");
        td.appendChild(el("span", "tag " + (r.verdict === "accept" ? "ok" : "warn"), r.verdict));
        tr.appendChild(td);
        body.appendChild(tr);
      });
      if (!body.children.length) {
        var tr0 = el("tr"); var td0 = el("td", null, "no feedback captured yet"); td0.colSpan = 4; tr0.appendChild(td0); body.appendChild(tr0);
      }
    });
  }

  $("opsRefresh").onclick = refreshOps;
  setInterval(function () {
    if (state.tab === "ops" && $("opsAuto").checked) refreshOps();
  }, 5000);
})();
</script>
</body>
</html>
"""


def render_console_html() -> str:
    """Return the fully inlined console HTML (no external assets)."""
    return CONSOLE_HTML
