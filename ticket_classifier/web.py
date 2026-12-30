"""
A local web UI so you can type a real support ticket into a textbox and
watch the real pipeline run: real TF-IDF retrieval over the full ~19,000
ticket pool, the real prompt that gets sent, and the real prediction an
LLM returns — Claude, OpenAI, or Gemini, selectable per request.

This is the "real" counterpart to the browser-only lab in
docs/architecture.html, which simulates retrieval client-side over a
40-ticket sample so it can run with no server and no API key. This file
calls the actual classify_ticket() from classify.py — the same function
eval.py uses — so what you see here is exactly what the CLI and the eval
harness are doing, just with a textbox instead of --subject/--body flags.

Every provider's API key lives only in this Python process's environment
— never sent to the browser. The browser only ever talks to this local
server, and this server is the only thing that talks to any LLM.

Run it:
    export ANTHROPIC_API_KEY=sk-ant-...    # at least one of these three
    export OPENAI_API_KEY=sk-...
    export GEMINI_API_KEY=...
    python3 -m ticket_classifier.web
    # then open http://127.0.0.1:5050
"""

from __future__ import annotations

import json
import os
import sys
from datetime import datetime, timezone

from flask import Flask, jsonify, render_template_string, request

from ticket_classifier import config, providers
from ticket_classifier.classify import DEFAULT_EVAL_FIXES, DEFAULT_STATIC_PROMPT, classify_ticket
from ticket_classifier.data import load_dataset, split_pool_and_eval
from ticket_classifier.eval import run_eval
from ticket_classifier.retrieval import TicketRetriever

app = Flask(__name__)

# Built once at startup, reused for every request — refitting a TF-IDF
# index per request would be wasteful and slow. This mirrors the "build
# once, query many times" pattern documented in retrieval.py.
_retriever: TicketRetriever | None = None
_eval_set = None

# One client per provider, built at startup — but only for providers whose
# API key is actually set. Missing a key doesn't crash the app; that
# provider just isn't in _clients, and requests naming it get a clear
# error instead of the app failing to start. This mirrors the single
# ANTHROPIC_API_KEY check the app used to do, generalized to three keys.
_clients: dict[str, object] = {}

# Each evaluated ticket is one real Claude call — cap what the web UI can
# trigger with one click so a stray click doesn't fire off the whole
# 1,000-ticket held-out set. Run eval.py directly from the CLI (no cap)
# for a full-scale run.
MAX_WEB_EVAL_SAMPLE = 30

# Prompt Editor state — components 1 and 2 of the three-part prompt (see
# the module comment above classify.py's DEFAULT_STATIC_PROMPT). Held in
# memory for the running session, and mirrored to PROMPT_OVERRIDES_PATH
# on disk so a Save survives a server restart. Component 3 (the retrieved
# examples + ticket) is never stored here — it's generated fresh by
# classify_ticket() on every call.
_static_prompt: str = DEFAULT_STATIC_PROMPT
_eval_fixes: str = DEFAULT_EVAL_FIXES
PROMPT_OVERRIDES_PATH = config.PROJECT_ROOT / "prompt_overrides.json"


def _load_prompt_overrides() -> None:
    """Load saved Prompt Editor state from disk, or fall back to classify.py's defaults."""
    global _static_prompt, _eval_fixes
    if PROMPT_OVERRIDES_PATH.exists():
        try:
            data = json.loads(PROMPT_OVERRIDES_PATH.read_text())
            _static_prompt = data.get("static_prompt", DEFAULT_STATIC_PROMPT)
            _eval_fixes = data.get("eval_fixes", DEFAULT_EVAL_FIXES)
            print(f"Loaded saved prompt overrides from {PROMPT_OVERRIDES_PATH}", file=sys.stderr)
            return
        except Exception as e:
            print(f"Could not read {PROMPT_OVERRIDES_PATH} ({e}) — using defaults.", file=sys.stderr)
    _static_prompt = DEFAULT_STATIC_PROMPT
    _eval_fixes = DEFAULT_EVAL_FIXES


def _save_prompt_overrides(static_prompt: str, eval_fixes: str) -> None:
    """Update the in-memory Prompt Editor state and persist it to disk."""
    global _static_prompt, _eval_fixes
    _static_prompt = static_prompt
    _eval_fixes = eval_fixes
    PROMPT_OVERRIDES_PATH.write_text(
        json.dumps({"static_prompt": static_prompt, "eval_fixes": eval_fixes}, indent=2)
    )


# Eval History — a persistent, append-only log of every real eval run,
# each entry pairing the "fix" (eval_fixes text) that was tested with the
# "issues" it left behind (the mismatches from that run) and the
# resulting metrics. This is what the Eval History tab reads from. Unlike
# the Prompt Editor state (one current value, overwritten on Save), this
# is a growing log — every /api/eval call appends a new entry, never
# overwrites a previous one.
EVAL_HISTORY_PATH = config.PROJECT_ROOT / "eval_history.json"


def _summarize_issues(cases: list[dict]) -> list[str]:
    """
    Compact, human-readable lines describing what went wrong in an eval
    run — one per mismatched field, e.g. "queue: Returns and Exchanges ->
    Product Support (Datenschutzprotokolle...)". This is the "issues"
    half of an Eval History entry; eval_fixes is the "fixes" half.
    """
    issues = []
    for c in cases:
        subj = (c.get("subject") or "").strip() or "(no subject)"
        subj = subj[:40]
        if c["true_queue"] != c["pred_queue"]:
            issues.append(f"queue: {c['true_queue']} → {c['pred_queue']} ({subj})")
        if c["true_priority"] != c["pred_priority"]:
            issues.append(f"priority: {c['true_priority']} → {c['pred_priority']} ({subj})")
        if c["true_type"] != c["pred_type"]:
            issues.append(f"type: {c['true_type']} → {c['pred_type']} ({subj})")
    return issues


def _load_eval_history() -> list[dict]:
    if EVAL_HISTORY_PATH.exists():
        try:
            return json.loads(EVAL_HISTORY_PATH.read_text())
        except Exception as e:
            print(f"Could not read {EVAL_HISTORY_PATH} ({e}) — treating history as empty.", file=sys.stderr)
    return []


def _append_eval_history(entry: dict) -> None:
    history = _load_eval_history()
    history.append(entry)
    EVAL_HISTORY_PATH.write_text(json.dumps(history, indent=2))


def _data_profile(df) -> dict:
    """Counts and sample tickets for the Overview tab, computed from the dataset itself."""
    def counts(column: str, order: list[str] | None = None) -> list[dict]:
        c = df[column].value_counts()
        if order:
            c = c.reindex(order, fill_value=0)
        return [{"name": str(k), "n": int(v), "pct": round(100 * v / len(df), 1),
                 "width": round(100 * v / c.max(), 1)} for k, v in c.items()]

    short = df[(df.language == "en") & (df.subject != "") & df.body.str.len().between(150, 420)
               & ~df.body.str.contains("\\n", regex=False)]
    samples = []
    for queue in ["Billing and Payments", "IT Support", "Returns and Exchanges"]:
        rows = short[short.queue == queue]
        if len(rows):
            r = rows.iloc[0]
            samples.append({k: str(r[k]) for k in ["subject", "body", "queue", "priority", "type"]}
                           | {"tags": [str(r[f"tag_{i}"]) for i in range(1, 9) if isinstance(r[f"tag_{i}"], str)]})
    return {
        "total": len(df),
        "no_subject": int((df.subject == "").sum()),
        "median_words": int(df.body.str.split().str.len().median()),
        "queues": counts("queue"),
        "priorities": counts("priority", config.PRIORITIES),
        "types": counts("type"),
        "languages": counts("language"),
        "samples": samples,
    }


_profile: dict = {}


def _init() -> None:
    global _retriever, _eval_set, _profile
    print("Loading dataset and building retrieval index over the full reference pool...", file=sys.stderr)
    df = load_dataset()
    _profile = _data_profile(df)
    pool, _eval_set = split_pool_and_eval(df)
    _retriever = TicketRetriever(pool)

    for provider in config.PROVIDERS:
        try:
            _clients[provider] = providers.build_client(provider)
            print(f"  {provider}: ready ({config.PROVIDER_ENV_VARS[provider]} is set)", file=sys.stderr)
        except RuntimeError:
            print(f"  {provider}: unavailable ({config.PROVIDER_ENV_VARS[provider]} not set)", file=sys.stderr)
    if not _clients:
        print(
            "Warning: no provider API keys are set at all. Set at least one of "
            f"{list(config.PROVIDER_ENV_VARS.values())} or every classify/eval call will fail.",
            file=sys.stderr,
        )

    _load_prompt_overrides()
    print(f"Ready — indexed {len(pool)} tickets, {len(_eval_set)} held out for eval.", file=sys.stderr)


def _get_client(provider: str):
    """
    Look up the pre-built client for a provider, or raise a clear error
    naming the missing env var. Centralizing this means /api/classify and
    /api/eval give the identical error message for "you picked a provider
    whose key isn't set" instead of each writing their own.
    """
    if provider not in config.PROVIDERS:
        raise ValueError(f"Unknown provider {provider!r}. Valid providers: {config.PROVIDERS}")
    client = _clients.get(provider)
    if client is None:
        env_var = config.PROVIDER_ENV_VARS[provider]
        raise RuntimeError(f"{env_var} is not set on the server — required to use the {provider!r} provider. Export it and restart the app.")
    return client


PAGE = """
<!doctype html>
<title>Ticket Classifier — Live</title>
<style>
  :root {
    --bg: #FDFCF9; --surface: #F5F3EE; --surface-2: #FDFCF9;
    --ink: #141412; --ink-muted: #4A4842; --border: #E2E2DE;
    --accent: #B87214; --accent-soft: #FDE9C0;
    --accent-2: #3D9E6A; --accent-2-soft: #E4F5ED;
    --warn: #7A4F10; --warn-soft: #FDE9C0;
    --code-bg: #F5F3EE; --err: #C94040; --err-soft: #FCEAEA;
    --font-mono: "JetBrains Mono", ui-monospace, "SF Mono", Consolas, monospace;
    --font-sans: "Plus Jakarta Sans", -apple-system, BlinkMacSystemFont, sans-serif;
  }
  * { box-sizing: border-box; }
  body { margin:0; background:var(--bg); color:var(--ink); font-family:var(--font-sans);
         font-size:15.5px; line-height:1.6; }
  .wrap { max-width: 900px; margin: 0 auto; padding: 40px 24px 72px; }

  .provider-bar {
    display:flex; align-items:center; gap:10px; justify-content:center;
    background:var(--surface-2); border-bottom:1px solid var(--border);
    padding:10px 16px; position:sticky; top:0; z-index:10;
  }
  .provider-bar-label { font-family:var(--font-mono); font-size:11px; text-transform:uppercase;
    letter-spacing:.06em; color:var(--ink-muted); }
  .provider-bar select { font-family:var(--font-mono); font-size:13px; font-weight:600;
    color:var(--ink); background:var(--surface); border:1px solid var(--border); border-radius:7px;
    padding:6px 10px; cursor:pointer; }
  .provider-bar select option:disabled { color:var(--ink-muted); }
  #providerStatus { font-family:var(--font-mono); font-size:11.5px; color:var(--ink-muted); }
  #providerStatus.warn { color:var(--warn); }
  .eyebrow { font-family:var(--font-mono); font-size:11px; letter-spacing:.09em;
             text-transform:uppercase; color:var(--accent); margin:0 0 10px; }
  h1 { font-family:var(--font-mono); font-size:28px; font-weight:600; margin:0 0 10px; }
  .sub { color:var(--ink-muted); max-width:65ch; margin:0 0 28px; font-size:15px; }
  .sub code { font-family:var(--font-mono); font-size:.92em; }
  form { background:var(--surface); border:1px solid var(--border); border-radius:12px;
         padding:20px; margin-bottom:24px; }
  label { display:block; font-family:var(--font-mono); font-size:11px; text-transform:uppercase;
          letter-spacing:.05em; color:var(--ink-muted); margin:14px 0 6px; }
  label:first-child { margin-top: 0; }
  input[type=text], textarea {
    width:100%; font-family:var(--font-sans); font-size:14.5px; color:var(--ink);
    background:var(--surface-2); border:1px solid var(--border); border-radius:8px;
    padding:10px 12px; resize:vertical;
  }
  textarea { min-height:100px; }
  .row { display:flex; gap:18px; align-items:center; margin-top:14px; flex-wrap:wrap; }
  .row .kfield { display:flex; align-items:center; gap:8px; font-family:var(--font-mono); font-size:12px; color:var(--ink-muted); }
  .row .kfield input[type=number] { width:56px; padding:6px 8px; font-family:var(--font-mono);
    background:var(--surface-2); border:1px solid var(--border); border-radius:6px; color:var(--ink); }
  button { font-family:var(--font-mono); font-size:13.5px; font-weight:600; letter-spacing:.02em;
           background:#E8A020; color:#fff; border:none; border-radius:8px;
           padding:10px 20px; cursor:pointer; }
  button:disabled { opacity:.55; cursor:default; }
  button:hover:not(:disabled) { filter:brightness(1.08); }

  #status { font-family:var(--font-mono); font-size:13px; color:var(--ink-muted); margin: 0 0 16px; min-height: 18px; }
  #status.err { color: var(--err); }

  .card { background:var(--surface); border:1px solid var(--border); border-radius:12px;
          padding:18px 20px; margin-bottom:18px; }
  .card h2 { font-family:var(--font-mono); font-size:13.5px; font-weight:600; margin:0 0 4px; }
  .card .hint { color:var(--ink-muted); font-size:12.5px; margin:0 0 14px; }

  .badges { display:flex; gap:8px; flex-wrap:wrap; margin-bottom: 4px; }
  .badge { font-family:var(--font-mono); font-size:12.5px; padding:5px 11px; border-radius:999px;
           background:var(--accent-soft); color:var(--accent); border:1px solid transparent; }
  .badge.pri-high { background:var(--err-soft); color:var(--err); }
  .badge.pri-medium { background:var(--warn-soft); color:var(--warn); }
  .badge.pri-low { background:var(--accent-2-soft); color:var(--accent-2); }
  .tags { display:flex; gap:6px; flex-wrap:wrap; margin-top:10px; }
  .tag { font-size:12px; padding:3px 9px; border-radius:6px; background:var(--surface-2);
         border:1px solid var(--border); color:var(--ink-muted); }

  ol.results { list-style:none; margin:0; padding:0; display:flex; flex-direction:column; gap:10px; }
  ol.results li { background:var(--surface-2); border:1px solid var(--border); border-radius:8px; padding:10px 12px; }
  .r-top { display:flex; justify-content:space-between; gap:10px; }
  .r-subject { font-size:13.5px; font-weight:500; }
  .r-score { font-family:var(--font-mono); font-size:11.5px; color:var(--accent); white-space:nowrap; }
  .r-meta { font-family:var(--font-mono); font-size:11px; color:var(--ink-muted); margin-top:3px; }

  pre { margin:0; background:var(--code-bg); border:1px solid var(--border); border-radius:8px;
        padding:14px 16px; font-family:var(--font-mono); font-size:12px; line-height:1.6;
        max-height:420px; overflow:auto; white-space:pre-wrap; word-break:break-word; }
  #results { display:none; }

  .eval-form { display:flex; gap:14px; align-items:flex-end; flex-wrap:wrap; margin-bottom: 4px; }
  .eval-form .kfield { display:flex; flex-direction:column; gap:6px; font-family:var(--font-mono);
    font-size:11px; text-transform:uppercase; letter-spacing:.05em; color:var(--ink-muted); }
  .eval-form input[type=number] { width:80px; padding:8px 10px; font-family:var(--font-mono);
    font-size:14px; background:var(--surface-2); border:1px solid var(--border); border-radius:7px; color:var(--ink); }
  .eval-form input[type=text] { padding:8px 10px; font-family:var(--font-sans);
    font-size:13.5px; background:var(--surface-2); border:1px solid var(--border); border-radius:7px; color:var(--ink); }
  

  .history-item { border:1px solid var(--border); border-radius:10px; padding:14px 18px; margin-bottom:12px; background:var(--surface-2); }
  .history-top { display:flex; justify-content:space-between; align-items:baseline; flex-wrap:wrap; gap:8px; margin-bottom:8px; }
  .history-label { font-family:var(--font-mono); font-size:13.5px; font-weight:600; color:var(--ink); }
  .history-time { font-family:var(--font-mono); font-size:11px; color:var(--ink-muted); }
  .history-metrics { display:flex; gap:16px; flex-wrap:wrap; font-family:var(--font-mono); font-size:12px; color:var(--ink-muted); margin-bottom:8px; }
  .history-metrics b { color:var(--accent-2); font-weight:600; }
  .history-item details { margin-top:8px; }
  .history-item summary { cursor:pointer; font-family:var(--font-mono); font-size:11.5px; color:var(--accent); }
  .history-issues { list-style:none; margin:8px 0 0; padding:0; font-size:12px; color:var(--ink-muted); }
  .history-issues li { padding:3px 0; }
  .history-fixtext { margin-top:8px; background:var(--code-bg); border:1px solid var(--border); border-radius:7px; padding:10px 12px; font-family:var(--font-mono); font-size:11.5px; white-space:pre-wrap; word-break:break-word; }

  .stat-row { display:flex; gap:14px; flex-wrap:wrap; margin-bottom: 18px; }
  .stat { background:var(--surface-2); border:1px solid var(--border); border-radius:9px;
    padding:12px 16px; min-width:130px; }
  .stat .num { font-family:var(--font-mono); font-size:22px; font-weight:600; color:var(--accent-2); }
  .stat .label { font-size:11.5px; color:var(--ink-muted); margin-top:2px; }

  .table-wrap { overflow-x:auto; border:1px solid var(--border); border-radius:10px; }
  table.confusion { border-collapse:collapse; width:100%; font-size:12px; min-width:760px; }
  table.confusion th, table.confusion td { text-align:center; padding:7px 9px; border-bottom:1px solid var(--border);
    border-right:1px solid var(--border); font-variant-numeric:tabular-nums; }
  table.confusion th { font-family:var(--font-mono); font-size:10.5px; color:var(--ink-muted); background:var(--surface-2); }
  table.confusion td.rowhead { text-align:left; font-family:var(--font-mono); font-size:10.5px; color:var(--ink-muted);
    background:var(--surface-2); white-space:nowrap; }
  table.confusion td.diag { background:var(--accent-2-soft); color:var(--accent-2); font-weight:600; }
  table.confusion td.zero { color:var(--border); }

  table.cases { border-collapse:collapse; width:100%; font-size:12.5px; min-width:820px; }
  table.cases th, table.cases td { text-align:left; padding:9px 12px; border-bottom:1px solid var(--border); vertical-align:top; }
  table.cases thead th { font-family:var(--font-mono); font-size:10.5px; text-transform:uppercase;
    letter-spacing:.05em; color:var(--ink-muted); background:var(--surface-2); white-space:nowrap; }
  table.cases td.subject-cell { max-width:260px; color:var(--ink-muted); }
  table.cases td.num-cell { font-family:var(--font-mono); color:var(--ink-muted); }
  table.cases .cell-match { color:var(--accent-2); }
  table.cases .cell-mismatch { color:var(--err); }
  table.cases .cell-mismatch .arrow { color:var(--ink-muted); margin:0 3px; }
  table.cases tbody tr:hover { background:var(--surface-2); }

  .factor { margin-bottom:18px; }
  .factor:last-child { margin-bottom:0; }
  .factor-top { display:flex; justify-content:space-between; align-items:baseline; font-size:13.5px; margin-bottom:6px; }
  .factor-top .fname { color:var(--ink); }
  .factor-top .fname b { color:var(--warn); font-weight:600; }
  .factor-top .fval { font-family:var(--font-mono); font-size:16px; font-weight:600; color:var(--warn); font-variant-numeric:tabular-nums; }
  .factor-bar { height:6px; border-radius:3px; background:var(--border); overflow:hidden; }
  .factor-bar-fill { height:100%; border-radius:3px; background:var(--warn); }
  .conf-note { font-size:12px; color:var(--ink-muted); margin:6px 0 0; }

  .prompt-editor label .part-desc { color:var(--ink-muted); font-weight:normal; text-transform:none; letter-spacing:normal; }
  textarea.mono-editor { font-family:var(--font-mono); font-size:12.5px; line-height:1.55; }
  textarea#staticPromptBox { min-height:190px; }
  textarea#evalFixesBox { min-height:100px; }
  button.btn-secondary { background:var(--surface-2); color:var(--ink); border:1px solid var(--border); }
  #promptEditorStatus { font-family:var(--font-mono); font-size:12px; color:var(--ink-muted); }

  details.practices summary { cursor:pointer; font-family:var(--font-mono); font-size:13.5px; font-weight:600; color:var(--ink); list-style:none; }
  details.practices summary::-webkit-details-marker { display:none; }
  details.practices summary::before { content: "▸ "; color:var(--accent); }
  details.practices[open] summary::before { content: "▾ "; }
  details.practices summary .part-desc { color:var(--ink-muted); font-weight:normal; }
  details.practices h3 { font-family:var(--font-mono); font-size:12px; text-transform:uppercase;
    letter-spacing:.05em; color:var(--accent-2); margin:18px 0 6px; }
  details.practices h3:first-of-type { margin-top:16px; }
  ul.practices-list { margin:0; padding-left:20px; font-size:13.5px; color:var(--ink-muted); }
  ul.practices-list li { margin-bottom:6px; }
  ul.practices-list b { color:var(--ink); }

  .tabbar { display:flex; gap:4px; border-bottom:1px solid var(--border); margin-bottom:24px; }
  .tab {
    font-family:var(--font-mono); font-size:13.5px; font-weight:600; letter-spacing:.02em;
    background:transparent; color:var(--ink-muted); border:none; border-bottom:2px solid transparent;
    padding:10px 4px; margin-bottom:-1px; cursor:pointer;
  }
  .tab + .tab { margin-left:22px; }
  .tab:hover { color:var(--ink); }
  .tab.active { color:var(--accent); border-bottom-color:var(--accent); }

  .layout { display:flex; min-height:100vh; }
  .sidebar { width:200px; flex:none; position:sticky; top:0; height:100vh; padding:24px 12px;
    background:var(--surface); border-right:1px solid var(--border); }
  .side-title { font-weight:600; margin:0 10px 18px; }
  .side-tab { display:block; width:100%; text-align:left; margin-bottom:6px; padding:10px 12px;
    font-family:var(--font-sans); background:transparent; color:var(--ink-muted); border-radius:10px; }
  button.side-tab { background:transparent; color:var(--ink-muted); }
  button.side-tab.active { background:var(--accent-soft); color:#7A4F10; }
  .main { flex:1; min-width:0; }
  .overview table { width:100%; border-collapse:collapse; font-size:14px; }
  .overview th, .overview td { text-align:left; padding:8px 10px; border-bottom:1px solid var(--border); vertical-align:top; }
  .overview ul, .overview ol { margin:0; padding-left:20px; }
  @media (max-width:700px) { .layout { display:block; }
    .sidebar { width:auto; height:auto; position:static; } }

  .flow { display:flex; align-items:stretch; gap:6px; }
  .node { flex:1; min-width:0; background:#FDFCF9; border:1px solid #C8C8C2; border-radius:12px; padding:10px; font-size:12.5px; line-height:1.45; }
  .node b { display:block; font-size:13px; margin-bottom:4px; }
  .node.model { background:#FDE9C0; border-color:#E8A020; }
  .arrow-h { align-self:center; color:var(--ink-muted); }
  .branch { display:grid; grid-template-columns:1fr 1fr; gap:12px; margin-top:8px; }
  .down { text-align:center; color:var(--ink-muted); margin:6px 0; }
  .bars { display:grid; grid-template-columns:max-content 1fr max-content; gap:8px 12px; align-items:center; font-size:12.5px; margin-bottom:6px; }
  .bar { height:12px; background:#B87214; border-radius:0 4px 4px 0; }
  .bars .v { font-variant-numeric:tabular-nums; color:var(--ink-muted); text-align:right; }
  .overview h3 { font-size:13px; margin:18px 0 8px; }
  .ticket { background:#FDFCF9; border:1px solid var(--border); border-radius:12px; padding:12px 14px; margin-top:10px; font-size:13.5px; }
  .ticket p { margin:4px 0 8px; color:var(--ink-muted); }
  @media (max-width:760px) { .flow { flex-direction:column; } .arrow-h { transform:rotate(90deg); } .branch { grid-template-columns:1fr; } }
</style>

<div class="layout">
<nav class="sidebar">
  <p class="side-title">Ticket Classifier</p>
  <button type="button" class="side-tab active" data-view="overview">Overview</button>
  <button type="button" class="side-tab" data-view="app">Classifier</button>
</nav>
<main class="main">

<section id="view-overview" class="view">
<div class="wrap overview">
  <p class="eyebrow">Overview</p>
  <h1>Support Ticket Classifier</h1>
  <p class="sub">Support teams lose time reading each ticket just to decide where it goes. This project asks how well a language model can do that sorting, and whether it can be trusted to do it alone.</p>

  <div class="card">
    <h2>The situation</h2>
    <p>A company's support inbox receives requests of every kind: a double charge, a broken laptop, a product return. Before anyone can help, someone has to read each one and decide which team gets it and how urgent it is.</p>
    <p>That step is repetitive, but mistakes cost something. A ticket in the wrong queue gets passed around while the customer waits, and an urgent one marked low can sit for days.</p>
    <p><b>The product question:</b> which tickets can be routed automatically, and which still need a person?</p>
    <p><b>The approach:</b> no model is trained. A general language model is shown similar tickets that were already labelled, then asked to label the new one. This is retrieval-augmented few-shot classification. Changing the examples or instructions changes the behaviour, with no retraining.</p>
  </div>

  <div class="card">
    <h2>What it predicts</h2>
    <table>
      <tr><th>Queue</th><td>Which of 10 teams should handle it, such as Billing and Payments or IT Support</td></tr>
      <tr><th>Priority</th><td>Low, medium or high</td></tr>
      <tr><th>Type</th><td>Incident, Request, Problem or Change</td></tr>
      <tr><th>Tags</th><td>Free-text topic labels</td></tr>
    </table>
  </div>

  <div class="card">
    <h2>How one ticket is classified</h2>
    <div class="flow">
      <div class="node"><b>1. New ticket</b>Subject and body, as the customer wrote it</div><span class="arrow-h">&rarr;</span>
      <div class="node"><b>2. Retrieve</b>TF-IDF word matching finds the {{ default_k }} closest of {{ "{:,}".format(pool_size) }} past tickets</div><span class="arrow-h">&rarr;</span>
      <div class="node"><b>3. Build prompt</b>Instructions + fixes from past errors + those examples</div><span class="arrow-h">&rarr;</span>
      <div class="node model"><b>4. Language model</b>Claude, OpenAI or Gemini, answering in fixed JSON</div><span class="arrow-h">&rarr;</span>
      <div class="node"><b>5. Result</b>Queue, priority, type, tags and a confidence score</div>
    </div>
    <p class="hint" style="margin-top:12px">Confidence comes from how far the retrieved examples agree with the answer, not from what the model says about itself. Only step 4 costs money.</p>
  </div>

  <div class="card">
    <h2>How it is tested</h2>
    <div class="node" style="text-align:center"><b>{{ "{:,}".format(data.total) }} labelled tickets</b>split once, with a fixed random seed</div>
    <div class="down">&darr;</div>
    <div class="branch">
      <div class="node"><b>{{ "{:,}".format(pool_size) }} reference tickets (95%)</b>The only tickets retrieval can search</div>
      <div class="node"><b>{{ "{:,}".format(eval_set_size) }} held-out tickets (5%)</b>Never shown as examples</div>
    </div>
    <div class="down">&darr;</div>
    <div class="node" style="text-align:center"><b>Evaluate</b>Classify held-out tickets, compare with their real labels, read the mistakes, change one thing, run again</div>
  </div>

  <div class="card">
    <h2>What is in the data</h2>
    <p>Customer Support Tickets by Tobi-Bueck (Hugging Face), licensed CC BY-NC 4.0: non-commercial use, with credit. Each row has a subject, a body, the agent's reply (not used here), type, queue, priority, language and up to 8 tags.</p>
    <p><b>{{ "{:,}".format(data.total) }}</b> tickets &middot; typical body <b>{{ data.median_words }}</b> words &middot; <b>{{ "{:,}".format(data.no_subject) }}</b> have no subject &middot; {% for l in data.languages %}<b>{{ l.pct }}%</b> {{ {"en": "English", "de": "German"}.get(l.name, l.name) }}{% if not loop.last %}, {% endif %}{% endfor %}</p>
    {% for title, rows in [("Tickets by queue", data.queues), ("By priority", data.priorities), ("By type", data.types)] %}
    <h3>{{ title }}</h3>
    <div class="bars">
      {% for r in rows %}
      <span>{{ r.name }}</span><span><div class="bar" style="width:{{ r.width }}%" title="{{ r.name }}: {{ r.n }} tickets"></div></span><span class="v">{{ "{:,}".format(r.n) }} &middot; {{ r.pct }}%</span>
      {% endfor %}
    </div>
    {% endfor %}
    <p class="hint">The queues are very uneven, so rare ones such as Human Resources have few examples to retrieve.</p>
    <h3>Sample tickets</h3>
    {% for t in data.samples %}
    <div class="ticket">
      <b>{{ t.subject }}</b>
      <p>{{ t.body }}</p>
      <div class="badges"><span class="badge">{{ t.queue }}</span><span class="badge pri-{{ t.priority }}">{{ t.priority }} priority</span><span class="badge">{{ t.type }}</span></div>
      <div class="tags">{% for tag in t.tags %}<span class="tag">{{ tag }}</span>{% endfor %}</div>
    </div>
    {% endfor %}
  </div>

  <div class="card">
    <h2>Results so far (30 tickets each, August 2026)</h2>
    <table>
      <tr><th>Model</th><th>Queue</th><th>Priority</th><th>Type</th></tr>
      <tr><td>gpt-5.6</td><td>70%</td><td>77%</td><td>77%</td></tr>
      <tr><td>gemini-3.6-flash</td><td>70%</td><td>73%</td><td>77%</td></tr>
      <tr><td>claude-opus-5</td><td>67%</td><td>67%</td><td>73%</td></tr>
    </table>
    <p class="hint" style="margin-top:10px">The sample is too small to separate these models with confidence.</p>
  </div>

  <div class="card">
    <h2>What was learned</h2>
    <ul>
      <li>Showing 8 examples instead of 5 raised priority accuracy by 10 points.</li>
      <li>Results from 15 tickets looked much better than the same models on 30.</li>
      <li>The queues are uneven: the largest has 22 times as many tickets as the smallest.</li>
    </ul>
  </div>

  <div class="card">
    <h2>In the Classifier tab</h2>
    <table>
      <tr><th>Prompt Editor</th><td>Change the instructions and test the effect</td></tr>
      <tr><th>Classify</th><td>Try one ticket and see the examples, confidence and full prompt</td></tr>
      <tr><th>Eval Harness</th><td>Grade predictions on held-out tickets</td></tr>
      <tr><th>Eval History</th><td>Compare saved runs</td></tr>
    </table>
  </div>

  <div class="card">
    <h2>Limits and next steps</h2>
    <p>At about 70% queue accuracy it should not route tickets on its own. Still to do: a curated test set, a check that high confidence means high accuracy, and sending unsure tickets to a person.</p>
  </div>
</div>
</section>

<section id="view-app" class="view" style="display:none;">
<div class="provider-bar">
  <span class="provider-bar-label">LLM Provider</span>
  <select id="providerSelect"></select>
  <span class="provider-bar-label">Model</span>
  <select id="modelSelect"></select>
  <span id="providerStatus"></span>
</div>

<div class="wrap">
  <p class="eyebrow">learn-evals · live</p>
  <h1>Ticket Classifier</h1>
  <p class="sub">
    Type a real support request below. This calls the real pipeline —
    <code>retrieval.py</code> searches the actual ~{{ pool_size }}-ticket
    reference pool, <code>classify.py</code> builds the real prompt and sends it
    to whichever provider is selected above. Nothing here is simulated.
  </p>

  <div class="card prompt-editor">
    <h2>Prompt Editor</h2>
    <p class="hint">
      The prompt Claude receives is three things glued together. Edit the first two below —
      changes apply immediately on the next Classify or Run Eval, no Save needed to test a
      hypothesis. Save persists them to disk so they survive a server restart.
    </p>

    <label for="staticPromptBox">1. Static system prompt <span class="part-desc">— the baseline taxonomy/instructions</span></label>
    <textarea id="staticPromptBox" class="mono-editor">{{ static_prompt }}</textarea>

    <label for="evalFixesBox">2. Eval-driven fixes <span class="part-desc">— guidance learned from real eval failures, starts empty</span></label>
    <textarea id="evalFixesBox" class="mono-editor" placeholder="e.g. disambiguation rules for confusable queues, priority heuristics learned from the Case details table...">{{ eval_fixes }}</textarea>

    <div class="row">
      <button type="button" id="savePromptBtn">Save</button>
      <button type="button" id="resetPromptBtn" class="btn-secondary">Reset to defaults</button>
      <span id="promptEditorStatus"></span>
    </div>
  </div>

  <div class="tabbar" role="tablist">
    <button type="button" class="tab active" id="tabBtnClassify" role="tab" aria-selected="true" aria-controls="tab-classify">Classify</button>
    <button type="button" class="tab" id="tabBtnEval" role="tab" aria-selected="false" aria-controls="tab-eval">Eval Harness</button>
    <button type="button" class="tab" id="tabBtnHistory" role="tab" aria-selected="false" aria-controls="tab-history">Eval History</button>
  </div>

  <div id="tab-classify" class="tab-panel" role="tabpanel" aria-labelledby="tabBtnClassify">
    <form id="form">
      <label for="subject">Subject</label>
      <input type="text" id="subject" placeholder="e.g. App crashes on launch after update" required>
      <label for="body">Body</label>
      <textarea id="body" placeholder="Describe the issue as the customer would write it..." required></textarea>
      <div class="row">
        <div class="kfield">k = <input type="number" id="k" min="1" max="10" value="{{ default_k }}"> examples</div>
        <button type="submit" id="submitBtn">Classify</button>
      </div>
    </form>

    <p id="status"></p>

    <div id="results">
      <div class="card">
        <h2>Predicted classification</h2>
        <p class="hint">Straight from Claude's schema-constrained JSON response — no parsing guesswork.</p>
        <div class="badges" id="predBadges"></div>
        <div class="tags" id="predTags"></div>
      </div>

      <div class="card">
        <h2>Classification confidence — per category</h2>
        <p class="hint" id="confRetrievalContext">How confident is the system in each of the three predicted categories, separately? Not self-reported by Claude — computed from how much the retrieved examples actually back up each prediction.</p>

        <div class="factor">
          <div class="factor-top"><span class="fname">Queue: <b id="confQueueCat"></b></span><span class="fval" id="confQueueVal"></span></div>
          <div class="factor-bar"><div class="factor-bar-fill" id="confQueueBar"></div></div>
          <p class="conf-note" id="confQueueNote"></p>
        </div>
        <div class="factor">
          <div class="factor-top"><span class="fname">Priority: <b id="confPriorityCat"></b></span><span class="fval" id="confPriorityVal"></span></div>
          <div class="factor-bar"><div class="factor-bar-fill" id="confPriorityBar"></div></div>
          <p class="conf-note" id="confPriorityNote"></p>
        </div>
        <div class="factor">
          <div class="factor-top"><span class="fname">Type: <b id="confTypeCat"></b></span><span class="fval" id="confTypeVal"></span></div>
          <div class="factor-bar"><div class="factor-bar-fill" id="confTypeBar"></div></div>
          <p class="conf-note" id="confTypeNote"></p>
        </div>
      </div>

      <div class="card">
        <h2>Retrieved examples</h2>
        <p class="hint">Real neighbors found by cosine similarity over the real TF-IDF index — these are what Claude saw as worked examples.</p>
        <ol class="results" id="retrievedList"></ol>
      </div>

      <div class="card">
        <h2>Final Aggregated Prompt</h2>
        <p class="hint">The complete prompt actually sent to the provider — static system prompt + eval-driven fixes + the retrieved examples and ticket, assembled in that order. Always the real, full text, not a reconstruction.</p>
        <pre id="promptBox"></pre>
      </div>
    </div>
  </div>

  <div id="tab-eval" class="tab-panel" style="display:none;" role="tabpanel" aria-labelledby="tabBtnEval">
    <p class="sub">
      Runs <code>classify_ticket()</code> on real tickets from the held-out Eval Set —
      {{ eval_set_size }} tickets the retrieval index has never seen — and grades each
      prediction against the ticket's real, known label. Each ticket is one real Claude
      call, so this is capped at {{ max_eval_sample }} per click; run
      <code>python3 -m ticket_classifier.eval</code> from the CLI for the full set.
      Uses whatever's currently in the Prompt Editor above, same as the Classify tab.
    </p>

    <form id="evalForm" class="eval-form">
      <div class="kfield">Sample size
        <input type="number" id="evalSample" min="1" max="{{ max_eval_sample }}" value="15">
      </div>
      <div class="kfield">Label <span class="part-desc">(optional — shown in Eval History)</span>
        <input type="text" id="evalLabel" placeholder="e.g. baseline, full fix v1, k=8" style="min-width:220px;">
      </div>
      <button type="submit" id="evalBtn">Run Eval</button>
    </form>
    <p id="evalStatus" style="font-family:var(--font-mono); font-size:13px; color:var(--ink-muted); margin: 10px 0 16px; min-height: 18px;"></p>

    <div id="evalResults" style="display:none;">
      <div class="stat-row">
        <div class="stat"><div class="num" id="statQueue">–</div><div class="label">Queue accuracy</div></div>
        <div class="stat"><div class="num" id="statPriority">–</div><div class="label">Priority accuracy</div></div>
        <div class="stat"><div class="num" id="statType">–</div><div class="label">Type accuracy</div></div>
        <div class="stat"><div class="num" id="statTags">–</div><div class="label">Tag overlap (Jaccard)</div></div>
      </div>
      <div class="card">
        <h2>Queue confusion matrix</h2>
        <p class="hint">Rows = true queue, columns = predicted queue. Diagonal (highlighted) = correct.</p>
        <div class="table-wrap">
          <table class="confusion" id="confusionTable"></table>
        </div>
      </div>

      <div class="card">
        <h2>Case details</h2>
        <p class="hint">Every evaluated ticket, actual (ground truth) vs. Agent (Claude's prediction), per category. Green = match, red = mismatch showing actual &rarr; agent.</p>
        <div class="table-wrap">
          <table class="cases" id="casesTable"></table>
        </div>
      </div>
    </div>

    <details class="card practices">
      <summary>Eval best practices <span class="part-desc">— reference notes, click to expand</span></summary>

      <h3>Golden-set size</h3>
      <p class="hint">
        General guidance is 50&ndash;100 test cases as a floor. By maturity stage: <b>20&ndash;50</b>
        for initial testing, <b>100&ndash;200</b> for production readiness, <b>500+</b> (split by
        category) for a large enterprise system. This project's held-out eval set is 1,000 tickets
        &mdash; solidly enterprise-scale &mdash; though each click here only samples up to
        {{ max_eval_sample }} to keep a single run's API cost low; run
        <code>python3 -m ticket_classifier.eval</code> from the CLI with a bigger <code>--sample</code>
        (or none, for the full 1,000) when you actually need that scale.
      </p>

      <h3>Golden-set quality</h3>
      <ul class="practices-list">
        <li><b>Quality over quantity</b> &mdash; real user language beats synthetic examples every time.</li>
        <li><b>Cover edge cases</b> &mdash; ambiguous tickets, malformed/empty input, rare queues &mdash;
          not just the easy majority-class cases.</li>
        <li><b>Keep it live</b> &mdash; add every real failure back in as it's found. That's exactly what
          the Eval-driven fixes box and the Eval History tab are for in this project: a failure isn't
          "handled" until it's captured somewhere that outlives the current session.</li>
      </ul>

      <h3>When an eval should run</h3>
      <ul class="practices-list">
        <li><b>On code changes</b> &mdash; e.g. in CI, before merging a change to retrieval, prompting, or the schema.</li>
        <li><b>On prompt edits</b> &mdash; exactly what the Prompt Editor above is for: edit, then Run Eval, before saving.</li>
        <li><b>On model/version switches</b> &mdash; exactly what the new Model selector at the top of the page is for: compare a provider or model change on the same sample before adopting it.</li>
        <li><b>On data or retrieval-index updates</b> &mdash; if the reference pool changes, re-check that retrieval quality (and downstream accuracy) didn't regress.</li>
        <li><b>On a schedule against production traffic</b> &mdash; a sampled, recurring check once this moves past a local tool.</li>
      </ul>

      <h3>Eval types, by frequency</h3>
      <ul class="practices-list">
        <li><b>Quick eval</b> &mdash; 10&ndash;20 cases, local, fast iteration. This tab's default sample of 15 is exactly this tier.</li>
        <li><b>Full eval</b> &mdash; 100+ cases from the golden set, run before merging a real change.</li>
        <li><b>Shadow eval</b> &mdash; real production traffic run in parallel, compared before a launch, without affecting what users see.</li>
      </ul>
    </details>
  </div>

  <div id="tab-history" class="tab-panel" style="display:none;" role="tabpanel" aria-labelledby="tabBtnHistory">
    <p class="sub">
      Every real eval run, logged automatically — the fix tested (whatever was in the
      Eval-driven fixes box), the metrics it produced, and the specific mismatches left
      behind. Newest first. This is the audit trail for "did that change actually help."
    </p>
    <div class="row" style="margin:0 0 20px;">
      <button type="button" id="refreshHistoryBtn" class="btn-secondary">Refresh</button>
      <button type="button" id="clearHistoryBtn" class="btn-secondary">Clear history</button>
      <span id="historyStatus" style="font-family:var(--font-mono); font-size:12px; color:var(--ink-muted);"></span>
    </div>
    <div id="historyList"></div>
  </div>
</div>

</section>
</main>
</div>

<script>
// ---- Sidebar: Overview / Classifier ----
document.querySelectorAll('.side-tab').forEach(btn => btn.addEventListener('click', () => {
  document.querySelectorAll('.side-tab').forEach(b => b.classList.toggle('active', b === btn));
  document.querySelectorAll('.view').forEach(v => v.style.display = v.id === 'view-' + btn.dataset.view ? '' : 'none');
  window.scrollTo(0, 0);
}));
</script>

<script>
// ---- Provider + model selectors (top of page — apply to both Classify and Eval) ----
const PROVIDERS = {{ providers_json | safe }};
const PROVIDER_LABELS = {{ provider_labels_json | safe }};
const AVAILABLE_PROVIDERS = new Set({{ available_providers_json | safe }});
const PROVIDER_MODELS = {{ provider_models_json | safe }};
const providerSelect = document.getElementById('providerSelect');
const modelSelect = document.getElementById('modelSelect');
const providerStatus = document.getElementById('providerStatus');

PROVIDERS.forEach(p => {
  const opt = document.createElement('option');
  opt.value = p;
  const available = AVAILABLE_PROVIDERS.has(p);
  opt.textContent = PROVIDER_LABELS[p] + (available ? '' : ' (no API key set)');
  opt.disabled = !available;
  providerSelect.appendChild(opt);
});
// Default to config.DEFAULT_PROVIDER (gemini / gemini-3.6-flash, set after
// the n=30 head-to-head eval comparison — see config.py) if its key is
// actually set on the server; otherwise fall back to the first available
// provider, so the page never opens on a disabled option.
const DEFAULT_PROVIDER = {{ default_provider_json | safe }};
const firstAvailable = AVAILABLE_PROVIDERS.has(DEFAULT_PROVIDER)
  ? DEFAULT_PROVIDER
  : PROVIDERS.find(p => AVAILABLE_PROVIDERS.has(p));
if (firstAvailable) providerSelect.value = firstAvailable;

// Model dropdown cascades from the provider dropdown — repopulated with
// that provider's curated list (config.PROVIDER_MODELS) every time the
// provider changes. First entry is that provider's default (see
// providers.py's call_llm() — None resolves the same way server-side, this
// just makes the default explicit and visible in the UI).
function populateModelSelect() {
  const provider = providerSelect.value;
  const models = PROVIDER_MODELS[provider] || [];
  modelSelect.innerHTML = '';
  models.forEach(m => {
    const opt = document.createElement('option');
    opt.value = m;
    opt.textContent = m;
    modelSelect.appendChild(opt);
  });
}
populateModelSelect();
providerSelect.addEventListener('change', populateModelSelect);

function updateProviderStatus() {
  if (AVAILABLE_PROVIDERS.size === 0) {
    providerStatus.textContent = 'No provider API keys are set — every call will fail.';
    providerStatus.className = 'warn';
  } else {
    providerStatus.textContent = AVAILABLE_PROVIDERS.size + ' of ' + PROVIDERS.length + ' providers available.';
    providerStatus.className = '';
  }
}
updateProviderStatus();

const form = document.getElementById('form');
const statusEl = document.getElementById('status');
const resultsEl = document.getElementById('results');
const submitBtn = document.getElementById('submitBtn');

// ---- Prompt Editor (components 1 and 2 of the three-part prompt) ----
const staticPromptBox = document.getElementById('staticPromptBox');
const evalFixesBox = document.getElementById('evalFixesBox');
const savePromptBtn = document.getElementById('savePromptBtn');
const resetPromptBtn = document.getElementById('resetPromptBtn');
const promptEditorStatus = document.getElementById('promptEditorStatus');

savePromptBtn.addEventListener('click', async () => {
  savePromptBtn.disabled = true;
  promptEditorStatus.textContent = 'Saving...';
  try {
    const resp = await fetch('/api/prompt/save', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ static_prompt: staticPromptBox.value, eval_fixes: evalFixesBox.value }),
    });
    const data = await resp.json();
    promptEditorStatus.textContent = resp.ok
      ? 'Saved — will persist across a server restart.'
      : (data.error || 'Save failed.');
  } catch (err) {
    promptEditorStatus.textContent = 'Save failed: ' + err;
  } finally {
    savePromptBtn.disabled = false;
  }
});

resetPromptBtn.addEventListener('click', async () => {
  resetPromptBtn.disabled = true;
  promptEditorStatus.textContent = 'Resetting...';
  try {
    const resp = await fetch('/api/prompt/reset', { method: 'POST' });
    const data = await resp.json();
    if (resp.ok) {
      staticPromptBox.value = data.static_prompt;
      evalFixesBox.value = data.eval_fixes;
      promptEditorStatus.textContent = 'Reset to defaults and saved.';
    } else {
      promptEditorStatus.textContent = data.error || 'Reset failed.';
    }
  } catch (err) {
    promptEditorStatus.textContent = 'Reset failed: ' + err;
  } finally {
    resetPromptBtn.disabled = false;
  }
});

function priBadgeClass(p) {
  return { high: 'pri-high', medium: 'pri-medium', low: 'pri-low' }[p] || '';
}

// ---- Tabs: Classify / Eval Harness / Eval History ----
// Pure display toggling — nothing is removed from the DOM, so switching
// tabs and back preserves whatever results are already showing.
const tabs = [
  { btn: document.getElementById('tabBtnClassify'), panel: document.getElementById('tab-classify') },
  { btn: document.getElementById('tabBtnEval'), panel: document.getElementById('tab-eval') },
  { btn: document.getElementById('tabBtnHistory'), panel: document.getElementById('tab-history') },
];
tabs.forEach(({ btn }) => {
  btn.addEventListener('click', () => {
    tabs.forEach(({ btn: b, panel: p }) => {
      const active = b === btn;
      b.classList.toggle('active', active);
      b.setAttribute('aria-selected', active ? 'true' : 'false');
      p.style.display = active ? 'block' : 'none';
    });
    if (btn.id === 'tabBtnHistory') loadHistory();
  });
});

// ---- Eval History ----
const historyList = document.getElementById('historyList');
const historyStatus = document.getElementById('historyStatus');
const refreshHistoryBtn = document.getElementById('refreshHistoryBtn');
const clearHistoryBtn = document.getElementById('clearHistoryBtn');

function escapeHtml(s) {
  return (s || '').replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
}

async function loadHistory() {
  historyStatus.textContent = 'Loading...';
  try {
    const resp = await fetch('/api/eval/history');
    const entries = await resp.json();
    if (!resp.ok) {
      historyStatus.textContent = 'Failed to load history.';
      return;
    }
    if (entries.length === 0) {
      historyList.innerHTML = '<p class="hint">No eval runs logged yet — run something in the Eval Harness tab.</p>';
      historyStatus.textContent = '';
      return;
    }
    historyList.innerHTML = entries.map(e => {
      const metrics = ['queue_accuracy', 'priority_accuracy', 'type_accuracy', 'tag_overlap']
        .map(k => '<span>' + k.replace('_', ' ') + ': <b>' + pct(e[k]) + '</b></span>')
        .join('');
      const issuesHtml = (e.issues && e.issues.length)
        ? '<details><summary>' + e.issues.length + ' issue' + (e.issues.length === 1 ? '' : 's') + '</summary>' +
          '<ul class="history-issues">' + e.issues.map(i => '<li>' + escapeHtml(i) + '</li>').join('') + '</ul></details>'
        : '<p class="hint" style="margin:8px 0 0;">No mismatches — every prediction matched ground truth.</p>';
      const fixHtml = e.eval_fixes
        ? '<details><summary>eval-fixes text used</summary><div class="history-fixtext">' + escapeHtml(e.eval_fixes) + '</div></details>'
        : '<p class="hint" style="margin:8px 0 0;">No eval-fixes — clean baseline prompt.</p>';
      const providerLabel = PROVIDER_LABELS[e.provider] || e.provider || 'claude (legacy entry)';
      const modelLabel = e.model ? ' &middot; ' + escapeHtml(e.model) : '';
      return '<div class="history-item">' +
        '<div class="history-top">' +
        '<span class="history-label">' + escapeHtml(e.label) + ' <span style="color:var(--accent); font-weight:400;">&middot; ' + escapeHtml(providerLabel) + modelLabel + '</span></span>' +
        '<span class="history-time">' + escapeHtml(e.timestamp) + ' &middot; n=' + e.n_scored + '/' + e.sample_size + ' &middot; k=' + e.k + (e.errors ? ' &middot; ' + e.errors + ' failed calls' : '') + '</span>' +
        '</div>' +
        '<div class="history-metrics">' + metrics + '</div>' +
        fixHtml + issuesHtml +
        '</div>';
    }).join('');
    historyStatus.textContent = entries.length + ' run' + (entries.length === 1 ? '' : 's') + ' logged.';
  } catch (err) {
    historyStatus.textContent = 'Failed to load history: ' + err;
  }
}

refreshHistoryBtn.addEventListener('click', loadHistory);

clearHistoryBtn.addEventListener('click', async () => {
  if (!confirm('Clear the entire eval history log? This cannot be undone.')) return;
  clearHistoryBtn.disabled = true;
  try {
    await fetch('/api/eval/history/clear', { method: 'POST' });
    await loadHistory();
  } finally {
    clearHistoryBtn.disabled = false;
  }
});

form.addEventListener('submit', async (e) => {
  e.preventDefault();
  const subject = document.getElementById('subject').value.trim();
  const body = document.getElementById('body').value.trim();
  const k = parseInt(document.getElementById('k').value, 10) || {{ default_k }};

  submitBtn.disabled = true;
  statusEl.className = '';
  statusEl.textContent = 'Retrieving similar tickets and calling Claude...';
  resultsEl.style.display = 'none';

  try {
    const resp = await fetch('/api/classify', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        subject, body, k, provider: providerSelect.value, model: modelSelect.value,
        static_prompt: staticPromptBox.value, eval_fixes: evalFixesBox.value,
      }),
    });
    const data = await resp.json();

    if (!resp.ok) {
      statusEl.className = 'err';
      statusEl.textContent = data.error || 'Something went wrong.';
      submitBtn.disabled = false;
      return;
    }

    statusEl.textContent = 'Done.';

    const pred = data.prediction;
    document.getElementById('predBadges').innerHTML =
      '<span class="badge">' + pred.queue + '</span>' +
      '<span class="badge ' + priBadgeClass(pred.priority) + '">' + pred.priority + ' priority</span>' +
      '<span class="badge">' + pred.type + '</span>' +
      '<span class="badge" style="background:transparent; border-color:var(--border); color:var(--ink-muted);">via ' + (PROVIDER_LABELS[data.provider] || data.provider) + ' &middot; ' + data.model + '</span>';
    document.getElementById('predTags').innerHTML =
      (pred.tags || []).map(t => '<span class="tag">' + t + '</span>').join('');

    const c = data.confidence;
    const pct1 = x => Math.round(x * 100) + '%';
    const rsPct = pct1(c.retrieval_strength);
    document.getElementById('confRetrievalContext').textContent =
      'How confident is the system in each of the three predicted categories, separately? ' +
      'Computed, not self-reported by Claude. All three factor in the same retrieval strength: ' +
      rsPct + ' (best-match similarity ' + c.max_similarity.toFixed(3) + ' vs. the ' + {{ strong_similarity }} +
      ' reference point for "as strong as retrieval realistically gets"). Agreement below is similarity-weighted, ' +
      'not a flat count — a near-duplicate match counts far more than a barely-related one.';

    function renderCategory(name, catKey, predValue) {
      const cat = c[catKey];
      document.getElementById('conf' + name + 'Cat').textContent = predValue;
      document.getElementById('conf' + name + 'Val').textContent = pct1(cat.confidence);
      document.getElementById('conf' + name + 'Bar').style.width = pct1(cat.confidence);
      document.getElementById('conf' + name + 'Note').textContent =
        cat.n_agree + ' of ' + c.n_examples + ' retrieved examples agree (weighted by similarity: ' + pct1(cat.agreement) + ') · ' +
        'confidence = avg(' + pct1(cat.agreement) + ' weighted agreement, ' + rsPct + ' retrieval strength) = ' + pct1(cat.confidence);
    }
    renderCategory('Queue', 'queue', pred.queue);
    renderCategory('Priority', 'priority', pred.priority);
    renderCategory('Type', 'type', pred.type);

    const list = document.getElementById('retrievedList');
    list.innerHTML = '';
    (data.examples || []).forEach(ex => {
      const li = document.createElement('li');
      li.innerHTML =
        '<div class="r-top"><span class="r-subject">' + ex.subject + '</span>' +
        '<span class="r-score">' + ex.similarity.toFixed(3) + '</span></div>' +
        '<div class="r-meta">' + ex.queue + ' · ' + ex.priority + ' · ' + ex.type + '</div>';
      list.appendChild(li);
    });

    document.getElementById('promptBox').textContent = data.prompt;
    resultsEl.style.display = 'block';
  } catch (err) {
    statusEl.className = 'err';
    statusEl.textContent = 'Request failed: ' + err;
  } finally {
    submitBtn.disabled = false;
  }
});

// ---- Eval Harness section ----
const evalForm = document.getElementById('evalForm');
const evalStatus = document.getElementById('evalStatus');
const evalResults = document.getElementById('evalResults');
const evalBtn = document.getElementById('evalBtn');
const QUEUES = {{ queues_json | safe }};

function pct(x) { return x == null ? '–' : Math.round(x * 100) + '%'; }
function shortLabel(q) { return q.split(' ')[0]; } // "Technical Support" -> "Technical" — distinct across all 10 real queues

evalForm.addEventListener('submit', async (e) => {
  e.preventDefault();
  const n = parseInt(document.getElementById('evalSample').value, 10) || 15;
  const label = document.getElementById('evalLabel').value.trim();

  evalBtn.disabled = true;
  evalStatus.className = '';
  evalStatus.textContent = 'Classifying ' + n + ' held-out tickets and grading each one — this calls Claude ' + n + ' times, expect roughly ' + (n * 2) + '-' + (n * 4) + 's...';
  evalResults.style.display = 'none';

  try {
    const resp = await fetch('/api/eval', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        sample: n, label, provider: providerSelect.value, model: modelSelect.value,
        static_prompt: staticPromptBox.value, eval_fixes: evalFixesBox.value,
      }),
    });
    const data = await resp.json();

    if (!resp.ok) {
      evalStatus.className = 'err';
      evalStatus.textContent = data.error || 'Something went wrong.';
      evalBtn.disabled = false;
      return;
    }

    evalStatus.textContent = 'Scored ' + data.n_scored + ' / ' + data.attempted + ' tickets' +
      (data.errors ? ' (' + data.errors + ' calls failed)' : '') + '.';

    document.getElementById('statQueue').textContent = pct(data.queue_accuracy);
    document.getElementById('statPriority').textContent = pct(data.priority_accuracy);
    document.getElementById('statType').textContent = pct(data.type_accuracy);
    document.getElementById('statTags').textContent = pct(data.tag_overlap);

    // Build the confusion matrix table from the {true: {pred: count}} dict.
    // Same fixed 10x10 shape every run, from config.QUEUES.
    const table = document.getElementById('confusionTable');
    let thead = '<tr><th></th>' + QUEUES.map(q => '<th title="' + q + '">' + shortLabel(q) + '</th>').join('') + '</tr>';
    let tbody = QUEUES.map(trueQ => {
      const row = data.confusion[trueQ] || {};
      const cells = QUEUES.map(predQ => {
        const v = row[predQ] || 0;
        const cls = predQ === trueQ ? 'diag' : (v === 0 ? 'zero' : '');
        return '<td class="' + cls + '">' + v + '</td>';
      }).join('');
      return '<tr><td class="rowhead" title="' + trueQ + '">' + shortLabel(trueQ) + '</td>' + cells + '</tr>';
    }).join('');
    table.innerHTML = thead + tbody;

    // Case details: actual (ground truth) vs. Agent (predicted), per category.
    function categoryCell(trueVal, predVal) {
      if (trueVal === predVal) {
        return '<span class="cell-match">&#10003; ' + trueVal + '</span>';
      }
      return '<span class="cell-mismatch">&#10007; ' + trueVal + '<span class="arrow">&rarr;</span>' + predVal + '</span>';
    }
    const casesTable = document.getElementById('casesTable');
    const casesThead = '<tr><th>#</th><th>Subject</th><th>Queue</th><th>Priority</th><th>Type</th></tr>';
    const casesTbody = (data.cases || []).map((c, i) => {
      const subj = c.subject && c.subject.length > 0 ? c.subject : '(no subject)';
      return '<tr>' +
        '<td class="num-cell">' + (i + 1) + '</td>' +
        '<td class="subject-cell" title="' + subj.replace(/"/g, '&quot;') + '">' + subj + '</td>' +
        '<td>' + categoryCell(c.true_queue, c.pred_queue) + '</td>' +
        '<td>' + categoryCell(c.true_priority, c.pred_priority) + '</td>' +
        '<td>' + categoryCell(c.true_type, c.pred_type) + '</td>' +
        '</tr>';
    }).join('');
    casesTable.innerHTML = casesThead + casesTbody;

    evalResults.style.display = 'block';
    loadHistory(); // keep the History tab fresh even if you don't switch to it
  } catch (err) {
    evalStatus.className = 'err';
    evalStatus.textContent = 'Request failed: ' + err;
  } finally {
    evalBtn.disabled = false;
  }
});
</script>
"""


@app.route("/")
def index():
    return render_template_string(
        PAGE,
        data=_profile,
        pool_size=len(_retriever.pool) if _retriever is not None else "?",
        eval_set_size=len(_eval_set) if _eval_set is not None else "?",
        model=config.CLAUDE_MODEL,
        default_k=config.NUM_FEWSHOT_EXAMPLES,
        max_eval_sample=MAX_WEB_EVAL_SAMPLE,
        queues_json=json.dumps(config.QUEUES),
        strong_similarity=config.STRONG_SIMILARITY,
        static_prompt=_static_prompt,
        eval_fixes=_eval_fixes,
        providers_json=json.dumps(config.PROVIDERS),
        provider_labels_json=json.dumps(config.PROVIDER_LABELS),
        available_providers_json=json.dumps(list(_clients.keys())),
        provider_models_json=json.dumps(config.PROVIDER_MODELS),
        default_provider_json=json.dumps(config.DEFAULT_PROVIDER),
    )


@app.route("/api/classify", methods=["POST"])
def api_classify():
    payload = request.get_json(force=True, silent=True) or {}
    subject = (payload.get("subject") or "").strip()
    body = (payload.get("body") or "").strip()
    k = payload.get("k") or config.NUM_FEWSHOT_EXAMPLES
    provider = payload.get("provider") or "claude"
    model = payload.get("model") or None
    # Whatever's currently in the Prompt Editor textareas — sent on every
    # request, so it takes effect immediately with no Save required. Absent
    # keys fall back to classify_ticket()'s own defaults (None -> DEFAULT_*).
    static_prompt = payload.get("static_prompt")
    eval_fixes = payload.get("eval_fixes")

    if not subject or not body:
        return jsonify({"error": "Both subject and body are required."}), 400

    try:
        client = _get_client(provider)
    except (ValueError, RuntimeError) as e:
        return jsonify({"error": str(e)}), 400 if isinstance(e, ValueError) else 500

    try:
        result = classify_ticket(
            subject, body, _retriever, client=client, provider=provider, model=model, k=int(k), return_details=True,
            static_prompt=static_prompt, eval_fixes=eval_fixes,
        )
    except Exception as e:  # surface a readable message instead of a raw 500 stack trace
        return jsonify({"error": f"Classification failed ({provider}): {e}"}), 500

    return jsonify(result)


@app.route("/api/eval", methods=["POST"])
def api_eval():
    payload = request.get_json(force=True, silent=True) or {}
    requested = payload.get("sample") or 15
    sample_size = max(1, min(int(requested), MAX_WEB_EVAL_SAMPLE))
    static_prompt = payload.get("static_prompt")
    eval_fixes = payload.get("eval_fixes")
    label = (payload.get("label") or "").strip()
    k = int(payload.get("k") or config.NUM_FEWSHOT_EXAMPLES)
    provider = payload.get("provider") or "claude"
    model = payload.get("model") or None

    try:
        client = _get_client(provider)
    except (ValueError, RuntimeError) as e:
        return jsonify({"error": str(e)}), 400 if isinstance(e, ValueError) else 500

    try:
        # Reuses the exact same run_eval() eval.py's CLI calls — passing
        # in the already-built retriever/eval_set/client so this doesn't
        # reload the CSV or refit TF-IDF on every click. static_prompt/
        # eval_fixes thread through to every classify_ticket() call inside
        # it, so a hypothesis in the Prompt Editor gets tested across the
        # whole sample, not just one ticket.
        outcome = run_eval(
            sample_size=sample_size, k=k, retriever=_retriever, eval_set=_eval_set, client=client,
            provider=provider, model=model, static_prompt=static_prompt, eval_fixes=eval_fixes,
        )
    except Exception as e:
        return jsonify({"error": f"Eval run failed ({provider}): {e}"}), 500

    summary = outcome["summary"]
    summary["errors"] = outcome["errors"]
    summary["attempted"] = outcome["total"] if outcome["total"] else sample_size

    # Per-ticket detail: actual (ground truth) vs. Agent (predicted) for
    # each evaluated case, so the panel can show the real cases behind
    # the aggregate numbers, not just the summary stats. Cast explicitly
    # to native Python types — pandas float64 from the DataFrame isn't
    # JSON-serializable as-is (this bit us once already with NaN; being
    # explicit here avoids a repeat with a different numpy type).
    results_df = outcome["results"]
    cases = []
    for _, row in results_df.iterrows():
        cases.append({
            "subject": row["subject"],
            "true_queue": row["true_queue"], "pred_queue": row["pred_queue"],
            "true_priority": row["true_priority"], "pred_priority": row["pred_priority"],
            "true_type": row["true_type"], "pred_type": row["pred_type"],
            "tag_overlap": round(float(row["tag_overlap"]), 4),
        })
    summary["cases"] = cases

    # Log this run to the persistent Eval History — every real eval run,
    # not just ones you explicitly flag. resolved_* mirror how
    # classify_ticket()/build_prompt() default None -> DEFAULT_*, so the
    # logged fix text always reflects what was actually used, even if the
    # caller left the Prompt Editor fields out of the request entirely.
    resolved_static = DEFAULT_STATIC_PROMPT if static_prompt is None else static_prompt
    resolved_fixes = DEFAULT_EVAL_FIXES if eval_fixes is None else eval_fixes
    resolved_model = model or config.PROVIDER_MODELS[provider][0]
    history_entry = {
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "label": label or f"{summary['n_scored']}-ticket run",
        "provider": provider,
        "model": resolved_model,
        "sample_size": sample_size,
        "n_scored": summary["n_scored"],
        "k": k,
        "static_prompt_is_default": resolved_static == DEFAULT_STATIC_PROMPT,
        "eval_fixes": resolved_fixes,
        "queue_accuracy": summary["queue_accuracy"],
        "priority_accuracy": summary["priority_accuracy"],
        "type_accuracy": summary["type_accuracy"],
        "tag_overlap": summary["tag_overlap"],
        "errors": summary["errors"],
        "issues": _summarize_issues(cases),
    }
    _append_eval_history(history_entry)
    summary["logged"] = True

    return jsonify(summary)


@app.route("/api/eval/history", methods=["GET"])
def api_eval_history():
    # Newest first — that's what you want to scan when checking "did my
    # last change help."
    return jsonify(list(reversed(_load_eval_history())))


@app.route("/api/eval/history/clear", methods=["POST"])
def api_eval_history_clear():
    EVAL_HISTORY_PATH.write_text("[]")
    return jsonify({"cleared": True})


@app.route("/api/prompt/save", methods=["POST"])
def api_prompt_save():
    payload = request.get_json(force=True, silent=True) or {}
    static_prompt = payload.get("static_prompt", DEFAULT_STATIC_PROMPT)
    eval_fixes = payload.get("eval_fixes", DEFAULT_EVAL_FIXES)
    _save_prompt_overrides(static_prompt, eval_fixes)
    return jsonify({"static_prompt": _static_prompt, "eval_fixes": _eval_fixes})


@app.route("/api/prompt/reset", methods=["POST"])
def api_prompt_reset():
    _save_prompt_overrides(DEFAULT_STATIC_PROMPT, DEFAULT_EVAL_FIXES)
    return jsonify({"static_prompt": _static_prompt, "eval_fixes": _eval_fixes})


def main() -> None:
    if not os.environ.get("ANTHROPIC_API_KEY"):
        print(
            "Warning: ANTHROPIC_API_KEY is not set. The page will load, but "
            "/api/classify will fail until you export it and restart.",
            file=sys.stderr,
        )
    _init()
    app.run(host="127.0.0.1", port=5050, debug=False)


if __name__ == "__main__":
    main()
