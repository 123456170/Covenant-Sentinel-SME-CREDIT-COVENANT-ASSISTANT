# ============================================================================
# COVENANT SENTINEL — Autonomous SME Credit Covenant Assistant (Human-in-Loop)
# ----------------------------------------------------------------------------
# Single-file MVP. Run:  pip install -r requirements.txt && streamlit run app.py
# No API keys. No network calls. All data is synthetic.
#
# Production blueprint mapping (this MVP -> target stack):
#   SQLite (parameterized SQL, Postgres-compatible schema) -> PostgreSQL
#   Streamlit UI                                           -> React + FastAPI
#   Offline deterministic explanation engine               -> Ollama open-weight LLM
#   In-process staged orchestrator (retry + audit)         -> Prefect / Airflow DAG
# The system NEVER makes lending or default determinations. Every credit-facing
# action (resolve, dismiss, approve, send) requires an explicit human decision.
# ============================================================================
from __future__ import annotations

import calendar
import hashlib
import html
import io
import json
import re
import sqlite3
import time
import uuid
import zlib
from contextlib import closing
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

APP_NAME = "Covenant Sentinel"
APP_TAG = "Human-approved covenant intelligence for SME portfolios"
VERSION = "MVP 1.1"
DB_PATH = Path(__file__).resolve().parent / "covenant_sentinel.db"
DAYS_PER_TICK = 3
SEED_START = "2025-01"
SIM_START = "2026-12-12"
SLEEP = {"0.5×": 2.4, "1×": 1.2, "2×": 0.7, "4×": 0.45, "8×": 0.28}

REQ_TEXT = "streamlit\npandas\nnumpy\nplotly\n"
try:
    _rq = Path(__file__).resolve().parent / "requirements.txt"
    if not _rq.exists():
        _rq.write_text(REQ_TEXT, encoding="utf-8")
except Exception:
    pass

# ---------------------------------------------------------------- palette ---
INK = "#0A0F1E"; SURF = "#101830"; SURF2 = "#16203C"; LINE = "#223052"
TXT = "#EAF0FF"; MUT = "#8B94B0"
BLUE = "#38BDF8"; INDIGO = "#6366F1"; MINT = "#2DD4A7"; AMBER = "#F5B841"
RED = "#F4506A"; VIOLET = "#A78BFA"; ORANGE = "#FB923C"; GREEN = "#4ADE80"
GRAYC = "#7C87A6"
PALETTE = [BLUE, INDIGO, MINT, AMBER, RED, VIOLET, ORANGE, GREEN]

st.set_page_config(page_title=f"{APP_NAME} — SME Covenant Assistant",
                   page_icon="🛡️", layout="wide", initial_sidebar_state="expanded")

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@500;700&family=Inter:wght@400;600&family=JetBrains+Mono:wght@500;700&display=swap');
:root{--ink:#0A0F1E;--surf:#101830;--surf2:#16203C;--line:#223052;--txt:#EAF0FF;--mut:#8B94B0;
--blue:#38BDF8;--indigo:#6366F1;--mint:#2DD4A7;--amber:#F5B841;--red:#F4506A;--violet:#A78BFA;}
html,body,[class*="css"]{font-family:'Inter',system-ui,sans-serif;}
h1,h2,h3,.cs-display{font-family:'Space Grotesk','Inter',sans-serif !important;}
[data-testid="stAppViewContainer"]{background:
 radial-gradient(1100px 500px at 85% -10%, rgba(99,102,241,.16), transparent 60%),
 radial-gradient(900px 480px at -10% 20%, rgba(56,189,248,.10), transparent 55%),
 radial-gradient(700px 500px at 60% 110%, rgba(167,139,250,.08), transparent 60%),
 linear-gradient(180deg,#0A0F1E 0%,#0B1226 55%,#0A0F1E 100%);}
[data-testid="stAppViewContainer"]::before{content:"";position:fixed;inset:0;pointer-events:none;
 background:repeating-linear-gradient(0deg,rgba(255,255,255,.012) 0 1px,transparent 1px 3px);}
[data-testid="stHeader"]{background:transparent;}
.block-container{padding-top:1.3rem;padding-bottom:3.5rem;max-width:1520px;}
[data-testid="stSidebar"]{background:linear-gradient(180deg,#0C1428,#0A0F1E);border-right:1px solid #1E2A4A;}
[data-testid="stSidebar"] *{color:#DCE4FA;}
[data-testid="stSidebar"] [role="radiogroup"] label{padding:7px 11px;border-radius:10px;border:1px solid transparent;margin:1px 0;width:100%;}
[data-testid="stSidebar"] [role="radiogroup"] label:hover{background:rgba(56,189,248,.08);}
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked){background:linear-gradient(90deg,rgba(56,189,248,.16),rgba(99,102,241,.18));border:1px solid rgba(99,102,241,.45);}
[data-testid="stSidebar"] [role="radiogroup"] label>div:first-child{display:none;}
[data-testid="stSidebar"] [role="radiogroup"] label p{font-size:.92rem;font-weight:600;}
::-webkit-scrollbar{width:10px;height:10px;}
::-webkit-scrollbar-track{background:#0B1226;border-radius:8px;}
::-webkit-scrollbar-thumb{background:linear-gradient(180deg,#38BDF8,#6366F1);border-radius:8px;border:2px solid #0B1226;}
::-webkit-scrollbar-thumb:hover{background:linear-gradient(180deg,#7DD3FC,#818CF8);}
*{scrollbar-color:#4C63D2 #0B1226;scrollbar-width:thin;}
.stButton>button,.stDownloadButton>button,[data-testid="stFormSubmitButton"]>button{
 width:100%;background:#131F3D;color:#DCE4FA;border:1px solid #2A3A66;border-radius:10px;font-weight:600;
 transition:all .15s ease;}
.stButton>button:hover,.stDownloadButton>button:hover,[data-testid="stFormSubmitButton"]>button:hover{
 border-color:#38BDF8;color:#fff;box-shadow:0 0 14px rgba(56,189,248,.25);background:#182750;}
[data-testid="stBaseButton-primary"],[data-testid="baseButton-primary"],[data-testid="stFormSubmitButton"]>button{
 background:linear-gradient(90deg,#2563EB,#6366F1) !important;border:none !important;color:#fff !important;}
[data-testid="stBaseButton-primary"]:hover,[data-testid="baseButton-primary"]:hover{
 box-shadow:0 0 18px rgba(99,102,241,.5) !important;filter:brightness(1.12);}
.stButton>button:disabled{opacity:.4;box-shadow:none;}
.stTextInput input,.stTextArea textarea,.stNumberInput input,.stDateInput input{
 background:#0F1830 !important;color:#EAF0FF !important;border-color:#26335A !important;border-radius:9px;}
[data-baseweb="select"]>div{background:#0F1830 !important;color:#EAF0FF !important;border-color:#26335A !important;border-radius:9px;}
[data-baseweb="menu"],[data-baseweb="popover"] ul{background:#101A33 !important;border:1px solid #26335A;}
[data-baseweb="menu"] li:hover{background:#1B2A52 !important;}
.stTextInput label,.stTextArea label,.stNumberInput label,.stSelectbox label,.stMultiSelect label,
.stRadio label,.stCheckbox label,.stToggle label,.stSlider label,.stSelectSlider label,.stFileUploader label{color:#B9C4E4 !important;font-weight:600;}
[data-testid="stFileUploaderDropzone"]{background:#0F1830;border:1px dashed #33477A;border-radius:12px;}
[data-testid="stExpander"] details{background:#0F1830;border:1px solid #223052;border-radius:12px;}
[data-testid="stExpander"] summary:hover{color:#38BDF8;}
.stTabs [data-baseweb="tab"]{color:#8B94B0;font-weight:600;}
.stTabs [aria-selected="true"]{color:#EAF0FF !important;}
.stTabs [data-baseweb="tab-highlight"]{background:linear-gradient(90deg,#38BDF8,#A78BFA) !important;}
.stTabs [data-baseweb="tab-border"]{background:#223052;}
[data-testid="stSlider"] [role="slider"]{background:#38BDF8 !important;border-color:#38BDF8 !important;}
[role="switch"][aria-checked="true"]{background:#6366F1 !important;}
.stCode,pre,[data-testid="stCodeBlock"]{background:#0D1526 !important;border:1px solid #223052;border-radius:12px;}
[data-testid="stCodeBlock"] pre{max-height:480px;overflow:auto;color:#D6E2FF !important;}
[data-testid="stCodeBlock"] pre code{color:#D6E2FF !important;background:transparent !important;}
[data-testid="stAlert"]{border-radius:12px;}
[data-testid="stHorizontalBlock"]{flex-wrap:wrap;}
[data-testid="column"]{min-width:158px;}
@media (max-width:760px){[data-testid="column"]{flex:1 1 46% !important;}}
hr{border-color:#223052;}
.cs-hero{display:flex;justify-content:space-between;align-items:center;gap:14px;flex-wrap:wrap;
 background:linear-gradient(120deg,rgba(56,189,248,.10),rgba(99,102,241,.12) 45%,rgba(167,139,250,.10));
 border:1px solid #26335A;border-radius:18px;padding:18px 22px;position:relative;overflow:hidden;}
.cs-hero::after{content:"";position:absolute;left:0;right:0;bottom:0;height:3px;
 background:linear-gradient(90deg,#38BDF8,#6366F1,#A78BFA,#F5B841,#38BDF8);background-size:300% 100%;
 animation:csflow 9s linear infinite;}
@keyframes csflow{0%{background-position:0 0}100%{background-position:300% 0}}
.cs-brand{display:flex;align-items:center;gap:14px;}
.cs-logo{width:52px;height:52px;border-radius:14px;display:flex;align-items:center;justify-content:center;font-size:26px;
 background:linear-gradient(135deg,#2563EB,#7C3AED);box-shadow:0 0 22px rgba(99,102,241,.5);}
.cs-title{font-size:1.55rem;font-weight:700;color:#fff;letter-spacing:.3px;line-height:1.1;}
.cs-sub{color:#9FB0D8;font-size:.86rem;margin-top:2px;}
.cs-live{display:flex;align-items:center;gap:18px;flex-wrap:wrap;}
.cs-dot{width:10px;height:10px;border-radius:50%;background:#2DD4A7;box-shadow:0 0 0 0 rgba(45,212,167,.7);animation:cspulse 1.6s infinite;}
.cs-dot.paused{background:#F5B841;animation:none;box-shadow:0 0 8px rgba(245,184,65,.6);}
@keyframes cspulse{0%{box-shadow:0 0 0 0 rgba(45,212,167,.6)}70%{box-shadow:0 0 0 9px rgba(45,212,167,0)}100%{box-shadow:0 0 0 0 rgba(45,212,167,0)}}
.cs-clock{font-family:'JetBrains Mono',monospace;font-size:1.15rem;font-weight:700;color:#EAF0FF;}
.cs-clock small{display:block;font-size:.66rem;color:#8B94B0;font-weight:500;letter-spacing:1.4px;}
@media (prefers-reduced-motion:reduce){.cs-dot,.cs-hero::after{animation:none;}}
.cs-note{margin:12px 0 4px;padding:9px 14px;border-radius:11px;font-size:.84rem;color:#C9D4F2;
 background:rgba(245,184,65,.07);border:1px solid rgba(245,184,65,.35);}
.cs-kpi{background:linear-gradient(160deg,#121C38,#0F1830);border:1px solid #223052;border-left:4px solid var(--ac,#38BDF8);
 border-radius:13px;padding:13px 15px;height:100%;box-shadow:0 6px 18px rgba(0,0,0,.25);}
.cs-kpi .l{font-size:.66rem;letter-spacing:1.6px;color:#8B94B0;font-weight:700;text-transform:uppercase;}
.cs-kpi .v{font-family:'JetBrains Mono',monospace;font-size:1.5rem;font-weight:700;color:#fff;margin:3px 0 1px;}
.cs-kpi .s{font-size:.74rem;color:var(--ac,#38BDF8);font-weight:600;}
.cs-card{background:#101830;border:1px solid #223052;border-radius:14px;padding:15px 17px;margin-bottom:12px;}
.cs-card h4{margin:0 0 8px;font-size:.95rem;color:#DCE4FA;}
.cs-sec{font-size:1.06rem;font-weight:700;color:#EAF0FF;margin:16px 0 8px;display:flex;align-items:center;gap:9px;}
.cs-sec::after{content:"";flex:1;height:1px;background:linear-gradient(90deg,#26335A,transparent);}
.cs-scroll{overflow:auto;border-radius:11px;border:1px solid #1E2A4A;}
.cs-table{width:100%;border-collapse:collapse;font-size:.83rem;background:#0E162C;}
.cs-table thead th{position:sticky;top:0;background:#131F3D;color:#9FB0D8;text-align:left;font-size:.68rem;
 letter-spacing:1.2px;text-transform:uppercase;padding:9px 11px;border-bottom:1px solid #2A3A66;z-index:2;}
.cs-table td{padding:8px 11px;border-bottom:1px solid #16203C;color:#D5DEF5;vertical-align:middle;}
.cs-table tbody tr:hover{background:#141F3F;}
.cs-mono{font-family:'JetBrains Mono',monospace;font-size:.8rem;}
.cs-pill{display:inline-block;padding:2px 9px;border-radius:99px;font-size:.7rem;font-weight:700;letter-spacing:.3px;white-space:nowrap;}
.p-ok{background:rgba(45,212,167,.14);color:#2DD4A7;border:1px solid rgba(45,212,167,.4);}
.p-warn{background:rgba(245,184,65,.13);color:#F5B841;border:1px solid rgba(245,184,65,.4);}
.p-bad{background:rgba(244,80,106,.14);color:#FF7A93;border:1px solid rgba(244,80,106,.45);}
.p-info{background:rgba(56,189,248,.13);color:#38BDF8;border:1px solid rgba(56,189,248,.4);}
.p-vio{background:rgba(167,139,250,.14);color:#A78BFA;border:1px solid rgba(167,139,250,.45);}
.p-mut{background:rgba(139,148,176,.13);color:#AAB4CF;border:1px solid rgba(139,148,176,.35);}
.cs-empty{padding:22px;text-align:center;color:#8B94B0;background:#0F1830;border:1px dashed #2A3A66;border-radius:12px;font-size:.88rem;}
.cs-feed{max-height:352px;overflow:auto;padding:4px 2px;}
.cs-ev{display:flex;gap:10px;padding:7px 9px;border-bottom:1px solid #141F3D;font-size:.8rem;align-items:flex-start;}
.cs-ev .t{font-family:'JetBrains Mono',monospace;color:#66719A;font-size:.7rem;padding-top:2px;white-space:nowrap;}
.cs-ev .d{width:8px;height:8px;border-radius:50%;margin-top:5px;flex:none;}
.d-high{background:#F4506A;box-shadow:0 0 7px rgba(244,80,106,.8);}
.d-medium{background:#F5B841;box-shadow:0 0 7px rgba(245,184,65,.7);}
.d-low{background:#38BDF8;}.d-info{background:#4C63D2;}
.cs-ev .m{color:#C9D4F2;line-height:1.35;}
.cs-stages{display:flex;gap:6px;overflow-x:auto;padding:6px 2px;}
.cs-stage{flex:none;background:#0F1830;border:1px solid #26335A;border-radius:10px;padding:7px 11px;font-size:.72rem;color:#B9C4E4;text-align:center;min-width:86px;}
.cs-stage b{display:block;font-size:.78rem;color:#EAF0FF;}
.cs-stage.ok{border-color:rgba(45,212,167,.5);} .cs-stage.failed{border-color:rgba(244,80,106,.6);}
.cs-stage.skipped{opacity:.5;}
.cs-stage .ms{font-family:'JetBrains Mono',monospace;color:#66719A;font-size:.66rem;}
.cs-alert{background:#101830;border:1px solid #223052;border-left:4px solid #F4506A;border-radius:13px;padding:14px 16px;margin-bottom:10px;}
.cs-alert.medium{border-left-color:#F5B841;} .cs-alert.low{border-left-color:#38BDF8;}
.cs-alert h5{margin:0 0 4px;color:#fff;font-size:.95rem;}
.cs-alert .meta{font-size:.76rem;color:#8B94B0;margin-bottom:6px;}
.cs-alert .det{font-size:.83rem;color:#C9D4F2;line-height:1.45;}
.cs-email{background:#0E162C;border:1px solid #2A3A66;border-radius:13px;padding:16px 18px;}
.cs-email .hd{border-bottom:1px solid #223052;padding-bottom:9px;margin-bottom:11px;font-size:.82rem;color:#9FB0D8;}
.cs-email .bd{white-space:pre-wrap;font-size:.86rem;color:#DCE4FA;line-height:1.55;font-family:'Inter',sans-serif;}
.cs-email .ft{margin-top:12px;padding-top:9px;border-top:1px solid #223052;font-size:.72rem;color:#F5B841;}
.cs-frac{display:inline-flex;flex-direction:column;align-items:center;background:#0E162C;border:1px solid #2A3A66;border-radius:12px;padding:12px 22px;margin:6px 0;}
.cs-frac .n,.cs-frac .d{font-family:'JetBrains Mono',monospace;font-size:.92rem;color:#EAF0FF;padding:4px 6px;}
.cs-frac .bar{width:100%;height:2px;background:linear-gradient(90deg,#38BDF8,#A78BFA);}
.cs-chipline{display:flex;gap:8px;flex-wrap:wrap;margin:6px 0;}
.cs-dl{display:flex;justify-content:space-between;align-items:center;gap:10px;padding:8px 10px;border-bottom:1px solid #141F3D;font-size:.82rem;color:#C9D4F2;}
.cs-dl b{color:#EAF0FF;}
.cs-tour{font-size:.86rem;color:#C9D4F2;line-height:1.7;}
.cs-tour b{color:#38BDF8;}
.cs-small{font-size:.74rem;color:#8B94B0;}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)

# ============================================================== constants ===
FIELDS = {
    "revenue": "Revenue", "cogs": "Cost of goods sold", "opex": "Operating expenses",
    "ebitda": "EBITDA", "depreciation": "Depreciation & amortisation",
    "interest_expense": "Interest expense", "principal_payment": "Scheduled principal repayment",
    "debt_service": "Debt service (interest + principal)", "tax": "Tax", "net_income": "Net income",
    "current_assets": "Current assets", "inventory": "Inventory", "cash": "Cash",
    "receivables": "Trade receivables", "current_liabilities": "Current liabilities",
    "quick_assets": "Quick assets (CA − inventory)", "total_debt": "Total debt",
    "equity": "Tangible equity", "total_assets": "Total assets",
    "ebitda_ttm": "EBITDA (TTM)", "revenue_ttm": "Revenue (TTM)",
}
STATEMENT_COLS = ["revenue", "cogs", "opex", "depreciation", "interest_expense",
                  "principal_payment", "tax", "current_assets", "inventory", "cash",
                  "receivables", "current_liabilities", "total_debt", "equity", "total_assets"]
BUILTIN_RATIOS = [
    dict(key="dscr", label="Debt Service Coverage", short="DSCR",
         num=[["+", "ebitda"]], den=[["+", "debt_service"]], fmt="x", direction="high",
         desc="EBITDA ÷ (interest + scheduled principal). Lender's core cash-coverage test."),
    dict(key="interest_coverage", label="Interest Coverage", short="Int Cov",
         num=[["+", "ebitda"]], den=[["+", "interest_expense"]], fmt="x", direction="high",
         desc="EBITDA ÷ interest expense."),
    dict(key="current_ratio", label="Current Ratio", short="Current",
         num=[["+", "current_assets"]], den=[["+", "current_liabilities"]], fmt="x", direction="high",
         desc="Current assets ÷ current liabilities. Short-term liquidity."),
    dict(key="quick_ratio", label="Quick Ratio", short="Quick",
         num=[["+", "current_assets"], ["-", "inventory"]], den=[["+", "current_liabilities"]],
         fmt="x", direction="high", desc="(Current assets − inventory) ÷ current liabilities."),
    dict(key="leverage", label="Leverage (Debt / TTM EBITDA)", short="Leverage",
         num=[["+", "total_debt"]], den=[["+", "ebitda_ttm"]], fmt="x", direction="low",
         desc="Total debt ÷ trailing-twelve-month EBITDA."),
    dict(key="debt_equity", label="Gearing (Debt / Equity)", short="Gearing",
         num=[["+", "total_debt"]], den=[["+", "equity"]], fmt="x", direction="low",
         desc="Total debt ÷ tangible equity."),
    dict(key="ebitda_margin", label="EBITDA Margin", short="Margin",
         num=[["+", "ebitda"]], den=[["+", "revenue"]], fmt="pct", direction="high",
         desc="EBITDA ÷ revenue."),
]
ACTORS = {"Credit Analyst": "A. Rivera", "Credit Reviewer": "M. Okafor",
          "Compliance Admin": "S. Lindqvist", "Auditor (read-only)": "T. Bakker"}
ANALYST_ACTS = {"configure_covenant", "ingest_data", "manage_ratios", "run_simulation",
                "inject_scenario", "acknowledge_alert", "escalate_alert", "edit_draft",
                "run_security", "export_data"}
ROLE_ACTIONS = {
    "Credit Analyst": set(ANALYST_ACTS),
    "Credit Reviewer": ANALYST_ACTS | {"resolve_alert", "dismiss_alert", "approve_draft",
                                       "reject_draft", "send_communication"},
    "Compliance Admin": ANALYST_ACTS | {"resolve_alert", "dismiss_alert", "approve_draft",
                                        "reject_draft", "send_communication", "reset_demo", "export_audit"},
    "Auditor (read-only)": {"export_data", "export_audit"},
}
ALL_ACTIONS = sorted({a for s in ROLE_ACTIONS.values() for a in s})
KIND_LABEL = {"monthly": "Management accounts", "quarterly": "Compliance certificate",
              "annual": "Audited financials"}
SEV_PILL = {"high": ("HIGH", "p-bad"), "medium": ("MEDIUM", "p-warn"), "low": ("LOW", "p-info")}
ALERT_STATUS_PILL = {"open": ("Open", "p-bad"), "acknowledged": ("Acknowledged", "p-info"),
                     "escalated": ("Escalated", "p-vio"), "resolved": ("Resolved", "p-ok"),
                     "dismissed": ("Dismissed", "p-mut")}
DRAFT_STATUS_PILL = {"pending_review": ("Pending review", "p-warn"), "approved": ("Approved", "p-info"),
                     "sent": ("Sent", "p-ok"), "rejected": ("Rejected", "p-mut")}
DL_STATUS_PILL = {"on_time": ("On time", "p-ok"), "late": ("Received late", "p-warn"),
                  "overdue": ("OVERDUE", "p-bad"), "due_soon": ("Due soon", "p-warn"),
                  "upcoming": ("Upcoming", "p-info")}
GRADE_PILL = {"A": ("A", "p-ok"), "A-": ("A−", "p-ok"), "B+": ("B+", "p-info"),
              "B": ("B", "p-info"), "B-": ("B−", "p-warn"), "C+": ("C+", "p-warn")}

CFG = {
 1: dict(base=830_000, growth=.002, gross=.33, m0=.125, slope=0, samp=.07, sphase=2,
         debt0=2_100_000, dslope=-12_000, rate=.054, dsO=41, invd=45, payd=44,
         eq0=2_400_000, eqs=.004, lag=52, rdays=30, tcr=None, tqr=None),
 2: dict(base=620_000, growth=.001, gross=.46, m0=.155, slope=-.0042, samp=.05, sphase=5,
         debt0=2_600_000, dslope=0, rate=.062, dsO=44, invd=22, payd=40,
         eq0=1_900_000, eqs=-.002, lag=34, rdays=30, tcr=None, tqr=None),
 3: dict(base=1_150_000, growth=.006, gross=.34, m0=.085, slope=0, samp=.12, sphase=10,
         debt0=3_300_000, dslope=85_000, rate=.072, dsO=36, invd=58, payd=48,
         eq0=1_400_000, eqs=.001, lag=26, rdays=30, tcr=1.32, tqr=None),
 4: dict(base=560_000, growth=.002, gross=.38, m0=.10, slope=0, samp=.22, sphase=8,
         debt0=1_600_000, dslope=-8_000, rate=.058, dsO=33, invd=35, payd=38,
         eq0=1_700_000, eqs=.003, lag=22, rdays=30, tcr="season", tqr=None),
 5: dict(base=640_000, growth=.012, gross=.42, m0=.17, slope=0, samp=.09, sphase=5,
         debt0=2_200_000, dslope=-20_000, rate=.055, dsO=39, invd=28, payd=42,
         eq0=2_600_000, eqs=.006, lag=18, rdays=30, tcr=None, tqr=None),
 6: dict(base=480_000, growth=.001, gross=.62, m0=.09, slope=0, samp=.16, sphase=6,
         debt0=2_600_000, dslope=0, rate=.09, dsO=12, invd=9, payd=35,
         eq0=1_300_000, eqs=.001, lag=24, rdays=30, tcr=None, tqr=None),
 7: dict(base=1_020_000, growth=.003, gross=.30, m0=.115, slope=0, samp=.04, sphase=0,
         debt0=1_900_000, dslope=-15_000, rate=.052, dsO=40, invd=30, payd=45,
         eq0=2_900_000, eqs=.004, lag=16, rdays=45, tcr=None, tqr=None),
 8: dict(base=500_000, growth=.011, gross=.78, m0=.20, slope=0, samp=.05, sphase=3,
         debt0=950_000, dslope=-6_000, rate=.065, dsO=34, invd=4, payd=30,
         eq0=1_500_000, eqs=.007, lag=14, rdays=20, tcr=None, tqr=1.55),
}
BORROWERS = [
 (1, "Atlas Components GmbH", "Atlas", "Precision Manufacturing", "Stuttgart", "DE", "B", "K. Vogel", "k.vogel@atlas-components.example"),
 (2, "Nordwind Logistics BV", "Nordwind", "Freight & Warehousing", "Rotterdam", "NL", "B-", "J. de Vries", "j.devries@nordwind.example"),
 (3, "BrightCart Retail Ltd", "BrightCart", "Omnichannel Retail", "Manchester", "UK", "C+", "P. Shah", "p.shah@brightcart.example"),
 (4, "Verde Farms Coop", "Verde", "Agriculture & Produce", "Lyon", "FR", "B", "C. Moreau", "c.moreau@verdefarms.example"),
 (5, "Helios Renewables SL", "Helios", "Solar EPC & Renewables", "Sevilla", "ES", "A-", "L. Ortega", "l.ortega@heliosre.example"),
 (6, "Quay & Crate Hospitality", "Quay&Crate", "Restaurants & Hospitality", "Lisbon", "PT", "B-", "R. Costa", "r.costa@quaycrate.example"),
 (7, "Medix Supplies OÜ", "Medix", "Medical Wholesale", "Tallinn", "EE", "A", "K. Tamm", "k.tamm@medixsupplies.example"),
 (8, "PixelForge Studios", "PixelForge", "Digital Services", "Kraków", "PL", "B+", "Z. Nowak", "z.nowak@pixelforge.example"),
]
LOANS = [
 (1, "TL-2024-011", "Term Loan", 2_500_000, .054, "2024-03-15", "2029-03-15"),
 (2, "TL-2023-042", "Term + Capex", 2_600_000, .062, "2023-06-01", "2028-06-01"),
 (3, "RCF-2024-078", "Revolving Credit", 3_300_000, .072, "2024-01-20", "2027-07-20"),
 (4, "TL-2024-103", "Seasonal Term", 1_600_000, .058, "2024-05-10", "2029-05-10"),
 (5, "TL-2025-006", "Growth Capex", 2_200_000, .055, "2025-01-12", "2030-01-12"),
 (6, "TL-2023-091", "Term Loan", 2_600_000, .090, "2023-09-01", "2028-09-01"),
 (7, "RCF-2024-055", "Revolving Credit", 1_900_000, .052, "2024-04-02", "2027-10-02"),
 (8, "TL-2025-019", "Venture Term", 950_000, .065, "2025-02-15", "2028-02-15"),
]
COVENANTS = [
 (1, "dscr", ">=", 1.20, .10, "Monthly", 30, "§18.2(a)"),
 (1, "leverage", "<=", 3.50, .40, "Quarterly", 30, "§18.2(b)"),
 (1, "current_ratio", ">=", 1.20, .15, "Monthly", 20, "§18.2(c)"),
 (2, "dscr", ">=", 1.20, .10, "Monthly", 30, "§17.1(a)"),
 (2, "leverage", "<=", 4.00, .40, "Quarterly", 30, "§17.1(b)"),
 (2, "interest_coverage", ">=", 2.00, .25, "Monthly", 30, "§17.1(c)"),
 (3, "leverage", "<=", 4.00, .40, "Quarterly", 45, "§19.3(a)"),
 (3, "current_ratio", ">=", 1.30, .15, "Monthly", 20, "§19.3(b)"),
 (3, "dscr", ">=", 1.20, .10, "Monthly", 30, "§19.3(c)"),
 (4, "current_ratio", ">=", 1.25, .15, "Monthly", 20, "§16.4(a)"),
 (4, "dscr", ">=", 1.15, .10, "Monthly", 30, "§16.4(b)"),
 (5, "dscr", ">=", 1.25, .10, "Monthly", 30, "§20.1(a)"),
 (5, "leverage", "<=", 3.00, .30, "Quarterly", 30, "§20.1(b)"),
 (6, "interest_coverage", ">=", 2.00, .25, "Monthly", 30, "§15.2(a)"),
 (6, "dscr", ">=", 1.15, .10, "Monthly", 30, "§15.2(b)"),
 (7, "dscr", ">=", 1.25, .10, "Monthly", 30, "§21.1(a)"),
 (7, "leverage", "<=", 3.00, .30, "Quarterly", 30, "§21.1(b)"),
 (7, "quick_ratio", ">=", 0.90, .10, "Monthly", 20, "§21.1(c)"),
 (8, "quick_ratio", ">=", 1.00, .15, "Monthly", 20, "§22.2(a)"),
 (8, "dscr", ">=", 1.20, .10, "Monthly", 30, "§22.2(b)"),
]
SCENARIO_KINDS = {
    "revenue_shock": ("📉 Revenue shock (−15%)", "Trading downturn hits top line for ~12 simulated months."),
    "cost_squeeze": ("🧾 Cost squeeze (margin −4.5pp)", "Input-cost inflation compresses EBITDA margin."),
    "rate_hike": ("📈 Rate hike (+2.5pp)", "Floating-rate reset raises interest expense."),
    "growth_sprint": ("🚀 Growth sprint (+12% revenue)", "New contract win lifts revenue."),
    "late_filing": ("🐢 Late-filing behaviour (+25 days)", "Borrower's finance team slips reporting deadlines."),
}
WIPE_TABLES = ["meta", "borrowers", "loans", "covenants", "statements", "ratio_defs", "ratios",
               "alerts", "drafts", "outbox", "filings", "audit", "events", "pipeline_runs", "scenarios"]

# ================================================================ database ==
SCHEMA = """
CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY, value TEXT);
CREATE TABLE IF NOT EXISTS borrowers(id INTEGER PRIMARY KEY, name TEXT, short TEXT, sector TEXT,
 city TEXT, country TEXT, grade TEXT, contact_name TEXT, contact_email TEXT,
 reporting_days INTEGER, lag_days INTEGER, onboarded TEXT);
CREATE TABLE IF NOT EXISTS loans(id INTEGER PRIMARY KEY, borrower_id INTEGER, ref TEXT, facility TEXT,
 principal REAL, outstanding REAL, rate REAL, start_date TEXT, maturity TEXT);
CREATE TABLE IF NOT EXISTS covenants(id INTEGER PRIMARY KEY AUTOINCREMENT, loan_id INTEGER,
 borrower_id INTEGER, ratio_key TEXT, operator TEXT, threshold REAL, buffer REAL,
 frequency TEXT, cure_days INTEGER, active INTEGER, clause TEXT);
CREATE TABLE IF NOT EXISTS statements(id INTEGER PRIMARY KEY AUTOINCREMENT, borrower_id INTEGER,
 period TEXT, revenue REAL, cogs REAL, opex REAL, depreciation REAL, interest_expense REAL,
 principal_payment REAL, tax REAL, current_assets REAL, inventory REAL, cash REAL, receivables REAL,
 current_liabilities REAL, total_debt REAL, equity REAL, total_assets REAL,
 source TEXT, received_at TEXT, UNIQUE(borrower_id, period));
CREATE TABLE IF NOT EXISTS ratio_defs(key TEXT PRIMARY KEY, label TEXT, short TEXT, num_json TEXT,
 den_json TEXT, fmt TEXT, direction TEXT, builtin INTEGER, created_by TEXT, descr TEXT);
CREATE TABLE IF NOT EXISTS ratios(id INTEGER PRIMARY KEY AUTOINCREMENT, borrower_id INTEGER,
 period TEXT, ratio_key TEXT, value REAL, numerator REAL, denominator REAL, inputs_json TEXT,
 run_id TEXT, computed_at TEXT, UNIQUE(borrower_id, period, ratio_key));
CREATE TABLE IF NOT EXISTS alerts(id INTEGER PRIMARY KEY AUTOINCREMENT, created_at TEXT, sim_date TEXT,
 borrower_id INTEGER, covenant_id INTEGER, kind TEXT, severity TEXT, period TEXT, title TEXT,
 detail TEXT, value REAL, threshold REAL, operator TEXT, status TEXT, dedup_key TEXT,
 decision_by TEXT, decision_at TEXT, decision_note TEXT);
CREATE INDEX IF NOT EXISTS ix_alerts_dedup ON alerts(dedup_key, status);
CREATE TABLE IF NOT EXISTS drafts(id INTEGER PRIMARY KEY AUTOINCREMENT, created_at TEXT, alert_id INTEGER,
 borrower_id INTEGER, subject TEXT, body TEXT, tone TEXT, status TEXT,
 reviewed_by TEXT, reviewed_at TEXT, review_note TEXT);
CREATE TABLE IF NOT EXISTS outbox(id INTEGER PRIMARY KEY AUTOINCREMENT, sent_at TEXT, draft_id INTEGER,
 borrower_id INTEGER, to_email TEXT, subject TEXT, body TEXT, sent_by TEXT);
CREATE TABLE IF NOT EXISTS filings(id INTEGER PRIMARY KEY AUTOINCREMENT, borrower_id INTEGER, kind TEXT,
 period TEXT, due_date TEXT, received_date TEXT);
CREATE TABLE IF NOT EXISTS audit(id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT, actor TEXT, role TEXT,
 action TEXT, entity TEXT, entity_id TEXT, detail TEXT, prev_hash TEXT, hash TEXT);
CREATE TABLE IF NOT EXISTS events(id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT, sim_date TEXT,
 severity TEXT, message TEXT, borrower_id INTEGER);
CREATE TABLE IF NOT EXISTS pipeline_runs(id INTEGER PRIMARY KEY AUTOINCREMENT, started_at TEXT,
 trigger TEXT, status TEXT, stages_json TEXT, duration_ms INTEGER, summary TEXT);
CREATE TABLE IF NOT EXISTS scenarios(id INTEGER PRIMARY KEY AUTOINCREMENT, borrower_id INTEGER,
 kind TEXT, label TEXT, ticks_left INTEGER, created_at TEXT);
"""

def db():
    conn = sqlite3.connect(DB_PATH, timeout=10)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys=ON")
    return conn

def q(sql, params=()):
    with closing(db()) as c:
        return pd.read_sql_query(sql, c, params=params)

def rows(sql, params=()):
    with closing(db()) as c:
        return [dict(r) for r in c.execute(sql, params).fetchall()]

def scalar(sql, params=()):
    with closing(db()) as c:
        r = c.execute(sql, params).fetchone()
        return r[0] if r else None

def exe(sql, params=()):
    with closing(db()) as c:
        cur = c.execute(sql, params)
        c.commit()
        return cur.lastrowid

def get_meta(k, default=None):
    v = scalar("SELECT value FROM meta WHERE key=?", (k,))
    return v if v is not None else default

def set_meta(k, v):
    exe("INSERT OR REPLACE INTO meta(key,value) VALUES(?,?)", (k, str(v)))

def now_iso():
    return datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S")

def sim_today() -> date:
    return date.fromisoformat(get_meta("sim_date", SIM_START))

# ------------------------------------------------------------ period utils --
def period_end(p):
    y, m = map(int, p.split("-"))
    return date(y, m, calendar.monthrange(y, m)[1])

def period_add(p, n):
    y, m = map(int, p.split("-"))
    t = y * 12 + (m - 1) + n
    return f"{t // 12:04d}-{t % 12 + 1:02d}"

def month_index(p):
    y, m = map(int, p.split("-"))
    return (y - 2025) * 12 + (m - 1)

def prev_month(today: date):
    return period_add(f"{today.year}-{today.month:02d}", -1)

def period_long(p):
    y, m = map(int, p.split("-"))
    return f"{calendar.month_name[m]} {y}"

def all_periods_upto(p_end):
    out, p = [], SEED_START
    while month_index(p) <= month_index(p_end):
        out.append(p); p = period_add(p, 1)
    return out

# ------------------------------------------------------- formatting helpers -
# (defined early: seeding and the engine use them before any UI is rendered)
def fmt_money(v):
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "—"
    a = abs(v)
    if a >= 1e6: return f"€{v / 1e6:.2f}M"
    if a >= 1e3: return f"€{v / 1e3:.0f}k"
    return f"€{v:.0f}"

def fmt_val(v, fmt="x"):
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "—"
    return f"{v * 100:.1f}%" if fmt == "pct" else f"{v:.2f}×"

# ============================================================ security core =
def _chain_hash(prev, ts, actor, role, action, entity, eid, detail):
    payload = f"{prev}|{ts}|{actor}|{role}|{action}|{entity}|{eid}|{detail}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()

def audit(action, entity="", entity_id="", detail="", actor=None, role=None):
    actor = actor or ACTORS.get(st.session_state.get("role", "Credit Reviewer"), "system")
    role = role or st.session_state.get("role", "system")
    with closing(db()) as c:
        r = c.execute("SELECT hash FROM audit ORDER BY id DESC LIMIT 1").fetchone()
        prev = r["hash"] if r else "GENESIS"
        ts = now_iso()
        h = _chain_hash(prev, ts, actor, role, action, entity, str(entity_id), detail)
        c.execute("INSERT INTO audit(ts,actor,role,action,entity,entity_id,detail,prev_hash,hash) "
                  "VALUES(?,?,?,?,?,?,?,?,?)", (ts, actor, role, action, entity, str(entity_id), detail, prev, h))
        c.commit()

def verify_chain():
    rs = rows("SELECT * FROM audit ORDER BY id")
    prev = "GENESIS"
    for r in rs:
        if r["prev_hash"] != prev:
            return False, len(rs), r["id"]
        h = _chain_hash(prev, r["ts"], r["actor"], r["role"], r["action"], r["entity"], r["entity_id"], r["detail"])
        if h != r["hash"]:
            return False, len(rs), r["id"]
        prev = r["hash"]
    return True, len(rs), None

def can(action, role=None):
    role = role or st.session_state.get("role", "Credit Reviewer")
    return action in ROLE_ACTIONS.get(role, set())

def guard(action, silent=False, role=None):
    if can(action, role):
        return True
    audit("ACCESS_DENIED", "rbac", action, f"Role '{role or st.session_state.get('role')}' attempted '{action}'",
          role=role)
    if not silent:
        st.toast(f"🔒 '{action}' requires a different role. Attempt logged.", icon="🛡️")
    return False

def mask_email(e):
    if not e or "@" not in e:
        return e
    local, dom = e.split("@", 1)
    return (local[0] + "•••") + "@" + dom

def rate_allow(bucket, cap=8, per=60.0):
    buckets = st.session_state.setdefault("_buckets", {})
    now = time.time()
    hist = [t for t in buckets.get(bucket, []) if now - t < per]
    if len(hist) >= cap:
        buckets[bucket] = hist
        return False
    hist.append(now)
    buckets[bucket] = hist
    return True

def validate_statement(d):
    errs = []
    p = str(d.get("period", ""))
    if not re.fullmatch(r"20\d{2}-(0[1-9]|1[0-2])", p):
        errs.append(f"period '{p}' is not YYYY-MM")
    for k in STATEMENT_COLS:
        v = d.get(k)
        try:
            fv = float(v)
            if not np.isfinite(fv):
                errs.append(f"{k}: not finite")
            elif fv < 0 and k != "equity":
                errs.append(f"{k}: negative ({fv:,.0f})")
        except (TypeError, ValueError):
            errs.append(f"{k}: missing / non-numeric")
    try:
        if float(d.get("cogs", 0)) + float(d.get("opex", 0)) > float(d.get("revenue", 0)) * 1.5:
            errs.append("cogs+opex exceed 150% of revenue — implausible")
    except (TypeError, ValueError):
        pass
    return errs

def safe_eval(tokens, values):
    total = 0.0
    for i, (op, field) in enumerate(tokens):
        if field not in FIELDS:
            raise ValueError(f"Field '{field}' is not in the whitelisted statement schema")
        if op not in ("+", "-") or (i == 0 and op != "+"):
            raise ValueError(f"Illegal operator '{op}'")
        x = float(values[field])
        total = total + x if op == "+" else total - x
    return total

def log_event(message, severity="info", borrower_id=None):
    exe("INSERT INTO events(ts,sim_date,severity,message,borrower_id) VALUES(?,?,?,?,?)",
        (now_iso(), sim_today().isoformat(), severity, message, borrower_id))
    exe("DELETE FROM events WHERE id NOT IN (SELECT id FROM events ORDER BY id DESC LIMIT 400)")

# =============================================================== ratio math =
def ratio_defs():
    out = []
    for r in rows("SELECT * FROM ratio_defs ORDER BY builtin DESC, key"):
        r["num"] = json.loads(r["num_json"]); r["den"] = json.loads(r["den_json"])
        out.append(r)
    return out

def ratio_def(key):
    for r in ratio_defs():
        if r["key"] == key:
            return r
    return None

def expr_str(tokens):
    parts = []
    for i, (op, f) in enumerate(tokens):
        lab = FIELDS.get(f, f)
        parts.append(lab if i == 0 else f"{'+' if op == '+' else '−'} {lab}")
    return " ".join(parts)

def resolve_values(stmt, ttm_ebitda, ttm_revenue):
    v = {k: float(stmt[k]) for k in STATEMENT_COLS}
    v["ebitda"] = v["revenue"] - v["cogs"] - v["opex"]
    v["debt_service"] = v["interest_expense"] + v["principal_payment"]
    v["quick_assets"] = v["current_assets"] - v["inventory"]
    v["net_income"] = v["ebitda"] - v["depreciation"] - v["interest_expense"] - v["tax"]
    v["ebitda_ttm"] = ttm_ebitda
    v["revenue_ttm"] = ttm_revenue
    return v

def ttm_window(bid, p, n=12):
    ps = [period_add(p, -i) for i in range(n)][::-1]
    df = q(f"SELECT period,revenue,cogs,opex FROM statements WHERE borrower_id=? AND period IN ({','.join('?' * len(ps))})",
           (bid, *ps))
    if len(df) == 0:
        return None, None, []
    e = float((df["revenue"] - df["cogs"] - df["opex"]).sum())
    r = float(df["revenue"].sum())
    k = len(df)
    if k < 12:
        e *= 12 / k; r *= 12 / k
    return e, r, sorted(df["period"].tolist())

def compute_period_ratios(bid, p, run_id=""):
    srows = rows("SELECT * FROM statements WHERE borrower_id=? AND period=?", (bid, p))
    if not srows:
        return []
    stmt = srows[0]
    te, tr, win = ttm_window(bid, p)
    if te is None:
        return []
    vals = resolve_values(stmt, te, tr)
    out = []
    for rd in ratio_defs():
        try:
            num = safe_eval(rd["num"], vals); den = safe_eval(rd["den"], vals)
            value = num / den if abs(den) > 1e-9 else None
        except (ValueError, KeyError):
            num = den = value = None
        inputs = {"values": {f: vals[f] for _, f in rd["num"] + rd["den"]},
                  "statement_id": stmt["id"], "source": stmt["source"],
                  "received_at": stmt["received_at"], "ttm_window": win if any(
                      f in ("ebitda_ttm", "revenue_ttm") for _, f in rd["num"] + rd["den"]) else []}
        exe("INSERT INTO ratios(borrower_id,period,ratio_key,value,numerator,denominator,inputs_json,run_id,computed_at) "
            "VALUES(?,?,?,?,?,?,?,?,?) ON CONFLICT(borrower_id,period,ratio_key) DO UPDATE SET "
            "value=excluded.value, numerator=excluded.numerator, denominator=excluded.denominator, "
            "inputs_json=excluded.inputs_json, run_id=excluded.run_id, computed_at=excluded.computed_at",
            (bid, p, rd["key"], value, num, den, json.dumps(inputs), run_id, now_iso()))
        out.append({"key": rd["key"], "value": value, "num": num, "den": den})
    return out

def latest_period(bid):
    return scalar("SELECT MAX(period) FROM statements WHERE borrower_id=?", (bid,))

def classify(v, op, thr, buf):
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return None
    if op == ">=":
        if v < thr: return "breach"
        if v < thr + buf: return "amber"
        return "ok"
    if v > thr: return "breach"
    if v > thr - buf: return "amber"
    return "ok"

def evaluate_borrower(bid):
    p = latest_period(bid)
    if not p:
        return []
    vals = {r["ratio_key"]: r["value"] for r in rows(
        "SELECT ratio_key,value FROM ratios WHERE borrower_id=? AND period=?", (bid, p))}
    out = []
    for c in rows("SELECT c.*, l.ref FROM covenants c JOIN loans l ON l.id=c.loan_id "
                  "WHERE c.borrower_id=? AND c.active=1", (bid,)):
        rd = ratio_def(c["ratio_key"])
        if rd is None:
            continue
        v = vals.get(c["ratio_key"])
        stt = classify(v, c["operator"], c["threshold"], c["buffer"])
        if stt in ("breach", "amber"):
            out.append(dict(covenant=c, ratio=rd, value=v, status=stt, period=p))
    return out

# ========================================================= synthetic engine =
def gen_statement(bid, p, received_at, active_scenarios=()):
    cfg = CFG[bid]
    rng = np.random.default_rng(zlib.crc32(f"{bid}|{p}".encode()))
    t = month_index(p)
    m = int(p.split("-")[1]) - 1
    rev_mult, margin_adj, rate_adj = 1.0, 0.0, 0.0
    for s in active_scenarios:
        if s == "revenue_shock": rev_mult *= 0.85
        if s == "growth_sprint": rev_mult *= 1.12
        if s == "cost_squeeze": margin_adj -= 0.045
        if s == "rate_hike": rate_adj += 0.025
    season = 1 + cfg["samp"] * np.sin(2 * np.pi * (m - cfg["sphase"]) / 12)
    revenue = cfg["base"] * (1 + cfg["growth"]) ** t * season * (1 + rng.normal(0, .018)) * rev_mult
    margin = float(np.clip(cfg["m0"] + cfg["slope"] * t + margin_adj, .03, .35))
    margin = min(margin, cfg["gross"] - .02)
    ebitda = revenue * margin
    cogs = revenue * (1 - cfg["gross"])
    opex = revenue * (cfg["gross"] - margin)
    debt = max(cfg["debt0"] * .4, cfg["debt0"] + cfg["dslope"] * t)
    interest = debt * (cfg["rate"] + rate_adj) / 12
    principal = cfg["debt0"] * .012
    fixed0 = cfg["debt0"] * 1.5
    dep = fixed0 * .006
    tax = max(0.0, (ebitda - dep - interest)) * .24
    recv = revenue * cfg["dsO"] / 30
    inv = cogs * cfg["invd"] / 30
    cl = cogs * cfg["payd"] / 30 + .22 * debt + revenue * .05
    if cfg["tcr"] == "season":
        target = 1.45 + .28 * np.sin(2 * np.pi * (m - 3) / 12) + rng.normal(0, .008)
        cash = max(20_000, target * cl - recv - inv)
    elif cfg["tcr"]:
        cash = max(20_000, (cfg["tcr"] + rng.normal(0, .01)) * cl - recv - inv)
    elif cfg["tqr"]:
        cash = max(20_000, (cfg["tqr"] + rng.normal(0, .01)) * cl - recv)
    else:
        cash = max(30_000, revenue * .22 * (1 + rng.normal(0, .06)))
    ca = cash + recv + inv
    equity = max(cfg["eq0"] * .3, cfg["eq0"] * (1 + cfg["eqs"] * t))
    d = dict(revenue=revenue, cogs=cogs, opex=opex, depreciation=dep, interest_expense=interest,
             principal_payment=principal, tax=tax, current_assets=ca, inventory=inv, cash=cash,
             receivables=recv, current_liabilities=cl, total_debt=debt, equity=equity,
             total_assets=fixed0 + ca)
    d = {k: round(float(v)) for k, v in d.items()}
    d.update(borrower_id=bid, period=p, received_at=received_at)
    return d, debt * .8

def active_scenario_kinds(bid):
    return [r["kind"] for r in rows("SELECT kind FROM scenarios WHERE borrower_id=? AND ticks_left>0", (bid,))]

def ingest_statement(data, source, run_id=""):
    sid = exe("INSERT INTO statements(borrower_id,period," + ",".join(STATEMENT_COLS) + ",source,received_at) "
              "VALUES(?,?," + ",".join("?" * len(STATEMENT_COLS)) + ",?,?) "
              "ON CONFLICT(borrower_id,period) DO UPDATE SET " +
              ",".join(f"{k}=excluded.{k}" for k in STATEMENT_COLS) +
              ",source=excluded.source,received_at=excluded.received_at",
              (data["borrower_id"], data["period"], *[data[k] for k in STATEMENT_COLS],
               source, data["received_at"]))
    return sid

# ============================================================== deadlines ==
def quarter_end(y, qq):
    m = qq * 3
    return date(y, m, calendar.monthrange(y, m)[1])

def _dl_row(b, kind, period, due, received, today):
    if received:
        rd = date.fromisoformat(received)
        status = "on_time" if rd <= due else "late"
        days = (due - rd).days
    else:
        days = (due - today).days
        status = "overdue" if days < 0 else ("due_soon" if days <= 7 else "upcoming")
    return dict(borrower_id=b["id"], borrower=b["short"], kind=kind, period=period,
                due=due.isoformat(), received=received or "", days=days, status=status)

def deadlines_frame(today):
    out = []
    fil = {(r["borrower_id"], r["kind"], r["period"]): r for r in rows("SELECT * FROM filings")}
    pm = prev_month(today)
    for b in rows("SELECT * FROM borrowers ORDER BY id"):
        bid = b["id"]
        stmts = {r["period"]: r["received_at"][:10] for r in rows(
            "SELECT period,received_at FROM statements WHERE borrower_id=?", (bid,))}
        monthly = []
        for p in all_periods_upto(pm):
            due = period_end(p) + timedelta(days=b["reporting_days"])
            monthly.append(_dl_row(b, "monthly", p, due, stmts.get(p), today))
        rec = [r for r in monthly if r["received"]]
        unrec = [r for r in monthly if not r["received"]]
        out += sorted(rec, key=lambda r: r["period"])[-2:] + unrec
        cur = f"{today.year}-{today.month:02d}"
        out.append(_dl_row(b, "monthly", cur, period_end(cur) + timedelta(days=b["reporting_days"]), None, today))
        qs = []
        for y in range(2025, today.year + 2):
            for qq in (1, 2, 3, 4):
                qe = quarter_end(y, qq)
                if qe < today:
                    qs.append((f"{y}-Q{qq}", qe))
        qrows = []
        for lab, qe in qs:
            f = fil.get((bid, "quarterly", lab))
            qrows.append(_dl_row(b, "quarterly", lab, qe + timedelta(days=45),
                                 f["received_date"] if f else None, today))
        qrec = [r for r in qrows if r["received"]]
        out += sorted(qrec, key=lambda r: r["period"])[-2:] + [r for r in qrows if not r["received"]]
        if qs:
            ny, nq = qs[-1][0].split("-Q")
            nq = int(nq) + 1; ny = int(ny)
            if nq > 4: nq = 1; ny += 1
            out.append(_dl_row(b, "quarterly", f"{ny}-Q{nq}", quarter_end(ny, nq) + timedelta(days=45), None, today))
        for y in range(2025, today.year + 1):
            f = fil.get((bid, "annual", str(y)))
            out.append(_dl_row(b, "annual", str(y), date(y + 1, 4, 30),
                               f["received_date"] if f else None, today))
    df = pd.DataFrame(out)
    return df.sort_values("due").reset_index(drop=True)

# ============================================================ alert / draft =
def create_alert(bid, kind, severity, period, title, detail, value=None, threshold=None,
                 operator="", covenant_id=None, dedup_key=""):
    exist = rows("SELECT id FROM alerts WHERE dedup_key=? AND status IN ('open','acknowledged','escalated')",
                 (dedup_key,))
    if exist:
        return None
    aid = exe("INSERT INTO alerts(created_at,sim_date,borrower_id,covenant_id,kind,severity,period,title,"
              "detail,value,threshold,operator,status,dedup_key) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
              (now_iso(), sim_today().isoformat(), bid, covenant_id, kind, severity, period, title,
               detail, value, threshold, operator, "open", dedup_key))
    b = rows("SELECT short FROM borrowers WHERE id=?", (bid,))[0]["short"]
    log_event(f"{b}: {title}", severity, bid)
    return aid

TONE_OPEN = {
    "Neutral": "I hope this finds you well. As part of our routine portfolio monitoring, I'm writing about the item below.",
    "Supportive": "Thank you for the continued partnership — we know trading conditions have been uneven this year. We'd like to work through the following together, early and constructively.",
    "Firm": "This is a formal monitoring notice under the information undertakings of your facility agreement. Please treat the request below as time-sensitive.",
}
TONE_CLOSE = {
    "Neutral": "We're happy to walk through the figures with your finance team at any point this week.",
    "Supportive": "If cash timing is tight, tell us early — there may be practical options we can discuss together.",
    "Firm": "Please acknowledge receipt of this notice within two business days.",
}

def compose_draft(alert_id):
    a = rows("SELECT * FROM alerts WHERE id=?", (alert_id,))[0]
    if rows("SELECT id FROM drafts WHERE alert_id=?", (alert_id,)):
        return None
    b = rows("SELECT * FROM borrowers WHERE id=?", (a["borrower_id"],))[0]
    loan = rows("SELECT * FROM loans WHERE borrower_id=?", (b["id"],))[0]
    first = b["contact_name"].split()[-1]
    tone = "Neutral"
    if a["kind"] == "breach":
        cov = rows("SELECT * FROM covenants WHERE id=?", (a["covenant_id"],))[0]
        rd = ratio_def(cov["ratio_key"])
        subj = f"[Monitoring] {rd['label']} covenant — {period_long(a['period'])} · {b['name']}"
        body = (f"Dear {first},\n\n{TONE_OPEN[tone]}\n\n"
                f"Facility {loan['ref']} ({loan['facility']}) carries a {rd['label']} covenant of "
                f"{cov['operator']} {fmt_val(cov['threshold'], rd['fmt'])} ({cov['clause']}). "
                f"For {period_long(a['period'])}, our calculation shows {fmt_val(a['value'], rd['fmt'])} "
                f"against that threshold, based on the management accounts received "
                f"{a['sim_date']}.\n\n"
                f"To help our credit team review this properly, could you please provide within "
                f"{cov['cure_days']} days:\n"
                f"  1. Confirmation (or correction) of the {a['period']} figures we hold;\n"
                f"  2. A short note on the drivers behind the movement;\n"
                f"  3. Any remediation or cure plan you wish us to consider.\n\n"
                f"{TONE_CLOSE[tone]}\n\n"
                f"Kind regards,\nPortfolio Monitoring — Covenant Sentinel")
    else:
        subj = f"[Reminder] {a['title']}"
        body = (f"Dear {first},\n\n{TONE_OPEN[tone]}\n\n"
                f"Our records show the following reporting item for facility {loan['ref']} is outstanding: "
                f"{a['title']}. {a['detail']}\n\n"
                f"Could you please send the package, or an expected filing date, within 5 business days? "
                f"If your team needs the reporting template or a short extension, let us know and we will "
                f"route the request to our credit team for review.\n\n{TONE_CLOSE[tone]}\n\n"
                f"Kind regards,\nPortfolio Monitoring — Covenant Sentinel")
    did = exe("INSERT INTO drafts(created_at,alert_id,borrower_id,subject,body,tone,status) "
              "VALUES(?,?,?,?,?,?,?)", (now_iso(), alert_id, b["id"], subj, body, tone, "pending_review"))
    log_event(f"Draft communication queued for human review — {b['short']}", "medium", b["id"])
    return did

def regenerate_draft(did, tone):
    d = rows("SELECT * FROM drafts WHERE id=?", (did,))[0]
    b = rows("SELECT * FROM borrowers WHERE id=?", (d["borrower_id"],))[0]
    lines = d["body"].split("\n\n")
    if len(lines) >= 3:
        lines[1] = TONE_OPEN[tone]
        for i, ln in enumerate(lines):
            if ln.startswith(("We're happy", "If cash timing", "Please acknowledge")):
                lines[i] = TONE_CLOSE[tone]
    body = "\n\n".join(lines)
    exe("UPDATE drafts SET body=?, tone=? WHERE id=?", (body, tone, did))
    audit("draft_regenerated", "draft", did, f"Tone set to {tone} for {b['short']}")
    return body

DRAFT_FOOTER = ("⚖️ Advisory draft prepared by the offline explanation engine. No lending or default "
                "determination has been made. Requires human approval before sending.")

# ============================================================ orchestrator ==
STAGES = [("ingest", "📥 Ingest"), ("validate", "🧪 Validate"), ("compute_ratios", "🧮 Ratios"),
          ("evaluate_covenants", "⚖️ Evaluate"), ("deadlines", "⏰ Deadlines"),
          ("alerts", "🚨 Alerts"), ("drafts", "✉️ Drafts"), ("review_queue", "🧑‍⚖️ Review")]

def run_pipeline(trigger, plan=None, affected=None, persist="auto"):
    """Staged workflow with per-stage timing, one retry, and full audit trail."""
    t0 = time.perf_counter()
    run_id = uuid.uuid4().hex[:10]
    today = sim_today()
    ctx = dict(new_statements=0, exceptions=[], dl_exceptions=[], new_alerts=[], new_drafts=0, toasts=[])
    stages = []
    plan = plan or []
    all_bids = [b["id"] for b in rows("SELECT id FROM borrowers ORDER BY id")]
    affected = affected if affected is not None else ([p[0] for p in plan] if plan else [])

    def stage(name, fn):
        s0 = time.perf_counter()
        status, detail = "ok", ""
        for attempt in (1, 2):
            try:
                detail = fn() or ""
                break
            except Exception as e:
                if attempt == 2:
                    status = "failed"; detail = f"{type(e).__name__}: {e}"
                    log_event(f"Pipeline stage '{name}' failed: {e}", "high")
        stages.append(dict(name=name, status=status, ms=round((time.perf_counter() - s0) * 1000, 1),
                           detail=str(detail)))

    def s_ingest():
        n = 0
        for bid, p in plan:
            data, outstanding = gen_statement(bid, p, today.isoformat(), active_scenario_kinds(bid))
            errs = validate_statement(data)
            if errs:
                raise ValueError(f"generated statement invalid: {errs[:2]}")
            ingest_statement(data, "synthetic-feed", run_id)
            exe("UPDATE loans SET outstanding=? WHERE borrower_id=?", (outstanding, bid))
            n += 1
            b = rows("SELECT short,reporting_days FROM borrowers WHERE id=?", (bid,))[0]
            late = today > period_end(p) + timedelta(days=b["reporting_days"])
            log_event(f"{b['short']}: {period_long(p)} management accounts ingested"
                      + (" (LATE filing)" if late else ""), "medium" if late else "info", bid)
        ctx["new_statements"] = n
        return f"{n} statements"

    def s_validate():
        bad = 0
        for bid, p in plan:
            r = rows("SELECT * FROM statements WHERE borrower_id=? AND period=?", (bid, p))
            if r and validate_statement(r[0]):
                bad += 1
        return f"{len(plan)} checked · {bad} rejected"

    def s_compute():
        n = 0
        for bid in affected:
            p = latest_period(bid)
            if p:
                n += len(compute_period_ratios(bid, p, run_id))
        return f"{n} ratio points"

    def s_evaluate():
        for bid in affected:
            ctx["exceptions"] += evaluate_borrower(bid)
        return f"{len(ctx['exceptions'])} exceptions"

    def s_deadlines():
        df = deadlines_frame(today)
        exc = df[df["status"].isin(["overdue", "due_soon"])]
        ctx["dl_exceptions"] = exc.to_dict("records")
        return f"{len(exc)} deadline flags"

    def s_alerts():
        for e in ctx["exceptions"]:
            c, rd = e["covenant"], e["ratio"]
            b = rows("SELECT short FROM borrowers WHERE id=?", (c["borrower_id"],))[0]
            sev = "high" if e["status"] == "breach" else "medium"
            title = (f"{rd['label']} {fmt_val(e['value'], rd['fmt'])} vs "
                     f"{c['operator']} {fmt_val(c['threshold'], rd['fmt'])} ({e['period']})")
            detail = (f"{c['clause']} · facility {c['ref']} · tested on {period_long(e['period'])} accounts. "
                      f"{'Threshold breached' if e['status'] == 'breach' else 'Inside amber early-warning buffer'}. "
                      f"Cure period {c['cure_days']} days. Advisory flag for human review — no credit decision made.")
            aid = create_alert(c["borrower_id"], e["status"], sev, e["period"], title, detail,
                               e["value"], c["threshold"], c["operator"], c["id"],
                               f"cov|{c['id']}|{e['period']}|{e['status']}")
            if aid:
                ctx["new_alerts"].append(aid)
                if sev == "high":
                    ctx["toasts"].append(f"🔴 {b['short']}: {title}")
        for e in ctx["dl_exceptions"]:
            sev = "high" if e["status"] == "overdue" else "low"
            kl = KIND_LABEL[e["kind"]]
            if e["status"] == "overdue":
                title = f"{kl} {e['period']} overdue by {-e['days']} days"
                detail = f"Due {e['due']} under the reporting undertakings. Not yet received. Human follow-up required."
            else:
                title = f"{kl} {e['period']} due in {e['days']} days"
                detail = f"Due {e['due']}. Pre-deadline reminder for the monitoring team."
            aid = create_alert(e["borrower_id"], "overdue" if e["status"] == "overdue" else "due_soon",
                               sev, e["period"], title, detail, None, None, "", None,
                               f"dl|{e['borrower_id']}|{e['kind']}|{e['period']}|{e['status']}")
            if aid:
                ctx["new_alerts"].append(aid)
                if sev == "high":
                    ctx["toasts"].append(f"⏰ {e['borrower']}: {title}")
        return f"{len(ctx['new_alerts'])} new alerts"

    def s_drafts():
        n = 0
        for aid in ctx["new_alerts"]:
            a = rows("SELECT kind FROM alerts WHERE id=?", (aid,))[0]
            if a["kind"] in ("breach", "overdue") and compose_draft(aid):
                n += 1
        ctx["new_drafts"] = n
        return f"{n} drafts queued"

    def s_review():
        op = scalar("SELECT COUNT(*) FROM alerts WHERE status IN ('open','acknowledged','escalated')")
        pd_ = scalar("SELECT COUNT(*) FROM drafts WHERE status='pending_review'")
        return f"{op} open alerts · {pd_} awaiting approval"

    fns = [s_ingest, s_validate, s_compute, s_evaluate, s_deadlines, s_alerts, s_drafts, s_review]
    failed = False
    for (name, _), fn in zip(STAGES, fns):
        if failed:
            stages.append(dict(name=name, status="skipped", ms=0, detail="upstream failure"))
            continue
        stage(name, fn)
        if stages[-1]["status"] == "failed":
            failed = True
    dur = round((time.perf_counter() - t0) * 1000, 1)
    summary = (f"{ctx['new_statements']} statements · {len(ctx['new_alerts'])} alerts · "
               f"{ctx['new_drafts']} drafts")
    status = "failed" if failed else "ok"
    did_work = ctx["new_statements"] or ctx["new_alerts"] or ctx["new_drafts"]
    if persist == "always" or (persist == "auto" and did_work):
        exe("INSERT INTO pipeline_runs(started_at,trigger,status,stages_json,duration_ms,summary) "
            "VALUES(?,?,?,?,?,?)", (now_iso(), trigger, status, json.dumps(stages), dur, summary))
        exe("DELETE FROM pipeline_runs WHERE id NOT IN (SELECT id FROM pipeline_runs ORDER BY id DESC LIMIT 80)")
        audit("pipeline_run", "orchestrator", run_id, f"{trigger}: {summary} ({dur} ms)",
              actor="workflow-engine", role="system")
    return dict(run_id=run_id, stages=stages, ctx=ctx, summary=summary, duration=dur, status=status)

def advance_tick():
    today = sim_today() + timedelta(days=DAYS_PER_TICK)
    set_meta("sim_date", today.isoformat())
    tick = int(get_meta("tick", "0")) + 1
    set_meta("tick", tick)
    exe("UPDATE scenarios SET ticks_left=ticks_left-1 WHERE ticks_left>0")
    for s in rows("SELECT * FROM scenarios WHERE ticks_left=0"):
        exe("DELETE FROM scenarios WHERE id=?", (s["id"],))
        log_event(f"Scenario '{s['label']}' expired", "info", s["borrower_id"])
    pm = prev_month(today)
    plan = []
    for b in rows("SELECT * FROM borrowers ORDER BY id"):
        lp = latest_period(b["id"])
        if not lp:
            continue
        nxt = period_add(lp, 1)
        guard_n = 0
        while period_end(nxt) < today and month_index(nxt) <= month_index(pm) and guard_n < 4:
            lag = b["lag_days"] + (25 if "late_filing" in active_scenario_kinds(b["id"]) else 0)
            if today >= period_end(nxt) + timedelta(days=lag):
                plan.append((b["id"], nxt))
            nxt = period_add(nxt, 1)
            guard_n += 1
    sweep = tick % 7 == 0
    all_bids = [b["id"] for b in rows("SELECT id FROM borrowers ORDER BY id")]
    res = run_pipeline("sim_tick" if plan else ("scheduled_sweep" if sweep else "deadline_scan"),
                       plan=plan, affected=(all_bids if sweep else None),
                       persist=("always" if sweep else "auto"))
    if sweep and not plan:
        log_event(f"Monitoring sweep complete — {len(all_bids)} borrowers, "
                  f"{scalar('SELECT COUNT(*) FROM covenants WHERE active=1')} covenants tested", "info")
    return res["ctx"]["toasts"]

# =================================================================== seed ===
def seed_all():
    set_meta("sim_date", SIM_START)
    set_meta("tick", 0)
    for rd in BUILTIN_RATIOS:
        exe("INSERT OR REPLACE INTO ratio_defs(key,label,short,num_json,den_json,fmt,direction,builtin,created_by,descr) "
            "VALUES(?,?,?,?,?,?,?,?,?,?)",
            (rd["key"], rd["label"], rd["short"], json.dumps(rd["num"]), json.dumps(rd["den"]),
             rd["fmt"], rd["direction"], 1, "system", rd["desc"]))
    for (bid, name, short, sector, city, country, grade, cn, ce) in BORROWERS:
        exe("INSERT OR REPLACE INTO borrowers VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
            (bid, name, short, sector, city, country, grade, cn, ce,
             CFG[bid]["rdays"], CFG[bid]["lag"], "2024-01-15"))
    for (bid, ref, fac, principal, rate, start, mat) in LOANS:
        exe("INSERT OR REPLACE INTO loans VALUES(?,?,?,?,?,?,?,?,?)",
            (bid, bid, ref, fac, principal, principal, rate, start, mat))
    for (bid, key, op, thr, buf, freq, cure, clause) in COVENANTS:
        exe("INSERT INTO covenants(loan_id,borrower_id,ratio_key,operator,threshold,buffer,frequency,cure_days,active,clause) "
            "VALUES(?,?,?,?,?,?,?,?,?,?)", (bid, bid, key, op, thr, buf, freq, cure, 1, clause))
    today = sim_today()
    pm = prev_month(today)
    n_stmts = 0
    for b in BORROWERS:
        bid = b[0]
        for p in all_periods_upto(pm):
            if bid == 1 and p in ("2026-10", "2026-11"):
                continue  # Atlas is the late reporter — Oct/Nov missing at t0
            lag = CFG[bid]["lag"]
            recv = period_end(p) + timedelta(days=lag)
            data, outstanding = gen_statement(bid, p, recv.isoformat())
            ingest_statement(data, "synthetic-seed")
            exe("UPDATE loans SET outstanding=? WHERE borrower_id=?", (outstanding, bid))
            n_stmts += 1
        for p in all_periods_upto(pm):
            compute_period_ratios(bid, p, "seed")
    rng = np.random.default_rng(11)
    for b in BORROWERS:
        bid = b[0]
        for y in (2025, 2026):
            for qq in (1, 2, 3, 4):
                qe = quarter_end(y, qq)
                if qe >= today:
                    continue
                lab = f"{y}-Q{qq}"
                due = qe + timedelta(days=45)
                if bid == 1 and lab == "2026-Q3":
                    continue  # overdue certificate
                recv = due + timedelta(days=6) if (bid == 3 and lab == "2026-Q3") else \
                    due - timedelta(days=int(rng.integers(2, 12)))
                exe("INSERT INTO filings(borrower_id,kind,period,due_date,received_date) VALUES(?,?,?,?,?)",
                    (bid, "quarterly", lab, due.isoformat(), recv.isoformat()))
        due = date(2026, 4, 30)
        recv = due + timedelta(days=9) if bid == 3 else due - timedelta(days=int(rng.integers(5, 25)))
        exe("INSERT INTO filings(borrower_id,kind,period,due_date,received_date) VALUES(?,?,?,?,?)",
            (bid, "annual", "2025", due.isoformat(), recv.isoformat()))
    audit("demo_seeded", "system", "", f"Synthetic portfolio: 8 borrowers, {n_stmts} statements, "
          f"{len(COVENANTS)} covenants. Deterministic RNG. No real customer data.",
          actor="workflow-engine", role="system")
    audit("covenants_configured", "covenant", "batch", "20 financial covenants registered from facility agreements",
          actor="A. Rivera", role="Credit Analyst")
    # historical, human-resolved breach alerts + sent drafts (from real computed history)
    hist = [(2, "dscr", "2026-07", "Cure plan received 2026-08-12; deleveraging milestones agreed. Monitoring continues — no credit action taken."),
            (4, "current_ratio", "2026-01", "Seasonal working-capital dip cured per February accounts. Closed by reviewer."),
            (3, "leverage", "2026-08", "Equity-cure option discussed with sponsor; formal decision reserved to credit committee.")]
    for bid, key, p, note in hist:
        rv = rows("SELECT value FROM ratios WHERE borrower_id=? AND period=? AND ratio_key=?", (bid, p, key))
        cov = rows("SELECT * FROM covenants WHERE borrower_id=? AND ratio_key=?", (bid, key))
        if not rv or not cov or rv[0]["value"] is None:
            continue
        cov = cov[0]; rd = ratio_def(key)
        if classify(rv[0]["value"], cov["operator"], cov["threshold"], cov["buffer"]) != "breach":
            continue
        b = rows("SELECT * FROM borrowers WHERE id=?", (bid,))[0]
        title = (f"{rd['label']} {fmt_val(rv[0]['value'], rd['fmt'])} vs "
                 f"{cov['operator']} {fmt_val(cov['threshold'], rd['fmt'])} ({p})")
        detail = f"{cov['clause']} historical breach — handled by credit reviewer."
        aid = exe("INSERT INTO alerts(created_at,sim_date,borrower_id,covenant_id,kind,severity,period,title,"
                  "detail,value,threshold,operator,status,dedup_key,decision_by,decision_at,decision_note) "
                  "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                  (now_iso(), p + "-28", bid, cov["id"], "breach", "high", p, title, detail,
                   rv[0]["value"], cov["threshold"], cov["operator"], "resolved",
                   f"cov|{cov['id']}|{p}|breach|hist", "M. Okafor", now_iso(), note))
        subj = f"[Monitoring] {rd['label']} covenant — {period_long(p)} · {b['name']}"
        body = (f"Dear {b['contact_name'].split()[-1]},\n\nFollowing our review of {period_long(p)}, "
                f"{rd['label']} stood at {fmt_val(rv[0]['value'], rd['fmt'])} against "
                f"{cov['operator']} {fmt_val(cov['threshold'], rd['fmt'])}. Thank you for the remediation plan — "
                f"we will continue routine monitoring.\n\nKind regards,\nPortfolio Monitoring")
        did = exe("INSERT INTO drafts(created_at,alert_id,borrower_id,subject,body,tone,status,reviewed_by,reviewed_at,review_note) "
                  "VALUES(?,?,?,?,?,?,?,?,?,?)",
                  (now_iso(), aid, bid, subj, body, "Neutral", "sent", "M. Okafor", now_iso(),
                   "Approved after review of figures"))
        exe("INSERT INTO outbox(sent_at,draft_id,borrower_id,to_email,subject,body,sent_by) VALUES(?,?,?,?,?,?,?)",
            (now_iso(), did, bid, b["contact_email"], subj, body, "M. Okafor"))
        audit("alert_resolved", "alert", aid, note, actor="M. Okafor", role="Credit Reviewer")
        audit("communication_sent", "draft", did, f"Sent to {mask_email(b['contact_email'])} (simulated outbox)",
              actor="M. Okafor", role="Credit Reviewer")
    log_event("Synthetic portfolio loaded — 8 SMEs · 23 months of history · 20 covenants armed", "info")
    log_event("Live simulation started — statements, deadlines and thresholds now monitored continuously", "info")
    res = run_pipeline("initial_seed", affected=[b[0] for b in BORROWERS], persist="always")
    audit("initial_pipeline_completed", "orchestrator", res["run_id"], res["summary"],
          actor="workflow-engine", role="system")
    set_meta("seed_complete", "1")

def wipe_all():
    with closing(db()) as c:
        for t in WIPE_TABLES:
            c.execute(f"DELETE FROM {t}")
        c.execute("DELETE FROM sqlite_sequence")
        c.commit()

def reset_demo():
    wipe_all()
    seed_all()

def bootstrap():
    with closing(db()) as c:
        c.executescript(SCHEMA)
        c.commit()
    # Auto-repair: a previously interrupted seed (e.g. an older crashed run) is
    # detected via the seed_complete flag and cleanly reseeded.
    if scalar("SELECT COUNT(*) FROM borrowers") == 0 or get_meta("seed_complete") != "1":
        wipe_all()
        seed_all()

# =============================================================== UI helpers =
def chip(label, cls):
    return f'<span class="cs-pill {cls}">{html.escape(str(label))}</span>'

def table_html(df, cols, height=340, empty="Nothing here yet — the live simulation will populate this."):
    if df is None or len(df) == 0:
        return f'<div class="cs-empty">{html.escape(empty)}</div>'
    thead = "".join(f"<th>{html.escape(c['label'])}</th>" for c in cols)
    trs = []
    for _, r in df.iterrows():
        tds = []
        for c in cols:
            v = r.get(c["k"]); kind = c.get("kind", "text")
            if kind == "pill":
                lab, cls = c["map"].get(str(v), (str(v), "p-mut"))
                cell = chip(lab, cls)
            elif kind == "money":
                cell = f'<span class="cs-mono">{fmt_money(v)}</span>'
            elif kind in ("mono", "num"):
                cell = f'<span class="cs-mono">{html.escape("—" if v is None else str(v))}</span>'
            else:
                cell = html.escape("" if v is None or (isinstance(v, float) and pd.isna(v)) else str(v))
            align = ' style="text-align:right"' if kind in ("money", "num") else ""
            tds.append(f"<td{align}>{cell}</td>")
        trs.append("<tr>" + "".join(tds) + "</tr>")
    return (f'<div class="cs-scroll" style="max-height:{height}px"><table class="cs-table">'
            f'<thead><tr>{thead}</tr></thead><tbody>{"".join(trs)}</tbody></table></div>')

TPL = go.layout.Template(layout=go.Layout(
    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
    font=dict(family="Inter, sans-serif", color="#C9D4F2", size=12),
    colorway=PALETTE, xaxis=dict(gridcolor="#1B2748", zerolinecolor="#26335A"),
    yaxis=dict(gridcolor="#1B2748", zerolinecolor="#26335A")))

def base_fig(fig, h=320, legend=False):
    fig.update_layout(template=TPL, height=h, margin=dict(l=10, r=10, t=34, b=10),
                      showlegend=legend, legend=dict(bgcolor="rgba(0,0,0,0)", orientation="h", y=1.12),
                      hoverlabel=dict(bgcolor="#131F3D", font_color="#EAF0FF", bordercolor="#38BDF8"))
    return fig

PLOT_CFG = {"displayModeBar": False, "responsive": True}

def show_fig(fig, key):
    try:
        st.plotly_chart(fig, width="stretch", config=PLOT_CFG, key=key)
    except TypeError:
        st.plotly_chart(fig, use_container_width=True, config=PLOT_CFG, key=key)

def section(title, icon=""):
    st.markdown(f'<div class="cs-sec">{icon} {html.escape(title)}</div>', unsafe_allow_html=True)

def kpi_row(cards):
    for col, (label, value, sub, color) in zip(st.columns(len(cards)), cards):
        col.markdown(f'<div class="cs-kpi" style="--ac:{color}"><div class="l">{html.escape(label)}</div>'
                     f'<div class="v">{html.escape(str(value))}</div><div class="s">{html.escape(sub)}</div></div>',
                     unsafe_allow_html=True)

def hero():
    running = st.session_state.get("sim_running", True)
    today = sim_today()
    tick = get_meta("tick", "0")
    role = st.session_state.get("role", "Credit Reviewer")
    dot = "cs-dot" if running else "cs-dot paused"
    state = "LIVE SIMULATION" if running else "PAUSED"
    st.markdown(f"""
<div class="cs-hero">
  <div class="cs-brand"><div class="cs-logo">🛡️</div>
    <div><div class="cs-title cs-display">{APP_NAME}</div><div class="cs-sub">{APP_TAG}</div></div></div>
  <div class="cs-live">
    <div style="display:flex;align-items:center;gap:8px;"><span class="{dot}"></span>
      <span style="font-size:.72rem;font-weight:700;letter-spacing:1.6px;color:#B9C4E4;">{state}</span></div>
    <div class="cs-clock"><small>SIMULATED PORTFOLIO DATE · TICK {tick}</small>{today.strftime('%a %d %b %Y')}</div>
    <div>{chip(role, 'p-vio')}</div>
  </div>
</div>
<div class="cs-note">⚖️ <b>Advisory system.</b> Covenant Sentinel monitors, calculates and drafts — it never makes lending
or default determinations. Every credit-facing action requires an explicit human decision, recorded in the hash-chained audit log.</div>
""", unsafe_allow_html=True)

def pipeline_strip(stages):
    parts = []
    for s in stages:
        icon = "✅" if s["status"] == "ok" else ("❌" if s["status"] == "failed" else "⏭️")
        parts.append(f'<div class="cs-stage {s["status"]}"><b>{icon} {html.escape(s["name"].replace("_", " "))}</b>'
                     f'<span class="ms">{s["ms"]} ms</span></div>')
    st.markdown(f'<div class="cs-stages">{"".join(parts)}</div>', unsafe_allow_html=True)

def feed_html(limit=12):
    evs = rows("SELECT * FROM events ORDER BY id DESC LIMIT ?", (limit,))
    if not evs:
        return '<div class="cs-empty">Event stream warming up…</div>'
    items = []
    for e in evs:
        t = e["ts"][11:]
        items.append(f'<div class="cs-ev"><span class="t">{t}</span>'
                     f'<span class="d d-{e["severity"]}"></span><span class="m">{html.escape(e["message"])}</span></div>')
    return f'<div class="cs-feed">{"".join(items)}</div>'

def borrower_options():
    return rows("SELECT id,name,short FROM borrowers ORDER BY id")

def latest_matrix():
    bs = rows("SELECT * FROM borrowers ORDER BY id")
    keys = [r["key"] for r in BUILTIN_RATIOS]
    shorts = {r["key"]: r["short"] for r in BUILTIN_RATIOS}
    z, text, hover = [], [], []
    for b in bs:
        p = latest_period(b["id"])
        vals = {r["ratio_key"]: r["value"] for r in rows(
            "SELECT ratio_key,value FROM ratios WHERE borrower_id=? AND period=?", (b["id"], p))} if p else {}
        covs = {c["ratio_key"]: c for c in rows(
            "SELECT * FROM covenants WHERE borrower_id=? AND active=1", (b["id"],))}
        zr, tr, hr = [], [], []
        for k in keys:
            v = vals.get(k); rd = ratio_def(k)
            if k in covs:
                c = covs[k]
                stt = classify(v, c["operator"], c["threshold"], c["buffer"])
                zr.append({"breach": 0, "amber": 1, "ok": 2}.get(stt, -1))
                hr.append(f"{c['operator']} {fmt_val(c['threshold'], rd['fmt'])} · {stt or 'n/a'} · {p}")
            else:
                zr.append(-1); hr.append(f"monitored (no covenant) · {p}")
            tr.append(fmt_val(v, rd["fmt"]))
        z.append(zr); text.append(tr); hover.append(hr)
    return bs, keys, shorts, z, text, hover

# ============================================================ security suite =
def run_security_suite():
    results = []

    def run(name, desc, fn):
        t0 = time.perf_counter()
        try:
            ok, ev = fn()
        except Exception as e:
            ok, ev = False, f"{type(e).__name__}: {e}"
        results.append(dict(test=name, description=desc, passed=bool(ok), evidence=str(ev),
                            ms=round((time.perf_counter() - t0) * 1000, 2)))

    def t_sqli():
        payload = "' OR 1=1; --"
        before = scalar("SELECT COUNT(*) FROM borrowers")
        df = q("SELECT * FROM borrowers WHERE name LIKE ?", (f"%{payload}%",))
        stacked_blocked = False
        try:
            with closing(db()) as c:
                c.execute("SELECT 1; DROP TABLE borrowers")
        except Exception:
            stacked_blocked = True
        after = scalar("SELECT COUNT(*) FROM borrowers")
        ok = len(df) == 0 and before == after and stacked_blocked
        return ok, f"Injection payload returned {len(df)} rows; row count {before}→{after}; stacked statements blocked={stacked_blocked}"

    def t_xss():
        df = pd.DataFrame({"name": ["<script>alert('x')</script>"], "note": ["<img onerror=evil>"]})
        h = table_html(df, [{"k": "name", "label": "Name"}, {"k": "note", "label": "Note"}])
        ok = "&lt;script&gt;" in h and "<script>alert" not in h and "<img onerror" not in h
        return ok, "All rendered cells HTML-escaped; script/img payloads neutralised in output"

    def t_rbac():
        denied = not guard("approve_draft", silent=True, role="Credit Analyst")
        allowed = can("approve_draft", "Credit Reviewer")
        ok = denied and allowed
        return ok, "Analyst approve_draft → DENIED (audited); Reviewer → allowed. Segregation of duties enforced."

    def t_validation():
        bad = {"period": "2026-13", "revenue": -5}
        errs = validate_statement(bad)
        ok = len(errs) >= 2
        return ok, f"Malformed statement rejected with {len(errs)} errors: {errs[:3]}"

    def t_sandbox():
        blocked = 0
        for f in ("__import__", "os.system", "equity; DROP"):
            try:
                safe_eval([["+", f]], {})
            except ValueError:
                blocked += 1
        ok = blocked == 3
        return ok, f"{blocked}/3 hostile expression fields rejected by whitelist evaluator (no eval/exec anywhere)"

    def t_pii():
        m = mask_email("k.vogel@atlas-components.example")
        ok = "k.vogel" not in m and m.endswith("@atlas-components.example")
        return ok, f"Masked contact: {m} — local part redacted for read-only roles"

    def t_chain():
        ok, n, bad = verify_chain()
        return ok, f"SHA-256 hash chain verified across {n} audit entries" + ("" if ok else f" — broken at #{bad}")

    def t_tamper():
        rs = rows("SELECT * FROM audit ORDER BY id")
        if len(rs) < 3:
            return False, "Not enough audit rows"
        rs = [dict(r) for r in rs]
        mid = len(rs) // 2
        rs[mid]["detail"] = rs[mid]["detail"] + " [TAMPERED COPY]"
        prev, detected = "GENESIS", None
        for r in rs:
            h = _chain_hash(prev, r["ts"], r["actor"], r["role"], r["action"], r["entity"], r["entity_id"], r["detail"])
            if h != r["hash"] or r["prev_hash"] != prev:
                detected = r["id"]; break
            prev = r["hash"]
        ok = detected is not None
        return ok, f"Tampering simulated on an in-memory COPY; verifier flagged entry #{detected}. Live log untouched."

    def t_rate():
        key = f"sec_{uuid.uuid4().hex}"
        outcomes = [rate_allow(key, cap=10, per=60) for _ in range(15)]
        ok = sum(outcomes) == 10
        return ok, f"Token bucket: {sum(outcomes)}/15 rapid calls allowed (cap 10/min), {15 - sum(outcomes)} throttled"

    def t_secrets():
        src = Path(__file__).read_text(encoding="utf-8")
        pats = [r"(api[_-]?key|secret|passwd|token)\s*=\s*['\"][A-Za-z0-9_\-]{16,}['\"]", r"sk-[A-Za-z0-9]{20,}"]
        hits = sum(len(re.findall(p, src, re.I)) for p in pats)
        ok = hits == 0
        return ok, f"Source scanned for hardcoded credentials: {hits} findings. All processing local; zero outbound API calls."

    run("SQL injection resistance", "Parameterized queries + single-statement driver", t_sqli)
    run("Stored XSS neutralisation", "Every rendered cell HTML-escaped", t_xss)
    run("RBAC / segregation of duties", "Analyst cannot approve; denials audited", t_rbac)
    run("Input validation", "Malformed statements rejected before ingest", t_validation)
    run("Expression sandbox", "Ratio formulas restricted to whitelisted fields", t_sandbox)
    run("PII masking", "Contact details redacted for read-only roles", t_pii)
    run("Audit integrity (hash chain)", "SHA-256 chained log verifies end-to-end", t_chain)
    run("Tamper detection", "Mutated copy of the log is detected", t_tamper)
    run("Rate limiting", "Token-bucket throttle on sensitive actions", t_rate)
    run("Secrets scan", "No credentials in source; fully offline", t_secrets)
    passed = sum(r["passed"] for r in results)
    audit("security_suite_run", "security", "suite", f"{passed}/{len(results)} tests passed")
    log_event(f"Security suite executed — {passed}/{len(results)} checks passed", "info")
    return results

# ================================================================== pages ===
def page_dashboard():
    hero()
    today = sim_today()
    bs = rows("SELECT * FROM borrowers ORDER BY id")
    exposure = scalar("SELECT SUM(outstanding) FROM loans") or 0
    n_cov = scalar("SELECT COUNT(*) FROM covenants WHERE active=1")
    open_a = scalar("SELECT COUNT(*) FROM alerts WHERE status IN ('open','acknowledged','escalated')")
    n_over = scalar("SELECT COUNT(*) FROM alerts WHERE kind='overdue' AND status IN ('open','acknowledged','escalated')")
    pend = scalar("SELECT COUNT(*) FROM drafts WHERE status='pending_review'")
    exc = 0
    for b in bs:
        exc += len(evaluate_borrower(b["id"]))
    comp = max(0, round(100 * (n_cov - exc) / max(1, n_cov)))
    kpi_row([
        ("Portfolio exposure", fmt_money(exposure), f"{len(bs)} SME facilities", BLUE),
        ("Covenants armed", n_cov, "tested on every filing", INDIGO),
        ("Open alerts", open_a, "human review required", RED if open_a else MINT),
        ("Overdue filings", n_over, "reporting undertakings", ORANGE if n_over else MINT),
        ("Awaiting approval", pend, "draft communications", VIOLET),
        ("Covenant compliance", f"{comp}%", f"{n_cov - exc}/{n_cov} inside limits", MINT if comp >= 85 else AMBER),
    ])
    st.write("")
    left, right = st.columns([1.9, 1.15], gap="medium")
    with left:
        section("Covenant health matrix — latest tested period", "🧭")
        bs2, keys, shorts, z, text, hover = latest_matrix()
        scale = [[0, GRAYC], [0.1666, GRAYC], [0.1667, RED], [0.4999, RED],
                 [0.5, AMBER], [0.8333, AMBER], [0.8334, MINT], [1, MINT]]
        fig = go.Figure(go.Heatmap(
            z=z, x=[shorts[k] for k in keys], y=[b["short"] for b in bs2],
            text=text, texttemplate="%{text}", textfont=dict(size=11, color="#0A0F1E"),
            customdata=hover, hovertemplate="%{y} · %{x}<br><b>%{text}</b><br>%{customdata}<extra></extra>",
            colorscale=scale, zmin=-1, zmax=2, showscale=False, xgap=3, ygap=3))
        base_fig(fig, h=390)
        fig.update_layout(xaxis=dict(side="top", tickfont=dict(size=11)))
        fig.update_yaxes(autorange="reversed", tickfont=dict(size=11))
        show_fig(fig, "dash_heat")
        st.markdown('<div class="cs-chipline">' + chip("Compliant", "p-ok") + chip("Amber buffer", "p-warn")
                    + chip("Breach", "p-bad") + chip("Monitored · no covenant", "p-mut") + "</div>",
                    unsafe_allow_html=True)
    with right:
        section("Live event stream", "📡")
        st.markdown(feed_html(14), unsafe_allow_html=True)
        lr = rows("SELECT * FROM pipeline_runs ORDER BY id DESC LIMIT 1")
        if lr:
            section(f"Latest orchestrated run · {lr[0]['trigger']}", "⚙️")
            pipeline_strip(json.loads(lr[0]["stages_json"]))
            st.markdown(f'<div class="cs-small">{html.escape(lr[0]["summary"])} · {lr[0]["duration_ms"]} ms total</div>',
                        unsafe_allow_html=True)
    c1, c2, c3 = st.columns([1, 1.25, 1.15], gap="medium")
    with c1:
        section("Open alerts by severity", "🚨")
        adf = q("SELECT severity, COUNT(*) n FROM alerts WHERE status IN ('open','acknowledged','escalated') GROUP BY severity")
        total = int(adf["n"].sum()) if len(adf) else 0
        if total:
            m = {"high": ("High", RED), "medium": ("Medium", AMBER), "low": ("Low", BLUE)}
            fig = go.Figure(go.Pie(labels=[m[s][0] for s in adf["severity"]], values=adf["n"], hole=.68,
                                   marker=dict(colors=[m[s][1] for s in adf["severity"]]),
                                   textinfo="label+value", textfont=dict(size=12)))
        else:
            fig = go.Figure(go.Pie(labels=["All clear"], values=[1], hole=.68,
                                   marker=dict(colors=[MINT]), textinfo="none"))
        base_fig(fig, h=280)
        fig.add_annotation(text=f"<b>{total}</b><br>open", showarrow=False, font=dict(size=17, color=TXT))
        show_fig(fig, "dash_donut")
    with c2:
        section("Exposure by borrower", "🏦")
        edf = q("SELECT b.short, l.outstanding/1e6 AS m, b.sector FROM loans l JOIN borrowers b ON b.id=l.borrower_id ORDER BY m")
        fig = px.bar(edf, x="m", y="short", orientation="h", color="sector", color_discrete_sequence=PALETTE)
        base_fig(fig, h=280)
        fig.update_layout(xaxis_title="€M outstanding", yaxis_title="")
        fig.update_traces(hovertemplate="%{y}: €%{x:.2f}M<extra></extra>")
        show_fig(fig, "dash_exp")
    with c3:
        section("Deadline radar", "⏰")
        dl = deadlines_frame(today)
        nxt = dl[dl["status"].isin(["overdue", "due_soon", "upcoming"])].sort_values("due").head(6)
        if len(nxt) == 0:
            st.markdown('<div class="cs-empty">All filings received 🎉</div>', unsafe_allow_html=True)
        else:
            items = []
            for _, r in nxt.iterrows():
                lab, cls = DL_STATUS_PILL[r["status"]]
                dlabel = f"{-r['days']}d overdue" if r["days"] < 0 else f"in {r['days']}d"
                items.append(f'<div class="cs-dl"><span><b>{html.escape(r["borrower"])}</b> · '
                             f'{html.escape(KIND_LABEL[r["kind"]])} {html.escape(r["period"])}'
                             f'<br><span class="cs-small">due {r["due"]}</span></span>'
                             f'{chip(dlabel, cls)}</div>')
            st.markdown(f'<div class="cs-card" style="padding:6px 10px;">{"".join(items)}</div>',
                        unsafe_allow_html=True)
    section("Portfolio trend — median DSCR & leverage across all borrowers", "📈")
    rdf = q("SELECT period, ratio_key, value FROM ratios WHERE ratio_key IN ('dscr','leverage') AND value IS NOT NULL")
    med = rdf.groupby(["period", "ratio_key"])["value"].median().reset_index()
    t1, t2 = st.columns(2, gap="medium")
    for col, key, thr, lbl, op in [(t1, "dscr", 1.2, "Median DSCR", ">="), (t2, "leverage", 4.0, "Median Leverage", "<=")]:
        d = med[med["ratio_key"] == key].sort_values("period")
        fig = go.Figure(go.Scatter(x=d["period"], y=d["value"], mode="lines+markers",
                                   line=dict(color=BLUE if key == "dscr" else VIOLET, width=2.5),
                                   marker=dict(size=5)))
        fig.add_hline(y=thr, line_dash="dash", line_color=RED,
                      annotation_text=f"typical covenant {op}{thr:.1f}×", annotation_font_color=RED)
        base_fig(fig, h=270)
        fig.update_layout(title=dict(text=lbl, font=dict(size=13)))
        with col:
            show_fig(fig, f"dash_tr_{key}")
    with st.expander("🎬 60-second demo script — what to try first"):
        st.markdown("""<div class="cs-tour">
<b>1 · Watch it live.</b> The simulation is already running — the clock advances, statements arrive, the feed streams, and the health matrix repaints.<br>
<b>2 · Open 🚨 Alerts & Review.</b> Acknowledge an alert as Analyst; switch the sidebar role to <b>Credit Reviewer</b> to resolve or dismiss (a rationale is mandatory and audited).<br>
<b>3 · Open ✉️ Communications.</b> Edit a draft, change its tone, approve it, then send it to the simulated outbox. Notice Analysts can draft but never approve.<br>
<b>4 · Open ⚙️ Simulation.</b> Inject a <b>Revenue shock</b> or <b>Rate hike</b> on a healthy borrower and watch new breaches emerge within a few ticks.<br>
<b>5 · Open 🛡️ Security & Audit.</b> Run the 10-test security suite, verify the SHA-256 audit chain, and try the tamper-detection demo.<br>
<b>6 · Open 🧮 Ratio Lab.</b> Build a custom ratio from whitelisted inputs and attach a covenant to it — it flows straight into monitoring.</div>""",
                    unsafe_allow_html=True)

def page_borrowers():
    hero()
    section("Borrower directory & covenant configuration", "🏦")
    search = st.text_input("Search borrowers (parameterized query — try an injection payload, it's safe)",
                           key="bw_search", placeholder="e.g. Nordwind, retail, Rotterdam…")
    df = q("SELECT b.*, l.outstanding, l.ref FROM borrowers b JOIN loans l ON l.borrower_id=b.id "
           "WHERE b.name LIKE ? OR b.sector LIKE ? OR b.city LIKE ? ORDER BY b.id",
           tuple(f"%{search}%" for _ in range(3)))
    alert_counts = {r["borrower_id"]: r["n"] for r in rows(
        "SELECT borrower_id, COUNT(*) n FROM alerts WHERE status IN ('open','acknowledged','escalated') GROUP BY borrower_id")}
    df["open_alerts"] = df["id"].map(lambda i: alert_counts.get(i, 0))
    st.markdown(table_html(df, [
        {"k": "short", "label": "Borrower"}, {"k": "sector", "label": "Sector"},
        {"k": "city", "label": "City"}, {"k": "grade", "label": "Grade", "kind": "pill", "map": GRADE_PILL},
        {"k": "ref", "label": "Facility", "kind": "mono"}, {"k": "outstanding", "label": "Outstanding", "kind": "money"},
        {"k": "open_alerts", "label": "Open alerts", "kind": "num"},
        {"k": "reporting_days", "label": "Reporting window", "kind": "num"},
    ], height=300), unsafe_allow_html=True)
    opts = borrower_options()
    sel = st.selectbox("Drill into borrower", [b["id"] for b in opts],
                       format_func=lambda i: next(b["name"] for b in opts if b["id"] == i), key="bw_sel")
    b = rows("SELECT * FROM borrowers WHERE id=?", (sel,))[0]
    loan = rows("SELECT * FROM loans WHERE borrower_id=?", (sel,))[0]
    role = st.session_state.get("role")
    masked = role in ("Auditor (read-only)", "Credit Analyst")
    c1, c2 = st.columns([1.1, 1.6], gap="medium")
    with c1:
        st.markdown(f"""<div class="cs-card"><h4>{html.escape(b['name'])} {chip(*GRADE_PILL.get(b['grade'], (b['grade'], 'p-mut')))}</h4>
<div class="cs-small">{html.escape(b['sector'])} · {html.escape(b['city'])}, {html.escape(b['country'])} · onboarded {b['onboarded']}</div>
<hr style="margin:10px 0;">
<div style="font-size:.85rem;color:#C9D4F2;line-height:1.8;">
Facility <span class="cs-mono">{loan['ref']}</span> · {html.escape(loan['facility'])}<br>
Principal <b>{fmt_money(loan['principal'])}</b> · Outstanding <b>{fmt_money(loan['outstanding'])}</b><br>
Rate <b>{loan['rate']*100:.2f}%</b> · Maturity <span class="cs-mono">{loan['maturity']}</span><br>
Contact: {html.escape(b['contact_name'])} · <span class="cs-mono">{html.escape(mask_email(b['contact_email']) if masked else b['contact_email'])}</span>
{' ' + chip('PII masked for role', 'p-mut') if masked else ''}<br>
Reporting: accounts due <b>{b['reporting_days']}d</b> after month-end · typical filing lag {b['lag_days']}d</div></div>""",
                    unsafe_allow_html=True)
        p = latest_period(sel)
        if p:
            section(f"Latest ratios · {period_long(p)}", "🧮")
            rv = q("SELECT r.ratio_key, r.value, d.label, d.fmt FROM ratios r JOIN ratio_defs d ON d.key=r.ratio_key "
                   "WHERE r.borrower_id=? AND r.period=? ORDER BY d.builtin DESC, d.key", (sel, p))
            covs = {c["ratio_key"]: c for c in rows("SELECT * FROM covenants WHERE borrower_id=? AND active=1", (sel,))}
            items = []
            for _, r in rv.iterrows():
                c = covs.get(r["ratio_key"])
                if c:
                    stt = classify(r["value"], c["operator"], c["threshold"], c["buffer"])
                    lab, cls = {"ok": ("Compliant", "p-ok"), "amber": ("Amber", "p-warn"),
                                "breach": ("BREACH", "p-bad")}.get(stt, ("n/a", "p-mut"))
                    tail = chip(lab, cls) + f' <span class="cs-small">{c["operator"]} {fmt_val(c["threshold"], r["fmt"])}</span>'
                else:
                    tail = chip("monitored", "p-mut")
                items.append(f'<div class="cs-dl"><span>{html.escape(r["label"])}</span>'
                             f'<span><span class="cs-mono"><b>{fmt_val(r["value"], r["fmt"])}</b></span> {tail}</span></div>')
            st.markdown(f'<div class="cs-card" style="padding:6px 10px;">{"".join(items)}</div>', unsafe_allow_html=True)
    with c2:
        section("Covenant register (editable — changes audited & live)", "⚖️")
        covs = rows("SELECT c.*, d.label, d.fmt FROM covenants c JOIN ratio_defs d ON d.key=c.ratio_key "
                    "WHERE c.borrower_id=? ORDER BY c.id", (sel,))
        editable = can("configure_covenant")
        for c in covs:
            head = (f"{c['label']} · {c['operator']} {fmt_val(c['threshold'], c['fmt'])} · "
                    f"{c['frequency']} · cure {c['cure_days']}d {'🟢' if c['active'] else '⚪ paused'}")
            with st.expander(head):
                with st.form(key=f"covform_{c['id']}"):
                    f1, f2, f3 = st.columns(3)
                    thr = f1.number_input("Threshold", value=float(c["threshold"]), step=0.05, format="%.2f", key=f"thr_{c['id']}")
                    buf = f2.number_input("Amber buffer", value=float(c["buffer"]), step=0.05, format="%.2f", key=f"buf_{c['id']}")
                    cure = f3.number_input("Cure days", value=int(c["cure_days"]), step=5, key=f"cure_{c['id']}")
                    f4, f5, f6 = st.columns(3)
                    op = f4.selectbox("Operator", [">=", "<="], index=0 if c["operator"] == ">=" else 1, key=f"op_{c['id']}")
                    freq = f5.selectbox("Test frequency", ["Monthly", "Quarterly"], index=0 if c["frequency"] == "Monthly" else 1, key=f"freq_{c['id']}")
                    act = f6.toggle("Active", value=bool(c["active"]), key=f"act_{c['id']}")
                    save = st.form_submit_button("💾 Save covenant", disabled=not editable,
                                                 help=None if editable else "Requires Credit Analyst or Admin role")
                    if save and guard("configure_covenant"):
                        exe("UPDATE covenants SET threshold=?,buffer=?,cure_days=?,operator=?,frequency=?,active=? WHERE id=?",
                            (thr, buf, cure, op, freq, int(act), c["id"]))
                        audit("covenant_updated", "covenant", c["id"],
                              f"{b['short']} {c['label']}: {op} {thr} (buffer {buf}, cure {cure}d, {freq}, active={act})")
                        log_event(f"Covenant reconfigured — {b['short']} {c['label']} {op} {thr:.2f}", "info", sel)
                        st.toast("Covenant saved — evaluated on next sweep", icon="⚖️")
                        st.rerun()
        with st.expander("➕ Attach a new covenant"):
            with st.form(key=f"newcov_{sel}"):
                rds = ratio_defs()
                n1, n2, n3 = st.columns(3)
                rk = n1.selectbox("Ratio", [r["key"] for r in rds], format_func=lambda k: next(r["label"] for r in rds if r["key"] == k), key=f"nc_rk_{sel}")
                nop = n2.selectbox("Operator", [">=", "<="], key=f"nc_op_{sel}")
                nthr = n3.number_input("Threshold", value=1.20, step=0.05, format="%.2f", key=f"nc_thr_{sel}")
                n4, n5, n6 = st.columns(3)
                nbuf = n4.number_input("Amber buffer", value=0.15, step=0.05, format="%.2f", key=f"nc_buf_{sel}")
                ncure = n5.number_input("Cure days", value=30, step=5, key=f"nc_cure_{sel}")
                nfreq = n6.selectbox("Frequency", ["Monthly", "Quarterly"], key=f"nc_freq_{sel}")
                add = st.form_submit_button("Attach covenant", disabled=not editable,
                                            help=None if editable else "Requires Credit Analyst or Admin role")
                if add and guard("configure_covenant"):
                    exe("INSERT INTO covenants(loan_id,borrower_id,ratio_key,operator,threshold,buffer,frequency,cure_days,active,clause) "
                        "VALUES(?,?,?,?,?,?,?,?,?,?)",
                        (loan["id"], sel, rk, nop, nthr, nbuf, nfreq, ncure, 1, "§Addendum-2026"))
                    audit("covenant_created", "covenant", rk, f"{b['short']}: {rk} {nop} {nthr} (buffer {nbuf})")
                    st.toast("Covenant attached — monitoring armed", icon="✅")
                    st.rerun()
        section("Recent statements", "📥")
        sdf = q("SELECT period, revenue, ebitda_proxy, source, received_at FROM (SELECT period, revenue, "
                "revenue-cogs-opex AS ebitda_proxy, source, received_at FROM statements WHERE borrower_id=? "
                "ORDER BY period DESC LIMIT 8)", (sel,))
        st.markdown(table_html(sdf, [
            {"k": "period", "label": "Period", "kind": "mono"}, {"k": "revenue", "label": "Revenue", "kind": "money"},
            {"k": "ebitda_proxy", "label": "EBITDA", "kind": "money"}, {"k": "source", "label": "Source"},
            {"k": "received_at", "label": "Received", "kind": "mono"}], height=280), unsafe_allow_html=True)

def page_ingest():
    hero()
    section("Financial statement ingestion", "📥")
    tab1, tab2, tab3 = st.tabs(["📤 Upload CSV", "🧪 Synthetic generator", "🕘 Recent ingestions"])
    with tab1:
        st.markdown('<div class="cs-small">Schema: borrower_id, period (YYYY-MM), then the 15 whitelisted line items. '
                    'Every row passes validation before commit; hostile input is rejected and logged.</div>',
                    unsafe_allow_html=True)
        tmpl_p = prev_month(sim_today())
        tmpl_data, _ = gen_statement(1, tmpl_p, sim_today().isoformat())
        tmpl = pd.DataFrame([dict(borrower_id=1, period=tmpl_p,
                                  **{k: tmpl_data[k] for k in STATEMENT_COLS})])
        st.download_button("⬇️ Download CSV template (valid example row)", tmpl.to_csv(index=False).encode(),
                           "statement_template.csv", "text/csv", key="tmpl_dl")
        up = st.file_uploader("Drop a statements CSV", type=["csv"], key="ing_up")
        overwrite = st.checkbox("Overwrite existing borrower-period rows", key="ing_ow")
        if up is not None:
            try:
                raw = pd.read_csv(io.BytesIO(up.getvalue()))
            except Exception as e:
                st.error(f"Could not parse CSV: {e}")
                raw = None
            if raw is not None:
                report, valid = [], []
                existing = {(r["borrower_id"], r["period"]) for r in rows("SELECT borrower_id,period FROM statements")}
                bids = {b["id"] for b in rows("SELECT id FROM borrowers")}
                pm = prev_month(sim_today())
                for i, r in raw.iterrows():
                    d = r.to_dict()
                    errs = []
                    try:
                        d["borrower_id"] = int(d.get("borrower_id"))
                    except (TypeError, ValueError):
                        errs.append("borrower_id not an integer")
                    if d.get("borrower_id") not in bids:
                        errs.append("unknown borrower_id")
                    errs += validate_statement(d)
                    p = str(d.get("period", ""))
                    if re.fullmatch(r"20\d{2}-(0[1-9]|1[0-2])", p) and month_index(p) > month_index(pm):
                        errs.append("period is in the future")
                    if (d.get("borrower_id"), p) in existing and not overwrite:
                        errs.append("duplicate borrower-period (enable overwrite)")
                    report.append(dict(row=i + 1, borrower_id=d.get("borrower_id"), period=p,
                                       status="rejected" if errs else "valid", errors="; ".join(errs) or "—"))
                    if not errs:
                        valid.append(d)
                rep = pd.DataFrame(report)
                st.markdown(table_html(rep, [
                    {"k": "row", "label": "Row", "kind": "num"}, {"k": "borrower_id", "label": "Borrower", "kind": "num"},
                    {"k": "period", "label": "Period", "kind": "mono"},
                    {"k": "status", "label": "Validation", "kind": "pill",
                     "map": {"valid": ("VALID", "p-ok"), "rejected": ("REJECTED", "p-bad")}},
                    {"k": "errors", "label": "Findings"}], height=260), unsafe_allow_html=True)
                if st.button(f"📥 Commit {len(valid)} valid rows & run pipeline", key="ing_commit",
                             disabled=not (valid and can("ingest_data")),
                             help=None if can("ingest_data") else "Requires ingest permission"):
                    if guard("ingest_data"):
                        if not rate_allow("ingest", cap=6, per=60):
                            st.warning("Rate limit: too many ingestion commits this minute. Try again shortly.")
                        else:
                            affected = sorted({int(d["borrower_id"]) for d in valid})
                            for d in valid:
                                rec = {k: float(d[k]) for k in STATEMENT_COLS}
                                rec.update(borrower_id=int(d["borrower_id"]), period=str(d["period"]),
                                           received_at=sim_today().isoformat())
                                ingest_statement(rec, "upload")
                            res = run_pipeline("csv_upload", affected=affected, persist="always")
                            audit("statements_uploaded", "statement", "batch",
                                  f"{len(valid)} rows committed, {len(rep) - len(valid)} rejected. {res['summary']}")
                            st.toast(f"Committed {len(valid)} statements — {res['summary']}", icon="📥")
                            st.rerun()
    with tab2:
        st.markdown('<div class="cs-small">Generate the next missing month for any borrower using the seeded synthetic '
                    'engine (sector seasonality, trends, active stress scenarios). Identical path to a real filing.</div>',
                    unsafe_allow_html=True)
        opts = borrower_options()
        g1, g2 = st.columns([1.4, 1])
        bid = g1.selectbox("Borrower", [b["id"] for b in opts],
                           format_func=lambda i: next(b["name"] for b in opts if b["id"] == i), key="gen_b")
        lp = latest_period(bid)
        pm = prev_month(sim_today())
        missing = [p for p in all_periods_upto(pm) if lp is None or month_index(p) > month_index(lp)]
        if missing:
            gp = g2.selectbox("Missing period", missing, format_func=period_long, key="gen_p")
            if st.button("🧪 Generate, ingest & monitor", key="gen_go", disabled=not can("ingest_data")):
                if guard("ingest_data"):
                    res = run_pipeline("synthetic_generator", plan=[(bid, gp)], persist="always")
                    audit("synthetic_statement_generated", "statement", f"{bid}:{gp}", res["summary"])
                    st.toast(res["summary"], icon="🧪")
                    st.rerun()
        else:
            g2.markdown('<div class="cs-empty">Fully filed — the live simulation will bring the next month.</div>',
                        unsafe_allow_html=True)
        section("Full synthetic test dataset", "📦")
        sdf = q("SELECT * FROM statements ORDER BY borrower_id, period")
        st.markdown(f'<div class="cs-small">{len(sdf)} statement rows currently in the ledger (grows as the simulation runs).</div>',
                    unsafe_allow_html=True)
        st.download_button("⬇️ Download complete test dataset (CSV)", sdf.to_csv(index=False).encode(),
                           "synthetic_sme_statements.csv", "text/csv", key="ds_dl")
    with tab3:
        rdf = q("SELECT s.period, b.short AS borrower, s.revenue, s.revenue-s.cogs-s.opex AS ebitda, s.source, s.received_at "
                "FROM statements s JOIN borrowers b ON b.id=s.borrower_id ORDER BY s.id DESC LIMIT 40")
        st.markdown(table_html(rdf, [
            {"k": "received_at", "label": "Received", "kind": "mono"}, {"k": "borrower", "label": "Borrower"},
            {"k": "period", "label": "Period", "kind": "mono"}, {"k": "revenue", "label": "Revenue", "kind": "money"},
            {"k": "ebitda", "label": "EBITDA", "kind": "money"}, {"k": "source", "label": "Source"}], height=460),
            unsafe_allow_html=True)

def page_ratios():
    hero()
    section("Ratio Lab — configurable, explainable calculations", "🧮")
    st.markdown('<div class="cs-note" style="background:rgba(56,189,248,.06);border-color:rgba(56,189,248,.35);">'
                '🧩 Formulas are composed only from <b>whitelisted statement fields</b> — no free-text eval, no code '
                'execution. Custom ratios flow instantly into covenant configuration, trends and explanations.</div>',
                unsafe_allow_html=True)
    rds = ratio_defs()
    reg = pd.DataFrame([dict(key=r["key"], label=r["label"], formula=f'{expr_str(r["num"])}  ÷  {expr_str(r["den"])}',
                             direction="higher = safer" if r["direction"] == "high" else "lower = safer",
                             origin="built-in" if r["builtin"] else f"custom · {r['created_by']}") for r in rds])
    st.markdown(table_html(reg, [
        {"k": "key", "label": "Key", "kind": "mono"}, {"k": "label", "label": "Ratio"},
        {"k": "formula", "label": "Formula"}, {"k": "direction", "label": "Direction"},
        {"k": "origin", "label": "Origin"}], height=300), unsafe_allow_html=True)
    c1, c2 = st.columns([1.2, 1], gap="medium")
    with c1:
        section("Build a custom ratio", "🛠️")
        with st.form("ratio_builder"):
            label = st.text_input("Ratio name", key="rb_label", placeholder="e.g. Cash Coverage after Capex")
            field_opts = ["—"] + list(FIELDS.keys())
            fmtf = lambda f: FIELDS.get(f, "— none —")
            st.markdown("**Numerator**")
            n1, n2, n3 = st.columns([1.4, .6, 1.4])
            nf1 = n1.selectbox("Field 1", list(FIELDS.keys()), format_func=fmtf, key="rb_nf1")
            ns2 = n2.selectbox("Op", ["+", "-"], key="rb_ns2")
            nf2 = n3.selectbox("Field 2", field_opts, format_func=fmtf, key="rb_nf2")
            n4, n5 = st.columns([.6, 1.4])
            ns3 = n4.selectbox("Op (2)", ["+", "-"], key="rb_ns3")
            nf3 = n5.selectbox("Field 3", field_opts, format_func=fmtf, key="rb_nf3")
            st.markdown("**Denominator**")
            d1, d2, d3 = st.columns([1.4, .6, 1.4])
            df1 = d1.selectbox("Field 1 ", list(FIELDS.keys()), format_func=fmtf, index=list(FIELDS).index("debt_service"), key="rb_df1")
            ds2 = d2.selectbox("Op (3)", ["+", "-"], key="rb_ds2")
            df2 = d3.selectbox("Field 2 ", field_opts, format_func=fmtf, key="rb_df2")
            o1, o2 = st.columns(2)
            direction = o1.selectbox("Safer direction", ["high", "low"],
                                     format_func=lambda d: "Higher is safer" if d == "high" else "Lower is safer", key="rb_dir")
            fmt = o2.selectbox("Display format", ["x", "pct"], format_func=lambda f: "multiple (×)" if f == "x" else "percent (%)", key="rb_fmt")
            create = st.form_submit_button("🧮 Create ratio (live immediately)", disabled=not can("manage_ratios"),
                                           help=None if can("manage_ratios") else "Requires Analyst / Reviewer / Admin")
            if create and guard("manage_ratios"):
                if not label.strip():
                    st.error("Give the ratio a name.")
                else:
                    key = re.sub(r"[^a-z0-9_]", "", label.strip().lower().replace(" ", "_"))[:32]
                    if not key or ratio_def(key):
                        st.error("Name collides with an existing ratio key — choose another.")
                    else:
                        num = [["+", nf1]] + ([[ns2, nf2]] if nf2 != "—" else []) + ([[ns3, nf3]] if nf3 != "—" else [])
                        den = [["+", df1]] + ([[ds2, df2]] if df2 != "—" else [])
                        exe("INSERT INTO ratio_defs(key,label,short,num_json,den_json,fmt,direction,builtin,created_by,descr) "
                            "VALUES(?,?,?,?,?,?,?,?,?,?)",
                            (key, label.strip(), label.strip()[:12], json.dumps(num), json.dumps(den), fmt, direction,
                             0, ACTORS[st.session_state["role"]], "Custom ratio built in Ratio Lab"))
                        for b in rows("SELECT id FROM borrowers"):
                            p = latest_period(b["id"])
                            if p:
                                compute_period_ratios(b["id"], p, "ratio_lab")
                        audit("custom_ratio_created", "ratio_def", key, f"{label}: {expr_str(num)} ÷ {expr_str(den)}")
                        log_event(f"Custom ratio '{label}' registered and back-computed for all borrowers", "info")
                        st.toast(f"Ratio '{label}' is live", icon="🧮")
                        st.rerun()
        customs = [r for r in rds if not r["builtin"]]
        if customs:
            d1, d2 = st.columns([1.6, 1])
            delk = d1.selectbox("Delete custom ratio", [r["key"] for r in customs],
                                format_func=lambda k: next(r["label"] for r in customs if r["key"] == k), key="rb_del")
            if d2.button("🗑️ Delete", key="rb_delgo", disabled=not can("manage_ratios")):
                if guard("manage_ratios"):
                    if rows("SELECT id FROM covenants WHERE ratio_key=?", (delk,)):
                        st.error("Ratio is referenced by a covenant — detach it first.")
                    else:
                        exe("DELETE FROM ratio_defs WHERE key=? AND builtin=0", (delk,))
                        exe("DELETE FROM ratios WHERE ratio_key=?", (delk,))
                        audit("custom_ratio_deleted", "ratio_def", delk, "Removed from registry")
                        st.rerun()
    with c2:
        section("Live cross-portfolio test", "⚡")
        testk = st.selectbox("Ratio to compute", [r["key"] for r in rds],
                             format_func=lambda k: next(r["label"] for r in rds if r["key"] == k), key="rb_test")
        out = []
        for b in rows("SELECT * FROM borrowers ORDER BY id"):
            p = latest_period(b["id"])
            rv = rows("SELECT value FROM ratios WHERE borrower_id=? AND period=? AND ratio_key=?", (b["id"], p, testk))
            out.append(dict(borrower=b["short"], period=p, value=rv[0]["value"] if rv else None))
        tdf = pd.DataFrame(out)
        rd = ratio_def(testk)
        tdf["display"] = tdf["value"].map(lambda v: fmt_val(v, rd["fmt"]))
        st.markdown(table_html(tdf, [{"k": "borrower", "label": "Borrower"},
                                     {"k": "period", "label": "Period", "kind": "mono"},
                                     {"k": "display", "label": rd["label"], "kind": "mono"}], height=250),
                    unsafe_allow_html=True)
        plotdf = tdf.dropna(subset=["value"])
        if len(plotdf):
            fig = px.bar(plotdf, x="value", y="borrower", orientation="h", color="borrower",
                         color_discrete_sequence=PALETTE)
            base_fig(fig, h=280)
            fig.update_layout(yaxis_title="", xaxis_title=rd["label"])
            show_fig(fig, "rb_bar")

def page_deadlines():
    hero()
    section("Reporting deadline monitor", "⏰")
    today = sim_today()
    dl = deadlines_frame(today)
    counts = dl["status"].value_counts().to_dict()
    kpi_row([
        ("Overdue", counts.get("overdue", 0), "escalated to review queue", RED),
        ("Due ≤ 7 days", counts.get("due_soon", 0), "pre-deadline reminders", AMBER),
        ("Received late", counts.get("late", 0), "quality-of-reporting flag", ORANGE),
        ("On time", counts.get("on_time", 0), "recent filings", MINT),
        ("Upcoming", counts.get("upcoming", 0), "scheduled obligations", BLUE),
    ])
    st.write("")
    f1, f2, f3 = st.columns([1, 1, 1.4])
    kindf = f1.selectbox("Obligation", ["All"] + list(KIND_LABEL.values()), key="dl_kind")
    statf = f2.selectbox("Status", ["All", "overdue", "due_soon", "upcoming", "late", "on_time"],
                         format_func=lambda s: s.replace("_", " ").title(), key="dl_stat")
    show_recv = f3.toggle("Include received history", value=False, key="dl_recv")
    view = dl.copy()
    if kindf != "All":
        view = view[view["kind"] == [k for k, v in KIND_LABEL.items() if v == kindf][0]]
    if statf != "All":
        view = view[view["status"] == statf]
    if not show_recv:
        view = view[~view["status"].isin(["on_time", "late"])]
    view = view.copy()
    view["obligation"] = view["kind"].map(KIND_LABEL)
    if len(view):
        view["timing"] = view.apply(lambda r: (f"{-r['days']}d overdue" if r["days"] < 0 and not r["received"]
                                               else (f"in {r['days']}d" if not r["received"] else "received")), axis=1)
    else:
        view["timing"] = []
    st.markdown(table_html(view, [
        {"k": "borrower", "label": "Borrower"}, {"k": "obligation", "label": "Obligation"},
        {"k": "period", "label": "Period", "kind": "mono"}, {"k": "due", "label": "Due", "kind": "mono"},
        {"k": "received", "label": "Received", "kind": "mono"}, {"k": "timing", "label": "Timing", "kind": "mono"},
        {"k": "status", "label": "Status", "kind": "pill", "map": DL_STATUS_PILL}], height=420),
        unsafe_allow_html=True)
    section("Timeline — obligations vs simulated today", "🗓️")
    tl = dl[~dl["status"].isin(["on_time"])].copy()
    if len(tl):
        tl["due_d"] = pd.to_datetime(tl["due"])
        tl["obligation"] = tl["kind"].map(KIND_LABEL)
        cmap = {"overdue": RED, "due_soon": AMBER, "upcoming": BLUE, "late": ORANGE}
        fig = go.Figure()
        for stt, grp in tl.groupby("status"):
            fig.add_trace(go.Scatter(x=grp["due_d"], y=grp["borrower"], mode="markers", name=stt.replace("_", " "),
                                     marker=dict(size=11, color=cmap.get(stt, GRAYC), symbol="diamond"),
                                     customdata=grp["obligation"],
                                     hovertemplate="%{y} · %{customdata}<br>due %{x|%d %b %Y}<extra></extra>"))
        fig.add_shape(type="line", x0=today, x1=today, y0=0, y1=1, xref="x", yref="paper",
                      line=dict(color=MINT, dash="dot", width=1.5))
        fig.add_annotation(x=today, y=1.04, yref="paper", text="today", showarrow=False,
                           font=dict(color=MINT, size=11))
        base_fig(fig, h=340, legend=True)
        fig.update_layout(yaxis_title="", xaxis_title="")
        show_fig(fig, "dl_timeline")

def page_alerts():
    hero()
    section("Alerts & human review queue", "🚨")
    st.markdown('<div class="cs-note">🧑‍⚖️ Alerts are <b>advisory flags</b>. Resolving, dismissing or escalating is a '
                'human credit decision — the assistant never takes it. Rationales are mandatory for closure and permanently audited.</div>',
                unsafe_allow_html=True)
    f1, f2, f3 = st.columns([1, 1, 1.3])
    statf = f1.selectbox("Status", ["Active queue", "All", "open", "acknowledged", "escalated", "resolved", "dismissed"], key="al_stat")
    sevf = f2.selectbox("Severity", ["All", "high", "medium", "low"], key="al_sev")
    opts = borrower_options()
    bf = f3.selectbox("Borrower", ["All"] + [b["short"] for b in opts], key="al_b")
    sql = "SELECT a.*, b.short FROM alerts a JOIN borrowers b ON b.id=a.borrower_id WHERE 1=1"
    params = []
    if statf == "Active queue":
        sql += " AND a.status IN ('open','acknowledged','escalated')"
    elif statf != "All":
        sql += " AND a.status=?"; params.append(statf)
    if sevf != "All":
        sql += " AND a.severity=?"; params.append(sevf)
    if bf != "All":
        sql += " AND b.short=?"; params.append(bf)
    sql += " ORDER BY CASE a.severity WHEN 'high' THEN 0 WHEN 'medium' THEN 1 ELSE 2 END, a.id DESC LIMIT 20"
    alerts = rows(sql, tuple(params))
    if not alerts:
        st.markdown('<div class="cs-empty">Queue clear 🎉 — the simulation will raise new flags as months roll and deadlines pass.</div>',
                    unsafe_allow_html=True)
    role = st.session_state.get("role")
    for a in alerts:
        sevcls = {"high": "", "medium": "medium", "low": "low"}[a["severity"]]
        slab, scls = SEV_PILL[a["severity"]]
        alab, acls = ALERT_STATUS_PILL[a["status"]]
        val_txt = ""
        if a["value"] is not None:
            val_txt = (f' · value <span class="cs-mono"><b>{a["value"]:.2f}</b></span> vs threshold '
                       f'<span class="cs-mono">{a["operator"]} {a["threshold"]:.2f}</span>')
        draft = rows("SELECT id,status FROM drafts WHERE alert_id=?", (a["id"],))
        dtxt = f' · draft #{draft[0]["id"]} ({draft[0]["status"].replace("_", " ")})' if draft else ""
        decision = ""
        if a["decision_by"]:
            decision = (f'<div class="cs-small" style="margin-top:6px;">🧑‍⚖️ {html.escape(a["decision_by"])} · '
                        f'{html.escape(a["decision_at"] or "")} — “{html.escape(a["decision_note"] or "")}”</div>')
        st.markdown(f"""<div class="cs-alert {sevcls}">
<h5>{html.escape(a['short'])} — {html.escape(a['title'])}</h5>
<div class="meta">{chip(slab, scls)} {chip(alab, acls)} {chip(a['kind'], 'p-mut')}
 · period <span class="cs-mono">{html.escape(a['period'])}</span>{val_txt}{dtxt}</div>
<div class="det">{html.escape(a['detail'])}</div>{decision}</div>""", unsafe_allow_html=True)
        if a["status"] in ("open", "acknowledged", "escalated"):
            note = st.text_input("Decision rationale (required to resolve / dismiss)", key=f"alnote_{a['id']}",
                                 placeholder="e.g. Cure plan received; verified against management accounts…")
            b1, b2, b3, b4 = st.columns(4)
            if b1.button("👁 Acknowledge", key=f"al_ack_{a['id']}", disabled=not can("acknowledge_alert"),
                         help=None if can("acknowledge_alert") else "Requires Analyst+"):
                if guard("acknowledge_alert"):
                    exe("UPDATE alerts SET status='acknowledged' WHERE id=?", (a["id"],))
                    audit("alert_acknowledged", "alert", a["id"], a["title"])
                    st.rerun()
            if b2.button("⬆️ Escalate", key=f"al_esc_{a['id']}", disabled=not can("escalate_alert"),
                         help=None if can("escalate_alert") else "Requires Analyst+"):
                if guard("escalate_alert"):
                    exe("UPDATE alerts SET status='escalated' WHERE id=?", (a["id"],))
                    audit("alert_escalated", "alert", a["id"], f"Escalated to credit committee: {a['title']}")
                    log_event(f"Alert escalated to credit committee — {a['short']}: {a['title']}", "medium", a["borrower_id"])
                    st.rerun()
            if b3.button("✅ Resolve (human)", key=f"al_res_{a['id']}", disabled=not can("resolve_alert"),
                         help=None if can("resolve_alert") else "Requires Credit Reviewer / Admin"):
                if guard("resolve_alert"):
                    if len(note.strip()) < 8:
                        st.error("A rationale of at least 8 characters is required to resolve.")
                    else:
                        exe("UPDATE alerts SET status='resolved',decision_by=?,decision_at=?,decision_note=? WHERE id=?",
                            (ACTORS[role], now_iso(), note.strip(), a["id"]))
                        audit("alert_resolved", "alert", a["id"], note.strip())
                        log_event(f"Alert resolved by {ACTORS[role]} — {a['short']}", "info", a["borrower_id"])
                        st.toast("Resolved with rationale — audited", icon="✅")
                        st.rerun()
            if b4.button("🚫 Dismiss (human)", key=f"al_dis_{a['id']}", disabled=not can("dismiss_alert"),
                         help=None if can("dismiss_alert") else "Requires Credit Reviewer / Admin"):
                if guard("dismiss_alert"):
                    if len(note.strip()) < 8:
                        st.error("A rationale of at least 8 characters is required to dismiss.")
                    else:
                        exe("UPDATE alerts SET status='dismissed',decision_by=?,decision_at=?,decision_note=? WHERE id=?",
                            (ACTORS[role], now_iso(), note.strip(), a["id"]))
                        audit("alert_dismissed", "alert", a["id"], note.strip())
                        st.rerun()
        st.write("")

def page_trends():
    hero()
    section("Historical trends & calculation explainability", "📈")
    opts = borrower_options()
    rds = ratio_defs()
    c1, c2, c3 = st.columns([1.4, 1.4, .8])
    bid = c1.selectbox("Borrower", [b["id"] for b in opts],
                       format_func=lambda i: next(b["name"] for b in opts if b["id"] == i), key="tr_b")
    rk = c2.selectbox("Ratio", [r["key"] for r in rds],
                      format_func=lambda k: next(r["label"] for r in rds if r["key"] == k), key="tr_r")
    win = c3.selectbox("Window", ["12M", "24M", "All"], index=2, key="tr_w")
    b = rows("SELECT * FROM borrowers WHERE id=?", (bid,))[0]
    rd = ratio_def(rk)
    df = q("SELECT period, value, numerator, denominator, inputs_json FROM ratios "
           "WHERE borrower_id=? AND ratio_key=? ORDER BY period", (bid, rk))
    if win != "All":
        df = df.tail(12 if win == "12M" else 24)
    cov = rows("SELECT * FROM covenants WHERE borrower_id=? AND ratio_key=? AND active=1", (bid, rk))
    cov = cov[0] if cov else None
    if len(df) == 0:
        st.markdown('<div class="cs-empty">No history yet for this ratio.</div>', unsafe_allow_html=True)
        return
    fig = go.Figure()
    if cov:
        thr, buf = cov["threshold"], cov["buffer"]
        y0, y1 = (thr, thr + buf) if cov["operator"] == ">=" else (thr - buf, thr)
        fig.add_hrect(y0=y0, y1=y1, fillcolor=AMBER, opacity=.10, line_width=0)
        fig.add_hline(y=thr, line_dash="dash", line_color=RED,
                      annotation_text=f"covenant {cov['operator']} {fmt_val(thr, rd['fmt'])}",
                      annotation_font_color=RED)
    fig.add_trace(go.Scatter(x=df["period"], y=df["value"], mode="lines+markers", name=rd["label"],
                             line=dict(color=BLUE, width=2.6), marker=dict(size=5),
                             hovertemplate="%{x}<br><b>%{y:.2f}</b><extra></extra>"))
    if cov:
        bmask = df["value"].map(lambda v: classify(v, cov["operator"], cov["threshold"], cov["buffer"]) == "breach")
        bpts = df[bmask]
        if len(bpts):
            fig.add_trace(go.Scatter(x=bpts["period"], y=bpts["value"], mode="markers", name="Breach",
                                     marker=dict(color=RED, size=11, symbol="diamond",
                                                 line=dict(color="#fff", width=1)),
                                     hovertemplate="BREACH %{x}<br>%{y:.2f}<extra></extra>"))
    base_fig(fig, h=360, legend=True)
    fig.update_layout(title=dict(text=f"{b['name']} · {rd['label']}", font=dict(size=14)))
    show_fig(fig, "tr_main")
    st.download_button(f"⬇️ Download {rd['label']} history (CSV)", df.to_csv(index=False).encode(),
                       f"{b['short']}_{rk}_history.csv", "text/csv", key="tr_dl")
    section("Explain this calculation — full input lineage", "🔍")
    p = st.selectbox("Period", df["period"].tolist()[::-1], format_func=period_long, key="tr_p")
    r = df[df["period"] == p].iloc[0]
    inputs = json.loads(r["inputs_json"])
    stmt = rows("SELECT * FROM statements WHERE id=?", (inputs["statement_id"],))[0]
    e1, e2 = st.columns([1.15, 1.35], gap="medium")
    with e1:
        st.markdown(f"""<div class="cs-card"><h4>Formula</h4>
<div class="cs-frac"><div class="n">{html.escape(expr_str(rd['num']))} = {fmt_money(r['numerator'])}</div>
<div class="bar"></div><div class="d">{html.escape(expr_str(rd['den']))} = {fmt_money(r['denominator'])}</div></div>
<div style="font-size:1.3rem;" class="cs-mono"><b>= {fmt_val(r['value'], rd['fmt'])}</b></div>
<div class="cs-small" style="margin-top:6px;">{html.escape(rd.get('descr') or '')}</div></div>""",
                    unsafe_allow_html=True)
        toks = rd["num"] + rd["den"]
        idf = pd.DataFrame([dict(component=FIELDS[f], sign=op, value=inputs["values"][f]) for op, f in toks])
        idf["value_fmt"] = idf["value"].map(fmt_money)
        st.markdown(table_html(idf, [{"k": "sign", "label": "±", "kind": "mono"},
                                     {"k": "component", "label": "Input component"},
                                     {"k": "value_fmt", "label": "Value (EUR)", "kind": "mono"}], height=240),
                    unsafe_allow_html=True)
        lineage = hashlib.sha256(json.dumps(inputs, sort_keys=True).encode()).hexdigest()[:16]
        st.markdown(f"""<div class="cs-card"><h4>Input lineage</h4>
<div class="cs-small" style="line-height:1.9;">
Source statement <span class="cs-mono">#{inputs['statement_id']}</span> · <b>{html.escape(inputs['source'])}</b><br>
Received <span class="cs-mono">{inputs['received_at']}</span> · period <span class="cs-mono">{p}</span><br>
{'TTM window: <span class="cs-mono">' + inputs['ttm_window'][0] + ' → ' + inputs['ttm_window'][-1] + f"</span> ({len(inputs['ttm_window'])} months)" if inputs['ttm_window'] else 'Monthly figures — no TTM window'}<br>
Inputs fingerprint <span class="cs-mono">{lineage}</span> {chip('tamper-evident', 'p-vio')}</div></div>""",
                    unsafe_allow_html=True)
    with e2:
        if cov:
            stt = classify(r["value"], cov["operator"], cov["threshold"], cov["buffer"])
            vlab, vcls = {"ok": ("COMPLIANT", "p-ok"), "amber": ("AMBER — early warning", "p-warn"),
                          "breach": ("BREACH — human review", "p-bad")}.get(stt, ("n/a", "p-mut"))
            if pd.notna(r["value"]) and np.isfinite(r["value"]):
                gap_txt = f"{r['value'] - cov['threshold']:+.2f}"
            else:
                gap_txt = "n/a"
            verdict = (f"The covenant requires <b>{cov['operator']} {fmt_val(cov['threshold'], rd['fmt'])}</b> "
                       f"({cov['clause']}, amber buffer {cov['buffer']:.2f}, cure {cov['cure_days']} days). "
                       f"The result sits <b>{gap_txt}</b> from the threshold → {chip(vlab, vcls)}.")
        else:
            verdict = "No covenant is attached to this ratio for the borrower — it is <b>monitored for trend intelligence only</b>."
        num_desc = " + ".join(f"{FIELDS[f]} ({fmt_money(inputs['values'][f])})" for _, f in rd["num"])
        den_desc = " + ".join(f"{FIELDS[f]} ({fmt_money(inputs['values'][f])})" for _, f in rd["den"])
        st.markdown(f"""<div class="cs-card"><h4>🧠 Engine explanation (offline, deterministic)</h4>
<div style="font-size:.87rem;color:#C9D4F2;line-height:1.7;">
For <b>{period_long(p)}</b>, {rd['label']} is computed as <b>{fmt_money(r['numerator'])}</b> ({html.escape(num_desc)})
divided by <b>{fmt_money(r['denominator'])}</b> ({html.escape(den_desc)}), giving <b>{fmt_val(r['value'], rd['fmt'])}</b>.
{verdict}<br><br>
Every input traces to statement #{inputs['statement_id']} ({html.escape(inputs['source'])}, received {inputs['received_at']}).
In production this narrative slot is served by an open-weight LLM (e.g. Mistral via Ollama) grounded on the same
lineage JSON; this MVP uses a deterministic template engine so it runs fully offline with no keys.
<b>No lending or default determination is made — interpretation and action remain with the credit team.</b></div></div>""",
                    unsafe_allow_html=True)
        if any(f == "ebitda" for _, f in rd["num"]):
            wf = go.Figure(go.Waterfall(
                x=["Revenue", "COGS", "Opex", "EBITDA"],
                y=[stmt["revenue"], -stmt["cogs"], -stmt["opex"], 0],
                measure=["relative", "relative", "relative", "total"],
                increasing=dict(marker=dict(color=MINT)), decreasing=dict(marker=dict(color=RED)),
                totals=dict(marker=dict(color=INDIGO)), connector=dict(line=dict(color="#33477A"))))
            base_fig(wf, h=300)
            wf.update_layout(title=dict(text="EBITDA build-up from raw inputs", font=dict(size=13)))
            show_fig(wf, "tr_wf")
        else:
            bf = go.Figure(go.Bar(x=[abs(r["numerator"] or 0), abs(r["denominator"] or 0)],
                                  y=["Numerator", "Denominator"], orientation="h",
                                  marker=dict(color=[BLUE, VIOLET])))
            base_fig(bf, h=220)
            show_fig(bf, "tr_bar")

def page_comms():
    hero()
    section("Borrower communications — draft → review → approve → send", "✉️")
    st.markdown(f'<div class="cs-note">🔏 {DRAFT_FOOTER}</div>', unsafe_allow_html=True)
    counts = {r["status"]: r["n"] for r in rows("SELECT status, COUNT(*) n FROM drafts GROUP BY status")}
    tabs = st.tabs([f"🕐 Pending ({counts.get('pending_review', 0)})", f"✅ Approved ({counts.get('approved', 0)})",
                    f"📮 Sent ({counts.get('sent', 0)})", f"🚫 Rejected ({counts.get('rejected', 0)})", "📤 Outbox"])
    role = st.session_state.get("role")

    def draft_editor(status, keypfx):
        ds = rows("SELECT d.*, b.short, b.contact_email, b.name FROM drafts d JOIN borrowers b ON b.id=d.borrower_id "
                  "WHERE d.status=? ORDER BY d.id DESC", (status,))
        if not ds:
            st.markdown('<div class="cs-empty">Nothing in this lane. Breach and overdue alerts automatically queue drafts here.</div>',
                        unsafe_allow_html=True)
            return
        did = st.selectbox("Draft", [d["id"] for d in ds],
                           format_func=lambda i: next(f"#{d['id']} · {d['short']} · {d['subject'][:64]}" for d in ds if d["id"] == i),
                           key=f"{keypfx}_sel")
        d = next(x for x in ds if x["id"] == did)
        masked = role in ("Auditor (read-only)", "Credit Analyst")
        to = mask_email(d["contact_email"]) if masked else d["contact_email"]
        editable = status in ("pending_review", "approved") and can("edit_draft")
        c1, c2 = st.columns([1.5, 1], gap="medium")
        with c1:
            subj = st.text_input("Subject", value=d["subject"], key=f"{keypfx}_subj_{did}", disabled=not editable)
            body = st.text_area("Body", value=d["body"], height=320, key=f"{keypfx}_body_{did}", disabled=not editable)
            st.markdown(f'<div class="cs-email"><div class="hd"><b>To:</b> {html.escape(to)} · '
                        f'<b>Re:</b> {html.escape(subj)}</div><div class="bd">{html.escape(body)}</div>'
                        f'<div class="ft">{DRAFT_FOOTER}</div></div>', unsafe_allow_html=True)
        with c2:
            st.markdown(f"""<div class="cs-card"><h4>Workflow state</h4>
{chip(*DRAFT_STATUS_PILL[d['status']])} <span class="cs-small">draft #{d['id']} · alert #{d['alert_id']} · {html.escape(d['name'])}</span>
<div class="cs-small" style="margin-top:8px;line-height:1.8;">
Analysts draft & edit · Reviewers approve, reject & send.<br>
Every step is written to the hash-chained audit log.</div></div>""", unsafe_allow_html=True)
            if editable:
                t1, t2 = st.columns([1.2, 1])
                tone = t1.selectbox("Tone", ["Neutral", "Supportive", "Firm"],
                                    index=["Neutral", "Supportive", "Firm"].index(d["tone"]), key=f"{keypfx}_tone_{did}")
                if t2.button("🪄 Regenerate", key=f"{keypfx}_regen_{did}"):
                    if guard("edit_draft"):
                        regenerate_draft(did, tone)
                        body_key = f"{keypfx}_body_{did}"
                        if body_key in st.session_state:
                            del st.session_state[body_key]  # force re-init from updated DB body
                        st.toast(f"Draft regenerated in {tone.lower()} tone", icon="🪄")
                        st.rerun()
                if st.button("💾 Save edits", key=f"{keypfx}_save_{did}"):
                    if guard("edit_draft"):
                        exe("UPDATE drafts SET subject=?, body=? WHERE id=?", (subj, body, did))
                        audit("draft_edited", "draft", did, "Human edits saved before review")
                        st.toast("Edits saved", icon="💾")
                        st.rerun()
            note = st.text_input("Review note (required to reject)", key=f"{keypfx}_note_{did}",
                                 placeholder="e.g. Figures verified against audited FY25; wording softened…")
            if status == "pending_review":
                a1, a2 = st.columns(2)
                if a1.button("✅ Approve (human)", key=f"{keypfx}_appr_{did}", disabled=not can("approve_draft"),
                             help=None if can("approve_draft") else "Requires Credit Reviewer / Admin"):
                    if guard("approve_draft"):
                        exe("UPDATE drafts SET subject=?, body=?, status='approved', reviewed_by=?, reviewed_at=?, review_note=? WHERE id=?",
                            (subj, body, ACTORS[role], now_iso(), note.strip() or "Approved after review", did))
                        audit("draft_approved", "draft", did, note.strip() or "Approved after review")
                        log_event(f"Draft #{did} approved by {ACTORS[role]} — cleared for sending", "info", d["borrower_id"])
                        st.toast("Approved — now sendable", icon="✅")
                        st.rerun()
                if a2.button("🚫 Reject", key=f"{keypfx}_rej_{did}", disabled=not can("reject_draft"),
                             help=None if can("reject_draft") else "Requires Credit Reviewer / Admin"):
                    if guard("reject_draft"):
                        if len(note.strip()) < 8:
                            st.error("Rejection requires a rationale (≥ 8 characters).")
                        else:
                            exe("UPDATE drafts SET status='rejected', reviewed_by=?, reviewed_at=?, review_note=? WHERE id=?",
                                (ACTORS[role], now_iso(), note.strip(), did))
                            audit("draft_rejected", "draft", did, note.strip())
                            st.rerun()
            elif status == "approved":
                if st.button("📮 Send to borrower (simulated outbox)", key=f"{keypfx}_send_{did}",
                             disabled=not can("send_communication"),
                             help=None if can("send_communication") else "Requires Credit Reviewer / Admin"):
                    if guard("send_communication"):
                        if not rate_allow("send", cap=6, per=60):
                            st.warning("Rate limit on outbound sends — wait a moment.")
                        else:
                            final_body = body + "\n\n" + DRAFT_FOOTER.replace("⚖️ ", "")
                            exe("INSERT INTO outbox(sent_at,draft_id,borrower_id,to_email,subject,body,sent_by) "
                                "VALUES(?,?,?,?,?,?,?)",
                                (now_iso(), did, d["borrower_id"], d["contact_email"], subj, final_body, ACTORS[role]))
                            exe("UPDATE drafts SET status='sent' WHERE id=?", (did,))
                            audit("communication_sent", "draft", did,
                                  f"Sent to {mask_email(d['contact_email'])} by {ACTORS[role]} (simulated SMTP)")
                            log_event(f"Communication sent to {d['short']} — {subj[:60]}", "info", d["borrower_id"])
                            st.toast("Sent to simulated outbox ✉️", icon="📮")
                            st.rerun()
            if d["reviewed_by"]:
                st.markdown(f'<div class="cs-small">🧑‍⚖️ Reviewed by <b>{html.escape(d["reviewed_by"])}</b> · '
                            f'{html.escape(d["reviewed_at"] or "")}<br>“{html.escape(d["review_note"] or "")}”</div>',
                            unsafe_allow_html=True)

    with tabs[0]: draft_editor("pending_review", "cp")
    with tabs[1]: draft_editor("approved", "ca")
    with tabs[2]: draft_editor("sent", "cs")
    with tabs[3]: draft_editor("rejected", "cr")
    with tabs[4]:
        ob = q("SELECT o.id, o.sent_at, b.short AS borrower, o.to_email, o.subject, o.sent_by "
               "FROM outbox o JOIN borrowers b ON b.id=o.borrower_id ORDER BY o.id DESC")
        masked = st.session_state.get("role") in ("Auditor (read-only)", "Credit Analyst")
        if masked and len(ob):
            ob["to_email"] = ob["to_email"].map(mask_email)
        st.markdown(table_html(ob, [
            {"k": "id", "label": "#", "kind": "num"}, {"k": "sent_at", "label": "Sent (UTC)", "kind": "mono"},
            {"k": "borrower", "label": "Borrower"}, {"k": "to_email", "label": "To", "kind": "mono"},
            {"k": "subject", "label": "Subject"}, {"k": "sent_by", "label": "Approved & sent by"}], height=380,
            empty="Outbox empty — approve and send a draft to see it here."), unsafe_allow_html=True)
        st.markdown('<div class="cs-small">Simulated SMTP sink — no real emails leave this machine.</div>',
                    unsafe_allow_html=True)

def page_security():
    hero()
    section("Security testing, access control & tamper-evident audit", "🛡️")
    tab1, tab2, tab3 = st.tabs(["🧪 Security test suite", "📜 Audit log (hash-chained)", "🔑 Access control"])
    with tab1:
        st.markdown('<div class="cs-small">Ten live checks executed against the running system — real queries, real '
                    'rendering, real RBAC guards. Nothing is mocked.</div>', unsafe_allow_html=True)
        if st.button("▶️ Run security suite now", key="sec_run", disabled=not can("run_security"),
                     help=None if can("run_security") else "Read-only Auditor role cannot execute tests"):
            if guard("run_security"):
                with st.spinner("Executing 10 security checks against the live system…"):
                    st.session_state["sec_results"] = run_security_suite()
        res = st.session_state.get("sec_results")
        if res:
            df = pd.DataFrame(res)
            passed = int(df["passed"].sum())
            if passed == len(df):
                st.success(f"🛡️ {passed}/{len(df)} security checks passed — parameterized SQL, escaped rendering, RBAC, "
                           f"sandboxed formulas, PII masking, tamper-evident audit, rate limiting, zero secrets.")
            else:
                st.error(f"{passed}/{len(df)} passed — investigate the failing checks below.")
            df["status"] = df["passed"].map({True: "PASS", False: "FAIL"})
            st.markdown(table_html(df, [
                {"k": "status", "label": "Result", "kind": "pill", "map": {"PASS": ("PASS", "p-ok"), "FAIL": ("FAIL", "p-bad")}},
                {"k": "test", "label": "Check"}, {"k": "description", "label": "What it proves"},
                {"k": "ms", "label": "ms", "kind": "num"}], height=340), unsafe_allow_html=True)
            for r in res:
                with st.expander(f"{'✅' if r['passed'] else '❌'} {r['test']} — evidence"):
                    st.markdown(f'<div class="cs-small">{html.escape(r["evidence"])}</div>', unsafe_allow_html=True)
        else:
            st.markdown('<div class="cs-empty">Run the suite to generate live evidence. Results are audited.</div>',
                        unsafe_allow_html=True)
        section("Threat model notes", "🗺️")
        st.markdown("""<div class="cs-card cs-small" style="line-height:1.9;">
• <b>Injection:</b> every query parameterized; sqlite driver rejects stacked statements.<br>
• <b>XSS:</b> all table/feed/email rendering passes through <span class="cs-mono">html.escape</span>.<br>
• <b>Formula abuse:</b> ratio expressions are token lists over a whitelisted field schema — no eval/exec.<br>
• <b>Privilege abuse:</b> segregation of duties (Analyst drafts, Reviewer approves); denials audited.<br>
• <b>Log tampering:</b> SHA-256 hash chain; any mutation breaks verification at the exact entry.<br>
• <b>Data exposure:</b> synthetic PII only; contact masking for read-only roles; zero outbound calls; no keys.<br>
• <b>Production path:</b> PostgreSQL row-level security + FastAPI OAuth2 scopes replace the session role switch.</div>""",
                    unsafe_allow_html=True)
    with tab2:
        f1, f2, f3 = st.columns([1, 1.4, .8])
        actors = ["All"] + sorted({r["actor"] for r in rows("SELECT DISTINCT actor FROM audit")})
        af = f1.selectbox("Actor", actors, key="au_actor")
        sf = f2.text_input("Search action / detail", key="au_search", placeholder="e.g. approved, covenant, DENIED…")
        lim = f3.selectbox("Rows", [50, 150, 500], key="au_lim")
        sql = "SELECT id, ts, actor, role, action, entity, entity_id, detail, hash FROM audit WHERE 1=1"
        params = []
        if af != "All":
            sql += " AND actor=?"; params.append(af)
        if sf.strip():
            sql += " AND (action LIKE ? OR detail LIKE ?)"; params += [f"%{sf}%"] * 2
        sql += f" ORDER BY id DESC LIMIT {int(lim)}"
        adf = q(sql, tuple(params))
        if len(adf):
            adf["hash"] = adf["hash"].str[:12] + "…"
        st.markdown(table_html(adf, [
            {"k": "id", "label": "#", "kind": "num"}, {"k": "ts", "label": "UTC", "kind": "mono"},
            {"k": "actor", "label": "Actor"}, {"k": "role", "label": "Role"},
            {"k": "action", "label": "Action", "kind": "mono"}, {"k": "detail", "label": "Detail"},
            {"k": "hash", "label": "Chain hash", "kind": "mono"}], height=420), unsafe_allow_html=True)
        v1, v2, v3 = st.columns(3)
        if v1.button("🔗 Verify hash chain", key="au_verify"):
            ok, n, bad = verify_chain()
            if ok:
                st.success(f"Chain intact — {n} entries verified end-to-end (SHA-256).")
                audit("audit_chain_verified", "audit", "chain", f"{n} entries OK")
            else:
                st.error(f"Chain broken at entry #{bad} — investigate immediately.")
        if v2.button("🧬 Tamper-detection demo (on a copy)", key="au_tamper"):
            rs = [dict(r) for r in rows("SELECT * FROM audit ORDER BY id")]
            if len(rs) >= 3:
                mid = len(rs) // 2
                rs[mid]["detail"] += " [TAMPERED COPY]"
                prev, detected = "GENESIS", None
                for r in rs:
                    h = _chain_hash(prev, r["ts"], r["actor"], r["role"], r["action"], r["entity"], r["entity_id"], r["detail"])
                    if h != r["hash"] or r["prev_hash"] != prev:
                        detected = r["id"]; break
                    prev = r["hash"]
                st.warning(f"Simulated edit to entry #{rs[mid]['id']} on an in-memory copy → verifier flags entry "
                           f"#{detected}. The live log was not modified.")
                audit("tamper_demo_executed", "audit", rs[mid]["id"], f"Detection at #{detected} (copy only)")
        exp = q("SELECT * FROM audit ORDER BY id")
        v3.download_button("⬇️ Export full audit (CSV)", exp.to_csv(index=False).encode(),
                           "audit_log.csv", "text/csv", key="au_dl")
    with tab3:
        st.markdown('<div class="cs-small">Segregation of duties: the people who configure and draft are not the people '
                    'who approve and send. Switch roles in the sidebar to feel the gates.</div>', unsafe_allow_html=True)
        mat = pd.DataFrame([dict(action=a, **{r: ("✓" if a in acts else "—") for r, acts in ROLE_ACTIONS.items()})
                            for a in ALL_ACTIONS])
        pillmap = {"✓": ("ALLOW", "p-ok"), "—": ("deny", "p-mut")}
        cols = [{"k": "action", "label": "Action", "kind": "mono"}] + [
            {"k": r, "label": r, "kind": "pill", "map": pillmap} for r in ROLE_ACTIONS]
        st.markdown(table_html(mat, cols, height=420), unsafe_allow_html=True)
        section("PII masking preview", "🎭")
        preview_auditor = st.toggle("Preview contacts as Auditor (read-only)", value=False, key="ac_mask")
        cdf = q("SELECT short, contact_name, contact_email FROM borrowers ORDER BY id")
        if preview_auditor or st.session_state.get("role") == "Auditor (read-only)":
            cdf["contact_email"] = cdf["contact_email"].map(mask_email)
            cdf["contact_name"] = cdf["contact_name"].map(lambda n: n.split()[0][0] + ". " + n.split()[-1])
        st.markdown(table_html(cdf, [{"k": "short", "label": "Borrower"},
                                     {"k": "contact_name", "label": "Contact"},
                                     {"k": "contact_email", "label": "Email", "kind": "mono"}], height=280),
                    unsafe_allow_html=True)

def page_sim():
    hero()
    section("Simulation & workflow orchestration", "⚙️")
    c1, c2, c3, c4 = st.columns([1, 1, 1.2, 1.2])
    running = st.session_state.get("sim_running", True)
    if c1.button("⏸ Pause simulation" if running else "▶️ Resume simulation", key="sim_toggle"):
        st.session_state.sim_running = not running
        log_event("Simulation " + ("paused" if running else "resumed") + " by operator", "info")
        st.rerun()
    if c2.button(f"⏭ Step +{DAYS_PER_TICK} days", key="sim_step", disabled=not can("run_simulation")):
        if guard("run_simulation"):
            advance_tick()
            st.rerun()
    c3.markdown(f"""<div class="cs-card" style="padding:10px 12px;margin:0;">
<div class="cs-small">Tick speed</div><div class="cs-mono" style="font-size:1.1rem;color:#EAF0FF;">
<b>{st.session_state.get('speed', '1×')}</b></div>
<div class="cs-small">adjust with the sidebar slider · +{DAYS_PER_TICK} days/tick</div></div>""",
                unsafe_allow_html=True)
    if c4.button("🔁 Run full portfolio sweep", key="sim_sweep", disabled=not can("run_simulation")):
        if guard("run_simulation"):
            res = run_pipeline("manual_sweep", affected=[b["id"] for b in rows("SELECT id FROM borrowers")],
                               persist="always")
            st.toast(f"Sweep complete — {res['summary']}", icon="🔁")
            st.rerun()
    kpi_row([
        ("Simulated ticks", get_meta("tick", "0"), f"{DAYS_PER_TICK} days per tick", BLUE),
        ("Statements ingested", scalar("SELECT COUNT(*) FROM statements"), "seed + live + uploads", INDIGO),
        ("Alerts raised (all time)", scalar("SELECT COUNT(*) FROM alerts"), "advisory flags", RED),
        ("Communications sent", scalar("SELECT COUNT(*) FROM outbox"), "human-approved only", MINT),
        ("Pipeline runs logged", scalar("SELECT COUNT(*) FROM pipeline_runs"), "staged DAG executions", VIOLET),
    ])
    st.write("")
    l, r = st.columns([1.1, 1.4], gap="medium")
    with l:
        section("Inject a stress / growth scenario", "🧪")
        opts = borrower_options()
        sb = st.selectbox("Borrower", [b["id"] for b in opts],
                          format_func=lambda i: next(b["name"] for b in opts if b["id"] == i), key="sc_b")
        sk = st.selectbox("Scenario", list(SCENARIO_KINDS.keys()),
                          format_func=lambda k: SCENARIO_KINDS[k][0], key="sc_k")
        st.markdown(f'<div class="cs-small">{html.escape(SCENARIO_KINDS[sk][1])} Active for ~12 simulated months; '
                    'effects flow through ingestion → ratios → covenants → alerts → drafts.</div>',
                    unsafe_allow_html=True)
        if st.button("⚡ Inject scenario", key="sc_go", disabled=not can("inject_scenario"),
                     help=None if can("inject_scenario") else "Requires Analyst+"):
            if guard("inject_scenario"):
                b = next(x for x in opts if x["id"] == sb)
                exe("INSERT INTO scenarios(borrower_id,kind,label,ticks_left,created_at) VALUES(?,?,?,?,?)",
                    (sb, sk, SCENARIO_KINDS[sk][0], 120, now_iso()))
                audit("scenario_injected", "scenario", f"{sb}:{sk}", SCENARIO_KINDS[sk][0])
                log_event(f"Scenario injected — {b['short']}: {SCENARIO_KINDS[sk][0]}", "medium", sb)
                st.toast(f"Scenario live on {b['short']} — watch the next filings", icon="⚡")
                st.rerun()
        act = rows("SELECT s.*, b.short FROM scenarios s JOIN borrowers b ON b.id=s.borrower_id WHERE s.ticks_left>0")
        if act:
            st.markdown('<div class="cs-chipline">' + "".join(
                chip(f"{a['short']} · {a['label']} · {a['ticks_left'] * DAYS_PER_TICK}d left", "p-warn") for a in act)
                + "</div>", unsafe_allow_html=True)
        section("Danger zone — reseed demo", "🧨")
        confirm = st.checkbox("I understand this wipes the demo ledger & audit log", key="rs_confirm")
        if st.button("♻️ Reset & reseed synthetic portfolio", key="rs_go",
                     disabled=not (can("reset_demo") and confirm),
                     help=None if can("reset_demo") else "Requires Compliance Admin"):
            if guard("reset_demo"):
                reset_demo()
                st.session_state.pop("sec_results", None)
                st.toast("Portfolio reseeded — simulation continues from 12 Dec 2026", icon="♻️")
                st.rerun()
    with r:
        section("Latest orchestrated run — stage detail", "🔗")
        lr = rows("SELECT * FROM pipeline_runs ORDER BY id DESC LIMIT 1")
        if lr:
            stages = json.loads(lr[0]["stages_json"])
            pipeline_strip(stages)
            sdf = pd.DataFrame(stages)
            fig = px.bar(sdf, x="ms", y="name", orientation="h", color="status",
                         color_discrete_map={"ok": MINT, "failed": RED, "skipped": GRAYC})
            base_fig(fig, h=280)
            fig.update_layout(yaxis_title="", xaxis_title="stage duration (ms)")
            show_fig(fig, "sim_stagebar")
            st.markdown(f'<div class="cs-small">Trigger <b>{html.escape(lr[0]["trigger"])}</b> · {html.escape(lr[0]["summary"])} '
                        f'· {lr[0]["duration_ms"]} ms · one automatic retry per stage · every run audited. '
                        'Maps 1:1 to a Prefect/Airflow DAG in production.</div>', unsafe_allow_html=True)
        section("Run history", "🕘")
        runs = q("SELECT id, started_at, trigger, status, duration_ms, summary FROM pipeline_runs ORDER BY id DESC LIMIT 12")
        st.markdown(table_html(runs, [
            {"k": "started_at", "label": "Started", "kind": "mono"}, {"k": "trigger", "label": "Trigger", "kind": "mono"},
            {"k": "status", "label": "Status", "kind": "pill", "map": {"ok": ("OK", "p-ok"), "failed": ("FAILED", "p-bad")}},
            {"k": "duration_ms", "label": "ms", "kind": "num"}, {"k": "summary", "label": "Work performed"}], height=260),
            unsafe_allow_html=True)
    section("Full event log", "📡")
    st.markdown(feed_html(60), unsafe_allow_html=True)

def page_export():
    hero()
    section("Export centre & source clipboard", "📦")
    st.markdown('<div class="cs-small">Every dataset below is the live synthetic ledger. The two source blocks have '
                'built-in one-click copy buttons (top-right of each block).</div>', unsafe_allow_html=True)
    exports = [
        ("Borrowers & facilities", q("SELECT b.*, l.ref, l.facility, l.principal, l.outstanding, l.rate, l.maturity "
                                     "FROM borrowers b JOIN loans l ON l.borrower_id=b.id"), "borrowers.csv"),
        ("Covenant configuration", q("SELECT c.*, b.short FROM covenants c JOIN borrowers b ON b.id=c.borrower_id"), "covenants.csv"),
        ("Financial statements (test dataset)", q("SELECT * FROM statements ORDER BY borrower_id, period"), "statements.csv"),
        ("Computed ratio history", q("SELECT borrower_id, period, ratio_key, value, numerator, denominator FROM ratios "
                                     "ORDER BY borrower_id, period, ratio_key"), "ratios.csv"),
        ("Alerts & human decisions", q("SELECT * FROM alerts ORDER BY id"), "alerts.csv"),
        ("Hash-chained audit log", q("SELECT * FROM audit ORDER BY id"), "audit.csv"),
    ]
    cols = st.columns(3, gap="small")
    for i, (label, df, fname) in enumerate(exports):
        cols[i % 3].download_button(f"⬇️ {label} ({len(df)})", df.to_csv(index=False).encode(),
                                    fname, "text/csv", key=f"exp_{i}")
    section("📋 requirements.txt — one-click copy", "")
    rq_path = Path(__file__).resolve().parent / "requirements.txt"
    rq_text = rq_path.read_text(encoding="utf-8") if rq_path.exists() else REQ_TEXT
    st.code(rq_text, language="text")
    section("📋 app.py — full source, one-click copy", "")
    with st.expander("Show complete app.py (copy button in the block header)", expanded=False):
        try:
            src = Path(__file__).read_text(encoding="utf-8")
        except Exception:
            src = "# Run this app from a saved app.py file to view its source here."
        st.code(src, language="python")
    section("Run it", "▶️")
    st.code("pip install -r requirements.txt\nstreamlit run app.py", language="bash")
    section("Production blueprint (MVP → target architecture)", "🏗️")
    bp = pd.DataFrame([
        dict(component="Persistence", mvp="SQLite · parameterized SQL · Postgres-compatible schema", production="PostgreSQL + row-level security"),
        dict(component="API & UI", mvp="Streamlit single-file app", production="FastAPI services + React front end"),
        dict(component="Narrative engine", mvp="Offline deterministic templates grounded on lineage JSON", production="Open-weight LLM (Mistral/Llama) via Ollama — still no external keys"),
        dict(component="Orchestration", mvp="In-process staged DAG · retry · timing · audit", production="Prefect / Airflow scheduled DAGs"),
        dict(component="Identity", mvp="Session role switch + centralized RBAC guards", production="OAuth2 / OIDC scopes + SSO"),
        dict(component="Delivery", mvp="Simulated outbox sink", production="SMTP / secure borrower portal"),
    ])
    st.markdown(table_html(bp, [{"k": "component", "label": "Component"},
                                {"k": "mvp", "label": "This MVP"},
                                {"k": "production", "label": "Production target"}], height=280), unsafe_allow_html=True)
    st.markdown(f"""<div class="cs-card cs-small">
<b>{APP_NAME} {VERSION}</b> · ledger <span class="cs-mono">{DB_PATH.name}</span> ·
{scalar('SELECT COUNT(*) FROM statements')} statements · {scalar('SELECT COUNT(*) FROM ratios')} ratio points ·
{scalar('SELECT COUNT(*) FROM audit')} audit entries · fully offline · synthetic data only ·
<b>no autonomous credit decisions — ever.</b></div>""", unsafe_allow_html=True)

# ==================================================================== main ==
def init_session():
    defaults = dict(role="Credit Reviewer", nav="📊 Command Dashboard", sim_running=True, speed="1×")
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

# Bootstrap runs AFTER every function is defined (fixes the seed ordering bug)
# and auto-repairs any partially seeded database from an earlier crashed run.
init_session()
bootstrap()

NAV = [
    ("📊 Command Dashboard", page_dashboard),
    ("🏦 Borrowers & Covenants", page_borrowers),
    ("📥 Statement Ingestion", page_ingest),
    ("🧮 Ratio Lab", page_ratios),
    ("⏰ Reporting Deadlines", page_deadlines),
    ("🚨 Alerts & Review", page_alerts),
    ("📈 Trends & Explainability", page_trends),
    ("✉️ Communications", page_comms),
    ("🛡️ Security & Audit", page_security),
    ("⚙️ Simulation & Pipeline", page_sim),
    ("📦 Export & Source", page_export),
]

with st.sidebar:
    st.markdown("""<div style="display:flex;align-items:center;gap:10px;margin-bottom:8px;">
<div class="cs-logo" style="width:40px;height:40px;font-size:20px;">🛡️</div>
<div><div class="cs-display" style="font-weight:700;font-size:1.05rem;color:#fff;">Covenant Sentinel</div>
<div style="font-size:.68rem;color:#8B94B0;letter-spacing:1px;">SME CREDIT COVENANT ASSISTANT</div></div></div>""",
                unsafe_allow_html=True)
    st.selectbox("Acting role (RBAC demo)", list(ROLE_ACTIONS.keys()), key="role")
    if st.session_state.get("_prev_role") != st.session_state.role:
        if st.session_state.get("_prev_role") is not None:
            audit("session_role_switched", "session", st.session_state.role,
                  f"Operator switched acting role to {st.session_state.role}")
        st.session_state["_prev_role"] = st.session_state.role
    st.caption(f"👤 {ACTORS[st.session_state.role]} · permissions enforced server-side")
    st.radio("Navigate", [n[0] for n in NAV], key="nav", label_visibility="collapsed")
    st.divider()
    running = st.session_state.get("sim_running", True)
    dot = "cs-dot" if running else "cs-dot paused"
    st.markdown(f"""<div style="display:flex;align-items:center;gap:8px;margin-bottom:4px;">
<span class="{dot}"></span><b style="font-size:.8rem;letter-spacing:1px;">{'SIMULATION LIVE' if running else 'SIMULATION PAUSED'}</b></div>
<div class="cs-mono" style="color:#EAF0FF;font-size:.95rem;">{sim_today().strftime('%a %d %b %Y')}</div>
<div style="font-size:.68rem;color:#8B94B0;">tick {get_meta('tick', '0')} · +{DAYS_PER_TICK} days/tick</div>""",
                unsafe_allow_html=True)
    s1, s2 = st.columns(2)
    if s1.button("⏸" if running else "▶️", key="sb_toggle", help="Pause / resume the live simulation"):
        st.session_state.sim_running = not running
        st.rerun()
    if s2.button("⏭", key="sb_step", help=f"Advance one tick (+{DAYS_PER_TICK} days)"):
        if guard("run_simulation"):
            advance_tick()
            st.rerun()
    st.select_slider("Speed", options=list(SLEEP.keys()), key="speed", label_visibility="collapsed")
    st.divider()
    st.markdown("""<div style="font-size:.68rem;color:#8B94B0;line-height:1.8;">
🔒 Local-only · synthetic data · zero API keys<br>⚖️ Advisory only — humans decide every credit action<br>
🧾 SHA-256 hash-chained audit log</div>""", unsafe_allow_html=True)

page_fn = dict(NAV).get(st.session_state.nav, page_dashboard)
page_fn()

# ---- live simulation loop: interactions interrupt the sleep and rerun -------
if st.session_state.get("sim_running", True):
    time.sleep(SLEEP.get(st.session_state.get("speed", "1×"), 1.2))
    try:
        toasts = advance_tick()
        for t in toasts[:1]:
            st.toast(t, icon="🚨")
    except Exception as e:
        st.session_state.sim_running = False
        try:
            log_event(f"Simulation paused after engine error: {type(e).__name__}: {e}", "high")
        except Exception:
            pass
    st.rerun()