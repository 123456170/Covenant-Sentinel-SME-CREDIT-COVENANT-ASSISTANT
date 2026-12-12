# ============================================================================
# MERIDIAN · Smart Banking Queue Orchestration
# Privacy-first branch queue optimization — single-file Streamlit reference app
# Anonymous counting · queue estimation · wait prediction · staff orchestration
# NO facial recognition. NO identities. Synthetic data only. No API keys.
# ============================================================================
import math
from collections import deque

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

try:
    import cv2
    HAS_CV2 = True
except Exception:
    HAS_CV2 = False

st.set_page_config(page_title="Meridian · Queue Orchestrator", page_icon="🏦",
                   layout="wide", initial_sidebar_state="expanded")
ss = st.session_state

# ----------------------------------------------------------------------------
# Domain constants
# ----------------------------------------------------------------------------
CLOSE_MIN = 480  # 09:00 -> 17:00
PROFILE = {9: 26, 10: 38, 11: 33, 12: 44, 13: 50, 14: 36, 15: 29, 16: 41}
CATS = [
    dict(key="cash",     name="Cash & Deposits",  short="CASH",     prefix="T",
         color="#f5b942", rgb=(245, 185, 66),  mix=0.45, svc=3.2,  patience=14),
    dict(key="accounts", name="Account Services", short="ACCOUNTS", prefix="A",
         color="#2fd6c3", rgb=(47, 214, 195),  mix=0.25, svc=6.5,  patience=20),
    dict(key="loans",    name="Loans & Advisory", short="LOANS",    prefix="L",
         color="#8b7bff", rgb=(139, 123, 255), mix=0.18, svc=11.0, patience=26),
    dict(key="fx",       name="FX & Trade",       short="FX·TRADE", prefix="F",
         color="#ff5d8f", rgb=(255, 93, 143),  mix=0.12, svc=5.0,  patience=18),
]
CAT_BY = {c["key"]: c for c in CATS}
TONE = {"info": "#3fb6ff", "ok": "#2fd27d", "warn": "#ffb020", "bad": "#ff5470", "vip": "#8b7bff"}
SPEEDS = {"Relaxed · 1 min/s": 1.0, "Standard · 2 min/s": 2.0,
          "Fast · 4 min/s": 4.0, "Turbo · 8 min/s": 8.0}
MODELS = {"Hybrid · queue + EWMA": "hybrid", "Queue-rate physical": "queue",
          "Seasonal baseline": "seasonal"}
AMBER, TEAL, VIOLET, MAGENTA = "#f5b942", "#2fd6c3", "#8b7bff", "#ff5d8f"
BLUE, GREEN, RED, WARN = "#3fb6ff", "#2fd27d", "#ff5470", "#ffb020"
INK, MUTED, TEXT = "#8ea6c8", "#8ea6c8", "#e9effc"

# ----------------------------------------------------------------------------
# Visual language
# ----------------------------------------------------------------------------
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Sora:wght@400;600;700;800&family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@500;700&display=swap');
:root{
  --ink:#070d1a; --bg2:#0b1526; --surface:#101d33; --surface2:#15263f;
  --line:rgba(125,160,215,.17); --text:#e9effc; --muted:#8ea6c8;
  --amber:#f5b942; --teal:#2fd6c3; --violet:#8b7bff; --magenta:#ff5d8f;
  --blue:#3fb6ff; --green:#2fd27d; --red:#ff5470; --warn:#ffb020;
}
html,body,[class*="st-"]{font-family:'Inter',system-ui,sans-serif;}
[data-testid="stAppViewContainer"]{
  background:
    radial-gradient(900px 480px at 8% -6%, rgba(139,123,255,.16), transparent 60%),
    radial-gradient(820px 460px at 96% 4%, rgba(245,185,66,.11), transparent 60%),
    radial-gradient(900px 560px at 55% 112%, rgba(255,93,143,.10), transparent 60%),
    linear-gradient(168deg,#0a1322 0%,#070d1a 55%,#0a1020 100%);
  color:var(--text);
}
[data-testid="stAppViewContainer"]::before{
  content:""; position:fixed; inset:0; pointer-events:none; opacity:.05; z-index:0;
  background-image:url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='140' height='140'%3E%3Cfilter id='n'%3E%3CfeTurbulence type='fractalNoise' baseFrequency='0.9' numOctaves='2'/%3E%3C/filter%3E%3Crect width='140' height='140' filter='url(%23n)' opacity='0.55'/%3E%3C/svg%3E");
}
[data-testid="stHeader"]{background:transparent;}
[data-testid="stDecoration"]{display:none;}
footer{visibility:hidden;}
[data-testid="stSidebar"]{background:linear-gradient(180deg,#0c1628,#0a1120);
  border-right:1px solid var(--line);}
[data-testid="stSidebar"] *{color:var(--text);}
[data-testid="stSidebar"] hr{border-color:var(--line);}
*::-webkit-scrollbar{width:10px;height:10px;}
*::-webkit-scrollbar-track{background:#0b1526;}
*::-webkit-scrollbar-thumb{background:linear-gradient(180deg,#f5b942,#8b7bff);
  border-radius:8px;border:2px solid #0b1526;}
*::-webkit-scrollbar-thumb:hover{background:linear-gradient(180deg,#ffd06e,#ff5d8f);}
*{scrollbar-color:#b78de0 #0b1526; scrollbar-width:thin;}

.hdr{display:flex;align-items:center;justify-content:space-between;gap:14px;flex-wrap:wrap;
  padding:14px 18px;margin-bottom:10px;border:1px solid var(--line);border-radius:18px;
  background:linear-gradient(120deg,rgba(21,38,63,.9),rgba(13,23,42,.9));
  box-shadow:0 14px 40px rgba(3,8,20,.45);}
.brand{display:flex;align-items:center;gap:14px;}
.brand h1{font-family:'Sora';font-size:21px;font-weight:800;margin:0;letter-spacing:.4px;color:var(--text);}
.brand h1 span{background:linear-gradient(90deg,var(--amber),var(--magenta));
  -webkit-background-clip:text;background-clip:text;color:transparent;}
.brand p{margin:2px 0 0;font-size:12px;color:var(--muted);}
.hdr-badges{display:flex;gap:8px;flex-wrap:wrap;}
.badge{display:inline-flex;align-items:center;gap:7px;padding:5px 12px;border-radius:999px;
  font-size:11px;font-weight:600;letter-spacing:.6px;border:1px solid var(--line);
  background:rgba(10,18,34,.7);color:var(--text);}
.dot{width:8px;height:8px;border-radius:50%;display:inline-block;}
.dot.live{background:var(--green);box-shadow:0 0 0 0 rgba(47,210,125,.6);animation:pulse 1.6s infinite;}
@keyframes pulse{0%{box-shadow:0 0 0 0 rgba(47,210,125,.55);}70%{box-shadow:0 0 0 9px rgba(47,210,125,0);}100%{box-shadow:0 0 0 0 rgba(47,210,125,0);}}

.clock-card{border:1px solid var(--line);border-radius:14px;padding:8px 14px;
  background:linear-gradient(150deg,#15263f,#0e1a2f);height:100%;}
.clock-time{font-family:'JetBrains Mono';font-size:26px;font-weight:700;color:var(--amber);line-height:1.1;}
.clock-sub{font-size:11px;color:var(--muted);display:flex;gap:8px;align-items:center;flex-wrap:wrap;}
.state-chip{font-size:10px;font-weight:700;padding:2px 8px;border-radius:999px;letter-spacing:.8px;}
.mini-stat{border:1px dashed var(--line);border-radius:14px;padding:10px 12px;height:100%;
  font-size:11px;color:var(--muted);display:flex;flex-direction:column;justify-content:center;gap:3px;}
.mini-stat b{color:var(--text);font-family:'JetBrains Mono';}

.kpi-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(168px,1fr));gap:12px;margin:12px 0 4px;}
.kpi{position:relative;overflow:hidden;border:1px solid var(--line);border-radius:16px;
  padding:12px 14px 8px;background:linear-gradient(160deg,#142440,#0e1a2f);
  box-shadow:0 10px 26px rgba(3,8,20,.35);}
.kpi::before{content:"";position:absolute;left:0;top:0;bottom:0;width:3px;background:var(--kc,#f5b942);}
.kpi-top{display:flex;justify-content:space-between;align-items:center;}
.kpi-label{font-size:10px;font-weight:700;letter-spacing:1.2px;color:var(--muted);}
.kpi-delta{font-size:10px;font-weight:700;font-family:'JetBrains Mono';}
.kpi-value{font-family:'JetBrains Mono';font-size:26px;font-weight:700;color:var(--text);margin-top:3px;}
.kpi-unit{font-size:12px;color:var(--muted);margin-left:4px;font-weight:500;}
.kpi-foot{font-size:10.5px;color:var(--muted);margin:2px 0 4px;}
.spark{width:100%;height:34px;display:block;}

.sec{display:flex;align-items:center;gap:10px;margin:18px 0 10px;
  font-family:'Sora';font-size:13px;font-weight:700;letter-spacing:1.6px;color:var(--text);text-transform:uppercase;}
.sec::before{content:"";width:22px;height:3px;border-radius:2px;
  background:linear-gradient(90deg,var(--amber),var(--magenta));}
.sec small{font-family:'Inter';font-weight:500;letter-spacing:.2px;color:var(--muted);text-transform:none;}

.lane-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(215px,1fr));gap:12px;}
.lane{border:1px solid var(--line);border-radius:16px;padding:12px 14px;
  background:linear-gradient(165deg,#13223b,#0d1830);}
.lane-h{display:flex;justify-content:space-between;align-items:center;}
.lane-name{font-size:11.5px;font-weight:700;letter-spacing:.6px;display:flex;align-items:center;gap:7px;}
.lane-n{font-family:'JetBrains Mono';font-size:20px;font-weight:700;}
.lane-chips{display:flex;gap:6px;margin:7px 0;flex-wrap:wrap;}
.chip{font-size:10px;font-weight:600;padding:3px 8px;border-radius:999px;border:1px solid var(--line);
  background:rgba(9,15,29,.65);color:var(--text);}
.dots{display:flex;flex-wrap:wrap;gap:5px;min-height:22px;align-items:center;}
.pdot{width:10px;height:10px;border-radius:50%;}
.pdot.prio{box-shadow:0 0 0 2px #0d1830,0 0 0 3.5px var(--amber);}
.more{font-size:10px;color:var(--muted);font-family:'JetBrains Mono';}

.ctr-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(158px,1fr));gap:10px;}
.ctr{border:1px solid var(--line);border-left:3px solid var(--cc,#f5b942);border-radius:13px;
  padding:9px 11px;background:linear-gradient(160deg,#132138,#0d1830);}
.ctr-h{display:flex;justify-content:space-between;align-items:center;}
.ctr-id{font-family:'JetBrains Mono';font-weight:700;font-size:13px;}
.ctr-st{font-size:9px;font-weight:800;letter-spacing:.9px;padding:2px 7px;border-radius:999px;}
.ctr-tk{font-size:10.5px;color:var(--muted);margin:5px 0 4px;font-family:'JetBrains Mono';}
.bar{height:6px;border-radius:4px;background:#0a1424;overflow:hidden;}
.bar i{display:block;height:100%;border-radius:4px;transition:width .8s linear;}
.ctr-f{display:flex;justify-content:space-between;font-size:10px;color:var(--muted);margin-top:5px;}

.feed{border:1px solid var(--line);border-radius:16px;background:linear-gradient(165deg,#12203a,#0d1830);
  padding:10px 12px;max-height:268px;overflow-y:auto;}
.feed ul{list-style:none;margin:0;padding:0;}
.feed li{border-left:3px solid var(--ec,#3fb6ff);padding:5px 9px;margin:6px 0;font-size:11.5px;
  background:rgba(9,15,29,.5);border-radius:0 9px 9px 0;color:var(--text);}
.feed time{font-family:'JetBrains Mono';color:var(--muted);font-size:10px;margin-right:7px;}

.vision{border:1px solid var(--line);border-radius:16px;padding:14px 16px;height:100%;
  background:linear-gradient(165deg,#16294a,#0e1a2f);}
.vision-n{font-family:'JetBrains Mono';font-size:44px;font-weight:700;color:var(--teal);line-height:1;}
.vrow{display:flex;justify-content:space-between;font-size:11.5px;padding:5px 0;
  border-bottom:1px dashed rgba(125,160,215,.14);color:var(--muted);}
.vrow b{color:var(--text);font-family:'JetBrains Mono';font-weight:600;}
.priv-list{margin-top:9px;font-size:10.5px;color:var(--muted);line-height:1.75;}
.priv-list span{color:var(--green);margin-right:6px;}

.banner{border:1px solid rgba(245,185,66,.45);border-radius:16px;padding:13px 18px;margin:10px 0;
  background:linear-gradient(100deg,rgba(245,185,66,.14),rgba(255,93,143,.12));font-size:13px;}
.banner b{font-family:'Sora';color:var(--amber);}

.tbl{width:100%;border-collapse:collapse;font-size:12px;}
.tbl th{font-size:10px;letter-spacing:1.1px;color:var(--muted);text-transform:uppercase;
  text-align:left;padding:8px 10px;border-bottom:1px solid var(--line);}
.tbl td{padding:9px 10px;border-bottom:1px solid rgba(125,160,215,.10);vertical-align:top;}
.tbl tr:hover td{background:rgba(245,185,66,.05);}
.tc{font-family:'JetBrains Mono';color:var(--amber);white-space:nowrap;}
.card{border:1px solid var(--line);border-radius:16px;padding:15px 17px;
  background:linear-gradient(160deg,#13223b,#0d1830);margin-bottom:12px;}
.card h4{font-family:'Sora';font-size:13.5px;margin:0 0 7px;color:var(--text);}
.card p{font-size:12px;color:var(--muted);margin:0;line-height:1.65;}
.grid2{display:grid;grid-template-columns:repeat(auto-fit,minmax(280px,1fr));gap:12px;}
.grid3{display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:12px;}
.step-n{font-family:'JetBrains Mono';color:var(--magenta);font-weight:700;margin-right:8px;}
.quote{border-left:3px solid var(--violet);padding:6px 12px;font-style:italic;color:#c9d6ea;
  font-size:12px;background:rgba(139,123,255,.07);border-radius:0 10px 10px 0;margin:8px 0;}
.flow{display:flex;gap:8px;flex-wrap:wrap;align-items:stretch;margin:10px 0;}
.fbox{flex:1 1 130px;border:1px solid var(--line);border-radius:13px;padding:10px 12px;text-align:center;
  background:linear-gradient(160deg,#15263f,#0e1a2f);font-size:11px;}
.fbox b{display:block;font-size:12px;margin-bottom:3px;color:var(--amber);font-family:'Sora';}
.farrow{align-self:center;color:var(--magenta);font-size:17px;}
.side-h{font-family:'Sora';font-size:10.5px;font-weight:800;letter-spacing:2px;color:var(--amber);
  margin:16px 0 6px;text-transform:uppercase;}
.ctl-label{font-size:12px;font-weight:600;display:flex;align-items:center;gap:8px;margin:6px 0 -6px;}
.ctl-label i{width:9px;height:9px;border-radius:50%;display:inline-block;}
.foot{margin:26px 0 8px;font-size:11px;color:var(--muted);text-align:center;}

[data-testid="stButton"]>button,[data-testid="stDownloadButton"]>button{
  width:100%;background:linear-gradient(160deg,#1a2c49,#12203a);color:var(--text);
  border:1px solid rgba(140,170,220,.28);border-radius:12px;font-weight:600;font-size:13px;
  padding:9px 10px;transition:all .18s ease;}
[data-testid="stButton"]>button:hover,[data-testid="stDownloadButton"]>button:hover{
  border-color:var(--amber);color:var(--amber);transform:translateY(-1px);
  box-shadow:0 6px 18px rgba(245,185,66,.18);}
[data-testid="stButton"]>button[kind="primary"]{
  background:linear-gradient(135deg,#f5b942,#ff8a3d);color:#131a2a;border:none;font-weight:700;}
[data-testid="stButton"]>button[kind="primary"]:hover{color:#131a2a;
  box-shadow:0 8px 22px rgba(245,185,66,.35);}
[data-testid="stButton"]>button:disabled{opacity:.4;transform:none;box-shadow:none;}
[role="slider"]{background:var(--amber)!important;border-color:var(--amber)!important;
  box-shadow:0 0 8px rgba(245,185,66,.5)!important;}
[data-testid="stSlider"] [data-baseweb="slider"]>div:first-child>div{
  background:linear-gradient(90deg,var(--amber),var(--magenta))!important;}
[data-testid="stToggle"] [aria-checked="true"]{background:var(--green)!important;}
[data-baseweb="select"]>div{background:#14233c!important;border-color:var(--line)!important;}
[data-testid="stTabs"] [data-baseweb="tab"]{color:var(--muted);font-weight:600;font-size:13px;}
[data-testid="stTabs"] [aria-selected="true"]{color:var(--amber)!important;}
[data-testid="stTabs"] [data-baseweb="tab-highlight"]{
  background:linear-gradient(90deg,var(--amber),var(--magenta))!important;height:3px;}
[data-testid="stTabs"] [data-baseweb="tab-border"]{background:var(--line);}
[data-testid="stExpander"] details{background:#101d33;border:1px solid var(--line);border-radius:14px;}
[data-testid="stAlert"]{background:#12203a;border:1px solid var(--line);color:var(--text);border-radius:12px;}
pre{background:#0a1424!important;border:1px solid var(--line);border-radius:12px;}
code{font-family:'JetBrains Mono'!important;font-size:12px!important;}
[data-testid="stImage"] img{border-radius:14px;border:1px solid var(--line);}
@media (max-width:900px){
  [data-testid="stHorizontalBlock"]{flex-wrap:wrap;}
  [data-testid="stHorizontalBlock"]>[data-testid="column"],
  [data-testid="stHorizontalBlock"]>[data-testid="stColumn"]{flex:1 1 46%!important;min-width:46%!important;}
}
@media (max-width:600px){
  [data-testid="stHorizontalBlock"]>[data-testid="column"],
  [data-testid="stHorizontalBlock"]>[data-testid="stColumn"]{flex:1 1 100%!important;min-width:100%!important;}
  .brand h1{font-size:17px;}
}
</style>
"""

# ----------------------------------------------------------------------------
# Parameters / session defaults
# ----------------------------------------------------------------------------
def init_defaults():
    d = dict(p_arrival=1.0, p_service=1.0, p_speed="Standard · 2 min/s",
             p_cash=3, p_accounts=2, p_loans=1, p_fx=1,
             p_priority=True, p_auto=False, p_model="Hybrid · queue + EWMA",
             p_camera=True, p_blur=14, p_seed=7)
    for k, v in d.items():
        ss.setdefault(k, v)

def apply_pending():
    reseed = False
    if "pending" in ss:
        for k, v in ss.pending.items():
            if k == "_reseed":
                reseed = True
            else:
                ss[k] = v
        del ss.pending
    return reseed

def read_params():
    return dict(arrival=float(ss.p_arrival), service=float(ss.p_service),
                speed=SPEEDS[ss.p_speed], priority=bool(ss.p_priority),
                auto=bool(ss.p_auto), model=MODELS[ss.p_model],
                camera=bool(ss.p_camera), blur=int(ss.p_blur), seed=int(ss.p_seed),
                alloc={"cash": int(ss.p_cash), "accounts": int(ss.p_accounts),
                       "loans": int(ss.p_loans), "fx": int(ss.p_fx)})

def fmt_clock(t):
    m = 540 + int(t)
    return f"{m // 60:02d}:{m % 60:02d}"

def log_event(sim, tone, text):
    sim["events"].appendleft({"t": sim["t"], "tone": tone, "text": text})

def people_count(sim):
    return (sum(len(sim["queues"][c["key"]]) for c in CATS)
            + sum(1 for ct in sim["counters"] if ct["status"] != "idle"))

def keep_of(sim):
    return dict(week=sim["week"], baseline=sim["baseline"],
                ewma=dict(sim["ewma"]), acc=sim["acc"])

# ----------------------------------------------------------------------------
# Simulation engine — Poisson arrivals · lognormal service · patience · priority
# ----------------------------------------------------------------------------
def seed_week(seed):
    r = np.random.default_rng(seed * 7 + 3)
    days = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat"]
    z = []
    for d in days:
        f = 1.15 if d == "Fri" else (0.9 if d == "Mon" else 1.0)
        z.append([int(PROFILE[h] * f * (0.78 + 0.44 * r.random())) for h in sorted(PROFILE)])
    base_alloc = {"cash": 3, "accounts": 2, "loans": 1, "fx": 1}
    baseline = {}
    for c in CATS:
        baseline[c["key"]] = {}
        for h in sorted(PROFILE):
            rho = min(0.96, PROFILE[h] * c["mix"] * c["svc"] / (60.0 * base_alloc[c["key"]]))
            w = c["svc"] * (0.5 + 2.0 * rho / max(0.05, 1 - rho))
            baseline[c["key"]][h] = float(np.clip(w, 1.5, 32))
    return {"days": days, "hours": sorted(PROFILE), "z": z}, baseline

def predict_wait(sim, p, k, Q, c, hour):
    cat = CAT_BY[k]
    m = cat["svc"] * p["service"]
    if c <= 0:
        return min(90.0, (Q + 1) * m + 15)
    qr = m * (Q + 0.6) / c
    if p["model"] == "queue":
        w = qr
    elif p["model"] == "seasonal":
        w = sim["baseline"][k][hour] * (p["arrival"] ** 1.15)
    else:
        w = 0.55 * qr + 0.45 * sim["ewma"][k]
    return float(max(0.3, min(90.0, w)))

def recommend(sim, p, hour=None):
    hour = hour if hour is not None else min(16, 9 + int(sim["t"] // 60))
    total = sum(p["alloc"].values())
    demand = {c["key"]: PROFILE[hour] * p["arrival"] * c["mix"] * c["svc"] * p["service"] for c in CATS}
    alloc = {c["key"]: 0 for c in CATS}
    if total >= 4:
        for c in CATS:
            alloc[c["key"]] = 1
        left = total - 4
    else:
        left = total
    for _ in range(left):
        best, bv = None, -1.0
        for c in CATS:
            k = c["key"]
            if alloc[k] >= 6:
                continue
            v = demand[k] / (alloc[k] + 1)
            if v > bv:
                bv, best = v, k
        if best is None:
            break
        alloc[best] += 1
    return alloc, demand, hour

def est_wait(sim, p, k, c, demand):
    cat = CAT_BY[k]
    Q = len(sim["queues"][k])
    m = cat["svc"] * p["service"]
    if c <= 0:
        return min(60.0, 20 + Q * m)
    rho = min(0.95, demand[k] / (60.0 * c))
    f = 1 + 1.1 * rho / max(0.06, 1 - rho)
    return float(min(60.0, m * (Q + 1) / c * f))

def reconcile(sim, alloc):
    for cat in CATS:
        k = cat["key"]
        want = int(alloc[k])
        cur = [x for x in sim["counters"] if x["cat"] == k]
        eff = [x for x in cur if x["status"] != "closing"]
        excess = len(eff) - want
        if excess > 0:
            ordered = [x for x in eff if x["status"] == "idle"] + [x for x in eff if x["status"] == "busy"]
            for c in ordered:
                if excess <= 0:
                    break
                if c["status"] == "idle":
                    sim["counters"].remove(c)
                else:
                    c["status"] = "closing"
                excess -= 1
        while len([x for x in sim["counters"] if x["cat"] == k and x["status"] != "closing"]) < want:
            sim["serial"][k] += 1
            sim["counters"].append(dict(id=f"{cat['prefix']}{sim['serial'][k]}", n=sim["serial"][k],
                                        cat=k, status="idle", remaining=0.0, total=0.0,
                                        cust=None, served=0, busy_min=0.0))
    order = {c["key"]: i for i, c in enumerate(CATS)}
    sim["counters"].sort(key=lambda c: (order[c["cat"]], c["n"]))
    sim["base_key"] = None  # force camera layout refresh

def advance(sim, minutes, p):
    rng = sim["rng"]
    dt = 0.25
    steps = max(1, int(round(minutes / dt)))
    for _ in range(steps):
        if sim["complete"]:
            break
        sim["t"] += dt
        t = sim["t"]
        hour = min(16, 9 + int(t // 60))
        # ---- arrivals (Poisson, hour-profiled, burst-aware) ----
        if t < CLOSE_MIN:
            burst = 2.6 if t < sim["burst_until"] else 1.0
            for cat in CATS:
                k = cat["key"]
                lam = PROFILE[hour] * p["arrival"] * burst * cat["mix"]
                n = int(rng.poisson(lam * dt / 60.0))
                for _j in range(n):
                    sim["arr_hour"][hour] += 1
                    q = sim["queues"][k]
                    if len(q) >= 45:
                        sim["abandoned"] += 1
                        if rng.random() < 0.25:
                            log_event(sim, "bad", f"Lobby full — a {cat['short']} customer walked away")
                        continue
                    c = sum(1 for ct in sim["counters"] if ct["cat"] == k)
                    pr = predict_wait(sim, p, k, len(q), c, hour)
                    prio = bool(rng.random() < (0.24 if k in ("loans", "fx") else 0.08))
                    sim["tickets"][k] += 1
                    sim["anon_seq"] += 1
                    cu = dict(tk=f"{cat['prefix']}-{sim['tickets'][k]}", arrive=t, pred=pr,
                              pat=float(np.clip(rng.lognormal(math.log(cat["patience"]) - 0.061, 0.35), 5, 60)),
                              prio=prio, phase=float(rng.uniform(0, 6.283)))
                    if p["priority"] and prio:
                        idx = len(q)
                        for i, c2 in enumerate(q):
                            if not c2["prio"]:
                                idx = i
                                break
                        q.insert(idx, cu)
                        log_event(sim, "vip", f"Premium token {cu['tk']} routed to front of {cat['short']}")
                    else:
                        q.append(cu)
                        if sim["anon_seq"] % 6 == 0:
                            log_event(sim, "info", f"Token {cu['tk']} joined {cat['short']} · est wait {pr:.1f}m")
        # ---- service progress / completions ----
        remove = []
        for ct in sim["counters"]:
            if ct["status"] in ("busy", "closing"):
                ct["remaining"] -= dt
                ct["busy_min"] += dt
                if ct["remaining"] <= 0:
                    cu = ct["cust"]
                    sim["records"].append(dict(t=t, cat=ct["cat"], wait=cu["wait_actual"],
                                               pred=cu["pred"], svc=ct["total"], tk=cu["tk"]))
                    sim["served_cum"] += 1
                    ct["served"] += 1
                    if cu["wait_actual"] > 10 or rng.random() < 0.12:
                        tone = "ok" if cu["wait_actual"] <= 8 else "warn"
                        log_event(sim, tone, f"{ct['id']} finished {cu['tk']} · wait {cu['wait_actual']:.1f}m vs predicted {cu['pred']:.1f}m")
                    ct["cust"] = None
                    if ct["status"] == "closing":
                        remove.append(ct)
                    else:
                        ct["status"] = "idle"
        for ct in remove:
            sim["counters"].remove(ct)
        # ---- assign idle counters ----
        for ct in sim["counters"]:
            if ct["status"] == "idle":
                q = sim["queues"][ct["cat"]]
                if q:
                    cu = q.pop(0)
                    cat = CAT_BY[ct["cat"]]
                    m = cat["svc"] * p["service"]
                    sig = 0.45
                    s = float(np.clip(rng.lognormal(math.log(m) - sig * sig / 2, sig), 0.4, 40))
                    wait = t - cu["arrive"]
                    cu["wait_actual"] = wait
                    err = abs(cu["pred"] - wait)
                    sim["acc"].append((err, err / max(wait, 0.75), err <= 2.0))
                    sim["ewma"][ct["cat"]] = 0.25 * wait + 0.75 * sim["ewma"][ct["cat"]]
                    ct.update(status="busy", remaining=s, total=s, cust=cu)
        # ---- patience / abandonment ----
        for cat in CATS:
            q = sim["queues"][cat["key"]]
            if q:
                stay = []
                for cu in q:
                    if t - cu["arrive"] > cu["pat"]:
                        sim["abandoned"] += 1
                        log_event(sim, "bad", f"{cu['tk']} left {cat['short']} after {t - cu['arrive']:.0f}m (predicted {cu['pred']:.1f}m)")
                    else:
                        stay.append(cu)
                sim["queues"][cat["key"]] = stay
        # ---- snapshot every 2 sim-minutes ----
        if t >= sim["next_snap"]:
            sim["next_snap"] += 2.0
            busy = sum(1 for ct in sim["counters"] if ct["status"] != "idle")
            nct = max(1, len(sim["counters"]))
            qc = tuple(len(sim["queues"][c["key"]]) for c in CATS)
            rec = [r for r in sim["records"] if r["t"] >= t - 20]
            wait = float(np.mean([r["wait"] for r in rec])) if rec else (sim["history"][-1]["wait"] if sim["history"] else 0.0)
            preds = [cu["pred"] for c in CATS for cu in sim["queues"][c["key"]]]
            sim["history"].append(dict(t=t, q=sum(qc), qc=qc, wait=wait,
                                       pred=float(np.mean(preds)) if preds else wait,
                                       util=100.0 * busy / nct, served=sim["served_cum"],
                                       tp=sum(1 for r in sim["records"] if r["t"] >= t - 60)))
        # ---- close & drain ----
        if t >= CLOSE_MIN and not sim["complete"]:
            if all(len(sim["queues"][c["key"]]) == 0 for c in CATS) and all(ct["status"] == "idle" for ct in sim["counters"]):
                sim["complete"] = True
                sim["running"] = False
                log_event(sim, "info", f"Branch closed · {sim['served_cum']} served · day {sim['day']} complete")

def build_day(seed, day, p, warm=100, keep=None):
    rng = np.random.default_rng(int(seed) * 1000 + day)
    if keep:
        week, baseline = keep["week"], keep["baseline"]
    else:
        week, baseline = seed_week(int(seed))
    sim = dict(rng=rng, day=day, t=0.0, running=True, complete=False,
               queues={c["key"]: [] for c in CATS}, counters=[],
               serial={c["key"]: 0 for c in CATS},
               tickets={c["key"]: 100 + day * 100 for c in CATS},
               records=[], history=deque(maxlen=500), events=deque(maxlen=40),
               acc=keep["acc"] if keep else deque(maxlen=160),
               ewma=dict(keep["ewma"]) if keep else {c["key"]: baseline[c["key"]][10] for c in CATS},
               week=week, baseline=baseline,
               served_cum=0, abandoned=0, anon_seq=0, frames=0,
               arr_hour={h: 0 for h in PROFILE}, burst_until=0.0,
               next_snap=2.0, last_rebalance=0.0, vision=0, base=None, base_key=None)
    reconcile(sim, p["alloc"])
    advance(sim, warm, p)
    sim["last_rebalance"] = sim["t"]
    sim["vision"] = people_count(sim)
    log_event(sim, "info", f"Day {day} opened 09:00 · console live at {fmt_clock(sim['t'])} · {sim['served_cum']} tokens already served")
    return sim

# ----------------------------------------------------------------------------
# Synthetic anonymized camera (OpenCV, NumPy fallback) — silhouettes only
# ----------------------------------------------------------------------------
def _rect(img, x0, y0, x1, y1, color):
    h, w = img.shape[:2]
    x0, x1 = max(0, int(x0)), min(w, int(x1))
    y0, y1 = max(0, int(y0)), min(h, int(y1))
    if x1 > x0 and y1 > y0:
        img[y0:y1, x0:x1] = color

def _dot(img, x, y, r, color):
    if HAS_CV2:
        cv2.circle(img, (int(x), int(y)), int(r), color, -1, lineType=cv2.LINE_AA)
    else:
        _rect(img, x - r, y - r, x + r, y + r, color)

def _person(img, x, y, color):
    if HAS_CV2:
        cv2.ellipse(img, (int(x), int(y + 6)), (9, 13), 0, 0, 360, color, -1, lineType=cv2.LINE_AA)
        cv2.circle(img, (int(x), int(y - 12)), 6, color, -1, lineType=cv2.LINE_AA)
    else:
        _rect(img, x - 8, y - 6, x + 8, y + 19, color)
        _rect(img, x - 5, y - 18, x + 5, y - 7, color)

def _box(img, x0, y0, x1, y1, color):
    if HAS_CV2:
        cv2.rectangle(img, (int(x0), int(y0)), (int(x1), int(y1)), color, 1)
    else:
        _rect(img, x0, y0, x1, y0 + 1, color); _rect(img, x0, y1 - 1, x1, y1, color)
        _rect(img, x0, y0, x0 + 1, y1, color); _rect(img, x1 - 1, y0, x1, y1, color)

def _text(img, s, x, y, color, scale=0.48, thick=1):
    if HAS_CV2:
        cv2.putText(img, s, (int(x), int(y)), cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)

def _blur_layer(people, mask, blur):
    if HAS_CV2:
        k = blur * 2 + 1
        return cv2.GaussianBlur(people, (k, k), 0), cv2.GaussianBlur(mask, (k, k), 0)
    f = 1 + blur // 3
    h, w = mask.shape
    ph, pw = people[::f, ::f], mask[::f, ::f]
    pu = np.repeat(np.repeat(ph, f, 0), f, 1)[:h, :w]
    mu = np.repeat(np.repeat(pw, f, 0), f, 1)[:h, :w]
    return pu, mu

def draw_base(W, H, sim):
    top = np.array([16, 27, 48], np.float32)
    bot = np.array([8, 13, 26], np.float32)
    a = np.linspace(0, 1, H, dtype=np.float32)[:, None, None]
    img = (top * (1 - a) + bot * a).astype(np.uint8)
    img = np.repeat(img, W, axis=1)
    _rect(img, 0, 0, W, 64, (11, 19, 36))
    _rect(img, 0, 63, W, 65, (42, 61, 92))
    for y in range(150, 398, 26):
        img[y, 8:W - 8] = (img[y, 8:W - 8] * 0.88 + np.array([40, 60, 95]) * 0.12).astype(np.uint8)
    for i, cat in enumerate(CATS):
        zx = i * 240
        if i:
            _rect(img, zx, 66, zx + 1, 398, (34, 50, 78))
        _text(img, cat["short"], zx + 12, 26, cat["rgb"], 0.55, 2)
        mine = [c for c in sim["counters"] if c["cat"] == cat["key"]]
        n = max(1, len(mine))
        dw = min(46, 216 / n - 6)
        for j in range(len(mine)):
            cx = zx + 12 + (j + 0.5) * (216 / n)
            _rect(img, cx - dw / 2, 82, cx + dw / 2, 112, (23, 37, 62))
            _box(img, cx - dw / 2, 82, cx + dw / 2, 112, tuple(int(v * 0.55) for v in cat["rgb"]))
    _rect(img, 0, 398, W, H, (6, 10, 20))
    _rect(img, 0, 398, W, 399, (42, 61, 92))
    return img

def render_frame(sim, p):
    W, H = 960, 430
    key = tuple(sum(1 for c in sim["counters"] if c["cat"] == cat["key"]) for cat in CATS)
    if sim["base"] is None or sim["base_key"] != key:
        sim["base"] = draw_base(W, H, sim)
        sim["base_key"] = key
    img = sim["base"].copy()
    people = np.zeros((H, W, 3), np.uint8)
    positions = []
    for i, cat in enumerate(CATS):
        zx = i * 240
        mine = [c for c in sim["counters"] if c["cat"] == cat["key"]]
        n = max(1, len(mine))
        for j, ct in enumerate(mine):
            cx = int(zx + 12 + (j + 0.5) * (216 / n))
            led = (47, 210, 125) if ct["status"] != "idle" else (245, 185, 66)
            _dot(img, cx + 14, 90, 4, led)
            _text(img, ct["id"], cx - 12, 124, (142, 166, 200), 0.4)
            if ct["status"] != "idle" and ct["cust"] is not None:
                positions.append((cx, 136, cat["rgb"], ct["cust"]["tk"], False))
        q = sim["queues"][cat["key"]]
        _text(img, f"{len(q)} WAITING", zx + 12, 50, (200, 214, 234), 0.5, 1)
        for j, cu in enumerate(q[:32]):
            col, row = j // 8, j % 8
            x = zx + 52 + col * 46 + int(2 * math.sin(sim["t"] * 0.7 + cu["phase"]))
            y = 172 + row * 26 + int(1.5 * math.cos(sim["t"] * 0.5 + cu["phase"]))
            positions.append((x, y, cat["rgb"], cu["tk"], cu["prio"]))
    for (x, y, col, tk, prio) in positions:
        f = 0.72 + 0.14 * (sum(ord(ch) for ch in tk) % 3)
        _person(people, x, y, tuple(int(v * f) for v in col))
    mask = (people.sum(axis=2) > 0).astype(np.uint8) * 255
    blur = int(p["blur"])
    if blur > 0:
        people, mask = _blur_layer(people, mask, blur)
    a = (mask.astype(np.float32) / 255.0)[..., None]
    img = (img.astype(np.float32) * (1 - a) + people.astype(np.float32) * a).astype(np.uint8)
    for (x, y, col, tk, prio) in positions:
        _box(img, x - 15, y - 22, x + 15, y + 26, (245, 185, 66) if prio else col)
    vc, sc = sim["vision"], people_count(sim)
    _dot(img, 14, 414, 4, (47, 210, 125))
    _text(img, f"VISION {vc}   SYSTEM {sc}   DELTA {vc - sc:+d}", 26, 419, (233, 239, 252), 0.5)
    _text(img, "MERIDIAN CAM-01 · 24 FPS · SYNTHETIC", 380, 419, (142, 166, 200), 0.46)
    _text(img, f"BLUR {blur}px · {fmt_clock(sim['t'])} · NO BIOMETRICS", 690, 419, (245, 185, 66), 0.46)
    return img

# ----------------------------------------------------------------------------
# HTML component builders
# ----------------------------------------------------------------------------
def spark(vals, color, w=132, h=36):
    v = list(vals)[-40:]
    if len(v) < 2:
        v = [0, 0]
    arr = np.asarray(v, float)
    mn, mx = float(arr.min()), float(arr.max())
    rg = (mx - mn) or 1.0
    pts = [(i / (len(arr) - 1) * w, h - 3 - (x - mn) / rg * (h - 8)) for i, x in enumerate(arr)]
    poly = " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)
    area = f"0,{h} " + poly + f" {w},{h}"
    return (f'<svg class="spark" viewBox="0 0 {w} {h}" preserveAspectRatio="none">'
            f'<polygon points="{area}" fill="{color}" opacity="0.13"/>'
            f'<polyline points="{poly}" fill="none" stroke="{color}" stroke-width="2" stroke-linecap="round"/></svg>')

def delta_html(cur, prev, good_down=True, unit=""):
    d = cur - prev
    if abs(d) < 0.05:
        return '<span class="kpi-delta" style="color:#8ea6c8">— steady</span>'
    good = (d < 0) if good_down else (d > 0)
    col = GREEN if good else RED
    arrow = "▼" if d < 0 else "▲"
    return f'<span class="kpi-delta" style="color:{col}">{arrow} {abs(d):.1f}{unit}</span>'

def kpi_html(sim, p):
    hist = list(sim["history"])
    waits = [h["wait"] for h in hist]
    qs = [h["q"] for h in hist]
    tps = [h["tp"] for h in hist]
    utils = [h["util"] for h in hist]
    acc = list(sim["acc"])
    hit = 100.0 * np.mean([a[2] for a in acc]) if acc else 0.0
    mae = float(np.mean([a[0] for a in acc])) if acc else 0.0
    wnow = waits[-1] if waits else 0.0
    wprev = waits[-6] if len(waits) >= 6 else wnow
    qnow = people_count(sim)
    qprev = qs[-6] if len(qs) >= 6 else qnow
    tpnow = tps[-1] if tps else 0
    tpprev = tps[-6] if len(tps) >= 6 else tpnow
    unow = utils[-1] if utils else 0.0
    busy = sum(1 for c in sim["counters"] if c["status"] != "idle")
    nct = len(sim["counters"])
    ab = sim["abandoned"]
    denom = sim["served_cum"] + ab
    abr = 100.0 * ab / denom if denom else 0.0
    hits = [100.0 * np.mean([a[2] for a in acc[:max(1, i)]]) for i in range(max(2, len(acc) - 30), len(acc) + 1)] if acc else [0, 0]
    cards = f'''
<div class="kpi-grid">
  <div class="kpi" style="--kc:{AMBER}"><div class="kpi-top"><span class="kpi-label">AVG WAIT</span>{delta_html(wnow, wprev, True, "m")}</div>
    <div class="kpi-value">{wnow:.1f}<span class="kpi-unit">min</span></div>
    <div class="kpi-foot">SLA target ≤ 8 min · last 20m</div>{spark(waits, AMBER)}</div>
  <div class="kpi" style="--kc:{VIOLET}"><div class="kpi-top"><span class="kpi-label">IN QUEUE NOW</span>{delta_html(qnow, qprev, True, "")}</div>
    <div class="kpi-value">{qnow}<span class="kpi-unit">people</span></div>
    <div class="kpi-foot">vision estimate ≈ {sim["vision"]} (anonymous)</div>{spark(qs, VIOLET)}</div>
  <div class="kpi" style="--kc:{TEAL}"><div class="kpi-top"><span class="kpi-label">THROUGHPUT</span>{delta_html(tpnow, tpprev, False, "")}</div>
    <div class="kpi-value">{tpnow}<span class="kpi-unit">/hour</span></div>
    <div class="kpi-foot">{sim["served_cum"]} tokens served today</div>{spark(tps, TEAL)}</div>
  <div class="kpi" style="--kc:{BLUE}"><div class="kpi-top"><span class="kpi-label">PREDICTION ACCURACY</span><span class="kpi-delta" style="color:{BLUE}">±2 min</span></div>
    <div class="kpi-value">{hit:.0f}<span class="kpi-unit">%</span></div>
    <div class="kpi-foot">MAE {mae:.1f} min · rolling n={len(acc)}</div>{spark(hits, BLUE)}</div>
  <div class="kpi" style="--kc:{MAGENTA}"><div class="kpi-top"><span class="kpi-label">COUNTER LOAD</span><span class="kpi-delta" style="color:{MAGENTA}">live</span></div>
    <div class="kpi-value">{unow:.0f}<span class="kpi-unit">%</span></div>
    <div class="kpi-foot">{busy}/{nct} counters engaged</div>{spark(utils, MAGENTA)}</div>
  <div class="kpi" style="--kc:{RED}"><div class="kpi-top"><span class="kpi-label">WALK-AWAYS</span><span class="kpi-delta" style="color:{RED if abr > 8 else GREEN}">{abr:.1f}%</span></div>
    <div class="kpi-value">{ab}<span class="kpi-unit">left</span></div>
    <div class="kpi-foot">patience exceeded / lobby full</div>{spark([h["q"] for h in hist], RED)}</div>
</div>'''
    return cards

def clock_html(sim, p):
    if sim["complete"]:
        state = f'<span class="state-chip" style="background:rgba(255,84,112,.15);color:{RED}">CLOSED</span>'
    elif sim["running"]:
        state = f'<span class="state-chip" style="background:rgba(47,210,125,.15);color:{GREEN}"><span class="dot live" style="margin-right:5px"></span>LIVE</span>'
    else:
        state = f'<span class="state-chip" style="background:rgba(255,176,32,.15);color:{WARN}">HOLD</span>'
    rush = f'<span class="state-chip" style="background:rgba(255,93,143,.18);color:{MAGENTA}">⚡ RUSH</span>' if sim["t"] < sim["burst_until"] else ""
    return f'''<div class="clock-card"><div class="clock-time">{fmt_clock(sim["t"])}</div>
<div class="clock-sub">Day {sim["day"]} · {state} {rush} <span>{p["speed"]:.0f} sim-min/s</span></div></div>'''

def lanes_html(sim, p):
    hour = min(16, 9 + int(sim["t"] // 60))
    out = '<div class="lane-grid">'
    for cat in CATS:
        k = cat["key"]
        q = sim["queues"][k]
        c = sum(1 for ct in sim["counters"] if ct["cat"] == k)
        pr = predict_wait(sim, p, k, len(q), c, hour)
        longest = max((sim["t"] - cu["arrive"] for cu in q), default=0.0)
        wcol = GREEN if pr <= 8 else (WARN if pr <= 15 else RED)
        dots = ""
        for cu in q[:18]:
            cls = "pdot prio" if cu["prio"] else "pdot"
            dots += f'<span class="{cls}" style="background:{cat["color"]}" title="{cu["tk"]} · anonymous token"></span>'
        if len(q) > 18:
            dots += f'<span class="more">+{len(q) - 18}</span>'
        if not q:
            dots = '<span class="more">lane clear ✓</span>'
        out += f'''<div class="lane" style="border-top:3px solid {cat["color"]}">
<div class="lane-h"><span class="lane-name"><span class="dot" style="background:{cat["color"]}"></span>{cat["name"]}</span>
<span class="lane-n" style="color:{cat["color"]}">{len(q)}</span></div>
<div class="lane-chips"><span class="chip" style="color:{wcol}">≈ {pr:.1f} min wait</span>
<span class="chip">{c} counters</span><span class="chip">oldest {longest:.0f}m</span></div>
<div class="dots">{dots}</div></div>'''
    return out + "</div>"

def counters_html(sim):
    out = '<div class="ctr-grid">'
    for ct in sim["counters"]:
        cat = CAT_BY[ct["cat"]]
        if ct["status"] == "idle":
            st_col, st_txt = WARN, "IDLE"
            tk, pct = "awaiting token", 0
        elif ct["status"] == "closing":
            st_col, st_txt = RED, "CLOSING"
            tk = ct["cust"]["tk"] if ct["cust"] else "—"
            pct = int(100 * (1 - ct["remaining"] / max(ct["total"], 0.1)))
        else:
            st_col, st_txt = GREEN, "SERVING"
            tk = ct["cust"]["tk"] if ct["cust"] else "—"
            pct = int(100 * (1 - ct["remaining"] / max(ct["total"], 0.1)))
        util = min(100.0, 100.0 * ct["busy_min"] / max(sim["t"], 1.0))
        out += f'''<div class="ctr" style="--cc:{cat["color"]}">
<div class="ctr-h"><span class="ctr-id" style="color:{cat["color"]}">{ct["id"]}</span>
<span class="ctr-st" style="background:{st_col}22;color:{st_col}">{st_txt}</span></div>
<div class="ctr-tk">{tk} · {cat["short"]}</div>
<div class="bar"><i style="width:{pct}%;background:linear-gradient(90deg,{cat["color"]},#ffffff55)"></i></div>
<div class="ctr-f"><span>{ct["served"]} served</span><span>{util:.0f}% util</span></div></div>'''
    if not sim["counters"]:
        out += '<div class="card"><p>No counters open — raise staffing in the control deck.</p></div>'
    return out + "</div>"

def events_html(sim):
    items = ""
    for ev in list(sim["events"])[:9]:
        items += f'<li style="--ec:{TONE[ev["tone"]]}"><time>{fmt_clock(ev["t"])}</time>{ev["text"]}</li>'
    return f'<div class="feed"><ul>{items}</ul></div>'

def vision_panel_html(sim, p):
    vc, sc = sim["vision"], people_count(sim)
    d = vc - sc
    dcol = GREEN if abs(d) <= 1 else WARN
    renderer = "OpenCV · Gaussian" if HAS_CV2 else "NumPy · pixelate"
    priv = min(100, int(100 * p["blur"] / 28))
    return f'''<div class="vision">
<div class="kpi-label">ANONYMOUS VISION COUNT</div>
<div class="vision-n">{vc}</div>
<div style="margin:10px 0 4px">
<div class="vrow"><span>Ticket-system count</span><b>{sc}</b></div>
<div class="vrow"><span>Estimation delta</span><b style="color:{dcol}">{d:+d} person</b></div>
<div class="vrow"><span>Anonymization</span><b>{renderer} · {p["blur"]}px</b></div>
<div class="vrow"><span>Privacy strength</span><b style="color:{GREEN}">{priv}%</b></div>
<div class="vrow"><span>Frames processed</span><b>{sim["frames"]:,}</b></div>
<div class="vrow"><span>Pipeline</span><b>on-device · 24 fps</b></div>
</div>
<div class="priv-list">
<div><span>✓</span>No facial recognition — ever</div>
<div><span>✓</span>Silhouettes blurred before counting</div>
<div><span>✓</span>Ephemeral tokens, zero PII stored</div>
<div><span>✓</span>Only aggregates leave the branch</div>
</div></div>'''

# ----------------------------------------------------------------------------
# Plotly figures — shared dark banking theme
# ----------------------------------------------------------------------------
def base_fig(height=260, title=None):
    fig = go.Figure()
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, system-ui", color="#c9d6ea", size=11),
        margin=dict(l=8, r=8, t=34 if title else 12, b=8), height=height,
        title=dict(text=title, font=dict(size=13, color="#e9effc", family="Sora")),
        legend=dict(orientation="h", y=1.14, x=0, font=dict(size=10)),
        hoverlabel=dict(bgcolor="#101d33", bordercolor="#2a3d5c", font=dict(color="#e9effc")),
        xaxis=dict(gridcolor="rgba(122,150,200,0.10)", zeroline=False),
        yaxis=dict(gridcolor="rgba(122,150,200,0.10)", zeroline=False))
    return fig

def live_fig(sim):
    hist = list(sim["history"])
    df = pd.DataFrame(hist)
    fig = base_fig(268, "Queue pressure & waiting time — live")
    x = [fmt_clock(t) for t in df["t"]]
    fig.add_trace(go.Scatter(x=x, y=df["q"], name="People in queue", mode="lines",
                             line=dict(color=VIOLET, width=2), fill="tozeroy",
                             fillcolor="rgba(139,123,255,0.16)"))
    fig.add_trace(go.Scatter(x=x, y=df["wait"], name="Actual avg wait (min)", yaxis="y2",
                             mode="lines", line=dict(color=AMBER, width=2.5)))
    fig.add_trace(go.Scatter(x=x, y=df["pred"], name="Predicted wait (min)", yaxis="y2",
                             mode="lines", line=dict(color=BLUE, width=1.8, dash="dash")))
    fig.update_layout(yaxis=dict(title="people", gridcolor="rgba(122,150,200,0.10)"),
                      yaxis2=dict(title="minutes", overlaying="y", side="right",
                                  showgrid=False, color=AMBER))
    return fig

def throughput_fig(df):
    fig = base_fig(258, "Throughput by service category · 30-min bins")
    d = df.copy()
    d["bin"] = (d["t"] // 30) * 30
    g = d.groupby(["bin", "cat"]).size().unstack(fill_value=0)
    for cat in CATS:
        if cat["key"] in g.columns:
            fig.add_trace(go.Bar(x=[fmt_clock(b) for b in g.index], y=g[cat["key"]],
                                 name=cat["short"], marker_color=cat["color"]))
    fig.update_layout(barmode="stack", bargap=0.35)
    return fig

def hist_fig(df):
    fig = base_fig(258, "Wait-time distribution by category")
    for cat in CATS:
        sub = df[df["cat"] == cat["key"]]
        if len(sub):
            fig.add_trace(go.Histogram(x=sub["wait"], name=cat["short"], nbinsx=16,
                                       marker_color=cat["color"], opacity=0.68))
    fig.update_layout(barmode="overlay", xaxis_title="minutes waited", yaxis_title="customers")
    return fig

def util_fig(sim):
    fig = base_fig(258, "Counter workload · utilization today")
    cts = sorted(sim["counters"], key=lambda c: c["busy_min"], reverse=True)
    ids = [c["id"] for c in cts]
    vals = [min(100, 100 * c["busy_min"] / max(sim["t"], 1)) for c in cts]
    cols = [CAT_BY[c["cat"]]["color"] for c in cts]
    fig.add_trace(go.Bar(y=ids, x=vals, orientation="h", marker_color=cols,
                         text=[f"{v:.0f}% · {c['served']} served" for v, c in zip(vals, cts)],
                         textposition="auto", textfont=dict(color="#0a1120", size=10)))
    fig.update_layout(yaxis=dict(autorange="reversed", gridcolor="rgba(0,0,0,0)"),
                      xaxis=dict(range=[0, 108], title="% busy"), showlegend=False)
    return fig

def sla_fig(df, sim):
    good = int((df["wait"] <= 5).sum())
    mid = int(((df["wait"] > 5) & (df["wait"] <= 10).sum()) if False else ((df["wait"] > 5) & (df["wait"] <= 10)).sum())
    bad = int((df["wait"] > 10).sum())
    fig = base_fig(258, "Service-level compliance")
    fig.add_trace(go.Pie(labels=["≤ 5 min", "5–10 min", "> 10 min"], values=[good, mid, bad],
                         hole=0.62, sort=False, marker=dict(colors=[GREEN, WARN, RED],
                         line=dict(color="#0d1830", width=2)),
                         textinfo="label+percent", textfont=dict(size=10)))
    fig.add_annotation(text=f"{len(df)}<br>served", x=0.5, y=0.5, showarrow=False,
                       font=dict(size=15, color="#e9effc", family="JetBrains Mono"))
    fig.update_layout(showlegend=False)
    return fig

def scatter_fig(df):
    fig = base_fig(300, "Prediction diagnostics · predicted vs actual wait")
    for cat in CATS:
        sub = df[df["cat"] == cat["key"]]
        if len(sub):
            fig.add_trace(go.Scatter(x=sub["pred"], y=sub["wait"], mode="markers", name=cat["short"],
                                     marker=dict(color=cat["color"], size=6, opacity=0.7,
                                                 line=dict(color="#0d1830", width=1))))
    mx = float(max(df["pred"].max(), df["wait"].max(), 5)) + 2
    fig.add_shape(type="line", x0=0, y0=0, x1=mx, y1=mx,
                  line=dict(color="#8ea6c8", dash="dot", width=1.5))
    fig.update_layout(xaxis=dict(title="predicted (min)", range=[0, mx], gridcolor="rgba(122,150,200,0.10)"),
                      yaxis=dict(title="actual (min)", range=[0, mx], gridcolor="rgba(122,150,200,0.10)"))
    return fig

def forecast_fig(sim, p):
    hours = sorted(PROFILE)
    cur_h = min(16, 9 + int(sim["t"] // 60))
    obs = [sim["arr_hour"][h] for h in hours]
    exp_so_far = sum(PROFILE[h] * p["arrival"] for h in hours if h < cur_h) + \
        PROFILE[cur_h] * p["arrival"] * ((sim["t"] % 60) / 60.0)
    obs_so_far = sum(sim["arr_hour"][h] for h in hours if h <= cur_h)
    scale = float(np.clip(obs_so_far / exp_so_far, 0.6, 1.8)) if exp_so_far > 3 else 1.0
    fc = [PROFILE[h] * p["arrival"] * scale if h > cur_h else 0 for h in hours]
    alloc, _, _ = recommend(sim, p)
    demand_now = {c["key"]: 0 for c in CATS}
    waits = []
    for h in hours:
        lam = (sim["arr_hour"][h] if h <= cur_h else PROFILE[h] * p["arrival"] * scale)
        tot_w, tot_n = 0.0, 0.0
        for c in CATS:
            dem = lam * c["mix"] * c["svc"] * p["service"]
            demand_now[c["key"]] = dem
            n = p["alloc"][c["key"]]
            m = c["svc"] * p["service"]
            if n <= 0:
                w = 40.0
            else:
                rho = min(0.95, dem / (60.0 * n))
                w = m * (1 + 1.1 * rho / max(0.06, 1 - rho))
            tot_w += w * c["mix"]
            tot_n += c["mix"]
        waits.append(tot_w / max(tot_n, 0.01))
    fig = base_fig(292, "Peak-hour forecast · arrivals & modeled wait (current staffing)")
    fig.add_trace(go.Bar(x=hours, y=obs, name="Observed arrivals", marker_color=AMBER,
                         width=0.38, offset=-0.4))
    fig.add_trace(go.Bar(x=hours, y=fc, name="Forecast arrivals", width=0.38, offset=0.02,
                         marker=dict(color="rgba(63,182,255,0.35)",
                                     pattern=dict(shape="/", fgcolor=BLUE, solidity=0.3),
                                     line=dict(color=BLUE, width=1.5))))
    fig.add_trace(go.Scatter(x=hours, y=waits, name="Modeled wait (min)", yaxis="y2",
                             mode="lines+markers", line=dict(color=MAGENTA, width=2.2, dash="dash"),
                             marker=dict(size=6)))
    fut = [(h, PROFILE[h]) for h in hours if h > cur_h]
    if fut:
        top = sorted(fut, key=lambda x: -x[1])[:2]
        for h, _ in top:
            fig.add_vrect(x0=h - 0.48, x1=h + 0.48, fillcolor="rgba(255,93,143,0.08)",
                          line_color="rgba(255,93,143,0.35)", line_width=1)
    fig.update_layout(barmode="overlay",
                      xaxis=dict(tickvals=hours, ticktext=[f"{h:02d}:00" for h in hours],
                                 gridcolor="rgba(122,150,200,0.10)"),
                      yaxis=dict(title="arrivals / hour", gridcolor="rgba(122,150,200,0.10)"),
                      yaxis2=dict(title="minutes", overlaying="y", side="right", showgrid=False, color=MAGENTA))
    return fig, scale, cur_h

def heatmap_fig(sim):
    wk = sim["week"]
    fig = base_fig(252, "Seeded trading week · arrivals heat (Mon–Sat)")
    fig.add_trace(go.Heatmap(z=wk["z"], x=[f"{h:02d}:00" for h in wk["hours"]], y=wk["days"],
                             colorscale=[[0, "#0d1830"], [0.45, "#1f4d8f"], [0.72, "#f5b942"], [1, "#ff5d8f"]],
                             showscale=False, xgap=3, ygap=3,
                             hovertemplate="%{y} %{x} → %{z} arrivals<extra></extra>"))
    fig.update_layout(yaxis=dict(autorange="reversed", gridcolor="rgba(0,0,0,0)"),
                      xaxis=dict(gridcolor="rgba(0,0,0,0)"))
    return fig

# ----------------------------------------------------------------------------
# Live fragments (auto-ticking; simulation keeps running across all tabs)
# ----------------------------------------------------------------------------
@st.fragment(run_every=1.0)
def engine_fragment():
    sim = ss.sim
    p = read_params()
    if sim["running"] and not sim["complete"]:
        advance(sim, p["speed"], p)
        sim["vision"] = max(0, people_count(sim) + int(sim["rng"].integers(-1, 2)))
        if p["auto"] and 10 < sim["t"] < 465 and sim["t"] - sim["last_rebalance"] >= 15:
            alloc, _, _ = recommend(sim, p)
            sim["last_rebalance"] = sim["t"]
            if alloc != p["alloc"]:
                ss.pending = {f"p_{k}": v for k, v in alloc.items()}
                log_event(sim, "vip", "Auto-balance shifted counters → " +
                          " · ".join(f"{CAT_BY[k]['short']} {v}" for k, v in alloc.items()))
                st.rerun(scope="app")
    c = st.columns([1.9, 1, 1, 1, 1, 1.15])
    with c[0]:
        st.markdown(clock_html(sim, p), unsafe_allow_html=True)
    with c[1]:
        lbl = "⏸ Pause" if sim["running"] else "▶ Resume"
        if st.button(lbl, key="btn_pause", type="primary", disabled=sim["complete"]):
            sim["running"] = not sim["running"]
            log_event(sim, "info", "Simulation " + ("resumed" if sim["running"] else "paused"))
    with c[2]:
        if st.button("⚡ Lunch rush", key="btn_rush", disabled=sim["complete"] or sim["t"] > 465):
            sim["burst_until"] = sim["t"] + 12
            log_event(sim, "warn", "Rush injected — arrivals ×2.6 for the next 12 minutes")
    with c[3]:
        if st.button("⏭ Skip +1h", key="btn_skip", disabled=sim["complete"]):
            advance(sim, 60, p)
            sim["last_rebalance"] = sim["t"]
            log_event(sim, "info", f"Time skip → {fmt_clock(sim['t'])}")
    with c[4]:
        df = pd.DataFrame(sim["records"]) if sim["records"] else \
            pd.DataFrame([dict(t=0, cat="-", wait=0, pred=0, svc=0, tk="-")])
        st.download_button("⬇ Export CSV", df.to_csv(index=False).encode(),
                           f"meridian_ops_day{sim['day']}.csv", "text/csv", key="btn_csv")
    with c[5]:
        if sim["complete"]:
            if st.button("🌅 Next day", key="btn_next", type="primary"):
                ss.sim = build_day(p["seed"], sim["day"] + 1, p, warm=45, keep=keep_of(sim))
                sim = ss.sim
        else:
            st.markdown(f'''<div class="mini-stat"><span>anon tokens issued <b>{sim["anon_seq"]}</b></span>
<span>frames analysed <b>{sim["frames"]:,}</b></span></div>''', unsafe_allow_html=True)
    if sim["complete"]:
        acc = list(sim["acc"])
        hit = 100.0 * np.mean([a[2] for a in acc]) if acc else 0.0
        avg_w = np.mean([r["wait"] for r in sim["records"]]) if sim["records"] else 0.0
        st.markdown(f'''<div class="banner">🌇 <b>Day {sim["day"]} complete.</b>
{sim["served_cum"]} customers served · average wait {avg_w:.1f} min · prediction accuracy {hit:.0f}% ·
{sim["abandoned"]} walk-aways. Press <b>Next day</b> — the orchestrator carries its learned service memory forward.</div>''',
                    unsafe_allow_html=True)
    st.markdown(kpi_html(sim, p), unsafe_allow_html=True)

@st.fragment(run_every=1.0)
def live_fragment():
    sim = ss.sim
    p = read_params()
    st.markdown('<div class="sec">Anonymous vision feed <small>· silhouettes only · nothing identifiable is captured</small></div>',
                unsafe_allow_html=True)
    c = st.columns([2.15, 1])
    with c[0]:
        if p["camera"]:
            frame = render_frame(sim, p)
            sim["frames"] += 24
            st.image(frame, use_container_width=True)
            st.caption("Synthetic CAM-01 · OpenCV anonymization pipeline · amber rings = premium tokens · "
                       "counts are cross-checked against the ticket system every tick.")
        else:
            st.markdown('''<div class="card" style="text-align:center;padding:44px">
<h4>🔒 Privacy shutter engaged</h4><p>Camera processing is fully disabled. Queue estimation falls back to
anonymous ticket telemetry — orchestration continues uninterrupted.</p></div>''', unsafe_allow_html=True)
    with c[1]:
        st.markdown(vision_panel_html(sim, p), unsafe_allow_html=True)
    st.markdown('<div class="sec">Queue lanes <small>· length estimation & live wait prediction per category</small></div>',
                unsafe_allow_html=True)
    st.markdown(lanes_html(sim, p), unsafe_allow_html=True)
    c = st.columns([1.55, 1])
    with c[0]:
        st.markdown('<div class="sec">Counter workload</div>', unsafe_allow_html=True)
        st.markdown(counters_html(sim), unsafe_allow_html=True)
    with c[1]:
        st.markdown('<div class="sec">Operations feed</div>', unsafe_allow_html=True)
        st.markdown(events_html(sim), unsafe_allow_html=True)
    st.plotly_chart(live_fig(sim), width="stretch",
                    config={"displayModeBar": False}, key="fig_live")

@st.fragment(run_every=2.0)
def analytics_fragment():
    sim = ss.sim
    if not sim["records"]:
        st.info("Analytics warm up as the first customers complete service — the simulation is already running.")
        return
    df = pd.DataFrame(sim["records"])
    sla = 100.0 * (df["wait"] <= 8).mean()
    denom = sim["served_cum"] + sim["abandoned"]
    abr = 100.0 * sim["abandoned"] / denom if denom else 0.0
    peak_q = max(h["q"] for h in sim["history"]) if sim["history"] else 0
    longest = df["wait"].max()
    busiest = max(sim["counters"], key=lambda c: c["served"])["id"] if sim["counters"] else "—"
    acc = list(sim["acc"])
    mae = float(np.mean([a[0] for a in acc])) if acc else 0.0
    st.markdown(f'''<div class="lane-chips" style="margin:4px 0 12px">
<span class="chip" style="color:{GREEN}">SLA ≤8 min · {sla:.0f}%</span>
<span class="chip" style="color:{RED if abr > 8 else TEAL}">walk-away rate · {abr:.1f}%</span>
<span class="chip" style="color:{VIOLET}">peak queue today · {peak_q}</span>
<span class="chip" style="color:{WARN}">longest wait · {longest:.1f}m</span>
<span class="chip" style="color:{AMBER}">busiest counter · {busiest}</span>
<span class="chip" style="color:{BLUE}">prediction MAE · {mae:.1f}m</span></div>''', unsafe_allow_html=True)
    c = st.columns(2)
    with c[0]:
        st.plotly_chart(throughput_fig(df), width="stretch", config={"displayModeBar": False}, key="fig_tp")
        st.plotly_chart(util_fig(sim), width="stretch", config={"displayModeBar": False}, key="fig_util")
    with c[1]:
        st.plotly_chart(hist_fig(df), width="stretch", config={"displayModeBar": False}, key="fig_hist")
        st.plotly_chart(sla_fig(df, sim), width="stretch", config={"displayModeBar": False}, key="fig_sla")
    with st.expander("🎯 Prediction diagnostics — predicted vs actual, per customer"):
        st.plotly_chart(scatter_fig(df), width="stretch", config={"displayModeBar": False}, key="fig_sc")
        st.caption("Points on the dotted diagonal are perfect predictions. Switch the model in the control deck "
                   "(Hybrid → Seasonal) and watch the cloud widen — then switch back and watch it tighten.")

@st.fragment(run_every=2.0)
def forecast_fragment():
    sim = ss.sim
    p = read_params()
    fig, scale, cur_h = forecast_fig(sim, p)
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False}, key="fig_fc")
    alloc, demand, hour = recommend(sim, p)
    fut = [(h, PROFILE[h] * p["arrival"] * scale) for h in sorted(PROFILE) if h > cur_h]
    c = st.columns([1.5, 1])
    with c[0]:
        rows = ""
        tot_now, tot_new, wsum = 0.0, 0.0, 0.0
        for cat in CATS:
            k = cat["key"]
            cur = p["alloc"][k]
            new = alloc[k]
            w0 = est_wait(sim, p, k, cur, demand)
            w1 = est_wait(sim, p, k, new, demand)
            mix = cat["mix"]
            tot_now += w0 * mix
            tot_new += w1 * mix
            wsum += mix
            d = new - cur
            dcol = GREEN if d > 0 else (RED if d < 0 else MUTED)
            dtxt = f"{d:+d}" if d else "—"
            wcol = GREEN if w1 <= 8 else (WARN if w1 <= 15 else RED)
            rows += f'''<tr><td><span class="dot" style="background:{cat["color"]};margin-right:7px"></span>{cat["name"]}</td>
<td class="tc">{cur}</td><td class="tc" style="color:{dcol}">{new} ({dtxt})</td>
<td>{w0:.1f}m → <b style="color:{wcol}">{w1:.1f}m</b></td></tr>'''
        imp = 100.0 * (tot_now - tot_new) / max(tot_now, 0.1)
        st.markdown(f'''<div class="card"><h4>🤖 Staff allocation recommendation · {hour:02d}:00 window</h4>
<table class="tbl"><tr><th>Category</th><th>Now</th><th>Recommended</th><th>Modeled wait</th></tr>{rows}</table>
<p style="margin-top:9px">Weighted wait improvement: <b style="color:{GREEN}">{imp:.0f}%</b> ·
same headcount, smarter placement. Busy counters finish their current customer before moving.</p></div>''',
                    unsafe_allow_html=True)
        if st.button("✅ Apply recommendation", type="primary", key="btn_apply",
                     disabled=(alloc == p["alloc"] or sum(alloc.values()) == 0)):
            ss.pending = {f"p_{k}": v for k, v in alloc.items()}
            log_event(sim, "vip", "Staff reallocated → " +
                      " · ".join(f"{CAT_BY[k]['short']} {v}" for k, v in alloc.items()))
            st.rerun(scope="app")
        if p["auto"]:
            nxt = max(0.0, 15 - (sim["t"] - sim["last_rebalance"]))
            st.caption(f"Auto-balance is ON — next automatic rebalance in ~{nxt:.0f} sim-minutes.")
        else:
            st.caption("Tip: enable **Auto-balance** in the control deck to let the orchestrator rebalance every 15 minutes.")
    with c[1]:
        if fut:
            ph, pl = max(fut, key=lambda x: x[1])
            peak_alloc, _, _ = recommend(sim, p, hour=ph)
            need = sum(peak_alloc.values())
            now_n = sum(p["alloc"].values())
            delta = need - now_n
            advice = f"add {delta} counter(s)" if delta > 0 else "current headcount suffices"
            st.markdown(f'''<div class="card" style="border-color:rgba(255,93,143,.4)">
<h4 style="color:{MAGENTA}">🔮 Next peak · {ph:02d}:00–{ph + 1:02d}:00</h4>
<p>Expected <b style="color:{TEXT}">{pl:.0f} arrivals/hour</b> (today-adjusted ×{scale:.2f}).<br>
Peak-optimal placement: {" · ".join(f"{CAT_BY[k]['short']} {v}" for k, v in peak_alloc.items())}.<br>
Versus current staffing: <b style="color:{AMBER}">{advice}</b>.</p></div>''', unsafe_allow_html=True)
        else:
            st.markdown(f'''<div class="card"><h4>🌇 Final hour</h4><p>No further peaks today —
the orchestrator is draining queues toward the 17:00 close.</p></div>''', unsafe_allow_html=True)
        st.plotly_chart(heatmap_fig(sim), width="stretch", config={"displayModeBar": False}, key="fig_hm")

# ----------------------------------------------------------------------------
# Static content — Demo Studio & Privacy / Architecture
# ----------------------------------------------------------------------------
def demo_studio_tab():
    st.markdown('<div class="sec">Cinematic demonstration plan <small>· “The Invisible Line” · 90-second film</small></div>',
                unsafe_allow_html=True)
    shots = [
        ("00:00–00:07", "Cold open · slow aerial over a dusk branch exterior", "“Every branch has a line that nobody designed.”", "Brand mark fades in"),
        ("00:07–00:15", "Overhead lobby · anonymized silhouettes bloom into amber dots", "“We count people — never identities.”", "Vision count ticks upward"),
        ("00:15–00:26", "Macro dolly across counter LEDs flipping idle → serving", "“Seven counters. Four needs. One orchestrator.”", "Utilization bars fill"),
        ("00:26–00:38", "Split screen · lunch rush swells the Loans lane at 13:00", "“The lunch rush — predicted an hour ago.”", "Forecast chart, peak band glows"),
        ("00:38–00:50", "Whip-pan to the recommendation card · a hand taps Apply", "“Two counters glide from Cash to Loans.”", "Staffing table animates the shift"),
        ("00:50–01:02", "Time-lapse wall clock · the wait curve visibly bends down", "“Average wait: eleven minutes… to four.”", "KPI delta arrows flip green"),
        ("01:02–01:14", "Close-up on the privacy badge · blur slider sweeps to max", "“No faces. No names. No footage leaves the branch.”", "Privacy strength reaches 100%"),
        ("01:14–01:24", "Analytics montage · throughput, SLA donut, weekly heatmap", "“Every shift becomes a smarter forecast.”", "Three charts cut on the beat"),
        ("01:24–01:30", "End card · Meridian Queue Orchestrator wordmark", "“Shorter lines. Zero identities. Book a pilot.”", "CTA + URL"),
    ]
    rows = "".join(f'<tr><td class="tc">{t}</td><td>{v}</td><td><i style="color:#c9d6ea">{n}</i></td><td>{m}</td></tr>'
                   for t, v, n, m in shots)
    st.markdown(f'''<div class="card"><table class="tbl">
<tr><th>Timecode</th><th>Shot</th><th>Narration</th><th>On-screen proof</th></tr>{rows}</table>
<div class="quote">Score: warm analog pads under a ticking percussion of token chimes — every sound maps to a visible event.
Grade: deep sapphire shadows, amber practicals, magenta only for peaks and alerts.</div></div>''', unsafe_allow_html=True)

    st.markdown('<div class="sec">Technical demonstration plan <small>· 8 steps · every claim verified live on screen</small></div>',
                unsafe_allow_html=True)
    steps = [
        ("Launch & auto-population", "Run `streamlit run app.py`. No setup, no keys.",
         "Console opens mid-morning (~10:40) already live: ~50 tokens served, KPIs and sparklines populated, camera feed moving.", "Zero blank states"),
        ("Anonymous counting proof", "Point at CAM-01 and the vision panel. Sweep the privacy blur slider 0 → 28.",
         "Silhouettes become unrecognizable blobs while the count stays stable; vision-vs-system delta stays within ±1.", "No biometrics anywhere"),
        ("Stress the queue", "Drag Arrival intensity to ×2.0. Watch the Loans lane and the live chart.",
         "Queue area climbs within seconds; predicted wait (dashed blue) tracks the actual wait (amber).", "Queue-length estimation live"),
        ("Break the predictor, then fix it", "Switch model to Seasonal baseline, wait ~30s, switch back to Hybrid.",
         "Accuracy KPI dips as the naive model misses the surge, then recovers; diagnostics scatter tightens back to the diagonal.", "Measured ±2-min hit rate + MAE"),
        ("Inject a lunch rush", "Press ⚡ Lunch rush.",
         "RUSH badge appears, arrivals ×2.6 for 12 sim-minutes, walk-away events enter the feed if patience is exceeded.", "Immediate visible cause → effect"),
        ("Orchestrate staff", "Open Forecast & Staffing → Apply recommendation (or enable Auto-balance).",
         "Counters migrate to Loans; busy counters finish gracefully (CLOSING state); modeled wait improvement is quoted and then realized.", "One-click optimization"),
        ("Verify the forecast", "Press ⏭ Skip +1h toward 13:00 and 16:00.",
         "Observed bars land inside the hatched forecast bars; shaded peak windows match the busiest lanes.", "Peak-hour forecasting accuracy"),
        ("Export & replay", "Press ⬇ Export CSV, then ride the day to 17:00 close and press 🌅 Next day.",
         "Per-customer wait/prediction CSV downloads; day-complete banner summarizes; next day starts with learned service memory.", "Full operational loop, repeatably"),
    ]
    cards = "".join(f'''<div class="card"><h4><span class="step-n">{i:02d}</span>{t}</h4>
<p><b style="color:{AMBER}">Action</b> — {a}<br><b style="color:{TEAL}">Expected</b> — {e}<br>
<b style="color:{MAGENTA}">Proof</b> — {pr}</p></div>''' for i, (t, a, e, pr) in enumerate(steps, 1))
    st.markdown(f'<div class="grid2">{cards}</div>', unsafe_allow_html=True)
    st.markdown(f'''<div class="card"><h4>🎥 Capture & fallback notes</h4>
<p>Record at 1080p with the sidebar visible (it is the story of control). Pause with ⏸ for clean stills — the frame freezes without flicker.
If OpenCV is unavailable the app auto-falls back to a NumPy pixelation renderer and says so in the vision panel; the demo never breaks.
All randomness is seeded — set the same seed to replay an identical branch day for A/B comparisons.</p></div>''', unsafe_allow_html=True)

def privacy_tab():
    st.markdown('<div class="sec">Privacy guarantees <small>· enforced by construction, not by policy</small></div>',
                unsafe_allow_html=True)
    guarantees = [
        ("🚫", "No facial recognition", "The vision stage detects and counts blurred silhouettes. No embeddings, no templates, no identity matching exists in the code path."),
        ("🌫", "Anonymize before count", "Gaussian blur (or pixelation fallback) is applied to the people layer before any counting logic runs. Raw frames are never persisted."),
        ("🎟", "Ephemeral tokens", "Customers exist only as sequential tokens (T-217, L-304). Tokens expire at service completion; nothing links a token to a person."),
        ("📦", "Aggregates only", "Storage holds counts, waits and utilization — never images, trajectories or personal data. GDPR-friendly by design."),
        ("🏠", "On-device processing", "Counting happens at the branch edge. Only anonymized aggregates would sync upstream in the production blueprint."),
        ("🧪", "Synthetic by default", "This console runs a fully synthetic branch — the camera feed itself is generated. Not one real customer appears anywhere."),
    ]
    cards = "".join(f'<div class="card"><h4>{i} {t}</h4><p>{d}</p></div>' for i, t, d in guarantees)
    st.markdown(f'<div class="grid3">{cards}</div>', unsafe_allow_html=True)

    st.markdown('<div class="sec">Processing pipeline</div>', unsafe_allow_html=True)
    st.markdown('''<div class="flow">
<div class="fbox"><b>📷 Synthetic CAM</b>silhouette frames</div><div class="farrow">➜</div>
<div class="fbox"><b>🌫 OpenCV blur</b>anonymize first</div><div class="farrow">➜</div>
<div class="fbox"><b>👥 Blob counter</b>anonymous count</div><div class="farrow">➜</div>
<div class="fbox"><b>📏 Queue estimator</b>vision × tickets</div><div class="farrow">➜</div>
<div class="fbox"><b>⏱ Predictor</b>hybrid wait model</div><div class="farrow">➜</div>
<div class="fbox"><b>🤖 Orchestrator</b>staff placement</div><div class="farrow">➜</div>
<div class="fbox"><b>📊 Console</b>live dashboard</div></div>''', unsafe_allow_html=True)

    with st.expander("🧮 Method — the math the dashboard actually runs"):
        st.latex(r"\text{arrivals}_k \sim \mathrm{Poisson}\big(\lambda_h \cdot m_k \cdot \mu_{\text{arrival}} \cdot \Delta t / 60\big)")
        st.latex(r"S_k \sim \mathrm{LogNormal}\big(\ln(\bar{s}_k \mu_{\text{svc}}) - \tfrac{\sigma^2}{2},\; \sigma{=}0.45\big)")
        st.latex(r"\widehat{W}^{\,\text{queue}}_k = \frac{\bar{s}_k\,\mu_{\text{svc}}\,(Q_k + 0.6)}{c_k}")
        st.latex(r"\widehat{W}^{\,\text{hybrid}}_k = 0.55\,\widehat{W}^{\,\text{queue}}_k + 0.45\,\mathrm{EWMA}_k,\quad \alpha = 0.25")
        st.latex(r"\text{accuracy} = \frac{1}{n}\sum \mathbb{1}\big[\,|\widehat{W} - W| \le 2\ \text{min}\,\big],\qquad \mathrm{MAE} = \frac{1}{n}\sum |\widehat{W} - W|")
        st.caption("Staffing uses greedy marginal-load placement: guarantee one counter per open category, "
                   "then assign each remaining counter to the category with the highest demand-per-counter, "
                   "with an Erlang-C-inspired congestion factor ρ/(1−ρ) shaping the quoted wait improvement.")

    st.markdown('<div class="sec">Production blueprint <small>· this single-file Streamlit app is the executable reference of the full stack</small></div>',
                unsafe_allow_html=True)
    with st.expander("⚡ FastAPI — service surface"):
        st.code('''# production mapping of this reference app
POST /v1/edge/counts        # branch edge pushes anonymous counts (no images)
GET  /v1/branches/{id}/live # queue lengths, waits, counter states  -> Live Ops tab
GET  /v1/branches/{id}/forecast?horizon=8h   # peak-hour forecast   -> Forecast tab
POST /v1/branches/{id}/rebalance             # apply staff recommendation
GET  /v1/analytics/sla?window=7d             # operational analytics -> Analytics tab
WS   /v1/branches/{id}/stream                # 1 Hz live push (fragments here)''', language="python")
    with st.expander("🗄 PostgreSQL — aggregate-only schema"):
        st.code('''CREATE TABLE branch_tick (         -- aggregates only, zero PII
  branch_id   UUID NOT NULL,
  ts          TIMESTAMPTZ NOT NULL,
  category    TEXT NOT NULL,        -- cash | accounts | loans | fx
  queue_len   INT  NOT NULL,
  vision_cnt  INT  NOT NULL,
  pred_wait_s INT  NOT NULL,
  PRIMARY KEY (branch_id, ts, category)
);
CREATE TABLE service_event (
  token       TEXT NOT NULL,        -- ephemeral, expires at completion
  category    TEXT NOT NULL,
  waited_s    INT  NOT NULL,
  predicted_s INT  NOT NULL,
  served_s    INT  NOT NULL,
  finished_at TIMESTAMPTZ NOT NULL
);  -- no customer_id column exists, by design''', language="sql")
    with st.expander("⚛ React — dashboard component map"):
        st.code('''<OpsConsole>            // this Streamlit console, 1:1
  <ControlDeck/>        // sidebar: arrivals, service, staffing, model, privacy
  <KpiStrip/>           // wait · queue · throughput · accuracy · load · walk-aways
  <AnonCameraFeed/>     // blurred silhouette stream + vision/system delta
  <QueueLanes/> <CounterGrid/> <EventFeed/>
  <AnalyticsPanel/>     // throughput, distributions, SLA, utilization
  <ForecastStaffing/>   // peak forecast + one-click rebalance
</OpsConsole>''', language="tsx")
    with st.expander("👁 OpenCV — anonymization-first counting"):
        st.code('''frame = capture()                  # stays on the edge device
people = segment_silhouettes(frame)
people = cv2.GaussianBlur(people, (k, k), 0)   # BEFORE any counting
count  = count_blobs(people)                   # anonymous integer only
publish({"queue_len": count, "ts": now()})     # aggregate leaves; frame dies
# no detectMultiScale on faces, no embeddings, no re-ID — ever''', language="python")

# ----------------------------------------------------------------------------
# Sidebar control deck (permanent, live) & header
# ----------------------------------------------------------------------------
def build_sidebar():
    with st.sidebar:
        st.markdown('''<div style="display:flex;align-items:center;gap:10px;margin-bottom:2px">
<svg width="30" height="30" viewBox="0 0 34 34"><defs><linearGradient id="sg" x1="0" y1="0" x2="1" y2="1">
<stop offset="0" stop-color="#f5b942"/><stop offset="1" stop-color="#ff5d8f"/></linearGradient></defs>
<path d="M17 2 L32 17 L17 32 L2 17 Z" fill="none" stroke="url(#sg)" stroke-width="2.4"/>
<polyline points="10,23 10,12 17,19 24,12 24,23" fill="none" stroke="#f5b942" stroke-width="2.2"
stroke-linecap="round" stroke-linejoin="round"/></svg>
<div><b style="font-family:Sora;font-size:14px">CONTROL DECK</b>
<div style="font-size:10.5px;color:#8ea6c8">every move applies within one tick</div></div></div>''',
                    unsafe_allow_html=True)
        st.markdown('<div class="side-h">Scenario</div>', unsafe_allow_html=True)
        st.slider("Arrival intensity ×", 0.4, 2.5, step=0.05, key="p_arrival",
                  help="Scales the hour-by-hour Poisson arrival profile of the whole branch.")
        st.slider("Service time ×", 0.6, 1.8, step=0.05, key="p_service",
                  help="Scales mean lognormal service duration in every category.")
        st.selectbox("Simulation speed", list(SPEEDS.keys()), key="p_speed")
        st.markdown('<div class="side-h">Staffing · counters per desk</div>', unsafe_allow_html=True)
        for cat, key in zip(CATS, ["p_cash", "p_accounts", "p_loans", "p_fx"]):
            st.markdown(f'<div class="ctl-label"><i style="background:{cat["color"]}"></i>{cat["name"]}</div>',
                        unsafe_allow_html=True)
            st.slider(cat["name"], 0, 6, key=key, label_visibility="collapsed")
        st.toggle("🤖 Auto-balance every 15 min", key="p_auto",
                  help="The orchestrator applies its own staffing recommendation automatically.")
        st.markdown('<div class="side-h">Routing & prediction</div>', unsafe_allow_html=True)
        st.toggle("⭐ Priority routing (premium tokens)", key="p_priority")
        st.selectbox("Wait-time prediction model", list(MODELS.keys()), key="p_model")
        st.markdown('<div class="side-h">Vision & privacy</div>', unsafe_allow_html=True)
        st.toggle("📷 Anonymous camera feed", key="p_camera")
        st.slider("Privacy blur (px)", 0, 28, step=2, key="p_blur",
                  help="Anonymization strength applied before counting. 0 = crisp synthetic silhouettes, 28 = fully unrecognizable.")
        st.number_input("Scenario seed (replayable)", 1, 999, key="p_seed")
        c = st.columns(2)
        with c[0]:
            if st.button("🎲 Randomize", key="btn_rand"):
                r = np.random.default_rng()
                ss.pending = dict(_reseed=True, p_seed=int(r.integers(1, 999)),
                                  p_arrival=round(float(r.uniform(0.7, 1.7)), 2),
                                  p_service=round(float(r.uniform(0.8, 1.3)), 2),
                                  p_cash=int(r.integers(2, 5)), p_accounts=int(r.integers(1, 4)),
                                  p_loans=int(r.integers(1, 4)), p_fx=int(r.integers(1, 3)))
                st.rerun()
        with c[1]:
            if st.button("↺ Restart day", key="btn_reset"):
                p = read_params()
                ss.sim = build_day(p["seed"], ss.sim["day"], p, warm=60, keep=keep_of(ss.sim))
        with st.expander("👋 First time here?"):
            st.markdown('''1. The branch is **already live** — watch the Loans lane strain.
2. Press **⚡ Lunch rush** to break it, then **Apply recommendation** in *Forecast & Staffing* to fix it.
3. Swap the **prediction model** and watch accuracy react.
4. Max the **privacy blur** — counting survives, identity never existed.''')
        st.markdown('''<div style="margin-top:14px;font-size:10.5px;color:#8ea6c8;border-top:1px solid rgba(125,160,215,.17);padding-top:10px">
🔒 Synthetic data only · no real customers · no facial recognition · no API keys</div>''',
                    unsafe_allow_html=True)

def render_header():
    st.markdown('''<div class="hdr"><div class="brand">
<svg width="40" height="40" viewBox="0 0 34 34"><defs><linearGradient id="hg" x1="0" y1="0" x2="1" y2="1">
<stop offset="0" stop-color="#f5b942"/><stop offset="1" stop-color="#ff5d8f"/></linearGradient></defs>
<path d="M17 2 L32 17 L17 32 L2 17 Z" fill="none" stroke="url(#hg)" stroke-width="2.4"/>
<polyline points="10,23 10,12 17,19 24,12 24,23" fill="none" stroke="#f5b942" stroke-width="2.2"
stroke-linecap="round" stroke-linejoin="round"/></svg>
<div><h1>MERIDIAN <span>Queue Orchestrator</span></h1>
<p>Privacy-first branch flow · counting people, never identities</p></div></div>
<div class="hdr-badges">
<span class="badge"><span class="dot live"></span>LIVE OPERATIONS</span>
<span class="badge" style="color:#3fb6ff">🧪 SYNTHETIC BRANCH</span>
<span class="badge" style="color:#f5b942">🔒 NO BIOMETRICS</span>
</div></div>''', unsafe_allow_html=True)

# ----------------------------------------------------------------------------
# App layout
# ----------------------------------------------------------------------------
st.markdown(CSS, unsafe_allow_html=True)
init_defaults()
reseed = apply_pending()
build_sidebar()
P = read_params()
if reseed or "sim" not in ss:
    ss.sim = build_day(P["seed"], 1, P, warm=30 if reseed else 100)
reconcile(ss.sim, P["alloc"])
render_header()
engine_fragment()

tab_live, tab_an, tab_fc, tab_demo, tab_priv = st.tabs(
    ["🎛 Live Operations", "📊 Analytics", "🔮 Forecast & Staffing", "🎬 Demo Studio", "🛡 Privacy & Architecture"])
with tab_live:
    live_fragment()
with tab_an:
    analytics_fragment()
with tab_fc:
    forecast_fragment()
with tab_demo:
    demo_studio_tab()
with tab_priv:
    privacy_tab()

st.markdown('''<div class="foot">MERIDIAN Queue Orchestrator · anonymous counting · queue estimation · wait prediction ·
staff orchestration · peak forecasting — synthetic demonstration, zero real customer data.</div>''',
            unsafe_allow_html=True)