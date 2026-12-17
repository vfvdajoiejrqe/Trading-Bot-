"""
ORBIT Quant Lab — single-file Streamlit app.

For Streamlit Community Cloud:
1. Upload this file to the root of your GitHub repository as app.py.
2. In Streamlit app settings > Secrets, add:
   ALPACA_API_KEY = "your paper API key"
   ALPACA_SECRET_KEY = "your paper secret key"

Dependencies are installed automatically on first startup. This can make the
first launch take longer. The app is configured for Alpaca PAPER trading only.
"""

# One-file deployment: install app dependencies at startup so a separate
# requirements.txt is not needed in the GitHub repository.
import importlib.util
import subprocess
import sys

_REQUIRED_MODULES = {
    "numpy": "numpy>=1.26",
    "pandas": "pandas>=2.1",
    "plotly": "plotly>=5.20",
    "dotenv": "python-dotenv>=1.0",
    "alpaca": "alpaca-py>=0.30",
    "streamlit_autorefresh": "streamlit-autorefresh>=1.0.1",
}
_missing = [
    package for module, package in _REQUIRED_MODULES.items()
    if importlib.util.find_spec(module) is None
]
if _missing:
    subprocess.check_call(
        [sys.executable, "-m", "pip", "install", "--disable-pip-version-check", *_missing]
    )

import os
import math
import sqlite3
from datetime import datetime, timedelta, time
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from streamlit_autorefresh import st_autorefresh
from dotenv import load_dotenv
from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.requests import StockBarsRequest
from alpaca.data.timeframe import TimeFrame, TimeFrameUnit
from alpaca.data.enums import Adjustment, DataFeed
from alpaca.trading.client import TradingClient
from alpaca.trading.enums import OrderSide, TimeInForce, OrderClass
from alpaca.trading.requests import (MarketOrderRequest, TakeProfitRequest, StopLossRequest, GetOrderByIdRequest, ReplaceOrderRequest)

load_dotenv()
NY = ZoneInfo("America/New_York")

st.set_page_config(
    page_title="ORBIT | Quant Lab",
    page_icon="◈",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Mono:wght@400;500&family=Manrope:wght@400;500;600;700;800&display=swap');
:root { --bg:#080d17; --panel:#101a2a; --panel2:#0c1422; --line:#1e2d43; --muted:#8292aa; --text:#e8eef8; --cyan:#58d8e8; --green:#42d6a4; --red:#ff6f7d; }
html, body, [class*="css"] { font-family: 'Manrope', sans-serif; }
.stApp { background: radial-gradient(ellipse at 75% -15%, #18314b 0%, #080d17 42%); color:var(--text); }
.block-container { padding-top:1.5rem; max-width:1500px; }
[data-testid="stSidebar"] { background:#0b1320; border-right:1px solid #1e2d43; }
[data-testid="stMetric"] { background:linear-gradient(145deg,#111d2e,#0d1726); border:1px solid #203149; padding:16px 18px; border-radius:14px; }
[data-testid="stMetricLabel"] { color:#8ea0b9; }
[data-testid="stMetricValue"] { color:#edf5ff; font-family:'DM Mono',monospace; }
div[data-testid="stTabs"] button { font-weight:700; }
.orbit-brand { font-size:12px; letter-spacing:3px; color:#7e93ad; font-weight:800; }
.orbit-title { font-size:34px; letter-spacing:-1.5px; font-weight:800; color:#f2f7ff; margin:0; }
.orbit-sub { color:#91a2ba; font-size:13px; margin-top:3px; }
.panel { background:linear-gradient(145deg,rgba(17,29,46,.96),rgba(11,20,34,.96)); border:1px solid #203149; border-radius:16px; padding:18px 20px; }
.kicker { color:#7f91aa; font-size:10px; letter-spacing:2px; font-weight:800; }
.big-number { font-family:'DM Mono',monospace; font-size:27px; font-weight:500; color:#edf5ff; margin-top:8px; }
.muted { color:#8ea0b9; font-size:12px; }
.pill { display:inline-block; padding:5px 9px; border-radius:999px; font-size:10px; letter-spacing:1px; font-weight:800; background:#142b31; color:#62e0b0; border:1px solid #245248; }
.warning { background:#2a2114; border:1px solid #66502a; color:#f0c87d; border-radius:12px; padding:12px 14px; font-size:12px; }
div.stButton > button { border-radius:10px; font-weight:800; min-height:42px; }
hr { border-color:#203149; }
</style>
""", unsafe_allow_html=True)

def get_clients():
    # Supports both local .env files and Streamlit Community Cloud Secrets.
    key = os.getenv("ALPACA_API_KEY")
    secret = os.getenv("ALPACA_SECRET_KEY")
    try:
        key = key or st.secrets.get("ALPACA_API_KEY")
        secret = secret or st.secrets.get("ALPACA_SECRET_KEY")
    except Exception:
        # No Streamlit secrets file is present (normal for local runs).
        pass
    if not key or not secret:
        return None, None
    return (
        StockHistoricalDataClient(key, secret),
        TradingClient(key, secret, paper=True),
    )

def fetch_bars(data_client, symbol, days):
    end = datetime.now(NY)
    start = end - timedelta(days=days)
    req = StockBarsRequest(
        symbol_or_symbols=[symbol],
        timeframe=TimeFrame(5, TimeFrameUnit.Minute),
        start=start,
        end=end,
        adjustment=Adjustment.ALL,
        feed=DataFeed.IEX,
    )
    raw = data_client.get_stock_bars(req).df
    if raw.empty:
        return pd.DataFrame()
    if isinstance(raw.index, pd.MultiIndex):
        raw = raw.xs(symbol, level="symbol")
    raw = raw.rename(columns={
        "open":"Open", "high":"High", "low":"Low",
        "close":"Close", "volume":"Volume"
    })
    raw.index = pd.to_datetime(raw.index)
    if raw.index.tz is None:
        raw.index = raw.index.tz_localize("UTC")
    raw.index = raw.index.tz_convert(NY)
    raw = raw.sort_index().between_time("09:30", "15:55")
    return raw[["Open","High","Low","Close","Volume"]].dropna()

def backtest(df, vol_mult=1.2, stop_frac=.5, target_frac=.75, shares=1):
    trades = []
    if df.empty:
        return pd.DataFrame()
    work = df.copy()
    work["session"] = work.index.date
    dates = sorted(work["session"].unique())
    for day in dates:
        session = work[work["session"] == day]
        if len(session) < 10:
            continue
        rows = [
            {"time": ts, "high": float(r.High), "low": float(r.Low),
             "close": float(r.Close), "volume": float(r.Volume)}
            for ts, r in session.iterrows()
        ]
        opening = rows[:4]
        range_high = max(x["high"] for x in opening)
        range_low = min(x["low"] for x in opening)
        width = range_high - range_low
        avg_vol = np.mean([x["volume"] for x in opening])
        if width <= 0:
            continue

        pos = None
        entry = stop = target = 0.0
        moved_be = False
        entry_time = None
        for i, bar in enumerate(rows):
            if i < 4:
                continue

            if pos == "LONG":
                if bar["low"] <= stop:
                    exit_price, reason = stop, "STOP / BREAKEVEN"
                    trades.append(make_trade(day, pos, entry_time, bar["time"], entry, exit_price, reason, shares))
                    pos = None
                elif bar["high"] >= target:
                    trades.append(make_trade(day, pos, entry_time, bar["time"], entry, target, "TARGET", shares))
                    pos = None
                elif not moved_be and bar["high"] >= entry + (entry - stop):
                    stop, moved_be = entry, True

            elif pos == "SHORT":
                if bar["high"] >= stop:
                    trades.append(make_trade(day, pos, entry_time, bar["time"], entry, stop, "STOP / BREAKEVEN", shares))
                    pos = None
                elif bar["low"] <= target:
                    trades.append(make_trade(day, pos, entry_time, bar["time"], entry, target, "TARGET", shares))
                    pos = None
                elif not moved_be and bar["low"] <= entry - (stop - entry):
                    stop, moved_be = entry, True

            if pos is not None:
                continue
            if i < 6 or i > 24:
                continue
            if avg_vol > 0 and bar["volume"] < avg_vol * vol_mult:
                continue
            if bar["close"] > range_high:
                pos = "LONG"
                entry = bar["close"]
                stop = entry - width * stop_frac
                target = entry + width * target_frac
                entry_time = bar["time"]
                moved_be = False
            elif bar["close"] < range_low:
                pos = "SHORT"
                entry = bar["close"]
                stop = entry + width * stop_frac
                target = entry - width * target_frac
                entry_time = bar["time"]
                moved_be = False

        if pos is not None:
            last = rows[-1]
            exit_price = last["close"]
            pnl = (exit_price-entry) if pos == "LONG" else (entry-exit_price)
            trades.append(make_trade(day, pos, entry_time, last["time"], entry, exit_price, "END OF DAY", shares))
    return pd.DataFrame(trades)

def make_trade(day, side, entry_time, exit_time, entry, exit_price, reason, shares):
    per_share = (exit_price-entry) if side == "LONG" else (entry-exit_price)
    return {
        "Date": str(day), "Side": side, "Entry time": entry_time,
        "Exit time": exit_time, "Entry": entry, "Exit": exit_price,
        "Shares": shares, "P&L": per_share * shares,
        "P&L / share": per_share, "Exit reason": reason,
    }

def stats(trades):
    if trades.empty:
        return {"trades":0,"win_rate":0,"pf":0,"net":0,"avg":0,"max_dd":0}
    pnl = trades["P&L"].astype(float)
    wins = pnl[pnl > 0]
    losses = pnl[pnl <= 0]
    gross_loss = abs(losses.sum())
    pf = wins.sum()/gross_loss if gross_loss else (float("inf") if len(wins) else 0)
    curve = pnl.cumsum()
    dd = curve - curve.cummax()
    return {
        "trades":len(trades), "win_rate":(pnl>0).mean()*100,
        "pf":pf, "net":pnl.sum(), "avg":pnl.mean(),
        "max_dd":abs(dd.min()) if len(dd) else 0,
    }

def latest_signal(df, vol_mult, stop_frac, target_frac):
    if df.empty:
        return None
    today = df.index[-1].date()
    session = df[df.index.date == today]
    if len(session) < 7:
        return None
    rows = [{"time":ts,"high":float(r.High),"low":float(r.Low),
             "close":float(r.Close),"volume":float(r.Volume)}
            for ts,r in session.iterrows()]
    opening = rows[:4]
    rh, rl = max(x["high"] for x in opening), min(x["low"] for x in opening)
    width = rh-rl
    avg_vol = np.mean([x["volume"] for x in opening])
    if width <= 0:
        return None

    active = None
    for i,b in enumerate(rows):
        if active:
            side = active["side"]
            stop = active["stop"]
            target = active["target"]
            if side == "LONG":
                if b["low"] <= stop or b["high"] >= target:
                    active = None
                    continue
                if not active["moved_be"] and b["high"] >= active["entry"] + (active["entry"]-stop):
                    active["stop"] = active["entry"]
                    active["moved_be"] = True
            else:
                if b["high"] >= stop or b["low"] <= target:
                    active = None
                    continue
                if not active["moved_be"] and b["low"] <= active["entry"] - (stop-active["entry"]):
                    active["stop"] = active["entry"]
                    active["moved_be"] = True
            continue

        if i < 6 or i > 24 or (avg_vol > 0 and b["volume"] < avg_vol*vol_mult):
            continue
        if b["close"] > rh:
            side = "LONG"
            entry = b["close"]
            stop = entry-width*stop_frac
            target = entry+width*target_frac
        elif b["close"] < rl:
            side = "SHORT"
            entry = b["close"]
            stop = entry+width*stop_frac
            target = entry-width*target_frac
        else:
            continue
        active = {"side":side,"entry":entry,"stop":stop,"target":target,
                  "time":b["time"],"range_high":rh,"range_low":rl,"moved_be":False}

    return active


DB_PATH = os.getenv("ORBIT_DB_PATH", "orbit_monitor.db")

def db_connect():
    conn = sqlite3.connect(DB_PATH, timeout=15)
    conn.row_factory = sqlite3.Row
    return conn

def init_monitor_db():
    with db_connect() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS tracked_orders (
                parent_order_id TEXT PRIMARY KEY,
                symbol TEXT NOT NULL,
                side TEXT NOT NULL,
                qty REAL NOT NULL,
                signal_entry REAL NOT NULL,
                initial_stop REAL NOT NULL,
                target REAL NOT NULL,
                submitted_at TEXT NOT NULL,
                last_status TEXT DEFAULT 'submitted',
                breakeven_pending INTEGER DEFAULT 0,
                breakeven_moved INTEGER DEFAULT 0,
                note TEXT DEFAULT ''
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS equity_snapshots (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                captured_at TEXT NOT NULL,
                equity REAL NOT NULL,
                cash REAL NOT NULL
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS monitor_events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                captured_at TEXT NOT NULL,
                level TEXT NOT NULL,
                event TEXT NOT NULL
            )
        """)

def log_event(level, event):
    with db_connect() as conn:
        conn.execute(
            "INSERT INTO monitor_events(captured_at, level, event) VALUES (?, ?, ?)",
            (datetime.now(NY).isoformat(), level, str(event)[:500])
        )

def save_tracked_order(order, symbol, side, qty, entry, stop, target):
    with db_connect() as conn:
        conn.execute("""
            INSERT OR REPLACE INTO tracked_orders
            (parent_order_id, symbol, side, qty, signal_entry, initial_stop,
             target, submitted_at, last_status, breakeven_pending,
             breakeven_moved, note)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'submitted', 0, 0, '')
        """, (
            str(order.id), symbol, side, float(qty), float(entry), float(stop),
            float(target), datetime.now(NY).isoformat()
        ))
    log_event("INFO", f"Tracked paper bracket submitted: {symbol} {side} x{qty} · {order.id}")

def get_tracked_orders():
    with db_connect() as conn:
        rows = conn.execute(
            "SELECT * FROM tracked_orders ORDER BY submitted_at DESC"
        ).fetchall()
    return [dict(row) for row in rows]

def update_tracked(parent_id, **fields):
    allowed = {
        "last_status", "breakeven_pending", "breakeven_moved", "note"
    }
    fields = {k:v for k,v in fields.items() if k in allowed}
    if not fields:
        return
    assignments = ", ".join(f"{k}=?" for k in fields)
    values = list(fields.values()) + [parent_id]
    with db_connect() as conn:
        conn.execute(
            f"UPDATE tracked_orders SET {assignments} WHERE parent_order_id=?",
            values
        )

def record_equity(account):
    now = datetime.now(NY)
    with db_connect() as conn:
        last = conn.execute(
            "SELECT captured_at FROM equity_snapshots ORDER BY id DESC LIMIT 1"
        ).fetchone()
        if last:
            try:
                last_time = datetime.fromisoformat(last["captured_at"])
                if (now - last_time).total_seconds() < 60:
                    return
            except Exception:
                pass
        conn.execute(
            "INSERT INTO equity_snapshots(captured_at, equity, cash) VALUES (?, ?, ?)",
            (now.isoformat(), float(account.equity), float(account.cash))
        )

def get_equity_history():
    with db_connect() as conn:
        rows = conn.execute(
            "SELECT captured_at, equity, cash FROM equity_snapshots ORDER BY id"
        ).fetchall()
    return pd.DataFrame([dict(r) for r in rows])

def get_monitor_events(limit=100):
    with db_connect() as conn:
        rows = conn.execute(
            "SELECT captured_at, level, event FROM monitor_events "
            "ORDER BY id DESC LIMIT ?", (int(limit),)
        ).fetchall()
    return pd.DataFrame([dict(r) for r in rows])

def monitor_paper_orders(trading_client, data_client):
    """
    Polls only bracket orders explicitly submitted from this app.
    When a completed 5-minute bar reaches +1R, request a stop replacement
    to the actual average fill price. The broker remains responsible for
    the attached stop and take-profit orders.
    """
    tracked = get_tracked_orders()
    results = []
    terminal = {"canceled", "expired", "rejected"}
    for item in tracked:
        parent_id = item["parent_order_id"]
        try:
            parent = trading_client.get_order_by_id(
                parent_id, GetOrderByIdRequest(nested=True)
            )
            raw_status = parent.status
            status = str(getattr(raw_status, "value", raw_status)).lower()
            if status != str(item["last_status"]).lower():
                update_tracked(parent_id, last_status=status)
                log_event("INFO", f"{item['symbol']} parent order status: {status}")

            if status in terminal:
                results.append((item["symbol"], status, "Terminal order status"))
                continue
            if status not in {"filled", "partially_filled"}:
                results.append((item["symbol"], status, "Waiting for entry fill"))
                continue

            legs = list(getattr(parent, "legs", None) or [])
            stop_leg = next(
                (leg for leg in legs
                 if str(getattr(getattr(leg, "type", ""), "value", getattr(leg, "type", ""))).lower() in {"stop", "stop_limit"}
                 and getattr(leg, "stop_price", None) is not None),
                None
            )
            if stop_leg is None:
                results.append((item["symbol"], status, "Stop leg not visible yet"))
                continue

            actual_entry = float(
                getattr(parent, "filled_avg_price", None) or item["signal_entry"]
            )
            current_stop = float(stop_leg.stop_price)
            side = item["side"].upper()
            already_at_be = (
                current_stop >= actual_entry - 0.005 if side == "LONG"
                else current_stop <= actual_entry + 0.005
            )
            if already_at_be:
                if not item["breakeven_moved"]:
                    update_tracked(parent_id, breakeven_pending=0, breakeven_moved=1,
                                   note="Stop confirmed at or beyond breakeven")
                    log_event("SUCCESS", f"{item['symbol']} stop confirmed at breakeven")
                results.append((item["symbol"], status, "Breakeven stop confirmed"))
                continue

            if item["breakeven_moved"] or item["breakeven_pending"]:
                results.append((item["symbol"], status, "Breakeven replacement pending/complete"))
                continue

            bars = fetch_bars(data_client, item["symbol"], 3)
            if bars.empty:
                results.append((item["symbol"], status, "No recent bars"))
                continue

            fill_time = getattr(parent, "filled_at", None)
            if fill_time is not None:
                fill_time = pd.Timestamp(fill_time)
                if fill_time.tzinfo is None:
                    fill_time = fill_time.tz_localize("UTC")
                fill_time = fill_time.tz_convert(NY)
                bars = bars[bars.index >= fill_time]

            risk = abs(actual_entry - float(item["initial_stop"]))
            if risk <= 0 or bars.empty:
                results.append((item["symbol"], status, "Waiting for post-fill bars"))
                continue

            triggered = False
            for _, bar in bars.iterrows():
                # Conservative candle ordering: if the existing stop is touched
                # in the same bar, do not assume the favorable threshold came first.
                if side == "LONG":
                    if float(bar["Low"]) <= current_stop:
                        break
                    if float(bar["High"]) >= actual_entry + risk:
                        triggered = True
                        break
                else:
                    if float(bar["High"]) >= current_stop:
                        break
                    if float(bar["Low"]) <= actual_entry - risk:
                        triggered = True
                        break

            if not triggered:
                results.append((item["symbol"], status, "Watching for +1R"))
                continue

            raw_leg_status = getattr(stop_leg, "status", "")
            leg_status = str(getattr(raw_leg_status, "value", raw_leg_status)).lower()
            if leg_status != "new":
                results.append((item["symbol"], status, f"Stop leg is {leg_status}; no replace sent"))
                continue

            # Do not send repeated replacements. A successful request is
            # marked pending until a later poll confirms the broker's stop price.
            trading_client.replace_order_by_id(
                str(stop_leg.id),
                ReplaceOrderRequest(stop_price=round(actual_entry, 2))
            )
            update_tracked(parent_id, breakeven_pending=1,
                           note="Breakeven stop replacement requested; awaiting confirmation")
            log_event("WARNING", f"{item['symbol']} +1R reached; requested stop move to ${actual_entry:.2f}")
            results.append((item["symbol"], status, "Breakeven replacement requested"))

        except Exception as exc:
            log_event("ERROR", f"Monitor error for {item['symbol']} {parent_id}: {exc}")
            results.append((item["symbol"], "error", str(exc)[:180]))
    return results


def money(v):
    return f"${v:,.2f}"

st.sidebar.markdown('<div class="orbit-brand">◈ ORBIT / QUANT LAB</div>', unsafe_allow_html=True)
st.sidebar.markdown("## Strategy controls")
symbol = st.sidebar.text_input("Ticker", "SPY").upper().strip()
days = st.sidebar.select_slider("Historical window", options=[15,30,60,90], value=30)
shares = st.sidebar.number_input("Backtest shares per trade", min_value=1, max_value=1000, value=1, step=1)
vol_mult = st.sidebar.slider("Volume multiplier", 0.5, 3.0, 1.2, 0.05)
stop_frac = st.sidebar.slider("Stop · opening range", 0.1, 1.5, 0.5, 0.05)
target_frac = st.sidebar.slider("Target · opening range", 0.1, 2.0, 0.75, 0.05)
st.sidebar.caption("ORB · 4-bar opening range · 10:00–11:30 ET entries")
st.sidebar.markdown("---")
st.sidebar.markdown("**Execution mode**")
st.sidebar.markdown('<span class="pill">PAPER ONLY</span>', unsafe_allow_html=True)
st.sidebar.caption("The app hard-codes paper=True. No live-trading mode exists.")

data_client, trading_client = get_clients()
if data_client is None:
    st.markdown("# ◈ ORBIT")
    st.error("Alpaca API keys not found.")
    st.markdown("""
    Add your **paper** keys to a `.env` file in this folder:

    ```text
    ALPACA_API_KEY=your_paper_key
    ALPACA_SECRET_KEY=your_paper_secret
    ```

    Get paper keys from the Alpaca dashboard. Never paste keys into this app or share them.
    """)
    st.stop()

st.markdown('<div class="orbit-brand">ALPACA PAPER TRADING · QUANT RESEARCH TERMINAL</div>', unsafe_allow_html=True)
st.markdown('<div class="orbit-title">ORBIT <span style="color:#58d8e8">/</span> Opening Range Lab</div>', unsafe_allow_html=True)
st.markdown('<div class="orbit-sub">A focused research cockpit for the ORB breakout system. Market data and execution are connected to Alpaca paper trading.</div>', unsafe_allow_html=True)

try:
    account = trading_client.get_account()
    clock = trading_client.get_clock()
    df = fetch_bars(data_client, symbol, days)
except Exception as e:
    st.error(f"Alpaca connection error: {e}")
    st.stop()

if df.empty:
    st.warning("No bars returned. Try another ticker or a shorter historical window.")
    st.stop()

trades = backtest(df, vol_mult, stop_frac, target_frac, shares)
s = stats(trades)
signal = latest_signal(df, vol_mult, stop_frac, target_frac)
last_price = float(df["Close"].iloc[-1])
last_time = df.index[-1]
is_open = bool(clock.is_open)

c1,c2,c3,c4,c5 = st.columns(5)
c1.metric("Paper equity", money(float(account.equity)))
c2.metric(f"{symbol} · last bar", f"${last_price:,.2f}", last_time.strftime("%b %d · %H:%M ET"))
c3.metric("Backtest net P&L", money(s["net"]), f"{s['trades']} closed trades")
c4.metric("Win rate", f"{s['win_rate']:.1f}%")
c5.metric("Profit factor", f"{s['pf']:.2f}" if math.isfinite(s["pf"]) else "∞")

init_monitor_db()
record_equity(account)

tabs = st.tabs(["Overview", "Backtest", "Paper execution", "Live monitor", "Trade log", "Strategy notes"])

with tabs[0]:
    left,right = st.columns([1.7,1])
    with left:
        st.markdown("### Price action")
        chart_df = df.tail(100)
        fig = go.Figure(data=[go.Candlestick(
            x=chart_df.index, open=chart_df.Open, high=chart_df.High,
            low=chart_df.Low, close=chart_df.Close, name=symbol,
            increasing_line_color="#42d6a4", decreasing_line_color="#ff6f7d"
        )])
        fig.update_layout(
            template="plotly_dark", height=420, margin=dict(l=8,r=8,t=20,b=8),
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(9,16,28,.55)",
            xaxis_rangeslider_visible=False, font=dict(family="DM Mono",color="#9aabc2"),
            showlegend=False
        )
        fig.update_xaxes(showgrid=False)
        fig.update_yaxes(gridcolor="#1d2b40", side="right")
        st.plotly_chart(fig, use_container_width=True)
    with right:
        st.markdown("### System status")
        st.markdown(f'<div class="panel"><div class="kicker">ALPACA PAPER ACCOUNT</div><div class="big-number">{account.status}</div><div class="muted">Buying power · {money(float(account.buying_power))}</div><br><span class="pill">PAPER MODE LOCKED</span></div>', unsafe_allow_html=True)
        st.write("")
        st.markdown(f'<div class="panel"><div class="kicker">MARKET SESSION</div><div class="big-number" style="font-size:22px">{ "OPEN" if is_open else "CLOSED" }</div><div class="muted">Next open · {clock.next_open.astimezone(NY).strftime("%a %b %d · %H:%M ET")}</div></div>', unsafe_allow_html=True)
        st.write("")
        if signal:
            st.markdown(f'<div class="panel"><div class="kicker">LATEST ORB SIGNAL</div><div class="big-number" style="color:{"#42d6a4" if signal["side"]=="LONG" else "#ff8a95"}">{signal["side"]}</div><div class="muted">Entry ${signal["entry"]:.2f} · stop ${signal["stop"]:.2f} · target ${signal["target"]:.2f}</div></div>', unsafe_allow_html=True)
        else:
            st.markdown('<div class="panel"><div class="kicker">LATEST ORB SIGNAL</div><div class="big-number" style="font-size:21px">NO SIGNAL</div><div class="muted">No qualifying breakout in the latest session.</div></div>', unsafe_allow_html=True)
    st.markdown("### Performance snapshot")
    p1,p2,p3,p4 = st.columns(4)
    p1.metric("Average P&L / trade", money(s["avg"]))
    p2.metric("Max drawdown · trade sequence", money(s["max_dd"]))
    p3.metric("Bars loaded", f"{len(df):,}")
    p4.metric("Sessions loaded", f"{df.index.date.nunique():,}")
    st.caption("Data feed: Alpaca IEX · 5-minute bars · regular US session. Results are a historical simulation, not a forecast.")

with tabs[1]:
    st.markdown("### Walk-forward backtest")
    dates = sorted(df.index.date.unique())
    split = max(1, int(len(dates)*0.6))
    train_days = set(dates[:split])
    test_days = set(dates[split:])
    in_sample = trades[trades["Date"].isin([str(x) for x in train_days])] if not trades.empty else pd.DataFrame()
    out_sample = trades[trades["Date"].isin([str(x) for x in test_days])] if not trades.empty else pd.DataFrame()
    a,b = st.columns(2)
    for col, label, subset in [(a,"IN-SAMPLE · first 60%",in_sample),(b,"OUT-OF-SAMPLE · final 40%",out_sample)]:
        ss = stats(subset)
        with col:
            st.markdown(f'<div class="panel"><div class="kicker">{label}</div><div class="big-number">{money(ss["net"])}</div><div class="muted">{ss["trades"]} trades · {ss["win_rate"]:.1f}% wins · PF {ss["pf"]:.2f}</div></div>', unsafe_allow_html=True)
    if not trades.empty:
        curve = trades.copy()
        curve["Trade #"] = np.arange(1,len(curve)+1)
        curve["Equity change"] = curve["P&L"].cumsum()
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=curve["Trade #"],y=curve["Equity change"],mode="lines+markers",line=dict(color="#58d8e8",width=2),fill="tozeroy",fillcolor="rgba(88,216,232,.08)"))
        fig.update_layout(template="plotly_dark",height=300,margin=dict(l=8,r=8,t=15,b=8),paper_bgcolor="rgba(0,0,0,0)",plot_bgcolor="rgba(9,16,28,.55)",xaxis_title="Closed trade",yaxis_title="Cumulative P&L ($)",font=dict(family="DM Mono",color="#9aabc2"))
        fig.update_yaxes(gridcolor="#1d2b40")
        st.plotly_chart(fig,use_container_width=True)
    st.markdown('<div class="warning">Interpretation note: this is a short recent sample using IEX data. It does not establish a durable edge. The script uses conservative intrabar ordering (stop checked before target when both are touched in one candle), and results exclude slippage, fees, and market impact.</div>',unsafe_allow_html=True)

with tabs[2]:
    st.markdown("### Paper execution")
    st.markdown('<div class="warning">This tab can submit simulated orders to your Alpaca paper account. It cannot access a live account. Only execute after reviewing the signal, size, stop, and target.</div>',unsafe_allow_html=True)
    if not signal:
        st.info("No qualifying ORB signal is available for the latest session.")
    else:
        sig_time = pd.Timestamp(signal["time"])
        age_mins = (datetime.now(NY)-sig_time.to_pydatetime()).total_seconds()/60
        side = signal["side"]
        entry = signal["entry"]
        stop = signal["stop"]
        target = signal["target"]
        equity = float(account.equity)
        buying_power = float(account.buying_power)
        risk_pct = st.slider("Risk budget · paper equity",0.05,0.50,0.25,0.05)/100
        notional_cap_pct = st.slider("Max position notional · paper equity",1,10,5,1)/100
        risk_budget = equity*risk_pct
        stop_distance = abs(entry-stop)
        qty_by_risk = math.floor(risk_budget/stop_distance) if stop_distance else 0
        qty_by_cap = math.floor((equity*notional_cap_pct)/entry) if entry else 0
        qty_by_bp = math.floor(buying_power/entry) if entry else 0
        qty = max(0,min(qty_by_risk,qty_by_cap,qty_by_bp))
        e1,e2,e3,e4 = st.columns(4)
        e1.metric("Signal",side)
        e2.metric("Signal bar",sig_time.strftime("%H:%M ET"))
        e3.metric("Estimated risk",money(qty*stop_distance))
        e4.metric("Position size",f"{qty} shares")
        st.write(f"**Entry reference:** ${entry:.2f} · **Stop:** ${stop:.2f} · **Target:** ${target:.2f} · **Signal age:** {age_mins:.0f} min")
        if not is_open:
            st.warning("Market is closed. Alpaca may queue eligible orders for the next session; this app blocks submission while closed.")
        if age_mins > 10:
            st.warning("Signal is older than 10 minutes. Refresh during the session before considering execution.")
        if qty < 1:
            st.warning("Position size rounds to zero under the current risk and notional caps.")
        confirm = st.checkbox("I confirm this is a simulated paper order and I reviewed the order details.")
        if st.button("Submit bracket order to Alpaca paper",type="primary",disabled=(not is_open or age_mins>10 or qty<1 or not confirm)):
            try:
                order_side = OrderSide.BUY if side=="LONG" else OrderSide.SELL
                req = MarketOrderRequest(
                    symbol=symbol, qty=qty, side=order_side,
                    time_in_force=TimeInForce.DAY,
                    order_class=OrderClass.BRACKET,
                    take_profit=TakeProfitRequest(limit_price=round(target,2)),
                    stop_loss=StopLossRequest(stop_price=round(stop,2)),
                )
                order = trading_client.submit_order(req)
                save_tracked_order(order, symbol, side, qty, entry, stop, target)
                st.success(f"Paper bracket order submitted · ID {order.id} · {qty} {symbol} {side}")
                st.json({"id":str(order.id),"status":str(order.status),"symbol":symbol,"side":side,"qty":qty,"stop":round(stop,2),"target":round(target,2)})
            except Exception as e:
                st.error(f"Alpaca rejected the paper order: {e}")
        st.caption("The submitted bracket uses the initial stop and target. The original strategy's move-to-breakeven rule is simulated in the backtest, but is not automatically amended on a live paper bracket order in this first version.")


with tabs[3]:
    st.markdown("### Persistent paper-order monitor")
    st.markdown(
        '<div class="warning">The monitor only manages paper bracket orders created inside ORBIT. '
        'Keep this dashboard open for polling. If the app or computer stops, monitoring pauses; '
        'the broker-hosted bracket stop and target remain attached to the paper order.</div>',
        unsafe_allow_html=True
    )
    monitor_enabled = st.toggle("Enable automatic polling", value=False,
                                help="Refreshes the dashboard every 30 seconds and checks tracked paper orders.")
    if monitor_enabled:
        st_autorefresh(interval=30_000, key="orbit_monitor_autorefresh")
        poll_results = monitor_paper_orders(trading_client, data_client)
        record_equity(trading_client.get_account())
        st.caption(f"Last poll · {datetime.now(NY).strftime('%Y-%m-%d %H:%M:%S ET')} · 30-second interval")
    else:
        poll_results = []
        st.caption("Automatic polling is paused. Turn it on to check tracked orders.")

    tracked = get_tracked_orders()
    if tracked:
        tdf = pd.DataFrame(tracked)
        display_cols = ["symbol","side","qty","signal_entry","initial_stop","target",
                        "last_status","breakeven_pending","breakeven_moved","submitted_at"]
        st.dataframe(tdf[display_cols], use_container_width=True, hide_index=True)
    else:
        st.info("No orders have been submitted through this ORBIT installation yet.")

    if poll_results:
        st.markdown("#### Latest monitoring cycle")
        st.dataframe(pd.DataFrame(poll_results, columns=["Ticker","Broker status","Monitor state"]),
                     use_container_width=True, hide_index=True)

    st.markdown("#### Paper account equity history")
    eq = get_equity_history()
    if not eq.empty:
        eq["captured_at"] = pd.to_datetime(eq["captured_at"])
        fig_eq = go.Figure()
        fig_eq.add_trace(go.Scatter(
            x=eq["captured_at"], y=eq["equity"], mode="lines",
            line=dict(color="#58d8e8", width=2),
            fill="tozeroy", fillcolor="rgba(88,216,232,.08)",
            name="Paper equity"
        ))
        fig_eq.update_layout(
            template="plotly_dark", height=280,
            margin=dict(l=8,r=8,t=15,b=8),
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(9,16,28,.55)",
            xaxis_title="Captured time", yaxis_title="Account equity ($)",
            font=dict(family="DM Mono",color="#9aabc2")
        )
        fig_eq.update_yaxes(gridcolor="#1d2b40")
        st.plotly_chart(fig_eq, use_container_width=True)
        st.caption("Snapshots are recorded at most once per minute while ORBIT is running.")
    else:
        st.caption("Equity history starts accumulating when ORBIT is running.")

    st.markdown("#### Event stream")
    events = get_monitor_events()
    if not events.empty:
        st.dataframe(events, use_container_width=True, hide_index=True)
    else:
        st.caption("No monitor events recorded yet.")

with tabs[4]:
    st.markdown("### Closed trades")
    if trades.empty:
        st.info("No closed trades in the selected window.")
    else:
        view = trades.copy()
        view["Entry time"] = pd.to_datetime(view["Entry time"]).dt.strftime("%Y-%m-%d %H:%M")
        view["Exit time"] = pd.to_datetime(view["Exit time"]).dt.strftime("%Y-%m-%d %H:%M")
        st.dataframe(view.sort_values("Entry time",ascending=False),use_container_width=True,hide_index=True)
        st.download_button("Download trade log CSV",trades.to_csv(index=False).encode("utf-8"),file_name=f"{symbol.lower()}_orb_trades.csv",mime="text/csv")

with tabs[5]:
    st.markdown("### Strategy specification")
    l,r = st.columns(2)
    with l:
        st.markdown("""
        **Opening-range breakout**
        - Opening range: first 4 × 5-minute bars (09:30–09:50 ET)
        - Entry window: bars 6–24 (10:00–11:30 ET)
        - Breakout: close above range high / below range low
        - Volume filter: at least 1.2× opening-range average volume
        """)
    with r:
        st.markdown("""
        **Trade management**
        - Initial stop: 0.50 × opening-range width
        - Target: 0.75 × opening-range width
        - Move stop to entry after 1R favorable movement
        - Close any open position at session end
        """)
    st.markdown('<div class="warning">Research caveats: the supplied script labels the parameters “10-year validated,” but the code itself does not include evidence for that claim. This app does not assume the claim is proven. It also keeps the source strategy’s ability to take another qualifying trade after an exit on the same day.</div>',unsafe_allow_html=True)

st.markdown("---")
st.markdown('<div class="muted">ORBIT QUANT LAB · Research and paper simulation only · Not investment advice</div>',unsafe_allow_html=True)
