import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
from datetime import date, timedelta

st.set_page_config(page_title="Stochastic Backtester", layout="wide")
st.title("Stochastic Oscillator Backtester (1-min)")

with st.sidebar:
    ticker = st.text_input("Ticker", "QQQ").upper().strip()
    day = st.date_input("Test date", date(2026, 11, 25))
    k_len = st.number_input("K period", 1, 100, 10)
    d_len = st.number_input("D period", 1, 100, 10)
    slow = st.number_input("Slowing period", 1, 50, 3)
    ob = st.number_input("Overbought level", 50, 100, 80)
    os_ = st.number_input("Oversold level", 0, 50, 20)
    hold = st.number_input("Hold time (minutes)", 1, 120, 4)
    go_long = st.checkbox("Take long trades", True)
    go_short = st.checkbox("Take short trades", True)
    one_at_a_time = st.checkbox("Only one position at a time", False)
    cost = st.number_input("Round-trip cost per share ($)", 0.0, 1.0, 0.0,
                           step=0.001, format="%.4f",
                           help="Commissions + spread + slippage, subtracted from every trade")
    run = st.button("Run backtest", type="primary")


@st.cache_data(show_spinner=True)
def load(ticker, day):
    raw = yf.download(ticker, start=day - timedelta(days=5),
                      end=day + timedelta(days=1), interval="1m",
                      progress=False, auto_adjust=False)
    if raw.empty:
        return raw
    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = raw.columns.get_level_values(0)
    raw.index = raw.index.tz_convert("America/New_York")
    return raw.between_time("09:30", "15:59")


if run:
    raw = load(ticker, day)
    if raw.empty:
        st.error("No data returned. Yahoo only provides 1-min data for roughly "
                 "the last 30 days, and the date must be a trading day.")
        st.stop()

    df = raw.copy()
    ll = df["Low"].rolling(int(k_len)).min()
    hh = df["High"].rolling(int(k_len)).max()
    df["raw_k"] = 100 * (df["Close"] - ll) / (hh - ll)
    df["K"] = df["raw_k"].rolling(int(slow)).mean()
    df["D"] = df["K"].rolling(int(d_len)).mean()
    df = df.reset_index().rename(columns={df.index.name or "index": "Datetime"})
    df["date"] = df["Datetime"].dt.date

    K = df["K"].to_numpy()
    close = df["Close"].to_numpy()
    dates = df["date"].to_numpy()
    n, trades, busy_until = len(df), [], -1

    for i in range(1, n):
        if dates[i] != day or np.isnan(K[i]) or np.isnan(K[i - 1]):
            continue
        side = 0
        if go_long and K[i - 1] < os_ <= K[i]:
            side = 1
        elif go_short and K[i - 1] > ob >= K[i]:
            side = -1
        if side == 0:
            continue
        j = i + int(hold)
        if j >= n or dates[j] != day:
            continue
        if one_at_a_time and i <= busy_until:
            continue
        busy_until = j
        trades.append({
            "time": df["Datetime"][i].strftime("%H:%M"),
            "side": "LONG" if side == 1 else "SHORT",
            "entry": close[i], "exit": close[j],
            "pnl": side * (close[j] - close[i]),
        })

    if not trades:
        st.warning("No trades triggered for these settings.")
    else:
        t = pd.DataFrame(trades)
        t["net_pnl"] = t["pnl"] - cost          # subtract trading costs
        wins = t[t.net_pnl > 0]
        losses = t[t.net_pnl < 0]

        n_tr = len(t)
        win_pct = len(wins) / n_tr
        loss_pct = len(losses) / n_tr
        avg_gain = wins.net_pnl.mean() if len(wins) else 0.0
        avg_loss = abs(losses.net_pnl.mean()) if len(losses) else 0.0

        expectancy = win_pct * avg_gain - loss_pct * avg_loss   # = t.net_pnl.mean()
        breakeven = (avg_loss / (avg_gain + avg_loss)) if (avg_gain + avg_loss) else float("nan")
        gross_win = wins.net_pnl.sum()
        gross_loss = abs(losses.net_pnl.sum())
        profit_factor = gross_win / gross_loss if gross_loss else float("inf")

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Trades", n_tr)
        c2.metric("Win %", f"{win_pct * 100:.1f}%")
        c3.metric("Avg gain", f"${avg_gain:.4f}" if len(wins) else "n/a")
        c4.metric("Avg loss", f"-${avg_loss:.4f}" if len(losses) else "n/a")

        e1, e2, e3, e4 = st.columns(4)
        e1.metric("Expectancy / trade", f"${expectancy:.4f}",
                  delta="profitable" if expectancy > 0 else "unprofitable",
                  delta_color="normal" if expectancy > 0 else "inverse")
        e2.metric("Breakeven win %", f"{breakeven * 100:.1f}%")
        e3.metric("Profit factor", "∞" if profit_factor == float("inf") else f"{profit_factor:.2f}")
        e4.metric("Total net P&L / share", f"${t.net_pnl.sum():.4f}")

        if n_tr < 30:
            st.warning(f"Only {n_tr} trades. This is too small a sample to draw "
                       "conclusions; test more days.")

        st.caption(f"Wins: {len(wins)}  |  Losses: {len(losses)}  |  "
                   f"Breakeven: {n_tr - len(wins) - len(losses)}  |  "
                   f"Cost applied: ${cost:.4f}/share per trade")
        st.dataframe(t, use_container_width=True)

    day_df = df[df["date"] == day].set_index("Datetime")
    st.subheader("Full K and Full D")
    st.line_chart(day_df[["K", "D"]])
    st.subheader("Close")
    st.line_chart(day_df["Close"])
else:
    st.info("Set your parameters in the sidebar and click **Run backtest**.")
