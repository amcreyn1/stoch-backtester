import math
import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
from datetime import date, timedelta

st.set_page_config(page_title="Stochastic Backtester", layout="wide")
st.title("Stochastic Oscillator Backtester (1-min)")


# ---------- Black-Scholes ----------
def _ncdf(x):
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def bs_price(S, K, T, r, q, sigma, is_call):
    T = max(T, 1e-9)
    srt = sigma * math.sqrt(T)
    d1 = (math.log(S / K) + (r - q + 0.5 * sigma ** 2) * T) / srt
    d2 = d1 - srt
    if is_call:
        return S * math.exp(-q * T) * _ncdf(d1) - K * math.exp(-r * T) * _ncdf(d2)
    return K * math.exp(-r * T) * _ncdf(-d2) - S * math.exp(-q * T) * _ncdf(-d1)


def expiry_date(entry_date, dte):
    d = entry_date + timedelta(days=int(dte))
    while d.weekday() >= 5:          # roll weekends forward (holidays not handled)
        d += timedelta(days=1)
    return d


# ---------- Sidebar ----------
with st.sidebar:
    ticker = st.text_input("Ticker", "QQQ").upper().strip()
    date_range = st.date_input(
        "Test date range (start - end)",
        value=(date(2026, 11, 25), date(2026, 11, 25)),
        max_value=date.today(),
        help="Pick a start and end date. For a single day, click the same date twice.",
    )

    st.markdown("**Strategy**")
    k_len = st.number_input("K period", 1, 100, 10)
    d_len = st.number_input("D period", 1, 100, 10)
    slow = st.number_input("Slowing period", 1, 50, 3)
    ob = st.number_input("Overbought level", 50, 100, 80)
    os_ = st.number_input("Oversold level", 0, 50, 20)
    hold = st.number_input("Hold time (minutes)", 1, 120, 4)
    go_long = st.checkbox("Take bullish trades (long / calls)", True)
    go_short = st.checkbox("Take bearish trades (short / puts)", True)
    one_at_a_time = st.checkbox("Only one position at a time", False)

    st.markdown("**Instrument**")
    mode = st.radio("Trade", ["Shares", "Options (Black-Scholes model)"])
    is_opt = mode.startswith("Options")

    capital = st.number_input("Starting capital ($)", 1000.0, 10_000_000.0, 25000.0, step=1000.0)

    if is_opt:
        n_contracts = st.number_input("Contracts per trade", 1, 1000, 1)
        dte = st.number_input("Days to expiration (0 = same day)", 0, 60, 0)
        strike_off = st.number_input("Strike offset from ATM ($, positive = OTM)", -20.0, 20.0, 0.0, step=1.0)
        iv = st.number_input("Implied volatility (%)", 1.0, 300.0, 20.0, step=1.0) / 100
        rate = st.number_input("Risk-free rate (%)", 0.0, 15.0, 4.0, step=0.25) / 100
        div = st.number_input("Dividend yield (%)", 0.0, 10.0, 0.5, step=0.1) / 100
        slip = st.number_input("Slippage per side ($ per share of premium)", 0.0, 1.0, 0.01,
                               step=0.005, format="%.3f",
                               help="Half the bid-ask spread. You pay this on entry and again on exit.")
        comm = st.number_input("Commission per contract, per side ($)", 0.0, 5.0, 0.65, step=0.05)
        cost = 0.0
    else:
        cost = st.number_input("Round-trip cost per share ($)", 0.0, 1.0, 0.0,
                               step=0.001, format="%.4f",
                               help="Commissions + spread + slippage, subtracted from every trade")

    run = st.button("Run backtest", type="primary")


@st.cache_data(show_spinner=True)
def load(ticker, start, end):
    """Download 1-min data in 7-day chunks (Yahoo limits 1m requests to 8 days)."""
    fetch_start = start - timedelta(days=5)      # warm-up data for the indicator
    fetch_end = end + timedelta(days=1)
    frames, cur = [], fetch_start
    while cur < fetch_end:
        nxt = min(cur + timedelta(days=7), fetch_end)
        part = yf.download(ticker, start=cur, end=nxt, interval="1m",
                           progress=False, auto_adjust=False)
        if not part.empty:
            if isinstance(part.columns, pd.MultiIndex):
                part.columns = part.columns.get_level_values(0)
            frames.append(part)
        cur = nxt
    if not frames:
        return pd.DataFrame()
    raw = pd.concat(frames)
    raw = raw[~raw.index.duplicated(keep="first")].sort_index()
    raw.index = raw.index.tz_convert("America/New_York")
    raw.index.name = "Datetime"
    return raw.between_time("09:30", "15:59")


if run:
    # Handle the case where only one date has been picked so far
    if isinstance(date_range, (tuple, list)):
        if len(date_range) == 2:
            start, end = date_range
        elif len(date_range) == 1:
            start = end = date_range[0]
        else:
            st.error("Please pick a date range.")
            st.stop()
    else:
        start = end = date_range

    if start < date.today() - timedelta(days=29):
        st.warning("Yahoo only keeps about 30 days of 1-minute data, so dates older "
                   "than that will likely return nothing.")

    raw = load(ticker, start, end)
    if raw.empty:
        st.error("No data returned. Check the dates (they must be trading days "
                 "within roughly the last 30 days) and the ticker.")
        st.stop()

    df = raw.copy()
    ll = df["Low"].rolling(int(k_len)).min()
    hh = df["High"].rolling(int(k_len)).max()
    df["raw_k"] = 100 * (df["Close"] - ll) / (hh - ll)
    df["K"] = df["raw_k"].rolling(int(slow)).mean()
    df["D"] = df["K"].rolling(int(d_len)).mean()
    df = df.reset_index()
    df["date"] = df["Datetime"].dt.date

    in_range = ((df["date"] >= start) & (df["date"] <= end)).to_numpy()
    if not in_range.any():
        st.error("No trading data found inside that date range.")
        st.stop()

    K = df["K"].to_numpy()
    close = df["Close"].to_numpy()
    dates = df["date"].to_numpy()
    n, trades, busy_until = len(df), [], -1
    mult = 100 if is_opt else 1

    for i in range(1, n):
        if not in_range[i] or np.isnan(K[i]) or np.isnan(K[i - 1]):
            continue
        side = 0
        if go_long and K[i - 1] < os_ <= K[i]:
            side = 1
        elif go_short and K[i - 1] > ob >= K[i]:
            side = -1
        if side == 0:
            continue
        j = i + int(hold)
        if j >= n or dates[j] != dates[i]:       # exit must be same day
            continue
        if one_at_a_time and i <= busy_until:
            continue
        busy_until = j

        if not is_opt:
            rec = {
                "date": dates[i],
                "time": df["Datetime"][i].strftime("%H:%M"),
                "side": "LONG" if side == 1 else "SHORT",
                "entry": close[i], "exit": close[j],
                "pnl": side * (close[j] - close[i]),
            }
            rec["net_pnl"] = rec["pnl"] - cost
        else:
            S0, S1 = float(close[i]), float(close[j])
            atm = round(S0)
            is_call = side == 1
            strike = atm + strike_off if is_call else atm - strike_off
            exp_d = expiry_date(dates[i], dte)
            exp_dt = pd.Timestamp(f"{exp_d} 16:00", tz="America/New_York")
            yr = 365 * 86400
            T0 = max((exp_dt - df["Datetime"][i]).total_seconds(), 60) / yr
            T1 = max((exp_dt - df["Datetime"][j]).total_seconds(), 60) / yr
            p0 = bs_price(S0, strike, T0, rate, div, iv, is_call)
            p1 = bs_price(S1, strike, T1, rate, div, iv, is_call)
            entry_prem = p0 + slip                 # pay the ask
            exit_prem = max(p1 - slip, 0.0)        # sell at the bid
            gross = (exit_prem - entry_prem) * 100
            rec = {
                "date": dates[i],
                "time": df["Datetime"][i].strftime("%H:%M"),
                "side": "CALL" if is_call else "PUT",
                "strike": strike,
                "expiry": exp_d,
                "und_entry": S0, "und_exit": S1,
                "entry": entry_prem, "exit": exit_prem,
                "pnl": gross,
            }
            rec["net_pnl"] = gross - 2 * comm      # $ per 1 contract, after commissions
        rec["exit_time"] = df["Datetime"][j]
        rec["_i"], rec["_j"] = i, j
        trades.append(rec)

    trading_days = sorted(set(df.loc[in_range, "date"]))
    bars = df[in_range].set_index("Datetime")
    st.caption(f"{ticker} | {start} to {end} | {len(trading_days)} trading day(s) with data | "
               f"{'Options (modeled)' if is_opt else 'Shares'}")
    if is_opt:
        st.info("Option prices are **modeled** with Black-Scholes (constant IV, "
                "calendar-day time decay), not real historical quotes. Real fills, IV "
                "changes and the volatility skew will differ.")

    # ---- Buy & hold benchmark: first open of range -> last close of range ----
    bh_start = float(bars["Open"].iloc[0])
    bh_end = float(bars["Close"].iloc[-1])
    bh_ret = (bh_end / bh_start - 1) * 100
    bh_curve = (bars["Close"] / bh_start - 1) * 100

    if not trades:
        st.warning("No trades triggered for these settings.")
        st.metric("Buy & hold return", f"{bh_ret:.2f}%")
    else:
        t = pd.DataFrame(trades)
        unit = "contract" if is_opt else "share"
        dec = 2 if is_opt else 4
        size = n_contracts if is_opt else 1

        t["ret_pct"] = t["net_pnl"] / (t["entry"] * mult) * 100       # return on the instrument
        if is_opt:
            t["contrib"] = t["net_pnl"] * size / capital * 100         # % of account
        else:
            t["contrib"] = t["ret_pct"]                                # full account per trade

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

        # ---- Strategy return on account ----
        if is_opt:
            strat_ret = t["contrib"].sum()
            total_dollars = t["net_pnl"].sum() * size
        else:
            strat_ret = ((1 + t["ret_pct"] / 100).prod() - 1) * 100
            strat_sum_ret = t["ret_pct"].sum()
            total_dollars = strat_ret / 100 * capital

        overlaps, max_exit = 0, -1
        for _, r in t.sort_values("_i").iterrows():
            if r["_i"] <= max_exit:
                overlaps += 1
            max_exit = max(max_exit, r["_j"])

        bars_in_range = int(in_range.sum())
        time_in_mkt = min(n_tr * int(hold) / bars_in_range * 100, 100.0)

        # ---- Metrics ----
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Trades", n_tr)
        c2.metric("Win %", f"{win_pct * 100:.1f}%")
        c3.metric(f"Avg gain / {unit}", f"${avg_gain:.{dec}f}" if len(wins) else "n/a")
        c4.metric(f"Avg loss / {unit}", f"-${avg_loss:.{dec}f}" if len(losses) else "n/a")

        e1, e2, e3, e4 = st.columns(4)
        e1.metric(f"Expectancy / trade ({unit})", f"${expectancy:.{dec}f}",
                  delta="profitable" if expectancy > 0 else "unprofitable",
                  delta_color="normal" if expectancy > 0 else "inverse")
        e2.metric("Breakeven win %", f"{breakeven * 100:.1f}%")
        e3.metric("Profit factor", "∞" if profit_factor == float("inf") else f"{profit_factor:.2f}")
        e4.metric(f"Total net P&L ({n_contracts} contract(s))" if is_opt else "Total net P&L / share",
                  f"${total_dollars:,.2f}" if is_opt else f"${t.net_pnl.sum():.4f}")

        st.subheader(f"Strategy vs buy & hold ({ticker})")
        r1, r2, r3, r4 = st.columns(4)
        if is_opt:
            r1.metric("Strategy return (on account)", f"{strat_ret:.2f}%")
            r2.metric("Avg return on premium / trade", f"{t['ret_pct'].mean():.1f}%")
        else:
            r1.metric("Strategy return (compounded)", f"{strat_ret:.2f}%")
            r2.metric("Strategy return (sum of trades)", f"{strat_sum_ret:.2f}%")
        r3.metric("Buy & hold return", f"{bh_ret:.2f}%")
        diff = strat_ret - bh_ret
        r4.metric("Strategy minus buy & hold", f"{diff:.2f}%",
                  delta="strategy ahead" if diff > 0 else "buy & hold ahead",
                  delta_color="normal" if diff > 0 else "inverse")

        bh_dollars = capital * bh_ret / 100
        if is_opt:
            avg_prem = t["entry"].mean() * 100 * size
            st.caption(
                f"Strategy P&L ${total_dollars:,.2f} vs buy & hold P&L ${bh_dollars:,.2f} on "
                f"${capital:,.0f} (buy & hold: ${bh_start:.2f} to ${bh_end:.2f}). "
                f"Average premium paid per trade: ${avg_prem:,.2f}. "
                f"In a position about {time_in_mkt:.1f}% of the time. "
                "Strategy return is total dollar P&L divided by starting capital."
            )
        else:
            st.caption(
                f"Buy & hold: ${bh_start:.2f} (first open) to ${bh_end:.2f} (last close). "
                f"Strategy was in a position about {time_in_mkt:.1f}% of the time. "
                "Strategy returns assume the full account is put into each trade, "
                "net of the cost you entered."
            )
            if overlaps > 0:
                st.warning(f"{overlaps} trade(s) overlap with another open position. "
                           "The compounded return assumes trades run one after another, so "
                           "treat it as approximate, or tick 'Only one position at a time'.")

        if is_opt and overlaps > 0:
            st.warning(f"{overlaps} trade(s) overlap, so you would hold several option "
                       "positions at once. Make sure your account can fund them, or tick "
                       "'Only one position at a time'.")

        if n_tr < 30:
            st.warning(f"Only {n_tr} trades. This is too small a sample to draw "
                       "conclusions; test more days.")

        if is_opt:
            st.caption(f"Wins: {len(wins)}  |  Losses: {len(losses)}  |  "
                       f"Breakeven: {n_tr - len(wins) - len(losses)}  |  "
                       f"Slippage ${slip:.3f}/share per side, commission ${comm:.2f}/contract per side")
        else:
            st.caption(f"Wins: {len(wins)}  |  Losses: {len(losses)}  |  "
                       f"Breakeven: {n_tr - len(wins) - len(losses)}  |  "
                       f"Cost applied: ${cost:.4f}/share per trade")

        # ---- Cumulative return chart: strategy vs buy & hold ----
        te = t.sort_values("exit_time")
        if is_opt:
            strat_cum = te["contrib"].cumsum()
        else:
            strat_cum = ((1 + te["ret_pct"] / 100).cumprod() - 1) * 100
        strat_cum.index = te["exit_time"]
        strat_cum = strat_cum.groupby(level=0).last()
        strat_curve = strat_cum.reindex(bh_curve.index.union(strat_cum.index)).ffill().fillna(0.0)
        strat_curve = strat_curve.reindex(bh_curve.index)

        comp = pd.DataFrame({
            "Strategy (%)": strat_curve.values,
            "Buy & hold (%)": bh_curve.values,
        }, index=bh_curve.index)
        st.subheader("Cumulative return: strategy vs buy & hold")
        st.line_chart(comp.reset_index(drop=True))

        # ---- Calls vs puts / long vs short ----
        st.subheader("Results by side")
        by_side = t.groupby("side").agg(
            trades=("net_pnl", "size"),
            win_pct=("net_pnl", lambda s: (s > 0).mean() * 100),
            avg_pnl=("net_pnl", "mean"),
            total_pnl=("net_pnl", "sum"),
        ).round(4)
        st.dataframe(by_side, use_container_width=True)

        # ---- Per-day breakdown ----
        if len(trading_days) > 1:
            st.subheader("Daily breakdown")
            daily = t.groupby("date").agg(
                trades=("net_pnl", "size"),
                win_pct=("net_pnl", lambda s: (s > 0).mean() * 100),
                net_pnl=("net_pnl", "sum"),
                expectancy=("net_pnl", "mean"),
                strategy_ret_pct=("contrib", "sum"),
            )
            day_bh = bars.groupby("date").apply(
                lambda g: (g["Close"].iloc[-1] / g["Open"].iloc[0] - 1) * 100
            )
            daily["buy_hold_pct"] = day_bh.reindex(daily.index)
            st.dataframe(daily.round(4), use_container_width=True)

        st.subheader("All trades")
        st.dataframe(t.drop(columns=["_i", "_j", "exit_time"]), use_container_width=True)

    # ---- Indicator and price charts for one chosen day ----
    st.subheader("Chart a single day")
    chart_day = st.selectbox("Day", trading_days, index=len(trading_days) - 1)
    day_df = df[df["date"] == chart_day].set_index("Datetime")
    st.caption("Full K and Full D")
    st.line_chart(day_df[["K", "D"]])
    st.caption("Close")
    st.line_chart(day_df["Close"])
else:
    st.info("Set your parameters in the sidebar and click **Run backtest**.")
