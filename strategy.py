#!/usr/bin/env python3
"""
Systematic Momentum & Regime Strategy
======================================
Multi-asset trend-following with VIX-based regime detection, ADX trend
filtering, ATR trailing stops, inverse-volatility position sizing,
risk-free rate on cash, and walk-forward validation.

Thesis:
    Trend-following momentum strategies outperform in low-to-moderate
    volatility regimes. This framework systematically identifies momentum
    entries across equity indices and sector ETFs while suppressing
    signals during vol spikes — when mean-reversion dominates and
    crossover signals produce whipsaws.

US assets:    SPY, QQQ, XLK, XLF, XLE, XLV, XLI
Intl assets:  EWG, EWJ, EWA, EFA, EEM, FEZ

Usage:
    python strategy.py                                          # base strategy, US assets
    python strategy.py --rf-rate historical --vol-sizing        # with all enhancements
    python strategy.py --universe intl --rf-rate historical     # international out-of-sample
    python strategy.py --universe all --walk-forward            # walk-forward validation
    python strategy.py --walk-forward --wf-window 5 --wf-step 2  # custom walk-forward windows
"""

import argparse
import sys
import os
from datetime import datetime, timedelta

REQUIRED = {"yfinance": "yfinance", "pandas": "pandas",
            "numpy": "numpy", "matplotlib": "matplotlib"}
missing = []
for mod, pkg in REQUIRED.items():
    try:
        __import__(mod)
    except ImportError:
        missing.append(pkg)
if missing:
    print(f"\nMissing dependencies. Run:\n\n    pip install {' '.join(missing)}\n")
    sys.exit(1)

import numpy as np
import pandas as pd
import yfinance as yf
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import matplotlib.gridspec as gridspec
from matplotlib.ticker import FuncFormatter
import warnings
warnings.filterwarnings("ignore")

# ── Colour palette ──────────────────────────────────────────────────────────
DARK_BG  = "#0d1117"
PANEL_BG = "#161b22"
BORDER   = "#30363d"
TEXT_PRI = "#e6edf3"
TEXT_SEC = "#8b949e"
GREEN    = "#3fb950"
RED      = "#f85149"
BLUE     = "#58a6ff"
PURPLE   = "#bc8cff"
ORANGE   = "#ffa657"
YELLOW   = "#e3b341"
CYAN     = "#76e3ea"
PINK     = "#ff79c6"

TICKER_COLORS = {
    "SPY": BLUE, "QQQ": ORANGE, "XLK": PURPLE, "XLF": GREEN,
    "XLE": RED, "XLV": CYAN, "XLI": YELLOW, "SOXX": PINK,
    "EWG": BLUE, "EWJ": ORANGE, "EWA": PURPLE,
    "EFA": GREEN, "EEM": RED, "FEZ": CYAN,
}

UNIVERSES = {
    "us": ["SPY", "QQQ", "XLK", "XLF", "XLE", "XLV", "XLI"],
    "intl": ["EWG", "EWJ", "EWA", "EFA", "EEM", "FEZ"],
    "all": ["SPY", "QQQ", "XLK", "XLF", "XLE", "XLV", "XLI",
            "EWG", "EWJ", "EWA", "EFA", "EEM", "FEZ"],
}
DEFAULT_TICKERS = UNIVERSES["us"]

# ══════════════════════════════════════════════════════════════════════════════
#  INDICATORS
# ══════════════════════════════════════════════════════════════════════════════

def compute_adx(high, low, close, period=14):
    prev_close = close.shift(1)
    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)

    dm_plus = pd.Series(
        np.where((high - high.shift(1)) > (low.shift(1) - low),
                 np.maximum(high - high.shift(1), 0), 0),
        index=close.index, dtype=float)
    dm_minus = pd.Series(
        np.where((low.shift(1) - low) > (high - high.shift(1)),
                 np.maximum(low.shift(1) - low, 0), 0),
        index=close.index, dtype=float)

    atr = tr.ewm(alpha=1/period, adjust=False).mean()
    di_plus = 100 * dm_plus.ewm(alpha=1/period, adjust=False).mean() / atr
    di_minus = 100 * dm_minus.ewm(alpha=1/period, adjust=False).mean() / atr
    denom = (di_plus + di_minus).replace(0, np.nan)
    dx = (100 * (di_plus - di_minus).abs() / denom).fillna(0)
    return dx.ewm(alpha=1/period, adjust=False).mean()


def compute_atr(high, low, close, period=14):
    prev_close = close.shift(1)
    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr.ewm(alpha=1/period, adjust=False).mean()


# ══════════════════════════════════════════════════════════════════════════════
#  SIGNAL GENERATION
# ══════════════════════════════════════════════════════════════════════════════

def compute_crossover_signal(prices, fast, slow, kind="EMA"):
    if kind == "EMA":
        ma_fast = prices.ewm(span=fast, adjust=False).mean()
        ma_slow = prices.ewm(span=slow, adjust=False).mean()
    else:
        ma_fast = prices.rolling(fast).mean()
        ma_slow = prices.rolling(slow).mean()
    signal = (ma_fast > ma_slow).astype(int)
    return signal.shift(1).fillna(0)


def apply_adx_filter(signal, adx, threshold=25.0):
    return signal * (adx > threshold).astype(int)


def apply_vix_filter(signal, vix_close, threshold=25.0):
    vix_aligned = vix_close.reindex(signal.index, method="ffill")
    return signal * (vix_aligned < threshold).astype(int)


def apply_trailing_stop(base_signal, prices, atr, atr_mult=2.5):
    prices_arr = prices.values
    atr_arr = atr.values
    base_arr = base_signal.values
    n = len(prices_arr)
    position = np.zeros(n)
    in_trade = False
    peak_price = 0.0

    for i in range(1, n):
        if not in_trade:
            if base_arr[i] == 1:
                in_trade = True
                peak_price = prices_arr[i]
                position[i] = 1
        else:
            if prices_arr[i] > peak_price:
                peak_price = prices_arr[i]
            stop_level = peak_price - atr_mult * atr_arr[i]
            if prices_arr[i] < stop_level or base_arr[i] == 0:
                in_trade = False
                position[i] = 0
            else:
                position[i] = 1

    return pd.Series(position, index=prices.index, dtype=float)


def apply_inverse_vol_sizing(signal, atr, prices, max_weight=1.5):
    pct_atr = atr / prices
    median_atr = pct_atr.median()
    raw_weight = median_atr / pct_atr
    weight = raw_weight.clip(upper=max_weight)
    return signal * weight


# ══════════════════════════════════════════════════════════════════════════════
#  BACKTEST ENGINE
# ══════════════════════════════════════════════════════════════════════════════

def backtest(prices, signal, rf_daily=None):
    daily_ret = prices.pct_change().fillna(0)
    if rf_daily is not None:
        rf_aligned = rf_daily.reindex(prices.index, method="ffill").fillna(0)
        strat_ret = daily_ret * signal + rf_aligned * (1 - signal)
    else:
        strat_ret = daily_ret * signal
    equity = (1 + strat_ret).cumprod()
    bh_equity = (1 + daily_ret).cumprod()
    return pd.DataFrame({
        "price": prices, "signal": signal, "daily_ret": daily_ret,
        "strat_ret": strat_ret, "equity": equity, "bh_equity": bh_equity,
    })


def extract_trades(df, ticker=""):
    in_market = (df["signal"] > 0).astype(int)
    transitions = in_market.diff().fillna(0)
    trades = []
    entry_date = None
    entry_price = None

    for date, val in transitions.items():
        if val == 1:
            entry_date = date
            entry_price = df.loc[date, "price"]
        elif val == -1 and entry_date is not None:
            exit_price = df.loc[date, "price"]
            ret = (exit_price / entry_price) - 1
            holding_days = (date - entry_date).days
            trades.append({
                "ticker": ticker,
                "entry_date": entry_date.strftime("%Y-%m-%d"),
                "exit_date": date.strftime("%Y-%m-%d"),
                "entry_price": round(entry_price, 2),
                "exit_price": round(exit_price, 2),
                "return_pct": round(ret * 100, 2),
                "holding_days": holding_days,
            })
            entry_date = None
            entry_price = None

    return trades


def performance_stats(df, label):
    r = df["strat_ret"] if label != "Buy & Hold" else df["daily_ret"]
    eq = df["equity"] if label != "Buy & Hold" else df["bh_equity"]

    total_ret = eq.iloc[-1] - 1
    n_years = len(r) / 252
    cagr = eq.iloc[-1] ** (1 / n_years) - 1 if n_years > 0 else 0
    vol = r.std() * np.sqrt(252)
    sharpe = (r.mean() * 252) / vol if vol > 0 else 0
    drawdown = eq / eq.cummax() - 1
    max_dd = drawdown.min()
    calmar = cagr / abs(max_dd) if max_dd != 0 else 0
    win_days = (r > 0).sum() / max((r != 0).sum(), 1)
    in_market = (df["signal"] > 0).astype(int) if label != "Buy & Hold" else pd.Series(1, index=df.index)
    trades = int(in_market.diff().abs().sum() / 2) if label != "Buy & Hold" else 1
    time_in_market = (df["signal"] > 0).mean() if label != "Buy & Hold" else 1.0

    return {
        "label": label, "total_ret": total_ret, "cagr": cagr,
        "volatility": vol, "sharpe": sharpe, "max_dd": max_dd,
        "calmar": calmar, "win_rate": win_days, "trades": trades,
        "time_in_market": time_in_market,
        "equity": eq, "drawdown": drawdown,
    }


# ══════════════════════════════════════════════════════════════════════════════
#  RUN STRATEGY ACROSS MULTIPLE ASSETS
# ══════════════════════════════════════════════════════════════════════════════

def run_multi_asset(tickers, start, end, fast, slow, kind,
                    adx_threshold, vix_threshold, atr_mult,
                    use_adx, use_vix, use_atr, rf_rate=None,
                    use_vol_sizing=False, max_weight=1.5):

    # Download VIX once
    vix_data = None
    if use_vix:
        print("Downloading VIX data ...", end=" ", flush=True)
        vix_raw = yf.download("^VIX", start=start, end=end,
                              auto_adjust=True, progress=False)
        if isinstance(vix_raw.columns, pd.MultiIndex):
            vix_raw.columns = vix_raw.columns.droplevel(1)
        vix_data = vix_raw["Close"].squeeze().astype(float)
        print(f"done ({len(vix_data)} days)")

    # Download risk-free rate (3-month T-bill)
    rf_daily = None
    if rf_rate == "historical":
        print("Downloading T-bill rate (^IRX) ...", end=" ", flush=True)
        irx_raw = yf.download("^IRX", start=start, end=end,
                              auto_adjust=True, progress=False)
        if not irx_raw.empty:
            if isinstance(irx_raw.columns, pd.MultiIndex):
                irx_raw.columns = irx_raw.columns.droplevel(1)
            irx_annual = irx_raw["Close"].squeeze().astype(float) / 100
            rf_daily = irx_annual / 252
            print(f"done ({len(rf_daily)} days, avg {irx_annual.mean()*100:.2f}%)")
        else:
            print("failed — falling back to 0%")
    elif rf_rate is not None:
        rf_daily_fixed = float(rf_rate) / 100 / 252
        rf_daily = pd.Series(rf_daily_fixed, index=pd.date_range(start, end, freq="B"))
        print(f"Using fixed risk-free rate: {float(rf_rate):.1f}% annual ({rf_daily_fixed*10000:.2f} bps/day)")

    results = {}
    all_trades = []

    for ticker in tickers:
        print(f"  {ticker}: downloading ...", end=" ", flush=True)
        raw = yf.download(ticker, start=start, end=end,
                          auto_adjust=True, progress=False)
        if raw.empty:
            print(f"no data, skipping")
            continue

        if isinstance(raw.columns, pd.MultiIndex):
            raw.columns = raw.columns.droplevel(1)

        prices = raw["Close"].squeeze().astype(float)
        high = raw["High"].squeeze().astype(float)
        low = raw["Low"].squeeze().astype(float)

        # Trim to valid window
        valid_start = prices.index[slow - 1] if len(prices) > slow else prices.index[0]
        prices = prices[valid_start:]
        high = high[valid_start:]
        low = low[valid_start:]

        # Base crossover signal
        signal = compute_crossover_signal(prices, fast, slow, kind)

        # Layer 1: ADX filter
        if use_adx:
            adx = compute_adx(high, low, prices)
            signal = apply_adx_filter(signal, adx, adx_threshold)

        # Layer 2: VIX regime filter
        if use_vix and vix_data is not None:
            signal = apply_vix_filter(signal, vix_data, vix_threshold)

        # Layer 3: ATR trailing stop
        atr = compute_atr(high, low, prices)
        if use_atr:
            signal = apply_trailing_stop(signal, prices, atr, atr_mult)

        # Layer 4: Inverse volatility sizing
        if use_vol_sizing:
            signal = apply_inverse_vol_sizing(signal, atr, prices, max_weight)

        # Backtest
        df = backtest(prices, signal, rf_daily=rf_daily)
        strat_stats = performance_stats(df, f"{ticker}")
        bh_stats = performance_stats(df, "Buy & Hold")

        # Extract trades
        trades = extract_trades(df, ticker)
        all_trades.extend(trades)

        results[ticker] = {
            "strategy": strat_stats,
            "buyhold": bh_stats,
            "df": df,
            "prices": prices,
            "trades": trades,
        }
        n_trades = len(trades)
        sharpe = strat_stats["sharpe"]
        print(f"done  |  Sharpe: {sharpe:.2f}  |  Trades: {n_trades}  |  "
              f"Time in market: {strat_stats['time_in_market']*100:.0f}%")

    return results, all_trades, vix_data


# ══════════════════════════════════════════════════════════════════════════════
#  DISPLAY & EXPORT
# ══════════════════════════════════════════════════════════════════════════════

def print_summary_table(results, kind, fast, slow,
                        use_adx, use_vix, use_atr,
                        adx_threshold, vix_threshold, atr_mult):

    layers = f"{kind} {fast}/{slow}"
    if use_adx:
        layers += f" + ADX>{adx_threshold:.0f}"
    if use_vix:
        layers += f" + VIX<{vix_threshold:.0f}"
    if use_atr:
        layers += f" + ATR stop (x{atr_mult})"

    print(f"\n{'='*100}")
    print(f"  SYSTEMATIC MOMENTUM & REGIME STRATEGY  —  {layers}")
    print(f"{'='*100}\n")

    header = (f"{'Ticker':<8} {'Total':>9} {'CAGR':>8} {'Sharpe':>8} "
              f"{'MaxDD':>8} {'Calmar':>8} {'WinRate':>8} {'Trades':>7} "
              f"{'InMkt':>7}  {'B&H':>9} {'Alpha':>9}")
    print(header)
    print("-" * len(header))

    for ticker, data in results.items():
        s = data["strategy"]
        bh = data["buyhold"]
        alpha = s["cagr"] - bh["cagr"]
        print(f"{ticker:<8} {s['total_ret']*100:>+8.1f}% {s['cagr']*100:>7.2f}% "
              f"{s['sharpe']:>8.2f} {s['max_dd']*100:>7.1f}% {s['calmar']:>8.2f} "
              f"{s['win_rate']*100:>7.1f}% {s['trades']:>7} "
              f"{s['time_in_market']*100:>6.0f}%  {bh['total_ret']*100:>+8.1f}% "
              f"{alpha*100:>+8.2f}%")

    print("-" * len(header))

    # Averages
    avg_sharpe = np.mean([d["strategy"]["sharpe"] for d in results.values()])
    avg_dd = np.mean([d["strategy"]["max_dd"] for d in results.values()])
    avg_alpha = np.mean([d["strategy"]["cagr"] - d["buyhold"]["cagr"]
                         for d in results.values()])
    avg_in_mkt = np.mean([d["strategy"]["time_in_market"] for d in results.values()])

    print(f"\n  Cross-asset averages:")
    print(f"    Sharpe:         {avg_sharpe:.2f}")
    print(f"    Max Drawdown:   {avg_dd*100:.1f}%")
    print(f"    Alpha vs B&H:   {avg_alpha*100:+.2f}%  (CAGR)")
    print(f"    Time in market: {avg_in_mkt*100:.0f}%")


def print_trade_summary(all_trades):
    if not all_trades:
        return
    df = pd.DataFrame(all_trades)
    print(f"\n  Trade-level statistics ({len(all_trades)} total trades):")
    print(f"    Avg return:     {df['return_pct'].mean():+.2f}%")
    print(f"    Median return:  {df['return_pct'].median():+.2f}%")
    print(f"    Win rate:       {(df['return_pct'] > 0).mean()*100:.1f}%")
    print(f"    Best trade:     {df['return_pct'].max():+.2f}%")
    print(f"    Worst trade:    {df['return_pct'].min():+.2f}%")
    print(f"    Avg holding:    {df['holding_days'].mean():.0f} days")
    print(f"    Profit factor:  ", end="")
    gains = df.loc[df["return_pct"] > 0, "return_pct"].sum()
    losses = abs(df.loc[df["return_pct"] < 0, "return_pct"].sum())
    pf = gains / losses if losses > 0 else float("inf")
    print(f"{pf:.2f}")


def export_trades_csv(all_trades, filepath):
    if not all_trades:
        print("  No trades to export.")
        return
    df = pd.DataFrame(all_trades)
    df.to_csv(filepath, index=False)
    print(f"\n  Trade log exported -> {filepath}  ({len(df)} trades)")


# ══════════════════════════════════════════════════════════════════════════════
#  PLOTTING
# ══════════════════════════════════════════════════════════════════════════════

def pct_fmt(x, _):
    return f"{x*100:.0f}%"

def plot_multi_asset_dashboard(results, vix_data, start, end,
                               kind, fast, slow,
                               use_adx, use_vix, use_atr,
                               adx_threshold, vix_threshold, atr_mult):

    plt.style.use("dark_background")
    n_tickers = len(results)
    fig = plt.figure(figsize=(22, 14), facecolor=DARK_BG)
    fig.patch.set_facecolor(DARK_BG)

    gs = gridspec.GridSpec(
        3, 2, figure=fig,
        height_ratios=[1.2, 1.8, 1.4],
        hspace=0.45, wspace=0.3,
        left=0.06, right=0.96, top=0.90, bottom=0.06
    )

    layers = f"{kind} {fast}/{slow}"
    if use_adx:
        layers += f" + ADX>{adx_threshold:.0f}"
    if use_vix:
        layers += f" + VIX<{vix_threshold:.0f}"
    if use_atr:
        layers += f" + ATR stop"

    fig.text(0.5, 0.955, "Systematic Momentum & Regime Strategy",
             ha="center", fontsize=20, fontweight="bold",
             color=TEXT_PRI, fontfamily="monospace")
    fig.text(0.5, 0.932, f"{start} -> {end}  |  {layers}",
             ha="center", fontsize=11, color=TEXT_SEC, fontfamily="monospace")

    # ── 1. VIX regime panel ────────────────────────────────────────────────
    ax_vix = fig.add_subplot(gs[0, :])
    ax_vix.set_facecolor(PANEL_BG)
    if vix_data is not None:
        vix_plot = vix_data.loc[vix_data.index >= start]
        ax_vix.plot(vix_plot.index, vix_plot.values, color=PURPLE, lw=1.2, label="VIX")
        ax_vix.axhline(y=vix_threshold, color=RED, lw=1.0, linestyle="--",
                       label=f"Threshold = {vix_threshold:.0f}")
        ax_vix.fill_between(vix_plot.index, vix_plot.values, vix_threshold,
                            where=(vix_plot.values < vix_threshold),
                            color=GREEN, alpha=0.12, label="Low vol: signals ON")
        ax_vix.fill_between(vix_plot.index, vix_plot.values, vix_threshold,
                            where=(vix_plot.values >= vix_threshold),
                            color=RED, alpha=0.12, label="High vol: signals OFF")
        pct_low = (vix_plot < vix_threshold).mean() * 100
        ax_vix.set_title(f"VIX Regime Filter  —  signals active {pct_low:.0f}% of period",
                         color=TEXT_PRI, fontsize=10, pad=6, loc="left")
    else:
        ax_vix.text(0.5, 0.5, "VIX filter disabled", ha="center", va="center",
                    color=TEXT_SEC, fontsize=14, transform=ax_vix.transAxes)
    ax_vix.legend(loc="upper right", fontsize=8, facecolor=PANEL_BG,
                  edgecolor=BORDER, labelcolor=TEXT_PRI)
    ax_vix.tick_params(colors=TEXT_SEC, labelsize=8)
    ax_vix.spines[:].set_edgecolor(BORDER)
    ax_vix.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))

    # ── 2. Equity curves ──────────────────────────────────────────────────
    ax_eq = fig.add_subplot(gs[1, 0])
    ax_eq.set_facecolor(PANEL_BG)
    for ticker, data in results.items():
        eq = data["strategy"]["equity"]
        col = TICKER_COLORS.get(ticker, TEXT_PRI)
        ret = data["strategy"]["total_ret"]
        ax_eq.plot(eq.index, eq.values, color=col, lw=1.5,
                   label=f"{ticker} ({ret*100:+.0f}%)")
    ax_eq.set_title("Strategy Equity Curves", color=TEXT_PRI, fontsize=10,
                    pad=6, loc="left")
    ax_eq.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:.1f}x"))
    ax_eq.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax_eq.tick_params(colors=TEXT_SEC, labelsize=8)
    ax_eq.legend(loc="upper left", fontsize=7, facecolor=PANEL_BG,
                 edgecolor=BORDER, labelcolor=TEXT_PRI)
    ax_eq.spines[:].set_edgecolor(BORDER)

    # ── 3. Drawdowns ──────────────────────────────────────────────────────
    ax_dd = fig.add_subplot(gs[1, 1])
    ax_dd.set_facecolor(PANEL_BG)
    for ticker, data in results.items():
        dd = data["strategy"]["drawdown"]
        col = TICKER_COLORS.get(ticker, TEXT_PRI)
        ax_dd.fill_between(dd.index, dd.values, 0, color=col, alpha=0.15)
        ax_dd.plot(dd.index, dd.values, color=col, lw=1.0,
                   label=f"{ticker} ({data['strategy']['max_dd']*100:.1f}%)")
    ax_dd.set_title("Drawdown from Peak", color=TEXT_PRI, fontsize=10,
                    pad=6, loc="left")
    ax_dd.yaxis.set_major_formatter(FuncFormatter(pct_fmt))
    ax_dd.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax_dd.tick_params(colors=TEXT_SEC, labelsize=8)
    ax_dd.legend(loc="lower left", fontsize=7, facecolor=PANEL_BG,
                 edgecolor=BORDER, labelcolor=TEXT_PRI)
    ax_dd.spines[:].set_edgecolor(BORDER)

    # ── 4. Performance comparison bar chart ───────────────────────────────
    ax_bar = fig.add_subplot(gs[2, 0])
    ax_bar.set_facecolor(PANEL_BG)
    tickers_list = list(results.keys())
    x_pos = np.arange(len(tickers_list))
    strat_sharpes = [results[t]["strategy"]["sharpe"] for t in tickers_list]
    colors = [TICKER_COLORS.get(t, TEXT_PRI) for t in tickers_list]
    bars = ax_bar.bar(x_pos, strat_sharpes, color=colors, alpha=0.8, width=0.6)
    ax_bar.axhline(y=0, color=BORDER, lw=0.8)
    ax_bar.set_xticks(x_pos)
    ax_bar.set_xticklabels(tickers_list, fontsize=9, color=TEXT_PRI)
    ax_bar.set_title("Sharpe Ratio by Asset", color=TEXT_PRI, fontsize=10,
                     pad=6, loc="left")
    ax_bar.tick_params(colors=TEXT_SEC, labelsize=8)
    ax_bar.spines[:].set_edgecolor(BORDER)
    for bar, val in zip(bars, strat_sharpes):
        ax_bar.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
                    f"{val:.2f}", ha="center", va="bottom", color=TEXT_PRI,
                    fontsize=8, fontweight="bold")

    # ── 5. Alpha vs Buy & Hold ────────────────────────────────────────────
    ax_alpha = fig.add_subplot(gs[2, 1])
    ax_alpha.set_facecolor(PANEL_BG)
    alphas = [(results[t]["strategy"]["cagr"] - results[t]["buyhold"]["cagr"]) * 100
              for t in tickers_list]
    bar_colors = [GREEN if a >= 0 else RED for a in alphas]
    bars = ax_alpha.bar(x_pos, alphas, color=bar_colors, alpha=0.8, width=0.6)
    ax_alpha.axhline(y=0, color=BORDER, lw=0.8)
    ax_alpha.set_xticks(x_pos)
    ax_alpha.set_xticklabels(tickers_list, fontsize=9, color=TEXT_PRI)
    ax_alpha.set_title("Alpha vs Buy & Hold (CAGR, %)", color=TEXT_PRI,
                       fontsize=10, pad=6, loc="left")
    ax_alpha.tick_params(colors=TEXT_SEC, labelsize=8)
    ax_alpha.spines[:].set_edgecolor(BORDER)
    for bar, val in zip(bars, alphas):
        va = "bottom" if val >= 0 else "top"
        offset = 0.15 if val >= 0 else -0.15
        ax_alpha.text(bar.get_x() + bar.get_width()/2, bar.get_height() + offset,
                      f"{val:+.1f}%", ha="center", va=va, color=TEXT_PRI,
                      fontsize=8, fontweight="bold")

    output_path = os.path.join(os.path.dirname(__file__), "output",
                               "strategy_dashboard.png")
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.savefig(output_path, dpi=150, bbox_inches="tight", facecolor=DARK_BG)
    print(f"\n  Dashboard saved -> {output_path}")
    plt.show()


# ══════════════════════════════════════════════════════════════════════════════
#  WALK-FORWARD VALIDATION
# ══════════════════════════════════════════════════════════════════════════════

def run_walk_forward(results, window_years=3, step_years=1):
    print(f"\n{'='*100}")
    print(f"  WALK-FORWARD VALIDATION  —  {window_years}-year rolling windows, {step_years}-year step")
    print(f"{'='*100}\n")

    all_windows = []

    for ticker, data in results.items():
        df = data["df"]
        start_year = df.index[0].year
        end_year = df.index[-1].year

        windows = []
        y = start_year
        while y + window_years <= end_year + 1:
            w_start = f"{y}-01-01"
            w_end = f"{y + window_years}-01-01"
            subset = df.loc[w_start:w_end]
            if len(subset) < 100:
                y += step_years
                continue

            r = subset["strat_ret"]
            eq = (1 + r).cumprod()
            bh_r = subset["daily_ret"]
            bh_eq = (1 + bh_r).cumprod()

            n_years = len(r) / 252
            vol = r.std() * np.sqrt(252)
            sharpe = (r.mean() * 252) / vol if vol > 0 else 0
            dd = (eq / eq.cummax() - 1).min()
            cagr = eq.iloc[-1] ** (1 / n_years) - 1 if n_years > 0 else 0

            bh_vol = bh_r.std() * np.sqrt(252)
            bh_sharpe = (bh_r.mean() * 252) / bh_vol if bh_vol > 0 else 0
            bh_dd = (bh_eq / bh_eq.cummax() - 1).min()

            in_mkt = (subset["signal"] > 0).mean()

            windows.append({
                "ticker": ticker, "period": f"{y}-{y+window_years}",
                "sharpe": sharpe, "max_dd": dd, "cagr": cagr,
                "bh_sharpe": bh_sharpe, "bh_dd": bh_dd,
                "in_mkt": in_mkt,
            })
            y += step_years

        if not windows:
            continue

        print(f"  {ticker}:")
        print(f"    {'Period':<12} {'Sharpe':>8} {'B&H Shp':>9} {'MaxDD':>8} {'B&H DD':>8} {'CAGR':>8} {'InMkt':>7}")
        print(f"    {'-'*62}")
        for w in windows:
            print(f"    {w['period']:<12} {w['sharpe']:>8.2f} {w['bh_sharpe']:>9.2f} "
                  f"{w['max_dd']*100:>7.1f}% {w['bh_dd']*100:>7.1f}% "
                  f"{w['cagr']*100:>7.2f}% {w['in_mkt']*100:>6.0f}%")

        sharpes = [w["sharpe"] for w in windows]
        dds = [w["max_dd"] for w in windows]
        positive_sharpe = sum(1 for s in sharpes if s > 0)
        beat_bh = sum(1 for w in windows if w["sharpe"] > w["bh_sharpe"])
        print(f"    {'-'*62}")
        print(f"    Sharpe range: {min(sharpes):.2f} to {max(sharpes):.2f}  |  "
              f"Positive: {positive_sharpe}/{len(sharpes)}  |  "
              f"Beat B&H: {beat_bh}/{len(sharpes)}  |  "
              f"Max DD range: {min(dds)*100:.1f}% to {max(dds)*100:.1f}%\n")

        all_windows.extend(windows)

    if all_windows:
        all_sharpes = [w["sharpe"] for w in all_windows]
        all_beat = sum(1 for w in all_windows if w["sharpe"] > w["bh_sharpe"])
        all_positive = sum(1 for s in all_sharpes if s > 0)
        all_dds = [w["max_dd"] for w in all_windows]
        print(f"  {'='*62}")
        print(f"  AGGREGATE ({len(all_windows)} windows across {len(results)} assets):")
        print(f"    Positive Sharpe:    {all_positive}/{len(all_windows)} ({all_positive/len(all_windows)*100:.0f}%)")
        print(f"    Beat buy-and-hold:  {all_beat}/{len(all_windows)} ({all_beat/len(all_windows)*100:.0f}%)")
        print(f"    Sharpe range:       {min(all_sharpes):.2f} to {max(all_sharpes):.2f}")
        print(f"    Median Sharpe:      {np.median(all_sharpes):.2f}")
        print(f"    Max DD range:       {min(all_dds)*100:.1f}% to {max(all_dds)*100:.1f}%")
        print(f"    Median Max DD:      {np.median(all_dds)*100:.1f}%")

    return all_windows


def plot_walk_forward(all_windows, window_years):
    if not all_windows:
        return

    tickers = list(dict.fromkeys(w["ticker"] for w in all_windows))

    plt.style.use("dark_background")
    fig, axes = plt.subplots(2, 2, figsize=(18, 10), facecolor=DARK_BG)
    fig.patch.set_facecolor(DARK_BG)
    fig.suptitle(f"Walk-Forward Validation  —  {window_years}-year rolling windows",
                 fontsize=16, fontweight="bold", color=TEXT_PRI, fontfamily="monospace", y=0.96)

    for ax in axes.flat:
        ax.set_facecolor(PANEL_BG)
        ax.tick_params(colors=TEXT_SEC, labelsize=8)
        ax.spines[:].set_edgecolor(BORDER)

    # ── Panel 1: Sharpe by window per ticker ──────────────────────────────
    ax1 = axes[0, 0]
    for ticker in tickers:
        tw = [w for w in all_windows if w["ticker"] == ticker]
        periods = [w["period"] for w in tw]
        sharpes = [w["sharpe"] for w in tw]
        col = TICKER_COLORS.get(ticker, TEXT_PRI)
        ax1.plot(periods, sharpes, color=col, marker="o", markersize=5, lw=1.5, label=ticker)
    ax1.axhline(y=0, color=RED, lw=0.8, linestyle="--", alpha=0.5)
    ax1.axhline(y=1, color=TEXT_SEC, lw=0.8, linestyle=":", alpha=0.4)
    ax1.set_title("Strategy Sharpe by Window", color=TEXT_PRI, fontsize=10, pad=6, loc="left")
    ax1.set_ylabel("Sharpe", color=TEXT_SEC, fontsize=9)
    ax1.legend(loc="upper left", fontsize=7, facecolor=PANEL_BG, edgecolor=BORDER, labelcolor=TEXT_PRI)
    ax1.tick_params(axis="x", rotation=45)

    # ── Panel 2: Strategy Sharpe vs B&H Sharpe (scatter) ──────────────────
    ax2 = axes[0, 1]
    for ticker in tickers:
        tw = [w for w in all_windows if w["ticker"] == ticker]
        strat_s = [w["sharpe"] for w in tw]
        bh_s = [w["bh_sharpe"] for w in tw]
        col = TICKER_COLORS.get(ticker, TEXT_PRI)
        ax2.scatter(bh_s, strat_s, color=col, s=40, alpha=0.8, label=ticker, edgecolors="white", linewidths=0.3)
    lims = [min(ax2.get_xlim()[0], ax2.get_ylim()[0]) - 0.1,
            max(ax2.get_xlim()[1], ax2.get_ylim()[1]) + 0.1]
    ax2.plot(lims, lims, color=TEXT_SEC, lw=0.8, linestyle="--", alpha=0.5)
    ax2.set_xlim(lims)
    ax2.set_ylim(lims)
    ax2.set_xlabel("Buy & Hold Sharpe", color=TEXT_SEC, fontsize=9)
    ax2.set_ylabel("Strategy Sharpe", color=TEXT_SEC, fontsize=9)
    ax2.set_title("Strategy vs Buy & Hold Sharpe (above line = strategy wins)",
                  color=TEXT_PRI, fontsize=10, pad=6, loc="left")
    ax2.legend(loc="upper left", fontsize=7, facecolor=PANEL_BG, edgecolor=BORDER, labelcolor=TEXT_PRI)

    # ── Panel 3: Max DD comparison ────────────────────────────────────────
    ax3 = axes[1, 0]
    for ticker in tickers:
        tw = [w for w in all_windows if w["ticker"] == ticker]
        periods = [w["period"] for w in tw]
        strat_dd = [w["max_dd"] * 100 for w in tw]
        bh_dd = [w["bh_dd"] * 100 for w in tw]
        col = TICKER_COLORS.get(ticker, TEXT_PRI)
        ax3.plot(periods, strat_dd, color=col, marker="o", markersize=5, lw=1.5, label=f"{ticker} strategy")
        ax3.plot(periods, bh_dd, color=col, marker="x", markersize=5, lw=0.8, linestyle=":", alpha=0.4)
    ax3.set_title("Max Drawdown by Window (solid=strategy, dotted=B&H)",
                  color=TEXT_PRI, fontsize=10, pad=6, loc="left")
    ax3.set_ylabel("Max Drawdown %", color=TEXT_SEC, fontsize=9)
    ax3.legend(loc="lower left", fontsize=6, facecolor=PANEL_BG, edgecolor=BORDER, labelcolor=TEXT_PRI, ncol=2)
    ax3.tick_params(axis="x", rotation=45)

    # ── Panel 4: Sharpe distribution histogram ────────────────────────────
    ax4 = axes[1, 1]
    all_sharpes = [w["sharpe"] for w in all_windows]
    all_bh_sharpes = [w["bh_sharpe"] for w in all_windows]
    ax4.hist(all_sharpes, bins=15, color=BLUE, alpha=0.7, label=f"Strategy (median {np.median(all_sharpes):.2f})", edgecolor=DARK_BG)
    ax4.hist(all_bh_sharpes, bins=15, color=RED, alpha=0.4, label=f"Buy & Hold (median {np.median(all_bh_sharpes):.2f})", edgecolor=DARK_BG)
    ax4.axvline(x=0, color=TEXT_SEC, lw=0.8, linestyle="--", alpha=0.5)
    ax4.set_title("Sharpe Distribution (all windows, all assets)",
                  color=TEXT_PRI, fontsize=10, pad=6, loc="left")
    ax4.set_xlabel("Sharpe Ratio", color=TEXT_SEC, fontsize=9)
    ax4.set_ylabel("Count", color=TEXT_SEC, fontsize=9)
    ax4.legend(loc="upper right", fontsize=8, facecolor=PANEL_BG, edgecolor=BORDER, labelcolor=TEXT_PRI)

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    output_path = os.path.join(os.path.dirname(__file__), "output", "walk_forward.png")
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.savefig(output_path, dpi=150, bbox_inches="tight", facecolor=DARK_BG)
    print(f"\n  Walk-forward chart saved -> {output_path}")
    plt.show()


# ══════════════════════════════════════════════════════════════════════════════
#  CLI
# ══════════════════════════════════════════════════════════════════════════════

def parse_args():
    parser = argparse.ArgumentParser(
        description="Systematic Momentum & Regime Strategy — multi-asset backtest",
        formatter_class=argparse.RawDescriptionHelpFormatter)

    today = datetime.today().strftime("%Y-%m-%d")
    ten_ago = (datetime.today() - timedelta(days=365 * 10)).strftime("%Y-%m-%d")

    parser.add_argument("--universe", default=None, choices=["us", "intl", "all"],
                        help="Preset ticker universe: us, intl, or all (overrides --tickers)")
    parser.add_argument("--tickers", nargs="+", default=DEFAULT_TICKERS,
                        help="Tickers to backtest (default: SPY QQQ XLK XLF XLE XLV XLI)")
    parser.add_argument("--start", default=ten_ago,
                        help="Start date YYYY-MM-DD (default: 10 years ago)")
    parser.add_argument("--end", default=today,
                        help="End date YYYY-MM-DD (default: today)")
    parser.add_argument("--fast", default=50, type=int, help="Fast MA window (default: 50)")
    parser.add_argument("--slow", default=200, type=int, help="Slow MA window (default: 200)")
    parser.add_argument("--kind", default="EMA", choices=["EMA", "SMA"],
                        help="Moving average type (default: EMA)")
    parser.add_argument("--adx-threshold", default=25.0, type=float,
                        help="ADX threshold for trend filter (default: 25)")
    parser.add_argument("--vix-threshold", default=25.0, type=float,
                        help="VIX threshold — suppress signals above this level (default: 25)")
    parser.add_argument("--atr-mult", default=2.5, type=float,
                        help="ATR trailing stop multiplier (default: 2.5)")
    parser.add_argument("--no-adx", action="store_true", help="Disable ADX filter")
    parser.add_argument("--no-vix", action="store_true", help="Disable VIX regime filter")
    parser.add_argument("--no-atr", action="store_true", help="Disable ATR trailing stop")
    parser.add_argument("--no-plot", action="store_true", help="Skip dashboard chart")
    parser.add_argument("--export-trades", action="store_true",
                        help="Export trade log to CSV")
    parser.add_argument("--rf-rate", default=None,
                        help="Risk-free rate: 'historical' for T-bill data, "
                             "or a number (e.g. 4.5) for fixed annual %% (default: none)")
    parser.add_argument("--vol-sizing", action="store_true",
                        help="Enable inverse-volatility position sizing")
    parser.add_argument("--max-weight", default=1.5, type=float,
                        help="Max position weight for vol sizing (default: 1.5)")
    parser.add_argument("--walk-forward", action="store_true",
                        help="Run walk-forward validation with rolling 3-year windows")
    parser.add_argument("--wf-window", default=3, type=int,
                        help="Walk-forward window size in years (default: 3)")
    parser.add_argument("--wf-step", default=1, type=int,
                        help="Walk-forward step size in years (default: 1)")
    return parser.parse_args()


# ══════════════════════════════════════════════════════════════════════════════
#  MAIN
# ══════════════════════════════════════════════════════════════════════════════

def main():
    args = parse_args()

    if args.universe:
        args.tickers = UNIVERSES[args.universe]

    use_adx = not args.no_adx
    use_vix = not args.no_vix
    use_atr = not args.no_atr

    layers = f"{args.kind} {args.fast}/{args.slow}"
    if use_adx:
        layers += f" + ADX>{args.adx_threshold:.0f}"
    if use_vix:
        layers += f" + VIX<{args.vix_threshold:.0f}"
    if use_atr:
        layers += f" + ATR stop (x{args.atr_mult})"
    if args.vol_sizing:
        layers += f" + InvVol sizing (cap {args.max_weight}x)"

    rf_label = "none (cash earns 0%)"
    if args.rf_rate == "historical":
        rf_label = "historical T-bill (^IRX)"
    elif args.rf_rate is not None:
        rf_label = f"fixed {float(args.rf_rate):.1f}% annual"

    universe_label = args.universe.upper() if args.universe else "custom"

    print(f"""
{'='*60}
  Systematic Momentum & Regime Strategy
{'='*60}
  Universe: {universe_label}
  Tickers : {', '.join(args.tickers)}
  Period  : {args.start} -> {args.end}
  Layers  : {layers}
  Rf rate : {rf_label}
{'='*60}
""")

    results, all_trades, vix_data = run_multi_asset(
        tickers=args.tickers,
        start=args.start, end=args.end,
        fast=args.fast, slow=args.slow, kind=args.kind,
        adx_threshold=args.adx_threshold,
        vix_threshold=args.vix_threshold,
        atr_mult=args.atr_mult,
        use_adx=use_adx, use_vix=use_vix, use_atr=use_atr,
        rf_rate=args.rf_rate,
        use_vol_sizing=args.vol_sizing, max_weight=args.max_weight,
    )

    if not results:
        print("No data returned for any ticker.")
        sys.exit(1)

    print_summary_table(results, args.kind, args.fast, args.slow,
                        use_adx, use_vix, use_atr,
                        args.adx_threshold, args.vix_threshold, args.atr_mult)
    print_trade_summary(all_trades)

    if args.walk_forward:
        wf_windows = run_walk_forward(results, window_years=args.wf_window, step_years=args.wf_step)
        if not args.no_plot and wf_windows:
            plot_walk_forward(wf_windows, args.wf_window)

    if args.export_trades:
        output_dir = os.path.join(os.path.dirname(__file__), "output")
        os.makedirs(output_dir, exist_ok=True)
        export_trades_csv(all_trades,
                          os.path.join(output_dir, "trade_log.csv"))

    if not args.no_plot:
        plot_multi_asset_dashboard(
            results, vix_data,
            start=args.start, end=args.end,
            kind=args.kind, fast=args.fast, slow=args.slow,
            use_adx=use_adx, use_vix=use_vix, use_atr=use_atr,
            adx_threshold=args.adx_threshold,
            vix_threshold=args.vix_threshold,
            atr_mult=args.atr_mult,
        )


if __name__ == "__main__":
    main()
