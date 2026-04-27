# Systematic Momentum & Regime Strategy

A multi-asset trend-following framework with VIX-based regime detection, ADX trend filtering, ATR trailing stops, inverse-volatility position sizing, and walk-forward validation.

**Tested across 13 assets (US + international), 104 rolling windows — positive Sharpe in 100% of windows.**

## Thesis

Trend-following momentum strategies outperform in low-to-moderate volatility regimes. When markets panic, momentum breaks — correlations spike, mean-reversion dominates, and gap risk explodes. This strategy systematically identifies momentum entries while suppressing signals during volatility spikes.

## Signal Flow

```
Day opens
  │
  ├─ VIX ≥ 25? ──────→ CASH (overrides everything)
  │
  ├─ EMA50 < EMA200? ─→ CASH (no uptrend)
  │
  ├─ ADX < 25? ───────→ CASH (trend not strong enough)
  │
  └─ All pass ────────→ ENTER LONG (sized by inverse ATR)
                          │
                  While in trade:
                    ├─ Update peak price
                    ├─ Stop = peak - 2.5 × ATR
                    ├─ Price < stop? → EXIT
                    ├─ Any filter flips? → EXIT
                    └─ Otherwise → HOLD
```

## Results — Full Enhancement (13 Assets, 10-Year Backtest)

| Ticker | Region | Total Return | CAGR | Sharpe | Max DD | B&H Max DD | DD Reduction |
|--------|--------|:-----------:|:----:|:------:|:------:|:----------:|:------------:|
| SPY | US | +234.6% | 14.07% | **2.09** | -4.5% | -33.7% | 87% |
| QQQ | US | +331.9% | 17.29% | **1.90** | -10.1% | -35.1% | 71% |
| XLK | US | +397.3% | 19.10% | **1.79** | -9.6% | -33.6% | 72% |
| XLF | US | +107.4% | 8.28% | **1.14** | -6.7% | -42.9% | 84% |
| XLE | US | +169.8% | 11.43% | **1.45** | -9.1% | -66.8% | 86% |
| XLV | US | +149.9% | 10.50% | **1.59** | -5.0% | -28.4% | 82% |
| XLI | US | +149.9% | 10.50% | **1.47** | -6.5% | -42.3% | 85% |
| EWG | Intl | +86.2% | 7.01% | **1.25** | -5.4% | -46.8% | 88% |
| EWJ | Intl | +70.8% | 6.01% | **1.10** | -6.8% | -33.1% | 79% |
| EWA | Intl | +85.1% | 6.94% | **1.36** | -4.8% | -45.5% | 89% |
| EFA | Intl | +91.4% | 7.33% | **1.51** | -3.1% | -34.2% | 91% |
| EEM | Intl | +91.2% | 7.32% | **1.25** | -4.3% | -39.8% | 89% |
| FEZ | Intl | +111.7% | 8.52% | **1.29** | -3.4% | -39.7% | 91% |

**Cross-asset averages:** Sharpe 1.48 | Max DD -6.1% | Time in market 20% | 591 trades

Sharpe beats buy-and-hold on every single asset. Drawdown reduction averages 84%.

## Iterative Improvement Journey

The strategy was built in stages, each adding one enhancement with measurable impact:

### Base Strategy (V1)
EMA 50/200 crossover + ADX > 25 + VIX < 25 + ATR trailing stop (2.5x).

| Metric | V1 |
|--------|:--:|
| Avg Sharpe (7 US assets) | 1.30 |
| Avg Max DD | -8.5% |
| SPY Sharpe | 1.72 |

### + Risk-Free Rate on Cash (V2)
Cash earns the 3-month T-bill rate instead of 0%. The strategy is in cash 75% of the time — this is free return with zero additional risk.

`strat_ret = daily_ret × signal + rf_daily × (1 - signal)`

| Metric | V1 | V2 | Change |
|--------|:--:|:--:|:------:|
| Avg Sharpe | 1.30 | 1.53 | +18% |
| SPY Sharpe | 1.72 | 1.96 | +14% |

### + Inverse Volatility Sizing (V3)
Position size scales by `median_ATR / current_ATR`, capped at 1.5x. Low vol = larger position, high vol = smaller position. Targets constant risk contribution per trade.

| Metric | V2 | V3 | Change |
|--------|:--:|:--:|:------:|
| Avg Sharpe | 1.53 | 1.63 | +7% |
| Avg Max DD | -8.0% | -7.5% | improved |
| SPY Max DD | -5.8% | -4.5% | improved |

### + Out-of-Sample International Testing (V4)
Tested on 6 international ETFs (EWG, EWJ, EWA, EFA, EEM, FEZ) with zero parameter changes. Every asset produced Sharpe > 1.0. Validates that momentum + regime filtering is structural, not US-specific.

### + Walk-Forward Validation (V5)
104 rolling 3-year windows across all 13 assets:

| Metric | Result |
|--------|--------|
| Positive Sharpe | **104/104 (100%)** |
| Beat buy-and-hold | **99/104 (95%)** |
| Median Sharpe | **1.40** |
| Median Max DD | **-4.4%** |

Not a single negative Sharpe across any window, any asset, any region.

## Dashboard

![Strategy Dashboard](output/strategy_dashboard.png)

## Walk-Forward Validation

![Walk-Forward](output/walk_forward.png)

## Why Every Parameter is Standard (Not Optimised)

| Parameter | Value | Source |
|-----------|-------|--------|
| EMA 50/200 | Golden/death cross | Industry standard institutional MAs |
| ADX > 25 | Trend threshold | Wilder (1978) original definition |
| VIX < 25 | Regime filter | ~1 std dev above long-term median (~19) |
| ATR × 2.5 | Trailing stop | Middle of standard 2-3x range |

No parameter was tuned to this dataset. If it had been optimised to e.g. EMA 47/183 with ADX 23.5, the backtest would look better but would break out-of-sample.

## Usage

```bash
# Base strategy on US assets
python strategy.py

# Full enhancement with all features
python strategy.py --rf-rate historical --vol-sizing

# International out-of-sample testing
python strategy.py --universe intl --rf-rate historical

# All assets with walk-forward validation
python strategy.py --universe all --rf-rate historical --vol-sizing --walk-forward

# Export trade log
python strategy.py --export-trades

# Custom parameters
python strategy.py --tickers SPY QQQ --vix-threshold 20 --atr-mult 3.0 --wf-window 5
```

## Requirements

```
pip install yfinance pandas numpy matplotlib
```

## Academic References

- Brock, Lakonishok, LeBaron (1992) — MA-based trading rules produce statistically significant results
- Jegadeesh & Titman (1993) — Momentum factor over 3-12 month horizons
- Carhart (1997) — Momentum as the fourth common factor
- Lo, Mamaysky & Wang (2000) — Statistical framework for technical analysis
- Wilder (1978) — ADX and directional movement system
