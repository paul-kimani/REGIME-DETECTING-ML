# Regime-detecting trading system

A Hidden Markov Model reads the market's regime (trending up, trending down,
ranging or volatile, plus safe-haven for gold) on M15, H1 and H4. The regimes
decide which strategy may trade and how big. Training happens in Python; live
trading runs as a cTrader cBot.

```
research/   Python: load bars, train the HMM, export it, backtest ideas
cbot/       C#: RegimeBot (live trading) and BarExporter (training data)
models/     {SYMBOL}.json, the trained HMM the cBot loads
```

## How it fits together

1. **Export bars from cTrader.** Run the `BarExporter` cBot on a chart of the
   symbol. It writes `{SYMBOL}_M15.csv`, `_H1.csv` and `_H4.csv` to
   `Documents/RegimeBot/data` (columns `timestamp,open,high,low,close,volume`).
2. **Train and export the HMM.** Copy the CSVs into `research/data/`, then:
   ```bash
   cd research
   pip install -r requirements.txt
   python export_model.py --symbol XAUUSD
   ```
   This writes `models/XAUUSD.json`: the scaler, start and transition
   probabilities, means and covariances for each timeframe, the state to
   regime labels, and the persistence and alignment settings.
3. **Run the cBot.** Copy the JSON to `Documents/RegimeBot/` (or set the
   bot's *Model folder*), build `cbot/RegimeBot` in cTrader, and start it on
   the same symbol. cTrader asks you to grant it full access, because on .NET 6
   that is the only access level that lets a cBot read files outside its own
   sandbox (BarExporter asks for the same to write its CSVs).

## What the cBot does on each closed M15 bar

- Updates the four HMM inputs (log return, ATR ratio, 20-bar realised
  volatility, volume ratio) on M15, H1 and H4, each on its own bars, and runs
  the HMM forward filter to get P(regime).
- Accepts a regime change only when it clears both gates: a probability
  threshold for that transition and a number of confirming bars (fewer when
  ATR is high).
- Scores H4/H1/M15 alignment and picks the strategy:
  - any timeframe **volatile**: breakout
  - H4 and H1 in the **same trend**: momentum (currently off, see below)
  - **range** on H4 and/or H1: mean reversion
- Sizes risk as base risk x volatility scalar x circuit breaker x alignment x
  regime age, clipped to 0.2% to 1.5%.
- Manages trades: half off at TP1 with the stop to breakeven, then a 1 ATR
  trail; before TP1, a change of M15 regime closes the trade; a trade still
  under water after its hold limit is closed.
- Circuit breakers: 1.5% daily loss or 3 losses in a row cuts size by 30%;
  2.5% or 5 losses pauses until the next UTC day; 4% daily, 6% weekly or 8%
  below peak pauses until restart. Prop-firm mode adds 4% daily and 8% total
  halts.

### Strategies

- **Mean reversion:** close at least 2 standard deviations from its 50-bar
  mean (1.7 when the Hurst exponent is under 0.40), at least two of RSI(7),
  Stochastic and CCI at an extreme, ADX under 30 and MACD not expanding against
  the trade. Limit at the close, stop at 3 standard deviations, TP2 at the
  mean.
- **Breakout:** a 20-bar squeeze (Bollinger width, ATR ratio and range all
  compressed for at least 8 bars), then a close 0.3 ATR beyond the box on 1.5x
  volume. Limit at the box edge, stop at the far side, TP2 at 2.5x the box
  height (a parameter).
- **Momentum:** off. In the original system this was an XGBoost model with no
  rule-based entry, and the cBot runs the HMM only.

## Research side

`research/` keeps the original Python system for experiments:

- `export_model.py` trains and exports the HMM (above).
- `run_backtest.py --symbol XAUUSD --start 2022-01-01 --end 2024-01-01`
  runs the walk-forward backtest on the CSVs in `research/data/`.
- `configs/regime_params.yaml` has `regime_model: hmm` (what the cBot runs)
  or `hybrid` (XGBoost and the cross-asset model on top, research only).
- `pytest` from `research/` runs the tests. `tests/test_hmm_export.py`
  checks that the exported JSON gives the same regime probabilities as
  hmmlearn, which is what keeps the cBot and Python in step.

For strategy results, cTrader's own backtester on `RegimeBot` is the closer
match to live trading.
