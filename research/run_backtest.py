"""Backtesting CLI entry point — runs walk-forward validation and generates reports.

Run from the research/ folder:
    python run_backtest.py --symbol XAUUSD --start 2022-01-01 --end 2024-01-01

Bars come from CSV files exported from cTrader (research/data/{SYMBOL}_{TF}.csv).
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import pandas as pd

# Add project root to Python path so all core imports work
sys.path.insert(0, str(Path(__file__).resolve().parent))

from core.utils.config import get_config
from core.utils.logger import get_logger

log = get_logger("run_backtest")


# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Walk-forward backtesting for the hybrid ML trading system.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--symbol",
        required=True,
        help="Instrument symbol to backtest (e.g. XAUUSD, EURUSD).",
    )
    parser.add_argument(
        "--start",
        required=True,
        help="Backtest start date in YYYY-MM-DD format.",
    )
    parser.add_argument(
        "--end",
        required=True,
        help="Backtest end date in YYYY-MM-DD format.",
    )
    parser.add_argument(
        "--folds",
        type=int,
        default=4,
        help="Number of walk-forward folds.",
    )
    parser.add_argument(
        "--output",
        default="reports",
        help="Directory to write report files and charts.",
    )
    parser.add_argument(
        "--balance",
        type=float,
        default=100_000.0,
        help="Starting account balance in account currency.",
    )
    parser.add_argument(
        "--timeframe",
        default="M15",
        help="Primary timeframe for backtesting.",
    )
    parser.add_argument(
        "--data-dir",
        default=None,
        help="Folder holding the {SYMBOL}_{TF}.csv exports (default: research/data).",
    )
    parser.add_argument(
        "--no-plots",
        action="store_true",
        default=False,
        help="Skip generating plot PNG files.",
    )
    return parser.parse_args()


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------


def _load_data(
    symbol:    str,
    start:     datetime,
    end:       datetime,
    timeframe: str,
    data_dir:  Optional[Path] = None,
) -> Optional[dict[str, object]]:
    """Load M15/H1/H4 bars for the backtest period from cTrader CSV exports.

    Export the files with the BarExporter cBot (see cbot/BarExporter) and copy
    them into research/data/ as {SYMBOL}_{TF}.csv.

    Returns:
        Dict mapping timeframe -> DataFrame, or None if the primary timeframe
        has fewer than 200 bars.
    """
    from core.data.csv_loader import load_symbol

    data = load_symbol(symbol, ("M15", "H1", "H4"), start, end, data_dir)
    for tf, df in data.items():
        # Time index for reporting; the timestamp column stays for features.
        df.index = pd.DatetimeIndex(df["timestamp"])
        df.index.name = None
        log.info("Loaded %d bars from CSV: %s %s", len(df), symbol, tf)

    if timeframe not in data or len(data[timeframe]) < 200:
        log.error(
            "Insufficient data for %s %s (need >=200 bars, got %d)",
            symbol,
            timeframe,
            len(data.get(timeframe, [])),
        )
        return None

    return data


# ---------------------------------------------------------------------------
# Component construction
# ---------------------------------------------------------------------------


def _build_components(symbol: str, initial_balance: float) -> dict:
    """Instantiate all components needed to run the simulation."""
    from core.data.feature_engineer import FeatureEngineer
    from core.regime.regime_detector import RegimeDetector
    from core.signals.momentum_module import MomentumModule
    from core.signals.mean_reversion_module import MeanReversionModule
    from core.signals.breakout_module import BreakoutModule
    from core.signals.signal_router import SignalRouter
    from core.risk import RiskEngine
    from backtesting.simulation_engine import SimulationEngine
    from backtesting.performance_metrics import PerformanceMetrics
    from backtesting.walk_forward import WalkForwardValidator

    feature_eng = FeatureEngineer()
    regime_det  = RegimeDetector()
    momentum    = MomentumModule(symbol)
    mr_mod      = MeanReversionModule(symbol)
    breakout    = BreakoutModule(symbol)
    router      = SignalRouter(momentum, mr_mod, breakout)
    risk_engine = RiskEngine()
    pm          = PerformanceMetrics()

    for mod, name in [
        (momentum, "MomentumModule"),
        (mr_mod,   "MeanReversionModule"),
        (breakout, "BreakoutModule"),
    ]:
        model_path = Path("models/xgboost") / f"{symbol}_{name}.pkl"
        if model_path.exists():
            try:
                mod.load_model(str(model_path))
                log.info("Loaded saved model: %s", model_path)
            except Exception as exc:
                log.warning("Could not load %s: %s", model_path, exc)

    sim_engine = SimulationEngine(
        feature_engineer=feature_eng,
        regime_detector=regime_det,
        signal_router=router,
        risk_engine=risk_engine,
        initial_balance=initial_balance,
    )

    return {
        "feature_eng":  feature_eng,
        "regime_det":   regime_det,
        "momentum":     momentum,
        "mr_mod":       mr_mod,
        "breakout":     breakout,
        "router":       router,
        "risk_engine":  risk_engine,
        "sim_engine":   sim_engine,
        "perf_metrics": pm,
        "validator":    WalkForwardValidator(sim_engine, pm, regime_det),
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    """Parse arguments, load data, run walk-forward validation, and write reports."""
    args = _parse_args()

    try:
        start_dt = datetime.strptime(args.start, "%Y-%m-%d").replace(tzinfo=timezone.utc)
        end_dt   = datetime.strptime(args.end,   "%Y-%m-%d").replace(tzinfo=timezone.utc)
    except ValueError as exc:
        log.error("Invalid date format: %s", exc)
        sys.exit(1)

    if start_dt >= end_dt:
        log.error("--start must be before --end")
        sys.exit(1)

    log.info(
        "=== Backtest: %s | %s → %s | folds=%d ===",
        args.symbol, args.start, args.end, args.folds,
    )

    try:
        get_config()
    except Exception as exc:
        log.warning("Config load warning: %s — proceeding with defaults", exc)

    # ── Load data ─────────────────────────────────────────────────────────
    data = _load_data(
        args.symbol, start_dt, end_dt, args.timeframe,
        Path(args.data_dir) if args.data_dir else None,
    )
    if data is None:
        log.critical("Cannot obtain data for %s — aborting", args.symbol)
        sys.exit(1)

    primary_df = data[args.timeframe]
    log.info(
        "Primary data: %d bars (%s → %s)",
        len(primary_df),
        primary_df.index[0] if len(primary_df) > 0 else "?",
        primary_df.index[-1] if len(primary_df) > 0 else "?",
    )

    # ── Build components ──────────────────────────────────────────────────
    comps = _build_components(args.symbol, args.balance)

    # ── Run walk-forward validation ───────────────────────────────────────
    log.info("Running walk-forward validation (%d folds) …", args.folds)
    try:
        wf_results = comps["validator"].run(
            symbol=args.symbol,
            df=primary_df,
            n_folds=args.folds,
            mtf_data=data,
        )
    except Exception as exc:
        log.critical("Walk-forward validation failed: %s", exc, exc_info=True)
        sys.exit(1)

    log.info(
        "Walk-forward complete | %d folds | %d total trades | consistency=%s",
        wf_results.n_folds,
        len(wf_results.combined_trades),
        "OK" if wf_results.fold_consistency_ok else f"FAIL: {wf_results.fold_consistency_reason}",
    )

    # ── Generate report ───────────────────────────────────────────────────
    from backtesting.results_analyzer import ResultsAnalyzer

    output_dir = Path(args.output)
    analyzer   = ResultsAnalyzer(output_dir=str(output_dir))
    report     = analyzer.generate_report(wf_results)

    summary = report.get("summary", {})
    metrics = summary.get("overall_metrics", {})
    print("\n" + "=" * 60)
    print(f"  BACKTEST REPORT — {args.symbol}")
    print("=" * 60)
    print(f"  Period        : {args.start}  →  {args.end}")
    print(f"  Folds         : {wf_results.n_folds}")
    print(f"  Total trades  : {summary.get('total_trades', 0)}")
    print(f"  Consistency   : {'OK' if wf_results.fold_consistency_ok else 'FAIL'}")
    if wf_results.fold_consistency_reason:
        print(f"  Reason        : {wf_results.fold_consistency_reason}")
    print("-" * 60)
    for key, val in metrics.items():
        if isinstance(val, float):
            print(f"  {key:<25} : {val:.4f}")
        else:
            print(f"  {key:<25} : {val}")
    print("=" * 60 + "\n")

    if not args.no_plots:
        try:
            analyzer.save_plots(wf_results)
            log.info("Charts saved to %s", output_dir)
        except Exception as exc:
            log.warning("Chart generation failed: %s", exc)

    try:
        csv_path = analyzer.export_to_csv(wf_results)
        log.info("Trade log exported: %s", csv_path)
    except Exception as exc:
        log.warning("CSV export failed: %s", exc)

    try:
        ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        json_path = output_dir / f"backtest_{args.symbol}_{ts}.json"
        json_path.write_text(
            json.dumps(report, indent=2, default=str),
            encoding="utf-8",
        )
        log.info("JSON report written: %s", json_path)
    except Exception as exc:
        log.warning("JSON report write failed: %s", exc)

    if not wf_results.fold_consistency_ok:
        log.warning("Fold consistency check failed — review before live deployment")
        sys.exit(2)

    log.info("=== Backtest complete ===")


if __name__ == "__main__":
    main()
