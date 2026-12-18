"""Train the HMM for one or more symbols and export it as JSON for the cBot.

Usage (from the research/ folder):
    python export_model.py --symbol XAUUSD
    python export_model.py --symbol XAUUSD EURUSD --start 2021-01-01 --end 2025-01-01

Reads research/data/{SYMBOL}_{M15,H1,H4}.csv (exported by the BarExporter cBot),
trains one Gaussian HMM per timeframe on [log_return, atr_ratio,
realised_vol_20, volume_ratio], and writes models/{SYMBOL}.json at the repo
root. Copy that file to the folder set in the RegimeBot's "Model folder"
parameter.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402

from core.data.csv_loader import load_bars  # noqa: E402
from core.data.feature_engineer import FeatureEngineer  # noqa: E402
from core.regime.hmm_export import HMM_FEATURE_COLS, export_params  # noqa: E402
from core.regime.hmm_model import HMMRegimeModel  # noqa: E402
from core.regime.regime_detector import (  # noqa: E402
    _DEFAULT_PERSISTENCE_CONFIG,
    _DEFAULT_REGIME_AGE_CONFIG,
    _load_n_states,
    _load_persistence_config,
    _load_regime_age_config,
)
from core.utils.config import get_config  # noqa: E402
from core.utils.logger import get_logger  # noqa: E402

log = get_logger("export_model")

TIMEFRAMES = ("M15", "H1", "H4")
DEFAULT_OUT = Path(__file__).resolve().parents[1] / "models"


def _plain(obj):
    """Convert config nodes to plain dicts/lists for JSON."""
    if hasattr(obj, "as_dict"):
        obj = obj.as_dict()
    if isinstance(obj, dict):
        return {k: _plain(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_plain(v) for v in obj]
    return obj


def _mtf_weights() -> dict:
    try:
        return _plain(get_config().get("mtf").get("weights"))
    except Exception:  # noqa: BLE001
        return {"H4": 0.5, "H1": 0.3, "M15": 0.2}


def train_timeframe(symbol: str, tf: str, start, end, data_dir) -> tuple[dict, dict]:
    bars = load_bars(symbol, tf, start, end, data_dir)
    feats = FeatureEngineer().compute(bars, symbol=symbol)
    X = feats[HMM_FEATURE_COLS].to_numpy(dtype=float)
    X = X[np.isfinite(X).all(axis=1)]

    model = HMMRegimeModel(n_states=_load_n_states(symbol), symbol=f"{symbol}_{tf}")
    model.train(X, feature_names=list(HMM_FEATURE_COLS))
    params = export_params(model)

    labels = model.state_mapping
    viterbi = model._hmm.predict(model._scaler.transform(X))
    share = {
        labels.get(s, "RANGE"): round(float((viterbi == s).mean()), 3)
        for s in range(model.n_states)
    }
    info = {
        "bars": int(len(X)),
        "first_bar": str(bars["timestamp"].iloc[0]),
        "last_bar": str(bars["timestamp"].iloc[-1]),
        "converged": bool(model._hmm.monitor_.converged),
        "regime_share": share,
    }
    return params, info


def export_symbol(symbol: str, start, end, data_dir, out_dir: Path) -> Path:
    payload = {
        "symbol": symbol.upper(),
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "feature_settings": {
            "atr_period": 14,
            "atr_mean_period": 50,
            "vol_period": 20,
            "vol_annualisation": math.sqrt(252 * 96),
            "volume_period": 20,
        },
        "persistence": _plain(_load_persistence_config()) or _DEFAULT_PERSISTENCE_CONFIG,
        "regime_age": _plain(_load_regime_age_config()) or _DEFAULT_REGIME_AGE_CONFIG,
        "mtf_weights": _mtf_weights(),
        "timeframes": {},
        "training": {},
    }
    for tf in TIMEFRAMES:
        params, info = train_timeframe(symbol, tf, start, end, data_dir)
        payload["timeframes"][tf] = params
        payload["training"][tf] = info
        log.info("[%s/%s] trained on %d bars: %s", symbol, tf, info["bars"], info["regime_share"])

    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{symbol.upper()}.json"
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--symbol", nargs="+", required=True, help="One or more symbols, e.g. XAUUSD EURUSD")
    ap.add_argument("--start", default=None, help="First bar to train on, YYYY-MM-DD")
    ap.add_argument("--end", default=None, help="Last bar to train on, YYYY-MM-DD")
    ap.add_argument("--data-dir", default=None, help="Folder with the CSV exports (default research/data)")
    ap.add_argument("--out", default=str(DEFAULT_OUT), help="Output folder (default models/ at the repo root)")
    args = ap.parse_args()

    def _d(s):
        return datetime.strptime(s, "%Y-%m-%d").replace(tzinfo=timezone.utc) if s else None

    data_dir = Path(args.data_dir) if args.data_dir else None
    for sym in args.symbol:
        path = export_symbol(sym, _d(args.start), _d(args.end), data_dir, Path(args.out))
        print(f"Wrote {path}")


if __name__ == "__main__":
    main()
