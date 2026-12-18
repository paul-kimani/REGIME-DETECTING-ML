using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Linq;
using cAlgo.API;
using cAlgo.API.Internals;

namespace cAlgo.Robots
{
    /// <summary>
    /// HMM regime bot for cTrader.
    ///
    /// On every closed M15 bar it updates an HMM regime filter on M15, H1 and
    /// H4 (trained in Python, loaded from models/{SYMBOL}.json), passes each
    /// through the persistence state machine, scores multi-timeframe
    /// alignment, and picks a strategy:
    ///   any VOLATILE            -> breakout
    ///   H4 and H1 same trend    -> momentum (off: it was XGBoost-only, no rule entry yet)
    ///   range on H4 and/or H1   -> mean reversion
    /// Size = base risk x volatility scalar x circuit breaker x alignment x regime age,
    /// clipped to [min, max] risk.
    /// </summary>
    [Robot(TimeZone = TimeZones.UTC, AccessRights = AccessRights.FileSystem)]
    public class RegimeBot : Robot
    {
        [Parameter("Model folder (blank = Documents/RegimeBot)", DefaultValue = "", Group = "Model")]
        public string ModelFolder { get; set; }

        [Parameter("Warm-up M15 bars", DefaultValue = 3000, MinValue = 300, Group = "Model")]
        public int WarmupBars { get; set; }

        [Parameter("Base risk %", DefaultValue = 1.0, MinValue = 0.01, Group = "Risk")]
        public double BaseRiskPct { get; set; }

        [Parameter("Max risk %", DefaultValue = 1.5, MinValue = 0.01, Group = "Risk")]
        public double MaxRiskPct { get; set; }

        [Parameter("Min risk %", DefaultValue = 0.2, MinValue = 0.01, Group = "Risk")]
        public double MinRiskPct { get; set; }

        [Parameter("Max stop (x ATR)", DefaultValue = 2.0, MinValue = 0.5, Group = "Risk")]
        public double MaxStopAtr { get; set; }

        [Parameter("Prop firm mode", DefaultValue = false, Group = "Risk")]
        public bool PropMode { get; set; }

        [Parameter("Prop daily loss halt %", DefaultValue = 4.0, Group = "Risk")]
        public double PropDailyPct { get; set; }

        [Parameter("Prop total loss halt %", DefaultValue = 8.0, Group = "Risk")]
        public double PropTotalPct { get; set; }

        [Parameter("Typical spread in pips (0 = no spread checks)", DefaultValue = 0, MinValue = 0, Group = "Filters")]
        public double TypicalSpreadPips { get; set; }

        [Parameter("Close all when spread hits 3x typical", DefaultValue = false, Group = "Filters")]
        public bool CloseOnSpreadSpike { get; set; }

        [Parameter("Session start hour (UTC)", DefaultValue = 8, MinValue = 0, MaxValue = 23, Group = "Filters")]
        public int SessionStart { get; set; }

        [Parameter("Session end hour (UTC)", DefaultValue = 22, MinValue = 1, MaxValue = 24, Group = "Filters")]
        public int SessionEnd { get; set; }

        [Parameter("Mean reversion", DefaultValue = true, Group = "Strategies")]
        public bool EnableMeanReversion { get; set; }

        [Parameter("Breakout", DefaultValue = true, Group = "Strategies")]
        public bool EnableBreakout { get; set; }

        [Parameter("Breakout TP2 (x box height)", DefaultValue = 2.5, MinValue = 0.5, Group = "Strategies")]
        public double BreakoutTp2Multiple { get; set; }

        [Parameter("Label", DefaultValue = "RegimeBot", Group = "General")]
        public string BotLabel { get; set; }

        private RegimeModel _model;
        private readonly Dictionary<string, TimeframeRegime> _tf = new();
        private readonly Dictionary<string, Bars> _bars = new();
        private readonly Dictionary<string, int> _processed = new();
        private static readonly Dictionary<string, TimeSpan> Period = new()
        {
            ["M15"] = TimeSpan.FromMinutes(15),
            ["H1"] = TimeSpan.FromHours(1),
            ["H4"] = TimeSpan.FromHours(4),
        };
        private static readonly string[] Order = { "H4", "H1", "M15" };

        private SignalEngine _signals;
        private readonly RiskGuard _guard = new();
        private readonly HashSet<int> _partialDone = new();
        private string _lastHaltNote = "";

        // ------------------------------------------------------------------
        // Start-up
        // ------------------------------------------------------------------

        protected override void OnStart()
        {
            string folder = string.IsNullOrWhiteSpace(ModelFolder)
                ? Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.MyDocuments), "RegimeBot")
                : ModelFolder;
            string path = Path.Combine(folder, $"{SymbolName}.json");
            try
            {
                _model = RegimeModel.Load(path);
            }
            catch (Exception ex)
            {
                Print($"Could not load the model at {path}: {ex.Message}. Run research/export_model.py and copy the file there.");
                Stop();
                return;
            }
            if (!string.Equals(_model.Symbol, SymbolName, StringComparison.OrdinalIgnoreCase))
                Print($"Warning: model was trained on {_model.Symbol}, running on {SymbolName}.");

            _bars["M15"] = MarketData.GetBars(TimeFrame.Minute15);
            _bars["H1"] = MarketData.GetBars(TimeFrame.Hour);
            _bars["H4"] = MarketData.GetBars(TimeFrame.Hour4);
            LoadHistory(_bars["M15"], WarmupBars);
            LoadHistory(_bars["H1"], Math.Max(300, WarmupBars / 4));
            LoadHistory(_bars["H4"], Math.Max(300, WarmupBars / 16));

            foreach (var k in Order)
            {
                _tf[k] = new TimeframeRegime(_model.Timeframes[k], _model.Persistence, _model.VolAnnualisation);
                _processed[k] = -1;
            }

            // M15 features are fed one per bar from index 0, so feature index == bar index.
            _signals = new SignalEngine(_bars["M15"], _tf["M15"].Features, Indicators)
            {
                BreakoutTp2Multiple = BreakoutTp2Multiple,
            };

            var cutoff = _bars["M15"].OpenTimes.LastValue;
            foreach (var k in Order) ProcessClosedBars(k, cutoff, log: false);

            _guard.PropMode = PropMode;
            _guard.PropDailyBuffer = PropDailyPct / 100.0;
            _guard.PropTotalBuffer = PropTotalPct / 100.0;
            _guard.Init(Account.Balance, Server.Time);

            _bars["M15"].BarOpened += OnM15BarOpened;
            Positions.Closed += OnPositionClosed;

            Print($"RegimeBot ready on {SymbolName}. Regimes: H4 {_tf["H4"].Regime}, H1 {_tf["H1"].Regime}, M15 {_tf["M15"].Regime}.");
        }

        private static void LoadHistory(Bars bars, int wanted)
        {
            while (bars.Count < wanted)
                if (bars.LoadMoreHistory() <= 0) break;
        }

        /// <summary>Feed every bar of timeframe <paramref name="k"/> that has closed by <paramref name="cutoff"/>.</summary>
        private void ProcessClosedBars(string k, DateTime cutoff, bool log)
        {
            var b = _bars[k];
            var tf = _tf[k];
            string before = tf.Regime;
            for (int i = _processed[k] + 1; i < b.Count; i++)
            {
                if (b.OpenTimes[i] + Period[k] > cutoff) break;
                tf.AddBar(b.OpenTimes[i], b.HighPrices[i], b.LowPrices[i], b.ClosePrices[i], b.TickVolumes[i]);
                _processed[k] = i;
            }
            if (log && tf.Regime != before)
                Print($"{k} regime {before} -> {tf.Regime} (p={tf.Confidence:F2})");
        }

        // ------------------------------------------------------------------
        // Each closed M15 bar
        // ------------------------------------------------------------------

        private void OnM15BarOpened(BarOpenedEventArgs args)
        {
            var m15 = _bars["M15"];
            var cutoff = m15.OpenTimes.LastValue;
            foreach (var k in Order) ProcessClosedBars(k, cutoff, log: true);
            int c = _processed["M15"];
            if (c < 0) return;

            _guard.Roll(Server.Time, Account.Balance);
            double breakerMult = _guard.Evaluate(Account.Equity);

            ManageOpenPositions(c, cutoff);

            if (TypicalSpreadPips > 0 && CloseOnSpreadSpike && SpreadPips() >= 3 * TypicalSpreadPips)
            {
                Print($"Spread {SpreadPips():F1} pips is 3x typical: closing positions and orders.");
                CloseEverything();
                return;
            }

            if (!_tf.Values.All(t => t.Ready)) return;

            var h4 = _tf["H4"]; var h1 = _tf["H1"]; var m = _tf["M15"];
            var (score, alignMult, strategy) = MtfAlignment.Compute(
                h4.Regime, h1.Regime, m.Regime, h4.Confidence, h1.Confidence, m.Confidence, _model.MtfWeights);
            double ageMult = m.Machine.AgeMultiplier(_model.AgeBands);
            double finalMult = Math.Max(0, Math.Min(1, alignMult * ageMult));

            if (breakerMult <= 0)
            {
                if (_guard.HaltReason != _lastHaltNote) Print($"New trades paused: {_guard.HaltReason}");
                _lastHaltNote = _guard.HaltReason;
                return;
            }
            if (strategy == "no_trade" || strategy == "momentum") return;
            if (HasExposure()) return;
            if (!InSession(Server.Time)) return;
            if (TypicalSpreadPips > 0 && SpreadPips() > 1.5 * TypicalSpreadPips) return;

            TradeSignal sig = null;
            if (strategy == "mean_reversion" && EnableMeanReversion) sig = _signals.MeanReversion(c, 0);
            else if (strategy == "breakout" && EnableBreakout) sig = _signals.Breakout(c, 0);
            if (sig == null) return;

            double atr = m.Features.Atr[c];
            double stopDist = Math.Abs(sig.Entry - sig.Stop);
            double maxStop = (sig.Strategy == "BO" ? Math.Min(1.5, MaxStopAtr) : MaxStopAtr) * atr;
            if (stopDist <= 0 || stopDist > maxStop)
            {
                Print($"{sig.Strategy} signal skipped: stop {stopDist / Symbol.PipSize:F1} pips is wider than {maxStop / Symbol.PipSize:F1}.");
                return;
            }
            double rr = Math.Abs(sig.Tp2 - sig.Entry) / stopDist;
            if (rr < sig.MinRewardRisk)
            {
                Print($"{sig.Strategy} signal skipped: reward/risk {rr:F2} is below {sig.MinRewardRisk:F1}.");
                return;
            }

            double riskPct = BaseRiskPct
                             * RiskGuard.VolatilityScalar(m.Features.AtrRatio[c])
                             * breakerMult
                             * finalMult;
            riskPct = Math.Max(MinRiskPct, Math.Min(MaxRiskPct, riskPct));

            Print($"{sig.Strategy} {sig.Direction} | {strategy} | H4 {h4.Regime} H1 {h1.Regime} M15 {m.Regime} | " +
                  $"align {score:F2} x{alignMult:F2}, age x{ageMult:F2}, breaker x{breakerMult:F1} | risk {riskPct:F2}% | {sig.Why}");
            PlaceSignal(sig, riskPct, atr, m.Regime);
        }

        // ------------------------------------------------------------------
        // Orders
        // ------------------------------------------------------------------

        private void PlaceSignal(TradeSignal sig, double riskPct, double atr, string m15Regime)
        {
            bool buy = sig.Direction == TradeType.Buy;
            string comment = string.Join(";", sig.Strategy,
                sig.Tp1.ToString("R", CultureInfo.InvariantCulture), m15Regime,
                sig.MaxHoldBars.ToString(CultureInfo.InvariantCulture));
            double riskAmount = Account.Balance * riskPct / 100.0;

            bool limitValid = buy ? sig.Entry < Symbol.Ask : sig.Entry > Symbol.Bid;
            if (limitValid)
            {
                double slPips = Math.Abs(sig.Entry - sig.Stop) / Symbol.PipSize;
                double tpPips = Math.Abs(sig.Tp2 - sig.Entry) / Symbol.PipSize;
                double volume = Volume(riskAmount, slPips);
                if (volume <= 0) return;
                var expiry = Server.Time.AddMinutes(15 * sig.ExpiryBars);
                var r = PlaceLimitOrder(sig.Direction, SymbolName, volume, sig.Entry, BotLabel, slPips, tpPips, expiry, comment);
                if (!r.IsSuccessful) Print($"Limit order failed: {r.Error}");
                return;
            }

            // Price is already through the entry: take it at market only if it is still close.
            double price = buy ? Symbol.Ask : Symbol.Bid;
            if (Math.Abs(price - sig.Entry) > 0.25 * atr) return;
            double sl = buy ? price - sig.Stop : sig.Stop - price;
            double tp = buy ? sig.Tp2 - price : price - sig.Tp2;
            if (sl <= 0 || tp <= 0) return;
            double mVolume = Volume(riskAmount, sl / Symbol.PipSize);
            if (mVolume <= 0) return;
            var mr = ExecuteMarketOrder(sig.Direction, SymbolName, mVolume, BotLabel, sl / Symbol.PipSize, tp / Symbol.PipSize, comment);
            if (!mr.IsSuccessful) Print($"Market order failed: {mr.Error}");
        }

        private double Volume(double riskAmount, double stopPips)
        {
            double v = Symbol.VolumeForFixedRisk(riskAmount, stopPips, RoundingMode.Down);
            v = Symbol.NormalizeVolumeInUnits(v, RoundingMode.Down);
            if (v < Symbol.VolumeInUnitsMin)
            {
                Print($"Skipped: {riskAmount:F2} risk over {stopPips:F1} pips is below the minimum volume.");
                return 0;
            }
            return Math.Min(v, Symbol.VolumeInUnitsMax);
        }

        // ------------------------------------------------------------------
        // Position management
        // ------------------------------------------------------------------

        protected override void OnTick()
        {
            if (_model == null) return;
            foreach (var p in OurPositions().ToList())
            {
                if (_partialDone.Contains(p.Id) || !TryParse(p.Comment, out _, out var tp1, out _, out _)) continue;
                bool hit = p.TradeType == TradeType.Buy ? Symbol.Bid >= tp1 : Symbol.Ask <= tp1;
                if (!hit) continue;

                _partialDone.Add(p.Id);
                double half = Symbol.NormalizeVolumeInUnits(p.VolumeInUnits * 0.5, RoundingMode.Down);
                if (half >= Symbol.VolumeInUnitsMin && half < p.VolumeInUnits)
                    ClosePosition(p, half);
                p.ModifyStopLossPrice(p.EntryPrice);
                Print($"TP1 hit on #{p.Id}: closed half, stop to breakeven.");
            }
        }

        private void ManageOpenPositions(int c, DateTime cutoff)
        {
            var m = _tf["M15"];
            double atr = m.Features.Atr[c];
            double close = _bars["M15"].ClosePrices[c];

            foreach (var p in OurPositions().ToList())
            {
                if (!TryParse(p.Comment, out _, out _, out var entryRegime, out var maxHold)) continue;
                bool buy = p.TradeType == TradeType.Buy;

                // After a restart, a stop at or past entry means TP1 was already taken.
                if (!_partialDone.Contains(p.Id) && p.StopLoss.HasValue &&
                    (buy ? p.StopLoss.Value >= p.EntryPrice : p.StopLoss.Value <= p.EntryPrice))
                    _partialDone.Add(p.Id);

                if (_partialDone.Contains(p.Id))
                {
                    if (double.IsNaN(atr)) continue;
                    double trail = buy ? close - atr : close + atr;
                    bool better = !p.StopLoss.HasValue || (buy ? trail > p.StopLoss.Value : trail < p.StopLoss.Value);
                    if (better) p.ModifyStopLossPrice(trail);
                    continue;
                }

                if (m.Ready && m.Regime != entryRegime)
                {
                    ClosePosition(p);
                    Print($"Closed #{p.Id}: M15 regime moved {entryRegime} -> {m.Regime} before TP1.");
                    continue;
                }

                int barsOpen = (int)((cutoff - p.EntryTime).TotalMinutes / 15);
                if (barsOpen >= maxHold && p.Pips < 0)
                {
                    ClosePosition(p);
                    Print($"Closed #{p.Id}: {barsOpen} bars open and still under entry.");
                }
            }
        }

        private void OnPositionClosed(PositionClosedEventArgs args)
        {
            var p = args.Position;
            if (p.Label != BotLabel || p.SymbolName != SymbolName) return;
            _partialDone.Remove(p.Id);
            _guard.OnTradeClosed(p.NetProfit);
        }

        // ------------------------------------------------------------------
        // Helpers
        // ------------------------------------------------------------------

        private IEnumerable<Position> OurPositions() =>
            Positions.Where(p => p.Label == BotLabel && p.SymbolName == SymbolName);

        private bool HasExposure() =>
            OurPositions().Any() || PendingOrders.Any(o => o.Label == BotLabel && o.SymbolName == SymbolName);

        private bool InSession(DateTime t) => t.Hour >= SessionStart && t.Hour < SessionEnd;

        private double SpreadPips() => Symbol.Spread / Symbol.PipSize;

        private void CloseEverything()
        {
            foreach (var o in PendingOrders.Where(o => o.Label == BotLabel && o.SymbolName == SymbolName).ToList())
                CancelPendingOrder(o);
            foreach (var p in OurPositions().ToList())
                ClosePosition(p);
        }

        /// <summary>Comment format: strategy;tp1;M15 regime at entry;max hold bars.</summary>
        private static bool TryParse(string comment, out string strategy, out double tp1, out string regime, out int maxHold)
        {
            strategy = regime = null; tp1 = 0; maxHold = 0;
            if (string.IsNullOrEmpty(comment)) return false;
            var parts = comment.Split(';');
            if (parts.Length < 4) return false;
            strategy = parts[0];
            regime = parts[2];
            return double.TryParse(parts[1], NumberStyles.Float, CultureInfo.InvariantCulture, out tp1)
                   && int.TryParse(parts[3], NumberStyles.Integer, CultureInfo.InvariantCulture, out maxHold);
        }
    }
}
