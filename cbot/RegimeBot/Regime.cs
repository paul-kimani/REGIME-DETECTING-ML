using System;
using System.Collections.Generic;

namespace cAlgo.Robots
{
    /// <summary>
    /// Dual-gate regime persistence, ported from RegimeStateMachine in
    /// research/core/regime/regime_detector.py. A new regime is accepted only
    /// when its probability clears the threshold for that transition AND it
    /// has held for enough bars (fewer when ATR is high, more when low).
    /// </summary>
    public sealed class RegimeStateMachine
    {
        public string Current { get; private set; } = "RANGE";
        public int Age { get; private set; }
        private string _candidate;
        private int _candidateCount;

        public bool Update(string regime, double probability, double atrRatio, PersistenceConfig cfg)
        {
            if (regime == Current)
            {
                _candidate = null; _candidateCount = 0; Age++;
                return false;
            }
            if (regime != _candidate) { _candidate = regime; _candidateCount = 1; }
            else _candidateCount++;

            if (probability < Threshold(Current, regime, cfg)) return false;

            int required = RequiredCandles(Current, regime, cfg);
            if (atrRatio > cfg.HighAtrThreshold) required = Math.Max(1, required - cfg.HighAtrReduction);
            else if (atrRatio < cfg.LowAtrThreshold) required += cfg.LowAtrIncrease;
            if (_candidateCount < required) return false;

            Current = regime; _candidate = null; _candidateCount = 0; Age = 0;
            return true;
        }

        public double AgeMultiplier(List<(int MaxCandles, double Multiplier)> bands)
        {
            foreach (var b in bands) if (Age <= b.MaxCandles) return b.Multiplier;
            return 0.50;
        }

        private static double Threshold(string current, string candidate, PersistenceConfig cfg)
        {
            if (cfg.Thresholds.TryGetValue(current.ToLowerInvariant(), out var t))
            {
                if (t.TryGetValue("to_" + candidate.ToLowerInvariant(), out var v)) return v;
                if (t.TryGetValue("to_any", out var any)) return any;
            }
            return cfg.BaseThreshold;
        }

        private static int RequiredCandles(string current, string candidate, PersistenceConfig cfg)
        {
            string c = current.ToLowerInvariant(), n = candidate.ToLowerInvariant();
            int Get(string key, int dflt) => cfg.CandleConfirmation.TryGetValue(key, out var v) ? v : dflt;
            if (c == "volatile") return Get("volatile_to_any", 1);
            if (c == "range" && n.Contains("trend")) return Get("range_to_trend", 3);
            if (c.Contains("trend") && n == "range") return Get("trend_to_range", 4);
            if (c.Contains("trend") && n.Contains("trend")) return Get("trend_to_trend", 2);
            return Get("range_to_trend", 3);
        }
    }

    /// <summary>Multi-timeframe alignment, ported from research/core/regime/mtf_alignment.py.</summary>
    public static class MtfAlignment
    {
        private static bool IsTrend(string r) => r == "TREND_UP" || r == "TREND_DOWN";

        public static (double Score, double SizeMultiplier, string Strategy) Compute(
            string h4, string h1, string m15, double cH4, double cH1, double cM15,
            Dictionary<string, double> w)
        {
            double raw;
            if (h4 == h1 && h1 == m15 && IsTrend(h4)) raw = 1.0;
            else if (h4 == h1 && IsTrend(h4) && m15 != h4) raw = 0.75;
            else if (h4 == h1 || h4 == m15) raw = 0.50;
            else raw = 0.25;
            if (h4 == "VOLATILE" || h1 == "VOLATILE" || m15 == "VOLATILE") raw = Math.Max(0.0, raw - 0.20);

            double wc = w["H4"] * cH4 + w["H1"] * cH1 + w["M15"] * cM15;
            double score = Math.Max(0.0, Math.Min(1.0, Math.Round(raw * wc / 0.5, 4)));

            double size = score >= 0.85 ? 1.0 : score >= 0.60 ? 0.75 : score >= 0.40 ? 0.50 : 0.25;
            return (score, size, Strategy(h4, h1, m15));
        }

        public static string Strategy(string h4, string h1, string m15)
        {
            if (h4 == "VOLATILE" || h1 == "VOLATILE" || m15 == "VOLATILE") return "breakout";
            if (IsTrend(h4) && IsTrend(h1) && h4 == h1) return "momentum";
            if (h4 == "RANGE" && h1 == "RANGE") return "mean_reversion";
            if (h4 == "RANGE" && IsTrend(h1)) return "mean_reversion";
            if (IsTrend(h4) && h1 == "RANGE") return "mean_reversion";
            return "no_trade";
        }
    }

    /// <summary>One timeframe's pipeline: bars -> features -> HMM filter -> state machine.</summary>
    public sealed class TimeframeRegime
    {
        public readonly BarFeatures Features;
        public readonly HmmFilter Filter;
        public readonly RegimeStateMachine Machine = new();
        public double Confidence { get; private set; } = 0.5;
        public string RawRegime { get; private set; } = "RANGE";
        public DateTime LastBarTime = DateTime.MinValue;

        private readonly PersistenceConfig _cfg;

        public TimeframeRegime(TimeframeHmm hmm, PersistenceConfig cfg, double volAnn)
        {
            Features = new BarFeatures(volAnn);
            Filter = new HmmFilter(hmm);
            _cfg = cfg;
        }

        public bool Ready => Filter.Ready;
        public string Regime => Machine.Current;

        public void AddBar(DateTime openTime, double high, double low, double close, double volume)
        {
            LastBarTime = openTime;
            var row = Features.Add(high, low, close, volume);
            if (row == null) return;
            Filter.Step(row);
            var (regime, conf) = Filter.Top();
            RawRegime = regime;
            Confidence = conf;
            double atrRatio = Features.AtrRatio[Features.Count - 1];
            Machine.Update(regime, conf, double.IsNaN(atrRatio) ? 1.0 : atrRatio, _cfg);
        }
    }
}
