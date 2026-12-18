using System;
using cAlgo.API;
using cAlgo.API.Indicators;
using cAlgo.API.Internals;

namespace cAlgo.Robots
{
    public sealed class TradeSignal
    {
        public string Strategy;       // "MR" or "BO"
        public TradeType Direction;
        public double Entry;
        public double Stop;
        public double Tp1;
        public double Tp2;
        public int ExpiryBars;
        public int MaxHoldBars;
        public double MinRewardRisk;
        public string Why;
    }

    /// <summary>
    /// Rule-based entries on closed M15 bars. The original Python modules also
    /// had an XGBoost filter, which passed everything while untrained; the
    /// HMM-only bot keeps the rule gates only. Indicators come from cTrader's
    /// built-ins, so values can differ slightly from pandas-ta's.
    /// </summary>
    public sealed class SignalEngine
    {
        private readonly Bars _bars;
        private readonly BarFeatures _f;
        private readonly RelativeStrengthIndex _rsi7;
        private readonly StochasticOscillator _stoch;
        private readonly CommodityChannelIndex _cci;
        private readonly DirectionalMovementSystem _dms;
        private readonly MacdHistogram _macd;
        private readonly BollingerBands _bb;

        public double BreakoutTp2Multiple = 2.5;

        public SignalEngine(Bars m15, BarFeatures features, IIndicatorsAccessor ind)
        {
            _bars = m15;
            _f = features;
            _rsi7 = ind.RelativeStrengthIndex(m15.ClosePrices, 7);
            _stoch = ind.StochasticOscillator(m15, 14, 3, 3, MovingAverageType.Simple);
            _cci = ind.CommodityChannelIndex(m15.TypicalPrices, 14);
            _dms = ind.DirectionalMovementSystem(m15, 14);
            _macd = ind.MacdHistogram(m15.ClosePrices, 26, 12, 9);
            _bb = ind.BollingerBands(m15.ClosePrices, 20, 2, MovingAverageType.Simple);
        }

        /// <summary>
        /// Feature index for bar <paramref name="i"/>. Features were fed one per
        /// closed bar starting at bar <paramref name="firstBar"/>.
        /// </summary>
        private static int Fi(int i, int firstBar) => i - firstBar;

        // ------------------------------------------------------------------
        // Mean reversion
        // ------------------------------------------------------------------

        public TradeSignal MeanReversion(int i, int firstBar)
        {
            if (i < 120) return null;
            int fi = Fi(i, firstBar);
            if (fi < 0 || fi >= _f.Count) return null;
            double atr = _f.Atr[fi];
            if (double.IsNaN(atr) || atr <= 0) return null;

            // Gate 1: z-score of close vs its 50-bar mean, loosened when Hurst says mean-reverting
            double mean = 0;
            for (int k = i - 49; k <= i; k++) mean += _bars.ClosePrices[k];
            mean /= 50;
            double ss = 0;
            for (int k = i - 49; k <= i; k++) ss += Math.Pow(_bars.ClosePrices[k] - mean, 2);
            double sd = Math.Sqrt(ss / 49);
            if (sd <= 0) return null;
            double close = _bars.ClosePrices[i];
            double z = (close - mean) / sd;
            double hurst = Hurst(i, 100);
            double thr = hurst < 0.40 ? 1.7 : 2.0;

            TradeType dir;
            if (z <= -thr) dir = TradeType.Buy;
            else if (z >= thr) dir = TradeType.Sell;
            else return null;
            bool longSide = dir == TradeType.Buy;

            // Gate 2: at least 2 of 3 oscillators at an extreme
            int votes = 0;
            if (longSide ? _rsi7.Result[i] < 25 : _rsi7.Result[i] > 75) votes++;
            if (longSide ? _stoch.PercentK[i] < 20 : _stoch.PercentK[i] > 80) votes++;
            if (longSide ? _cci.Result[i] < -150 : _cci.Result[i] > 150) votes++;
            if (votes < 2) return null;

            // Gate 3: no strong trend, and MACD not expanding against the trade
            if (_dms.ADX[i] >= 30) return null;
            double hist = _macd.Histogram[i];
            double slope = hist - _macd.Histogram[i - 3];
            if (longSide && slope < 0 && hist < 0) return null;
            if (!longSide && slope > 0 && hist > 0) return null;

            // Orders: limit at the close, stop at z = +/-3, TP2 at the mean, TP1 halfway.
            // Uses the real 50-bar standard deviation (the Python module approximated it as 0.7 * ATR).
            double stop = longSide ? mean - 3 * sd : mean + 3 * sd;
            return new TradeSignal
            {
                Strategy = "MR",
                Direction = dir,
                Entry = close,
                Stop = stop,
                Tp2 = mean,
                Tp1 = (close + mean) / 2,
                ExpiryBars = 6,
                MaxHoldBars = 20,
                MinRewardRisk = 1.5,
                Why = $"z={z:F2} hurst={hurst:F2} votes={votes} adx={_dms.ADX[i]:F1}",
            };
        }

        // ------------------------------------------------------------------
        // Breakout
        // ------------------------------------------------------------------

        public TradeSignal Breakout(int i, int firstBar)
        {
            const int n = 20;
            int fi = Fi(i, firstBar);
            if (fi - n < 0 || fi >= _f.Count || i - n - 20 < 0) return null;

            // Compression is measured on the 20 bars BEFORE the signal bar
            // (the Python module included the signal bar, so a break could never pass).
            int last = i - 1, lf = fi - 1;
            double bbMean = 0;
            for (int k = last - n + 1; k <= last; k++) bbMean += _bb.Top[k] - _bb.Bottom[k];
            bbMean /= n;
            double bbNow = _bb.Top[last] - _bb.Bottom[last];
            double bbRatio = bbMean > 0 ? bbNow / bbMean : 1.0;

            double atrRatio = _f.AtrRatio[lf];
            double atrMean = _f.AtrMean50[lf];
            if (double.IsNaN(atrRatio) || double.IsNaN(atrMean) || atrMean <= 0) return null;

            double hi = double.MinValue, lo = double.MaxValue;
            for (int k = last - n + 1; k <= last; k++)
            {
                hi = Math.Max(hi, _bars.HighPrices[k]);
                lo = Math.Min(lo, _bars.LowPrices[k]);
            }
            double rangeRatio = (hi - lo) / atrMean;
            if (!(bbRatio < 0.70 && atrRatio < 0.80 && rangeRatio < 1.5)) return null;

            // Real compression length (the Python module floored it at 8, so this check never bit)
            int dur = 0;
            for (int k = lf; k >= 0 && dur < 500; k--)
            {
                if (!double.IsNaN(_f.AtrRatio[k]) && _f.AtrRatio[k] < 0.80) dur++;
                else break;
            }
            if (dur < 8) return null;

            // Break on the signal bar: close beyond the box by 0.3 ATR on 1.5x volume
            double atr = _f.Atr[fi];
            double vr = _f.VolumeRatio[fi];
            double close = _bars.ClosePrices[i];
            if (double.IsNaN(atr) || atr <= 0 || double.IsNaN(vr) || vr < 1.5) return null;

            TradeType dir;
            if (close > hi + 0.3 * atr) dir = TradeType.Buy;
            else if (close < lo - 0.3 * atr) dir = TradeType.Sell;
            else return null;

            double height = hi - lo;
            if (height > 1.5 * atr) return null;
            bool longSide = dir == TradeType.Buy;

            // Entry is a limit at the box edge (a retest), since price is already past it.
            double entry = longSide ? hi : lo;
            return new TradeSignal
            {
                Strategy = "BO",
                Direction = dir,
                Entry = entry,
                Stop = longSide ? lo : hi,
                Tp1 = longSide ? entry + 0.5 * height : entry - 0.5 * height,
                Tp2 = longSide ? entry + BreakoutTp2Multiple * height : entry - BreakoutTp2Multiple * height,
                ExpiryBars = 2,
                MaxHoldBars = 8,
                MinRewardRisk = 2.5,
                Why = $"box {dur} bars, bb={bbRatio:F2} atrR={atrRatio:F2} vol={vr:F2}",
            };
        }

        /// <summary>R/S Hurst estimate on the last <paramref name="window"/> closes (port of helpers.hurst_exponent).</summary>
        private double Hurst(int i, int window)
        {
            var data = new double[window];
            for (int k = 0; k < window; k++) data[k] = _bars.ClosePrices[i - window + 1 + k];
            int[] candidates = { 10, 20, 40, 80, window / 2, window };
            var lags = new System.Collections.Generic.SortedSet<int>();
            foreach (var l in candidates) if (l >= 10 && l <= window) lags.Add(l);

            var xs = new System.Collections.Generic.List<double>();
            var ys = new System.Collections.Generic.List<double>();
            foreach (var lag in lags)
            {
                double m = 0;
                for (int k = 0; k < lag; k++) m += data[k];
                m /= lag;
                double cum = 0, mx = double.MinValue, mn = double.MaxValue, ss = 0;
                for (int k = 0; k < lag; k++)
                {
                    cum += data[k] - m;
                    mx = Math.Max(mx, cum); mn = Math.Min(mn, cum);
                    ss += (data[k] - m) * (data[k] - m);
                }
                double s = Math.Sqrt(ss / (lag - 1));
                if (s == 0) continue;
                xs.Add(Math.Log(lag));
                ys.Add(Math.Log((mx - mn) / s));
            }
            if (xs.Count < 2) return 0.5;
            double xm = 0, ym = 0;
            for (int k = 0; k < xs.Count; k++) { xm += xs[k]; ym += ys[k]; }
            xm /= xs.Count; ym /= xs.Count;
            double num = 0, den = 0;
            for (int k = 0; k < xs.Count; k++) { num += (xs[k] - xm) * (ys[k] - ym); den += (xs[k] - xm) * (xs[k] - xm); }
            return den > 0 ? num / den : 0.5;
        }
    }
}
