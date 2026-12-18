using System;
using System.Collections.Generic;

namespace cAlgo.Robots
{
    /// <summary>
    /// The four HMM inputs, computed bar by bar exactly as
    /// research/core/data/feature_engineer.py does:
    ///   log_return      = ln(close / prev close)
    ///   atr_14          = Wilder ATR (EWM alpha 1/14, adjust=False, valid after 14 bars)
    ///   atr_ratio       = atr_14 / 50-bar mean of atr_14
    ///   realised_vol_20 = stdev (ddof 1) of 20 simple returns * sqrt(252*96)
    ///   volume_ratio    = tick volume / 20-bar mean of tick volume
    /// It also keeps the per-bar ATR history the signal rules need.
    /// </summary>
    public sealed class BarFeatures
    {
        private readonly double _volAnn;
        private double _prevClose = double.NaN;
        private double _atr = double.NaN;
        private int _bars;
        private readonly Queue<double> _atrWin = new();
        private double _atrSum;
        private readonly Queue<double> _retWin = new();
        private readonly Queue<double> _volWin = new();
        private double _volSum;

        public readonly List<double> Atr = new();
        public readonly List<double> AtrMean50 = new();
        public readonly List<double> AtrRatio = new();
        public readonly List<double> VolumeRatio = new();
        public int Count => Atr.Count;

        public BarFeatures(double volAnnualisation) { _volAnn = volAnnualisation; }

        /// <summary>Feed one closed bar. Returns the HMM row, or null during warm-up.</summary>
        public double[] Add(double high, double low, double close, double volume)
        {
            _bars++;
            double tr = double.IsNaN(_prevClose)
                ? high - low
                : Math.Max(high - low, Math.Max(Math.Abs(high - _prevClose), Math.Abs(low - _prevClose)));
            _atr = double.IsNaN(_atr) ? tr : _atr + (tr - _atr) / 14.0;
            double atr = _bars >= 14 ? _atr : double.NaN;

            double atrMean = double.NaN;
            if (!double.IsNaN(atr))
            {
                _atrWin.Enqueue(atr); _atrSum += atr;
                if (_atrWin.Count > 50) _atrSum -= _atrWin.Dequeue();
                if (_atrWin.Count == 50) atrMean = _atrSum / 50.0;
            }
            double atrRatio = atrMean > 0 ? atr / atrMean : double.NaN;

            double logRet = double.NaN;
            if (!double.IsNaN(_prevClose) && _prevClose > 0)
            {
                logRet = Math.Log(close / _prevClose);
                _retWin.Enqueue(close / _prevClose - 1.0);
                if (_retWin.Count > 20) _retWin.Dequeue();
            }
            double rv = double.NaN;
            if (_retWin.Count == 20)
            {
                double mean = 0; foreach (var r in _retWin) mean += r; mean /= 20;
                double ss = 0; foreach (var r in _retWin) ss += (r - mean) * (r - mean);
                rv = Math.Sqrt(ss / 19.0) * _volAnn;
            }

            _volWin.Enqueue(volume); _volSum += volume;
            if (_volWin.Count > 20) _volSum -= _volWin.Dequeue();
            double volRatio = _volWin.Count == 20 && _volSum > 0 ? volume / (_volSum / 20.0) : double.NaN;

            _prevClose = close;
            Atr.Add(atr); AtrMean50.Add(atrMean); AtrRatio.Add(atrRatio); VolumeRatio.Add(volRatio);

            if (double.IsNaN(logRet) || double.IsNaN(atrRatio) || double.IsNaN(rv) || double.IsNaN(volRatio)
                || double.IsInfinity(logRet) || double.IsInfinity(volRatio))
                return null;
            return new[] { logRet, atrRatio, rv, volRatio };
        }
    }
}
