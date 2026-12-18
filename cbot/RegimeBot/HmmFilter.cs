using System;
using System.Collections.Generic;

namespace cAlgo.Robots
{
    /// <summary>
    /// Causal HMM forward filter: P(state | bars so far), updated once per
    /// closed bar. Mirrors ForwardFilter in research/core/regime/hmm_export.py,
    /// which the Python tests check against hmmlearn.
    /// </summary>
    public sealed class HmmFilter
    {
        private readonly TimeframeHmm _m;
        private readonly int _n, _d;
        private readonly double[][,] _chol;   // lower-triangular Cholesky factor per state
        private readonly double[] _logNorm;
        private readonly double[] _logStart;
        private readonly double[][] _logTrans;
        private double[] _logAlpha;

        public double[] Posterior { get; private set; }
        public bool Ready => Posterior != null;

        public HmmFilter(TimeframeHmm model)
        {
            _m = model;
            _n = model.NStates;
            _d = model.Means[0].Length;
            _chol = new double[_n][,];
            _logNorm = new double[_n];
            _logStart = new double[_n];
            _logTrans = new double[_n][];
            for (int k = 0; k < _n; k++)
            {
                _chol[k] = Cholesky(model.Covars[k]);
                double logDet = 0;
                for (int i = 0; i < _d; i++) logDet += Math.Log(_chol[k][i, i]);
                _logNorm[k] = -0.5 * _d * Math.Log(2 * Math.PI) - logDet;
                _logStart[k] = Math.Log(Math.Max(model.StartProb[k], 1e-300));
                _logTrans[k] = new double[_n];
                for (int j = 0; j < _n; j++)
                    _logTrans[k][j] = Math.Log(Math.Max(model.TransMat[k][j], 1e-300));
            }
        }

        public void Reset()
        {
            _logAlpha = null;
            Posterior = null;
        }

        /// <summary>Feed one raw (unscaled) feature row.</summary>
        public double[] Step(double[] x)
        {
            var z = new double[_d];
            for (int i = 0; i < _d; i++) z[i] = (x[i] - _m.ScalerMean[i]) / _m.ScalerScale[i];

            var la = new double[_n];
            for (int j = 0; j < _n; j++)
            {
                double prior;
                if (_logAlpha == null)
                    prior = _logStart[j];
                else
                {
                    double mx = double.NegativeInfinity;
                    for (int i = 0; i < _n; i++) mx = Math.Max(mx, _logAlpha[i] + _logTrans[i][j]);
                    double s = 0;
                    for (int i = 0; i < _n; i++) s += Math.Exp(_logAlpha[i] + _logTrans[i][j] - mx);
                    prior = mx + Math.Log(s);
                }
                la[j] = prior + LogEmission(j, z);
            }

            double m2 = double.NegativeInfinity;
            for (int j = 0; j < _n; j++) m2 = Math.Max(m2, la[j]);
            double s2 = 0;
            for (int j = 0; j < _n; j++) s2 += Math.Exp(la[j] - m2);
            double logZ = m2 + Math.Log(s2);

            var post = new double[_n];
            for (int j = 0; j < _n; j++)
            {
                la[j] -= logZ;
                post[j] = Math.Exp(la[j]);
            }
            _logAlpha = la;
            Posterior = post;
            return post;
        }

        /// <summary>Posterior summed by regime label (two states may share one).</summary>
        public Dictionary<string, double> LabelProbs()
        {
            var r = new Dictionary<string, double>();
            if (Posterior == null) return r;
            for (int k = 0; k < _n; k++)
            {
                r.TryGetValue(_m.Labels[k], out var v);
                r[_m.Labels[k]] = v + Posterior[k];
            }
            return r;
        }

        /// <summary>Most likely regime label and its probability.</summary>
        public (string Regime, double Confidence) Top()
        {
            string best = "RANGE";
            double p = 0;
            foreach (var kv in LabelProbs())
                if (kv.Value > p) { best = kv.Key; p = kv.Value; }
            return (best, p);
        }

        private double LogEmission(int k, double[] z)
        {
            // Solve L y = (z - mu) by forward substitution; quad form = y.y
            var L = _chol[k];
            var y = new double[_d];
            double q = 0;
            for (int i = 0; i < _d; i++)
            {
                double s = z[i] - _m.Means[k][i];
                for (int j = 0; j < i; j++) s -= L[i, j] * y[j];
                y[i] = s / L[i, i];
                q += y[i] * y[i];
            }
            return _logNorm[k] - 0.5 * q;
        }

        private static double[,] Cholesky(double[][] a)
        {
            int n = a.Length;
            var L = new double[n, n];
            for (int i = 0; i < n; i++)
                for (int j = 0; j <= i; j++)
                {
                    double s = a[i][j];
                    for (int k = 0; k < j; k++) s -= L[i, k] * L[j, k];
                    if (i == j)
                    {
                        if (s <= 0) throw new InvalidOperationException("Covariance is not positive definite.");
                        L[i, i] = Math.Sqrt(s);
                    }
                    else L[i, j] = s / L[j, j];
                }
            return L;
        }
    }
}
