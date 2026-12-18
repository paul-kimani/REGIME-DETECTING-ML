using System;
using System.Collections.Generic;
using System.IO;
using System.Text.Json;

namespace cAlgo.Robots
{
    /// <summary>One timeframe's HMM, as written by research/export_model.py.</summary>
    public sealed class TimeframeHmm
    {
        public int NStates;
        public double[] ScalerMean;
        public double[] ScalerScale;
        public double[] StartProb;
        public double[][] TransMat;
        public double[][] Means;
        public double[][][] Covars;
        public string[] Labels;
    }

    public sealed class PersistenceConfig
    {
        public double BaseThreshold = 0.65;
        public Dictionary<string, Dictionary<string, double>> Thresholds = new();
        public Dictionary<string, int> CandleConfirmation = new();
        public double HighAtrThreshold = 1.4;
        public int HighAtrReduction = 1;
        public double LowAtrThreshold = 0.8;
        public int LowAtrIncrease = 1;
    }

    /// <summary>Everything the bot needs from models/{SYMBOL}.json.</summary>
    public sealed class RegimeModel
    {
        public string Symbol;
        public Dictionary<string, TimeframeHmm> Timeframes = new();
        public PersistenceConfig Persistence = new();
        public List<(int MaxCandles, double Multiplier)> AgeBands = new();
        public Dictionary<string, double> MtfWeights = new() { ["H4"] = 0.5, ["H1"] = 0.3, ["M15"] = 0.2 };
        public double VolAnnualisation = Math.Sqrt(252 * 96);

        public static RegimeModel Load(string path)
        {
            using var doc = JsonDocument.Parse(File.ReadAllText(path));
            var root = doc.RootElement;
            var m = new RegimeModel { Symbol = root.GetProperty("symbol").GetString() };

            foreach (var tf in root.GetProperty("timeframes").EnumerateObject())
                m.Timeframes[tf.Name] = ReadHmm(tf.Value);

            if (root.TryGetProperty("feature_settings", out var fs) &&
                fs.TryGetProperty("vol_annualisation", out var va))
                m.VolAnnualisation = va.GetDouble();

            if (root.TryGetProperty("persistence", out var p))
                m.Persistence = ReadPersistence(p);

            if (root.TryGetProperty("regime_age", out var age))
                foreach (var band in age.EnumerateObject())
                    m.AgeBands.Add((band.Value.GetProperty("max_candles").GetInt32(),
                                    band.Value.GetProperty("multiplier").GetDouble()));
            if (m.AgeBands.Count == 0)
                m.AgeBands.AddRange(new[] { (20, 1.0), (50, 0.85), (100, 0.70), (9999, 0.50) });

            if (root.TryGetProperty("mtf_weights", out var w))
                foreach (var kv in w.EnumerateObject())
                    m.MtfWeights[kv.Name] = kv.Value.GetDouble();

            foreach (var need in new[] { "M15", "H1", "H4" })
                if (!m.Timeframes.ContainsKey(need))
                    throw new InvalidDataException($"Model file has no {need} timeframe.");
            return m;
        }

        private static TimeframeHmm ReadHmm(JsonElement e)
        {
            return new TimeframeHmm
            {
                NStates = e.GetProperty("n_states").GetInt32(),
                ScalerMean = Vec(e.GetProperty("scaler_mean")),
                ScalerScale = Vec(e.GetProperty("scaler_scale")),
                StartProb = Vec(e.GetProperty("startprob")),
                TransMat = Mat(e.GetProperty("transmat")),
                Means = Mat(e.GetProperty("means")),
                Covars = Cube(e.GetProperty("covars")),
                Labels = Strings(e.GetProperty("state_labels")),
            };
        }

        private static PersistenceConfig ReadPersistence(JsonElement p)
        {
            var c = new PersistenceConfig();
            if (p.TryGetProperty("probability_threshold_base", out var b)) c.BaseThreshold = b.GetDouble();
            if (p.TryGetProperty("thresholds_by_current_regime", out var t))
                foreach (var cur in t.EnumerateObject())
                {
                    var d = new Dictionary<string, double>();
                    foreach (var kv in cur.Value.EnumerateObject()) d[kv.Name] = kv.Value.GetDouble();
                    c.Thresholds[cur.Name] = d;
                }
            if (p.TryGetProperty("candle_confirmation", out var cc))
                foreach (var kv in cc.EnumerateObject()) c.CandleConfirmation[kv.Name] = kv.Value.GetInt32();
            if (p.TryGetProperty("dynamic_n_adjustment", out var dn))
            {
                if (dn.TryGetProperty("high_atr_ratio_threshold", out var v1)) c.HighAtrThreshold = v1.GetDouble();
                if (dn.TryGetProperty("high_atr_n_reduction", out var v2)) c.HighAtrReduction = v2.GetInt32();
                if (dn.TryGetProperty("low_atr_ratio_threshold", out var v3)) c.LowAtrThreshold = v3.GetDouble();
                if (dn.TryGetProperty("low_atr_n_increase", out var v4)) c.LowAtrIncrease = v4.GetInt32();
            }
            return c;
        }

        private static double[] Vec(JsonElement e)
        {
            var r = new double[e.GetArrayLength()];
            int i = 0;
            foreach (var x in e.EnumerateArray()) r[i++] = x.GetDouble();
            return r;
        }

        private static double[][] Mat(JsonElement e)
        {
            var r = new double[e.GetArrayLength()][];
            int i = 0;
            foreach (var row in e.EnumerateArray()) r[i++] = Vec(row);
            return r;
        }

        private static double[][][] Cube(JsonElement e)
        {
            var r = new double[e.GetArrayLength()][][];
            int i = 0;
            foreach (var m in e.EnumerateArray()) r[i++] = Mat(m);
            return r;
        }

        private static string[] Strings(JsonElement e)
        {
            var r = new string[e.GetArrayLength()];
            int i = 0;
            foreach (var x in e.EnumerateArray()) r[i++] = x.GetString();
            return r;
        }
    }
}
