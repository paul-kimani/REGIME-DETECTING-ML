using System;

namespace cAlgo.Robots
{
    /// <summary>
    /// Circuit breakers and prop-firm buffers, ported from
    /// research/configs/risk_params.yaml and prop_firm.yaml:
    ///   L1  daily loss 1.5% or 3 losses in a row  -> size x 0.7
    ///   L2  daily loss 2.5% or 5 losses in a row  -> no new trades until the next UTC day
    ///   L3  daily loss 4%, weekly 6% or 8% below peak equity -> no new trades until restart
    ///   Prop mode: daily loss 4% or 8% below the starting balance -> no new trades until restart
    /// </summary>
    public sealed class RiskGuard
    {
        public double DayStartBalance, WeekStartBalance, PeakEquity, InitialBalance;
        public int ConsecutiveLosses;
        public bool HaltedForDay, HaltedUntilRestart;
        public string HaltReason = "";
        private DateTime _day = DateTime.MinValue, _week = DateTime.MinValue;

        public bool PropMode;
        public double PropDailyBuffer = 0.04, PropTotalBuffer = 0.08;

        public void Init(double balance, DateTime now)
        {
            InitialBalance = DayStartBalance = WeekStartBalance = PeakEquity = balance;
            _day = now.Date;
            _week = WeekStart(now);
        }

        private static DateTime WeekStart(DateTime t) =>
            t.Date.AddDays(-(((int)t.DayOfWeek + 6) % 7));   // Monday

        public void Roll(DateTime now, double balance)
        {
            if (now.Date != _day)
            {
                _day = now.Date;
                DayStartBalance = balance;
                ConsecutiveLosses = 0;
                if (HaltedForDay) { HaltedForDay = false; HaltReason = ""; }
            }
            var ws = WeekStart(now);
            if (ws != _week) { _week = ws; WeekStartBalance = balance; }
        }

        public void OnTradeClosed(double netProfit)
        {
            if (netProfit < 0) ConsecutiveLosses++;
            else if (netProfit > 0) ConsecutiveLosses = 0;
        }

        /// <summary>Updates halts and returns the size multiplier (0 when halted).</summary>
        public double Evaluate(double equity)
        {
            PeakEquity = Math.Max(PeakEquity, equity);
            double daily = DayStartBalance > 0 ? (DayStartBalance - equity) / DayStartBalance : 0;
            double weekly = WeekStartBalance > 0 ? (WeekStartBalance - equity) / WeekStartBalance : 0;
            double fromPeak = PeakEquity > 0 ? (PeakEquity - equity) / PeakEquity : 0;
            double total = InitialBalance > 0 ? (InitialBalance - equity) / InitialBalance : 0;

            if (!HaltedUntilRestart)
            {
                if (daily >= 0.04 || weekly >= 0.06 || fromPeak >= 0.08)
                    Halt(true, $"L3: daily {daily:P1}, weekly {weekly:P1}, from peak {fromPeak:P1}");
                else if (PropMode && (daily >= PropDailyBuffer || total >= PropTotalBuffer))
                    Halt(true, $"prop buffer: daily {daily:P1}, total {total:P1}");
            }
            if (!HaltedForDay && !HaltedUntilRestart && (daily >= 0.025 || ConsecutiveLosses >= 5))
                Halt(false, $"L2: daily {daily:P1}, {ConsecutiveLosses} losses in a row");

            if (HaltedUntilRestart || HaltedForDay) return 0.0;
            if (daily >= 0.015 || ConsecutiveLosses >= 3) return 0.7;
            return 1.0;
        }

        private void Halt(bool untilRestart, string reason)
        {
            if (untilRestart) HaltedUntilRestart = true; else HaltedForDay = true;
            HaltReason = reason;
        }

        public static double VolatilityScalar(double atrRatio)
        {
            if (double.IsNaN(atrRatio)) return 1.0;
            if (atrRatio > 1.5) return 0.70;
            if (atrRatio > 1.2) return 0.85;
            if (atrRatio < 0.70) return 0.90;
            return 1.0;
        }
    }
}
