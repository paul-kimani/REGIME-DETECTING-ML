using System;
using System.Globalization;
using System.IO;
using System.Text;
using cAlgo.API;

namespace cAlgo.Robots
{
    /// <summary>
    /// Writes M15, H1 and H4 bars for the chart's symbol to CSV, then stops.
    /// Output: {Output folder}/{SYMBOL}_{TF}.csv with columns
    /// timestamp,open,high,low,close,volume (UTC, tick volume).
    /// Copy the files into research/data/ and run research/export_model.py.
    /// </summary>
    [Robot(TimeZone = TimeZones.UTC, AccessRights = AccessRights.FullAccess)]
    public class BarExporter : Robot
    {
        [Parameter("From (yyyy-MM-dd)", DefaultValue = "2020-01-01")]
        public string FromDate { get; set; }

        [Parameter("Output folder (blank = Documents/RegimeBot/data)", DefaultValue = "")]
        public string OutputFolder { get; set; }

        protected override void OnStart()
        {
            if (!DateTime.TryParseExact(FromDate, "yyyy-MM-dd", CultureInfo.InvariantCulture,
                    DateTimeStyles.AssumeUniversal | DateTimeStyles.AdjustToUniversal, out var from))
            {
                Print($"Could not read the date {FromDate}; use yyyy-MM-dd.");
                Stop();
                return;
            }

            string folder = string.IsNullOrWhiteSpace(OutputFolder)
                ? Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.MyDocuments), "RegimeBot", "data")
                : OutputFolder;
            Directory.CreateDirectory(folder);

            Export(TimeFrame.Minute15, "M15", from, folder);
            Export(TimeFrame.Hour, "H1", from, folder);
            Export(TimeFrame.Hour4, "H4", from, folder);
            Stop();
        }

        private void Export(TimeFrame timeFrame, string name, DateTime from, string folder)
        {
            var bars = MarketData.GetBars(timeFrame);
            while (bars.Count > 0 && bars.OpenTimes[0] > from)
                if (bars.LoadMoreHistory() <= 0) break;

            var sb = new StringBuilder("timestamp,open,high,low,close,volume\n");
            int rows = 0;
            // Skip the last bar: it is still forming.
            for (int i = 0; i < bars.Count - 1; i++)
            {
                if (bars.OpenTimes[i] < from) continue;
                sb.Append(bars.OpenTimes[i].ToString("yyyy-MM-ddTHH:mm:ssZ", CultureInfo.InvariantCulture)).Append(',')
                  .Append(bars.OpenPrices[i].ToString("R", CultureInfo.InvariantCulture)).Append(',')
                  .Append(bars.HighPrices[i].ToString("R", CultureInfo.InvariantCulture)).Append(',')
                  .Append(bars.LowPrices[i].ToString("R", CultureInfo.InvariantCulture)).Append(',')
                  .Append(bars.ClosePrices[i].ToString("R", CultureInfo.InvariantCulture)).Append(',')
                  .Append(bars.TickVolumes[i].ToString("R", CultureInfo.InvariantCulture)).Append('\n');
                rows++;
            }

            string path = Path.Combine(folder, $"{SymbolName}_{name}.csv");
            System.IO.File.WriteAllText(path, sb.ToString());
            string first = rows > 0 ? bars.OpenTimes[Math.Max(0, bars.Count - 1 - rows)].ToString("yyyy-MM-dd") : "none";
            Print($"{name}: wrote {rows} bars from {first} to {path}");
        }
    }
}
