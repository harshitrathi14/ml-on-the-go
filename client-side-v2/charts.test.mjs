import test from "node:test";
import assert from "node:assert/strict";
import { describeTrend, trendSeries } from "./charts.mjs";
import { detectSchema } from "./schema.mjs";

const sheet = rows => ({ name: "t.csv", columns: Object.keys(rows[0]), rows });

test("sales are totalled by month when the sheet spans three or more months", () => {
  const rows = [];
  for (let month = 1; month <= 4; month++) for (let day = 1; day <= 5; day++) {
    rows.push({ order_date: "2025-0" + month + "-0" + day, sales_amount: String(100 * month + day), region: day % 2 ? "North" : "South" });
  }
  const data = sheet(rows), series = trendSeries(data, detectSchema(data));
  assert.equal(series.title, "Total sales amount by month");
  assert.deepEqual(series.points.map(p => [p.key, p.value, p.rows]), [["2025-01", 515, 5], ["2025-02", 1015, 5], ["2025-03", 1515, 5], ["2025-04", 2015, 5]]);
  assert.equal(series.points[0].label, "Jan 2025");
  assert.equal(describeTrend(series), "Highest in Apr 2025 (2,015), lowest in Jan 2025 (515), across 4 months.");
});

test("other measures are averaged, short spans use days, and sheets without a date give no chart", () => {
  const rows = Array.from({ length: 12 }, (_, i) => ({ seen: "2025-03-" + String(1 + i % 4).padStart(2, "0"), wait_minutes: String(10 + i), clinic: i % 2 ? "A" : "B" }));
  const data = sheet(rows), series = trendSeries(data, detectSchema(data));
  assert.equal(series.title, "Average wait minutes by day");
  assert.equal(series.points.length, 4);
  assert.equal(series.points[0].value, (10 + 14 + 18) / 3);
  const undated = sheet(rows.map(({ seen, ...rest }) => rest));
  assert.equal(trendSeries(undated, detectSchema(undated)), null);
});
