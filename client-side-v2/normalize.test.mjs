import test from "node:test";
import assert from "node:assert/strict";
import { alignToModel, answersIn, cleanDataset, deriveEvent, looseNumber, multiAnswerColumns, withDerivedOutcome } from "./normalize.mjs";
import { dateValue, splitData } from "./data.mjs";
import { detectSchema } from "./schema.mjs";

const sheet = (columns, table) => ({ name: "t.csv", columns, rows: table.map(cells => Object.fromEntries(columns.map((c, i) => [c, cells[i]]))) });

test("amounts with currency signs, separators, percent signs and brackets become numbers", () => {
  const cases = { "1,200": "1200", "₹1,00,000.50": "100000.50", "$ 45": "45", "Rs. 500": "500", "45%": "45", "(300)": "-300",
    "-€12.5": "-12.5", "1 200 000": "1200000", "500/-": "500", "7": "7", "1e3": "1e3" };
  for (const [text, expected] of Object.entries(cases)) assert.equal(looseNumber(text), expected, text);
  for (const text of ["", "abc", "1,2", "12-03-2025", "+91 98765 43210", "A12", "1,2345"]) assert.equal(looseNumber(text), null, text);
});

test("a column is converted only when every entry is an amount, and placeholders become blank", () => {
  const { dataset, notes } = cleanDataset(sheet(["Amount", "Code", "Plain"], [["₹1,200", "A1", "5"], ["N/A", "1,200", "6"], ["300", "B2", "7"]]));
  assert.deepEqual(dataset.rows.map(r => r.Amount), ["1200", "", "300"]);
  assert.deepEqual(dataset.rows.map(r => r.Code), ["A1", "1,200", "B2"]);
  assert.deepEqual(notes.map(n => [n.column, n.kind]), [["Amount", "number"]]);
  assert.equal(detectSchema(dataset).columns[0].type, "numeric");
});

test("everyday date styles become ISO dates, day first unless the column proves otherwise", () => {
  const input = sheet(["Day first", "Proven month first", "Named", "Stamp", "Mixed up", "Iso"], [
    ["03/04/2025", "03/14/2025", "15 Mar 2025", "5-1-25 2:30 PM", "13/01/2025", "2025-01-02"],
    ["11/12/2025", "12/01/2025", "March 3, 2024", "31-12-2024 09:05:07", "01/13/2025", "2025-01-03"]]);
  const { dataset, notes } = cleanDataset(input);
  assert.deepEqual(dataset.rows.map(r => r["Day first"]), ["2025-04-03", "2025-12-11"]);
  assert.deepEqual(dataset.rows.map(r => r["Proven month first"]), ["2025-03-14", "2025-12-01"]);
  assert.deepEqual(dataset.rows.map(r => r.Named), ["2025-03-15", "2024-03-03"]);
  assert.deepEqual(dataset.rows.map(r => r.Stamp), ["2025-01-05T14:30:00", "2024-12-31T09:05:07"]);
  assert.deepEqual(dataset.rows.map(r => r["Mixed up"]), ["13/01/2025", "01/13/2025"]);
  for (const row of dataset.rows) for (const name of ["Day first", "Named", "Stamp"]) assert.ok(Number.isFinite(dateValue(row[name])));
  const byColumn = Object.fromEntries(notes.map(n => [n.column, n]));
  assert.equal(byColumn["Day first"].ambiguous, true);
  assert.equal(byColumn["Proven month first"].ambiguous, false);
  assert.equal(byColumn.Iso, undefined);
  const flipped = cleanDataset(input, { dayFirst: false }).dataset;
  assert.deepEqual(flipped.rows.map(r => r["Day first"]), ["2025-03-04", "2025-11-12"]);
  assert.equal(cleanDataset(sheet(["d"], [["31/02/2025"], ["01/03/2025"]])).notes.length, 0);
});

test("answers typed in different ways are merged so a yes/no outcome can be used", () => {
  const input = sheet(["x", "Paid late?"], [["1", "Yes"], ["2", "yes"], ["3", "No"], ["4", "No "], ["5", "YES"], ["6", "Yes"], ["7", "no"], ["8", "No"]]);
  assert.throws(() => splitData(input.rows, "Paid late?", "Yes"));
  const { dataset, notes } = cleanDataset(input);
  assert.deepEqual([...new Set(dataset.rows.map(r => r["Paid late?"]))].sort(), ["No", "Yes"]);
  assert.equal(notes[0].kind, "labels");
  assert.equal(Object.values(splitData(dataset.rows, "Paid late?", "Yes")).flat().length, 8);
  assert.equal(input.rows[1]["Paid late?"], "yes");
});

test("an untouched sheet is returned as it is", () => {
  const input = sheet(["a", "b"], [["1", "x"], ["2", "y"]]);
  const result = cleanDataset(input);
  assert.equal(result.dataset, input);
  assert.deepEqual(result.notes, []);
});

test("a new file is matched to the spellings and number formats a saved method learned", () => {
  const model = { features: ["plan", "spend"], target: "churned", positiveLabel: "Yes", negativeLabel: "No",
    preprocessing: [{ kind: "categorical", categories: ["Monthly", "Annual"] }, { kind: "numeric", magnitude: 1, mean: 0, deviation: 1 }] };
  const input = sheet(["plan", "spend", "churned"], [["monthly", "₹1,200", "YES"], ["Annual", "n/a", "No"], ["Weekly", "7", "maybe"]]);
  const aligned = alignToModel(input, model);
  assert.deepEqual(aligned.rows, [{ plan: "Monthly", spend: "1200", churned: "Yes" }, { plan: "Annual", spend: "", churned: "No" }, { plan: "Weekly", spend: "7", churned: "maybe" }]);
  const clean = sheet(["plan", "spend"], [["Monthly", "3"]]);
  assert.equal(alignToModel(clean, model), clean);
});

test("one answer from a column with several answers becomes a yes/no event", () => {
  const rows = Array.from({ length: 12 }, (_, i) => [String(i), ["Paid", "Late", "Unpaid"][i % 3]]);
  const input = sheet(["amount", "Status"], rows);
  assert.deepEqual(multiAnswerColumns(input, detectSchema(input)), ["Status"]);
  assert.deepEqual(answersIn(input, "Status"), ["Late", "Paid", "Unpaid"]);
  const { dataset, name } = deriveEvent(input, "Status", "Late");
  assert.equal(name, "Status is Late");
  assert.deepEqual(dataset.rows.slice(0, 3).map(r => r[name]), ["No", "Yes", "No"]);
  assert.deepEqual(dataset.derived, [{ name, source: "Status", label: "Late" }]);
  assert.equal(deriveEvent(dataset, "Status", "Late").dataset, dataset);
  assert.deepEqual(multiAnswerColumns(dataset, detectSchema(dataset)), ["Status"]);
  assert.throws(() => deriveEvent(input, "Status", "Missing"));
  const batch = withDerivedOutcome(sheet(["amount", "Status"], [["1", "late"], ["2", "Paid"], ["3", ""]]), dataset.derived[0]);
  assert.deepEqual(batch.rows.map(r => r[name]), ["Yes", "No", ""]);
  const noSource = sheet(["amount"], [["1"]]);
  assert.equal(withDerivedOutcome(noSource, dataset.derived[0]), noSource);
});

test("a column of amounts becomes an event above a chosen level and is rebuilt in a new file", async () => {
  const { countAbove, deriveNumberEvent, numberOutcomeColumns, typicalLevel, withDerivedOutcome } = await import("./normalize.mjs");
  const rows = Array.from({length: 40}, (_, i) => ({bill: "B" + i, days_to_pay: String(i + 1)}));
  const dataset = {name: "bills.csv", columns: ["bill", "days_to_pay"], rows};
  const detected = {columns: [{name: "bill", type: "categorical", role: "identifier", unique: 40, missing: 0},
    {name: "days_to_pay", type: "numeric", role: "predictor", unique: 40, missing: 0}]};
  assert.deepEqual(numberOutcomeColumns(dataset, detected), ["days_to_pay"]);
  assert.equal(typicalLevel(dataset, "days_to_pay"), 20);
  assert.deepEqual(countAbove(dataset, "days_to_pay", 30), {above: 10, total: 40});
  const made = deriveNumberEvent(dataset, "days_to_pay", 30);
  assert.equal(made.name, "days_to_pay is above 30");
  assert.equal(made.dataset.rows[29][made.name], "No");
  assert.equal(made.dataset.rows[30][made.name], "Yes");
  assert.equal(rows[0][made.name], undefined);
  assert.throws(() => deriveNumberEvent(dataset, "days_to_pay", 38), /at least 10 entries/);
  const fresh = withDerivedOutcome({name: "new.csv", columns: ["days_to_pay"], rows: [{days_to_pay: "45"}, {days_to_pay: "1,200"}, {days_to_pay: "12"}, {days_to_pay: ""}]}, made.dataset.derived[0]);
  assert.deepEqual(fresh.rows.map(row => row[made.name]), ["Yes", "Yes", "No", ""]);
});
