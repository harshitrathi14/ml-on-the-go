import test from "node:test";
import assert from "node:assert/strict";
import { describeReasons } from "./reasons.mjs";
import { scoresCSV } from "./data.mjs";
import { pythonPredictor, pythonTrainer } from "./python-engine.mjs";

const model = { features: ["visits_30d", "plan", "monthlySpend"], preprocessing: [
  { kind: "numeric", magnitude: 20, mean: 0.47, deviation: 1 }, { kind: "categorical", categories: ["Annual", "Monthly"] },
  { kind: "numeric", magnitude: 1, mean: 0, deviation: 1 }] };

test("reasons read as plain sentences with the usual value for comparison", () => {
  const row = { visits_30d: "2", plan: "Weekly", monthlySpend: "" };
  assert.equal(describeReasons(model, row, [[0, .3], [1, .1], [2, .05]]),
    "visits 30d is 2 (usually about 9.4); plan is Weekly (not seen before); monthly Spend is blank");
  assert.equal(describeReasons(model, { plan: "Monthly" }, [[1, .2]]), "plan is Monthly");
  assert.equal(describeReasons(model, row, null), "");
  assert.equal(describeReasons(model, row, [[9, .2]]), "");
});

test("the predictions file gains a reasons column only when reasons exist", () => {
  const rows = [{ a: "1" }, { a: "2" }];
  assert.equal(scoresCSV(rows, ["a"], [.9, .1], .5, "Yes", "No", ["a is 1, high", ""]),
    'a,probability,predicted_label,main_reasons\r\n1,0.9,Yes,"a is 1, high"\r\n2,0.1,No,\r\n');
  assert.equal(scoresCSV(rows, ["a"], [.9, .1], .5, "Yes", "No").split("\r\n")[0], "a,probability,predicted_label");
});

test("the on-device engine explains its highest estimates", async () => {
  const rows = Array.from({ length: 160 }, (_, i) => ({ use: String(i % 13), group: ["a", "b", "c"][i % 3], y: i % 13 > 7 ? "yes" : "no" }));
  const trainer = await pythonTrainer({ train: rows }, ["use", "group"], "y");
  const { model: fitted } = trainer.fit("boosting", "yes", 7);
  trainer.close();
  const predictor = await pythonPredictor(fitted);
  const [high, low] = predictor.explain([{ use: "12", group: "a" }, { use: "0", group: "a" }]);
  predictor.close();
  assert.equal(high[0][0], 0);
  assert.ok(high[0][1] > 0.05);
  assert.ok(!low.some(([index]) => index === 0));
  assert.match(describeReasons(fitted, { use: "12", group: "a" }, high), /^use is 12 \(usually about /);
});
