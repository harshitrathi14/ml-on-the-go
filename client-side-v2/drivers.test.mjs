import test from "node:test";
import assert from "node:assert/strict";
import { trainModel } from "./model.mjs";
import { parseCSV } from "./data.mjs";
import { rankedDrivers, describeDrivers, formatDriverPrompt } from "./drivers.mjs";

for (const scenario of [
  { target: "defaulted_within_90d", signal: "prior_missed_payments", noise: "account_age_months" },
  { target: "purchased_next_30d", signal: "prior_product_visits", noise: "days_since_signup" },
]) {
  test("rankings for " + scenario.target + " use columns and patterns in the selected CSV", () => {
    const { target, signal, noise } = scenario;
    const rows = Array.from({ length: 192 }, (_, index) => {
      const strength = index % 12, unrelated = Math.floor(index / 12);
      return [strength, unrelated, strength >= 7 ? "yes" : "no"].join(",");
    });
    const data = parseCSV([[signal, noise, target].join(","), ...rows].join("\n"));
    for (const algorithm of ["logistic", "forest", "boosting"]) {
      const model = trainModel({ algorithm, target, features: [signal, noise], positiveLabel: "yes", rows: data.rows, seed: 42 });
      const ranked = rankedDrivers(model.featureImportance);
      assert.equal(ranked[0].name, signal);
      assert.ok(ranked[0].importance > 0.5);
      assert.ok(describeDrivers(model).includes(target) && describeDrivers(model).includes(signal));
      // The target name stays the same. Reassign outcomes to test that the ranking follows the data.
      const changedRows = data.rows.map(row => ({ ...row, [target]: Number(row[noise]) >= 7 ? "yes" : "no" }));
      const refitted = trainModel({ algorithm, target, features: [signal, noise], positiveLabel: "yes", rows: changedRows, seed: 42 });
      assert.equal(rankedDrivers(refitted.featureImportance)[0].name, noise);
    }
  });
}

test("driver interpretation handles missing rankings, ties and a top five with an all-column denominator", () => {
  const list = Array.from({length: 8}, (_, i) => ({ feature: "col" + i, importance: i === 7 ? 0 : .2 }));
  const ranked = rankedDrivers(list);
  assert.equal(ranked.length, 5);
  assert.ok(Math.abs(ranked[0].importance - 1/7) < 1e-10);
  assert.match(describeDrivers({algorithm:"forest",target:"y",positiveLabel:"yes",featureImportance:list}), /share the lead/);
  assert.match(describeDrivers({algorithm:"onnx",featureImportance:[]}), /without a ranking/);
  assert.match(describeDrivers({algorithm:"logistic",featureImportance:[{feature:"a",importance:0}]}), /zero importance/);
  const prompt = formatDriverPrompt({algorithm:"forest",featureCount:1,filename:"hidden.csv"},
    [{name:"known_input",importance:1,values:["raw-row"]}], { target:"bought", positiveLabel:"yes", negativeLabel:"secret-other-label" });
  assert.match(prompt,/known_input/); assert.match(prompt,/bought/);
  assert.doesNotMatch(prompt,/hidden.csv|raw-row|secret-other-label/);
});
