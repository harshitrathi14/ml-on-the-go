import test from "node:test";
import assert from "node:assert/strict";
import { churnSample } from "./demo.mjs";
import { evaluateScores, driftReport } from "./data.mjs";
import { scoreModel } from "./model.mjs";
import { detectSchema } from "./schema.mjs";

test("probability validation uses labeled probability pairs and finite penalties at the extremes", () => {
  const rows = [{ y: "yes" }, { y: "no" }, { y: "" }];
  const m = evaluateScores(rows, [.8, .3, .2], "y", "yes");
  assert.equal(m.count, 2);
  assert.ok(Math.abs(m.brier - .065) < 1e-12);
  assert.ok(Math.abs(m.logLoss + (Math.log(.8) + Math.log(.7)) / 2) < 1e-12);
  const empty = evaluateScores([], [], "y", "yes");
  assert.equal(empty.brier, null);
  assert.equal(empty.logLoss, null);
  const reversed = evaluateScores(rows.slice(0, 2), [0, 1], "y", "yes");
  assert.equal(reversed.brier, 1);
  assert.ok(Number.isFinite(reversed.logLoss) && reversed.logLoss > 30);
});

test("the training worker returns the actual disjoint split rows and the fitted model's matching probabilities and drift", async () => {
  const messages = [], previous = globalThis.self;
  try {
    globalThis.self = { postMessage(message) { messages.push(message); } };
    await import("./pipeline.worker.mjs?split-validation");
    const data = churnSample();
    const schema = detectSchema(data);
    const options = { target: schema.target, positiveLabel: schema.positiveLabel, features: schema.features };
    for (const dateColumn of ["", schema.dateColumn]) {
      await self.onmessage({ data: { action: "train", rows: data.rows, ...options, algorithms: ["logistic", "forest"], seed: 17, dateColumn } });
      const response = messages.at(-1);
      assert.ok(response.result, response.error);
      const { cohorts, splitIndices, runs } = response.result;
      assert.deepEqual(Object.values(splitIndices).flat().sort((a,b) => a-b), data.rows.map((_,i) => i));
      for (const fit of runs) {
        const trainingRows = splitIndices.train.map(i => data.rows[i]);
        for (const [key, indices] of Object.entries(splitIndices)) {
          const rows = indices.map(i => data.rows[i]), scores = scoreModel(fit.model, rows), m = fit.metrics[key];
          assert.equal(fit.cohortScores[key].length, scores.length);
          assert.ok(scores.every((value, i) => Math.abs(value - fit.cohortScores[key][i]) < 1e-12));
          assert.equal(rows.length, cohorts[key].count);
          assert.equal(cohorts[key].firstDate, dateColumn ? rows[0][dateColumn] : null);
          assert.equal(cohorts[key].lastDate, dateColumn ? rows.at(-1)[dateColumn] : null);
          const check = evaluateScores(rows, scores, options.target, options.positiveLabel, fit.model.threshold);
          assert.deepEqual(m.confusion, check.confusion);
          assert.ok(Math.abs(m.brier - check.brier) < 1e-12);
          const drift = driftReport(trainingRows, rows, options.features, fit.cohortScores.train, fit.cohortScores[key]);
          assert.equal(m.psi, drift.psi);
          assert.deepEqual(cohorts[key].csi, drift.csi);
          assert.equal(m.maxCsi, Math.max(...drift.csi.map(x => x.value)));
        }
      }
      if (dateColumn) assert.ok(cohorts.test.lastDate < cohorts.oot.firstDate);
    }
  } finally {
    if (previous === undefined) delete globalThis.self;
    else globalThis.self = previous;
  }
});
