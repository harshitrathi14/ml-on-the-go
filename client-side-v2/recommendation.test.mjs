import test from "node:test";
import assert from "node:assert/strict";
import { evaluateScores } from "./data.mjs";
import { recommendModel } from "./recommendation.mjs";

const rows = Array.from({length: 8}, (_, i) => ({outcome: i < 4 ? "yes" : "no"}));
function run(algorithm, probabilities) {
  const measured = evaluateScores(rows, probabilities, "outcome", "yes", .5);
  return {algorithm, threshold: .5, metrics: {train: measured, test: measured, oot: measured, etrc: measured}};
}
const precise = run("logistic", [.99, .98, .49, .48, .47, .46, .45, .44]);
const sensitive = run("forest", [.9, .8, .7, .6, .75, .65, .2, .1]);

test("the selected goal changes the recommendation without fitting again", () => {
  const reports = [precise, sensitive];
  const byAuc = recommendModel(reports);
  assert.equal(byAuc.algorithm, "logistic");
  assert.equal(byAuc.status, "winner");
  assert.match(byAuc.explanation, /1\.000.*0\.813/);
  assert.match(byAuc.explanation, /4 positives and 4 negatives/);
  assert.match(byAuc.caveat, /both additional holdouts/);
  const byRecall = recommendModel(reports, "recall");
  assert.equal(byRecall.algorithm, "forest");
  assert.match(byRecall.explanation, /caught 4 of 4 actual positives/);
  assert.match(byRecall.explanation, /cutoff was 0\.5/);
  const byPrecision = recommendModel(reports, "precision");
  assert.equal(byPrecision.algorithm, "logistic");
  assert.match(byPrecision.explanation, /2 positive flags, 2 were correct/);
  assert.equal(recommendModel(reports, "f1").algorithm, "forest");
  assert.equal(recommendModel(reports, "constructor").criterion, "auc");
});

test("exact ties remain joint and tiny positive differences remain visible", () => {
  const same = {...precise, algorithm: "boosting"};
  const tie = recommendModel([precise, same]);
  assert.equal(tie.status, "tie");
  assert.equal(tie.algorithm, null);
  assert.deepEqual(tie.evidence.leaders, ["boosting", "logistic"]);
  assert.deepEqual(tie, recommendModel([same, precise]));
  const slightlyLower = { ...same, metrics: { ...same.metrics, test: {...same.metrics.test, auc: .99999} } };
  const close = recommendModel([precise, slightlyLower]);
  assert.equal(close.status, "close");
  assert.match(close.explanation, /0\.99999/);
  assert.match(close.caveat, /gap was 0\.00001/);
});

test("one, missing, empty, single-class and unequal-support comparisons cannot declare winners", () => {
  const withoutTest = {...sensitive, metrics: {train: sensitive.metrics.train}};
  assert.equal(recommendModel([]).status, "empty");
  assert.equal(recommendModel([precise]).status, "single");
  assert.equal(recommendModel([precise]).algorithm, null);
  assert.equal(recommendModel([precise, withoutTest]).status, "insufficient");
  assert.equal(recommendModel([withoutTest]).evidence.candidates[0].score, null);
  const unequal = {...sensitive, metrics:{test:{...sensitive.metrics.test, count:7}}};
  assert.equal(recommendModel([precise, unequal]).status, "insufficient");
  const oneClass = evaluateScores(rows.slice(0,4), [.9,.8,.7,.6], "outcome", "yes", .5);
  const oneClassRuns = [precise,sensitive].map(r => ({...r, metrics:{test:oneClass}}));
  assert.equal(recommendModel(oneClassRuns, "recall").status,"insufficient");
  const partlyComparable = recommendModel([precise, sensitive, {...withoutTest, algorithm:"boosting"}]);
  assert.equal(partlyComparable.algorithm,"logistic");
  assert.match(partlyComparable.caveat,/with a defined test score/);
});

test("extra holdouts and weak test AUC are reported without changing the selected rule", () => {
  const a = { ...precise, metrics: {test:{auc:.42,count:8}, oot:{auc:.2,count:4}, etrc:{auc:.6,count:4}} };
  const b = { ...sensitive, metrics: {test:{auc:.30,count:8}, oot:{auc:.75,count:4}, etrc:{auc:.4,count:4}} };
  const chosen = recommendModel([b,a]);
  assert.equal(chosen.algorithm, "logistic");
  assert.match(chosen.caveat,/Holdout 1 favored Random forest/);
  assert.match(chosen.caveat,/chance-ranking baseline/);
  const unknown = recommendModel([a, {...b, metrics: {test:b.metrics.test}}]);
  assert.match(unknown.caveat,/too little comparable evidence/);
});

test("evidence serializes controlled identifiers and numeric results only", () => {
  const a = { ...precise, filename: "secret-account.csv", label:"private-label", metrics: {...precise.metrics,
    test: {...precise.metrics.test, notes: "private-notes", example: 889221}} };
  const result = recommendModel([sensitive, a, {...precise, algorithm:"private-name"}]);
  assert.deepEqual(Object.keys(result.evidence), ["criterion","status","leader","leaders","candidates"]);
  assert.deepEqual(Object.keys(result.evidence.candidates[0]), ["algorithm","score","testRows","positives","negatives","threshold","holdout1","holdout2"]);
  assert.doesNotMatch(JSON.stringify(result.evidence),/secret|private-|889221/);
});
