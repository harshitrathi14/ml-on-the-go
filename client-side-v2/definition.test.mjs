import test from "node:test";
import assert from "node:assert/strict";
import { aggregate, describe, htmlReport, validationTables } from "./report.mjs";
import { formatInsightPrompt } from "./insights.mjs";

const definition = {
  unit: "Account snapshot at the internal review date",
  definition: "Customer requested <script>alert('private')</script> & closed the account",
  horizon: "Next 47 days",
  asOf: "After the internal renewal review",
  idColumn: "internal_reference_id",
};
function reportFixture(context = definition) {
  return {
    setup: null,
    candidates: [],
    active: {
      algorithm: "logistic", target: "private_outcome_column", positiveLabel: "PRIVATE_POSITIVE", negativeLabel: "PRIVATE_NEGATIVE",
      features: ["private_feature_column"], featureImportance: [], threshold: 0.6, trainingThreshold: 0.5,
      metrics: null, predictionContext: context,
    },
    batch: { name: "private_batch.csv", count: 2, positiveCount: 1, metrics: { count: 0 }, drift: null },
    insight: null,
  };
}

test("the local summary and shared HTML describe the selected model with safely escaped user definitions", () => {
  const report = reportFixture();
  const summary = describe(report), html = htmlReport(report);
  for (const value of Object.values(definition)) assert.ok(summary.includes(value));
  assert.match(html, /<h2>Prediction definition<\/h2>/);
  for (const key of ["unit", "horizon", "asOf", "idColumn"]) assert.ok(html.includes(definition[key]));
  assert.ok(html.includes("&lt;script&gt;alert(&#39;private&#39;)&lt;/script&gt; &amp;"));
  assert.ok(!html.includes("<script>"));
  report.setup = { predictionContext: { definition: "Different setup definition" }, description: "Time split", seed: 3, rowCount: 6 };
  assert.ok(!describe(report).includes("Different setup definition"));
  assert.ok(!htmlReport(report).includes("Different setup definition"));
});

test("older models and partial definitions continue to produce reports", () => {
  const legacy = reportFixture(null);
  assert.ok(!htmlReport(legacy).includes("Prediction definition"));
  assert.ok(!describe(legacy).includes("undefined"));
  legacy.setup = { description: "Time split", seed: 3, rowCount: 6, predictionContext: { definition: "Known outcome", horizon: "  " } };
  assert.match(describe(legacy), /Positive outcome — Known outcome/);
  assert.ok(!describe(legacy).includes("Prediction window"));
  assert.match(htmlReport(legacy), /Known outcome/);
});

test("all provider previews exclude prediction definitions, raw labels, field names and filenames", () => {
  const report = reportFixture();
  const aggregateData = aggregate(report);
  const preview = formatInsightPrompt(aggregateData);
  assert.ok(preview.includes('"algorithm": "logistic"') && preview.includes('"scoredCount": 2'));
  for (const value of [...Object.values(definition), report.active.target, report.active.positiveLabel,
    report.active.negativeLabel, ...report.active.features, report.batch.name]) {
    assert.ok(!JSON.stringify(aggregateData).includes(value));
    assert.ok(!preview.includes(value));
  }
  assert.equal(formatInsightPrompt({ ...aggregateData, predictionContext: definition, positiveLabel: report.active.positiveLabel }), preview);
});

test("the exported comparison names the selected goal and distinguishes its recommendation from the active model", () => {
  const report = reportFixture();
  report.candidates = [
    { algorithm:"forest", metrics:{test:{auc:.81,f1:.73,recall:.9}} },
    { algorithm:"logistic", metrics:{test:{auc:.83,f1:.75,recall:.6}} },
  ];
  report.recommendation = {status:"winner",criterion:"recall",title:"Random forest leads for recall",
    explanation:"It found 9 of 10 positives <on test>.",caveat:"The second holdout scored lower."};
  const html = htmlReport(report);
  assert.match(html,/<h2>Active model<\/h2><p>Logistic regression/);
  assert.match(html,/<h2>Model recommendation<\/h2><h3>Random forest leads for recall/);
  assert.match(html,/9 of 10 positives &lt;on test&gt;/);
  assert.match(html,/second holdout scored lower/);
  assert.match(html,/<th>Test recall<\/th>/);
  assert.match(html,/90\.0%/);
  delete report.recommendation;
  assert.doesNotMatch(htmlReport(report),/Model recommendation|Test recall/);
});

test("validation exports show cohort support, probability and drift checks, local CSI and data-grounded next actions", () => {
  const report = reportFixture(), matrix = {tp:3,tn:5,fp:1,fn:1};
  const metrics = {count:10, auc:.84, accuracy:.8, confusion:matrix, precision:.75, recall:.75, f1:.75, ks:.62, gini:.68, brier:.18, logLoss:.48, psi:.04, maxCsi:.07};
  report.active.metrics = {train:{...metrics,auc:.99},test:metrics,oot:{...metrics,auc:.66},etrc:{count:0,confusion:{tp:0,fp:0,tn:0,fn:0}}};
  report.setup = {dateColumn:"snapshot", cohorts:{test:{csi:[{feature:"balance <daily>",value:.07}]}}};
  const tables = validationTables(report.active.metrics,report.setup,.5);
  assert.equal(tables.length,3);
  const [fit,decisions,csi] = tables;
  assert.deepEqual(fit.rows.map(row=>row[0]),["Training","Test","Out-of-time holdout","Later holdout"]);
  assert.equal(fit.rows[1][fit.headers.indexOf("Brier score")],"0.18");
  assert.equal(fit.rows[1][fit.headers.indexOf("Max input CSI")],"0.07");
  assert.equal(fit.rows[3][fit.headers.indexOf("ROC AUC")],"—");
  assert.deepEqual(decisions.rows[1].slice(1,4),["10","4","6"]);
  assert.match(decisions.title,/threshold 0.5/);
  assert.equal(csi.details,true);assert.deepEqual(csi.rows[0],["balance <daily>","—","0.07","—","—"]);
  assert.equal(validationTables(report.active.metrics,null,.5)[0].rows[2][0],"Random holdout 1");
  const html = htmlReport(report);
  assert.match(html,/<h2>Model validation/);assert.match(html,/<h3>What happened\?/);
  assert.match(html,/caught 3 of those 4/);assert.match(html,/<h3>What to do next/);
  assert.match(html,/balance &lt;daily&gt;/);assert.doesNotMatch(html,/balance <daily>/);
  assert.match(html,/Out-of-time holdout/);assert.match(html,/Brier score/);
});

test("an imported scored model gets a labeled-batch account of the observed mistakes", () => {
  const report = reportFixture();
  report.batch.metrics = {count:2,confusion:{tp:0,tn:1,fp:0,fn:1},auc:.5};
  const html = htmlReport(report);
  assert.match(html,/On 2 labeled scoring rows/);assert.match(html,/missed 1/);
  assert.match(html,/What to do next/);
});

test("export leads with an actionable finding, escapes source labels and keeps detailed validation expandable", () => {
  const report = reportFixture();
  const first = {label:"Prior <late> payments",evidence:"The observed groups differed.",action:"Try an early reminder.",check:"Compare the share paid late."};
  report.actionFindings = {items:[first,{...first,label:"Terms & timing"}],caution:"Check on more rows."};
  const html = htmlReport(report);
  const factor = html.indexOf("Prior &lt;late&gt; payments"), change = html.indexOf(first.action);
  const measure = html.indexOf(first.check), performance = html.indexOf("How reliable was this check?");
  assert.ok(factor > 0 && factor < change && change < measure && measure < performance);
  assert.match(html,/<details><summary>See 1 more factor/);
  assert.match(html,/<details><summary>Method, validation measures/);
  assert.doesNotMatch(html,/<late>/);
  const prompt = formatInsightPrompt(aggregate(report));
  for (const local of [first.label,first.evidence,first.action,first.check]) assert.ok(!prompt.includes(local));
});

test("export includes plain-language spreadsheet and prediction intelligence before technical details", () => {
  const report = reportFixture();
  report.predictionIntelligence = {cards:[{title:"Where could it miss <events>?",evidence:"Held-out evidence.",
    action:"Review the missed rows.",howToCheck:"Count misses next month."}]};
  report.dataIntelligence = {cards:[{headline:"A weekly shift & change",evidence:"Later weeks were higher.",
    whyItMatters:"It repeated.",action:"Check the process.",howToCheck:"Track another month."}]};
  const html = htmlReport(report);
  assert.ok(html.indexOf("Where this prediction check needs attention") < html.indexOf("Method, validation measures"));
  assert.match(html,/Where could it miss &lt;events&gt;\?/);assert.doesNotMatch(html,/<events>/);
  assert.match(html,/More patterns worth checking in the spreadsheet/);assert.match(html,/A weekly shift &amp; change/);
  assert.match(html,/Review the missed rows/);assert.match(html,/Track another month/);
});
