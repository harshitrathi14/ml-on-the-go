import { describeDrivers, rankedDrivers } from "./drivers.mjs";
import { metricLabels, modelNames, selectionCriteria } from "./recommendation.mjs";
import { plainValidation, validationGuidance } from "./validation-guidance.mjs";

export { modelNames };
export const number = value => Number.isFinite(value) ? value.toLocaleString("en-US", { maximumFractionDigits: 3 }) : "—";
export const percentage = value => Number.isFinite(value) ? (100 * value).toFixed(1) + "%" : "—";
export const cohortNames = { train: "Training", test: "Test", oot: "Holdout 1", etrc: "Holdout 2" };

const predictionFields = [
  ["unit", "One row represents"],
  ["definition", "Positive outcome"],
  ["horizon", "Prediction window"],
  ["asOf", "When inputs are known"],
  ["idColumn", "Record or entity ID column"],
];

function predictionDetails(report) {
  if (!report.active) return [];
  const context = report.active.predictionContext ?? report.setup?.predictionContext;
  return predictionFields.filter(([key]) => typeof context?.[key] === "string" && context[key].trim())
    .map(([key, label]) => [label, context[key].trim()]);
}

function modelSummary(report) {
  const active = report.active;
  if (!active) return "Train or import a model to see a summary.";
  const notes = [modelNames[active.algorithm] + " uses " + active.features.length + " inputs to score the likelihood of “" + active.positiveLabel + "”."];
  const test = active.metrics?.test;
  if (test) {
    notes.push("At its training threshold of " + number(active.trainingThreshold) + ", the model identified " +
      test.confusion.tp + " positive test cases and missed " + test.confusion.fn + ". Test ROC AUC was " + number(test.auc) + ".");
  }
  const [lead] = rankedDrivers(active.featureImportance);
  if (lead) notes.push("A top-ranked training input was " + lead.name + ".");
  if (report.batch) {
    notes.push(report.batch.positiveCount + " of " + report.batch.count + " scored records met the selected threshold (" + number(active.threshold) + ").");
    if (report.batch.drift?.psi != null) notes.push("Score PSI against the reference batch was " + number(report.batch.drift.psi) + ".");
  }
  return notes.join(" ");
}

export function describe(report) {
  const summary = modelSummary(report);
  const details = predictionDetails(report);
  if (!details.length) return summary;
  return summary + "\n\n" + details.map(([label, value]) => label + " — " + value).join("\n");
}

// Only numeric aggregates and the known algorithm identifier cross the explanation boundary.
export function aggregate(report) {
  const a = report.active, b = report.batch;
  const metrics = a?.metrics?.test || b?.metrics;
  const values = (b?.drift?.csi || []).map(x => x.value).filter(Number.isFinite);
  return { algorithm: a.algorithm, trainCount: a.metrics?.train?.count ?? null, testCount: a.metrics?.test?.count ?? null,
    scoredCount: b?.count ?? null, featureCount: a.features.length, threshold: a.metrics?.test ? a.trainingThreshold : a.threshold,
    auc: metrics?.auc ?? null, ks: metrics?.ks ?? null, gini: metrics?.gini ?? null, accuracy: metrics?.accuracy ?? null,
    precision: metrics?.precision ?? null, recall: metrics?.recall ?? null, f1: metrics?.f1 ?? null,
    psi: b?.drift?.psi ?? null, maxCsi: values.length ? Math.max(...values) : null };
}

const esc = v => String(v ?? "").replace(/[&<>"']/g, ch => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[ch]);
function htmlTable(headers, rows) {
  return "<table><thead><tr>" + headers.map(x => "<th>" + esc(x) + "</th>").join("") + "</tr></thead><tbody>" +
    rows.map(row => "<tr>" + row.map(cell => "<td>" + esc(cell) + "</td>").join("") + "</tr>").join("") + "</tbody></table>";
}

export function evaluationRows(metrics) {
  return Object.entries(metrics || {}).map(([name, m]) => [cohortNames[name] || name, m.count, number(m.auc), number(m.ks),
    number(m.gini), percentage(m.accuracy), percentage(m.precision), percentage(m.recall), percentage(m.f1),
    [m.confusion.tp, m.confusion.fp, m.confusion.tn, m.confusion.fn].join(" / ")]);
}
export const metricHeaders = ["Cohort", "Rows", "ROC AUC", "KS", "Gini", "Accuracy", "Precision", "Recall", "F1", "TP / FP / TN / FN"];

export const validationNotes = "ROC AUC, KS and Gini measure how well scores separate the two outcomes. Lower Brier scores and log loss mean predicted probabilities were closer to observed outcomes. PSI measures how scores shifted from training. CSI measures how each input shifted. A dash means there were too few observations, a required class or denominator was missing, or the metric was unavailable.";

export function validationTables(metrics, setup, threshold) {
  const labels = {train: "Training", test: "Test",
    oot: setup?.dateColumn ? "Out-of-time holdout" : "Random holdout 1",
    etrc: setup?.dateColumn ? "Later holdout" : "Random holdout 2"};
  const splits = Object.keys(labels).filter(split => metrics?.[split]);
  if (!splits.length) return [];
  const fitting = { title: "Discrimination, probability quality and drift",
    headers: ["Cohort", "ROC AUC", "KS", "Gini", "Brier score", "Log loss", "Score PSI", "Max input CSI"],
    rows: splits.map(split => [labels[split], ...["auc", "ks", "gini", "brier", "logLoss", "psi", "maxCsi"].map(key => number(metrics[split][key]))]) };
  const decisions = { title: Number.isFinite(threshold) ? "Decisions at evaluation threshold " + number(threshold) : "Decisions at the evaluation threshold",
    headers: ["Cohort", "Labeled rows", "Actual positives", "Actual negatives", "Accuracy", "Precision", "Recall", "F1", "True positives / false positives / true negatives / false negatives"],
    rows: splits.map(split => {
      const m = metrics[split], matrix = m.confusion || {};
      const total = (a,b) => Number.isFinite(a) && Number.isFinite(b) ? number(a+b) : "—";
      return [labels[split], number(m.count), total(matrix.tp,matrix.fn), total(matrix.tn,matrix.fp),
        ...["accuracy", "precision", "recall", "f1"].map(key => percentage(m[key])),
        [matrix.tp, matrix.fp, matrix.tn, matrix.fn].map(number).join(" / ")];
    }) };
  const tables = [fitting, decisions];
  const byFeature = new Map();
  for (const split of splits) {
    for (const {feature, value} of setup?.cohorts?.[split]?.csi || []) {
      if (!byFeature.has(feature)) byFeature.set(feature, new Map());
      byFeature.get(feature).set(split, value);
    }
  }
  if (byFeature.size) tables.push({title:"Input drift by variable", details:true, headers:["CSV input", ...splits.map(split => labels[split])],
    rows: Array.from(byFeature, ([name, values]) => [name, ...splits.map(split => number(values.get(split)))])});
  return tables;
}

function findingsSection(report) {
  const finding = report.actionFindings;
  let section = "";
  if (finding?.items?.length) {
    const renderFinding = item => '<section><h3>' + esc(item.label) + '</h3><p>' + esc(item.evidence || "This was one of the columns the check relied on most across past entries. Its ranking alone does not tell us how a change would affect the outcome.") +
      '</p><h4>What you can try</h4><p>' + esc(item.action) + '</p><h4>How to tell if it helped</h4><p>' + esc(item.check) + '</p></section>';
    const [first, ...other] = finding.items;
    section = '<section><h2>What mattered most?</h2>' + (finding.tied ? '<p>Two or more columns shared the highest weight.</p>' : '') + renderFinding(first) +
      (finding.caution ? '<p>' + esc(finding.caution) + '</p>' : '') +
      (other.length ? '<details><summary>See ' + other.length + ' more ' + (other.length === 1 ? 'factor' : 'factors') + '</summary>' +
        other.map(renderFinding).join('') + '</details>' : '') + '</section>';
  }
  if (!section && report.active) section = '<section><h2>What you can try</h2><p>This check has no ranking of individual columns. Review a few past cases where the outcome happened and a few where it did not. Look for a process you could change, then record the outcomes after trying it on a small group.</p></section>';
  const prediction = report.predictionIntelligence;
  if (prediction?.cards?.length) {
    const renderCard = item => '<section><h3>' + esc(item.title || 'A check to make next') + '</h3>' +
      (item.table?.rows?.length ? '<p>' + esc(item.summary || '') + '</p>' + htmlTable(item.table.headers, item.table.rows) + '<p>' : '<p>' + esc(item.evidence)) +
      '</p><h4>What you could try</h4><p>' + esc(item.action) + '</p><h4>How to tell</h4><p>' + esc(item.howToCheck) + '</p></section>';
    const [first, ...other] = prediction.cards;
    const meaning = report.active?.target ? '<p>Here “the event” means “' + esc(report.active.target) + '” recorded as “' + esc(report.active.positiveLabel) + '”.</p>' : '';
    section += '<section><h2>Where this prediction check needs attention</h2>' + meaning + renderCard(first) +
      (other.length ? '<details><summary>See ' + other.length + ' more ' + (other.length === 1 ? 'check' : 'checks') + '</summary>' +
        other.map(renderCard).join('') + '</details>' : '') + '</section>';
  }
  const sales = report.salesPatterns;
  if (sales?.items?.length) {
    const comparisons = sales.items.map(item => '<h3>' + esc(item.label) + '</h3><p>' + esc(item.evidence) +
      '</p><p>' + esc(item.action) + '</p><p>' + esc(item.check) + '</p>').join('');
    section += '<details><summary>Patterns in the recorded sales</summary><p>' + esc(sales.basis) + '</p>' + comparisons + '</details>';
  }
  const intelligence = report.dataIntelligence;
  if (intelligence?.cards?.length) {
    const cards = intelligence.cards.map(item => '<section><h3>' + esc(item.headline || 'Pattern worth checking') + '</h3><p>' + esc(item.evidence) +
      '</p>' + (item.whyItMatters ? '<h4>Why this may matter</h4><p>' + esc(item.whyItMatters) + '</p>' : '') +
      '<h4>What you could try</h4><p>' + esc(item.action) + '</p><h4>How to tell</h4><p>' + esc(item.howToCheck) + '</p></section>').join('');
    section += '<details><summary>More patterns worth checking in the spreadsheet</summary><p>These are comparisons in the opened records, not proof that one thing caused another.</p>' + cards + '</details>';
  }
  const plain = plainValidation(report.active, report.setup, report.batch, report.candidates?.length || 0);
  if (!plain) return section;
  return section + [plain.versusGuessing, plain.workedOut].filter(Boolean).map(text => '<p>' + esc(text) + '</p>').join('') + '<details><summary>' + esc(plain.headline) + '</summary><p>' + esc(plain.intro) + '</p>' +
    (plain.counts.length ? htmlTable(["What happened", "Rows", "What it means"], plain.counts.map(c => [c.label, c.value, c.detail])) : '') +
    '<p>' + esc(plain.usefulness) + '</p><p>' + esc(plain.next) + '</p></details>';
}

function validationSection(active, setup, batch) {
  const tables = validationTables(active?.metrics, setup, active?.trainingThreshold);
  if (!tables.length && !batch?.metrics?.count) return "";
  const {assessment, actions, whatHappened} = validationGuidance(active, setup, batch);
  const {translations} = plainValidation(active, setup, batch);
  return '<section><h2>Model validation</h2>' + (whatHappened ? '<h3>What happened?</h3><p>' + esc(whatHappened) + '</p>' : '') +
    '<p>' + esc(assessment) + '</p>' +
    (actions.length ? '<h3>What to do next</h3><ul>' + actions.map(text => '<li>' + esc(text) + '</li>').join('') + '</ul>' : '') +
    (translations.length ? '<h3>Reading these results</h3>' + htmlTable(["Measure", "This check", "What it means"], translations) : '') +
    tables.map(table => '<h3>' + esc(table.title) + '</h3>' + htmlTable(table.headers, table.rows)).join('') +
    (tables.length ? '<p>' + esc(validationNotes) + '</p>' : '') + '</section>';
}

export function htmlReport(report) {
  const a = report.active, b = report.batch;
  const comparison = report.candidates.filter(r => r.metrics);
  const recommendation = report.recommendation;
  const criterion = recommendation?.criterion;
  const hasRecommendation = Boolean(recommendation && recommendation.status !== "empty" && Object.hasOwn(selectionCriteria, criterion));
  const metrics = ["auc", "f1"];
  if (hasRecommendation && !metrics.includes(criterion)) metrics.push(criterion);
  const recommendationSection = hasRecommendation ? '<section><h2>Model recommendation</h2><h3>' +
    esc(recommendation.title) + '</h3><p>' + esc(selectionCriteria[criterion]) + '</p><p>' + esc(recommendation.explanation) +
    '</p>' + (recommendation.caveat ? '<p>' + esc(recommendation.caveat) + '</p>' : '') + '</section>' : '';
  const definition = predictionDetails(report);
  const css = "body{max-width:68rem;margin:3rem auto;padding:0 1.25rem;font:16px/1.6 system-ui;color:#19352e}h1,h2{line-height:1.2}h2{margin-top:2rem}table{border-collapse:collapse;width:100%;font-size:.9rem}th,td{text-align:left;padding:.55rem;border-bottom:1px solid #cedbd4}th{background:#ebf2eb}p{white-space:pre-wrap;overflow-wrap:anywhere}section{overflow-x:auto}summary{cursor:pointer;padding:.6rem 0;font-weight:600}details{margin:1rem 0}h4{margin-bottom:0}h4+p{margin-top:.25rem}@media print{body{margin:0;padding:0}h2{break-after:avoid}tr{break-inside:avoid}details::details-content{content-visibility:visible;display:block}}";
  return '<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>ML on the Go · Run report</title><style>' +
    css + '</style></head><body><h1>ML on the Go · Run report</h1>' + findingsSection(report) +
    '<details><summary>Method, validation measures and technical report</summary><p>' + esc(modelSummary(report)) + '</p><h2>Active model</h2><p>' +
    esc(modelNames[a.algorithm] + " · Target: " + a.target + " · Positive label: " + a.positiveLabel + " · Scoring threshold: " + number(a.threshold)) +
    '</p>' + (definition.length ? '<section><h2>Prediction definition</h2>' +
      htmlTable(["Field", "Definition"], definition) + '</section>' : '') +
    (report.setup ? '<h2>Training setup</h2><p>' + esc(report.setup.description + " · Seed " + report.setup.seed + " · " + report.setup.rowCount + " rows") + '</p>' : '') +
    recommendationSection +
    (comparison.length ? '<section><h2>Model comparison</h2>' + htmlTable(["Model", ...metrics.map(metric => metricLabels[metric])],
      comparison.map(r => [modelNames[r.algorithm], ...metrics.map(metric => metric === "auc" ?
        number(r.metrics.test?.[metric]) : percentage(r.metrics.test?.[metric]))])) + '</section>' : '') +
    validationSection(a, report.setup, b) +
    '<section><h2>Which inputs mattered most?</h2><p>' + esc(describeDrivers(a)) + '</p>' + htmlTable(["Feature", "Relative importance"], a.featureImportance.map(f => [f.feature, percentage(f.importance)])) + '</section>' +
    (b ? '<h2>Scoring batch</h2><p>' + esc(b.name + " · " + b.count + " records · " + b.positiveCount + " predicted positive") + '</p>' +
      (b.metrics.count ? htmlTable(metricHeaders, evaluationRows({ "Scored labels": b.metrics })) : '') +
      (b.drift ? '<section><h2>Distribution drift</h2><p>Score PSI: ' + esc(number(b.drift.psi)) + '</p>' + htmlTable(["Feature", "CSI"], b.drift.csi.map(c => [c.feature, number(c.value)])) + '</section>' : '') : '') +
    '</details>' +
    (report.insight ? '<h2>Explanation</h2><p>' + esc(report.insight.provider + " · " + report.insight.model) + '</p><p>' + esc(report.insight.text) + '</p>' : '') +
    '</body></html>';
}
