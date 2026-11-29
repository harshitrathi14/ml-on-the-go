import { spreadsheetFormat, openWorkbook, chooseWorkbookSheet } from "./workbook.mjs";
import { evaluateScores, parseCSV, profileData, scoresCSV } from "./data.mjs";
import { detectSchema } from "./schema.mjs";
import { mountSetupGuide } from "./setup-guide.mjs";
import { mountSetupAssistant } from "./setup-assistant-ui.mjs";
import { mountReportSiteTools } from "./report-site-tools.mjs";
import { mountTestRoc, testCounts, testCurve } from "./test-roc.mjs";
import { mountCohortView } from "./cohort-view.mjs";
import { mountWorkbenchChat } from "./workbench-chat-ui.mjs";
import { showQuickInsights } from "./quick-insights.mjs";
import { salesPatternsFor, renderSalesPatterns } from "./sales-patterns.mjs";
import { smartInsights } from "./smart-insights.mjs";
import { predictionIntelligence } from "./prediction-intelligence.mjs";
import { renderIntelligence } from "./intelligence-ui.mjs";
import { mountExamples } from "./examples.mjs";
import { mountHeroExample } from "./hero-example.mjs";
import { actionFindings } from "./action-findings.mjs";
import { rankedDrivers } from "./drivers.mjs";
import { metricLabels, recommendModel, selectionCriteria } from "./recommendation.mjs";
import { plainValidation, readableColumn, validationGuidance } from "./validation-guidance.mjs";
import { validateModel } from "./model.mjs";
import { churnSample } from "./demo.mjs";
import { modelNames, number, percentage, describe, aggregate, htmlReport, validationNotes, validationTables } from "./report.mjs";
import { formatInsightPrompt, requestInsight } from "./insights.mjs";
import { mountAccess } from "./access-ui.mjs";
import { mountOnnx } from "./onnx.mjs";
import { mountPlan } from "./plan-ui.mjs";
import { alignToModel, answersIn, cleanDataset, countAbove, deriveEvent, deriveNumberEvent, multiAnswerColumns, numberOutcomeColumns, typicalLevel, withDerivedOutcome } from "./normalize.mjs";
import { barChart, lineChart, tradeoffChart, trendSeries } from "./charts.mjs";
import { describeReasons } from "./reasons.mjs";
import { clearSession, loadSession, savedSummary, saveSession } from "./session-store.mjs";
import { entryTool, formatEntryPrompt, formatTeamPrompt, mountShareTool, teamTool } from "./share-site-tools.mjs";

const $ = id => document.getElementById(id);
mountHeroExample($("hero-example"));
$("guide-open").addEventListener("click", () => $("user-guide").showModal());
const put = (id, content) => { $(id).textContent = content; };
const disable = (id, flag) => { $(id).disabled = Boolean(flag); };
const selectOptions = (id, pairs) => $(id).replaceChildren(...pairs.map(([value, label]) => new Option(label, value)));
const checked = selector => Array.from(document.querySelectorAll(selector + ":checked"), item => item.value);
const emptyScore = "Score a dataset to see predictions.";
const plan = mountPlan();
const access = mountAccess();
let training = null, profile = null, detected = null, setup = null, models = [], active = null;
let savedMethodRequested = false;
let criterion = "auc", recommendation = null;
let chat, chatFileRevision = 0, chatUseNewFile = false;
const guide = mountSetupGuide({ getModel: () => activeModel()?.model || null, onChange: kind => {
  invalidateTraining();
  if (kind === "idColumn" && training) selectFeatures(false);
} });
const assistant = mountSetupAssistant({
  getSchema: () => detected && { ...detected, positiveLabel: $("positive-label").value },
  getPlan: () => plan,
});
let batch = null, reference = null, batchResult = null, insight = null, insightRequest = null;
let validationEntry, validationBatch, displayedSales;
let cleaning = { notes: [] }, stoppedByVisitor = false, teamSummary = "", entryNotes = new Map();
const smartCache = new WeakMap();
let serial = 0, scoreRevision = 0, trainingRevision = 0, trainingBusy = false, externalScoring = false;
const jobs = new Map(), fileReads = new Map();
const cohortView = mountCohortView({ table, download });
const rocExplorer = mountTestRoc($("test-roc-explorer"));
const reportAssistant = mountReportSiteTools({
  getSnapshot() {
    const entry = activeModel();
    if (!entry || !currentFindings(entry) || !entry.metrics && !entry.model.featureImportance?.length && !batchResult) return null;
    const model = entry.model;
    const runReport = report();
    return { identity: [active, scoreRevision, Boolean(batchResult)].join("/"), summary: aggregate(runReport),
      drivers: rankedDrivers(model.featureImportance), outcome: { target: model.target, positiveLabel: model.positiveLabel },
      recommendation: runReport.recommendation,
      validation: entry.metrics ? { metrics: entry.metrics, chronological: Boolean(runReport.setup?.dateColumn),
        threshold: runReport.active.trainingThreshold } : null };
  },
  presentExplanation(text) {
    invalidateInsight();
    insight = { provider: "Signed-in ChatGPT", model: "Current conversation", text };
    renderReport();
    return true;
  },
});
// Keep a finished run available when the account acknowledgement is lost in transit.
const unsynced = new Map();
let retryTimer;
async function acknowledge(ticket) {
  try {
    await access.complete(ticket);
    unsynced.delete(ticket.runId);
  } catch (error) {
    if (error.status && error.status < 500) throw error;
    unsynced.set(ticket.runId, ticket);
    put("global-status", "Results are available on this device. Reconnecting to confirm account usage…");
    clearTimeout(retryTimer); retryTimer = setTimeout(syncUsage, 7000);
  }
}
async function syncUsage() {
  clearTimeout(retryTimer);
  for (const ticket of unsynced.values()) {
    try { await acknowledge(ticket); }
    catch (error) { unsynced.delete(ticket.runId); put("global-status", error.message); return; }
  }
  if (!unsynced.size) put("global-status", "");
}
window.addEventListener("online", () => { if (unsynced.size) void syncUsage(); });

function table(container, headers, rows, caption) {
  const element = document.createElement("table");
  if (caption) element.createCaption().textContent = caption;
  const head = element.createTHead().insertRow();
  for (const name of headers) {
    const th = document.createElement("th"); th.scope = "col"; th.textContent = name; head.append(th);
  }
  const body = element.createTBody();
  for (const values of rows) {
    const tr = body.insertRow();
    for (const value of values) {
      const td = tr.insertCell();
      if (value instanceof Node) td.append(value);
      else td.textContent = String(value ?? "—");
    }
  }
  (typeof container === "string" ? $(container) : container).replaceChildren(element);
}
function download(data, type, name) {
  const url = URL.createObjectURL(new Blob([data], { type }));
  const link = document.createElement("a"); link.href = url; link.download = name;
  document.body.append(link); link.click(); link.remove();
  setTimeout(() => URL.revokeObjectURL(url), 30000);
}
function cancel(action) {
  if (jobs.has(action)) jobs.get(action)();
}
function compute(action, payload, progress) {
  cancel(action);
  return new Promise((resolve, reject) => {
    const worker = new Worker(new URL("./pipeline.worker.mjs", import.meta.url), { type: "module" });
    function finish() { worker.terminate(); jobs.delete(action); }
    jobs.set(action, () => { finish(); reject(new DOMException("Inputs changed.", "AbortError")); });
    worker.onerror = event => { finish(); reject(new Error(event.message || "The browser could not start the computation.")); };
    worker.onmessage = ({ data }) => {
      if (data.progress) { progress?.(data.progress); return; }
      finish();
      if (data.error) reject(new Error(data.error)); else resolve(data.result);
    };
    worker.postMessage({ action, ...payload });
  });
}
function invalidateInsight() {
  insightRequest?.abort(); insightRequest = null; insight = null; put("insight-status", "");
}
function invalidateScore() {
  scoreRevision++; externalScoring = false; cancel("score"); batchResult = null; invalidateInsight(); clearShared();
  $("review-list").hidden = true;
  put("score-results", emptyScore); put("score-status", "");
  put("drift-results", reference ? "Selected reference: " + reference.name : "Score a batch to compare its distribution with a reference.");
  disable("download-scores", true);
}
function activeModel() { return models.find(item => item.id === active); }
function trainedCandidates() {
  return models.filter(entry => entry.metrics).map(entry => ({
    algorithm: entry.model.algorithm, metrics: entry.metrics, threshold: entry.model.threshold,
  }));
}
function renderRecommendation(container, choice) {
  container.replaceChildren();
  container.hidden = !choice;
  if (!choice) return;
  const title = document.createElement("h3"), reason = document.createElement("p");
  title.textContent = choice.title; reason.textContent = choice.explanation;
  container.append(title, reason);
  if (choice.caveat) {
    const caveat = document.createElement("p"); caveat.className = "hint";
    caveat.textContent = choice.caveat; container.append(caveat);
  }
  if (setup) {
    const source = document.createElement("p"); source.className = "hint";
    source.textContent = setup.name + " · Predicting “" + setup.target + "” = “" + setup.positiveLabel + "”";
    container.append(source);
  }
  const leader = models.find(entry => entry.metrics && entry.model.algorithm === choice.algorithm);
  const activeEntry = activeModel();
  if (activeEntry) {
    const current = document.createElement("p"); current.className = "hint";
    current.textContent = "Active scoring model · " + activeEntry.name;
    container.append(current);
  }
  if (leader && leader.id !== active) {
    const button = document.createElement("button");
    button.type = "button"; button.className = "button secondary";
    button.textContent = "Use " + leader.name + " for scoring";
    button.addEventListener("click", () => { active = leader.id; listModels(); });
    container.append(button);
  }
}
function element(tag, text, className) {
  const node = document.createElement(tag);
  if (text) node.textContent = text;
  if (className) node.className = className;
  return node;
}

function renderActionFindings(container, finding, model) {
  container.replaceChildren();
  container.hidden = !model;
  if (!model) return;
  if (!finding?.items?.length) {
    container.append(element("h3", "What you can try"), element("p", "This check has no ranking of individual columns. Review a few past cases where the outcome happened and a few where it did not. Look for a process you could change, then record the outcomes after trying it on a small group."));
    return;
  }
  container.append(element("h3", "What mattered most?"));
  const drivers = rankedDrivers(model.featureImportance);
  if (drivers.length > 1) {
    container.append(barChart(document, drivers.map(item => ({ label: readableColumn(item.name), share: item.importance, display: percentage(item.importance) })),
      "How much the check relied on each column"),
      element("p", "A longer bar means the check relied on that column more. It does not show whether the column raises or lowers the chance.", "hint"));
  }
  function showItem(item, primary) {
    const section = element("section", null, "action-finding");
    section.append(element("h4", item.label));
    if (primary && finding.tied) section.append(element("p", "This column shared the highest weight with another column."));
    if (item.evidence) section.append(element("p", item.evidence));
    else section.append(element("p", "This was one of the columns the check relied on most across past entries. Its ranking alone does not tell us how a change would affect the outcome."));

    for (const [label, text] of [["What you can try", item.action], ["How to tell if it helped", item.check]]) {
      if (text) section.append(element("h4", label), element("p", text));
    }
    if (primary && finding.caution) section.append(element("p", finding.caution, "hint"));
    return section;
  }
  container.append(showItem(finding.items[0], true));
  const other = finding.items.slice(1);
  if (other.length) {
    const details = element("details", null, "guide-details");
    details.append(element("summary", "See " + other.length + " more " + (other.length === 1 ? "factor" : "factors")));
    for (const item of other) details.append(showItem(item, false));
    container.append(details);
  }
}

function reviewCases(filter) {
  switchTab("report", true);
  $("findings-advanced").open = true;
  $("cohort-records").open = true;
  $("cohort-split").value = "test";
  $("cohort-filter").value = filter;
  $("cohort-filter").dispatchEvent(new Event("change"));
  $("cohort-filter").focus();
}

function renderValidationPanels(runReport) {
  const {active: model, setup: runSetup, batch: checkedBatch} = runReport;
  const groups = model?.metrics ? validationTables(model.metrics, runSetup, model.trainingThreshold) : [];
  const plain = plainValidation(model, runSetup, checkedBatch, runReport.candidates?.length || 0);
  for (const view of ["training", "report"]) {
    const container = $(view + "-validation");
    const keepAuditOpen = container.querySelector(".validation-tables")?.open;
    const keepCheckOpen = container.querySelector(".validation-guidance")?.open;
    container.replaceChildren();
    renderActionFindings($(view + "-drivers"), runReport.actionFindings, model);
    container.hidden = !plain;
    if (!plain) continue;
    const summary = element("details", null, "guide-details validation-guidance");
    summary.open = Boolean(keepCheckOpen);
    summary.append(element("summary", plain.headline), element("p", plain.intro));
    if (plain.counts.length) {
      const list = element("dl", null, "outcome-counts");
      for (const {label, value, detail} of plain.counts) {
        const group = element("div", null, "outcome-count");
        const term = element("dt", label);
        const count = element("dd");
        count.append(element("strong", String(value)), element("span", detail));
        group.append(term, count); list.append(group);
      }
      summary.append(list);
    }
    summary.append(element("p", plain.usefulness), element("p", plain.next, "hint"));
    const confusion = model?.metrics?.test?.confusion;
    if (confusion?.fn || confusion?.fp) {
      const filter = confusion.fn >= confusion.fp ? "missed" : "false";
      const button = element("button", filter === "missed" ? "Review missed cases" : "Review false alarms", "button subtle");
      button.type = "button"; button.onclick = () => reviewCases(filter); summary.append(button);
    }
    for (const text of [plain.versusGuessing, plain.workedOut]) if (text) container.append(element("p", text, "plain-proof"));
    container.append(summary);
    if (!groups.length && !plain.translations.length) continue;
    const audit = element("details", null, "guide-details validation-tables");
    audit.open = Boolean(keepAuditOpen);
    audit.append(element("summary", "See all accuracy and reliability checks"));
    const scrollTable = (headers, rows, title) => {
      const box = element("div", null, "result-body scroll-box");
      box.tabIndex = 0; box.setAttribute("role", "region"); box.setAttribute("aria-label", title);
      table(box, headers, rows, title);
      return box;
    };
    if (plain.translations.length) {
      audit.append(scrollTable(["Measure", "This check", "What it means"], plain.translations, "Reading these results"));
    }
    for (const [i, group] of groups.entries()) {
      const box = scrollTable(group.headers, group.rows, group.title);
      if (i === 0 && view === "training") box.id = "evaluation";
      if (group.details) {
        const details = element("details", null, "guide-details");
        details.append(element("summary", group.title), box); audit.append(details);
      } else audit.append(box);
    }
    if (groups.length) audit.append(element("p", validationNotes, "hint"));
    if (runReport.validationGuidance) {
      const {assessment, actions} = runReport.validationGuidance;
      audit.append(element("p", assessment));
      const list = element("ul");
      for (const text of actions) list.append(element("li", text));
      if (list.children.length) audit.append(list);
    }
    summary.append(audit);
  }
}

function currentFindings(entry) {
  if (!entry) return false;
  if (!entry.metrics) return !chatUseNewFile;
  return entry.cohortSource?.data === training && entry.model.target === $("target-column").value &&
    entry.model.positiveLabel === $("positive-label").value;
}

function dataIntelligence() {
  if (!training || !detected) return null;
  const target = $("target-column").value, positiveLabel = $("positive-label").value;
  const key = JSON.stringify([target, positiveLabel]);
  let results = smartCache.get(training);
  if (!results) { results = new Map(); smartCache.set(training, results); }
  if (!results.has(key)) {
    const options = target ? {target, ...(positiveLabel ? {positiveLabel} : {})} : {};
    results.set(key, smartInsights(training, detected, options));
  }
  return results.get(key);
}

function displayDataIntelligence() {
  const result = dataIntelligence();
  const sales = salesPatternsFor(training);
  if (!result?.cards?.length || !sales?.items?.length) return result;
  const covered = new Set(sales.items.map(item => item.field).filter(Boolean));
  const overlapping = new Set(["group-difference", "numeric-relationship", "event-rate", "concentration"]);
  return {...result, cards: result.cards.filter(card =>
    !overlapping.has(card.kind) || !(card.columns || []).some(column => covered.has(column)))};
}

function refreshDataIntelligence() {
  const result = displayDataIntelligence();
  const options = {title:"More patterns worth checking",
    intro:"These comparisons use only this sheet. They are questions to investigate, not proof that one thing caused another."};
  renderIntelligence($("deep-file-intelligence"), result, options);
  renderIntelligence($("report-data-intelligence"), result, options);
}

function refreshFileFindings() {
  showQuickInsights($("report-file-highlights"), training, detected);
  refreshDataIntelligence();
  for (const id of ["findings-advanced","training-methods","report-ai-settings","report-chatgpt-option"]) $(id).open = false;
}

function setControls() {
  const model = activeModel();
  $("tab-report").hidden = !training && !model;
  $("tab-score").hidden = !currentFindings(model) && !savedMethodRequested;
  const validEvent = detected?.labels.length === 2 && detected.labels.includes($("positive-label").value);
  disable("train-button", !validEvent || training.rows.length < 3 || trainingBusy || jobs.has("train"));
  disable("score-button", !model || !batch || externalScoring || jobs.has("score"));
  $("entry-chatgpt-option").hidden = !batchResult?.reasonText;
  $("keep-result").disabled = !models.some(entry => entry.metrics);
  disable("export-model", !model || model.model.algorithm === "onnx");
  for (const id of ["download-html", "download-json", "print-report"]) disable(id, !model);
  disable("generate-insights", !model || insightRequest || ($("insight-provider").value === "chatgpt" && !plan.ready()));
}
function report() {
  const entry = activeModel();
  const m = entry?.model;
  const runSetup = entry?.metrics ? setup : null;
  const activeReport = m ? { algorithm: m.algorithm, features: m.features, target: m.target, positiveLabel: m.positiveLabel, negativeLabel: m.negativeLabel,
    predictionContext: m.predictionContext || null, threshold: $("threshold").validity.valid && Number.isFinite($("threshold").valueAsNumber) ? $("threshold").valueAsNumber : m.threshold, trainingThreshold: m.threshold, featureImportance: m.featureImportance, metrics: entry.metrics ?? null } : null;
  const batchReport = batchResult ? { name: batch.name, count: batchResult.scores.length, positiveCount: batchResult.positiveCount,
    metrics: batchResult.metrics, drift: batchResult.drift, reference: batchResult.referenceName, unknownLabels: batchResult.unknownLabels } : null;
  const threshold = activeReport?.threshold;
  const predictionEntry = entry?.metrics && currentFindings(entry) ?
    (Number.isFinite(threshold) && threshold !== entry.model.threshold ? {...entry, model:{...entry.model, threshold}} : entry) : null;
  return { version: 2, setup: runSetup, candidates: entry?.metrics ? trainedCandidates() : [],
    recommendation: entry?.metrics ? recommendation : null,
    active: activeReport, actionFindings: entry ? actionFindings(entry) : null, validationGuidance: activeReport ? validationGuidance(activeReport, runSetup, batchReport) : null,
    salesPatterns: entry?.metrics && currentFindings(entry) ? salesPatternsFor(training) : null,
    dataIntelligence: training ? displayDataIntelligence() : null,
    predictionIntelligence: predictionEntry ? predictionIntelligence(predictionEntry, runSetup) : null,
    batch: batchReport,
    insight };
}
function renderReport() {
  const r = report();
  if (displayedSales !== r.salesPatterns) {
    displayedSales = r.salesPatterns;
    renderSalesPatterns($("report-sales-patterns"), displayedSales);
  }
  const entry = activeModel();
  const relevant = currentFindings(entry);
  const attention = {title:"Where this prediction check needs attention", intro:"These checks use past entries that were set aside and not learned from. They show where to be cautious and what to monitor next." +
    (entry?.model ? " Here “the event” means “" + readableColumn(entry.model.target) + "” recorded as “" + entry.model.positiveLabel + "”." : "")};
  renderIntelligence($("training-prediction-intelligence"), relevant ? r.predictionIntelligence : null, attention);
  renderIntelligence($("report-prediction-intelligence"), relevant ? r.predictionIntelligence : null, attention);
  $("findings-body").hidden = !relevant;
  $("model-comparison-card").hidden = !relevant || !entry?.metrics;
  $("report-file-highlights").hidden = relevant || !training;
  $("findings-placeholder").hidden = Boolean(training || relevant);
  $("score-open-sheet").hidden = Boolean(entry);
  $("score-results").hidden = !batchResult;
  $("download-scores").hidden = !batchResult;
  if (entry) {
    const source = entry.cohortSource?.data?.name;
    put("score-instructions", "Choose new rows to check for “" + readableColumn(entry.model.target) +
      "” recorded as “" + entry.model.positiveLabel + "”" + (source ? ", using what was learned from " + source : "") + ".");
    put("findings-source", source ? "Based on " + source : "Results from your saved method" + (r.batch ? " and " + r.batch.name : ""));
  }
  if (validationEntry !== (relevant ? entry : null) || validationBatch !== batchResult) {
    renderValidationPanels(relevant ? r : {active:null});
    validationEntry = relevant ? entry : null; validationBatch = batchResult;
  }
  $("report-goal-control").hidden = !r.recommendation;
  renderRecommendation($("report-recommendation"), r.recommendation);
  const attribution = $("insight-attribution");
  attribution.hidden = !insight;
  $("generated-explanation").hidden = !insight;
  put("generated-explanation", insight?.text || "");
  attribution.textContent = insight ? "Explanation from " + (insight.provider === "Signed-in ChatGPT" ?
    "your current ChatGPT conversation" : insight.provider + " · " + insight.model) : "";
  if (r.active) {
    const test = r.active.metrics?.test;
    table("report-summary", ["Model", "Inputs", "Test ROC AUC", "Scored records"], [[modelNames[r.active.algorithm], r.active.features.length, number(test?.auc), r.batch?.count ?? "—"]]);
    put("insights", insight?.text || describe(r));
    put("payload-preview", formatInsightPrompt(aggregate(r)));
  } else {
    put("report-summary", "Train or import a model to start a report."); put("insights", "A summary will appear here.");
    put("payload-preview", "Select a model to preview the aggregate metrics.");
  }
  reportAssistant.refresh();
  refreshShared();
  chat?.refresh();
  setControls();
}
function displayActive() {
  chatUseNewFile = false;
  guide.refreshModel(); invalidateScore();
  const entry = activeModel();
  cohortView.setModel(entry, setup);
  rocExplorer.setModel(entry);
  $("all-importance").hidden = !entry?.model.featureImportance?.length;
  if (entry) {
    const m = entry.model;
    $("threshold").value = m.threshold;
    put("model-summary", m.features.length + " inputs · Positive outcome: " + m.positiveLabel + " · Target: " + m.target);
    if (m.featureImportance.length) table("importance", ["Feature", "Relative importance"], m.featureImportance.map(f => [f.feature, percentage(f.importance)]));
    else put("importance", "");
  } else {
    put("model-summary", ""); put("importance", "");
  }
  renderReport();
}
function renderComparison() {
  renderRecommendation($("training-recommendation"), recommendation);
  $("comparison-details").hidden = !recommendation;
  if (recommendation) {
    const byAlgorithm = new Map(models.filter(entry => entry.metrics).map(entry => [entry.model.algorithm, entry]));
    const measures = [criterion, ...Object.keys(selectionCriteria).filter(key => key !== criterion)];
    const ranked = recommendation.ranking.map(({algorithm}) => byAlgorithm.get(algorithm));
    const metricValue = (test, key) => key === "auc" ? number(test[key]) : percentage(test[key]);
    table("leaderboard", ["Select model", metricLabels[criterion], "Test rows"], ranked.map(x => {
      const test = x.metrics.test;
      const button = document.createElement("button");
      button.className = "button subtle"; button.type = "button"; button.textContent = x.name;
      button.setAttribute("aria-pressed", String(x.id === active));
      button.addEventListener("click", () => { active = x.id; listModels(); });
      return [button, metricValue(test, criterion), test.count];
    }));
    table("comparison-metrics", ["Model", ...measures.map(key => metricLabels[key])], ranked.map(x =>
      [x.name, ...measures.map(key => metricValue(x.metrics.test, key))]));
  } else put("leaderboard", "Train a model to compare held-out performance.");
}
function listModels() {
  selectOptions("active-model", models.length ? models.map(x => [x.id, x.name]) : [["", "Train or import a model"]]);
  $("active-model").value = active || "";
  renderComparison();
  displayActive();
}
for (const id of ["target-column", "positive-label"]) $(id).addEventListener("change", () => queueMicrotask(() => {
  refreshFileFindings(); renderReport();
}));
$("findings-open-sheet").onclick = $("score-open-sheet").onclick = () => switchTab("train", true);
$("open-findings").onclick = () => switchTab("report", true);
$("findings-check-new").onclick = () => switchTab("score", true);
const goalPickers = ["training-comparison-goal", "report-comparison-goal"];
for (const id of goalPickers) {
  selectOptions(id, Object.entries(selectionCriteria));
  $(id).value = criterion;
  $(id).addEventListener("change", () => {
    criterion = $(id).value;
    for (const picker of goalPickers) $(picker).value = criterion;
    const candidates = trainedCandidates();
    recommendation = candidates.length ? recommendModel(candidates, criterion) : null;
    if (activeModel()?.metrics && insight?.provider === "Signed-in ChatGPT") invalidateInsight();
    renderComparison(); renderReport();
  });
}
function invalidateTraining() {
  trainingRevision++; cancel("train");
  put("train-status", "");
  setControls();
}
function selectFeatures(reset) {
  const target = $("target-column").value, date = $("date-column").value, id = guide.getIdColumn();
  const was = new Set(checked("#feature-list input"));
  if (reset) {
    const labels = detected.labels.map(value => [value, value]);
    if (!detected.suggestedPositive) labels.unshift(["", labels.length ? "Choose the answer to look for" : "Choose an event column first"]);
    selectOptions("positive-label", labels);
    $("positive-label").value = detected.suggestedPositive;
  }
  const derived = training.derived || [];
  const source = derived.find(item => item.name === target)?.source;
  const choices = detected.columns.filter(c => c.name !== target && c.name !== date && c.name !== id &&
    c.name !== source && !derived.some(item => item.name === c.name)).map(col => {
    const el = document.createElement("label"), input = document.createElement("input");
    input.type = "checkbox"; input.value = col.name;
    input.checked = reset ? col.selected : was.has(col.name);
    el.title = col.reason || col.role;
    el.append(input, document.createTextNode(" " + col.name)); return el;
  });
  $("feature-list").replaceChildren(...choices);
  guide.renderFeatureHints();
}
function renderProfile() {
  put("profile-summary", number(profile.rowCount) + " records · " + profile.columns.length + " columns");
  table("profile-table", ["Column", "Detected type", "Suggested role", "Distinct", "Missing"],
    detected.columns.map(c => [c.name, c.type, c.role, c.unique, c.missing]));
}
function renderCleaning() {
  const notes = cleaning.notes || [];
  $("clean-notes").hidden = !notes.length;
  put("clean-notes-label", notes.length === 1 ? "We tidied 1 column so it could be read" : "We tidied " + notes.length + " columns so they could be read");
  $("clean-notes-list").replaceChildren(...notes.map(note => element("li", note.text)));
  const unsure = notes.filter(note => note.ambiguous);
  $("clean-flip").hidden = !unsure.length || !cleaning.raw;
  $("clean-flip").textContent = "Read " + (unsure.length === 1 ? "“" + unsure[0].column + "”" : "these dates") + " as " +
    (cleaning.dayFirst === false ? "day/month" : "month/day") + " instead";
  if (unsure.length) $("clean-notes").open = true;
}
$("clean-flip").onclick = () => {
  if (!cleaning.raw) return;
  const dayFirst = cleaning.dayFirst === false;
  const again = cleanDataset(cleaning.raw, { dayFirst });
  acceptTraining(again.dataset, false, { cleaning: { notes: again.notes, raw: cleaning.raw, dayFirst } });
};
function acceptTraining(dataset, sample = false, options = {}) {
  cleaning = options.cleaning || { notes: [] };
  savedMethodRequested = false;
  chatFileRevision++; chatUseNewFile = true;
  for (const id of ["profile-card", "prediction-setup-card", "model-run-card"]) $(id).hidden = false;
  invalidateTraining(); training = dataset; profile = profileData(dataset.rows, dataset.columns);
  const initial = detectSchema(dataset, { profile });
  const exampleTarget = dataset.exampleContext ? dataset.columns.at(-1) : "";
  const target = options.target || (sample ? initial.target : exampleTarget || initial.suggestedTarget);
  detected = initial.target === target ? initial : detectSchema(dataset, { profile, target });
  put("dataset-name", dataset.name);
  $("sheet-picker-label").hidden = false;
  $("sheet-picker").open = false;
  $("main").dataset.started = "";
  updateHeading("train");
  const eligible = detected.columns.filter(col => col.unique === 2 && !col.missing);
  selectOptions("target-column", [["", "Choose a column"], ...eligible.map(col => [col.name, col.name])]);
  $("target-column").value = target;
  for (const id of ["setup-review", "manual-setup", "advanced-training", "setup-chatgpt-option", "setup-model-options"]) $(id).open = false;
  selectOptions("date-column", [["", "Mixed at random (default)"], ...dataset.columns.map(c => [c, "Time order · " + c + (c === detected.dateColumn ? " · suggested" : "")])]);
  const several = multiAnswerColumns(dataset, detected);
  const amounts = numberOutcomeColumns(dataset, detected);
  $("multi-outcome").hidden = !several.length && !amounts.length;
  $("multi-outcome").open = Boolean((several.length || amounts.length) && !eligible.length);
  $("answer-outcome").hidden = !several.length;
  $("number-outcome").hidden = !amounts.length;
  selectOptions("number-column", [["", "Choose a column"], ...amounts.map(name => [name, name])]);
  $("number-level").value = ""; put("number-status", "");
  selectOptions("multi-column", [["", "Choose a column"], ...several.map(name => [name, name])]);
  selectOptions("multi-label", [["", "Choose a column first"]]);
  put("multi-status", "");
  $("expert-training").open = false;
  guide.setDataset({ ...dataset, profile, target: $("target-column").value, sample, schema: detected });
  renderProfile(); selectFeatures(true); setControls();
  $("outcome-choice").open = Boolean(eligible.length && (!target || !detected.suggestedPositive));
  showQuickInsights($("quick-insights"), training, detected);
  renderCleaning();
  const trend = trendSeries(training, detected);
  $("trend-chart").hidden = !trend;
  $("trend-chart").replaceChildren(...(trend ? [lineChart(document, trend)] : []));
  refreshDataIntelligence();
  assistant.refreshDataset();
  put("file-feedback", ""); put("train-status", "");
  refreshFileFindings(); renderReport();
  const landing = options.target ? $("prediction-question") : $("profile-heading");
  if (landing === $("profile-heading")) landing.focus({preventScroll:true});
  landing.scrollIntoView({block:"start"});
}
$("multi-column").onchange = () => {
  const column = $("multi-column").value;
  selectOptions("multi-label", column ? [["", "Choose an answer"], ...answersIn(training, column).map(answer => [answer, answer])] : [["", "Choose a column first"]]);
};
function describeLevel() {
  const column = $("number-column").value, level = $("number-level").valueAsNumber;
  if (!training || !column || !Number.isFinite(level)) { put("number-status", ""); return; }
  const { above, total } = countAbove(training, column, level);
  put("number-status", number(above) + " of " + number(total) + " entries are above " + number(level) + ".");
}
$("number-column").onchange = () => {
  const column = $("number-column").value, level = column ? typicalLevel(training, column) : NaN;
  $("number-level").value = Number.isFinite(level) ? String(level) : "";
  describeLevel();
};
$("number-level").oninput = describeLevel;
$("number-apply").onclick = () => {
  const column = $("number-column").value, level = $("number-level").valueAsNumber;
  if (!training || !column || !Number.isFinite(level)) { put("number-status", "Choose a column and type the level to compare against."); return; }
  try {
    const { dataset, name } = deriveNumberEvent(training, column, level);
    acceptTraining(dataset, false, { cleaning: { ...cleaning, raw: null }, target: name });
  } catch (error) { put("number-status", error.message); }
};
$("multi-apply").onclick = () => {
  const column = $("multi-column").value, label = $("multi-label").value;
  if (!training || !column || !label) { put("multi-status", "Choose a column and the answer you want to look for."); return; }
  try {
    const { dataset, name } = deriveEvent(training, column, label);
    acceptTraining(dataset, false, { cleaning: { ...cleaning, raw: null }, target: name });
  } catch (error) { put("multi-status", error.message); }
};
function importedContext(raw) {
  if (!raw || typeof raw !== "object" || Array.isArray(raw)) return null;
  return Object.fromEntries(["unit", "idColumn", "definition", "horizon", "asOf"].map(k =>
    [k, typeof raw[k] === "string" ? raw[k].slice(0, 4000) : ""]));
}
async function readFile(kind, file) {
  if (!file) return;
  fileReads.get(kind)?.abort();
  const ticket = ++serial, request = new AbortController(); fileReads.set(kind, request);
  const status = kind === "training" ? "train-status" : "score-status";
  try {
    if (file.size > 32 * 1024 * 1024) throw new Error("Choose a workbook, CSV or model under 32 MiB for this browser edition.");
    if (kind === "model") {
      const model = validateModel(JSON.parse(await file.text()));
      if (request.signal.aborted) return;
      model.predictionContext = importedContext(model.predictionContext);
      active = "import-" + ticket;
      models.push({ id: active, model, name: modelNames[model.algorithm] + " · " + file.name });
      listModels(); put(status, "Model imported."); return;
    }
    const data = spreadsheetFormat(file.name) === "xlsx" ? await openWorkbook(file, chooseWorkbookSheet, request.signal) :
      { ...parseCSV(await file.text()), name: file.name };
    if (request.signal.aborted) return;
    if (!data.rows.length) throw new Error("The file needs at least one data row.");
    const tidy = cleanDataset(data);
    if (kind === "training") {
      acceptTraining(tidy.dataset, false, { cleaning: { notes: tidy.notes, dayFirst: true,
        raw: tidy.notes.some(note => note.ambiguous) ? data : null } });
    } else {
      const data = tidy.dataset;
      if (kind === "batch") { batch = data; put("score-name", data.name + " · " + number(data.rows.length) + " records"); }
      else reference = data;
      onnx.refreshColumns(); invalidateScore(); renderReport();
    }
  } catch (error) {
    if (!request.signal.aborted && error.name !== "AbortError") {
      const message = "Could not open " + file.name + ". " + error.message;
      put(status, message);
      if (kind === "training") put("file-feedback", message);
    }
  } finally { if (fileReads.get(kind) === request) fileReads.delete(kind); }
}
function onFile(id, kind, dropId) {
  $(id).addEventListener("change", () => { const f = $(id).files[0]; $(id).value = ""; readFile(kind, f); });
  if (!dropId) return;
  const zone = $(dropId);
  zone.addEventListener("dragover", event => {
    if (!event.dataTransfer.types.includes("Files")) return;
    event.preventDefault();
    zone.classList.add("drop-active");
  });
  zone.addEventListener("dragleave", event => {
    if (!zone.contains(event.relatedTarget)) zone.classList.remove("drop-active");
  });
  zone.addEventListener("drop", event => {
    event.preventDefault();
    zone.classList.remove("drop-active");
    readFile(kind, event.dataTransfer.files[0]);
  });
}
onFile("train-file", "training", "upload-workspace"); onFile("score-file", "batch", "score-drop");
onFile("import-model-file", "model"); onFile("baseline-file", "baseline");
$("load-sample").onclick = () => { fileReads.get("training")?.abort(); acceptTraining(churnSample(), true); };
mountExamples($("example-explorer"), { onTry(data) { fileReads.get("training")?.abort(); acceptTraining(data); } });
$("score-sample").onclick = () => {
  fileReads.get("batch")?.abort(); batch = churnSample(true); put("score-name", batch.name + " · " + batch.rows.length + " records");
  onnx.refreshColumns(); invalidateScore(); renderReport();
};
$("target-column").onchange = () => {
  invalidateTraining();
  const target = $("target-column").value;
  detected = detectSchema(training, { profile, target });
  guide.updateTarget(target, detected);
  renderProfile(); selectFeatures(true); setControls();
  assistant.refreshSelection();
};
$("date-column").onchange = () => { invalidateTraining(); selectFeatures(false); };
for (const id of ["feature-list", "positive-label", "seed"]) $(id).addEventListener("change", invalidateTraining);
$("positive-label").addEventListener("change", () => assistant.refreshSelection());
document.querySelectorAll('[name="algorithm"]').forEach(input => input.addEventListener("change", invalidateTraining));
$("train-button").onclick = async () => {
  if (!training || trainingBusy) return;
  const features = checked("#feature-list input"), algorithms = checked('input[name="algorithm"]');
  const seed = $("seed").valueAsNumber, dateColumn = $("date-column").value;
  if (!features.length || !algorithms.length || !Number.isSafeInteger(seed) || !$("seed").validity.valid) {
    $("advanced-training").open = true;
    put("train-status", !features.length ? "Choose at least one column you already know before the event happens, or open a sheet that includes one." :
      !algorithms.length ? "Choose at least one method in the expert settings to run the check." : "Enter a whole shuffle number from 0 to 2147483647 in the expert settings.");
    if (features.length) $("expert-training").open = true;
    return;
  }
  const revision = trainingRevision;
  let ticket;
  trainingBusy = true; setControls();
  try {
    const predictionContext = guide.validate();
    if (!detected.target || detected.labels.length !== 2 || !detected.labels.includes($("positive-label").value)) {
      throw new Error("Choose a column that records what happened, then choose which of its two answers to look for.");
    }
    if (dateColumn && dateColumn === $("target-column").value) throw new Error("Choose a separate date column for time-ordered evaluation.");
    ticket = await access.begin();
    if (!ticket || revision !== trainingRevision) return;
    const options = { features, target: $("target-column").value, positiveLabel: $("positive-label").value, seed, dateColumn, algorithms };
    stoppedByVisitor = false;
    const run = compute("train", { ...options, rows: training.rows }, stage => trainProgress(stage, algorithms));
    trainProgress("split", algorithms); setControls();
    const result = await run;
    if (revision !== trainingRevision) return;
    await acknowledge(ticket); ticket = null;
    if (revision !== trainingRevision) return;
    models = models.filter(x => !x.metrics);
    const cohortSource = { data: training, indices: result.splitIndices };
    const baseline = result.splitIndices.train.map(i => training.rows[i]);
    const derived = training.derived?.find(item => item.name === options.target) || null;
    const newModels = result.runs.map(r => ({ ...r, model: { ...r.model, predictionContext }, baseline, cohortSource, derived, name: modelNames[r.model.algorithm], id: "fit-" + (++serial) }));
    models.push(...newModels);
    recommendation = recommendModel(trainedCandidates(), criterion);
    const preferred = newModels.find(entry => entry.model.algorithm === recommendation.algorithm);
    active = (preferred || newModels[0]).id;
    setup = { name: training.name, rowCount: training.rows.length, ...options, predictionContext, cohorts: result.cohorts,
      description: dateColumn ? "Chronological cohorts ordered by " + dateColumn : "Seeded, stratified cohorts" };
    listModels(); put("train-status", ["Your findings are ready.", ...result.warnings].join(" "));
    switchTab("report", true);
    if ($("keep-result").checked) void keepResult();
  } catch (e) {
    if (e.name !== "AbortError") put("train-status", e.message);
    else if (stoppedByVisitor) put("train-status", "Stopped. This check was not counted.");
  }
  finally {
    trainProgress(null);
    if (ticket) await access.release(ticket).catch(e => put("train-status", e.message));
    trainingBusy = false; setControls();
  }
};
function trainProgress(stage, algorithms = []) {
  const bar = $("train-progress");
  bar.hidden = $("train-cancel").hidden = stage === null;
  if (stage === null) return;
  const index = algorithms.indexOf(stage);
  bar.value = stage === "split" ? 0.05 : stage === "python" ? 0.15 : 0.25 + 0.75 * index / algorithms.length;
  put("train-status", stage === "split" ? "Setting aside rows to check how the patterns hold up…" :
    stage === "python" ? "Getting ready on this device. The first check takes a little longer…" :
      "Trying method " + (index + 1) + " of " + algorithms.length + ": " + modelNames[stage] + "…");
}
$("train-cancel").onclick = () => { stoppedByVisitor = true; cancel("train"); };
$("active-model").onchange = e => { active = e.target.value; listModels(); };
$("threshold").oninput = () => {
  const value = $("threshold").valueAsNumber;
  if (batchResult && $("threshold").validity.valid && Number.isFinite(value)) applyCutoff(value);
  else { invalidateScore(); renderReport(); }
};
$("export-model").onclick = () => {
  if (!$("threshold").value || !$("threshold").validity.valid) { put("score-status", "Enter a threshold from 0 to 1."); return; }
  const model = { ...activeModel().model, threshold: Number($("threshold").value) };
  download(JSON.stringify(model), "application/json", "ml-on-the-go-" + model.algorithm + ".json");
};
$("score-button").onclick = async () => {
  const entry = activeModel(), threshold = $("threshold").valueAsNumber;
  if (!entry || !batch) return;
  if (!Number.isFinite(threshold) || threshold < 0 || threshold > 1) { put("score-status", "Enter a threshold from 0 to 1."); return; }
  invalidateScore();
  renderReport();
  const revision = scoreRevision;
  let ticket;
  try {
    externalScoring = true; setControls();
    if (!entry.metrics && !entry.scoringUnlocked) {
      ticket = await access.begin();
      if (!ticket || revision !== scoreRevision) return;
    }
    const ref = reference?.rows || entry.baseline;
    // Match spellings and number formats to what this method learned before scoring.
    const scored = entry.model.algorithm === "onnx" ? batch : alignToModel(withDerivedOutcome(batch, entry.derived), entry.model);
    const payload = { rows: scored.rows, model: entry.model, threshold, baseline: ref };
    put("score-status", "Checking new entries on this device…");
    if (entry.score) {
      externalScoring = true; setControls();
      payload.scores = await entry.score(scored.rows);
      if (revision !== scoreRevision) return;
      if (ref) {
        try { payload.baselineScores = await entry.score(ref); }
        catch (e) { payload.baselineError = e.message; }
        if (revision !== scoreRevision) return;
      }
    }
    const task = compute("score", payload, stage => { if (stage === "reasons") put("score-status", "Working out the main reasons for the highest estimates…"); });
    setControls();
    const result = await task;
    if (revision !== scoreRevision) return;
    if (ticket) {
      await acknowledge(ticket); ticket = null; entry.scoringUnlocked = true;
      if (revision !== scoreRevision) return;
    }
    const positiveCount = result.scores.reduce((n, p) => n + Number(p >= threshold), 0);
    const order = Array.from(result.scores.keys()).sort((a, b) => result.scores[b] - result.scores[a]);
    const reasonText = result.reasons ? result.reasons.map((found, i) => describeReasons(entry.model, scored.rows[i], found)) : null;
    batchResult = { ...result, data: scored, order, reasonText, positiveCount, referenceName: reference?.name || (entry.baseline ? "Training cohort" : null) };
    renderScoreResult();
    if (result.drift) {
      table("drift-results", ["Compared with " + batchResult.referenceName, "Index"], [["Score distribution · PSI", number(result.drift.psi)],
        ...result.drift.csi.map(c => [c.feature + " · CSI", number(c.value)])]);
    } else put("drift-results", result.driftError || "Choose a reference file to calculate drift for this imported model.");
    disable("download-scores", false); renderReport();
  } catch (e) { if (revision === scoreRevision && e.name !== "AbortError") put("score-status", e.message); }
  finally {
    if (ticket) await access.release(ticket).catch(e => put("score-status", e.message));
    if (revision === scoreRevision) externalScoring = false;
    setControls();
  }
};
$("download-scores").onclick = () => {
  const m = activeModel().model;
  const threshold = $("threshold").valueAsNumber;
  const reasons = batchResult.reasonText?.map((text, i) => batchResult.scores[i] >= threshold ? text : "") ?? null;
  download(scoresCSV(batchResult.data.rows, batchResult.data.columns, batchResult.scores, threshold, m.positiveLabel, m.negativeLabel, reasons), "text/csv;charset=utf-8", "predictions.csv");
};

// Everything below the cutoff slider is redrawn from the scores already on this device.
function renderScoreResult() {
  const entry = activeModel(), m = entry.model, threshold = $("threshold").valueAsNumber;
  const { scores, order, reasonText, positiveCount, metrics } = batchResult, total = scores.length;
  const shown = order.slice(0, 20);
  table("score-results", ["Row", "Estimated chance", "Likely answer", ...(reasonText ? ["Main reasons"] : [])], shown.map(i =>
    [i + 1, percentage(scores[i]), scores[i] >= threshold ? m.positiveLabel : m.negativeLabel,
      ...(reasonText ? [scores[i] >= threshold ? reasonText[i] || "—" : "—"] : [])]));
  const observed = metrics.confusion;
  put("score-status", positiveCount + " of " + total + " new rows were flagged for “" +
    readableColumn(m.target) + "” = “" + m.positiveLabel + "”. Showing the " + shown.length + " with the highest estimated chance." +
    (metrics.count && observed ? " Among " + metrics.count + " rows with known answers, the check caught " + observed.tp +
      ", missed " + observed.fn + " and raised " + observed.fp + " false alarms." : "") +
    (batchResult.unknownLabels ? " " + batchResult.unknownLabels + " rows had answers outside the two expected choices." : ""));
  $("review-list").hidden = false;
  $("review-size").max = String(total);
  $("review-size").value = String(positiveCount);
  $("review-size").setAttribute("aria-valuetext", positiveCount + " of " + total + " entries");
  put("review-summary", positiveCount ? "Reviewing " + positiveCount + " of " + total + " entries: those with an estimated chance of " +
    percentage(scores[order[positiveCount - 1]]) + " or higher." : "No entries are on your review list. Slide right to add the most likely ones first.");
  let counts = null, basis = "", past = false;
  if (metrics.count && observed && observed.tp + observed.fn) {
    counts = observed; basis = "Among the " + metrics.count + " new entries with known answers";
  } else {
    const curve = entry.metrics ? testCurve(entry) : null;
    if (curve?.positives) { counts = testCounts(curve, threshold); basis = "On " + (curve.positives + curve.negatives) + " past entries held back for testing"; past = true; }
  }
  const tradeoff = $("review-tradeoff");
  tradeoff.replaceChildren();
  if (counts) {
    tradeoff.append(element("p", basis + ", this cutoff caught " + counts.tp + " of " + (counts.tp + counts.fn) + " real events and raised " +
      counts.fp + (counts.fp === 1 ? " false alarm." : " false alarms."), "hint"),
      tradeoffChart(document, { caught: counts.tp, missed: counts.fn, falseAlarms: counts.fp, past }));
  }
  const flagged = order.filter(i => scores[i] >= threshold).slice(0, 20);
  const previous = $("entry-pick").value;
  selectOptions("entry-pick", flagged.length ? flagged.map(i => [String(i), "Row " + (i + 1) + " · " + percentage(scores[i])]) : [["", "No flagged entries"]]);
  if (flagged.some(i => String(i) === previous)) $("entry-pick").value = previous;
}
function applyCutoff(threshold) {
  const m = activeModel().model, { scores, data } = batchResult;
  $("threshold").value = String(threshold);
  scoreRevision++; invalidateInsight(); clearShared();
  const answers = new Set([m.positiveLabel, m.negativeLabel]), rows = [], known = [];
  data.rows.forEach((row, i) => { if (answers.has(String(row[m.target] ?? "").trim())) { rows.push(row); known.push(scores[i]); } });
  batchResult = { ...batchResult, positiveCount: scores.reduce((n, p) => n + Number(p >= threshold), 0),
    metrics: evaluateScores(rows, known, m.target, m.positiveLabel, threshold) };
  renderScoreResult(); renderReport();
}
$("review-size").oninput = () => {
  if (!batchResult) return;
  const size = $("review-size").valueAsNumber, { scores, order } = batchResult;
  applyCutoff(size > 0 ? scores[order[size - 1]] : Math.min(1, scores[order[0]] + 1e-9));
};

// Text staged by the visitor's ChatGPT conversation belongs to one exact result.
function clearShared() {
  teamSummary = ""; entryNotes = new Map();
}
function pastCounts(entry, threshold) {
  const curve = entry?.metrics ? testCurve(entry) : null;
  if (!curve?.positives) return null;
  const n = testCounts(curve, threshold);
  return { rows: curve.positives + curve.negatives, events: curve.positives, caught: n.tp, missed: n.fn, falseAlarms: n.fp };
}
const entryAssistant = mountShareTool({ ...entryTool,
  ids: { consent: "entry-site-consent", controls: "entry-site-controls", preview: "entry-site-preview", status: "entry-site-status" },
  getSnapshot() {
    const entry = activeModel(), index = Number($("entry-pick").value);
    if (!entry || !batchResult?.reasonText || $("entry-pick").value === "" || !Number.isInteger(index)) return null;
    const m = entry.model, row = batchResult.data.rows[index];
    return { identity: [active, scoreRevision, index].join("/"), prompt: formatEntryPrompt({
      outcome: { column: m.target, label: m.positiveLabel }, chance: batchResult.scores[index], cutoff: $("threshold").valueAsNumber,
      reasons: (batchResult.reasonText[index] || "").split("; ").filter(Boolean),
      inputs: m.features.map(column => ({ column, value: row[column] })) }) };
  },
  present(text) { entryNotes.set($("entry-pick").value, text); showShared(); return true; },
});
const teamAssistant = mountShareTool({ ...teamTool,
  ids: { consent: "team-site-consent", controls: "team-site-controls", preview: "team-site-preview", status: "team-site-status" },
  getSnapshot() {
    const entry = activeModel();
    if (!entry || !currentFindings(entry) || !entry.metrics && !batchResult) return null;
    const m = entry.model, threshold = batchResult ? $("threshold").valueAsNumber : m.threshold;
    return { identity: [active, scoreRevision, Boolean(batchResult)].join("/"), prompt: formatTeamPrompt({
      outcome: { column: m.target, label: m.positiveLabel }, cutoff: threshold, past: pastCounts(entry, threshold),
      batch: batchResult ? { rows: batchResult.scores.length, flagged: batchResult.positiveCount } : null,
      drivers: rankedDrivers(m.featureImportance).slice(0, 3).map(item => item.name) }) };
  },
  present(text) { teamSummary = text; showShared(); return true; },
});
function showShared() {
  $("team-summary").hidden = !teamSummary;
  put("team-summary-text", teamSummary);
  const note = entryNotes.get($("entry-pick").value) || "";
  $("entry-explanation").hidden = !note;
  put("entry-explanation", note);
}
function refreshShared() { entryAssistant.refresh(); teamAssistant.refresh(); showShared(); }
$("entry-pick").onchange = refreshShared;
$("team-copy").onclick = async () => {
  try { await navigator.clipboard.writeText(teamSummary); put("team-copy-status", "Copied."); }
  catch { put("team-copy-status", "Select the text above and copy it."); }
};

// An opt-in copy of the last result stays in this browser so it can be reopened later.
async function keepResult() {
  const fitted = models.filter(entry => entry.metrics), source = fitted[0]?.cohortSource;
  if (!source || !setup) { $("keep-result").checked = false; return; }
  try {
    const { name, columns, rows, derived, exampleContext } = source.data;
    await saveSession({ name, rows: rows.length, target: setup.target, positiveLabel: setup.positiveLabel, savedAt: Date.now() },
      { version: 1, dataset: { name, columns, rows, ...(derived ? { derived } : {}), ...(exampleContext ? { exampleContext } : {}) },
        notes: source.data === training ? cleaning.notes.map(note => ({ column: note.column, kind: note.kind, text: note.text })) : [],
        setup, criterion, activeAlgorithm: activeModel()?.model.algorithm, splitIndices: source.indices,
        runs: fitted.map(entry => ({ model: entry.model, metrics: entry.metrics, cohortScores: entry.cohortScores, derived: entry.derived || null })) });
    put("keep-status", "Kept on this device. Untick to delete the saved copy.");
    $("saved-result").hidden = true;
  } catch (error) { $("keep-result").checked = false; put("keep-status", error.message); }
}
$("keep-result").onchange = async () => {
  if ($("keep-result").checked) { await keepResult(); return; }
  try { await clearSession(); put("keep-status", "The saved copy was deleted from this device."); }
  catch (error) { put("keep-status", error.message); }
};
async function openSaved() {
  put("saved-status", "Opening your saved result…");
  try {
    const saved = await loadSession();
    if (saved?.version !== 1 || !Array.isArray(saved.dataset?.rows) || !Array.isArray(saved.runs) || !saved.runs.length) throw new Error("The saved copy could not be read. Open your spreadsheet again.");
    for (const run of saved.runs) validateModel(run.model);
    fileReads.get("training")?.abort();
    acceptTraining(saved.dataset, false, { cleaning: { notes: saved.notes || [] }, target: saved.setup.target });
    $("positive-label").value = saved.setup.positiveLabel;
    if ($("target-column").value !== saved.setup.target || $("positive-label").value !== saved.setup.positiveLabel) throw new Error("The saved copy no longer matches this version. Open your spreadsheet again.");
    $("date-column").value = saved.setup.dateColumn || "";
    selectFeatures(false);
    const chosen = new Set(saved.setup.features);
    for (const input of document.querySelectorAll("#feature-list input")) input.checked = chosen.has(input.value);
    $("seed").value = String(saved.setup.seed);
    guide.renderFeatureHints(); assistant.refreshSelection();
    invalidateTraining();
    setup = saved.setup; criterion = Object.hasOwn(selectionCriteria, saved.criterion) ? saved.criterion : "auc";
    for (const picker of goalPickers) $(picker).value = criterion;
    const cohortSource = { data: training, indices: saved.splitIndices };
    const baseline = saved.splitIndices.train.map(i => training.rows[i]);
    models = saved.runs.map(run => ({ ...run, baseline, cohortSource, name: modelNames[run.model.algorithm], id: "fit-" + (++serial) }));
    recommendation = recommendModel(trainedCandidates(), criterion);
    active = (models.find(entry => entry.model.algorithm === saved.activeAlgorithm) || models[0]).id;
    $("keep-result").checked = true;
    put("keep-status", "Kept on this device. Untick to delete the saved copy.");
    $("saved-result").hidden = true; put("saved-status", "");
    listModels(); switchTab("report", true);
  } catch (error) { put("saved-status", error.message); }
}
$("saved-open").onclick = openSaved;
$("saved-delete").onclick = async () => {
  try { await clearSession(); $("saved-result").hidden = true; }
  catch (error) { put("saved-status", error.message); }
};
savedSummary().then(summary => {
  if (!summary || training) return;
  put("saved-result-text", "You kept a result from “" + summary.name + "” (" + number(summary.rows) + " rows) on " +
    new Date(summary.savedAt).toLocaleDateString("en", { day: "numeric", month: "long", year: "numeric" }) + ". It is stored in this browser only.");
  $("saved-result").hidden = false;
}).catch(() => {});
window.addEventListener("beforeunload", event => {
  if (models.some(entry => entry.metrics) && !$("keep-result").checked) { event.preventDefault(); event.returnValue = ""; }
});

function updateHeading(name) {
  const intro = document.querySelector(".intro");
  const titles = {train: training ? "My spreadsheet" : "What can I learn from my spreadsheet?",
    report: "My findings", score: "Check new entries", chat: "Ask a question"};
  intro.querySelector("h1").textContent = titles[name];
  $("main").dataset.section = name;
}
function switchTab(name, focus = false) {
  document.querySelectorAll("[data-tab]").forEach(button => {
    const selected = button.dataset.tab === name;
    button.setAttribute("aria-selected", String(selected));
    button.tabIndex = selected ? 0 : -1; $("panel-" + button.dataset.tab).hidden = !selected;
    if (focus && selected) button.focus();
  });
  updateHeading(name);
  assistant.showTab(name);
  if (name === "chat") chat?.refresh();
}
const tabs = [...document.querySelectorAll("[data-tab]")];
tabs.forEach(button => {
  button.onclick = () => switchTab(button.dataset.tab);
  button.onkeydown = e => {
    const shown = tabs.filter(tab => !tab.hidden);
    const i = shown.indexOf(button);
    const offsets = { ArrowRight: (i + 1) % shown.length, ArrowLeft: (i + shown.length - 1) % shown.length, Home: 0, End: shown.length - 1 };
    if (Object.hasOwn(offsets, e.key)) { e.preventDefault(); switchTab(shown[offsets[e.key]].dataset.tab, true); }
  };
});
$("ask-about-file").onclick = () => { switchTab("chat"); $("chat-question").focus(); };
$("open-saved-method").onclick = () => {
  savedMethodRequested = true;
  setControls();
  switchTab("score", true);
  for (let parent = $("import-model-file").parentElement; parent; parent = parent.parentElement) {
    if (parent.tagName === "DETAILS") parent.open = true;
  }
  $("import-model-file").focus();
};
const modelHints = { openai: "OpenAI model ID", anthropic: "Claude model ID", gemini: "Gemini model ID", ollama: "Installed Ollama model", lmstudio: "Loaded LM Studio model" };
function selectProvider() {
  const p = $("insight-provider").value;
  invalidateInsight();
  const local = p === "ollama" || p === "lmstudio", key = ["openai", "anthropic", "gemini"].includes(p);
  $("local-settings").hidden = !local; $("key-settings").hidden = !key;
  $("model-settings").hidden = !local && !key; $("plan-settings").hidden = p !== "chatgpt";
  $("byok-key").value = ""; $("local-model").value = ""; $("local-model").placeholder = modelHints[p] || "";
  if (local) $("local-endpoint").value = p === "ollama" ? "http://127.0.0.1:11434" : "http://127.0.0.1:1234";
  if (p === "chatgpt") plan.refresh();
  assistant.refreshProvider();
  chat?.refreshProvider();
  renderReport();
}
$("insight-provider").onchange = selectProvider;
document.addEventListener("plan-state", () => { setControls(); assistant.refreshProvider(); chat?.refreshProvider(); });
$("generate-insights").onclick = async () => {
  const r = report(), provider = $("insight-provider").value;
  if (!r.active) return;
  if (provider === "summary") { invalidateInsight(); renderReport(); return; }
  const controller = new AbortController();
  insightRequest?.abort(); insightRequest = controller;
  put("insight-status", "Requesting an explanation…"); setControls();
  try {
    const summary = aggregate(r), model = (provider === "chatgpt" ? $("plan-model") : $("local-model")).value.trim();
    const text = provider === "chatgpt" ? await plan.infer(summary, controller.signal) :
      await requestInsight({ provider, model, key: $("byok-key").value, endpoint: $("local-endpoint").value, summary, signal: controller.signal });
    if (controller.signal.aborted) return;
    insight = { provider, model, text }; put("insight-status", "Explanation ready.");
  } catch (e) {
    if (!controller.signal.aborted) put("insight-status", e.message);
  } finally { if (insightRequest === controller) insightRequest = null; renderReport(); }
};
for (const id of ["local-model", "local-endpoint", "plan-model", "byok-key"]) {
  $(id).addEventListener("input", () => { invalidateInsight(); assistant.refreshProvider(); chat?.refreshProvider(); renderReport(); });
}
$("download-json").onclick = () => download(JSON.stringify(report(), null, 2), "application/json", "ml-run-report.json");
$("download-html").onclick = () => download(htmlReport(report()), "text/html;charset=utf-8", "ml-run-report.html");
$("print-report").onclick = () => {
  const win = window.open("", "_blank");
  if (!win) { put("global-status", "Allow the print window or download the HTML report and print it."); return; }
  win.opener = null; win.document.open(); win.document.write(htmlReport(report())); win.document.close();
  for (const details of win.document.querySelectorAll("details")) details.open = true;
  win.focus(); win.print();
};
const onnx = mountOnnx({
  getColumns: () => batch?.columns || [],
  onImported: handle => {
    active = "onnx-" + (++serial);
    models.push({ ...handle, id: active, name: "ONNX · " + handle.name });
    listModels(); put("score-status", "ONNX model ready.");
  }
});
const clearReference = document.createElement("button");
clearReference.type = "button"; clearReference.className = "button subtle"; clearReference.textContent = "Use training baseline";
clearReference.addEventListener("click", () => {
  fileReads.get("baseline")?.abort(); reference = null; invalidateScore(); renderReport();
});
$("baseline-file").closest("label").after(clearReference);
chat = mountWorkbenchChat({
  getContext() {
    const entry = activeModel(), selectedTarget = $("target-column").value, label = $("positive-label").value;
    const imported = entry && !entry.metrics && !chatUseNewFile;
    const sameRun = entry?.cohortSource?.data === training && setup?.target === selectedTarget && setup?.positiveLabel === label;
    const includeReport = Boolean(imported || sameRun);
    return {
      identity: JSON.stringify([chatFileRevision, selectedTarget, label, includeReport ? active : null,
        includeReport ? scoreRevision : null, includeReport && Boolean(batchResult), includeReport ? criterion : null]),
      data: imported ? batch : training, detected: imported ? null : detected,
      report: includeReport ? report() : null,
      dataIntelligence: imported ? null : displayDataIntelligence(),
    };
  },
  getProvider: () => ({ provider: $("insight-provider").value, model: $("local-model").value.trim(),
    key: $("byok-key").value, endpoint: $("local-endpoint").value }),
});
switchTab("train"); listModels(); selectProvider();
