export const modelNames = Object.freeze({
  logistic: "Logistic regression", forest: "Random forest", boosting: "Gradient boosting", onnx: "Imported ONNX model",
});
export const selectionCriteria = Object.freeze({
  auc: "Find the most likely cases first",
  recall: "Catch as many actual events as possible",
  precision: "Have fewer false alarms among flagged cases",
  f1: "Balance missed events and false alarms",
});
export const metricLabels = Object.freeze({
  auc: "Test ROC AUC", recall: "Test recall", precision: "Test precision", f1: "Test F1",
});
const meaning = {
  auc: "ROC AUC measures how well scores rank actual positives above actual negatives.",
  recall: "Recall measures the share of actual positives the model flags.",
  precision: "Precision measures the share of positive flags that are correct.",
  f1: "F1 rewards models that both catch actual positives and issue reliable positive flags.",
};
const tolerance = 1e-12;
const closeMargin = 0.01;
const unitScore = value => Number.isFinite(value) && value >= 0 && value <= 1 ? value : null;
const count = value => Number.isSafeInteger(value) && value >= 0 ? value : null;
const modelNameList = list => new Intl.ListFormat("en", {type: "conjunction", style: "long"}).format(list.map(id => modelNames[id]));

function support(cohort) {
  const matrix = cohort?.confusion;
  const tp = count(matrix?.tp), fn = count(matrix?.fn), fp = count(matrix?.fp), tn = count(matrix?.tn);
  return { rows: count(cohort?.count), tp, fp, fn,
    positives: tp !== null && fn !== null ? tp + fn : null,
    negatives: fp !== null && tn !== null ? fp + tn : null };
}

function groupIssue(supports) {
  if (supports.some(s => s.rows === 0)) return "There are no scored rows in at least one test result.";
  if (supports.some(s => s.positives === 0 || s.negatives === 0)) return "The held-out comparison needs examples of both outcomes.";
  for (const key of ["rows", "positives", "negatives"]) {
    if (new Set(supports.map(s => s[key]).filter(v => v !== null)).size > 1) {
      return "The models were evaluated on different numbers of labeled cases. Compare them on the same held-out rows.";
    }
  }
  return "";
}

function scoreText(value, criterion, gap = 1) {
  const factor = criterion === "auc" ? 1 : 100;
  const defaultDigits = criterion === "auc" ? 3 : 1;
  const digits = Math.min(12, Math.max(defaultDigits, gap > tolerance ? Math.ceil(-Math.log10(gap * factor)) : 0));
  return (value * factor).toFixed(digits) + (criterion === "auc" ? "" : "%");
}

function cutoffText(candidates) {
  const thresholds = new Set(candidates.map(c => c.threshold));
  if (thresholds.size === 1 && !thresholds.has(null)) return " The evaluation cutoff was " + [...thresholds][0] + ".";
  return " These scores use the decision cutoffs from evaluation.";
}

function testSupport(top) {
  if (top.testRows === null) return "";
  const size = top.testRows.toLocaleString("en-US") + " held-out " + (top.testRows === 1 ? "row" : "rows");
  return top.positives === null || top.negatives === null ? " The test used " + size + "." :
    " The test used " + size + ", including " + top.positives.toLocaleString("en-US") + " positives and " +
      top.negatives.toLocaleString("en-US") + " negatives.";
}

function operatingResult(criterion, support) {
  const { tp, fp, fn, positives } = support;
  if (criterion === "recall" && tp !== null && positives !== null) return " It caught " + tp + " of " + positives + " actual positives.";
  if (criterion === "precision" && tp !== null && fp !== null) return " Of its " + (tp + fp) + " positive flags, " + tp + " were correct.";
  if (criterion === "f1" && tp !== null && fp !== null && fn !== null) {
    return " It caught " + tp + " positives, missed " + fn + " and issued " + fp + " false alerts.";
  }
  return "";
}

function checkHoldouts(eligible, original, criterion) {
  const top = eligible[0], notes = [];
  let tested = 0, repeated = 0;
  for (const [key, split, label] of [["holdout1", "oot", "Holdout 1"], ["holdout2", "etrc", "Holdout 2"]]) {
    if (eligible.some(c => c[key] === null) || groupIssue(eligible.map(c => support(original.get(c.algorithm).metrics[split])))) continue;
    tested++;
    const best = Math.max(...eligible.map(c => c[key]));
    if (best - top[key] <= tolerance) { repeated++; continue; }
    const other = eligible.filter(c => best - c[key] <= tolerance).map(c => c.algorithm);
    notes.push(label + " favored " + modelNameList(other) + " (" + scoreText(best, criterion, best - top[key]) +
      " versus " + scoreText(top[key], criterion, best - top[key]) + ").");
  }
  if (!tested) return "The additional holdouts have too little comparable evidence to check this lead.";
  if (!notes.length) return modelNames[top.algorithm] + " also ranked first or tied for first on " +
    (tested === 2 ? "both additional holdouts." : "the one additional holdout with comparable scores.");
  if (repeated) notes.push("The test leader held or shared first place on the other holdout.");
  return notes.join(" ");
}

export function recommendModel(candidates = [], criterion = "auc") {
  if (!Object.hasOwn(selectionCriteria, criterion)) criterion = "auc";
  const original = new Map();
  for (const candidate of candidates) {
    if (candidate?.metrics && Object.hasOwn(modelNames, candidate.algorithm) && candidate.algorithm !== "onnx" && !original.has(candidate.algorithm)) {
      original.set(candidate.algorithm, candidate);
    }
  }
  const results = Array.from(original.values(), c => {
    const s = support(c.metrics.test);
    return { algorithm: c.algorithm, score: unitScore(c.metrics.test?.[criterion]), testRows: s.rows,
      positives: s.positives, negatives: s.negatives, threshold: unitScore(c.threshold),
      holdout1: unitScore(c.metrics.oot?.[criterion]), holdout2: unitScore(c.metrics.etrc?.[criterion]) };
  });
  results.sort((a, b) => (b.score ?? -1) - (a.score ?? -1) || a.algorithm.localeCompare(b.algorithm, "en"));
  const ranking = results.map(({algorithm, score}) => ({algorithm, score}));
  const scored = results.filter(c => c.score !== null);
  function answer(status, title, explanation, caveat = "", leaders = []) {
    const algorithm = leaders.length === 1 ? leaders[0] : null;
    const evidence = { criterion, status, leader: algorithm, leaders, candidates: results };
    return { status, algorithm, criterion, title, explanation, caveat, ranking, evidence };
  }
  if (!results.length) return answer("empty", "Compare trained models", "Train two or more models together to see which performs best for your goal.");
  const metric = metricLabels[criterion];
  if (results.length === 1) {
    const only = results[0];
    const value = only.score === null ? metric + " was unavailable." : metric + " was " + scoreText(only.score, criterion) + ".";
    return answer("single", "Only " + modelNames[only.algorithm] + " was evaluated", value + testSupport(only),
      "Train another model on the same split to compare performance.");
  }
  const issue = groupIssue(results.map(c => support(original.get(c.algorithm).metrics.test)));
  if (issue || scored.length < 2) return answer("insufficient", "More test evidence is needed",
    issue || "Fewer than two models have a usable " + metric.toLowerCase() + " score.",
    "Compare models on held-out rows with both outcomes and a defined score for your goal.");
  const top = scored[0], next = scored[1], gap = top.score - next.score;
  const leaders = scored.filter(c => top.score - c.score <= tolerance).map(c => c.algorithm);
  const extra = (criterion === "auc" ? "" : cutoffText(scored)) + testSupport(top);
  const missing = results.length === scored.length ? "" : " The comparison covers the " + scored.length + " models with a defined test score.";
  const weak = criterion === "auc" && top.score <= .5 ? " The highest test AUC was at or below the chance-ranking baseline of 0.5." : "";
  if (leaders.length > 1) {
    return answer("tie", "Joint leaders on this test", modelNameList(leaders) + " tied at " + scoreText(top.score, criterion) +
      " on " + metric + ". " + meaning[criterion] + extra,
      "This test gives no clear preference between the tied models for the selected goal." + weak + missing, leaders);
  }
  const close = gap <= closeMargin + tolerance;
  const title = close ? "Narrow test lead for " + modelNames[top.algorithm] : modelNames[top.algorithm] + " leads for this goal";
  const explanation = modelNames[top.algorithm] + " scored " + scoreText(top.score, criterion, gap) + " on " + metric + ". " +
    modelNames[next.algorithm] + " was next at " + scoreText(next.score, criterion, gap) + ". " + meaning[criterion] +
    operatingResult(criterion, support(original.get(top.algorithm).metrics.test)) + extra;
  const margin = close ? "The gap was " + scoreText(gap, "auc", gap) + " on the 0–1 scale. Small score differences can change on new data. " : "";
  return answer(close ? "close" : "winner", title, explanation,
    margin + checkHoldouts(scored, original, criterion) + weak + missing, leaders);
}
