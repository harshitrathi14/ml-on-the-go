// These cutoffs trigger a human review of the available evidence. They never authorize an operational decision.
const reviewDrop = 0.10, reviewShift = 0.25, tolerance = 1e-12;
const cohorts = [["test", "Test"], ["oot", "Holdout 1"], ["etrc", "Holdout 2"]];
const score = value => Number.isFinite(value) && value >= 0 && value <= 1;
const count = value => Number.isSafeInteger(value) && value >= 0;
const display = value => Number(value.toFixed(3)).toString();
const list = names => new Intl.ListFormat("en", {style:"long", type:"conjunction"}).format(names);

function classCounts(part) {
  const matrix = part?.confusion;
  if (!matrix || ![matrix.tp, matrix.fn, matrix.tn, matrix.fp].every(count)) return null;
  return {positives: matrix.tp + matrix.fn, negatives: matrix.tn + matrix.fp};
}

function nextValidation(target, chronological) {
  const name = String(target ?? "").replace(/([a-z])([A-Z])/g, "$1 $2").toLowerCase().replace(/[^a-z]+/g, " ");
  if (/\b(?:default|defaulted|delinquent|delinquency)\b/.test(name)) {
    return "Test the ranking on a later group of loans with known repayment outcomes. Have a reviewer examine a sample of misses and false alerts before considering a lending workflow change.";
  }
  if (/\b(?:purchase|purchases|purchased|bought|sale|sales|converted|conversion)\b/.test(name)) {
    return "Replay the ranking on a later sales cohort with observed outcomes. Count how many buyers fall inside the number of leads your team can contact.";
  }
  return chronological ? "Repeat the evaluation on the next fully labeled period before using this model in a pilot." :
    "Compare predictions with actual outcomes on a fresh, representative batch before using this model in a pilot.";
}

function errorTradeoff(matrix, threshold) {
  if (!matrix || !count(matrix.fp) || !count(matrix.fn)) return "";
  const {fp, fn} = matrix;
  const at = score(threshold) ? "At the evaluation cutoff of " + display(threshold) : "At the evaluation cutoff";
  const observed = at + ", the test had " + fn + " missed " + (fn === 1 ? "positive" : "positives") +
    " and " + fp + " false " + (fp === 1 ? "alert" : "alerts") + ". ";
  if (fp === 0 && fn === 0) return observed + "Check whether this result repeats on new labeled cases.";
  if (fp > fn) return observed + "If reviewing false alerts is the main cost, try a higher cutoff on a validation cohort and measure how many positives it misses.";
  if (fn > fp) return observed + "If missing positives is the main cost, try a lower cutoff on a validation cohort and measure the extra false alerts.";
  return observed + "Compare the cost of a missed positive with the cost of a false alert before choosing a cutoff on validation data.";
}

function probabilityCheck(train, test) {
  const base = classCounts(train), actual = classCounts(test);
  if (!base || !base.positives || !base.negatives || !actual || !actual.positives || !actual.negatives) return "";
  const p = base.positives / (base.positives + base.negatives), q = actual.positives / (actual.positives + actual.negatives);
  const brier = q * (1 - p) ** 2 + (1 - q) * p ** 2;
  const logLoss = -q * Math.log(p) - (1 - q) * Math.log1p(-p);
  let comparison = "";
  if (score(test.brier) && test.brier >= brier - tolerance) comparison = "Brier score was " + display(test.brier) + " versus " + display(brier);
  else if (Number.isFinite(test.logLoss) && test.logLoss >= logLoss - tolerance) comparison = "Log loss was " + display(test.logLoss) + " versus " + display(logLoss);
  return comparison ? comparison + " for assigning the training event rate to every test row. Lower is better. Group scores into bands and compare the predicted chance with the observed event rate." : "";
}

function observedResult(active, metrics, source, fallback) {
  const support = classCounts(metrics);
  if (!support || !metrics.count) return fallback;
  const outcome = active.target && active.positiveLabel != null ?
    "“" + active.target + "” equaled “" + active.positiveLabel + "”" : "the selected outcome occurred";
  return "On " + metrics.count + " " + source + ", " + outcome + " in " + support.positives + " records. The model caught " +
    metrics.confusion.tp + " of those " + support.positives + ", missed " + metrics.confusion.fn + ", and incorrectly flagged " +
    metrics.confusion.fp + " other records.";
}

export function validationGuidance(active, setup = null, batch = null) {
  if (!active) return { whatHappened: "", assessment: "Train or select a model to review its validation results.", actions: [] };
  const metrics = active.metrics, test = metrics?.test;
  if (!metrics && count(batch?.metrics?.count) && batch.metrics.count > 0) {
    const evaluated = batch.metrics;
    const assessment = score(evaluated.auc) ? "ROC AUC was " + display(evaluated.auc) + " on the labeled scoring batch." :
      "ROC AUC is unavailable on this labeled batch.";
    const errors = errorTradeoff(evaluated.confusion, active.threshold);
    return { assessment, whatHappened: observedResult(active, evaluated, "labeled scoring rows", assessment),
      actions: [errors, nextValidation(active.target, false)].filter(Boolean) };
  }
  if (!metrics) return { whatHappened: "", assessment: "This model has no training or holdout metrics in this session.",
    actions: ["Score a separate labeled CSV to check its predictions against observed outcomes."] };
  if (!test || !count(test.count) || !test.count) return { whatHappened: "", assessment: "There are no labeled test cases to assess this model.",
    actions: ["Set aside unused records with both outcomes, then rerun the comparison on the same held-out rows."] };
  const support = classCounts(test);
  const sample = support ? test.count + " test cases (" + support.positives + " positives and " + support.negatives + " negatives)" : test.count + " test cases";
  if (support && (!support.positives || !support.negatives)) return {
    whatHappened: observedResult(active, test, "rows held back for testing", ""),
    assessment: "The " + sample + " contain only one outcome. Ranking performance cannot be estimated from this test.",
    actions: ["Collect fully labeled test cases with both outcomes. For a time split, widen the test period while keeping later records out of training."] };
  const assessment = !score(test.auc) ? "ROC AUC is unavailable for the " + sample + "." :
    "ROC AUC was " + display(test.auc) + " across " + sample + ". " + (test.auc <= .5 ?
      "The test ranking performed at or below the chance baseline of 0.5." :
      "On this test, positive cases tended to receive higher scores than negative cases.");
  const actions = [];
  const sparse = cohorts.filter(([key]) => {
    const part = metrics[key], classes = classCounts(part);
    return !part || !count(part.count) || part.count < 30 || (classes && Math.min(classes.positives, classes.negatives) < 5);
  }).map(([,name]) => name);
  if (sparse.length) actions.push(list(sparse) + " " + (sparse.length === 1 ? "has" : "have") +
    " limited evidence. This review flags missing cohorts, fewer than 30 rows, or fewer than 5 examples of either class. Collect more labeled cases before relying on small score differences.");
  if (!score(test.auc) || test.auc <= .5) actions.push("Check the selected positive label, confirm the inputs were known when the prediction would be made, and compare again on unused labeled cases.");
  if (score(test.auc) && score(metrics.train?.auc) && metrics.train.auc - test.auc >= reviewDrop - tolerance) {
    actions.push("Training AUC was " + display(metrics.train.auc) + " and test AUC was " + display(test.auc) +
      ". A gap of 0.10 or more triggers review here. Check for inputs that reveal the outcome and compare a simpler model on the same rows.");
  }
  const drops = cohorts.slice(1).filter(([key]) => score(test.auc) && score(metrics[key]?.auc) && test.auc - metrics[key].auc >= reviewDrop - tolerance)
    .map(([key, name]) => name + " (" + display(metrics[key].auc) + ")");
  if (drops.length) actions.push("AUC fell at least 0.10 from test to " + list(drops) + ". Review the " +
    (setup?.dateColumn ? "dates, case mix and labeling rules in those periods." : "case mix and labeling rules in those held-out rows."));
  const shifts = [];
  for (const [key, name] of cohorts) {
    const part = metrics[key];
    const outlying = [["score PSI", part?.psi], ["highest input CSI", part?.maxCsi]]
      .filter(([,value]) => Number.isFinite(value) && value >= reviewShift)
      .map(([measure, value]) => measure + " " + display(value));
    if (outlying.length) shifts.push(name + " (" + list(outlying) + ")");
  }
  if (shifts.length) actions.push("Distribution changes reached the 0.25 review threshold in " + list(shifts) +
    ". Compare input and score distributions with the training reference and check for data collection changes.");
  const calibration = probabilityCheck(metrics.train, test);
  if (calibration) actions.push(calibration);
  const errors = errorTradeoff(test.confusion, active.trainingThreshold);
  if (errors) actions.push(errors);
  actions.push(nextValidation(active.target, Boolean(setup?.dateColumn)));
  return {assessment, whatHappened: observedResult(active, test, "rows held back for testing", assessment), actions};
}

export function readableColumn(name) {
  return String(name ?? "").replace(/([a-z])([A-Z])/g,"$1 $2").replace(/[_-]+/g," ")
    .replace(/\b(\d+)d\b/gi,"$1 days").trim();
}

const pct = value => (100 * value).toLocaleString("en-US",{maximumFractionDigits:1}) + "%";
const nfmt = value => Number(value.toFixed(3)).toLocaleString("en-US",{maximumFractionDigits:3});
const absent = "There is not enough information in these rows to calculate this number.";

// Says in everyday words how the result was produced. This is what separates a check that
// learned from the visitor's own records from an answer that was only written.
function workedOut(active, methods) {
  const learned = active.metrics?.train?.count, checked = active.metrics?.test?.count;
  if (!(learned > 0) || !(checked > 0)) return "";
  const whole = value => value.toLocaleString("en-US");
  return "How this was worked out: the check studied " + whole(learned) + " of your past entries and learned what usually came before the event. It then made a prediction for " +
    whole(checked) + " other past entries it had not seen, and those predictions were compared with what really happened." +
    (methods > 1 ? " " + (methods === 2 ? "Two" : methods === 3 ? "Three" : whole(methods)) + " ways of learning were tried on the same entries." : "") +
    " Nothing here is a guess written by a chatbot: opening the same file with the same choices gives the same numbers.";
}

export function plainValidation(active, setup, batch, methods = 0) {
  if (!active) return null;
  const fitted = Boolean(active.metrics);
  const part = fitted ? active.metrics?.test : batch?.metrics;
  const source = fitted ? "rows kept aside for checking" : "new rows with known answers";
  const target = readableColumn(active.target);
  const event = "“" + active.positiveLabel + "” recorded for “" + target + "”";
  const support = classCounts(part);
  if (!support || !part.count) return {event, headline:"How reliable was this check?", intro:"This check looks for " + event + ".",
    counts:[],versusGuessing:"",workedOut:"",usefulness:"There are no checked rows with known answers to show how often it gets this outcome right.",
    next:"Add a separate file with known answers, then check its predictions against what actually happened.", translations:[]};
  const m=part.confusion;
  const counts=[{label:"Caught",value:m.tp,detail:"flagged and really happened"},
    {label:"Missed",value:m.fn,detail:"happened without a flag"},
    {label:"False alarms",value:m.fp,detail:"flagged but did not happen"}];
  const flagged = m.tp + m.fp, byChance = flagged * support.positives / part.count;
  let versusGuessing = "";
  if (flagged && support.positives && support.negatives) {
    const chance = byChance < 10 ? Number(byChance.toFixed(1)).toLocaleString("en-US") : Math.round(byChance).toLocaleString("en-US");
    versusGuessing = "Is it better than guessing? The check flagged " + flagged.toLocaleString("en-US") + " of these " + part.count.toLocaleString("en-US") +
      " entries and " + m.tp.toLocaleString("en-US") + (m.tp === 1 ? " was a real event." : " were real events.") + " Picking " + flagged.toLocaleString("en-US") +
      " at random would be expected to find about " + chance + "." +
      (m.tp >= byChance + 2 && m.tp >= 1.25 * byChance ? "" : m.tp > byChance ? " That is only a little better than picking at random, so treat the flags as a rough guide." :
        " That is no better than picking at random, so do not rely on these flags yet.");
  }
  let usefulness;
  if (!score(part.auc)) usefulness="To test how well the results are ordered, the checked rows need examples where the outcome happened and where it did not.";
  else {
    const wins=pct(part.auc);
    usefulness="Pair a row where the outcome happened with one where it did not. The check ranked the event higher about " +
      wins + " of the time, counting ties as half a win.";
    if (part.auc <= .5) usefulness += " This ordering performed at or below chance on these rows.";
  }
  if (part.count < 30 || Math.min(support.positives,support.negatives)<5)
    usefulness += " There were few checked examples of at least one outcome, so repeat the check on more rows before relying on it.";
  else if (fitted && [active.metrics.oot,active.metrics.etrc].some(cohort=>score(cohort?.auc) && score(part.auc) && part.auc-cohort.auc>=.1))
    usefulness += " The ordering was weaker in another group of rows. Check that it works as well for the people or period you plan to use it for.";
  let next;
  if (Math.min(support.positives,support.negatives)===0 || part.count < 12) next = "Collect more rows with both answers, then check again before acting on individual flags.";
  else if (score(part.auc) && part.auc<=.5) next="Review the outcome you chose and check that each input was available before it happened. Try a fresh set of rows with known answers.";
  else if (m.fn || m.fp) {
    const first = m.fn>=m.fp ? "missed cases" : "false alarms";
    next=fitted ? "Review the " + first + " first, then check whether the same pattern appears on newer rows with known answers." :
      "Open the predictions and compare them with the known answers. Review the " + first + " first before acting on the next file.";
  } else next="Try the same check on newer rows with known answers and see whether it still catches the outcome.";
  const methodUnit = value=>score(value) ? nfmt(value) : "—";
  const hasIndex = x=>Number.isFinite(x) && x>=0;
  const cutoff=fitted ? active.trainingThreshold : active.threshold;
  const translations=[
    ["ROC AUC",methodUnit(part.auc),score(part.auc) ? "The event ranked above a non-event in about " + pct(part.auc) + " of pairs, giving half credit for ties." : absent],
    ["ROC curve","—","The curve shows how many real events you would catch and how many other rows you would flag at different cutoffs. A broader list generally catches more events and creates more false alarms."],
    ["Recall",score(part.recall)?pct(part.recall):"—",score(part.recall) ? m.tp+" of the "+support.positives+" actual events were caught." : absent],
    ["Precision",score(part.precision)?pct(part.precision):"—",score(part.precision) ? m.tp+" of the "+(m.tp+m.fp)+" flagged rows were real events." : absent],
    ["Accuracy",score(part.accuracy)?pct(part.accuracy):"—",score(part.accuracy) ? (m.tp+m.tn)+" of the "+part.count+" rows were classified correctly." : absent],
    ["F1",methodUnit(part.f1),score(part.f1) ? "Combines how many real events were caught with how often a flag was correct. Both need to be high for F1 to be high." : absent],
    ["KS",methodUnit(part.ks),score(part.ks) ? "At the point with the largest separation, the share of events on one side differed from the share of non-events by "+nfmt(100 * part.ks)+" percentage points." : absent],
    ["Gini",Number.isFinite(part.gini)?nfmt(part.gini):"—",Number.isFinite(part.gini) ? "Rescales the ranking score. Zero is chance, one is perfect ordering, and a negative value means the order was reversed more often than it was correct." : absent],
    ["Brier score",methodUnit(part.brier),score(part.brier) ? "Average squared gap between the predicted chance and what happened. A smaller gap is better." : absent],
    ["Log loss",hasIndex(part.logLoss)?nfmt(part.logLoss):"—",hasIndex(part.logLoss) ? "A penalty for confident wrong predictions. Smaller is better, and confidently predicting the wrong outcome costs more." : absent],
    ["Score PSI",hasIndex(part.psi)?nfmt(part.psi):"—",hasIndex(part.psi) ? "Compares the spread of these scores with the original training scores. Larger values mean the distribution changed more." : absent],
    ["Maximum input CSI",hasIndex(part.maxCsi)?nfmt(part.maxCsi):"—",hasIndex(part.maxCsi) ? "The largest shift in the distribution of any input column compared with training. The column-level results show which one changed." : absent],
    ["Flagging cutoff",methodUnit(cutoff),score(cutoff) ? "Rows were flagged when their predicted chance reached "+pct(cutoff)+"." : absent],
  ];
  const headline = "How reliable was it? Caught " + m.tp + " of " + support.positives + ", missed " + m.fn +
    " and raised " + m.fp + (m.fp === 1 ? " false alarm." : " false alarms.");
  return {event, headline, intro:"On "+part.count.toLocaleString("en-US")+" "+source+", "+support.positives.toLocaleString("en-US")+" had "+event+".",
    counts,usefulness,next,translations,versusGuessing,workedOut:fitted ? workedOut(active, methods) : ""};
}
