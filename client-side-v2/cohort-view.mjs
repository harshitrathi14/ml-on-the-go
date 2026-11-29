import { scoresCSV } from "./data.mjs";

export function mountCohortView({ table, download }) {
  const el = id => document.getElementById(id);
  const panel = el("cohort-records"), split = el("cohort-split"), filter = el("cohort-filter");
  let current, experiment, selected = [];
  function render() {
    selected = [];
    el("cohort-preview").replaceChildren();
    if (!current?.cohortSource || !panel.open) {
      el("cohort-count").textContent = "";
      el("cohort-download").disabled = true;
      return;
    }
    const key = split.value, { data, indices } = current.cohortSource, model = current.model;
    const scores = current.cohortScores[key], preview = [];
    for (const [i, original] of indices[key].entries()) {
      const score = scores[i], predicted = score >= model.threshold;
      const actualLabel = String(data.rows[original][model.target]).trim();
      const actual = actualLabel === model.positiveLabel;
      if (filter.value === "missed" && (!actual || predicted)) continue;
      if (filter.value === "false" && (actual || !predicted)) continue;
      selected.push(i);
      if (preview.length < 10) {
        preview.push([original + 1, actualLabel, (100 * score).toFixed(1) + "%", predicted ? model.positiveLabel : model.negativeLabel,
          actual === predicted ? "Correct" : actual ? "Missed positive" : "False alarm"]);
      }
    }
    const span = experiment.cohorts[key];
    const dates = span.firstDate && span.lastDate ? " · " + span.firstDate + " to " + span.lastDate : "";
    el("cohort-count").textContent = selected.length + " of " + indices[key].length + " rows · " + data.name + dates +
      ". Preview shows up to 10. The download includes the original columns and this model’s predictions at threshold " + model.threshold + ".";
    table("cohort-preview", ["Original CSV data row", "Observed " + model.target, "Probability of " + model.positiveLabel, "Predicted label", "Result"], preview);
    el("cohort-download").disabled = selected.length === 0;
  }
  panel.addEventListener("toggle", render);
  split.addEventListener("change", render);
  filter.addEventListener("change", render);
  el("cohort-download").onclick = () => {
    if (!current?.cohortSource || !selected.length || !panel.open) return;
    const { data, indices } = current.cohortSource, key = split.value, model = current.model;
    const rows = selected.map(i => data.rows[indices[key][i]]);
    const scores = selected.map(i => current.cohortScores[key][i]);
    const splitName = ({ train: "train", test: "test", oot: experiment.dateColumn ? "out-of-time" : "random-holdout-1",
      etrc: experiment.dateColumn ? "later-holdout" : "random-holdout-2" })[key];
    download(scoresCSV(rows, data.columns, scores, model.threshold, model.positiveLabel, model.negativeLabel),
      "text/csv;charset=utf-8", splitName + "-" + model.algorithm + "-" + filter.value + ".csv");
  };
  return { setModel(entry, setup) {
    const changedData = current?.cohortSource !== entry?.cohortSource;
    current = entry;
    experiment = setup;
    panel.hidden = !entry?.cohortSource;
    if (panel.hidden || changedData) { panel.open = false; filter.value = "all"; }
    if (!panel.hidden && changedData) {
      const labels = { train: "Training", test: "Test", oot: setup.dateColumn ? "Out-of-time holdout" : "Random holdout 1",
        etrc: setup.dateColumn ? "Later holdout" : "Random holdout 2" };
      split.replaceChildren(...Object.entries(labels).map(([key, label]) => new Option(label + " · " + setup.cohorts[key].count + " rows", key)));
      split.value = "test";
    }
    render();
  } };
}
