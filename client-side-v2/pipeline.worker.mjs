import { validateModel } from "./model.mjs";
import { pythonTrainer, pythonPredictor } from "./python-engine.mjs";
import { splitData, evaluateScores, driftReport, scoreStability, featureStability } from "./data.mjs";

self.onmessage = async ({ data }) => {
  let engine;
  try {
    if (data.action === "train") {
      const { rows, algorithms, features, target, positiveLabel, seed, dateColumn } = data;
      const splits = splitData(rows, target, positiveLabel, seed, dateColumn);
      self.postMessage({ progress: "python" });
      engine = await pythonTrainer(splits, features, target);
      const sourceIndex = new Map(rows.map((row, i) => [row, i]));
      const splitIndices = {}, cohorts = {}, maxCsi = {};
      for (const [name, items] of Object.entries(splits)) {
        splitIndices[name] = items.map(row => sourceIndex.get(row));
        cohorts[name] = { count: items.length, firstDate: dateColumn ? items[0]?.[dateColumn] ?? null : null,
          lastDate: dateColumn ? items.at(-1)?.[dateColumn] ?? null : null, csi: [] };
        maxCsi[name] = null;
        if (items.length >= 2 && splits.train.length >= 2) {
          cohorts[name].csi = name === "train" ? features.map(feature => ({feature, value: 0})) :
            featureStability(splits.train, items, features);
          const values = cohorts[name].csi.map(item => item.value).filter(Number.isFinite);
          if (values.length) maxCsi[name] = Math.max(...values);
        }
      }
      const runs = [], warnings = [];
      for (const algorithm of algorithms) {
        self.postMessage({ progress: algorithm });
        try {
          const { model, cohortScores } = engine.fit(algorithm, positiveLabel, seed);
          validateModel(model);
          const metrics = {}, trainScores = cohortScores.train;
          for (const [cohort, items] of Object.entries(splits)) {
            const scores = cohortScores[cohort];
            const psi = items.length < 2 || trainScores.length < 2 ? null :
              cohort === "train" ? 0 : scoreStability(trainScores, scores);
            metrics[cohort] = { ...evaluateScores(items, scores, target, positiveLabel, model.threshold), psi, maxCsi: maxCsi[cohort] };
          }
          runs.push({ model, metrics, cohortScores });
        } catch (error) {
          warnings.push(algorithm + " — " + error.message);
        }
      }
      if (!runs.length) throw new Error(warnings.join(" "));
      runs.sort((a, b) => (b.metrics.test.auc ?? -1) - (a.metrics.test.auc ?? -1));
      self.postMessage({ result: { runs, warnings, baseline: splits.train, splitIndices, cohorts } });
    } else if (data.action === "score") {
      const { model, rows, baseline, threshold } = data;
      if (model.algorithm !== "onnx") {
        validateModel(model);
        engine = await pythonPredictor(model);
      }
      const scores = data.scores ?? engine.score(rows);
      const validLabels = new Set([model.positiveLabel, model.negativeLabel]);
      const labeled = [], labeledScores = [];
      let unknownLabels = 0;
      rows.forEach((row, i) => {
        const label = String(row[model.target] ?? "").trim();
        if (validLabels.has(label)) { labeled.push(row); labeledScores.push(scores[i]); }
        else if (label) unknownLabels++;
      });
      let drift = null, driftError = data.baselineError || "";
      if (baseline?.length && !driftError) {
        try {
          drift = driftReport(baseline, rows, model.features, data.baselineScores ?? engine.score(baseline), scores);
        } catch (error) { driftError = error.message; }
      }
      const metrics = evaluateScores(labeled, labeledScores, model.target, model.positiveLabel, threshold);
      // Reasons cover the highest estimates first, within a budget that keeps a phone responsive.
      let reasons = null;
      if (engine) {
        try {
          self.postMessage({ progress: "reasons" });
          const limit = Math.min(1000, Math.floor(30000 / model.features.length));
          const order = Array.from(scores.keys()).sort((a, b) => scores[b] - scores[a]).slice(0, limit);
          const found = engine.explain(order.map(i => rows[i]));
          reasons = Array(rows.length).fill(null);
          order.forEach((index, k) => { reasons[index] = found[k]; });
        } catch { reasons = null; }
      }
      self.postMessage({ result: { scores, drift, metrics, unknownLabels, driftError, reasons } });
    } else throw new Error("Unknown pipeline action.");
  } catch (error) { self.postMessage({ error: error.message }); }
  finally { engine?.close(); }
};
