// Runtime files come from the application. Records enter Python through in-memory conversion only.
let ready;
async function start() {
  let runtime, source;
  if (typeof process !== "undefined" && process.versions?.node) {
    const { loadPyodide } = await import("pyodide");
    const { readFile } = await import("node:fs/promises");
    [runtime, source] = await Promise.all([loadPyodide(), readFile(new URL("./browser_pipeline.py", import.meta.url), "utf8")]);
  } else {
    const directory = new URL("./vendor/python/", import.meta.url).href;
    const { loadPyodide } = await import("./vendor/python/pyodide.mjs");
    const code = fetch(new URL("./browser_pipeline.py", import.meta.url), { credentials: "same-origin", redirect: "error" })
      .then(response => { if (!response.ok) throw new Error("The Python model code could not load."); return response.text(); });
    [runtime, source] = await Promise.all([loadPyodide({ indexURL: directory, packageBaseUrl: directory }), code]);
  }
  runtime.runPython(source);
  runtime.runPython(`import json
def _workbench_train(splits, features, target, positive_label, algorithm, seed):
    model = fit_model(splits["train"], features, target, positive_label, algorithm, seed)
    scores = {key: score_model(model, rows) for key, rows in splits.items()}
    return {"model": model, "cohortScores": scores}
`);
  const loads = runtime.globals.get("json").loads;
  return { runtime, toPython: value => loads(JSON.stringify(value)) };
}
function engine() {
  ready ??= start().catch(() => {
    ready = undefined;
    throw new Error("Python could not start on this device. Reload the page with WebAssembly enabled and try again.");
  });
  return ready;
}
function unwrap(proxy) {
  try { return proxy.toJs({ dict_converter: Object.fromEntries, create_pyproxies: false }); }
  finally { proxy.destroy(); }
}
function project(rows, names) {
  return rows.map(row => Object.fromEntries(names.map(name => [name, Object.hasOwn(row,name) ? row[name] : ""])));
}
export async function pythonTrainer(splits, features, target) {
  const { runtime, toPython } = await engine();
  const columns = [...features, target];
  const data = toPython(Object.fromEntries(Object.entries(splits).map(([key, rows]) => [key, project(rows, columns)])));
  const inputs = toPython(features);
  const train = runtime.globals.get("_workbench_train");
  return {
    fit(algorithm, positiveLabel, seed) { return unwrap(train(data, inputs, target, positiveLabel, algorithm, seed)); },
    close() { train.destroy(); inputs.destroy(); data.destroy(); },
  };
}
export async function pythonPredictor(model) {
  const { runtime, toPython } = await engine();
  const fitted = toPython(model), predict = runtime.globals.get("score_model"), explain = runtime.globals.get("explain_model");
  return {
    score(rows) {
      const data = toPython(project(rows, model.features));
      try { return unwrap(predict(fitted, data)); }
      finally { data.destroy(); }
    },
    // Up to three [feature index, drop in estimate] pairs for each row.
    explain(rows) {
      const data = toPython(project(rows, model.features));
      try { return unwrap(explain(fitted, data)); }
      finally { data.destroy(); }
    },
    close() { fitted.destroy(); predict.destroy(); explain.destroy(); },
  };
}
