let runtimePromise;
function getRuntime() {
  if (!runtimePromise) {
    runtimePromise = import("./vendor/onnx/ort.wasm.bundle.min.mjs").then(ort => {
      ort.env.wasm.numThreads = 1;
      ort.env.wasm.proxy = false;
      ort.env.wasm.wasmPaths = { wasm: new URL("./vendor/onnx/ort-wasm-simd-threaded.wasm", import.meta.url).href };
      return ort;
    }).catch(error => {
      runtimePromise = undefined;
      throw error;
    });
  }
  return runtimePromise;
}

const fixedSize = dimension => Number.isInteger(dimension) && dimension > 0;
const isFloatMatrix = meta => meta.isTensor && meta.type === "float32" && meta.shape.length === 2;

export async function openOnnx(file) {
  if (!file || file.size === 0) throw new Error("Choose a nonempty ONNX model file.");
  const ort = await getRuntime();
  const bytes = new Uint8Array(await file.arrayBuffer());
  const session = await ort.InferenceSession.create(bytes, { executionProviders: ["wasm"], logSeverityLevel: 3 });
  try {
    const [input] = session.inputMetadata;
    if (session.inputMetadata.length !== 1 || !isFloatMatrix(input)) {
      throw new Error("This importer expects exactly one float32 input with shape [rows, features].");
    }
    const outputs = session.outputMetadata.filter(meta =>
      meta.isTensor && ["float32", "float64"].includes(meta.type) && meta.shape.length === 2 &&
      (!fixedSize(meta.shape[1]) || meta.shape[1] === 2));
    if (!outputs.length) {
      throw new Error("Export a probability tensor with shape [rows, 2]. For sklearn-onnx, disable ZipMap during export.");
    }
    return { ort, session, input, outputs, name: file.name };
  } catch (error) {
    await session.release();
    throw error;
  }
}

function floatMatrix(rows, start, count, features) {
  const values = new Float32Array(count * features.length);
  let index = 0;
  for (let i = start; i < start + count; i++) {
    for (const name of features) {
      const raw = rows[i][name];
      const value = Number(raw);
      if (!Object.hasOwn(rows[i], name) || raw == null || String(raw).trim() === "" || !Number.isFinite(Math.fround(value))) {
        throw new Error(`Column “${name}” needs a finite numeric input on record ${i + 1}. Apply the model's training preprocessing first.`);
      }
      values[index++] = value;
    }
  }
  return values;
}

async function scoreRows(loaded, rows, config) {
  const { ort, session, input } = loaded;
  const { features, outputName, positiveIndex } = config;
  const batch = fixedSize(input.shape[0]) ? input.shape[0] : Math.max(1, Math.min(256, Math.floor(262144 / features.length)));
  if (fixedSize(input.shape[0]) && rows.length % batch !== 0) {
    throw new Error(`This model has a fixed batch size of ${batch}. Use a multiple of ${batch} records or export with a dynamic batch dimension.`);
  }
  const scores = [];
  for (let start = 0; start < rows.length; start += batch) {
    const count = Math.min(rows.length - start, batch);
    const values = floatMatrix(rows, start, count, features);
    const tensor = new ort.Tensor("float32", values, [count, features.length]);
    let output;
    try {
      const result = await session.run({ [input.name]: tensor }, [outputName]);
      output = result[outputName];
      if (!output || output.dims.length !== 2 || output.dims[0] !== count || output.dims[1] !== 2 ||
          !["float32", "float64"].includes(output.type)) {
        throw new Error("The selected output must return two floating-point probabilities for every record.");
      }
      const probabilities = output.data;
      for (let i = 0; i < count; i++) {
        const p0 = probabilities[2 * i], p1 = probabilities[2 * i + 1];
        if (![p0, p1].every(p => Number.isFinite(p) && p >= -1e-6 && p <= 1 + 1e-6) || Math.abs(p0 + p1 - 1) > 1e-4) {
          throw new Error(`The selected output did not contain two probabilities summing to 1 on record ${start + i + 1}.`);
        }
        scores.push(Math.min(1, Math.max(0, positiveIndex === 0 ? p0 : p1)));
      }
    } finally {
      output?.dispose();
      tensor.dispose();
    }
  }
  return scores;
}

// Ownership of the inspected session passes to the handle after validation.
export function configureOnnx(loaded, { features, target, positiveLabel, negativeLabel, outputName, positiveIndex }) {
  if (!features.length || features.some(f => !f) || new Set(features).size !== features.length) {
    throw new Error("Specify each input column once, in the order used to train the model.");
  }
  const width = loaded.input.shape[1];
  if (fixedSize(width) && width !== features.length) throw new Error(`This model expects ${width} input columns in order.`);
  if (!target.trim() || features.includes(target)) throw new Error("Specify an outcome column distinct from the model inputs.");
  if (!negativeLabel.trim() || !positiveLabel.trim() || negativeLabel === positiveLabel) throw new Error("Set two distinct outcome labels.");
  if (![0, 1].includes(positiveIndex)) throw new Error("Choose which probability column represents the positive outcome.");
  if (!loaded.outputs.some(out => out.name === outputName)) throw new Error("Select a probability output from this model.");

  const model = { algorithm: "onnx", schemaVersion: 1, target, positiveLabel, negativeLabel, features: [...features],
    threshold: 0.5, featureImportance: [] };
  let pending = Promise.resolve();
  let disposing;
  return {
    model, name: loaded.name,
    score(rows) {
      if (disposing) return Promise.reject(new Error("Reimport this model to score more records."));
      // Running or releasing a WASM session concurrently can invalidate its buffers.
      const run = pending.then(() => scoreRows(loaded, rows, { features: model.features, outputName, positiveIndex }));
      pending = run.catch(() => {});
      return run;
    },
    dispose() {
      disposing ??= pending.then(() => loaded.session.release());
      return disposing;
    },
  };
}

export function mountOnnx({ getColumns, onImported }) {
  const el = id => document.getElementById(id);
  const fileInput = el("onnx-file"), config = el("onnx-config"), columns = el("onnx-column");
  const featureList = el("onnx-features"), output = el("onnx-output"), status = el("onnx-status");
  let draft, generation = 0;

  function refreshColumns() {
    const selected = columns.value;
    const names = getColumns() ?? [];
    columns.replaceChildren(new Option(names.length ? "Choose a column" : "Open a scoring CSV", ""),
      ...names.map(name => new Option(name, name)));
    if (names.includes(selected)) columns.value = selected;
  }

  async function clearDraft() {
    const previous = draft;
    draft = undefined;
    if (previous) await previous.session.release();
  }

  fileInput.addEventListener("change", async () => {
    const current = ++generation;
    const file = fileInput.files[0];
    config.hidden = true;
    status.textContent = file ? "Reading model on this device…" : "";
    try {
      await clearDraft();
      if (!file || current !== generation) return;
      const loaded = await openOnnx(file);
      if (current !== generation) { await loaded.session.release(); return; }
      draft = loaded;
      output.replaceChildren(...loaded.outputs.map(meta => new Option(meta.name, meta.name)));
      if (loaded.outputs.length > 1) output.prepend(new Option("Choose probability output", "", true, true));
      featureList.value = "";
      el("onnx-index").value = "";
      const width = loaded.input.shape[1];
      el("onnx-input").textContent = "Input “" + loaded.input.name + "” · " +
        (fixedSize(width) ? width + " columns, float32" : "variable-width numeric matrix, float32");
      refreshColumns();
      status.textContent = "";
      config.hidden = false;
    } catch (error) {
      if (current === generation) status.textContent = "Could not load model. " + (error?.message ?? String(error));
    }
  });

  columns.addEventListener("focus", refreshColumns);
  el("onnx-add").addEventListener("click", () => {
    if (columns.value) {
      const names = featureList.value.split(/\r?\n/).map(s => s.trim()).filter(Boolean);
      if (!names.includes(columns.value)) names.push(columns.value);
      featureList.value = names.join("\n");
    }
  });
  el("onnx-apply").addEventListener("click", async () => {
    if (!draft) return;
    let handle;
    try {
      const idx = el("onnx-index").value;
      handle = configureOnnx(draft, {
        features: featureList.value.split(/\r?\n/).map(s => s.trim()).filter(Boolean), target: el("onnx-target").value.trim(),
        positiveLabel: el("onnx-positive").value.trim(), negativeLabel: el("onnx-negative").value.trim(),
        outputName: output.value, positiveIndex: idx === "" ? null : Number(idx),
      });
      draft = undefined;
      config.hidden = true;
      fileInput.value = "";
      await onImported(handle);
      status.textContent = handle.name + " is ready for scoring.";
    } catch (error) {
      if (handle) await handle.dispose();
      status.textContent = error?.message ?? String(error);
    }
  });
  return { refreshColumns, dispose: () => { generation++; return clearDraft(); } };
}
