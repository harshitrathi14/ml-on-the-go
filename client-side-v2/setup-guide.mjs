import { detectSchema, scoringTemplateCSV, trainingTemplateCSV } from "./schema.mjs";

const fields = {
  unit: "row-unit", idColumn: "id-column", definition: "target-definition",
  horizon: "prediction-horizon", asOf: "as-of-point",
};
const sampleContext = {
  unit: "One customer subscription on its observation date",
  definition: "The customer cancels their subscription within 30 days of the observation date.",
  horizon: "The next 30 days",
  asOf: "The observation date in observed_on, before the prediction window begins",
};
const roles = {
  target: "Outcome", predictor: "Candidate input", identifier: "Possible identifier",
  time: "Possible time column", text: "Free text", leakage: "Possible outcome leakage",
  constant: "Constant", empty: "Empty",
};

function downloadCSV(csv, filename) {
  const url = URL.createObjectURL(new Blob([csv], { type: "text/csv;charset=utf-8" }));
  const link = document.createElement("a");
  link.href = url;
  link.download = filename;
  document.body.append(link);
  link.click();
  link.remove();
  setTimeout(() => URL.revokeObjectURL(url), 30000);
}

export function mountSetupGuide({ onChange, getModel }) {
  const el = id => document.getElementById(id);
  let dataset, profile, schema, currentTarget = "";
  const idPicker = el(fields.idColumn);

  function getContext() {
    return Object.fromEntries(Object.entries(fields).map(([key, id]) => [key, el(id).value.trim()]));
  }

  function renderFeatureHints() {
    if (!schema) return;
    const target = schema.columns.find(col => col.name === currentTarget);
    const label = el("positive-label").value;
    const hasChoice = el("target-column").options.length > 1;
    const ready = Boolean(target && label && schema.labels.includes(label));
    const enoughRows = dataset.rows.length >= 3;
    let question = "Which event would you like to see coming?";
    let advice = "Choose a column that records what happened, such as whether a customer bought something.";
    if (ready) {
      const readableTarget = currentTarget.replace(/([a-z])([A-Z])/g, "$1 $2").replace(/[_-]+/g, " ").trim();
      question = `What might help predict “${readableTarget}”?`;
      advice = `We’ll look for earlier details linked to entries where “${currentTarget}” is “${label}”, then check the patterns on rows set aside.`;
    } else if (target) {
      advice = `“${currentTarget}” has two recorded answers. Choose the one you want to look for.`;
    } else if (!hasChoice) {
      question = "Want to predict an event with this sheet?";
      advice = "To look for patterns before an event, include a column with two recorded answers, such as “bought” and “didn’t buy”. Fill it in for every row using what actually happened.";
    }
    if (hasChoice && !enoughRows) advice += " Add more completed entries. A prediction check needs at least three rows.";
    el("prediction-question").textContent = question;
    el("outcome-help").textContent = advice;
    el("outcome-choice-label").textContent = ready ? "Change the event" : "Choose the event";
    el("outcome-choice").hidden = !hasChoice;
    el("positive-label").disabled = !target;
    el("train-button").hidden = !ready || !enoughRows;
    el("prediction-allowance").hidden = !ready || !enoughRows;
    el("setup-review").hidden = !ready;
    el("advanced-training").hidden = !ready;
    const selectedId = idPicker.value;
    const suggested = schema.features.filter(name => name !== selectedId && name !== currentTarget);
    const idHint = selectedId ? ` “${selectedId}” is reserved as the identifier.` : "";
    el("variable-guidance").textContent = `${suggested.length} suggested input${suggested.length === 1 ? "" : "s"}.${idHint} Review when each value becomes available. A field recorded after the outcome can make accuracy look artificially high.`;
    const list = el("variable-notes");
    const items = schema.columns.map(col => {
      const li = document.createElement("li"), name = document.createElement("strong");
      name.textContent = col.name;
      const role = col.name === selectedId ? "Selected identifier" : (roles[col.role] || "Review");
      const why = col.name === selectedId ? "Excluded from model inputs." : col.reason;
      li.append(name, document.createTextNode(` — ${role}. ${why || ""}`));
      return li;
    });
    list.replaceChildren(...items);
    el("variable-review").hidden = !items.length;
  }

  function populateIds(value) {
    const candidates = schema.columns.filter(col => col.name !== currentTarget);
    idPicker.replaceChildren(new Option("No ID column", ""), ...candidates.map(col =>
      new Option(col.name + (col.role === "identifier" ? " · possible ID" : ""), col.name)));
    idPicker.value = candidates.some(col => col.name === value) ? value : "";
  }

  function setDataset(input) {
    const firstDataset = !dataset;
    const existing = getContext();
    dataset = input;
    profile = input.profile;
    currentTarget = input.target || "";
    schema = input.schema || detectSchema(dataset, { profile, target: currentTarget });
    const recommendedIds = schema.columns.filter(col => col.role === "identifier");
    populateIds(recommendedIds.length === 1 ? recommendedIds[0].name : "");
    for (const [key, id] of Object.entries(fields)) {
      if (key !== "idColumn") el(id).value = input.sample ? sampleContext[key] : input.exampleContext?.[key] ?? (firstDataset ? existing[key] : "");
    }
    renderFeatureHints();
  }

  function updateTarget(newTarget, nextSchema) {
    if (!dataset) return;
    if (newTarget !== currentTarget) {
      el(fields.definition).value = "";
      el(fields.horizon).value = "";
    }
    currentTarget = newTarget;
    schema = nextSchema || detectSchema(dataset, { profile, target: currentTarget });
    populateIds(idPicker.value);
    renderFeatureHints();
  }

  function validate() {
    const context = getContext();
    if (!context.definition && schema?.labels.includes(el("positive-label").value)) {
      const literal = `The recorded value of “${currentTarget}” is “${el("positive-label").value}”.`;
      context.definition = literal.length <= el(fields.definition).maxLength ? literal : "The selected answer is recorded in the selected event column.";
      el(fields.definition).value = context.definition;
    }
    for (const [key, id] of Object.entries(fields)) {
      const field = el(id);
      if (field.maxLength > 0 && context[key].length > field.maxLength) {
        el("setup-review").open = true;
        el("manual-setup").open = true;
        field.focus();
        throw new Error(`Shorten this field to ${field.maxLength} characters or fewer.`);
      }
    }
    return context;
  }

  function refreshModel() {
    const model = getModel();
    const available = Boolean(model?.features?.length);
    const types = el("scoring-input-types");
    types.replaceChildren();
    el("scoring-template").disabled = !available;
    if (!available) {
      el("scoring-format-preview").textContent = "Train or import a model to see its required inputs.";
      return null;
    }
    const formats = new Map();
    model.features.forEach((name, i) => {
      const type = model.algorithm === "onnx" ? "Numeric · fill every value" :
        model.preprocessing?.[i]?.kind === "categorical" ? "Categorical · blanks and new categories accepted" :
          "Numeric · blank for missing values";
      if (!formats.has(type)) formats.set(type, []);
      formats.get(type).push(name);
    });
    for (const [type, names] of formats) {
      const term = document.createElement("dt"), columns = document.createElement("dd");
      term.textContent = type;
      columns.textContent = names.join(", ");
      types.append(term, columns);
    }
    try {
      const csv = scoringTemplateCSV(model);
      el("scoring-format-preview").textContent = csv.trimEnd();
      return csv;
    } catch (error) {
      el("scoring-template").disabled = true;
      el("scoring-format-preview").textContent = "Template unavailable. " + error.message;
      return null;
    }
  }

  el("training-format-preview").textContent = trainingTemplateCSV().split(/\r?\n/).slice(0, 3).join("\n");
  el("training-template").addEventListener("click", () => downloadCSV(trainingTemplateCSV(), "training-template.csv"));
  el("scoring-template").addEventListener("click", () => {
    const csv = refreshModel();
    if (csv) downloadCSV(csv, "scoring-template.csv");
  });
  idPicker.addEventListener("change", () => { onChange("idColumn"); renderFeatureHints(); });
  for (const [key, id] of Object.entries(fields)) {
    if (key !== "idColumn") el(id).addEventListener("input", () => onChange("context"));
  }
  el("positive-label").addEventListener("change", () => {
    el(fields.definition).value = "";
    renderFeatureHints();
  });
  return { setDataset, updateTarget, getContext, validate, getIdColumn: () => idPicker.value, renderFeatureHints, refreshModel };
}
