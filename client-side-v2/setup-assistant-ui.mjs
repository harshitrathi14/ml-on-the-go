import { buildSetupPayload, formatSetupPrompt, localSetupDraft } from "./setup-assistant.mjs";
import { requestSetup } from "./insights.mjs";
import { mountSetupSiteTools } from "./setup-site-tools.mjs";

const fields = [
  ["definition", "Positive outcome", "target-definition"],
  ["unit", "What one row represents", "row-unit"],
  ["asOf", "When inputs are known", "as-of-point"],
  ["horizon", "Prediction window", "prediction-horizon"],
];
const providerNames = {
  openai: "OpenAI", anthropic: "Anthropic", gemini: "Google Gemini", chatgpt: "ChatGPT",
  ollama: "Ollama", lmstudio: "LM Studio",
};
const $ = id => document.getElementById(id);

export function mountSetupAssistant({ getSchema, getPlan }) {
  let payload, localDraft, pending, applying = false, prompt = "", providerUnavailable = "", draftSource = "";
  let toolsAvailable = false, revision = null;
  const editors = new Map();
  const provider = () => $("insight-provider").value;
  const model = () => $(provider() === "chatgpt" ? "plan-model" : "local-model").value.trim();

  function cancelRequest() {
    pending?.abort();
    pending = null;
  }
  function renderChatGPTOption() {
    $("setup-site-consent").hidden = !toolsAvailable || !payload;
    $("setup-site-prompt").textContent = payload ? prompt : "";
    $("setup-site-next").hidden = !revision;
    $("setup-site-status").textContent = !toolsAvailable ?
      "Open this workbench in the ChatGPT desktop app’s built-in browser to use your current conversation. On-device suggestions work here." :
      !payload ? (providerUnavailable || "Open a CSV and choose a binary outcome first.") :
        "Review the exact prompt below. It contains column names, types, and your selected outcome labels.";
  }
  $("setup-site-allow").addEventListener("change", () => {
    revision = $("setup-site-allow").checked && toolsAvailable && payload ? crypto.randomUUID() : null;
    if (!revision && draftSource === "conversation" && localDraft) showDraft(localDraft, "On-device", true);
    renderChatGPTOption();
  });
  mountSetupSiteTools({
    getSession: () => revision && toolsAvailable && payload ? { revision, payload } : null,
    presentDraft(draft, token) {
      if (!revision || revision !== token || !payload || !$("setup-site-allow").checked) return false;
      cancelRequest();
      showDraft(draft, "Your ChatGPT", true);
      draftSource = "conversation";
      $("setup-assist-status").textContent = "Your ChatGPT suggested a setup. Review the fields and use the suggestions you want.";
      renderConnection();
      return true;
    },
    onAvailability(available) { toolsAvailable = available; renderChatGPTOption(); },
  });
  function updateApply() {
    $("setup-apply").disabled = ![...editors.values()].some(e => e.checked.checked && e.input.value.trim());
  }
  function showDraft(draft, sourceName, preserveEdits = false) {
    draftSource = draft.source;
    const previous = new Map(editors);
    editors.clear();
    $("setup-suggestions").replaceChildren();
    for (const [key, label, targetId] of fields) {
      const section = document.createElement("div");
      section.className = "draft-item";
      const selector = document.createElement("label");
      selector.className = "draft-select";
      const checkbox = document.createElement("input");
      checkbox.type = "checkbox";
      checkbox.setAttribute("aria-label", "Apply suggested " + label.toLowerCase());
      selector.append(checkbox, label);
      const control = document.createElement("label");
      control.className = "field";
      const input = document.createElement("textarea");
      input.rows = key === "definition" ? 2 : 1;
      input.maxLength = $(targetId).maxLength;
      input.id = "setup-edit-" + key;
      input.setAttribute("aria-label", "Suggested " + label.toLowerCase());
      control.append(input);
      const original = $(targetId).value;
      input.value = draft.source === "provider" ? (draft.fields[key] || original) : (original || draft.fields[key] || "");
      checkbox.checked = Boolean(!original && input.value);
      const editor = { checked: checkbox, input, original, edited: false, picked: false };
      const old = previous.get(key);
      if (preserveEdits && old) {
        if (old.edited) { input.value = old.input.value; editor.edited = true; }
        if (old.edited || old.picked) {
          checkbox.checked = old.checked.checked && (!original || original === old.original);
          editor.picked = old.picked;
        }
      }
      editors.set(key, editor);
      const markEdited = () => {
        editor.edited = true;
        checkbox.checked = Boolean(input.value.trim());
        editor.original = $(targetId).value;
        updateApply();
      };
      input.addEventListener("input", markEdited);
      checkbox.addEventListener("change", () => {
        editor.picked = true;
        editor.original = $(targetId).value;
        updateApply();
      });
      section.append(selector, control);
      const question = draft.questions?.find(q => q.field === key);
      if (question && !original) {
        const hint = document.createElement("p");
        hint.className = "draft-question";
        hint.id = "setup-question-" + key;
        hint.textContent = question.question;
        input.setAttribute("aria-describedby", hint.id);
        section.append(hint);
        if (question.choices?.length) {
          const choiceLabel = document.createElement("label");
          choiceLabel.className = "field draft-choices";
          const select = document.createElement("select");
          select.setAttribute("aria-label", "Suggested answers for " + label.toLowerCase());
          select.append(new Option("Choose an answer or write your own", ""),
            ...question.choices.map(value => new Option(value, value)));
          select.addEventListener("change", () => {
            if (select.value) { input.value = select.value; markEdited(); }
          });
          choiceLabel.append(select); section.append(choiceLabel);
        }
      } else if (draft.reasons?.[key] && !original) {
        input.title = draft.reasons[key];
      }
      $("setup-suggestions").append(section);
    }
    $("setup-assist-help").textContent = draft.source === "local" ?
      "Your sheet filled in the details it could support. You can edit them below. A blank prediction window means the timing is unknown." :
      sourceName + " suggested these details. Select the changes you want to use.";
    $("setup-draft").hidden = false;
    $("setup-local").hidden = draft.source === "local";
    updateApply();
  }

  function renderConnection() {
    const p = provider();
    const ownModel = p !== "summary";
    const planReady = p === "chatgpt" && getPlan().ready();
    const disconnectedPlan = p === "chatgpt" && !planReady;
    $("setup-provider-actions").hidden = !ownModel || disconnectedPlan;
    $("setup-prompt").textContent = prompt || providerUnavailable || "Choose a binary outcome to prepare a setup prompt.";
    let hint = "";
    if (!payload) hint = providerUnavailable || "Open a CSV and choose its outcome and positive label.";
    else if (disconnectedPlan) hint = "Choose a connected account to send this prompt.";
    else if (["openai", "anthropic", "gemini"].includes(p) && !$("byok-key").value.trim()) hint = "Enter your own API key above to use this provider.";
    else if (["ollama", "lmstudio"].includes(p) && !$("local-endpoint").value.trim()) hint = "Enter the URL of the model server running on your device.";
    else if (ownModel && !model()) hint = "Choose or enter an available model above.";
    $("setup-connection-hint").textContent = hint || "Review the column names, types, and outcome labels in the prompt before sending it.";
    $("setup-send").textContent = "Send setup prompt to " + (providerNames[p] || "model");
    $("setup-send").disabled = Boolean(!ownModel || hint || pending);
  }

  function refreshSelection() {
    cancelRequest();
    $("setup-send-status").textContent = "";
    payload = localDraft = null;
    prompt = ""; providerUnavailable = "";
    revision = null; $("setup-site-allow").checked = false;
    editors.clear();
    $("setup-suggestions").replaceChildren();
    $("setup-draft").hidden = true;
    $("setup-assist-status").textContent = "";

    const schema = getSchema(), target = $("target-column").value, positiveLabel = $("positive-label").value;
    $("setup-assist-help").textContent = schema ?
      "Choose a column with two outcomes, then choose the label you want to predict." :
      "Open a CSV to get an editable suggestion on this device. No account or API key is needed.";
    if (schema && target && schema.labels?.length === 2 && schema.labels.includes(positiveLabel)) {
      try {
        localDraft = localSetupDraft(schema, { target, positiveLabel });
        for (const [key, , id] of fields) {
          const input = $(id), suggestion = localDraft.fields[key];
          if (!input.value.trim() && suggestion && suggestion.length <= input.maxLength) input.value = suggestion;
        }
        showDraft(localDraft, "On-device");
      } catch (error) {
        $("setup-assist-help").textContent = "Fill in the prediction below. " + error.message;
      }
      try {
        payload = buildSetupPayload(schema, { target, positiveLabel });
        prompt = formatSetupPrompt(payload);
      } catch (error) { payload = null; providerUnavailable = error.message; }
    }
    renderConnection();
    renderChatGPTOption();
  }
  function refreshProvider() {
    cancelRequest();
    $("setup-send-status").textContent = "";
    if (draftSource === "provider" && localDraft) showDraft(localDraft, "On-device", true);
    renderConnection();
  }
  function showTab(name) {
    if (name === "score") return;
    const slots = { report: "report-model-slot", train: "setup-model-slot", chat: "chat-provider-slot" };
    const slot = $(slots[name]);
    const shared = $("shared-provider-config");
    if (shared.parentElement !== slot) slot.append(shared);
  }

  for (const [key, , id] of fields) {
    $(id).addEventListener("input", () => {
      if (applying) return;
      const editor = editors.get(key);
      if (editor) { editor.checked.checked = false; editor.picked = true; }
      if (pending) {
        cancelRequest();
        $("setup-send-status").textContent = "Your setup changed. Send a new request when ready.";
        renderConnection();
      }
      updateApply();
    });
  }
  $("setup-apply").addEventListener("click", () => {
    let changed = 0;
    applying = true;
    try {
      for (const [key, , id] of fields) {
        const editor = editors.get(key), target = $(id);
        if (!editor || !editor.checked.checked || editor.original !== target.value) continue;
        const text = editor.input.value.trim();
        if (!text) continue;
        target.value = text;
        editor.original = text;
        editor.checked.checked = false;
        target.dispatchEvent(new Event("input", { bubbles: true }));
        changed++;
      }
    } finally { applying = false; }
    updateApply();
    $("setup-assist-status").textContent = changed ?
      `Applied ${changed} suggestion${changed === 1 ? "" : "s"} to your setup below. You can still edit it before training.` :
      "Your entered values were kept. Select a suggestion to apply it.";
  });
  $("setup-local").addEventListener("click", () => {
    cancelRequest();
    if (localDraft) showDraft(localDraft, "On-device", true);
    $("setup-assist-status").textContent = "";
    renderConnection();
  });
  $("setup-send").addEventListener("click", async () => {
    if ($("setup-send").disabled || !payload) return;
    const controller = new AbortController(), schema = payload, p = provider();
    pending = controller;
    $("setup-send-status").textContent = "Requesting suggestions…";
    renderConnection();
    try {
      const draft = p === "chatgpt" ? await getPlan().suggestSetup(schema, controller.signal, model()) :
        await requestSetup({ provider: p, model: model(), key: $("byok-key").value.trim(),
          endpoint: $("local-endpoint").value.trim(), schema, signal: controller.signal });
      if (pending !== controller || controller.signal.aborted) return;
      showDraft(draft, providerNames[p], true);
      $("setup-send-status").textContent = "Suggestions are ready to review above.";
      $("setup-assist-status").textContent = "";
      $("setup-suggestions").scrollIntoView({ block: "nearest" });
    } catch (error) {
      if (pending === controller) $("setup-send-status").textContent = error.message;
    } finally {
      if (pending === controller) { pending = null; renderConnection(); }
    }
  });
  return { refreshDataset: refreshSelection, refreshSelection, refreshProvider, showTab };
}
