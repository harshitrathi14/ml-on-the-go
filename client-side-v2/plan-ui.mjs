import { formatSetupPrompt } from "./setup-assistant.mjs";

const $ = id => document.getElementById(id);
const loopback = ["127.0.0.1", "localhost", "[::1]"].includes(location.hostname);
const addAccount = "__new_account__";

async function api(path, data, signal) {
  const response = await fetch("/api/plan/" + path, {
    method: data === undefined ? "GET" : "POST", credentials: "same-origin", cache: "no-store",
    headers: data === undefined ? {} : { "Content-Type": "application/json" },
    body: data === undefined ? undefined : JSON.stringify(data), redirect: "error", signal,
  });
  if (!response.headers.get("content-type")?.includes("application/json")) {
    throw new Error("Start the personal edition with npm start to connect a ChatGPT plan.");
  }
  const result = await response.json();
  if (!response.ok) {
    const limit = result.code === "subscription_sharing_usage_limit_exceeded" ? " Review your limits under Manage usage." : "";
    throw new Error((result.error || "Your plan request could not be completed.") + limit);
  }
  return result;
}

export function mountPlan() {
  let state, timer, revision = 0, deadline = 0, enabled = false;
  const connect = $("plan-connect"), logout = $("plan-logout"), model = $("plan-model");
  const field = document.createElement("label"), picker = document.createElement("select");
  field.className = "field";
  field.htmlFor = picker.id = "plan-account";
  field.append("ChatGPT account", picker);
  connect.parentElement.before(field);
  field.hidden = connect.hidden = logout.hidden = true;
  $("local-download").hidden = loopback;
  model.closest("label").hidden = !loopback;
  $("local-launch").textContent = "To use your plan, extract the personal edition, run npm ci and npm start in its folder, then open the printed loopback URL.";

  const status = text => { $("plan-status").textContent = text; };
  const update = () => document.dispatchEvent(new Event("plan-state"));
  function resetModels() {
    enabled = false;
    model.replaceChildren();
    update();
  }
  function clearPoll() {
    clearTimeout(timer);
    timer = undefined;
  }
  function controls() {
    const active = state?.account?.id === picker.value;
    const connected = active && state?.authenticated;
    const waiting = Boolean(state?.pending);
    connect.hidden = !state?.available || connected && state.planEnabled;
    connect.disabled = waiting;
    connect.textContent = connected ? "Enable ChatGPT plan usage" : "Continue with ChatGPT";
    logout.hidden = !connected;
    logout.disabled = waiting;
    picker.disabled = waiting;
    return connected && state.planEnabled;
  }
  function renderAccounts(selection) {
    const options = state.accounts.map(a => new Option(a.label, a.id));
    picker.replaceChildren(...options, new Option("Use another ChatGPT account", addAccount));
    picker.value = options.some(o => o.value === selection) || selection === addAccount
      ? selection : state.account?.id || addAccount;
    field.hidden = !state.available || !options.length;
  }
  function acknowledgeFirstUse() {
    let seen = false;
    try { seen = localStorage.getItem("workbench-plan-notice") === "seen"; } catch {}
    if (seen) return;
    window.alert("You’re using your ChatGPT plan. Requesting a setup draft or explanation uses your plan or available credits. Manage usage in ChatGPT settings.");
    try { localStorage.setItem("workbench-plan-notice", "seen"); } catch {}
  }
  async function refresh() {
    const generation = ++revision;
    if (!loopback) {
      status("In the ChatGPT desktop app’s built-in browser, open Suggested setup to work with your signed-in ChatGPT. For a direct plan connection, use the personal edition on your computer.");
      return;
    }
    clearPoll();
    try {
      const next = await api("status");
      if (generation !== revision) return;
      const previous = state?.account?.id, polling = deadline > 0;
      state = next;
      $("local-launch").hidden = next.available;
      const selection = polling && !state.pending ? next.account?.id : picker.value;
      renderAccounts(selection);
      const connected = controls();
      if (state.pending) {
        resetModels();
        status("Waiting for permission in the sign-in window…");
        deadline ||= Date.now() + 600_000;
        timer = setTimeout(refresh, 1500);
        return;
      }
      const expired = polling && Date.now() >= deadline;
      deadline = 0;
      if (connected) {
        const catalog = await api("models");
        if (generation !== revision) return;
        const old = model.value;
        model.replaceChildren(...catalog.models.map(m => new Option(m.name, m.id)));
        if (previous === state.account.id && catalog.models.some(m => m.id === old)) model.value = old;
        enabled = Boolean(model.value);
        status(state.error || (enabled ? "Using ChatGPT plan · " + state.account.label : "Connected. No eligible models are available."));
        if (polling && !expired && !state.error && enabled) acknowledgeFirstUse();
      } else {
        resetModels();
        status(state.error || (expired ? "Sign-in expired. Select Continue with ChatGPT to try again."
          : state.authenticated && next.account?.id === picker.value ? "Signed in. Enable plan usage to request setup drafts and explanations."
          : "Connect an eligible account to use its ChatGPT plan."));
      }
    } catch (error) {
      if (generation !== revision) return;
      resetModels();
      status(error.message);
    }
    update();
  }
  picker.onchange = () => {
    const selected = picker.value;
    if (selected === state?.account?.id) { refresh(); return; }
    revision++;
    resetModels();
    controls();
    status(selected === addAccount ? "Continue with ChatGPT to add an account or workspace."
      : "Continue with ChatGPT to switch to this account.");
  };
  connect.onclick = async () => {
    if (!state?.available || connect.disabled) return;
    clearPoll();
    const popup = window.open("about:blank", "_blank");
    if (!popup) { status("Allow the sign-in window, then select Continue with ChatGPT."); return; }
    popup.opener = null;
    connect.disabled = true;
    try {
      const choice = picker.value === addAccount ? { newAccount: true } : { accountId: picker.value };
      const auth = new URL((await api("signin", choice)).url);
      if (auth.origin !== "https://auth.openai.com") throw new Error("The sign-in URL could not be verified.");
      popup.location.replace(auth.href);
      deadline = Date.now() + 600_000;
      await refresh();
    } catch (error) {
      popup.close();
      connect.disabled = false;
      status(error.message);
    }
  };
  logout.onclick = async () => {
    clearPoll();
    revision++;
    deadline = 0;
    resetModels();
    logout.disabled = true;
    try {
      const { revoked } = await api("logout", {});
      await refresh();
      status(revoked ? "Disconnected from your ChatGPT plan."
        : "Signed out on this computer. Open ChatGPT settings to disconnect the app because remote revocation could not be confirmed.");
    } catch (error) {
      logout.disabled = false;
      status(error.message);
    }
  };
  function modelOptions() {
    return enabled ? Array.from(model.options, option => ({ id: option.value, name: option.text })) : [];
  }
  function requireModel(id) {
    if (!modelOptions().some(option => option.id === id)) throw new Error("Connect a ChatGPT account and select an eligible model.");
  }
  return {
    ready: () => enabled,
    refresh,
    modelOptions,
    infer(summary, signal) {
      requireModel(model.value);
      return api("infer", { model: model.value, summary }, signal).then(result => result.text);
    },
    async suggestSetup(schema, signal, modelId = model.value) {
      requireModel(modelId);
      formatSetupPrompt(schema);
      const result = await api("infer", { task: "setup", model: modelId, schema }, signal);
      return result.proposal;
    },
  };
}
