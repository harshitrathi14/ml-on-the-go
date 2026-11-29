import { answerLocally, formatChatPrompt, requestChat, suggestedQuestions } from "./chat.mjs";
import { mountPageTools } from "./setup-site-tools.mjs";

const $ = id => document.getElementById(id);
const providerNames = { openai: "OpenAI", anthropic: "Anthropic", gemini: "Google Gemini", ollama: "Ollama", lmstudio: "LM Studio" };

export function mountWorkbenchChat({ getContext, getProvider }) {
  let identity, openData, question = "", prompt = "", revision = "", lastRead = "", pending, siteAvailable = false;
  const consent = $("chat-consent"), messages = $("chat-messages"), route = $("chat-route"), input = $("chat-question");

  function revoke() {
    consent.checked = false;
    revision = lastRead = "";
    pending?.abort(); pending = null;
  }
  function connection() {
    const config = getProvider();
    if (!providerNames[config.provider]) return "Choose an API provider or a model running on your device.";
    if (!config.model.trim()) return "Enter the model name you want to use.";
    if (["openai", "anthropic", "gemini"].includes(config.provider) && !config.key.trim()) return "Enter your API key for this tab.";
    return "";
  }
  function render() {
    const useChatGPT = route.value === "conversation";
    const issue = useChatGPT ? (siteAvailable ? "" : "Your current ChatGPT conversation can join from the ChatGPT desktop app’s built-in browser with Site tools enabled.") : connection();
    $("chat-share").hidden = !question;
    $("chat-provider-slot").hidden = useChatGPT;
    $("chat-preview").textContent = prompt;
    consent.disabled = !prompt || Boolean(issue);
    $("chat-send").hidden = useChatGPT;
    $("chat-send").disabled = !consent.checked || consent.disabled || Boolean(pending);
    $("chat-share-hint").textContent = issue || (!prompt ? "An external preview is unavailable for this question." :
      !consent.checked ? "Review what you would share, then allow access for this question." :
      useChatGPT ? "Ask your current ChatGPT conversation to answer your question here. Its answer will appear here." :
        "Send the exact preview to your chosen model when you are ready.");
  }
  function refresh() {
    const ctx = getContext();
    if (ctx.identity === identity && ctx.data === openData) return ctx;
    identity = ctx.identity; openData = ctx.data;
    revoke(); question = prompt = ""; messages.replaceChildren(); input.value = "";
    $("chat-share").open = false; $("chat-status").textContent = "";
    const source = ctx.data?.name;
    $("chat-context").textContent = source ? "Questions in this tab use " + source +
      (ctx.report?.active ? " and the current model results." : ". You can explore it before training a model.") :
      ctx.report?.active ? "Questions in this tab use the current model results." : "Open a spreadsheet, or ask how to get started.";
    $("chat-prompts").replaceChildren(...suggestedQuestions(ctx).map(text => {
      const chip = document.createElement("button"); chip.type = "button"; chip.className = "button secondary"; chip.textContent = text;
      chip.addEventListener("click", () => ask(text)); return chip;
    }));
    render();
    return ctx;
  }
  function append(speaker, content) {
    const item = document.createElement("article"), label = document.createElement("strong"), answer = document.createElement("p");
    item.dataset.speaker = speaker; label.textContent = speaker; answer.textContent = content;
    item.append(label, answer); messages.append(item); messages.scrollTop = messages.scrollHeight;
  }
  function ask(value) {
    const text = value.trim();
    if (!text || text.length > input.maxLength) return;
    const ctx = refresh();
    revoke(); question = text; prompt = ""; $("chat-status").textContent = "";
    input.value = ""; $("chat-share").open = false;
    while (messages.querySelectorAll('article[data-speaker="You"]').length >= 12) {
      messages.firstElementChild.remove();
      while (messages.firstElementChild && messages.firstElementChild.dataset.speaker !== "You") messages.firstElementChild.remove();
    }
    append("You", question);
    try { append("On this device", answerLocally(question, ctx)); }
    catch { append("On this device", "I couldn’t summarize this view. Try asking about the spreadsheet or the most recent model results."); }
    try { prompt = formatChatPrompt(question, ctx); } catch { /* The local answer remains available. */ }
    render();
  }
  function resetSharing() { revoke(); $("chat-status").textContent = ""; render(); }
  function refreshProvider() { if (route.value === "provider") resetSharing(); }
  $("chat-form").addEventListener("submit", e => { e.preventDefault(); ask(input.value); });
  route.addEventListener("change", resetSharing);
  consent.addEventListener("change", () => {
    refresh();
    const checked = consent.checked && !consent.disabled;
    revoke();
    if (checked) { consent.checked = true; revision = crypto.randomUUID(); }
    $("chat-status").textContent = ""; render();
  });
  $("chat-send").addEventListener("click", async () => {
    const ctx = refresh();
    if (!revision || !consent.checked || route.value !== "provider" || connection() || pending || !prompt) return;
    const nonce = revision, controller = new AbortController(), config = getProvider();
    pending = controller; render(); $("chat-status").textContent = "Requesting an answer…";
    try {
      const text = await requestChat({ ...config, prompt, signal: controller.signal });
      if (ctx.identity !== refresh().identity || controller.signal.aborted || revision !== nonce) return;
      if (typeof text !== "string" || !text.trim()) throw new Error("The model returned no answer.");
      append(providerNames[config.provider] + " · " + config.model, text.trim());
      revoke(); $("chat-status").textContent = "Your model’s answer is in the conversation.";
    } catch (error) {
      if (revision === nonce && !controller.signal.aborted) $("chat-status").textContent = error.message;
    } finally { if (pending === controller) pending = null; render(); }
  });

  mountPageTools({
    onAvailability(available) {
      siteAvailable = available;
      if (!available && route.value === "conversation") revoke();
      render();
    },
    createTools(assertAvailable) {
      function requireAccess() {
        assertAvailable(); refresh();
        if (!revision || !prompt || !consent.checked || route.value !== "conversation") {
          throw new Error("Ask the visitor to approve the current question and its preview in the Ask tab.");
        }
      }
      return [{
        name: "read_chat_question",
        description: "Read the visitor’s current workbench question and the exact approved data preview. Answer using the supplied evidence.",
        inputSchema: { type: "object", additionalProperties: false, properties: {} },
        annotations: { readOnlyHint: true, untrustedContentHint: true },
        execute(input = {}) {
          if (!input || typeof input !== "object" || Array.isArray(input) || Object.keys(input).length) throw new Error("Reading the question takes no arguments.");
          requireAccess(); lastRead = revision;
          return { revision, prompt };
        },
      }, {
        name: "answer_chat_question",
        description: "Show your plain-text answer to the question in the visitor’s current workbench conversation. Pass the revision from read_chat_question.",
        inputSchema: { type: "object", additionalProperties: false, required: ["revision", "text"], properties: {
          revision: { type: "string", minLength: 36, maxLength: 36 }, text: { type: "string", minLength: 1, maxLength: 4000 },
        } },
        annotations: { readOnlyHint: false, untrustedContentHint: true },
        execute(input) {
          requireAccess();
          if (!input || typeof input !== "object" || Array.isArray(input) || Object.keys(input).length !== 2 ||
              input.revision !== revision || lastRead !== revision || typeof input.text !== "string" ||
              !input.text.trim() || input.text.length > 4000 || /[\u0000-\u0008\u000b\u000c\u000e-\u001f\u007f]/.test(input.text)) {
            throw new Error("Read the latest approved question and return its revision and a short plain-text answer.");
          }
          append("Your signed-in ChatGPT", input.text.trim());
          revoke(); render(); $("chat-status").textContent = "Your current ChatGPT conversation added an answer.";
          return { answered: true };
        },
      }];
    },
  });
  refresh();
  return { refresh, refreshProvider };
}
