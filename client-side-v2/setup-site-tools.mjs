// ChatGPT Work/Codex can call these page tools from the desktop app's built-in browser.
import { formatSetupPrompt, parseSetupDraft } from "./setup-assistant.mjs";

const revisionSchema = { type: "string", minLength: 1, maxLength: 128 };
const choice = { type: ["string", "null"], maxLength: 128 };
const evidence = { type: "array", minItems: 1, maxItems: 4, items: { type: "string", maxLength: 96 } };
const customText = { type: "string", minLength: 1, maxLength: 200 };
const draftSchema = {
  type: "object", additionalProperties: false, required: ["definition", "unit", "asOf", "horizon"],
  properties: {
    definition: { anyOf: [choice, { type: "object", additionalProperties: false, required: ["text", "eventLabel", "evidence"],
      properties: { text: customText, eventLabel: { type: "string", maxLength: 64 }, evidence } }] },
    unit: { anyOf: [choice, { type: "object", additionalProperties: false, required: ["text", "evidence"],
      properties: { text: customText, evidence } }] },
    asOf: choice, horizon: choice,
  },
};

function scalarRecord(value) {
  return value !== null && typeof value === "object" && !Array.isArray(value);
}

function boundedDraft(value, depth = 0) {
  if (value === null || typeof value === "string") return value === null || value.length <= 256;
  if (depth >= 3 || typeof value !== "object") return false;
  const keys = Object.keys(value);
  if (keys.length > 4 || keys.some(key => key.length > 20)) return false;
  return keys.every(key => boundedDraft(value[key], depth + 1));
}

export function mountPageTools({ createTools, onAvailability }, targetWindow = globalThis.window) {
  let controller, available, disposed = false;
  function setAvailable(next) {
    if (next === available) return;
    available = next;
    onAvailability(next);
  }
  function remove() {
    controller?.abort();
    controller = undefined;
    setAvailable(false);
  }
  async function install() {
    if (controller || disposed) return;
    const lifecycle = new AbortController();
    controller = lifecycle;
    function assertAvailable() {
      if (lifecycle.signal.aborted || !available) throw new Error("The page tools are unavailable.");
    }
    try {
      const registry = targetWindow?.document?.modelContext;
      if (typeof registry?.registerTool !== "function") { setAvailable(false); return; }
      const options = { signal: lifecycle.signal };
      for (const tool of createTools(assertAvailable)) {
        if (lifecycle.signal.aborted) return;
        await registry.registerTool(tool, options);
      }
      if (!lifecycle.signal.aborted) setAvailable(true);
    } catch {
      // Abort removes a partially registered pair as well. A missing host API or denied registration leaves manual setup usable.
      lifecycle.abort();
      if (controller === lifecycle) setAvailable(false);
    }
  }
  const restore = event => { if (event.persisted) void install(); };
  targetWindow?.addEventListener("pagehide", remove);
  targetWindow?.addEventListener("pageshow", restore);
  void install();
  return () => {
    disposed = true;
    targetWindow?.removeEventListener("pagehide", remove);
    targetWindow?.removeEventListener("pageshow", restore);
    remove();
  };
}

export function mountSetupSiteTools({ getSession, presentDraft, onAvailability }, targetWindow = globalThis.window) {
  return mountPageTools({ onAvailability, createTools(assertAvailable) {
    let lastReadRevision = null;
    function currentSession() {
      assertAvailable();
      const session = getSession();
      if (!session || typeof session.revision !== "string" || !session.revision.trim() || session.revision.length > 128) {
        throw new Error("Use the workbench to select the outcome and allow sharing its setup schema first.");
      }
      return session;
    }
    function read(input = {}) {
      if (!scalarRecord(input) || Object.keys(input).length) throw new Error("Reading the approved schema takes no arguments.");
      const { revision, payload } = currentSession();
      const prompt = formatSetupPrompt(payload);
      lastReadRevision = revision;
      return { revision, prompt };
    }
    function stage(input) {
      if (!scalarRecord(input) || Object.keys(input).length !== 2 || !Object.hasOwn(input, "revision") ||
        !Object.hasOwn(input, "draft") || typeof input.revision !== "string" || input.revision.length > 128 ||
        !scalarRecord(input.draft) || !boundedDraft(input.draft)) {
        throw new Error("Supply the revision and a bounded four-field prediction setup draft.");
      }
      const { revision, payload } = currentSession();
      if (revision !== lastReadRevision || revision !== input.revision) {
        throw new Error("The data selection or sharing permission changed. Read the currently approved setup schema again.");
      }
      const normalized = parseSetupDraft(JSON.stringify(input.draft), payload);
      if (presentDraft(normalized, revision) !== true) {
        throw new Error("The workbench did not stage this draft. Read the current schema and try again.");
      }
      lastReadRevision = null;
      return { staged: true, applied: false };
    }
    return [
      {
        name: "read_setup_schema",
        description: "Read the visitor-approved prediction setup schema, class labels and allowed draft choices from this workbench tab.",
        inputSchema: { type: "object", properties: {}, additionalProperties: false },
        annotations: { readOnlyHint: true, untrustedContentHint: true },
        execute: read,
      },
      {
        name: "stage_setup_draft",
        description: "Stage one prediction setup draft for the visitor to review. Use the revision and draft choices from read_setup_schema. The visitor decides which fields to apply.",
        inputSchema: { type: "object", additionalProperties: false, required: ["revision", "draft"],
          properties: { revision: revisionSchema, draft: draftSchema } },
        annotations: { readOnlyHint: false, untrustedContentHint: true },
        execute: stage,
      },
    ];
  } }, targetWindow);
}
