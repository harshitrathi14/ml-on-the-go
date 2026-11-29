import test from "node:test";
import assert from "node:assert/strict";
import { mountSetupSiteTools } from "./setup-site-tools.mjs";
import { formatSetupPrompt, parseSetupDraft } from "./setup-assistant.mjs";

const payload = { columns: [{ name: "churn_30d", type: "boolean" }, { name: "customer_id", type: "categorical" },
  { name: "as_of_date", type: "date" }], target: "churn_30d", labels: ["no", "yes"], positiveLabel: "yes" };
const draft = { definition: "event", unit: "entity-1", asOf: "date-2", horizon: "target-window" };
const tick = () => new Promise(resolve => setImmediate(resolve));
function fixture(options = {}) {
  const registry = new Map(), win = new EventTarget();
  win.document = { modelContext: options.unsupported ? null : { async registerTool(tool, { signal }) {
    if (options.fail && tool.name === "stage_setup_draft") throw new Error("Denied by host");
    registry.set(tool.name, tool);
    signal.addEventListener("abort", () => registry.delete(tool.name), { once: true });
  } } };
  const state = { session: null, staged: [], availability: [] };
  const cleanup = mountSetupSiteTools({ getSession: () => state.session, onAvailability: v => state.availability.push(v),
    presentDraft: (suggestion, revision) => {
      if (!state.session || state.session.revision !== revision || options.refuse) return false;
      state.staged.push(suggestion);
      return true;
    } }, win);
  return { registry, state, win, cleanup };
}
const share = revision => ({ revision, payload, unrelated: { rows: ["PRIVATE_RAW_ROW"], key: "PRIVATE_KEY" } });

test("registered site tools require explicit opt-in, share the exact preview, and stage a validated draft for review", async () => {
  const { registry, state, cleanup } = fixture();
  await tick();
  assert.deepEqual(state.availability, [true]);
  const read = registry.get("read_setup_schema").execute, stage = registry.get("stage_setup_draft").execute;
  assert.throws(() => read({}), /allow sharing/);
  assert.throws(() => stage({ revision: "r1", draft }), /allow sharing/);
  state.session = share("r1");
  assert.throws(() => read({ rows: ["PRIVATE_RAW_ROW"] }), /no arguments/);
  assert.throws(() => stage({ revision: "r1", draft }), /Read/);
  assert.deepEqual(read({}), { revision: "r1", prompt: formatSetupPrompt(payload) });
  assert.ok(!JSON.stringify(read({})).includes("PRIVATE_"));
  assert.throws(() => stage({ revision: "r1", draft: { ...draft, unit: "arbitrary ungrounded text" } }));
  assert.throws(() => stage({ revision: "r1", draft: { ...draft, definition: "a".repeat(9000) } }));
  assert.throws(() => stage({ revision: "r1", draft, train: true }));
  assert.equal(state.staged.length, 0);
  assert.deepEqual(stage({ revision: "r1", draft }), { staged: true, applied: false });
  assert.deepEqual(state.staged, [parseSetupDraft(JSON.stringify(draft), payload)]);
  assert.throws(() => stage({ revision: "r1", draft }), /Read/);
  cleanup();
  assert.equal(registry.size, 0);
  assert.throws(() => read({}), /unavailable/);
});

test("revocation, selection changes and failed staging never return success", async () => {
  const { registry, state, cleanup } = fixture({ refuse: true });
  await tick();
  const read = registry.get("read_setup_schema").execute, stage = registry.get("stage_setup_draft").execute;
  state.session = share("one"); read({});
  state.session = null; assert.throws(() => stage({ revision: "one", draft }), /allow sharing/);
  state.session = share("two");
  assert.throws(() => stage({ revision: "one", draft }), /changed/);
  assert.throws(() => stage({ revision: "two", draft }), /changed/);
  read({});
  assert.throws(() => stage({ revision: "two", draft }), /did not stage/);
  assert.equal(state.staged.length, 0);
  cleanup();
});

test("BFCache restores new registrations and unsupported or partially registered hosts stay unavailable", async () => {
  for (const options of [{ unsupported: true }, { fail: true }]) {
    const { state, registry, cleanup } = fixture(options);
    await tick(); assert.deepEqual(state.availability, [false]); assert.equal(registry.size, 0);
    cleanup();
  }
  const { win, registry, state, cleanup } = fixture();
  await tick();
  state.session = share("r1");
  const old = registry.get("read_setup_schema").execute;
  old({});
  win.dispatchEvent(new Event("pagehide"));
  assert.equal(registry.size, 0);
  const event = Object.assign(new Event("pageshow"), { persisted: true });
  win.dispatchEvent(event);
  await tick(); assert.equal(registry.size, 2);
  assert.throws(() => old({}), /unavailable/);
  const stage = registry.get("stage_setup_draft").execute;
  assert.throws(() => stage({ revision: "r1", draft }), /changed/);
  assert.deepEqual(state.availability, [true, false, true]);
  cleanup(); win.dispatchEvent(event); await tick(); assert.equal(registry.size, 0);
});
