import test from "node:test";
import assert from "node:assert/strict";
import { entryTool, formatEntryPrompt, formatTeamPrompt, mountShareTool, teamTool } from "./share-site-tools.mjs";

const nextTick = () => new Promise(resolve => setImmediate(resolve));
const entry = { outcome: { column: "Paid late?", label: "Yes" }, chance: 0.8123456, cutoff: 0.5, reasons: ["days overdue is 40 (usually about 6)"],
  inputs: [{ column: "days_overdue", value: "40" }, { column: "customerEmail", value: "a@b.co" }, { column: "notes", value: "see https://x.test/1" },
    { column: "Customer Name", value: "Asha" }, { column: "plan", value: "Monthly\u0007" }], rowNumber: 17, filename: "PRIVATE.csv" };

test("an entry preview holds one row's model inputs and withholds identifying fields", () => {
  const prompt = formatEntryPrompt(entry);
  const data = JSON.parse(prompt.slice(prompt.indexOf("{")));
  assert.deepEqual(data.recordedInputs, [{ column: "days_overdue", value: "40" }, { column: "customerEmail", value: "[withheld]" },
    { column: "notes", value: "[withheld]" }, { column: "Customer Name", value: "[withheld]" }, { column: "plan", value: "Monthly" }]);
  assert.equal(data.estimatedChance, 0.8123);
  assert.ok(!/PRIVATE|a@b\.co|Asha|x\.test/.test(prompt));
  assert.equal(formatEntryPrompt({ ...entry, chance: 2 }), "");
  assert.equal(formatEntryPrompt(null), "");
});

test("a team brief carries counts and column names only", () => {
  const prompt = formatTeamPrompt({ outcome: { column: "churned", label: "yes" }, cutoff: 0.4, past: { rows: 50, events: 10, caught: 7, missed: 3, falseAlarms: 4 },
    batch: { rows: 200, flagged: 31 }, drivers: ["visits_30d", "plan", "tenure", "extra"], rows: [{ secret: "PRIVATE" }] });
  const data = JSON.parse(prompt.slice(prompt.indexOf("{")));
  assert.deepEqual(data.checkOnPastEntries, { pastEntriesHeldBack: 50, realEvents: 10, caught: 7, missed: 3, falseAlarms: 4 });
  assert.deepEqual(data.newEntries, { newEntriesChecked: 200, flaggedForReview: 31 });
  assert.deepEqual(data.columnsThatMatteredMost, ["visits_30d", "plan", "tenure"]);
  assert.ok(!prompt.includes("PRIVATE"));
  assert.equal(formatTeamPrompt({ outcome: { column: "c", label: "y" } }), "");
});

function fixture(tool) {
  const registry = new Map(), elements = new Map(), win = new EventTarget();
  const el = id => {
    if (!elements.has(id)) elements.set(id, Object.assign(new EventTarget(), { textContent: "", checked: false, hidden: false, disabled: false }));
    return elements.get(id);
  };
  win.document = { getElementById: el, modelContext: { registerTool(item, { signal }) {
    registry.set(item.name, item); signal.addEventListener("abort", () => registry.delete(item.name), { once: true });
  } } };
  const state = { snapshot: null, texts: [] };
  const controller = mountShareTool({ ...tool, ids: { consent: "c", controls: "k", preview: "p", status: "s" },
    getSnapshot: () => state.snapshot, present: text => { state.texts.push(text); return true; } }, win);
  const consent = value => { el("c").checked = value; el("c").dispatchEvent(new Event("change")); };
  return { registry, el, state, controller, consent };
}

test("sharing needs consent for the exact preview, and a changed entry withdraws it", async t => {
  const h = fixture(entryTool); t.after(h.controller.dispose); await nextTick();
  assert.deepEqual([...h.registry.keys()], ["read_flagged_entry", "stage_entry_explanation"]);
  const read = h.registry.get("read_flagged_entry").execute, write = h.registry.get("stage_entry_explanation").execute;
  assert.throws(() => read({}), /allow sharing/);
  h.state.snapshot = { identity: "row-1", prompt: formatEntryPrompt(entry) }; h.controller.refresh();
  assert.equal(h.el("p").textContent, formatEntryPrompt(entry));
  assert.throws(() => read({}), /allow sharing/);
  h.consent(true);
  assert.throws(() => read({ row: 2 }), /no arguments/);
  const approved = read({});
  assert.equal(approved.prompt, formatEntryPrompt(entry));
  assert.throws(() => write({ revision: approved.revision, text: "<b>hi</b>" }), /plain text/);
  assert.throws(() => write({ revision: "0".repeat(36), text: "ok" }), /again/);
  assert.deepEqual(write({ revision: approved.revision, text: " Worth a call. " }), { added: true });
  assert.deepEqual(h.state.texts, ["Worth a call."]);
  assert.throws(() => write({ revision: approved.revision, text: "again" }), /again/);
  h.state.snapshot = { identity: "row-2", prompt: formatEntryPrompt({ ...entry, chance: 0.3 }) }; h.controller.refresh();
  assert.equal(h.el("c").checked, false);
  assert.throws(() => read({}), /allow sharing/);
});

test("the team tool registers its own pair of tools", async t => {
  const h = fixture(teamTool); t.after(h.controller.dispose); await nextTick();
  assert.deepEqual([...h.registry.keys()], ["read_team_summary_brief", "stage_team_summary"]);
  assert.equal(h.el("s").textContent, teamTool.messages.empty);
});
