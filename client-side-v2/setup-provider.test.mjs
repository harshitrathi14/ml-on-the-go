import assert from "node:assert/strict";
import test from "node:test";
import { requestSetup } from "./insights.mjs";
import { formatSetupPrompt, parseSetupDraft } from "./setup-assistant.mjs";

const schema = {
  columns: [{ name: "churn_30d", type: "boolean" }, { name: "customer_id", type: "categorical" }, { name: "as_of_date", type: "date" }],
  target: "churn_30d", labels: ["no", "yes"], positiveLabel: "yes",
};
const draft = JSON.stringify({ definition: "event", unit: "entity-1", asOf: "date-2", horizon: "target-window" });
const variants = {
  openai: { origin: "https://api.openai.com", prompt: b => b.input,
    response: { status: "completed", output: [{ type: "message", content: [{ type: "output_text", text: draft }] }] } },
  anthropic: { origin: "https://api.anthropic.com", prompt: b => b.messages[0].content,
    response: { stop_reason: "end_turn", content: [{ type: "text", text: draft }] } },
  gemini: { origin: "https://generativelanguage.googleapis.com", prompt: b => b.contents[0].parts[0].text,
    response: { candidates: [{ finishReason: "STOP", content: { parts: [{ text: draft }] } }] } },
  ollama: { origin: "http://127.0.0.1:11434", prompt: b => b.messages[0].content,
    response: { done: true, message: { content: draft } } },
  lmstudio: { origin: "http://127.0.0.1:1234", prompt: b => b.messages[0].content,
    response: { choices: [{ finish_reason: "stop", message: { content: draft } }] } },
};

test("the five setup providers receive the exact schema preview and return only a validated draft", async t => {
  for (const [provider, { origin, prompt, response }] of Object.entries(variants)) {
    await t.test(provider, async t => {
      const request = t.mock.method(globalThis, "fetch", async (url, init) => {
        assert.equal(new URL(url).origin, origin);
        assert.equal(init.credentials, "omit");
        assert.equal(init.redirect, "error");
        assert.equal(prompt(JSON.parse(init.body)), formatSetupPrompt(schema));
        assert.ok(!init.body.includes("SECRET_CELL"));
        return Response.json(response);
      });
      const proposal = await requestSetup({ provider, endpoint: origin, key: "mock-key", model: "test-model", schema, rows: ["SECRET_CELL"] });
      assert.equal(request.mock.callCount(), 1);
      assert.deepEqual(proposal, parseSetupDraft(draft, schema));
    });
  }
});

test("invalid schema or cancellation prevents a setup call; invalid provider text cannot become applied fields", async t => {
  const request = t.mock.method(globalThis, "fetch", () => Response.json({ choices: [{ message: { content: "Unexpected freeform instruction." } }] }));
  const options = { provider: "lmstudio", model: "test-model", endpoint: "http://127.0.0.1:1234" };
  for (const invalid of ["SECRET_CELL", { ...schema, rows: ["SECRET_CELL"] }, { ...schema, columns: [{ ...schema.columns[0], value: "SECRET_CELL" }] }]) {
    await assert.rejects(() => requestSetup({ ...options, schema: invalid }));
  }
  await assert.rejects(() => requestSetup({ ...options, schema, signal: AbortSignal.abort() }), /cancelled/i);
  assert.equal(request.mock.callCount(), 0);
  await assert.rejects(() => requestSetup({ ...options, schema }));
  assert.equal(request.mock.callCount(), 1);
});
