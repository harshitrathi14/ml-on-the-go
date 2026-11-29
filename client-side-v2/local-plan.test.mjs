// All OpenAI endpoints, including JWKS, are simulated in process.
import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { mkdtemp, readdir, readFile, rm, stat } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import test from "node:test";
import { exportJWK, generateKeyPair, SignJWT } from "jose";
import { formatInsightPrompt } from "./insights.mjs";
import { formatSetupPrompt, parseSetupDraft } from "./setup-assistant.mjs";
import { createWorkbenchServer } from "./serve.mjs";

const issuer = "https://auth.openai.com";
const scope = "openid resource.invoke chatgpt.tokens.use.direct";
const redirect = { redirect: "manual" };
const summary = { algorithm: "forest", testCount: 16, auc: 0.75, ignoredRawColumn: "PRIVATE_ROW_VALUE" };
const examplePrompt = formatInsightPrompt(summary);
const setupSchema = { columns: [{ name: "churn_30d", type: "boolean" }, { name: "customer_id", type: "categorical" },
  { name: "as_of_date", type: "date" }], target: "churn_30d", labels: ["no", "yes"], positiveLabel: "yes" };
const setupAnswer = JSON.stringify({ definition: "event", unit: "entity-1", asOf: "date-2", horizon: "target-window" });
const discovery = {
  issuer,
  authorization_endpoint: issuer + "/authorize",
  token_endpoint: issuer + "/token",
  revocation_endpoint: issuer + "/revoke",
  jwks_uri: issuer + "/jwks",
};

async function mockProvider() {
  const { publicKey, privateKey } = await generateKeyPair("RS256", { extractable: true });
  const jwk = { ...await exportJWK(publicKey), kid: "test", alg: "RS256", use: "sig" };
  const state = {
    attempt: null, clientId: "oaiapp_first", subject: "first", invalid: "", scopes: scope,
    expires: 120, exchanges: 0, refreshes: 0, revocations: 0, inference: 0, terminal: "complete",
    prompt: examplePrompt, reply: "Hello there",
  };
  async function grant(params) {
    assert.equal(params.get("resource"), "https://api.openai.com/v1");
    assert.equal(params.get("client_id"), state.clientId);
    if (params.get("grant_type") === "refresh_token") {
      state.refreshes++;
      assert.equal(params.get("refresh_token"), "refresh1");
      return Response.json({ access_token: "access2", refresh_token: "refresh2", token_type: "Bearer", scope: state.scopes, expires_in: 3600 });
    }
    state.exchanges++;
    assert.equal(params.get("grant_type"), "authorization_code");
    assert.equal(params.get("redirect_uri"), state.attempt.get("redirect_uri"));
    const challenge = createHash("sha256").update(params.get("code_verifier")).digest("base64url");
    assert.equal(challenge, state.attempt.get("code_challenge"));
    const token = await new SignJWT({ nonce: state.invalid === "nonce" ? "bad" : state.attempt.get("nonce"), email: "test@example.test" })
      .setProtectedHeader({ alg: "RS256", kid: "test" })
      .setIssuedAt().setExpirationTime(state.invalid === "expired" ? "-30s" : "5m")
      .setIssuer(state.invalid === "issuer" ? "https://example.test" : issuer)
      .setAudience(state.invalid === "audience" ? "other_client" : state.clientId)
      .setSubject(state.subject).sign(privateKey);
    const signed = state.invalid === "signature" ? token.split(".").slice(0, 2).join(".") + ".AQ" : token;
    return Response.json({ access_token: "access1", refresh_token: "refresh1", id_token: signed,
      token_type: "Bearer", expires_in: state.expires, scope: state.scopes });
  }
  async function fetchImpl(input, options = {}) {
    const url = new URL(input);
    switch (url.pathname) {
      case "/.well-known/openid-configuration": return Response.json(discovery);
      case "/jwks": return Response.json({ keys: [jwk] });
      case "/token": return grant(options.body);
      case "/revoke":
        state.revocations++;
        assert.ok(options.body.get("token"));
        return new Response("");
      case "/v1/models":
        assert.match(options.headers.Authorization, /^Bearer access[12]$/);
        return Response.json({ models: [{ slug: "visible", display_name: "Test model", visibility: "list" },
          { slug: "hidden", visibility: "hide" }] });
      case "/v1/responses": {
        state.inference++;
        const request = JSON.parse(options.body);
        assert.deepEqual(request, { model: "visible", store: false, stream: true, input: [{ role: "user", content: state.prompt }] });
        assert.ok(!examplePrompt.includes(summary.ignoredRawColumn));
        assert.ok(!JSON.stringify(request).includes("PRIVATE_ROW_VALUE"));
        const split = Math.floor(state.reply.length / 2);
        const events = [{ type: "response.output_text.delta", delta: state.reply.slice(0, split) },
          { type: "response.output_text.delta", delta: state.reply.slice(split) }];
        if (state.terminal === "complete") events.push({ type: "response.completed" });
        if (state.terminal === "error") {
          events.push({ type: "response.failed", response: { error: { code: "subscription_sharing_usage_limit_exceeded", message: "Limit" } } });
        }
        return new Response(events.map(e => "data: " + JSON.stringify(e) + "\r\n\r\n").join(""),
          { headers: { "Content-Type": "text/event-stream", "X-Request-Id": "mock" } });
      }
      default: assert.fail("Unexpected request to " + url);
    }
  }
  return { state, fetchImpl };
}

test("personal sign-in isolates accounts, verifies OAuth and sends only the previewed aggregate prompt", async t => {
  const directory = await mkdtemp(join(tmpdir(), "mlotg-plan-test-"));
  const { state, fetchImpl } = await mockProvider();
  let server = createWorkbenchServer({ directory, fetchImpl });
  await new Promise(resolve => server.listen(0, "127.0.0.1", resolve));
  const port = server.address().port, origin = "http://127.0.0.1:" + port;
  t.after(async () => {
    await new Promise(resolve => server.close(resolve));
    await rm(directory, { recursive: true, force: true });
  });
  let cookie = "";
  function api(path, method = "GET", body = {}, browserCookie = cookie) {
    const headers = { Connection: "close" };
    if (browserCookie) headers.Cookie = browserCookie;
    if (method === "POST") {
      headers.Origin = origin;
      headers["Content-Type"] = "application/json";
    }
    return fetch(origin + "/api/plan/" + path, { ...redirect, method, headers,
      body: method === "POST" ? JSON.stringify(body) : undefined });
  }
  async function signin(options = {}) {
    const response = await api("signin", "POST", options);
    assert.equal(response.status, 200);
    cookie = response.headers.get("set-cookie")?.split(";")[0] || cookie;
    const url = new URL((await response.json()).url);
    assert.equal(url.origin, issuer);
    state.attempt = url.searchParams;
    assert.equal(state.attempt.get("code_challenge_method"), "S256");
    assert.match(state.attempt.get("ext_agent_host_id"), /^urn:uuid:/);
    assert.equal((await (await api("status")).json()).pending, true);
  }
  async function callback(extra = {}) {
    return api("callback?" + new URLSearchParams({ state: state.attempt.get("state"), code: "A", client_id: state.clientId, ...extra }));
  }
  let hostId, accountId;
  await t.test("only the local origin may start sign-in; server source and credentials stay private", async () => {
    for (const path of ["/local-plan.mjs", "/local-plan.test.mjs", "/package.json", "/node_modules/jose/package.json"]) {
      assert.equal((await fetch(origin + path)).status, 404);
    }
    const foreign = await fetch(origin + "/api/plan/signin", { method: "POST", headers: { Origin: "https://example.org" } });
    assert.equal(foreign.status, 403);
    assert.equal((await (await api("status")).json()).authenticated, false);
  });
  await t.test("state, signature, issuer, audience, expiration and nonce are enforced before login", async () => {
    await signin();
    hostId = state.attempt.get("ext_agent_host_id");
    assert.equal(state.attempt.get("client_id"), "dynamic_agent_client");
    assert.equal((await callback({ state: "bad" })).status, 400);
    assert.equal((await callback({ error: "access_denied" })).status, 400);
    assert.equal(state.exchanges, 0);
    for (state.invalid of ["nonce", "audience", "expired", "signature", "issuer"]) {
      await signin();
      assert.equal((await callback()).status, 401);
      assert.equal((await (await api("status")).json()).authenticated, false);
    }
    state.invalid = "";
    state.expires = 1;
    await signin();
    assert.equal((await callback()).status, 303);
    assert.equal((await callback()).status, 400);
    const first = await (await api("status")).json();
    assert.ok(first.authenticated && first.planEnabled);
    accountId = first.account.id;
    assert.equal((await (await api("status", "GET", {}, "")).json()).authenticated, false);
  });
  await t.test("rotation is serialized, hidden models are rejected and arbitrary input never goes upstream", async () => {
    const catalogs = await Promise.all([api("models"), api("models")]);
    for (const result of catalogs) {
      const { models } = await result.json();
      assert.deepEqual(models.map(m => m.id), ["visible"]);
    }
    assert.equal(state.refreshes, 1);
    assert.equal((await api("infer", "POST", { model: "hidden", summary })).status, 400);
    for (const unsafe of ["raw row", ["raw row"], { name: "private row" }, { testCount: "private value" }]) {
      assert.equal((await api("infer", "POST", { model: "visible", summary: unsafe })).status, 400);
    }
    assert.equal(state.inference, 0);
    for (state.terminal of ["complete", "error", "interrupted"]) {
      const response = await api("infer", "POST", { model: "visible", summary });
      const result = await response.json();
      if (state.terminal === "complete") assert.equal(result.text, "Hello there");
      else if (state.terminal === "error") {
        assert.equal(response.status, 429);
        assert.equal(result.code, "subscription_sharing_usage_limit_exceeded");
      } else assert.equal(response.status, 502);
    }
  });
  await t.test("setup uses the signed-in plan and a bounded schema-only prompt, and rejects raw records and model-written prose", async () => {
    const before = state.inference;
    const send = body => api("infer", "POST", { task: "setup", model: "visible", ...body });
    for (const unsafe of [
      { schema: "PRIVATE_ROW_VALUE" }, { schema: [setupSchema] }, { schema: { ...setupSchema, rows: ["PRIVATE_ROW_VALUE"] } },
      { schema: { ...setupSchema, columns: [{ name: "churn_30d", type: "boolean", sample: "PRIVATE_ROW_VALUE" }] } },
      { schema: setupSchema, prompt: "PRIVATE_ROW_VALUE" }, { task: "custom", summary },
    ]) {
      assert.equal((await send(unsafe)).status, 400);
    }
    assert.equal(state.inference, before);
    state.terminal = "complete";
    state.prompt = formatSetupPrompt(setupSchema);
    state.reply = setupAnswer;
    const valid = await send({ schema: setupSchema });
    assert.equal(valid.status, 200);
    assert.deepEqual((await valid.json()).proposal, parseSetupDraft(setupAnswer, setupSchema));
    state.reply = '{"definition":"PRIVATE_ROW_VALUE","unit":null,"asOf":null,"horizon":null}';
    const invalid = await send({ schema: setupSchema });
    assert.equal(invalid.status, 502);
    assert.ok(!(await invalid.text()).includes("PRIVATE_ROW_VALUE"));
    state.prompt = examplePrompt;
    state.reply = "Hello there";
  });
  await t.test("saved account mappings stay distinct and consent can be granted later", async () => {
    await signin({ accountId });
    assert.equal(state.attempt.get("client_id"), state.clientId);
    assert.equal(state.attempt.get("agent_name_hint"), null);
    assert.equal(state.attempt.get("ext_agent_host_id"), hostId);
    state.subject = "different";
    assert.equal((await callback()).status, 401);
    assert.equal((await (await api("status")).json()).account.id, accountId);
    state.clientId = "oaiapp_second";
    state.scopes = "openid profile";
    state.expires = 120;
    await signin({ newAccount: true });
    assert.equal(state.attempt.get("client_id"), "dynamic_agent_client");
    assert.equal((await callback()).status, 303);
    const second = await (await api("status")).json();
    assert.equal(second.accounts.length, 2);
    assert.notEqual(second.account.id, accountId);
    assert.equal(second.planEnabled, false);
    assert.equal((await api("models")).status, 403);
    await signin();
    assert.equal(state.attempt.get("prompt"), "consent");
    state.scopes = scope;
    assert.equal((await callback()).status, 303);
    assert.equal((await (await api("status")).json()).planEnabled, true);
  });
  await t.test("protected credentials survive restart and logout revokes the selected session", async () => {
    const file = (await readdir(directory)).find(name => name.startsWith("session-"));
    assert.equal((await stat(join(directory, file))).mode & 0o777, 0o600);
    assert.equal((await stat(directory)).mode & 0o777, 0o700);
    await new Promise(resolve => server.close(resolve));
    server = createWorkbenchServer({ directory, fetchImpl });
    await new Promise(resolve => server.listen(port, "127.0.0.1", resolve));
    assert.equal((await (await api("status")).json()).authenticated, true);
    assert.equal((await (await api("logout", "POST")).json()).revoked, true);
    assert.equal(state.revocations, 1);
    const stored = JSON.parse(await readFile(join(directory, file), "utf8"));
    assert.equal(stored.accounts.find(a => a.id === stored.active).tokens, null);
    assert.ok(stored.accounts.find(a => a.id === accountId).tokens);
    assert.equal((await (await api("status")).json()).authenticated, false);
  });
});
