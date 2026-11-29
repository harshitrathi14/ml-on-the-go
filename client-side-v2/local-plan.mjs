// Personal, loopback-only ChatGPT plan usage. OAuth credentials never enter the workbench page.
// Protocol: https://developers.openai.com/siwc/token-sharing-open-source
import { createHash, randomBytes, randomUUID } from "node:crypto";
import { chmod, link, lstat, mkdir, readFile, rename, unlink, writeFile } from "node:fs/promises";
import { join } from "node:path";
import { createInterface } from "node:readline";
import { Readable } from "node:stream";
import { createRemoteJWKSet, customFetch, jwtVerify } from "jose";
import { formatInsightPrompt } from "./insights.mjs";
import { formatSetupPrompt, parseSetupDraft } from "./setup-assistant.mjs";

const issuer = "https://auth.openai.com";
const resource = "https://api.openai.com/v1";
const planScope = "chatgpt.tokens.use.direct";
const requestedScopes = "openid profile email offline_access resource.invoke " + planScope;
const callbackPath = "/api/plan/callback";
const terminalRefreshErrors = new Set(["invalid_grant", "invalid_refresh_token", "token_expired",
  "refresh_token_expired", "refresh_token_invalidated", "refresh_token_reused"]);
const random = () => randomBytes(32).toString("base64url");
const digest = str => createHash("sha256").update(str).digest("base64url");

export class PlanError extends Error {
  constructor(status, message, code = "", requestId = "") {
    super(message);
    this.status = status;
    this.code = code;
    this.requestId = requestId;
  }
}

async function upstreamFailure(response, fallback) {
  const body = await response.json().catch(() => ({}));
  const code = typeof body.error === "string" ? body.error : body.error?.code || "";
  const hint = body.error?.message || body.error_description || body.detail;
  const message = typeof hint === "string" ? hint.slice(0, 400) : fallback;
  return new PlanError(response.status, message, code, response.headers.get("x-request-id") || "");
}

async function ownerFile(path, text) {
  const temp = path + "." + random();
  try {
    await writeFile(temp, text, { flag: "wx", mode: 0o600 });
    await rename(temp, path);
  } finally {
    await unlink(temp).catch(() => {});
  }
}

// Publish the stable host ID atomically even if two installations start together.
async function loadHost(directory) {
  await mkdir(directory, { recursive: true, mode: 0o700 });
  const permissions = await lstat(directory);
  if (!permissions.isDirectory() || (process.getuid && permissions.uid !== process.getuid())) {
    throw new PlanError(500, "Use a private workbench configuration directory owned by your operating-system account.");
  }
  if ((permissions.mode & 0o077) !== 0) await chmod(directory, 0o700);
  const path = join(directory, "host-id");
  try {
    return await readFile(path, "utf8");
  } catch (error) {
    if (error.code !== "ENOENT") throw error;
  }
  const id = "urn:uuid:" + randomUUID();
  const temp = path + "." + random();
  try {
    await writeFile(temp, id, { flag: "wx", mode: 0o600 });
    await link(temp, path);
    return id;
  } catch (error) {
    if (error.code !== "EEXIST") throw error;
    return await readFile(path, "utf8");
  } finally {
    await unlink(temp).catch(() => {});
  }
}

function publicAccount(account) {
  return account ? { id: account.id, label: account.label } : null;
}

async function readCompletion(response) {
  if (!response.body || !response.headers.get("content-type")?.includes("text/event-stream")) {
    throw new PlanError(502, "OpenAI did not return a Responses event stream.");
  }
  const stream = Readable.fromWeb(response.body);
  const lines = createInterface({ input: stream, crlfDelay: Infinity });
  let parts = [], text = "", completed = false, size = 0;
  function consume() {
    if (!parts.length) return;
    const data = parts.join("\n");
    parts = [];
    if (data === "[DONE]") return;
    let event;
    try { event = JSON.parse(data); } catch { throw new PlanError(502, "OpenAI sent an unreadable response event."); }
    if (event.type === "error" || event.type === "response.failed" || event.type === "response.incomplete") {
      const problem = event.response?.error || event.error || event;
      const code = problem.code || "";
      const status = code === "subscription_sharing_usage_limit_exceeded" ? 429
        : code === "subscription_sharing_usage_unavailable" ? 503 : 502;
      throw new PlanError(status, String(problem.message || "The ChatGPT response did not complete.").slice(0, 400), code, response.headers.get("x-request-id") || "");
    }
    if (event.type === "response.output_text.delta" && typeof event.delta === "string") text += event.delta;
    if (event.type === "response.completed") completed = true;
  }
  try {
    for await (const line of lines) {
      size += line.length;
      if (size > 4_000_000) throw new PlanError(502, "The ChatGPT response exceeded the workbench size limit.");
      if (!line) consume();
      else if (line.startsWith("data:")) parts.push(line.slice(5).replace(/^ /, ""));
      if (completed) break;
    }
    consume();
  } finally {
    lines.close();
    stream.destroy();
  }
  if (!completed || !text.trim()) throw new PlanError(502, "ChatGPT did not complete its response. Try again.");
  return text;
}

export function createPlanService({ directory, fetchImpl = fetch }) {
  const sessions = new Map();
  let hostPromise, discoveryPromise;
  const getHost = () => hostPromise ??= loadHost(directory).catch(error => { hostPromise = null; throw error; });

  async function discovery() {
    if (!discoveryPromise) {
      discoveryPromise = (async () => {
        const response = await fetchImpl(issuer + "/.well-known/openid-configuration", {
          redirect: "error", signal: AbortSignal.timeout(15000),
        });
        if (!response.ok) throw new PlanError(502, "OpenAI sign-in discovery is unavailable. Try again.");
        const config = await response.json();
        if (config.issuer !== issuer || ["authorization_endpoint", "token_endpoint", "revocation_endpoint", "jwks_uri"]
          .some(key => new URL(config[key]).origin !== issuer)) {
          throw new PlanError(502, "OpenAI sign-in discovery returned an unexpected issuer or endpoint.");
        }
        const keys = createRemoteJWKSet(new URL(config.jwks_uri), { [customFetch]: fetchImpl });
        return { ...config, keys };
      })().catch(error => { discoveryPromise = null; throw error; });
    }
    return discoveryPromise;
  }

  function sessionFor(key, port) {
    const id = digest(port + "/" + key);
    if (!sessions.has(id)) {
      const path = join(directory, "session-" + id + ".json");
      const promise = (async () => {
        await getHost();
        let profile = { active: null, accounts: [] };
        try { profile = JSON.parse(await readFile(path, "utf8")); }
        catch (error) { if (error.code !== "ENOENT") throw error; }
        return { profile, path, pending: null, error: null, queue: Promise.resolve() };
      })().catch(error => { sessions.delete(id); throw error; });
      sessions.set(id, promise);
    }
    return sessions.get(id);
  }
  const save = session => ownerFile(session.path, JSON.stringify(session.profile));
  const selected = session => session?.profile.accounts.find(a => a.id === session.profile.active);
  function status(session) {
    const account = selected(session);
    return { available: true, pending: Boolean(session?.exchanging || (session?.pending && session.pending.expires >= Date.now())), authenticated: !!account?.tokens, planEnabled: !!account?.tokens?.scopes.includes(planScope),
      account: publicAccount(account), accounts: session?.profile.accounts.map(publicAccount) || [], error: session?.error || null };
  }

  async function signin(session, origin, options) {
    const config = await discovery();
    const host = await getHost();
    const account = options.newAccount ? null : options.accountId
      ? session.profile.accounts.find(a => a.id === options.accountId) : selected(session);
    if (options.accountId && !account) throw new PlanError(400, "Choose a saved ChatGPT account.");
    const state = random(), nonce = random(), verifier = random();
    const redirect = origin + callbackPath;
    const url = new URL(config.authorization_endpoint);
    url.search = new URLSearchParams({ client_id: account?.clientId || "dynamic_agent_client",
      ext_agent_host_id: host, response_type: "code", redirect_uri: redirect, scope: requestedScopes,
      resource, state, nonce, code_challenge_method: "S256", code_challenge: digest(verifier) });
    if (!account) url.searchParams.set("agent_name_hint", "ML on the Go");
    if (account?.tokens && !account.tokens.scopes.includes(planScope)) url.searchParams.set("prompt", "consent");
    session.pending = { account, state, nonce, verifier, redirect, expires: Date.now() + 600_000 };
    session.error = null;
    return { url: url.href };
  }

  async function tokenExchange(fields) {
    const config = await discovery();
    const response = await fetchImpl(config.token_endpoint, { method: "POST", redirect: "error",
      signal: AbortSignal.timeout(20000), body: new URLSearchParams({ ...fields, resource }) });
    if (!response.ok) throw await upstreamFailure(response, "ChatGPT token exchange failed.");
    return response.json();
  }
  function tokenSet(body, previous) {
    if (typeof body.access_token !== "string" || !body.access_token || body.token_type?.toLowerCase() !== "bearer"
      || !Number.isFinite(Number(body.expires_in)) || Number(body.expires_in) <= 0) {
      throw new PlanError(502, "OpenAI returned incomplete session credentials.");
    }
    return { access: body.access_token, refresh: body.refresh_token || previous?.refresh || null,
      scopes: typeof body.scope === "string" ? body.scope.split(/\s+/) : previous?.scopes || [],
      expires: Date.now() + Number(body.expires_in) * 1000 };
  }
  async function callback(session, params) {
    const attempt = session?.pending;
    if (!attempt || attempt.state !== params.get("state") || attempt.expires < Date.now()) {
      throw new PlanError(400, "This sign-in attempt expired or does not belong to this browser. Start again.");
    }
    session.pending = null;
    session.exchanging = true;
    try {
      if (params.has("error")) throw new PlanError(400, "ChatGPT sign-in did not finish. You can continue using the workbench.");
      const clientId = params.get("client_id") || attempt.account?.clientId;
      if (!params.get("code") || !clientId || clientId === "dynamic_agent_client" || clientId.length > 512
        || (attempt.account && clientId !== attempt.account.clientId)) {
        throw new PlanError(400, "ChatGPT returned an incomplete or mismatched registration.");
      }
      const body = await tokenExchange({ grant_type: "authorization_code", client_id: clientId,
        code: params.get("code"), code_verifier: attempt.verifier, redirect_uri: attempt.redirect });
      const config = await discovery();
      let identity;
      try {
        ({ payload: identity } = await jwtVerify(body.id_token, config.keys, {
          issuer, audience: clientId, algorithms: ["RS256"], requiredClaims: ["sub", "exp", "iat", "nonce"], clockTolerance: 5,
        }));
      } catch { throw new PlanError(401, "The ChatGPT sign-in identity could not be verified."); }
      const existing = session.profile.accounts.find(a => a.clientId === clientId);
      if (identity.nonce !== attempt.nonce || typeof identity.sub !== "string" || !identity.sub
        || (existing && existing.subject !== identity.sub) || (identity.azp && identity.azp !== clientId)
        || (Array.isArray(identity.aud) && identity.aud.length > 1 && identity.azp !== clientId)) {
        throw new PlanError(401, "The verified identity does not match this sign-in attempt.");
      }
      const account = { id: digest(clientId).slice(0, 22), clientId, subject: identity.sub,
        label: (typeof identity.email === "string" ? identity.email : "ChatGPT account") + " · " + digest(clientId).slice(0, 6),
        tokens: tokenSet(body) };
      session.profile.accounts = session.profile.accounts.filter(a => a.id !== account.id).concat(account);
      session.profile.active = account.id;
      await save(session);
    } catch (error) {
      session.error = error instanceof PlanError ? error.message : "ChatGPT sign-in could not finish. Try again.";
      throw error;
    } finally {
      session.exchanging = false;
    }
  }

  async function access(session) {
    const account = selected(session);
    if (!account?.tokens) throw new PlanError(401, "Continue with ChatGPT to use your plan.");
    if (account.tokens.expires < Date.now() + 30_000) {
      try {
        if (!account.tokens.refresh) throw new PlanError(401, "Sign in again to renew your ChatGPT session.", "invalid_refresh_token");
        const body = await tokenExchange({ grant_type: "refresh_token", client_id: account.clientId, refresh_token: account.tokens.refresh });
        account.tokens = tokenSet(body, account.tokens);
        await save(session);
      } catch (error) {
        if (terminalRefreshErrors.has(error.code)) {
          account.tokens = null;
          await save(session);
          throw new PlanError(401, "Your ChatGPT session expired. Continue with ChatGPT to reconnect.");
        }
        throw error;
      }
    }
    if (!account.tokens.scopes.includes(planScope)) throw new PlanError(403, "Grant ChatGPT plan permission to use this feature.");
    return account.tokens.access;
  }

  async function models(session) {
    const token = await access(session);
    const response = await fetchImpl(resource + "/models", { headers: { Authorization: "Bearer " + token },
      redirect: "error", signal: AbortSignal.timeout(25000) });
    if (!response.ok) throw await upstreamFailure(response, "Could not load models for this ChatGPT account.");
    const catalog = await response.json();
    if (!Array.isArray(catalog.models)) throw new PlanError(502, "ChatGPT returned an unrecognized model catalog.");
    return { models: catalog.models.filter(m => m.visibility === "list" && typeof m.slug === "string" && m.slug)
      .map(m => ({ id: m.slug, name: m.display_name || m.slug, slug: m.slug, display_name: m.display_name || m.slug })) };
  }

  async function infer(session, params) {
    const { model, summary, schema, task } = params;
    const setup = task === "setup";
    if ((task !== undefined && !setup) || (setup && Object.keys(params).some(key => !["model", "task", "schema"].includes(key)))) {
      throw new PlanError(400, "Select a supported task and send only its required fields.");
    }
    if (typeof model !== "string" || !model || model.length > 256) throw new PlanError(400, "Choose a ChatGPT model.");
    let content;
    try { content = setup ? formatSetupPrompt(schema) : formatInsightPrompt(summary); }
    catch (error) { throw new PlanError(400, error.message); }
    const catalog = await models(session);
    if (!catalog.models.some(m => m.id === model)) throw new PlanError(400, "Choose a model available to the selected ChatGPT account.");
    const response = await fetchImpl(resource + "/responses", { method: "POST", redirect: "error", signal: AbortSignal.timeout(120000),
      headers: { Authorization: "Bearer " + await access(session), "Content-Type": "application/json", Accept: "text/event-stream" },
      body: JSON.stringify({ model, store: false, stream: true,
        input: [{ role: "user", content }] }) });
    if (!response.ok) throw await upstreamFailure(response, "The ChatGPT request failed.");
    const text = await readCompletion(response);
    if (!setup) return { text };
    try { return { proposal: parseSetupDraft(text, schema) }; }
    catch { throw new PlanError(502, "ChatGPT returned an invalid setup draft. Retry or complete the fields yourself."); }
  }

  async function logout(session) {
    session.pending = null;
    session.error = null;
    const account = selected(session);
    if (!account?.tokens) return { revoked: true };
    let revoked = false;
    try {
      if (account.tokens.refresh) {
        const config = await discovery();
        for (let attempt = 0; attempt < 2; attempt++) {
          const response = await fetchImpl(config.revocation_endpoint, { method: "POST", redirect: "error",
            signal: AbortSignal.timeout(8000), body: new URLSearchParams({ client_id: account.clientId,
              token: account.tokens.refresh, token_type_hint: "refresh_token" }) }).catch(() => null);
          revoked = Boolean(response?.ok);
          if (revoked || (response && response.status < 500)) break;
          if (attempt === 0) await new Promise(resolve => setTimeout(resolve, 300));
        }
      }
    } catch { /* Clear local tokens even if revocation could not be confirmed. */ }
    account.tokens = null;
    await save(session);
    return { revoked };
  }

  // A browser profile uses one queue for account changes, token rotation and inference.
  function exclusive(session, action) {
    const result = session.queue.then(action);
    session.queue = result.catch(() => {});
    return result;
  }
  return { sessionFor, status, signin, callback, models, infer, logout, exclusive };
}
