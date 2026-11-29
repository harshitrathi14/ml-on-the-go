// Hosted Worker only. The caller supplies a verified, hashed account ID from access.mjs.
// Razorpay subscriptions have no documented idempotent POST. Reserve one attempt
// in D1 before creation and reconcile an uncertain response by its opaque note.
const table = "access_razorpay_subscriptions";
const readSql = "SELECT * FROM " + table + " WHERE account_key = ? AND plan_id = ?";
const endpoint = "https://api.razorpay.com/v1/";
const linkLifetime = 86400;
const validSlug = /^sub_[A-Za-z0-9]+$/;
const terminal = new Set(["cancelled", "completed", "expired"]);
const statuses = new Set([...terminal, "active", "created", "authenticated", "pending", "paused", "halted"]);

export class PaymentError extends Error {
  constructor(status, message) { super(message); this.status = status; }
}

export function hasRazorpayConfig(env) {
  return env.ACCESS_BILLING_MODE === "razorpay" &&
    /^rzp_live_[A-Za-z0-9]+$/.test(env.RAZORPAY_KEY_ID || "") &&
    typeof env.RAZORPAY_KEY_SECRET === "string" && !!env.RAZORPAY_KEY_SECRET.trim() &&
    /^plan_[A-Za-z0-9]+$/.test(env.RAZORPAY_PLAN_ID || "") &&
    /^[1-9]\d*$/.test(String(env.RAZORPAY_TOTAL_COUNT || "")) && Number.isSafeInteger(Number(env.RAZORPAY_TOTAL_COUNT));
}

function api(env, options) {
  if (!hasRazorpayConfig(env)) throw new PaymentError(503, "Live subscription checkout is not configured.");
  return async (path, body) => {
    const headers = { Authorization: "Basic " + btoa(env.RAZORPAY_KEY_ID + ":" + env.RAZORPAY_KEY_SECRET) };
    if (body) headers["Content-Type"] = "application/json";
    let response;
    try {
      response = await (options.fetchImpl || fetch)(endpoint + path, { method: body ? "POST" : "GET",
        headers, redirect: "error", signal: AbortSignal.timeout(15000), body: body ? JSON.stringify(body) : undefined });
    } catch {
      throw new PaymentError(503, "Razorpay could not be reached. Refresh payment status before retrying checkout.");
    }
    if (!response.ok) {
      const failure = new PaymentError(503, "Razorpay could not confirm the subscription. Try refreshing payment status.");
      failure.providerStatus = response.status;
      throw failure;
    }
    try { return await response.json(); }
    catch { throw new PaymentError(502, "Razorpay returned an unreadable response. Refresh payment status."); }
  };
}

export async function planOffer(env, options = {}) {
  const read = api(env, options);
  const plan = await read("plans/" + env.RAZORPAY_PLAN_ID);
  const item = plan.item;
  if (plan.id !== env.RAZORPAY_PLAN_ID || plan.entity !== "plan" || !item || typeof item.name !== "string" ||
    !item.name.trim() || !Number.isSafeInteger(item.amount) || item.amount <= 0 || !/^[A-Z]{3}$/.test(item.currency) ||
    !["daily", "weekly", "monthly", "quarterly", "yearly"].includes(plan.period) ||
    !Number.isSafeInteger(plan.interval) || plan.interval <= 0) {
    throw new PaymentError(502, "The merchant plan is missing valid pricing or billing terms.");
  }
  const formatter = new Intl.NumberFormat("en-IN", { style: "currency", currency: item.currency });
  const divisor = 10 ** formatter.resolvedOptions().maximumFractionDigits;
  return { name: item.name, amount: item.amount, currency: item.currency, price: formatter.format(item.amount / divisor),
    period: plan.period, interval: plan.interval, totalCount: Number(env.RAZORPAY_TOTAL_COUNT) };
}

function context(env, key, options) {
  if (!/^[a-f0-9]{64}$/.test(key || "")) throw new PaymentError(401, "Sign in to manage your subscription.");
  const provider = api(env, options);
  if (!env.DB) throw new PaymentError(503, "Subscription storage is unavailable.");
  // Use a primary-backed session for read-after-write consistency when read replicas are enabled.
  const db = env.DB.withSession ? env.DB.withSession("first-primary") : env.DB;
  const plan = env.RAZORPAY_PLAN_ID;
  const now = () => options.now ? options.now() : Math.floor(Date.now() / 1000);
  return { provider, db, plan, key, now, count: Number(env.RAZORPAY_TOTAL_COUNT),
    read: () => db.prepare(readSql).bind(key, plan).first() };
}

function result(row, now, checkoutUrl = null) {
  const active = Number.isSafeInteger(row?.valid_from) && row.valid_from <= now &&
    Number.isSafeInteger(row.valid_until) && now < row.valid_until &&
    ["active", "completed"].includes(row.provider_status);
  return { active, validUntil: active ? row.valid_until : null, status: row?.provider_status || "none", checkoutUrl };
}

export async function cachedSubscription(env, key, options = {}) {
  const ctx = context(env, key, options);
  return result(await ctx.read(), ctx.now());
}

function checkoutURL(value) {
  if (!value) return null;
  let link;
  try { link = new URL(value); } catch { /* Fall through to the provider response error. */ }
  if (!link || link.origin !== "https://rzp.io" || link.username || link.password || link.pathname === "/") {
    throw new PaymentError(502, "Razorpay did not provide a valid hosted checkout link.");
  }
  return link.href;
}

async function paidPeriod(ctx, sub) {
  const now = ctx.now();
  if (!["active", "completed"].includes(sub.status) || !Number.isSafeInteger(sub.paid_count) || sub.paid_count < 1) return null;
  if (sub.status === "active" && !(Number.isSafeInteger(sub.current_start) && sub.current_start <= now &&
      Number.isSafeInteger(sub.current_end) && now < sub.current_end)) return null;
  // Invoice endpoints are merchant-authenticated and filtered by this verified subscription ID.
  // Require an actually paid invoice covering today, including the final paid cycle.
  const list = await ctx.provider("invoices?" + new URLSearchParams({ subscription_id: sub.id, count: "100" }));
  if (!Array.isArray(list.items)) throw new PaymentError(502, "Razorpay could not confirm the current invoice.");
  const paid = list.items.find(invoice => invoice.entity === "invoice" && invoice.status === "paid" &&
    (!invoice.subscription_id || invoice.subscription_id === sub.id) && !!invoice.payment_id &&
    Number.isSafeInteger(invoice.amount_paid) && invoice.amount_paid > 0 && invoice.amount_due === 0 &&
    Number.isSafeInteger(invoice.billing_start) && invoice.billing_start <= now &&
    Number.isSafeInteger(invoice.billing_end) && now < invoice.billing_end);
  if (!paid) return null;
  return { start: Math.max(paid.billing_start, sub.current_start || 0),
    end: Math.min(paid.billing_end, sub.current_end || paid.billing_end) };
}

async function applyVerified(ctx, row, sub, retry = true) {
  if (sub.entity !== "subscription" || !validSlug.test(sub.id || "") ||
      (row.subscription_id && sub.id !== row.subscription_id) || sub.plan_id !== ctx.plan ||
      sub.notes?.workbench_ref !== row.attempt_id || !statuses.has(sub.status) || sub.quantity !== 1) {
    throw new PaymentError(502, "The provider subscription does not match this account’s checkout.");
  }
  if (sub.status === "created" && sub.total_count !== ctx.count) {
    throw new PaymentError(409, "The existing checkout has different billing terms. Ask the merchant to replace or expire that link.");
  }
  const period = await paidPeriod(ctx, sub);
  const link = sub.status === "created" && (!sub.expire_by || sub.expire_by > ctx.now()) ? checkoutURL(sub.short_url) : null;
  const start = period?.start ?? null, end = period?.end ?? null;
  const matches = entry => entry && entry.attempt_id === row.attempt_id && entry.subscription_id === sub.id &&
    entry.provider_status === sub.status && entry.valid_from === start && entry.valid_until === end;
  if (!matches(row)) {
    const updated = await ctx.db.prepare("UPDATE " + table +
      " SET subscription_id=?, provider_status=?, valid_from=?, valid_until=?, revision=revision+1" +
      " WHERE account_key=? AND plan_id=? AND attempt_id=? AND revision=? RETURNING *")
      .bind(sub.id, sub.status, start, end, ctx.key, ctx.plan, row.attempt_id, row.revision).first();
    if (updated) return { row: updated, value: result(updated, ctx.now(), link) };
  }
  const latest = await ctx.read();
  if (matches(latest)) return { row: latest, value: result(latest, ctx.now(), link) };
  // A concurrent change won. Revalidate the current mapping once instead of
  // handing out a superseded checkout link or subscription grant.
  if (retry && latest?.subscription_id) {
    return applyVerified(ctx, latest, await ctx.provider("subscriptions/" + latest.subscription_id), false);
  }
  if (latest && !latest.subscription_id) return { row: latest, value: result(latest, ctx.now()) };
  throw new PaymentError(409, "Subscription status changed while it was being verified. Refresh payment status.");
}

async function reconcile(ctx, row) {
  if (ctx.now() - row.started_at < 25) return null;
  // Reconcile only the time window in which this specific creation could have occurred.
  for (let skip = 0; skip < 2000; skip += 100) {
    const params = new URLSearchParams({ plan_id: ctx.plan, from: String(row.started_at - 60),
      to: String(Math.min(ctx.now(), row.started_at + 300)), count: "100", skip: String(skip) });
    const page = await ctx.provider("subscriptions?" + params);
    if (!Array.isArray(page.items)) throw new PaymentError(502, "Razorpay could not reconcile checkout. Refresh payment status.");
    const found = page.items.find(sub => sub.notes?.workbench_ref === row.attempt_id);
    if (found) return applyVerified(ctx, row, found);
    if (page.items.length < 100) return null;
  }
  throw new PaymentError(503, "The merchant needs to reconcile this checkout before another can be opened.");
}

async function verify(ctx, row) {
  if (!row) return { row: null, value: result(null, ctx.now()) };
  if (row.subscription_id) return applyVerified(ctx, row, await ctx.provider("subscriptions/" + row.subscription_id));
  return await reconcile(ctx, row) || { row, value: result(row, ctx.now()) };
}

export async function refreshSubscription(env, key, options = {}) {
  const ctx = context(env, key, options);
  return (await verify(ctx, await ctx.read())).value;
}

async function reserve(ctx, row) {
  const attempt = crypto.randomUUID(), now = ctx.now();
  if (!row) {
    return ctx.db.prepare("INSERT INTO " + table + " (account_key,plan_id,attempt_id,started_at) VALUES (?,?,?,?)" +
      " ON CONFLICT(account_key,plan_id) DO NOTHING RETURNING *").bind(ctx.key, ctx.plan, attempt, now).first();
  }
  return ctx.db.prepare("UPDATE " + table +
    " SET attempt_id=?, started_at=?, subscription_id=NULL, provider_status='creating', valid_from=NULL, valid_until=NULL, revision=revision+1" +
    " WHERE account_key=? AND plan_id=? AND attempt_id=? AND revision=? RETURNING *")
    .bind(attempt, now, ctx.key, ctx.plan, row.attempt_id, row.revision).first();
}

export async function startCheckout(env, key, options = {}) {
  const ctx = context(env, key, options);
  const { row, value } = await verify(ctx, await ctx.read());
  // No replacement while the prior agreement can still charge. A reservation with
  // an uncertain outcome is retired only after its authorization link has expired
  // and a provider reconciliation found no matching subscription.
  const stale = row && !row.subscription_id && row.started_at + linkLifetime + 300 <= ctx.now();
  if (row && (value.active || !terminal.has(row.provider_status) && !stale)) return value;
  const reserved = await reserve(ctx, row);
  if (!reserved) return (await verify(ctx, await ctx.read())).value;
  let sub;
  try {
    sub = await ctx.provider("subscriptions", { plan_id: ctx.plan, total_count: ctx.count, quantity: 1,
      customer_notify: false, expire_by: reserved.started_at + linkLifetime, notes: { workbench_ref: reserved.attempt_id } });
  } catch (error) {
    // An explicit request rejection precedes creation. Timeouts and 5xx results are ambiguous.
    if ([400, 401, 403, 422].includes(error.providerStatus)) {
      await ctx.db.prepare("DELETE FROM " + table + " WHERE account_key=? AND plan_id=? AND attempt_id=? AND subscription_id IS NULL")
        .bind(ctx.key, ctx.plan, reserved.attempt_id).run();
    }
    throw error;
  }
  return (await applyVerified(ctx, reserved, sub)).value;
}
