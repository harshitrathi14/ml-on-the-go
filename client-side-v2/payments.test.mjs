// No merchant account, credentials, network calls, or charges are used by these tests.
import test from "node:test";
import assert from "node:assert/strict";
import { DatabaseSync } from "node:sqlite";
import { readFileSync } from "node:fs";
import { hasRazorpayConfig, planOffer, startCheckout, refreshSubscription, cachedSubscription } from "./payments.mjs";

const owner = "1".repeat(64), other = "2".repeat(64);
const schema = readFileSync(new URL("./drizzle/0000_analysis_access.sql", import.meta.url), "utf8");

function fixture(t) {
  const sqlite = new DatabaseSync(":memory:");
  sqlite.exec(schema);
  t.after(() => sqlite.close());
  const db = {
    prepare(sql) {
      const stmt = sqlite.prepare(sql);
      return { bind(...args) { return { first: () => stmt.get(...args) || null, run: () => stmt.run(...args) }; } };
    },
  };
  const env = { DB: db, ACCESS_BILLING_MODE: "razorpay", RAZORPAY_KEY_ID: "rzp_live_MOCK",
    RAZORPAY_KEY_SECRET: "unit-only", RAZORPAY_PLAN_ID: "plan_mock", RAZORPAY_TOTAL_COUNT: "12" };
  const state = { now: 1700000000, subscriptions: [], invoices: [], failAfterCreate: false, rejectCreate: false, calls: [] };
  const opts = { now: () => state.now, async fetchImpl(url, request) {
    const path = new URL(url);
    assert.equal(path.origin, "https://api.razorpay.com");
    assert.equal(request.headers.Authorization, "Basic " + btoa("rzp_live_MOCK:unit-only"));
    assert.equal(request.redirect, "error");
    state.calls.push(request.method + " " + path.pathname);
    if (path.pathname === "/v1/plans/plan_mock") return Response.json({ entity: "plan", id: "plan_mock", period: "monthly",
      interval: 2, item: { amount: 4700, currency: "INR", name: "Workbench Core" } });
    if (request.method === "POST" && path.pathname === "/v1/subscriptions") {
      if (state.rejectCreate) return new Response("", { status: 400 });
      const body = JSON.parse(request.body);
      assert.deepEqual(Object.keys(body).sort(), ["customer_notify", "expire_by", "notes", "plan_id", "quantity", "total_count"]);
      assert.equal(body.plan_id, env.RAZORPAY_PLAN_ID);
      assert.equal(body.total_count, 12);
      assert.equal(body.customer_notify, false);
      assert.deepEqual(Object.keys(body.notes), ["workbench_ref"]);
      assert.match(body.notes.workbench_ref, /^[a-f0-9-]{36}$/);
      const id = "sub_mock" + state.subscriptions.length;
      const sub = { ...body, entity: "subscription", id, status: "created", short_url: "https://rzp.io/rzp/" + id };
      state.subscriptions.push(sub);
      if (state.failAfterCreate) throw new Error("Lost response");
      return Response.json(sub);
    }
    if (path.pathname === "/v1/subscriptions") {
      assert.equal(path.searchParams.get("plan_id"), env.RAZORPAY_PLAN_ID);
      return Response.json({ items: state.subscriptions });
    }
    if (path.pathname.startsWith("/v1/subscriptions/")) {
      const sub = state.subscriptions.find(s => s.id === path.pathname.split("/").pop());
      return sub ? Response.json(sub) : new Response("", { status: 404 });
    }
    if (path.pathname === "/v1/invoices") {
      const id = path.searchParams.get("subscription_id");
      return Response.json({ items: state.invoices.filter(i => i.subscription_id === id) });
    }
    assert.fail("Unexpected provider request");
  } };
  return { state, env, opts, sqlite };
}

test("live merchant configuration and offer are isolated from test entitlements", async t => {
  const { state, env, opts, sqlite } = fixture(t);
  for (const vars of [{ ACCESS_BILLING_MODE: "test" }, { RAZORPAY_KEY_ID: "rzp_test_MOCK" },
    { RAZORPAY_KEY_SECRET: "" }, { RAZORPAY_PLAN_ID: "bogus" }, { RAZORPAY_TOTAL_COUNT: "0" }]) {
    const disabled = { ...env, ...vars };
    assert.equal(hasRazorpayConfig(disabled), false);
    await assert.rejects(() => startCheckout(disabled, owner, opts), e => e.status === 503);
  }
  await assert.rejects(() => startCheckout(env, "browser-identity", opts), e => e.status === 401);
  assert.deepEqual(state.calls, []);
  const offer = await planOffer(env, opts);
  assert.deepEqual(offer, { name: "Workbench Core", amount: 4700, currency: "INR", price: "₹47.00", period: "monthly",
    interval: 2, totalCount: 12 });
  sqlite.prepare("INSERT INTO analysis_access (account_key, test_paid) VALUES (?,1)").run(owner);
  assert.deepEqual(await cachedSubscription(env, owner, opts), { active: false, validUntil: null, status: "none", checkoutUrl: null });
});

test("concurrent checkout creates one subscription and retries reuse its hosted link", async t => {
  const { state, env, opts } = fixture(t);
  const calls = await Promise.all(Array.from({ length: 10 }, () => startCheckout(env, owner, opts)));
  assert.equal(state.subscriptions.length, 1);
  const expected = "https://rzp.io/rzp/sub_mock0";
  assert.ok(calls.some(result => result.checkoutUrl === expected));
  assert.equal((await startCheckout(env, owner, opts)).checkoutUrl, expected);
  assert.equal((await refreshSubscription(env, other, opts)).status, "none");
  const created = state.subscriptions[0];
  created.short_url = "https://rzp.io.example.test/checkout";
  await assert.rejects(() => startCheckout(env, owner, opts), e => e.status === 502);
  created.short_url = expected;
  created.total_count = 5;
  await assert.rejects(() => startCheckout(env, owner, opts), e => e.status === 409);
  created.total_count = 12;
  created.plan_id = "plan_other";
  await assert.rejects(() => refreshSubscription(env, owner, opts), e => e.status === 502);
  created.plan_id = env.RAZORPAY_PLAN_ID;
  created.notes = { workbench_ref: "foreign" };
  await assert.rejects(() => refreshSubscription(env, owner, opts), e => e.status === 502);
});

test("an uncertain create is reconciled from provider notes without opening a second subscription", async t => {
  const { state, env, opts } = fixture(t);
  state.failAfterCreate = true;
  await assert.rejects(() => startCheckout(env, owner, opts), e => e.status === 503);
  assert.equal((await startCheckout(env, owner, opts)).status, "creating");
  state.now += 30;
  state.failAfterCreate = false;
  assert.equal((await startCheckout(env, owner, opts)).checkoutUrl, "https://rzp.io/rzp/sub_mock0");
  assert.equal(state.subscriptions.length, 1);
  state.rejectCreate = true;
  await assert.rejects(() => startCheckout(env, other, opts), e => e.status === 503);
  state.rejectCreate = false;
  assert.equal((await startCheckout(env, other, opts)).checkoutUrl, "https://rzp.io/rzp/sub_mock1");
});

test("entitlement requires a current paid invoice and expires without trusting the browser or cached status", async t => {
  const { state, env, opts } = fixture(t);
  await startCheckout(env, owner, opts);
  const sub = state.subscriptions[0], now = state.now;
  Object.assign(sub, { status: "active", paid_count: 1, current_start: now - 100, current_end: now + 100 });
  assert.equal((await refreshSubscription(env, owner, opts)).active, false);
  const invoice = { entity: "invoice", subscription_id: sub.id, status: "paid", amount_paid: 4700, amount_due: 0,
    payment_id: "pay_one", billing_start: now - 100, billing_end: now };
  state.invoices.push(invoice);
  assert.equal((await refreshSubscription(env, owner, opts)).active, false);
  invoice.billing_end = now + 80;
  const payment = await refreshSubscription(env, owner, opts);
  assert.equal(payment.active, true);
  assert.equal(payment.validUntil, now + 80);
  assert.equal((await cachedSubscription(env, other, opts)).active, false);
  sub.status = "halted";
  assert.equal((await refreshSubscription(env, owner, opts)).active, false);
  assert.equal((await cachedSubscription(env, owner, opts)).active, false);
  sub.status = "completed";
  assert.equal((await refreshSubscription(env, owner, opts)).active, true);
  assert.equal((await startCheckout(env, owner, opts)).checkoutUrl, null);
  state.now = invoice.billing_end;
  assert.equal((await cachedSubscription(env, owner, opts)).active, false);
  assert.equal((await refreshSubscription(env, owner, opts)).active, false);
  const renewed = await startCheckout(env, owner, opts);
  assert.equal(renewed.checkoutUrl, "https://rzp.io/rzp/sub_mock1");
});
