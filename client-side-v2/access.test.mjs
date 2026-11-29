import test from 'node:test';
import assert from 'node:assert/strict';
import {DatabaseSync} from 'node:sqlite';
import {readFileSync} from 'node:fs';
import {accountKey, handleAccess, LEASE_MS} from './access.mjs';

const migration = readFileSync(new URL('./drizzle/0000_analysis_access.sql', import.meta.url), 'utf8');
const origin = 'https://workbench.example';
const owner = 'verified-account-one';
const guest = 'verified-account-two';
const initialTime = 1710000000000;

function fixture(t) {
  const sql = new DatabaseSync(':memory:');
  sql.exec(migration);
  t.after(() => sql.close());
  const db = {
    prepare(query) {
      return {bind(...args) {
        const stmt = sql.prepare(query);
        return {
          first: () => stmt.get(...args) ?? null,
          run: () => ({results: [], meta: {changes: Number(stmt.run(...args).changes)}}),
          read: () => ({results: stmt.all(...args), meta: {changes: 0}}),
        };
      }};
    },
    batch([write, read]) {
      sql.exec('BEGIN IMMEDIATE');
      try {
        const result = [write.run(), read.read()];
        sql.exec('COMMIT');
        return result;
      } catch (e) {
        sql.exec('ROLLBACK');
        throw e;
      }
    },
  };
  const env = {DB: db};
  async function call(action = '', body = {}, opts = {}) {
    const {user = owner, method = action ? 'POST' : 'GET', referer = origin, ...options} = opts;
    const request = new Request(origin + '/api/access' + (action ? '/' + action : ''), {
      method, headers: {'Content-Type': 'application/json', Origin: referer},
      body: method === 'POST' ? JSON.stringify(body) : undefined,
    });
    const response = await handleAccess(request, env, user, {now: initialTime, ...options});
    return {status: response.status, ...(await response.json())};
  }
  return {call, env, sql};
}

test('parallel starts yield a single winner and the first successful run commits exactly once', async t => {
  const {call, sql} = fixture(t);
  const requests = Array.from({length: 8}, () => ({runId: crypto.randomUUID()}));
  const responses = await Promise.all(requests.map(body => call('start', body)));
  assert.equal(responses.filter(r => r.authorized).length, 1);
  assert.equal(responses.filter(r => r.code === 'analysis_in_progress' && r.status === 409).length, 7);
  const winner = requests[responses.findIndex(r => r.authorized)];
  assert.equal((await call('start', winner)).authorized, true);
  assert.equal((await call()).freeRemaining, 1);
  const commits = await Promise.all([call('complete', winner), call('complete', winner)]);
  assert.ok(commits.every(r => r.completed && r.entitlement === 'locked' && !r.hasAccess));
  assert.equal((await call('start', winner)).authorized, false);
  assert.equal((await call('start', {runId: crypto.randomUUID()})).status, 402);
  assert.equal((await call('release', winner)).released, false);
  assert.equal((await call('', {}, {user: guest})).entitlement, 'free');
  const stored = sql.prepare('SELECT * FROM analysis_access').all();
  assert.equal(stored.length, 1);
  assert.equal(stored[0].account_key, await accountKey(owner));
  assert.ok(!JSON.stringify(stored).includes(owner));
});

test('failed, cancelled and abandoned runs preserve the free analysis', async t => {
  const {call} = fixture(t);
  const a = {runId: crypto.randomUUID()}, b = {runId: crypto.randomUUID()};
  assert.equal((await call('complete', a)).status, 409);
  await call('start', a);
  assert.equal((await call('release', b)).released, false);
  assert.equal((await call('release', a)).released, true);
  assert.equal((await call('release', a)).released, false);
  await call('start', a);
  const afterLease = {now: initialTime + LEASE_MS};
  assert.equal((await call('complete', a, afterLease)).code, 'reservation_expired');
  assert.equal((await call('', {}, afterLease)).inProgress, false);
  assert.equal((await call('start', b, afterLease)).authorized, true);
  assert.equal((await call('release', a, afterLease)).released, false);
  assert.equal((await call('complete', b, afterLease)).completed, true);
});

test('test checkout is explicit, owner-only and separate from real subscription status', async t => {
  const {call, env} = fixture(t);
  const opts = {testOwner: true};
  assert.equal((await call('test-checkout', {}, opts)).status, 403);
  env.ACCESS_TEST_MODE = 'owner-private';
  assert.equal((await call('test-checkout', {})).status, 403);
  assert.equal((await call('test-checkout', {}, opts)).code, 'trial_available');
  const run = {runId: crypto.randomUUID()};
  await call('start', run, opts);
  await call('complete', run, opts);
  assert.equal((await call('', {}, opts)).checkoutMode, 'test');
  const unlocked = await call('test-checkout', {}, opts);
  assert.equal(unlocked.charged, false);
  assert.equal(unlocked.entitlement, 'paid-test');
  assert.equal((await call('start', {runId: crypto.randomUUID()}, opts)).authorized, true);
  assert.equal((await call()).entitlement, 'locked');
  env.ACCESS_TEST_OWNER_ID = owner;
  const live = {checkoutMode: 'razorpay', testOwner: false};
  assert.equal((await call('', {}, live)).entitlement, 'locked');
  assert.equal((await call('test-checkout', {}, live)).status, 403);
  env.ACCESS_BILLING_MODE = 'razorpay';
  assert.equal((await call('reset', {}, opts)).status, 403);
  delete env.ACCESS_BILLING_MODE;
  delete env.ACCESS_TEST_OWNER_ID;
  env.ACCESS_TEST_MODE = 'off';
  assert.equal((await call('', {}, opts)).entitlement, 'locked');
  assert.equal((await call('reset', {}, opts)).status, 403);
  env.ACCESS_TEST_MODE = 'owner-private';
  const billing = {active: true, validUntil: initialTime / 1000 + 86400};
  assert.equal((await call('reset', {}, {...opts, billing})).entitlement, 'paid');
  assert.equal((await call('', {}, opts)).freeRemaining, 1);
});

test('only current server-verified paid periods unlock a spent trial', async t => {
  const {call} = fixture(t);
  const run = {runId: crypto.randomUUID()};
  await call('start', run);
  await call('complete', run);
  const next = {runId: crypto.randomUUID()};
  for (const billing of [{active: true}, {active: false, validUntil: initialTime / 1000 + 100}, {active: true, validUntil: initialTime / 1000}]) {
    assert.equal((await call('start', next, {billing})).status, 402);
  }
  const verified = {checkoutMode: 'razorpay', billing: {active: true, validUntil: initialTime / 1000 + 86400}};
  const paid = await call('start', next, verified);
  assert.equal(paid.authorized, true);
  assert.equal(paid.entitlement, 'paid');
  assert.equal(paid.checkoutMode, 'razorpay');
  assert.equal((await call('complete', next, verified)).completed, true);
  assert.equal((await call('start', {runId: crypto.randomUUID()}, verified)).authorized, true);
});

test('access routes require an authenticated identity, same origin, and an opaque run ID', async t => {
  const {call, env} = fixture(t);
  assert.equal((await call('', {}, {user: ''})).status, 401);
  assert.equal((await call('start', {runId: crypto.randomUUID()}, {user: null})).status, 401);
  assert.equal((await call('start', {runId: crypto.randomUUID()}, {referer: 'https://unrelated.example'})).status, 403);
  for (const body of [{runId: 'customer@example.test'}, {runId: crypto.randomUUID(), rows: ['private']}, {testOwner: true}]) {
    assert.equal((await call('start', body)).status, 400);
  }
  assert.equal((await call('unknown')).status, 404);
  assert.equal((await call('start', {}, {method: 'GET'})).status, 405);
  assert.equal((await call()).inProgress, false);
  delete env.DB;
  assert.equal((await call('start', {runId: crypto.randomUUID()})).status, 503);
});
