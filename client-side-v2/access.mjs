// The host supplies a verified account ID and any billing entitlement. Browser bodies only carry a run UUID.
export const LEASE_MS = 30 * 60 * 1000;
const BASE = '/api/access';
const UUID = /^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$/i;
const READ = 'SELECT completed_run, reserved_run, lease_until, test_paid FROM analysis_access WHERE account_key = ?';

export async function accountKey(userId) {
  const bytes = new TextEncoder().encode('ml-on-the-go:access:v1:' + userId);
  const digest = await crypto.subtle.digest('SHA-256', bytes);
  return Array.from(new Uint8Array(digest), byte => byte.toString(16).padStart(2, '0')).join('');
}

function json(status, body) {
  return new Response(JSON.stringify(body), {status, headers: {
    'Content-Type': 'application/json; charset=utf-8', 'Cache-Control': 'private, no-store',
    'X-Content-Type-Options': 'nosniff', 'Vary': 'Cookie, Authorization',
  }});
}

function error(status, code, message, state = {}) {
  return json(status, {...state, error: message, code});
}

async function payload(request) {
  if (request.headers.get('content-type')?.split(';')[0].trim().toLowerCase() !== 'application/json' ||
      Number(request.headers.get('content-length')) > 512 || !request.body) return null;
  const reader = request.body.getReader();
  let bytes = 0, text = '';
  const decoder = new TextDecoder();
  try {
    for (;;) {
      const {value, done} = await reader.read();
      if (done) break;
      bytes += value.byteLength;
      if (bytes > 512) { await reader.cancel(); return null; }
      text += decoder.decode(value, {stream: true});
    }
    const obj = JSON.parse(text + decoder.decode());
    return obj && typeof obj === 'object' && !Array.isArray(obj) ? obj : null;
  } catch {
    return null;
  } finally {
    reader.releaseLock();
  }
}

function statusOf(row, context) {
  const {now, testOwner, paid, checkoutMode} = context;
  const trial = !row?.completed_run;
  const testPaid = testOwner && row?.test_paid === 1;
  const entitled = paid || testPaid;
  const inProgress = !entitled && trial && Boolean(row?.reserved_run) && row.lease_until > now;
  return {
    authenticated: true, entitlement: paid ? 'paid' : testPaid ? 'paid-test' : trial ? 'free' : 'locked',
    freeRemaining: Number(trial), hasAccess: Boolean(entitled || trial), inProgress,
    leaseExpiresAt: inProgress ? row.lease_until : null, testCheckoutEnabled: testOwner, checkoutMode,
  };
}

async function mutateAndRead(db, sql, args, key) {
  // D1 runs the conditional write and its resulting state together in a single transaction.
  const [change, read] = await db.batch([db.prepare(sql).bind(...args), db.prepare(READ).bind(key)]);
  return {row: read.results[0], changed: change.meta.changes > 0};
}

async function perform(db, key, route, run, ctx) {
  const {now, testOwner, paid} = ctx;
  const isPaid = state => ['paid', 'paid-test'].includes(state.entitlement);
  const read = () => db.prepare(READ).bind(key).first();
  const locked = state => error(402, 'payment_required', 'The free analysis has been used. Choose access to run another.', state);
  if (route === '') return json(200, statusOf(await read(), ctx));

  if (route === 'reset') {
    await db.prepare('DELETE FROM analysis_access WHERE account_key = ?').bind(key).run();
    return json(200, {...statusOf(null, ctx), reset: true});
  }
  if (route === 'test-checkout') {
    const {row} = await mutateAndRead(db,
      'UPDATE analysis_access SET test_paid = 1 WHERE account_key = ? AND completed_run IS NOT NULL',
      [key], key);
    const state = statusOf(row, ctx);
    if (!isPaid(state)) return error(409, 'trial_available', 'Use the free analysis before testing checkout.', state);
    return json(200, {...state, charged: false});
  }
  if (paid) {
    const state = statusOf(await read(), ctx);
    return json(200, {...state, [route === 'start' ? 'authorized' : route === 'complete' ? 'completed' : 'released']: true});
  }

  if (route === 'start') {
    const {row} = await mutateAndRead(db,
      'INSERT INTO analysis_access (account_key, reserved_run, lease_until) VALUES (?, ?, ?) ' +
      'ON CONFLICT(account_key) DO UPDATE SET reserved_run = excluded.reserved_run, lease_until = excluded.lease_until ' +
      'WHERE completed_run IS NULL AND (reserved_run IS NULL OR lease_until <= ?) AND (test_paid = 0 OR ? = 0)',
      [key, run, now + LEASE_MS, now, Number(testOwner)], key);
    const state = statusOf(row, ctx);
    if (isPaid(state) || row.reserved_run === run && state.inProgress) return json(200, {...state, authorized: true});
    if (row.completed_run === run) return json(200, {...state, authorized: false, completed: true});
    if (!state.freeRemaining) return locked(state);
    return error(409, 'analysis_in_progress', 'A free analysis is already running on this account.', state);
  }
  if (route === 'complete') {
    const {row} = await mutateAndRead(db,
      'UPDATE analysis_access SET completed_run = ?, reserved_run = NULL, lease_until = NULL ' +
      'WHERE account_key = ? AND completed_run IS NULL AND reserved_run = ? AND lease_until > ? AND (test_paid = 0 OR ? = 0)',
      [run, key, run, now, Number(testOwner)], key);
    const state = statusOf(row, ctx);
    if (isPaid(state) || row?.completed_run === run) return json(200, {...state, completed: true});
    if (!state.freeRemaining) return locked(state);
    return error(409, 'reservation_expired', 'This run has no active reservation. Start a new analysis.', state);
  }
  const {row, changed} = await mutateAndRead(db,
    'UPDATE analysis_access SET reserved_run = NULL, lease_until = NULL WHERE account_key = ? AND reserved_run = ?',
    [key, run], key);
  return json(200, {...statusOf(row, ctx), released: changed});
}

export async function handleAccess(request, env, userId, options = {}) {
  if (typeof userId !== 'string' || !userId.trim() || userId.length > 1024) {
    return error(401, 'authentication_required', 'Sign in to use an analysis.', {authenticated: false});
  }
  const url = new URL(request.url);
  const route = url.pathname === BASE ? '' : url.pathname.startsWith(BASE + '/') ? url.pathname.slice(BASE.length + 1) : null;
  if (!['', 'start', 'complete', 'release', 'test-checkout', 'reset'].includes(route)) {
    return error(404, 'not_found', 'Unknown access action.');
  }
  if (request.method !== (route ? 'POST' : 'GET')) return error(405, 'method_not_allowed', 'Unsupported access method.');
  const testOwner = options.checkoutMode !== 'razorpay' && env.ACCESS_BILLING_MODE !== 'razorpay' && env.ACCESS_TEST_MODE === 'owner-private' &&
    (options.testOwner === true || Boolean(env.ACCESS_TEST_OWNER_ID && env.ACCESS_TEST_OWNER_ID === userId));
  if (['test-checkout', 'reset'].includes(route) && !testOwner) {
    return error(403, 'test_access_disabled', 'This test action is available only to the private test owner.');
  }

  let run;
  if (route) {
    if (request.headers.get('origin') !== url.origin || request.headers.get('sec-fetch-site') === 'cross-site') {
      return error(403, 'invalid_origin', 'Open this site to change its analysis access.');
    }
    const body = await payload(request);
    const isRun = ['start', 'complete', 'release'].includes(route);
    if (!body || Object.keys(body).length !== Number(isRun) ||
        (isRun && (typeof body.runId !== 'string' || !UUID.test(body.runId)))) {
      return error(400, 'invalid_request', isRun ? 'Send a single random UUID as runId.' : 'Send an empty JSON object.');
    }
    run = body.runId?.toLowerCase();
  }

  const binding = env.DB ?? env.ACCESS_DB;
  if (!binding) return error(503, 'access_unavailable', 'Account access storage is unavailable. Try again shortly.');
  const now = options.now ?? Date.now();
  const billing = options.billing;
  // A cached activation requires a provider-verified, still-current end to the paid period.
  const paid = billing?.active === true && Number.isSafeInteger(billing.validUntil) && billing.validUntil > Math.floor(now / 1000);
  const checkoutMode = options.checkoutMode === 'razorpay' ? 'razorpay' : testOwner ? 'test' : 'unavailable';
  try {
    const db = binding.withSession?.('first-primary') ?? binding;
    return await perform(db, await accountKey(userId), route, run, {now, testOwner, paid, checkoutMode});
  } catch {
    return error(503, 'access_unavailable', 'Account access could not be confirmed. Retry the same run.');
  }
}
