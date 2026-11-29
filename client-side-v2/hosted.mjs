// Sites Dispatch authenticates visitors and supplies the per-Site identity headers.
// User datasets, model files and predictions have no hosted API.
import { accountKey, handleAccess } from "./access.mjs";
import { hasRazorpayConfig, planOffer, startCheckout, refreshSubscription, cachedSubscription, PaymentError } from "./payments.mjs";
import { assets } from "workbench:assets";

const json = (body, status = 200) => Response.json(body, { status, headers: { "Cache-Control": "no-store" } });

async function accessRoute(req, env, path) {
  const id = req.headers.get("oai-authenticated-user-id");
  if (!id) return json({ error: "Sign in with ChatGPT to open your workbench.", code: "sign_in_required" }, 401);
  if (req.method === "POST" && req.headers.get("origin") !== new URL(req.url).origin) return json({ error: "Open checkout from your workbench." }, 403);
  const testOwner = Boolean(env.ACCESS_TEST_OWNER_EMAIL && req.headers.get("oai-authenticated-user-email")?.toLowerCase() === env.ACCESS_TEST_OWNER_EMAIL.toLowerCase());
  const live = hasRazorpayConfig(env);
  if (["/api/access/offer", "/api/access/checkout", "/api/access/refresh"].includes(path)) {
    if (!live) return json({ error: "Live billing is not enabled." }, 409);
    if (path.endsWith("/offer")) return req.method === "GET" ? json(await planOffer(env)) : json({error:"Use GET for the plan offer."},405);
    if (req.method !== "POST" || !req.headers.get("content-type")?.startsWith("application/json")) return json({ error: "Use a workbench checkout action." }, 405);
    const body = await req.json().catch(() => null);
    if (!body || Array.isArray(body) || typeof body !== "object" || Object.keys(body).length) return json({ error: "Expected an empty checkout request." }, 400);
    const key = await accountKey(id);
    return json(await (path.endsWith("/checkout") ? startCheckout(env, key) : refreshSubscription(env, key)));
  }
  let billing = null;
  if (live) {
    const key = await accountKey(id);
    billing = path === "/api/access/start" ? await refreshSubscription(env, key) : await cachedSubscription(env, key);
  }
  return handleAccess(req, env, id, { testOwner: !live && testOwner, billing, checkoutMode: live ? "razorpay" : undefined });
}

export default {
  async fetch(request, env) {
    const url = new URL(request.url), path = url.pathname;
    if (path === "/api/access" || path.startsWith("/api/access/")) {
      try { return await accessRoute(request, env, path); }
      catch (e) {
        if (e instanceof PaymentError) return json({ error: e.message }, e.status);
        return json({ error: "Account access is temporarily unavailable. Please retry." }, 503);
      }
    }
    if (!["GET", "HEAD"].includes(request.method)) return new Response("Method not allowed.", { status: 405 });
    const asset = assets[path === "/" ? "/index.html" : path];
    if (!asset || !Array.isArray(asset)) return new Response("File not found.", { status: 404 });
    const [type, packed] = asset;
    const headers = { "Content-Type": type, "X-Content-Type-Options": "nosniff", "Referrer-Policy": "no-referrer", "Cache-Control": "private, no-cache" };
    if (request.method === "HEAD") return new Response(null, { headers });
    const decoded = atob(packed);
    const bytes = new Uint8Array(decoded.length);
    for (let i = 0; i < decoded.length; i++) bytes[i] = decoded.charCodeAt(i);
    const body = new Blob([bytes]).stream().pipeThrough(new DecompressionStream("gzip"));
    return new Response(body, { headers });
  }
};
