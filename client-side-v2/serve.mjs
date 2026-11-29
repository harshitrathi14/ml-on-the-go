// Personal app server; publishing only the static assets keeps local sign-in off hosted deployments.
import { randomBytes } from "node:crypto";
import { readFile } from "node:fs/promises";
import { createServer } from "node:http";
import { homedir } from "node:os";
import { dirname, extname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { createPlanService, PlanError } from "./local-plan.mjs";

const appDirectory = dirname(fileURLToPath(import.meta.url));
const assets = ["index.html", "style.css", "app.mjs", "insights.mjs", "pipeline.worker.mjs", "report.mjs",
  "workspace.css", "examples-ui.css", "results-ui.css", "hero-example.css", "hero-example.mjs",
  "demo.mjs", "model.mjs", "data.mjs", "onnx.mjs", "plan-ui.mjs", "access-ui.mjs", "setup-guide.mjs", "schema.mjs",
  "setup-assistant.mjs", "setup-assistant-ui.mjs", "setup-site-tools.mjs", "report-site-tools.mjs", "drivers.mjs",
  "recommendation.mjs", "validation-guidance.mjs", "cohort-view.mjs", "quick-insights.mjs", "action-findings.mjs", "test-roc.mjs", "sales-patterns.mjs", "smart-insights.mjs", "prediction-intelligence.mjs", "intelligence-ui.mjs", "workbook.mjs",
  "python-engine.mjs", "browser_pipeline.py", "workbook.worker.mjs", "chat.mjs", "workbench-chat-ui.mjs", "examples.mjs",
  "normalize.mjs", "charts.mjs", "reasons.mjs", "session-store.mjs", "share-site-tools.mjs"];
const vendorAssets = new Map(["ort.wasm.bundle.min.mjs", "ort-wasm-simd-threaded.wasm"].map(name =>
  ["vendor/onnx/" + name, "node_modules/onnxruntime-web/dist/" + name]));
for (const name of ["pyodide.mjs", "pyodide.asm.mjs", "pyodide.asm.wasm", "pyodide-lock.json", "python_stdlib.zip"]) {
  vendorAssets.set("vendor/python/" + name, "node_modules/pyodide/" + name);
}
vendorAssets.set("vendor/workbook/read-excel-file.min.js", "node_modules/read-excel-file/bundle/read-excel-file.min.js");
vendorAssets.set("vendor/workbook/NOTICES.txt", "WORKBOOK-NOTICES.txt");
vendorAssets.set("vendor/python/NOTICES.txt", "PYTHON-NOTICES.txt");
const mime = { ".html": "text/html; charset=utf-8", ".css": "text/css; charset=utf-8",
  ".mjs": "text/javascript; charset=utf-8", ".js": "text/javascript; charset=utf-8",
  ".py": "text/plain; charset=utf-8", ".txt": "text/plain; charset=utf-8", ".json": "application/json", ".zip": "application/zip",
  ".wasm": "application/wasm", ".svg": "image/svg+xml", ".png": "image/png" };
const cookieId = /^[A-Za-z0-9_-]{43}$/;

function json(res, status, body) {
  res.writeHead(status, { "Content-Type": "application/json; charset=utf-8" });
  res.end(JSON.stringify(body));
}
function plain(res, status, text) {
  res.writeHead(status, { "Content-Type": "text/plain; charset=utf-8" });
  res.end(text);
}

async function readParameters(req) {
  if (req.headers["content-type"]?.split(";")[0].trim().toLowerCase() !== "application/json") {
    throw new PlanError(415, "Send a JSON object for this action.");
  }
  const chunks = [];
  let bytes = 0;
  for await (const chunk of req) {
    bytes += chunk.length;
    if (bytes > 260_000) throw new PlanError(413, "The request is too large.");
    chunks.push(chunk);
  }
  try {
    const obj = JSON.parse(Buffer.concat(chunks).toString("utf8") || "{}");
    if (obj && typeof obj === "object" && !Array.isArray(obj)) return obj;
  } catch { /* Report one validation error for any invalid request body. */ }
  throw new PlanError(400, "Expected a JSON object.");
}

export function createWorkbenchServer({ directory = join(homedir(), ".config", "ml-on-the-go", "plan-v2"),
  fetchImpl = fetch, publicFiles = [] } = {}) {
  const plan = createPlanService({ directory, fetchImpl });
  const publicPaths = new Set([...assets, ...publicFiles, ...vendorAssets.keys()]);
  return createServer(async (req, res) => {
    res.setHeader("X-Content-Type-Options", "nosniff");
    res.setHeader("X-Frame-Options", "DENY");
    res.setHeader("Referrer-Policy", "no-referrer");
    res.setHeader("Cache-Control", "no-store");
    const port = req.socket.localPort;
    const host = "127.0.0.1:" + port;
    const origin = "http://" + host;
    if (req.headers.host === "localhost:" + port && req.url === "/" && req.method === "GET") {
      res.writeHead(302, { Location: origin + "/" });
      res.end();
      return;
    }
    if (req.headers.host !== host || req.socket.remoteAddress !== "127.0.0.1") {
      return plain(res, 403, "Use the printed 127.0.0.1 workbench URL.");
    }
    let callback = false;
    try {
      const url = new URL(req.url, origin);
      if (url.origin !== origin) throw new PlanError(400, "Invalid request URL.");
      const path = url.pathname;
      if (!path.startsWith("/api/plan/")) {
        if (req.method !== "HEAD" && req.method !== "GET") return plain(res, 405, "Method not allowed.");
        const name = path === "/" ? "index.html" : path.slice(1);
        if (!publicPaths.has(name)) return plain(res, 404, "File not found.");
        let data;
        try { data = await readFile(join(appDirectory, vendorAssets.get(name) || name)); }
        catch (error) { if (error.code === "ENOENT") return plain(res, 404, "File not found."); throw error; }
        res.setHeader("Content-Type", mime[extname(name)] || "application/octet-stream");
        res.setHeader("Content-Length", data.length);
        return res.end(req.method === "HEAD" ? undefined : data);
      }
      callback = path === "/api/plan/callback" && req.method === "GET";
      const read = req.method === "GET";
      if (!callback && (req.headers.origin && req.headers.origin !== origin || req.headers["sec-fetch-site"] === "cross-site"
        || !read && req.headers.origin !== origin)) {
        throw new PlanError(403, "Open the workbench on this computer to use ChatGPT sign-in.");
      }
      const route = req.method + " " + path.slice("/api/plan/".length);
      if (route === "GET done") {
        return plain(res, 200, "Sign-in finished. Close this tab and return to the ML on the Go workbench.");
      }
      const cookieName = "mlotg_plan_" + port;
      const entry = req.headers.cookie?.split(";").map(item => item.trim()).find(item => item.startsWith(cookieName + "="));
      let key = entry?.slice(cookieName.length + 1);
      if (!key || !cookieId.test(key)) key = null;
      if (!key && route === "POST signin") {
        key = randomBytes(32).toString("base64url");
        res.setHeader("Set-Cookie", cookieName + "=" + key + "; HttpOnly; SameSite=Lax; Path=/api/plan/; Max-Age=2592000");
      }
      const session = key ? await plan.sessionFor(key, port) : null;
      if (route === "GET status") return json(res, 200, plan.status(session));
      if (!session) throw new PlanError(401, "Start sign-in from this browser’s workbench first.");
      if (callback) {
        await plan.exclusive(session, () => plan.callback(session, url.searchParams));
        res.writeHead(303, { Location: "/api/plan/done" });
        return res.end();
      }
      const handlers = { "POST signin": plan.signin, "GET models": plan.models, "POST logout": plan.logout, "POST infer": plan.infer };
      if (!Object.hasOwn(handlers, route)) throw new PlanError(404, "Unknown plan route.");
      const params = read ? {} : await readParameters(req);
      const value = await plan.exclusive(session, () => route === "POST signin" ? plan.signin(session, origin, params) : handlers[route](session, params));
      json(res, 200, value);
    } catch (error) {
      const known = error instanceof PlanError;
      const status = known ? error.status : 502;
      const message = known ? error.message : "The local service could not finish this request. Check your connection and try again.";
      if (callback) return plain(res, status, message + " Return to the workbench to try again.");
      json(res, status, { error: message, code: known ? error.code : "", requestId: known ? error.requestId : "" });
    }
  });
}

if (process.argv[1] && resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  const port = Number(process.env.PORT ?? 5173);
  if (!Number.isInteger(port) || port < 1 || port > 65535) throw new Error("PORT must be an integer from 1 to 65535.");
  const server = createWorkbenchServer();
  server.on("error", error => {
    console.error(error.code === "EADDRINUSE" ? `Port ${port} is in use. Set PORT to an available port and try again.` : "Could not start the local workbench.");
    process.exitCode = 1;
  });
  server.listen(port, "127.0.0.1", () => console.log(`ML on the Go is running at http://127.0.0.1:${port}/`));
}
