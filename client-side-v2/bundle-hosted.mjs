// Produce the single Worker module accepted by Sites, including same-origin browser assets.
import { build } from "esbuild";
import { readFile, readdir, mkdir } from "node:fs/promises";
import { gzipSync } from "node:zlib";
import path from "node:path";
import { fileURLToPath } from "node:url";

const root = path.dirname(fileURLToPath(import.meta.url));
const browser = path.join(root, "dist/client");
const types = { ".mjs": "text/javascript", ".js": "text/javascript", ".json": "application/json", ".py": "text/plain; charset=utf-8", ".css": "text/css", ".html": "text/html; charset=utf-8", ".zip": "application/zip", ".wasm": "application/wasm", ".txt": "text/plain; charset=utf-8" };
async function collect(directory, result) {
  for (const entry of await readdir(directory, { withFileTypes: true })) {
    const full = path.join(directory, entry.name);
    if (entry.isDirectory()) { await collect(full, result); continue; }
    const type = types[path.extname(entry.name)];
    if (!type || !entry.isFile()) throw new Error("Unexpected build asset: " + entry.name);
    result["/" + path.relative(browser, full).split(path.sep).join("/")] = [type, gzipSync(await readFile(full), { level: 9 }).toString("base64")];
  }
  return result;
}

const assets = await collect(browser, {});
await mkdir(path.join(root, "dist/server"), { recursive: true });
await build({
  absWorkingDir: root, entryPoints: ["hosted.mjs"], outfile: "dist/server/index.js",
  bundle: true, format: "esm", target: "es2022", platform: "browser",
  plugins: [{ name: "workbench-assets", setup(builder) {
    builder.onResolve({ filter: /^workbench:assets$/ }, () => ({ path: "browser", namespace: "assets" }));
    builder.onLoad({ filter: /.*/, namespace: "assets" }, () => ({ contents: "export const assets=" + JSON.stringify(assets) }));
  } }],
});
