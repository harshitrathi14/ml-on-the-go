import { copyFile, mkdir } from "node:fs/promises";
import { join, resolve } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

// The WASM-only bundle embeds its JavaScript loader. GPU and training builds
// are separate, much larger artifacts and the workbench does not request them.
export const onnxAssets = ["ort.wasm.bundle.min.mjs", "ort-wasm-simd-threaded.wasm"];

export async function prepareOnnxAssets(outputDirectory) {
  const packageDist = fileURLToPath(new URL("./node_modules/onnxruntime-web/dist/", import.meta.url));
  const output = join(outputDirectory, "vendor", "onnx");
  await mkdir(output, { recursive: true });
  for (const filename of onnxAssets) {
    await copyFile(join(packageDist, filename), join(output, filename));
  }
}

if (process.argv[1] && pathToFileURL(resolve(process.argv[1])).href === import.meta.url) {
  await prepareOnnxAssets(resolve(process.argv[2] || "dist"));
}
