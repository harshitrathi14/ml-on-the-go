"""Build the hosted Sites Worker and its downloadable personal edition."""
from pathlib import Path
from shutil import copyfile, rmtree
from subprocess import run
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parent
PUBLIC = (
    "workspace.css", "examples-ui.css", "results-ui.css", "hero-example.css", "hero-example.mjs",
    "index.html", "style.css", "app.mjs", "data.mjs", "demo.mjs", "model.mjs",
    "pipeline.worker.mjs", "report.mjs", "plan-ui.mjs", "access-ui.mjs", "insights.mjs", "onnx.mjs", "setup-guide.mjs", "schema.mjs",
    "setup-assistant.mjs", "setup-assistant-ui.mjs", "setup-site-tools.mjs", "report-site-tools.mjs", "drivers.mjs",
    "recommendation.mjs", "validation-guidance.mjs", "cohort-view.mjs", "quick-insights.mjs", "action-findings.mjs", "test-roc.mjs", "sales-patterns.mjs",
    "smart-insights.mjs", "prediction-intelligence.mjs", "intelligence-ui.mjs",
    "python-engine.mjs", "browser_pipeline.py", "workbook.mjs", "workbook.worker.mjs", "chat.mjs", "workbench-chat-ui.mjs", "examples.mjs",
    "normalize.mjs", "charts.mjs", "reasons.mjs", "session-store.mjs", "share-site-tools.mjs",
)
PERSONAL = PUBLIC + (
    "serve.mjs", "local-plan.mjs", "package.json", "package-lock.json", "README.md",
    "workbench.test.mjs", "local-plan.test.mjs", "definition.test.mjs", "schema.test.mjs", "prepare-onnx.mjs", "ONNX-NOTICES.txt",
    "setup-assistant.test.mjs", "setup-provider.test.mjs", "setup-site-tools.test.mjs", "report-site-tools.test.mjs", "drivers.test.mjs",
    "recommendation.test.mjs", "validation-guidance.test.mjs", "cohorts.test.mjs", "quick-insights.test.mjs", "action-findings.test.mjs", "test-roc.test.mjs", "sales-patterns.test.mjs",
    "smart-insights.test.mjs", "prediction-intelligence.test.mjs",
    "test_browser_pipeline.py", "workbook.test.mjs", "WORKBOOK-NOTICES.txt", "PYTHON-NOTICES.txt", "chat.test.mjs", "examples.test.mjs",
    "normalize.test.mjs", "plain-language.test.mjs", "reasons.test.mjs", "share-site-tools.test.mjs", "charts.test.mjs",
)

def build():
    dist = ROOT / "dist"
    if dist.is_dir():
        rmtree(dist)
    output = dist / "client"
    output.mkdir(parents=True)
    for name in PUBLIC:
        copyfile(ROOT / name, output / name)
    run(["node", str(ROOT / "prepare-onnx.mjs"), str(output)], check=True)
    copyfile(ROOT / "ONNX-NOTICES.txt", output / "vendor/onnx/NOTICES.txt")
    python_dir = output / "vendor/python"
    python_dir.mkdir(parents=True)
    for name in ("pyodide.mjs", "pyodide.asm.mjs", "pyodide.asm.wasm", "pyodide-lock.json"):
        copyfile(ROOT / "node_modules/pyodide" / name, python_dir / name)
    # The hosted Worker gzips each asset. Storing the stdlib entries lets its
    # outer compressor share a dictionary across modules while keeping them all.
    with ZipFile(ROOT / "node_modules/pyodide/python_stdlib.zip") as source, ZipFile(python_dir / "python_stdlib.zip", "w") as target:
        for entry in source.infolist():
            target.writestr(ZipInfo(entry.filename, entry.date_time), source.read(entry), compress_type=ZIP_STORED)
    copyfile(ROOT / "PYTHON-NOTICES.txt", python_dir / "NOTICES.txt")
    workbook_dir = output / "vendor/workbook"
    workbook_dir.mkdir(parents=True)
    copyfile(ROOT / "node_modules/read-excel-file/bundle/read-excel-file.min.js", workbook_dir / "read-excel-file.min.js")
    copyfile(ROOT / "WORKBOOK-NOTICES.txt", workbook_dir / "NOTICES.txt")
    with ZipFile(output / "local-edition.zip", "w") as archive:
        for name in PERSONAL:
            entry = ZipInfo("ml-on-the-go-v2/" + name)
            archive.writestr(entry, (ROOT / name).read_bytes(), compress_type=ZIP_DEFLATED)

    run(["node", str(ROOT / "bundle-hosted.mjs")], check=True)
    (dist / ".openai").mkdir()
    copyfile(ROOT / ".openai/hosting.json", dist / ".openai/hosting.json")

if __name__ == "__main__":
    build()
