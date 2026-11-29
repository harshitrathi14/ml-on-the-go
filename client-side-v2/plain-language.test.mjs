// The first screen of every tab must read like everyday language. Machine learning terms are
// allowed only behind a section a visitor chooses to open.
import test from "node:test";
import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";

const jargon = /\b(auc|gini|roc|f1|precision|recall|threshold|algorithms?|features?|training|trained|models?|classifier|hold-?out|held-out|out-of-time|seed|probabilit\w*|positives?|negatives?|target|cohort|drift|datasets?|scor(?:e|es|ing|ed)|logistic|forest|boosting|psi|csi|brier|batch|labell?ed|validation|regression|onnx)\b/i;
const empty = new Set(["input", "br", "img", "link", "meta", "hr"]);

// Text a visitor can see before opening anything: everything outside <details>, plus the
// label of each top-level <details>.
function everydayText(html) {
  const body = html.slice(html.indexOf("<body"), html.indexOf("<script"));
  const found = [], stack = [];
  for (const [, closing, tag, , text] of body.matchAll(/<(\/?)([a-z0-9]+)((?:"[^"]*"|[^>])*)>|([^<]+)/gi)) {
    if (text !== undefined) {
      const details = stack.filter(name => name === "details").length, inSummary = stack.includes("summary");
      const words = text.replace(/\s+/g, " ").trim();
      if (words && (details === 0 || details === 1 && inSummary)) found.push(words);
    } else if (closing) {
      const at = stack.lastIndexOf(tag.toLowerCase());
      if (at >= 0) stack.length = at;
    } else if (!empty.has(tag.toLowerCase())) stack.push(tag.toLowerCase());
  }
  return found;
}

test("the first screen of every tab avoids machine learning terms", async () => {
  const lines = everydayText(await readFile(new URL("./index.html", import.meta.url), "utf8"));
  assert.ok(lines.length > 40);
  assert.ok(lines.includes("Look for warning signs"));
  const leaked = lines.filter(line => !/^For experts:/.test(line) && line !== "ML on the Go" && jargon.test(line));
  assert.deepEqual(leaked, []);
});

test("messages shown while a check runs and when it finishes stay in everyday words", async () => {
  const { plainValidation } = await import("./validation-guidance.mjs");
  const metrics = part => ({count: part, auc: .8, confusion: {tp: 14, fn: 12, fp: 5, tn: part - 31}});
  const plain = plainValidation({target: "paid_late", positiveLabel: "Yes", metrics: {train: metrics(252), test: metrics(84)}}, null, null, 3);
  const shown = [plain.headline, plain.intro, plain.versusGuessing, plain.workedOut, plain.usefulness, plain.next, ...plain.counts.flatMap(c => [c.label, c.detail])];
  assert.deepEqual(shown.filter(line => jargon.test(line)), []);
  assert.match(plain.workedOut, /studied 252 of your past entries/);
  assert.match(plain.workedOut, /84 other past entries it had not seen/);
  assert.match(plain.workedOut, /Three ways of learning/);
  assert.match(plain.versusGuessing, /flagged 19 of these 84 entries and 14 were real events\. Picking 19 at random would be expected to find about 5\.9\.$/);
});
