// Turns the engine's per-row attributions into sentences a person can act on.
const cell = value => String(value ?? "").trim();
const readable = name => String(name).replace(/([a-z])([A-Z])/g, "$1 $2").replace(/[_-]+/g, " ").trim();
const compact = new Intl.NumberFormat("en", { maximumSignificantDigits: 3 });
const clip = text => text.length > 40 ? text.slice(0, 39) + "…" : text;

export function reasonText(model, row, index) {
  const name = model.features[index], spec = model.preprocessing?.[index];
  if (typeof name !== "string" || !spec) return "";
  const label = readable(name), value = cell(row[name]);
  if (!value) return label + " is blank";
  if (spec.kind === "numeric") {
    const usual = spec.mean * spec.magnitude;
    const number = Number(value);
    return Number.isFinite(number) && Number.isFinite(usual) ?
      label + " is " + compact.format(number) + " (usually about " + compact.format(usual) + ")" : label + " is " + clip(value);
  }
  return spec.categories.includes(value) ? label + " is " + clip(value) : label + " is " + clip(value) + " (not seen before)";
}

// One short line per row: the inputs that pushed its estimate up the most.
export function describeReasons(model, row, found) {
  if (!Array.isArray(found)) return "";
  return found.map(([index]) => reasonText(model, row, index)).filter(Boolean).join("; ");
}
