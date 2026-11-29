// Reads spreadsheets the way people keep them: amounts with currency signs and
// thousands separators, everyday date styles, and answers typed with mixed case.
// Every change is reported so the visitor can see what was read differently.
const cell = value => String(value ?? "").trim();
const plainNumber = /^[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?$/;
const isoDate = /^\d{4}-\d{2}-\d{2}(?:[T ]\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?(?:Z|[+-]\d{2}:\d{2})?)?$/i;
const blankToken = /^(?:n\/?a|nil|null|none|-+|—|\?+)$/i;
const unitBefore = /^(?:rs\.?|inr|usd|eur|gbp|aed|[₹$€£¥])\s*/i;
const unitAfter = /\s*(?:rs\.?|inr|usd|eur|gbp|aed|[₹$€£¥]|\/-)$/i;
const monthNames = ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"];
const MAX_LABEL_GROUPS = 50;
const MAX_ANSWERS = 12;

export const foldLabel = value => cell(value).replace(/\s+/g, " ").toLowerCase();

// Returns a plain decimal string, or null when the text is not an amount.
export function looseNumber(value) {
  let text = cell(value);
  if (!text) return null;
  if (plainNumber.test(text)) return text;
  let negative = false;
  if (/^\(.+\)$/.test(text)) { negative = true; text = text.slice(1, -1).trim(); }
  const sign = () => {
    if (/^[-−]/.test(text)) { negative = !negative; text = text.slice(1).trim(); }
    else if (text.startsWith("+")) text = text.slice(1).trim();
  };
  sign();
  text = text.replace(unitBefore, "").replace(unitAfter, "").trim();
  sign();
  if (text.endsWith("%")) text = text.slice(0, -1).trim();
  if (/^\d{1,3}(?:,\d{3})+(?:\.\d+)?$/.test(text) || /^\d{1,2}(?:,\d{2})+,\d{3}(?:\.\d+)?$/.test(text)) text = text.replace(/,/g, "");
  else if (/^\d{1,3}(?: \d{3})+(?:\.\d+)?$/.test(text)) text = text.replace(/ /g, "");
  if (!/^(?:\d+\.?\d*|\.\d+)$/.test(text)) return null;
  return (negative && Number(text) !== 0 ? "-" : "") + text;
}

function clock(hour, minute, second, meridiem) {
  let h = Number(hour);
  if (meridiem) {
    if (h < 1 || h > 12) return null;
    h = h % 12 + (/p/i.test(meridiem) ? 12 : 0);
  }
  if (h > 23 || Number(minute) > 59 || Number(second || 0) > 59) return null;
  return "T" + String(h).padStart(2, "0") + ":" + minute + ":" + (second || "00");
}
const fullYear = text => text.length === 4 ? Number(text) : text.length === 2 ? (Number(text) < 70 ? 2000 : 1900) + Number(text) : NaN;
const timePart = "(?:[ T]+(\\d{1,2}):(\\d{2})(?::(\\d{2}))?\\s*([ap]\\.?m\\.?)?)?";
const numericDate = new RegExp("^(\\d{1,4})([/.\\-])(\\d{1,2})\\2(\\d{1,4})" + timePart + "$", "i");
const dayMonthName = new RegExp("^(\\d{1,2})(?:st|nd|rd|th)?[ \\-/.]([a-z]{3,9})\\.?[ \\-/.,]+(\\d{2}|\\d{4})" + timePart + "$", "i");
const monthNameDay = new RegExp("^([a-z]{3,9})\\.?[ \\-]+(\\d{1,2})(?:st|nd|rd|th)?,?[ \\-]+(\\d{4})" + timePart + "$", "i");
const monthNumber = name => {
  const index = monthNames.indexOf(name.slice(0, 3).toLowerCase());
  const full = ["january", "february", "march", "april", "may", "june", "july", "august", "september", "october", "november", "december"][index];
  return index >= 0 && (name.length === 3 || name.toLowerCase() === full || name.toLowerCase() === "sept") ? index + 1 : NaN;
};

// A parsed date keeps the two leading parts apart until the column decides their order.
function looseDate(value) {
  const text = cell(value);
  let match = numericDate.exec(text);
  if (match) {
    const [, a, , b, c, h, mi, s, ap] = match;
    const time = h === undefined ? "" : clock(h, mi, s, ap);
    if (time === null) return null;
    if (a.length === 4) return {year: Number(a), month: Number(b), day: Number(c), time};
    if (a.length > 2 || !Number.isFinite(fullYear(c))) return null;
    return {year: fullYear(c), first: Number(a), second: Number(b), time};
  }
  match = dayMonthName.exec(text);
  if (match) {
    const time = match[4] === undefined ? "" : clock(match[4], match[5], match[6], match[7]);
    return time === null ? null : {year: fullYear(match[3]), month: monthNumber(match[2]), day: Number(match[1]), time};
  }
  match = monthNameDay.exec(text);
  if (match) {
    const time = match[4] === undefined ? "" : clock(match[4], match[5], match[6], match[7]);
    return time === null ? null : {year: Number(match[3]), month: monthNumber(match[1]), day: Number(match[2]), time};
  }
  return null;
}

function isoText({year, month, day, time}) {
  if (![year, month, day].every(Number.isInteger) || month < 1 || month > 12 || day < 1) return null;
  const stamp = new Date(Date.UTC(year, month - 1, day));
  if (stamp.getUTCFullYear() !== year || stamp.getUTCMonth() !== month - 1 || stamp.getUTCDate() !== day) return null;
  return String(year).padStart(4, "0") + "-" + String(month).padStart(2, "0") + "-" + String(day).padStart(2, "0") + (time || "");
}

function numberColumn(values) {
  let numbers = 0, changed = 0, blanks = 0;
  const out = values.map(text => {
    if (!text) return text;
    const number = looseNumber(text);
    if (number !== null) { numbers++; if (number !== text) changed++; return number; }
    if (blankToken.test(text)) { blanks++; return ""; }
    return null;
  });
  if (!numbers || !(changed + blanks) || out.includes(null)) return null;
  return {values: out, changed, blanks};
}

function dateColumn(values, dayFirst) {
  const parsed = [];
  let loose = 0, dayLeads = false, monthLeads = false, undecided = false;
  for (const text of values) {
    if (!text || isoDate.test(text)) { parsed.push(null); continue; }
    const date = looseDate(text);
    if (!date) return null;
    loose++;
    if (date.first !== undefined) {
      undecided = true;
      if (date.first > 12) dayLeads = true;
      if (date.second > 12) monthLeads = true;
    }
    parsed.push(date);
  }
  if (!loose || dayLeads && monthLeads) return null;
  const ambiguous = undecided && !dayLeads && !monthLeads;
  const useDayFirst = dayLeads || !monthLeads && dayFirst;
  const out = [];
  for (const [i, date] of parsed.entries()) {
    if (!date) { out.push(values[i]); continue; }
    const text = isoText(date.first === undefined ? date :
      {year: date.year, month: useDayFirst ? date.second : date.first, day: useDayFirst ? date.first : date.second, time: date.time});
    if (!text) return null;
    out.push(text);
  }
  return {values: out, changed: loose, ambiguous, dayFirst: undecided ? useDayFirst : null};
}

function labelColumn(values) {
  const groups = new Map();
  for (const text of values) {
    if (!text) continue;
    const key = foldLabel(text);
    if (!groups.has(key)) {
      if (groups.size === MAX_LABEL_GROUPS) return null;
      groups.set(key, new Map());
    }
    const spellings = groups.get(key);
    spellings.set(text, (spellings.get(text) || 0) + 1);
  }
  const chosen = new Map();
  let merged = 0, example = null;
  for (const [key, spellings] of groups) {
    if (spellings.size === 1) continue;
    example ??= [...spellings.keys()].slice(0, 2);
    let best = "", count = 0;
    for (const [text, n] of spellings) if (n > count) { best = text; count = n; }
    chosen.set(key, best.replace(/\s+/g, " "));
    merged++;
  }
  if (!merged) return null;
  let changed = 0;
  const out = values.map(text => {
    const replacement = text && chosen.get(foldLabel(text));
    if (replacement === undefined || replacement === "" || replacement === text) return text;
    changed++;
    return replacement;
  });
  return {values: out, changed, merged, example};
}

const plural = (count, word) => count.toLocaleString("en") + " " + word + (count === 1 ? "" : "s");
const entries = count => count.toLocaleString("en") + (count === 1 ? " entry" : " entries");

export function cleanDataset(dataset, {dayFirst = true} = {}) {
  const {columns, rows} = dataset;
  const notes = [], replaced = new Map();
  for (const name of columns) {
    const values = rows.map(row => cell(row[name]));
    const number = numberColumn(values);
    if (number) {
      replaced.set(name, number.values);
      notes.push({column: name, kind: "number", text: "“" + name + "” is read as numbers" +
        (number.changed ? " after removing currency signs, separators or % from " + entries(number.changed) : "") +
        (number.blanks ? (number.changed ? ", and " : " with ") + plural(number.blanks, "placeholder") + " such as N/A treated as blank" : "") + "."});
      continue;
    }
    const date = dateColumn(values, dayFirst);
    if (date) {
      replaced.set(name, date.values);
      const order = date.dayFirst === null ? "" : date.dayFirst ? ", day/month/year" : ", month/day/year";
      notes.push({column: name, kind: "date", ambiguous: date.ambiguous, dayFirst: date.dayFirst,
        text: "“" + name + "” is read as dates" + order + "." +
          (date.ambiguous ? " Every date here would also be valid the other way round." : "")});
      continue;
    }
    if (values.some(text => text && !plainNumber.test(text))) {
      const labels = labelColumn(values);
      if (labels) {
        replaced.set(name, labels.values);
        notes.push({column: name, kind: "labels", text: "“" + name + "” had the same answer typed in different ways, such as “" + labels.example[0] + "” and “" + labels.example[1] + "”. " +
          entries(labels.changed) + " now use one spelling."});
      }
    }
  }
  if (!replaced.size) return {dataset, notes};
  const cleaned = rows.map((row, i) => {
    const next = {...row};
    for (const [name, values] of replaced) next[name] = values[i];
    return next;
  });
  return {dataset: {...dataset, rows: cleaned}, notes};
}

// A new file is matched to what a saved method learned, one model input at a time.
export function alignToModel(dataset, model) {
  const rules = [];
  (model?.features || []).forEach((name, i) => {
    const spec = model.preprocessing?.[i];
    if (spec?.kind === "categorical") rules.push([name, new Map(spec.categories.map(c => [foldLabel(c), c])), new Set(spec.categories)]);
    else if (spec?.kind === "numeric") rules.push([name, null, null]);
  });
  const answers = [model?.positiveLabel, model?.negativeLabel].filter(text => typeof text === "string" && text);
  if (model?.target && answers.length === 2) rules.push([model.target, new Map(answers.map(c => [foldLabel(c), c])), new Set(answers)]);
  let changed = false;
  const rows = dataset.rows.map(row => {
    let next = row;
    for (const [name, folded, exact] of rules) {
      if (!Object.hasOwn(row, name)) continue;
      const text = cell(row[name]);
      if (!text) continue;
      let value = text;
      if (folded) { if (!exact.has(text)) value = folded.get(foldLabel(text)) ?? text; }
      else if (!plainNumber.test(text)) value = looseNumber(text) ?? (blankToken.test(text) ? "" : text);
      if (value !== text) { if (next === row) next = {...row}; next[name] = value; changed = true; }
    }
    return next;
  });
  return changed ? {...dataset, rows} : dataset;
}

// Columns with a handful of answers can still be studied one answer at a time.
export function multiAnswerColumns(dataset, detected) {
  const derived = new Set((dataset.derived || []).map(item => item.name));
  return (detected?.columns || []).filter(column => !derived.has(column.name) && !column.missing &&
    column.unique >= 3 && column.unique <= MAX_ANSWERS && (column.type === "categorical" ||
      column.type === "numeric" && column.unique <= 6 && dataset.rows.length >= 4 * column.unique) &&
    !["identifier", "time", "text"].includes(column.role)).map(column => column.name);
}

// Amount-like columns can become an event too: "Days to pay is above 30".
export function numberOutcomeColumns(dataset, detected) {
  const derived = new Set((dataset.derived || []).map(item => item.name));
  return (detected?.columns || []).filter(column => !derived.has(column.name) && column.type === "numeric" && !column.missing &&
    column.unique >= 7 && !["identifier", "time", "text"].includes(column.role)).map(column => column.name);
}

const amount = value => { const text = cell(value); return plainNumber.test(text) ? Number(text) : NaN; };

// The middle value, so about half of the entries are above it, and how a chosen level splits the sheet.
export function typicalLevel(dataset, column) {
  const values = dataset.rows.map(row => amount(row[column])).filter(Number.isFinite).sort((a, b) => a - b);
  return values.length ? values[Math.floor((values.length - 1) / 2)] : NaN;
}
export function countAbove(dataset, column, level) {
  let above = 0, total = 0;
  for (const row of dataset.rows) {
    const value = amount(row[column]);
    if (!Number.isFinite(value)) continue;
    total++; if (value > level) above++;
  }
  return {above, total};
}

export function deriveNumberEvent(dataset, source, level) {
  if (!dataset.columns.includes(source)) throw new Error("Choose a column from this sheet.");
  if (!Number.isFinite(level)) throw new Error("Type the number to compare against.");
  const {above, total} = countAbove(dataset, source, level);
  if (total < dataset.rows.length) throw new Error("Some rows in this column have no number. Fill them in or choose another column.");
  if (Math.min(above, total - above) < 10) throw new Error("Choose a number with at least 10 entries above it and 10 at or below it. Right now " + above + " of " + total + " are above.");
  const existing = (dataset.derived || []).find(item => item.source === source && item.above === level);
  if (existing) return {dataset, name: existing.name};
  const base = source + " is above " + level;
  let name = base, suffix = 2;
  while (dataset.columns.includes(name)) name = base + " (" + suffix++ + ")";
  const rows = dataset.rows.map(row => ({...row, [name]: amount(row[source]) > level ? "Yes" : "No"}));
  return {dataset: {...dataset, columns: [...dataset.columns, name], rows,
    derived: [...(dataset.derived || []), {name, source, above: level}]}, name};
}

export function answersIn(dataset, column) {
  const counts = new Map();
  for (const row of dataset.rows) {
    const text = cell(row[column]);
    if (text) counts.set(text, (counts.get(text) || 0) + 1);
  }
  return [...counts].sort((a, b) => b[1] - a[1] || (a[0] < b[0] ? -1 : 1)).map(([text]) => text);
}

export function deriveEvent(dataset, source, label) {
  if (!dataset.columns.includes(source)) throw new Error("Choose a column from this sheet.");
  if (!dataset.rows.some(row => cell(row[source]) === label) || !dataset.rows.some(row => cell(row[source]) !== label)) {
    throw new Error("Choose an answer that appears on some rows but not all of them.");
  }
  const existing = (dataset.derived || []).find(item => item.source === source && item.label === label);
  if (existing) return {dataset, name: existing.name};
  let name = source + " is " + label, suffix = 2;
  while (dataset.columns.includes(name)) name = source + " is " + label + " (" + suffix++ + ")";
  const rows = dataset.rows.map(row => ({...row, [name]: cell(row[source]) === label ? "Yes" : "No"}));
  return {dataset: {...dataset, columns: [...dataset.columns, name], rows,
    derived: [...(dataset.derived || []), {name, source, label}]}, name};
}

// Recreate a derived yes/no outcome in a new file so known answers can still be checked.
export function withDerivedOutcome(dataset, derived) {
  if (!derived || dataset.columns.includes(derived.name) || !dataset.columns.includes(derived.source)) return dataset;
  const rows = dataset.rows.map(row => {
    const text = cell(row[derived.source]);
    if (Number.isFinite(derived.above)) {
      const value = Number(looseNumber(text) ?? NaN);
      return {...row, [derived.name]: !text || !Number.isFinite(value) ? "" : value > derived.above ? "Yes" : "No"};
    }
    return {...row, [derived.name]: !text ? "" : foldLabel(text) === foldLabel(derived.label) ? "Yes" : "No"};
  });
  return {...dataset, columns: [...dataset.columns, derived.name], rows};
}
