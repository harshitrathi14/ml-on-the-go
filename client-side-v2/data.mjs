const cohorts = ["train", "test", "oot", "etrc"];
const fractions = [0.6, 0.2, 0.1, 0.1];
const missing = value => value == null || String(value).trim() === "";
const validProbability = value => typeof value === "number" && Number.isFinite(value) && value >= 0 && value <= 1;

export function parseCSV(text) {
  if (typeof text !== "string") throw new Error("Select a CSV text file.");
  const source = text.replace(/^\uFEFF/, "");
  let columns;
  const rows = [];
  let cells = [], field = "", quoted = false, closed = false, started = false;
  let line = 1, recordLine = 1;

  function finishRecord() {
    if (started || cells.length || field.trim()) {
      cells.push(field);
      if (!columns) {
        columns = cells.map(cell => cell.trim());
        if (columns.some(name => !name)) throw new Error("Every CSV column needs a name.");
        if (new Set(columns).size !== columns.length) throw new Error("CSV column names must be unique.");
      } else {
        if (cells.length !== columns.length) {
          throw new Error(`CSV line ${recordLine} has ${cells.length} fields. Expected ${columns.length}.`);
        }
        rows.push(Object.fromEntries(columns.map((name, index) => [name, cells[index]])));
      }
    }
    cells = [];
    field = "";
    closed = false;
    started = false;
  }

  for (let i = 0; i < source.length; i++) {
    const ch = source[i];
    if (quoted) {
      if (ch === '"') {
        if (source[i + 1] === '"') {
          field += '"';
          i++;
        } else {
          quoted = false;
          closed = true;
        }
      } else {
        field += ch;
        if (ch === "\n" || (ch === "\r" && source[i + 1] !== "\n")) line++;
      }
    } else if (ch === ",") {
      cells.push(field);
      field = "";
      closed = false;
      started = true;
    } else if (ch === "\n" || ch === "\r") {
      finishRecord();
      if (ch === "\r" && source[i + 1] === "\n") i++;
      recordLine = ++line;
    } else if (closed) {
      if (ch !== " " && ch !== "\t") throw new Error(`Unexpected text after a closing quote on line ${line}.`);
    } else if (ch === '"') {
      if (field !== "") throw new Error(`Unexpected quote in an unquoted field on line ${line}.`);
      quoted = true;
      started = true;
    } else {
      field += ch;
    }
  }
  if (quoted) throw new Error(`Unclosed quoted field beginning on line ${recordLine}.`);
  finishRecord();
  if (!columns) throw new Error("The CSV is empty. Include a header row.");
  return { columns, rows };
}

export function profileData(rows, columns) {
  return {
    rowCount: rows.length,
    columns: columns.map(name => {
      const distinct = new Set();
      let blanks = 0, numeric = true, min = Infinity, max = -Infinity;
      for (const row of rows) {
        const value = row[name];
        if (missing(value)) {
          blanks++;
          continue;
        }
        distinct.add(String(value).trim());
        const number = Number(value);
        if (Number.isFinite(number)) {
          min = Math.min(min, number);
          max = Math.max(max, number);
        } else {
          numeric = false;
        }
      }
      const type = numeric && distinct.size > 0 ? "numeric" : "categorical";
      return { name, type, unique: distinct.size, missing: blanks,
        min: type === "numeric" ? min : null, max: type === "numeric" ? max : null };
    }),
  };
}

function seededRandom(seed) {
  let state = 2166136261;
  for (const ch of String(seed ?? 42)) state = Math.imul(state ^ ch.charCodeAt(0), 16777619);
  return () => {
    state = (state + 0x6d2b79f5) | 0;
    let t = Math.imul(state ^ (state >>> 15), state | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function shuffle(items, random) {
  for (let i = items.length - 1; i > 0; i--) {
    const j = Math.floor(random() * (i + 1));
    [items[i], items[j]] = [items[j], items[i]];
  }
}

function splitStratum(group, parts, random) {
  shuffle(group, random);
  // Keep even a singleton class in training. Give test a row when a class has two.
  const counts = [1, Number(group.length >= 2), 0, 0];
  for (let n = counts[0] + counts[1]; n < group.length; n++) {
    let best = 0;
    for (let i = 1; i < counts.length; i++) {
      if (fractions[i] * group.length - counts[i] > fractions[best] * group.length - counts[best]) best = i;
    }
    counts[best]++;
  }
  let offset = 0;
  counts.forEach((count, i) => {
    for (let k = 0; k < count; k++) parts[cohorts[i]].push(group[offset++]);
  });
}

export function dateValue(value) {
  // UTC for naive ISO timestamps keeps the same file reproducible across devices.
  const raw = String(value ?? "").trim();
  const iso = /^(\d{4}-\d{2}-\d{2})(?:[T ](\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?)(Z|[+-]\d{2}:\d{2})?)?$/i.exec(raw);
  if (!iso) return NaN;
  const midnight = Date.parse(iso[1] + "T00:00:00Z");
  if (!Number.isFinite(midnight) || new Date(midnight).toISOString().slice(0, 10) !== iso[1]) return NaN;
  if (iso[2] && (!/^(?:[01]\d|2[0-3]):[0-5]\d(?::[0-5]\d(?:\.\d+)?)?$/.test(iso[2]))) return NaN;
  return iso[2] ? Date.parse(iso[1] + "T" + iso[2] + (iso[3] || "Z")) : midnight;
}

function chronologicalParts(rows, target, dateColumn, parts) {
  const dated = rows.map((row, index) => {
    const time = dateValue(row[dateColumn]);
    if (!Number.isFinite(time)) {
      throw new Error(`Data row ${index + 1} needs a valid ISO date or timestamp in "${dateColumn}".`);
    }
    return { row, time };
  }).sort((a, b) => a.time - b.time);

  const boundaries = [0];
  let earliestTrain = 0;
  const labels = new Set();
  for (let i = 0; i < dated.length; i++) {
    labels.add(String(dated[i].row[target]).trim());
    if (dated[i].time !== dated[i + 1]?.time) {
      boundaries.push(i + 1);
      if (!earliestTrain && labels.size === 2) earliestTrain = boundaries.length - 1;
    }
  }
  const groups = boundaries.length - 1;
  if (earliestTrain >= groups) {
    throw new Error("A time split needs both classes in training and at least one later timestamp for evaluation.");
  }
  // Select whole timestamp groups near the requested proportions. Keep at least
  // one group for each later cohort when enough distinct timestamps remain.
  const active = Math.min(4, groups - earliestTrain + 1);
  let previous = 0, cumulative = 0;
  for (let i = 0; i < active; i++) {
    cumulative += fractions[i];
    let best = groups;
    if (i < active - 1) {
      const lower = i === 0 ? earliestTrain : previous + 1;
      const upper = groups - (active - i - 1);
      const desired = cumulative * dated.length;
      best = lower;
      for (let b = lower + 1; b <= upper; b++) {
        if (Math.abs(boundaries[b] - desired) < Math.abs(boundaries[best] - desired)) best = b;
      }
    }
    parts[cohorts[i]] = dated.slice(boundaries[previous], boundaries[best]).map(entry => entry.row);
    previous = best;
  }
}

export function splitData(rows, target, positiveLabel, seed = 42, dateColumn = "") {
  const parts = { train: [], test: [], oot: [], etrc: [] };
  const strata = new Map();
  for (const row of rows) {
    if (missing(row[target])) throw new Error("Every training row needs a target label.");
    const label = String(row[target]).trim();
    if (!strata.has(label)) strata.set(label, []);
    strata.get(label).push(row);
  }
  if (strata.size !== 2 || !strata.has(String(positiveLabel).trim())) {
    throw new Error("Select a binary target and one of its two labels as the positive class.");
  }
  if (rows.length < 3) throw new Error("At least three labeled rows are needed for training and a holdout.");
  if (dateColumn) chronologicalParts(rows, target, dateColumn, parts);
  else {
    const random = seededRandom(seed);
    for (const group of strata.values()) splitStratum(group, parts, random);
    for (const cohort of cohorts) shuffle(parts[cohort], random);
  }
  return parts;
}

export function evaluateScores(rows, scores, target, positiveLabel, threshold = 0.5) {
  if (rows.length !== scores.length) throw new Error("Every evaluation row needs a corresponding probability.");
  if (!validProbability(threshold)) throw new Error("The decision threshold must be between 0 and 1.");
  const ranked = [];
  let tp = 0, tn = 0, fp = 0, fn = 0;
  let squaredError = 0, logLossSum = 0;
  for (let i = 0; i < rows.length; i++) {
    const score = scores[i], label = rows[i][target];
    if (missing(label) || !validProbability(score)) continue;
    const positive = String(label).trim() === String(positiveLabel).trim();
    ranked.push({ score, positive });
    squaredError += (score - Number(positive)) ** 2;
    // Clip only for the logarithm, so a confident wrong prediction has a finite penalty.
    logLossSum -= Math.log(Math.max(1e-15, positive ? score : 1 - score));
    if (score >= threshold) positive ? tp++ : fp++;
    else positive ? fn++ : tn++;
  }
  const positives = tp + fn, negatives = tn + fp, count = ranked.length;
  const divide = (value, denominator) => denominator ? value / denominator : null;
  let auc = null, ks = null;
  if (positives && negatives) {
    ranked.sort((a, b) => a.score - b.score);
    let negativesBelow = 0, positivesBelow = 0, wins = 0;
    ks = 0;
    for (let i = 0; i < count;) {
      const score = ranked[i].score;
      let p = 0, n = 0;
      do {
        if (ranked[i++].positive) p++; else n++;
      } while (i < count && ranked[i].score === score);
      wins += p * (negativesBelow + n / 2);
      positivesBelow += p;
      negativesBelow += n;
      ks = Math.max(ks, Math.abs(positivesBelow / positives - negativesBelow / negatives));
    }
    auc = wins / (positives * negatives);
  }
  return {
    count, skipped: rows.length - count, auc, ks, gini: auc === null ? null : 2 * auc - 1,
    brier: divide(squaredError, count), logLoss: divide(logLossSum, count),
    accuracy: divide(tp + tn, count), precision: divide(tp, tp + fp), recall: divide(tp, positives),
    f1: divide(2 * tp, 2 * tp + fp + fn), confusion: { tp, tn, fp, fn },
  };
}

// PSI and CSI both compare observed proportions using bins fixed by the baseline.
// Floor and renormalize proportions so empty bins stay finite and equal
// distributions stay identical even when the sample sizes differ.
function stabilityIndex(reference, current, bucket, bins) {
  if (!reference.length || !current.length) return null;
  function distribution(values) {
    const counts = Array(bins).fill(0);
    for (const value of values) counts[bucket(value)]++;
    const proportions = counts.map(count => Math.max(0.0001, count / values.length));
    const sum = proportions.reduce((total, value) => total + value, 0);
    return proportions.map(value => value / sum);
  }
  const base = distribution(reference), next = distribution(current);
  return base.reduce((sum, proportion, i) => sum + (next[i] - proportion) * Math.log(next[i] / proportion), 0);
}

function numericStability(reference, current) {
  const sorted = reference.filter(value => !missing(value)).map(Number).filter(Number.isFinite).sort((a, b) => a - b);
  if (!sorted.length) return null;
  const cuts = new Set();
  const min = sorted[0], max = sorted[sorted.length - 1];
  for (let i = 1; i < 10; i++) {
    const value = sorted[Math.ceil(sorted.length * i / 10) - 1];
    if (value < max) cuts.add(value);
  }
  const edges = [...cuts, max];
  function bucket(value) {
    const num = Number(value);
    if (missing(value) || !Number.isFinite(num)) return edges.length + 2;
    if (num < min) return 0;
    const index = edges.findIndex(upper => num <= upper);
    return index === -1 ? edges.length + 1 : index + 1;
  }
  return stabilityIndex(reference, current, bucket, edges.length + 3);
}

function categoricalStability(reference, current) {
  const counts = new Map();
  for (const value of reference) {
    if (!missing(value)) counts.set(String(value).trim(), (counts.get(String(value).trim()) || 0) + 1);
  }
  const top = [...counts].sort(([a, aCount], [b, bCount]) => bCount - aCount || (a < b ? -1 : a > b ? 1 : 0)).slice(0, 20);
  const indices = new Map(top.map(([name], index) => [name, index]));
  const bucket = value => missing(value) ? top.length + 1 : indices.get(String(value).trim()) ?? top.length;
  return stabilityIndex(reference, current, bucket, top.length + 2);
}

export function scoreStability(baselineScores, currentScores) {
  return [baselineScores, currentScores].every(set => set.length && set.every(validProbability))
    ? numericStability(Array.from(baselineScores), Array.from(currentScores)) : null;
}

export function featureStability(baselineRows, currentRows, features) {
  return features.map(feature => {
    const base = baselineRows.map(row => row[feature]), current = currentRows.map(row => row[feature]);
    const observed = base.filter(value => !missing(value));
    const numeric = observed.length > 0 && observed.every(value => Number.isFinite(Number(value)));
    return { feature, value: numeric ? numericStability(base, current) : categoricalStability(base, current) };
  });
}

export function driftReport(baselineRows, currentRows, features, baselineScores = [], currentScores = []) {
  return { psi: scoreStability(baselineScores, currentScores), csi: featureStability(baselineRows, currentRows, features) };
}

export function csvCell(value) {
  let text = String(value ?? "");
  // Spreadsheet programs can interpret otherwise valid text identifiers as formulas.
  if (/^[\s]*[=+@-]/.test(text) && !Number.isFinite(Number(text))) text = "'" + text;
  return /[",\r\n]/.test(text) ? '"' + text.replace(/"/g, '""') + '"' : text;
}

export function scoresCSV(rows, columns, scores, threshold = 0.5, positiveLabel = "1", negativeLabel = "0", reasons = null) {
  if (rows.length !== scores.length) throw new Error("Every exported row needs a corresponding probability.");
  if (!validProbability(threshold)) throw new Error("The decision threshold must be between 0 and 1.");
  const headers = [...columns];
  for (const name of reasons ? ["probability", "predicted_label", "main_reasons"] : ["probability", "predicted_label"]) {
    let unique = name, suffix = 2;
    while (headers.includes(unique)) unique = name + "_" + suffix++;
    headers.push(unique);
  }
  const csv = [headers.map(csvCell).join(",")];
  rows.forEach((row, i) => {
    const score = scores[i];
    if (!validProbability(score)) throw new Error(`Invalid probability on data row ${i + 1}.`);
    const label = score >= threshold ? positiveLabel : negativeLabel;
    csv.push([...columns.map(name => row[name]), score, label, ...(reasons ? [reasons[i] || ""] : [])].map(csvCell).join(","));
  });
  return csv.join("\r\n") + "\r\n";
}
