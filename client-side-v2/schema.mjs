import { csvCell, dateValue, parseCSV, profileData } from './data.mjs';
import { numericValue } from './model.mjs';

const textOf = value => String(value ?? '').trim();
const nameWords = name => name.replace(/([a-z0-9])([A-Z])/g, '$1 $2').toLowerCase().split(/[^a-z0-9]+/).filter(Boolean);
const booleanPairs = [['0', '1'], ['false', 'true'], ['no', 'yes'], ['n', 'y'], ['f', 't']];
const positiveLabels = /^(?:\+?1|true|yes|y|t|positive|bad|churned|churn|default|fraud|event|converted)$/i;

const eventNames = [
  [/\b(?:overdue|delinquent)\b/, 'a payment is recorded as overdue', /^(?:overdue|delinquent)$/],
  [/\b(?:churn|churned|attrition)\b/, 'a churn event is recorded', /^(?:churn|churned|attrition)$/],
  [/\b(?:default|defaulted)\b/, 'a default event is recorded', /^(?:default|defaulted)$/],
  [/\b(?:fraud|fraudulent)\b/, 'fraud is recorded', /^(?:fraud|fraudulent)$/],
  [/\b(?:purchase|purchased|bought|placed (?:an? )?order|order placed)\b/, 'a purchase is recorded', /^(?:purchase|purchased|bought|order placed)$/],
  [/\b(?:converted|conversion)\b/, 'a conversion is recorded', /^(?:converted|conversion)$/],
  [/\b(?:stocked out|stockout|sold out)\b/, 'a stockout is recorded', /^(?:stockout|stocked out|sold out)$/],
  [/\b(?:won|sold|sale made|made (?:a )?sale|sale completed|sale flag)\b|^sale$/, 'a sale is recorded', /^(?:won|closed won|sold|sale|sale made|sale completed)$/],
  [/\b(?:cancelled|canceled|cancellation)\b/, 'a cancellation is recorded', /^(?:cancelled|canceled|cancellation)$/],
  [/\b(?:renewed|renewal)\b/, 'a renewal is recorded', /^(?:renewed|renewal)$/],
  [/\b(?:approved|approval)\b/, 'an approval is recorded', /^(?:approved|approval)$/],
  [/\b(?:arrived late|paid late|late arrival|delayed)\b/, 'a delay is recorded', /^(?:late|delayed)$/],
  [/\b(?:missed appointment|no show)\b/, 'a missed appointment is recorded', /^(?:missed|no show)$/],
  [/\b(?:returned|return)\b/, 'a return is recorded', /^returned$/],
];

// Keep target selection and plain-language setup grounded in the same header and label evidence.
export function outcomeNameHints(name) {
  const key = nameWords(name).join(' ');
  const event = eventNames.find(([pattern]) => pattern.test(key));
  const estimate = /\b(?:predicted|prediction|propensity|probability|likelihood|proxy|estimated|estimate|forecast)\b/.test(key) ||
    /^(?:score|prob|proba|(?:model|risk) (?:score|band|class))$/.test(key) ||
    Boolean(event && /\b(?:score|prob|proba|risk)\b/.test(key));
  const after = key.match(/\b(?:after|post) (.+)$/)?.[1];
  const postOutcome = Boolean(after && (eventNames.some(([pattern]) => pattern.test(after)) || /\b(?:outcome|event|target)\b/.test(after)));
  const historical = /\b(?:historical|history|last|prior|previous|past|trailing|lookback|ever)\b/.test(key);
  const measurement = /\b(?:amount|balance|rate|count|total|price|value|frequency|method)\b/.test(key);
  const observed = event && !estimate && !postOutcome && !measurement ? event : null;
  const modelOutput = estimate && (Boolean(event) || /\b(?:propensity|probability|prediction|predicted|score|risk|prob|proba)\b/.test(key));
  return {event, observed, estimate, modelOutput, postOutcome, historical};
}

export function namedEventLabel(event, labels) {
  return event ? labels.find(label => event[2].test(nameWords(label).join(' '))) : undefined;
}

function columnHints(name) {
  const words = nameWords(name);
  const key = words.join(' ');
  const outcome = outcomeNameHints(name);
  const namedTarget = /^(?:y|target|label|outcome|class|response|ground truth)$/.test(key);
  const forwardEvent = outcome.observed && /\b(?:next|within|future|following|forward)\b/.test(key);
  const targetRank = namedTarget ? 6 : forwardEvent ? 5 : outcome.observed || /\b(?:target|label|outcome|bad)\b/.test(key) ? 4 : 0;
  return {
    outcome,
    identifier: words.some(w => ['id', 'uuid', 'guid', 'identifier', 'ssn', 'imei'].includes(w)) ||
      /^(?:index|row|row index|row number|record number|unnamed 0|email|email address|serial number)$/.test(key) ||
      /^(?:customer|member|account|patient|invoice|order|transaction) (?:number|no|key)$/.test(key),
    date: words.some(w => ['date', 'time', 'datetime', 'timestamp', 'snapshot', 'observed'].includes(w)) || words.at(-1) === 'at',
    eventDate: /\b(?:observation|observed|snapshot|as of|transaction|application|event|recorded|created)\b/.test(key),
    personalDate: /\b(?:dob|birth|birthday|birthdate|expiry|expiration)\b/.test(key),
    prose: words.some(w => ['note', 'notes', 'description', 'comment', 'comments', 'feedback', 'narrative', 'message', 'address'].includes(w)),
    targetRank: outcome.estimate || outcome.postOutcome || outcome.historical || (outcome.event && !outcome.observed) ||
      /\b(?:copy|copied|opt in|eligible|eligibility)\b/.test(key) ? -1 : targetRank,
  };
}

function inspect(rows, entry, index) {
  const {name, unique, missing} = entry;
  const hints = columnHints(name);
  let numeric = unique > 0, dates = unique > 0, looksLikeDate = 0, prose = 0;
  let ids = 0, prefix = null, consistentPrefix = true;
  const binaryValues = new Set();
  const present = rows.length - missing;
  for (const row of rows) {
    const text = textOf(row[name]);
    if (!text) continue;
    if (unique <= 2) binaryValues.add(text);
    if (numeric && !Number.isFinite(numericValue(text))) numeric = false;
    if (dates && !Number.isFinite(dateValue(text))) dates = false;
    if (/^\d{1,4}[/-]\d{1,2}[/-]\d{1,4}(?:\s|$)/.test(text)) looksLikeDate++;
    if (text.length >= 64 || /^(?:\S+\s+){4}/.test(text) || hints.prose && /\s/.test(text)) prose++;
    const code = /^([A-Z]{1,12}[-_]?)\d{2,}$/i.exec(text);
    if (code) {
      const curr = code[1].toLowerCase();
      prefix ??= curr;
      if (prefix !== curr) consistentPrefix = false;
      ids++;
    } else if (/^[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}$/i.test(text) ||
               /^[^\s@]+@[^\s@]+\.[^\s@]+$/.test(text)) ids++;
  }
  const labels = [...binaryValues].sort();
  const bool = labels.length > 0 && booleanPairs.some(pair => labels.every(s => pair.includes(s.toLowerCase())));
  const type = !unique ? 'empty' : bool ? 'boolean' : dates ? 'date' : numeric ? 'numeric' :
    prose / present >= 0.6 ? 'text' : 'categorical';
  const identifier = hints.identifier || present >= 8 && unique / present >= 0.9 && ids === present && consistentPrefix;
  const unparsedDate = type === 'categorical' && hints.date && present > 0 && looksLikeDate / present >= 0.8;
  return {name, type, unique, missing, labels, hints, identifier, unparsedDate, index};
}

function matchesTarget(rows, feature, target) {
  if (!target || feature.name === target.name || feature.unique !== 2 || feature.missing ||
      target.unique !== 2 || target.missing) return false;
  const mapping = new Map();
  for (const row of rows) {
    const x = textOf(row[feature.name]), y = textOf(row[target.name]);
    if (mapping.has(x) && mapping.get(x) !== y) return false;
    mapping.set(x, y);
  }
  return new Set(mapping.values()).size === 2;
}

function suggestRole(rows, column, target) {
  if (column.name === target?.name) return ['target', 'Selected outcome for binary classification.'];
  if (column.type === 'empty') return ['empty', 'Every value is missing.'];
  if (column.unique === 1) return ['constant', 'Only one observed value.'];
  if (matchesTarget(rows, column, target)) return ['leakage', 'Each value maps exactly to one outcome in this dataset. Check when this field becomes available.'];
  const {modelOutput, postOutcome, event, historical} = column.hints.outcome;
  if (modelOutput && column.type !== 'date') return ['leakage', 'The name suggests an existing estimate or model output. Verify how and when it was produced before using it.'];
  if (postOutcome && (!event || event === target?.hints.outcome.event)) {
    return ['leakage', 'The name suggests a field recorded after the outcome. Verify its timing before using it.'];
  }
  if (event && event === target?.hints.outcome.event && column.type === 'date' && !historical && !column.hints.eventDate) {
    return ['leakage', 'This date appears to record the selected event. Choose an earlier observation date to order the records.'];
  }
  if (column.identifier) return ['identifier', column.hints.identifier ? 'The name suggests a record or account identifier.' :
    'Almost every value is distinct and follows an identifier format.'];
  if (column.type === 'date') return ['time', column.missing ? 'ISO date or timestamp with missing values. A time split requires a value on every row.' :
    'ISO date or timestamp suitable for ordering records.'];
  if (column.unparsedDate) return ['time', 'Date-like values. Convert to ISO dates or timestamps to order records by time.'];
  if (column.type === 'text') return ['text', 'Free text. The built-in models encode repeated whole values as categories.'];
  if (column.type === 'numeric') return ['predictor', 'Numeric predictor. Blank values use the fitted training mean and a missing indicator.'];
  if (column.type === 'boolean') return ['predictor', 'Boolean-like values can be used as a predictor.'];
  return ['predictor', 'Categorical predictor. Missing and unfamiliar values have separate encodings.'];
}

function canSplitByDate(rows, date, target) {
  if (!target) return true;
  // Match the split engine's requirement that both classes appear before a later timestamp.
  let latest = -Infinity;
  const firstTimes = new Map();
  for (const row of rows) {
    const timestamp = dateValue(row[date.name]);
    const label = textOf(row[target.name]);
    firstTimes.set(label, Math.min(firstTimes.get(label) ?? Infinity, timestamp));
    latest = Math.max(latest, timestamp);
  }
  return firstTimes.size === 2 && [...firstTimes.values()].every(first => first < latest);
}

export function detectSchema(dataset, {profile, target: selectedTarget} = {}) {
  const {columns, rows} = dataset;
  const summary = profile ?? profileData(rows, columns);
  const details = summary.columns.map((entry, index) => inspect(rows, entry, index));
  const candidates = details.filter(d => !d.missing && d.unique === 2 && !d.identifier && d.type !== 'date' &&
    d.type !== 'text' && d.hints.targetRank >= 0);
  // When names provide no signal, later columns are conventional CSV outcome positions.
  candidates.sort((a, b) => b.hints.targetRank - a.hints.targetRank || b.index - a.index);
  const targetName = selectedTarget ?? candidates[0]?.name ?? '';
  const target = details.find(d => d.name === targetName);
  const labels = target && !target.missing && target.unique === 2 ? target.labels : [];
  const affirmativeLabels = labels.filter(s => positiveLabels.test(s));
  const suggestedPositive = namedEventLabel(target?.hints.outcome.observed, labels) ??
    (affirmativeLabels.length === 1 ? affirmativeLabels[0] : "");
  const positiveLabel = suggestedPositive || labels.at(-1) || '';
  const bestRank = candidates[0]?.hints.targetRank ?? 0;
  const suggestedTarget = bestRank > 0 && candidates[1]?.hints.targetRank !== bestRank ? candidates[0].name : '';
  const columnsWithRoles = details.map(column => {
    const [role, reason] = suggestRole(rows, column, target);
    const {name, type, unique, missing} = column;
    return {name, type, role, reason, unique, missing, selected: role === 'predictor'};
  });
  const dateCandidates = details.filter((d, i) => columnsWithRoles[i].role === 'time' && d.type === 'date' &&
    !d.missing && d.unique > 1 && !d.hints.personalDate);
  dateCandidates.sort((a, b) => Number(b.hints.eventDate) - Number(a.hints.eventDate) || a.index - b.index);
  const dateColumn = dateCandidates.find(date => canSplitByDate(rows, date, target))?.name ?? '';
  return {rowCount: rows.length, columns: columnsWithRoles, target: target?.name ?? '',
    targetCandidates: candidates.map(c => c.name), labels, positiveLabel, suggestedTarget, suggestedPositive, dateColumn,
    features: columnsWithRoles.filter(c => c.selected).map(c => c.name)};
}

export function trainingTemplateCSV() {
  const lines = ['customer_id,snapshot_date,tenure_months,visits_30d,plan,churned'];
  const positives = new Set([0, 3, 4, 7, 10, 13, 15, 18, 23, 26, 28]);
  for (let i = 0; i < 30; i++) {
    const id = 'C' + String(i + 1).padStart(3, '0');
    const date = '2025-01-' + String(i + 1).padStart(2, '0');
    lines.push([id, date, 3 + i * 7 % 39, i % 11 === 10 ? '' : 2 + i * 5 % 17,
      i === 19 ? '' : i % 3 === 1 ? 'Annual' : 'Monthly', positives.has(i) ? 'yes' : 'no'].map(csvCell).join(','));
  }
  return lines.join('\r\n') + '\r\n';
}

// A blank template works for both imported and fitted models and carries no learned category values.
export function scoringTemplateCSV(model) {
  if (!Array.isArray(model?.features) || !model.features.length) throw new Error('Select a model with a declared input column order.');
  for (const name of model.features) {
    if (typeof name !== 'string' || !name.trim() || name !== name.trim()) throw new Error('A model input has an invalid CSV column name.');
  }
  const csv = model.features.map(csvCell).join(',') + '\r\n';
  if (parseCSV(csv).columns.some((name, i) => name !== model.features[i])) {
    throw new Error('This model has a formula-like column name. Rename the input before exporting a spreadsheet template.');
  }
  return csv;
}
