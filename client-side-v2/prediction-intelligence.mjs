import { numericValue } from "./model.mjs";

const minimumTest = 30;
const minimumGroup = 12;
const minimumClass = 5;
const maximumSegmentRows = 12000;
const cache = new WeakMap();
const percent = value => (100 * value).toLocaleString("en", {maximumFractionDigits: 1}) + "%";
const points = value => (100 * value).toLocaleString("en", {maximumFractionDigits: 1});
const probability = value => Number.isFinite(value) && value >= 0 && value <= 1;
const normalize = value => String(value ?? "").replace(/([a-z])([A-Z])/g, "$1 $2").toLowerCase().replace(/[_-]+/g, " ").trim();
const card = (id, title, evidence, action, howToCheck) => ({id, title, evidence, action, howToCheck});

// Only these known operational measurements can name a segment. Text categories, identifiers,
// geography, personal attributes, dates and arbitrary headers/values are never emitted.
const measurements = new Map([
  ["invoice amount", "invoice amount"], ["quantity", "quantity"], ["order quantity", "order quantity"],
  ["units ordered", "units ordered"], ["units sold last week", "units sold in the previous week"],
  ["stock on hand", "stock on hand"], ["inventory on hand", "stock on hand"],
  ["supplier lead days", "supplier lead time"], ["lead time days", "lead time"], ["booking lead days", "booking lead time"],
  ["payment terms days", "days allowed for payment"], ["earlier late payments", "number of earlier late payments"],
  ["previous missed visits", "number of earlier missed visits"], ["planned stops", "number of planned stops"],
  ["route km", "route distance"], ["distance km", "distance"], ["trip distance", "trip distance"],
  ["promised minutes", "promised time"], ["forecast rain pct", "forecast chance of rain"],
  ["unit price", "unit price"], ["list price", "listed price"], ["offer price", "offered price"],
  ["discount pct", "discount"], ["discount percent", "discount"], ["offered discount pct", "offered discount"],
  ["discount offered", "offered discount"], ["units prepared", "units prepared"], ["batch size", "batch size"],
  ["wait minutes", "waiting time"], ["wait time minutes", "waiting time"], ["hours open", "opening hours"],
  ["tickets 30d", "number of support requests in the previous month"], ["visits 30d", "number of visits in the previous month"],
]);

function emptyCounts() {
  return {count: 0, events: 0, caught: 0, falseAlarms: 0, scoreSum: 0};
}

function add(counts, record, cutoff) {
  counts.count++;
  counts.events += Number(record.event);
  counts.scoreSum += record.score;
  if (record.score >= cutoff) {
    if (record.event) counts.caught++;
    else counts.falseAlarms++;
  }
}

function hasSupport(counts) {
  return counts.count >= minimumTest && Math.min(counts.events, counts.count - counts.events) >= minimumClass;
}

function heldOut(entry, cutoff) {
  const {model, cohortSource: source, cohortScores} = entry;
  const result = {test: emptyCounts(), oot: emptyCounts(), etrc: emptyCounts(), records: []};
  const occupied = new Set(source?.indices?.train || []);
  if (!model || !source?.data?.rows || !probability(cutoff)) return result;
  const positive = String(model.positiveLabel ?? "").trim(), negative = String(model.negativeLabel ?? "").trim();
  if (!positive || !negative || positive === negative) return result;
  for (const split of ["test", "oot", "etrc"]) {
    const indices = source.indices?.[split], scores = cohortScores?.[split];
    if (!indices || !scores || indices.length !== scores.length) continue;
    for (let i = 0; i < indices.length; i++) {
      const index = indices[i], score = scores[i];
      if (!Number.isInteger(index) || occupied.has(index) || !probability(score)) continue;
      const row = source.data.rows[index];
      if (!row || !Object.hasOwn(row, model.target)) continue;
      const value = String(row[model.target] ?? "").trim();
      if (value !== positive && value !== negative) continue;
      occupied.add(index);
      const record = {index, score, event: value === positive};
      add(result[split], record, cutoff);
      if (split === "test") result.records.push(record);
    }
  }
  return result;
}

function confidence(check) {
  const {count, events, caught} = check;
  const other = count - events;
  let evidence = "There are no usable predictions paired with known answers in the main check.";
  if (count) {
    evidence = "Of " + count + " rows kept aside, " + events + " had the event and " + other + " did not.";
    if (events) {
      evidence += " The check caught " + caught + " of the " + events + ". Each event accounts for " +
        (events > 1000 ? "less than 0.1" : "about " + points(1 / events)) + " percentage points of this catch rate.";
    }
    if (!events) evidence += " A set with some actual events is needed to see how often they are caught.";
    if (!other) evidence += " A set with some other outcomes is needed to see how often a false alarm is raised.";
  }
  return card("confidence", hasSupport(check) ? "How much evidence is there?" : "More checked examples are needed", evidence,
    hasSupport(check) ? "Treat differences in these rows as clues. Keep a fresh set of completed entries for a repeat check." :
      "Collect more completed entries that represent the situations you plan to check, including examples of both answers.",
    "Write down how many events were caught, how many were missed and how many other entries were flagged on the new set.");
}

function segmentCandidates(entry, excluded) {
  const result = [];
  for (const feature of entry.model.features || []) {
    const key = normalize(feature);
    if (excluded.has(key) || !measurements.has(key) || result.some(item => item.key === key)) continue;
    result.push({feature, key, label: measurements.get(key)});
    if (result.length === 6) break;
  }
  return result;
}

// Bound median sorting on wide or large sheets. The sample is selected without reading
// outcomes, feature values or scores. The other checks still cover every usable prediction.
function sampleForSegments(records) {
  if (records.length <= maximumSegmentRows) return records;
  const sample = records.slice(0, maximumSegmentRows);
  let seed = 20261128;
  for (let i = maximumSegmentRows; i < records.length; i++) {
    seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
    const slot = Math.floor((seed / 4294967296) * (i + 1));
    if (slot < maximumSegmentRows) sample[slot] = records[i];
  }
  return sample;
}

function compareSegments(entry, records, cutoff, excluded) {
  let eventDifference, missedDifference;
  const sample = sampleForSegments(records);
  const samplingNote = sample === records ? "" : " This comparison used a fixed sample of " + sample.length +
    " of " + records.length + " checked entries.";
  for (const {feature, label} of segmentCandidates(entry, excluded)) {
    const values = [], valueOutcomes = new Map();
    for (const record of sample) {
      const row = entry.cohortSource.data.rows[record.index];
      const text = String(row[feature] ?? "").trim(), value = numericValue(text);
      if (!Number.isFinite(value)) continue;
      values.push({value, record});
      if (valueOutcomes.size <= 2) valueOutcomes.set(value, (valueOutcomes.get(value) || 0) | (record.event ? 1 : 2));
    }
    if (values.length < 2 * minimumGroup || values.length < .8 * sample.length) continue;
    // An exact binary copy (or reversal) of the answer is especially unsafe as an explanatory input.
    if (valueOutcomes.size === 2 && new Set(valueOutcomes.values()).size === 2 &&
        [...valueOutcomes.values()].every(mask => mask === 1 || mask === 2)) continue;
    values.sort((a, b) => a.value - b.value);
    const middle = values[Math.floor((values.length - 1) / 2)].value;
    const low = emptyCounts(), high = emptyCounts();
    for (const {value, record} of values) add(value <= middle ? low : high, record, cutoff);
    if (Math.min(low.count, high.count) < minimumGroup) continue;
    const lowRate = low.events / low.count, highRate = high.events / high.count;
    const eventGap = Math.abs(lowRate - highRate);
    if (Math.min(low.events, high.events, low.count - low.events, high.count - high.events) >= 3 &&
        eventGap >= .15 && (!eventDifference || eventGap > eventDifference.gap)) {
      eventDifference = {label, high, low, gap: eventGap};
    }
    if (Math.min(low.events, high.events) < minimumClass) continue;
    const lowMissed = low.events - low.caught, highMissed = high.events - high.caught;
    const highWorse = highMissed / high.events > lowMissed / low.events;
    const missGap = Math.abs(highMissed / high.events - lowMissed / low.events);
    if ((highWorse ? highMissed : lowMissed) >= 4 && missGap >= .2 && (!missedDifference || missGap > missedDifference.gap)) {
      missedDifference = {label, high, low, highWorse, gap: missGap};
    }
  }
  const segment = eventDifference && card("segment", "Where did the event happen more often?",
    "Among entries above the middle value for " + eventDifference.label + ", " + eventDifference.high.events +
      " of " + eventDifference.high.count + " had the event. Among entries at or below the middle, " +
      eventDifference.low.events + " of " + eventDifference.low.count + " had it." + samplingNote,
    "Check whether both groups were recorded under comparable conditions before changing the process.",
    "Split a fresh set the same way, using its lower middle value. Compare the share with the event in the two groups.");
  let blindSpot;
  if (missedDifference) {
    const {label, low, high, highWorse} = missedDifference;
    const first = highWorse ? high : low, second = highWorse ? low : high;
    blindSpot = card("blind-spot", "Where were real events easier to miss?",
      "For " + label + " " + (highWorse ? "above the middle" : "at or below the middle") + ", the check missed " +
        (first.events - first.caught) + " of " + first.events + " real events. In the other group it missed " +
        (second.events - second.caught) + " of " + second.events + "." + samplingNote,
      "Review the missed entries for differences in timing, units or missing information. Keep the usual review available while checking this pattern.",
      "Split the next completed set the same way, at its lower middle value. Count misses per actual event on each side.");
  }
  return [segment, blindSpot];
}

function chances(records, cutoff) {
  const bands = [emptyCounts(), emptyCounts(), emptyCounts(), emptyCounts()];
  for (const record of records) add(bands[Math.min(3, Math.floor(record.score * 4))], record, cutoff);
  const labels = ["under 25%", "25% to under 50%", "50% to under 75%", "75% to 100%"];
  const sentences = [], rows = [];
  let largestGap = 0;
  for (const [i, band] of bands.entries()) {
    if (band.count < minimumGroup) continue;
    const average = band.scoreSum / band.count, actual = band.events / band.count, gap = average - actual;
    largestGap = Math.max(largestGap, Math.abs(gap));
    sentences.push("In the " + labels[i] + " range, the average prediction was " + percent(average) +
      " and the event happened in " + band.events + " of " + band.count + " entries (" + percent(actual) + ").");
    rows.push([labels[i][0].toUpperCase() + labels[i].slice(1), band.count.toLocaleString("en"), percent(average),
      band.events.toLocaleString("en") + " of " + band.count.toLocaleString("en") + " (" + percent(actual) + ")",
      Math.abs(gap) < .05 ? "Close" : "Estimate " + points(Math.abs(gap)) + " points too " + (gap > 0 ? "high" : "low")]);
  }
  if (!sentences.length) return {};
  const finding = card("chances", "Did the predicted chances match what happened?", sentences.join(" "),
    largestGap >= .15 ? "Use the chance ranges as a rough guide until you check the size of this difference on fresh entries." :
      "Keep tracking the average predicted chance alongside the share that actually happens in each range.",
    "For each range with enough completed entries, compare the average prediction with the number of events divided by the number of entries.");
  // The same numbers as `evidence`, laid out for screens and reports that can show a table.
  finding.summary = "Past entries are grouped by the chance the check gave them. When the check is well tuned, the estimated chance and how often it really happened are close.";
  finding.table = {headers: ["Chance the check gave", "Past entries in this group", "Average estimated chance", "How often it really happened", "How close"], rows};
  return {gap: largestGap, finding};
}

function cutoffOptions(records, cutoff, current) {
  const bins = Array.from({length:21}, () => ({events:0, other:0}));
  for (const {score, event} of records) {
    let bin = Math.floor(score * 20);
    if (score < bin / 20) bin--;
    if (bin < 20 && score >= (bin + 1) / 20) bin++;
    bins[bin][event ? "events" : "other"]++;
  }
  const currentFlags = current.caught + current.falseAlarms;
  const minChange = Math.max(3, Math.ceil(current.count * .05)), aim = Math.max(minChange, current.count * .1);
  let caught = 0, falseAlarms = 0, lower, higher;
  for (let i = 20; i >= 0; i--) {
    caught += bins[i].events;
    falseAlarms += bins[i].other;
    const change = Math.abs(caught + falseAlarms - currentFlags), distance = Math.abs(change - aim);
    if (change < minChange) continue;
    const candidate = {cut: i / 20, change, caught, falseAlarms, distance};
    const previous = candidate.cut < cutoff ? lower : higher;
    // Pick a manageable change in list size, independently of the observed outcomes.
    if (previous && (distance > previous.distance || (distance === previous.distance &&
        Math.abs(candidate.cut - cutoff) >= Math.abs(previous.cut - cutoff)))) continue;
    if (candidate.cut < cutoff) lower = candidate;
    if (candidate.cut > cutoff) higher = candidate;
  }
  const sentences = [];
  if (lower) sentences.push("At " + percent(lower.cut) + ", " + lower.change + " more entries would be flagged, with " +
    (lower.caught - current.caught) + " extra real events found and " + (lower.falseAlarms - current.falseAlarms) + " extra false alarms.");
  if (higher) sentences.push("At " + percent(higher.cut) + ", " + higher.change + " fewer entries would be flagged, with " +
    (current.caught - higher.caught) + " real events no longer caught and " + (current.falseAlarms - higher.falseAlarms) + " false alarms avoided.");
  if (!sentences.length) return null;
  return card("cutoff", "What would a longer or shorter review list change?",
    "The current cutoff of " + percent(cutoff) + " flags " + currentFlags + " of " + current.count + " entries. " + sentences.join(" "),
    "Choose a trial list size based on your review capacity and the cost of a missed event.",
    "Keep the chosen cutoff fixed on a fresh set and count real events found and extra reviews needed.");
}

function stability(checks, chronological) {
  const base = checks.test;
  let largest;
  for (const key of ["oot", "etrc"]) {
    const peer = checks[key];
    if (peer.count < minimumGroup || Math.min(peer.events, peer.count - peer.events) < minimumClass) continue;
    const period = chronological ? (key === "oot" ? "the later period" : "the last period") :
      (key === "oot" ? "the first separate group" : "the second separate group");
    const options = [
      {meaning:"real events caught", first:base.caught, total:base.events, other:peer.caught, outOf:peer.events},
      {meaning:"other entries incorrectly flagged", first:base.falseAlarms, total:base.count-base.events,
        other:peer.falseAlarms, outOf:peer.count-peer.events},
    ];
    for (const option of options) {
      const gap = Math.abs(option.first / option.total - option.other / option.outOf);
      if (!largest || gap > largest.gap) largest = {...option, period, gap, rows: peer.count};
    }
  }
  if (!largest) return {};
  const {first, total, other, outOf, meaning, period, gap, rows} = largest;
  return {gap, finding: card("stability", "Did the check work similarly elsewhere?",
    "The largest difference across the eligible checks was in the share of " + meaning + ". It was " + first + " of " +
      total + " (" + percent(first / total) + ") in the main check and " + other + " of " + outOf + " (" +
      percent(other / outOf) + ") in " + period + "." + (rows < minimumTest ? " That set had only " + rows + " entries." : ""),
    gap >= .15 ? "Review how the work was recorded in the two sets and whether the mix of entries changed." :
      "Keep checking new sets as they finish so a future change is visible.",
    "Use the same cutoff and outcome definition for each set. Record both the number of real events missed and the share of other entries incorrectly flagged.")};
}

const monitoringTasks = {
  confidence: ["Record the next set of known outcomes", "Set aside incoming entries before reviewing their predictions. Add the actual outcome once enough time has passed."],
  "blind-spot": ["Track missed events in both ranges", "Keep a running count of actual events and missed events in each of the two ranges."],
  stability: ["Compare the next group with the earlier check", "Use the same outcome definition, review cutoff and recording window in each completed group."],
  chances: ["Check the predicted chance ranges", "For each chance range, record its average prediction, number of completed entries and number of events."],
  cutoff: ["Measure the workload at the proposed cutoff", "Record the review capacity and choose a trial cutoff before collecting the next set of known outcomes."],
};

function monitoringCheck(finding) {
  const [title, action] = monitoringTasks[finding.id];
  return {...finding, title, action};
}

export function predictionIntelligence(entry, setup = null) {
  if (!entry?.model) return {cards: [], monitoring: []};
  const model = entry.model, cutoff = model.threshold;
  const date = setup?.dateColumn || "", id = setup?.idColumn || setup?.predictionContext?.idColumn || model.predictionContext?.idColumn || "";
  const previous = cache.get(entry);
  if (previous && previous.cutoff === cutoff && previous.date === date && previous.id === id) return previous.result;
  const checks = heldOut(entry, cutoff), basic = confidence(checks.test);
  let cards = [basic], monitoring = [basic];
  if (hasSupport(checks.test)) {
    const excluded = new Set([model.target, date, id].map(normalize));
    const [segment, blindSpot] = compareSegments(entry, checks.records, cutoff, excluded);
    const calibration = chances(checks.records, cutoff), elsewhere = stability(checks, Boolean(date));
    const cutoffCard = cutoffOptions(checks.records, cutoff, checks.test);
    cards = [blindSpot, segment, calibration.finding, cutoffCard, elsewhere.finding, basic].filter(Boolean);
    // Prioritize supported signs of trouble, then make room for measuring ordinary future performance.
    const priorities = [blindSpot, elsewhere.gap >= .15 && elsewhere.finding, calibration.gap >= .15 && calibration.finding,
      basic, cutoffCard, calibration.finding];
    monitoring = [...new Set(priorities.filter(Boolean))].slice(0, 3);
  }
  const result = {cards, monitoring: monitoring.map(monitoringCheck)};
  cache.set(entry, {cutoff, date, id, result});
  return result;
}
