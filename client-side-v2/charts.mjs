// Small charts drawn on this device. Marks carry colour; every label stays in ink
// colours, and each chart has its numbers in words or a table beside it.
import { dateValue } from "./data.mjs";
import { numericValue } from "./model.mjs";

export const chartColors = { main: "#2f8f6f", contrast: "#c2410c" }; // validated pair for light surfaces
const SVG = "http://www.w3.org/2000/svg";
const cell = value => String(value ?? "").trim();
const words = name => String(name).replace(/([a-z0-9])([A-Z])/g, "$1 $2").toLowerCase().replace(/[^a-z0-9]+/g, " ").trim();
const readable = name => String(name).replace(/([a-z])([A-Z])/g, "$1 $2").replace(/[_-]+/g, " ").trim();
const totalled = /\b(?:revenue|sales|spend|spent|cost|fare|price|amount|profit|turnover|units|quantity|qty|visits|orders|total|expense|expenses)\b/;
const personal = /\b(?:id|uuid|ssn|phone|email|birth|dob|age|year|zip|pin|postcode|latitude|longitude)\b/;
const full = new Intl.NumberFormat("en", { maximumFractionDigits: 2 });
const short = new Intl.NumberFormat("en", { notation: "compact", maximumSignificantDigits: 3 });
const monthLabel = key => new Date(key + "-01T00:00:00Z").toLocaleDateString("en", { month: "short", year: "numeric", timeZone: "UTC" });
const dayLabel = key => new Date(key + "T00:00:00Z").toLocaleDateString("en", { day: "numeric", month: "short", year: "numeric", timeZone: "UTC" });

function node(doc, tag, text, className) {
  const el = doc.createElement(tag);
  if (text) el.textContent = text;
  if (className) el.className = className;
  return el;
}
function svgNode(doc, tag, attributes, text) {
  const el = doc.createElementNS(SVG, tag);
  for (const [name, value] of Object.entries(attributes)) el.setAttribute(name, String(value));
  if (text) el.textContent = text;
  return el;
}

// Picks one amount and one date column and totals (or averages) it by month or by day.
export function trendSeries(data, detected) {
  const columns = detected?.columns || [];
  const date = columns.find(c => c.type === "date" && c.name === detected.dateColumn) ||
    columns.find(c => c.type === "date" && c.role === "time");
  const measures = columns.filter(c => c.type === "numeric" && c.role === "predictor" && c.unique > 2 && !personal.test(words(c.name)));
  const measure = measures.find(c => totalled.test(words(c.name))) || measures[0];
  if (!date || !measure || !data?.rows?.length) return null;
  const sum = totalled.test(words(measure.name));
  const months = new Map(), days = new Map();
  for (const row of data.rows) {
    const value = numericValue(cell(row[measure.name])), stamp = dateValue(row[date.name]);
    if (!Number.isFinite(value) || !Number.isFinite(stamp)) continue;
    const day = new Date(stamp).toISOString().slice(0, 10);
    for (const [bucket, key] of [[months, day.slice(0, 7)], [days, day]]) {
      const entry = bucket.get(key) || { total: 0, count: 0 };
      entry.total += value; entry.count++;
      bucket.set(key, entry);
    }
  }
  const byMonth = months.size >= 3;
  if (!byMonth && (days.size < 3 || days.size > 62)) return null;
  const points = [...(byMonth ? months : days)].sort((a, b) => a[0] < b[0] ? -1 : 1).map(([key, entry]) => ({
    key, label: byMonth ? monthLabel(key) : dayLabel(key), value: sum ? entry.total : entry.total / entry.count, rows: entry.count }));
  if (!points.every(point => Number.isFinite(point.value))) return null;
  const subject = (sum ? "Total " : "Average ") + readable(measure.name);
  return { measure: measure.name, date: date.name, period: byMonth ? "month" : "day", aggregate: sum ? "total" : "average",
    title: subject + " by " + (byMonth ? "month" : "day"), points };
}

function niceCeiling(value) {
  if (!(value > 0)) return 1;
  const power = 10 ** Math.floor(Math.log10(value));
  for (const step of [1, 2, 2.5, 5, 10]) if (step * power >= value) return step * power;
  return 10 * power;
}

export function lineChart(doc, series) {
  const figure = node(doc, "figure", "", "chart");
  figure.append(node(doc, "figcaption", series.title, "chart-title"));
  const { points } = series;
  const low = Math.min(0, ...points.map(p => p.value)), top = niceCeiling(Math.max(...points.map(p => p.value), 0) - low) + low;
  const W = 640, H = 230, left = 52, right = 620, upper = 16, base = 190;
  const x = i => points.length === 1 ? (left + right) / 2 : left + (right - left) * i / (points.length - 1);
  const y = value => base - (base - upper) * (value - low) / (top - low || 1);
  const svg = svgNode(doc, "svg", { viewBox: "0 0 " + W + " " + H, role: "img", "aria-label": series.title + ". " + describeTrend(series) });
  for (const fraction of [0, .5, 1]) {
    const value = low + (top - low) * fraction;
    svg.append(svgNode(doc, "line", { x1: left, x2: right, y1: y(value), y2: y(value), class: "chart-grid" }),
      svgNode(doc, "text", { x: left - 8, y: y(value) + 4, "text-anchor": "end", class: "chart-axis" }, short.format(value)));
  }
  const ticks = [...new Set([0, Math.floor((points.length - 1) / 2), points.length - 1])];
  for (const i of ticks) {
    svg.append(svgNode(doc, "text", { x: x(i), y: base + 20, class: "chart-axis",
      "text-anchor": i === 0 ? "start" : i === points.length - 1 ? "end" : "middle" }, points[i].label));
  }
  const path = points.map((p, i) => x(i).toFixed(1) + "," + y(p.value).toFixed(1)).join(" ");
  svg.append(svgNode(doc, "polygon", { points: left + "," + y(low) + " " + path + " " + x(points.length - 1).toFixed(1) + "," + y(low), fill: chartColors.main, opacity: .1 }),
    svgNode(doc, "polyline", { points: path, fill: "none", stroke: chartColors.main, "stroke-width": 2, "stroke-linejoin": "round", "stroke-linecap": "round" }));
  const guide = svgNode(doc, "line", { y1: upper, y2: base, class: "chart-grid", visibility: "hidden" });
  const marker = svgNode(doc, "circle", { r: 5, fill: chartColors.main, stroke: "#fff", "stroke-width": 2 });
  svg.append(guide, marker);
  const readout = node(doc, "p", "", "chart-readout");
  readout.setAttribute("aria-hidden", "true");
  function show(i, hovering) {
    const point = points[i];
    marker.setAttribute("cx", x(i)); marker.setAttribute("cy", y(point.value));
    guide.setAttribute("x1", x(i)); guide.setAttribute("x2", x(i));
    guide.setAttribute("visibility", hovering ? "visible" : "hidden");
    readout.textContent = point.label + ": " + full.format(point.value) + " · " + point.rows.toLocaleString("en") + (point.rows === 1 ? " row" : " rows");
  }
  const nearest = event => {
    const box = svg.getBoundingClientRect();
    if (!box.width) return points.length - 1;
    const position = (event.clientX - box.left) / box.width * W;
    return Math.max(0, Math.min(points.length - 1, Math.round((position - left) / ((right - left) / Math.max(1, points.length - 1)))));
  };
  svg.addEventListener("pointermove", event => show(nearest(event), true));
  svg.addEventListener("pointerdown", event => show(nearest(event), true));
  svg.addEventListener("pointerleave", () => show(points.length - 1, false));
  show(points.length - 1, false);
  figure.append(svg, readout, node(doc, "p", describeTrend(series), "chart-note"));
  const details = node(doc, "details", "", "guide-details chart-table");
  details.append(node(doc, "summary", "See these numbers as a table"));
  const table = doc.createElement("table"), head = table.createTHead().insertRow();
  for (const name of [series.period === "month" ? "Month" : "Day", series.title.split(" by ")[0], "Rows"]) {
    const th = doc.createElement("th"); th.scope = "col"; th.textContent = name; head.append(th);
  }
  const body = table.createTBody();
  for (const point of points) {
    const row = body.insertRow();
    for (const value of [point.label, full.format(point.value), point.rows.toLocaleString("en")]) row.insertCell().textContent = value;
  }
  const box = node(doc, "div", "", "scroll-box"); box.append(table); details.append(box);
  figure.append(details);
  return figure;
}

export function describeTrend(series) {
  const { points } = series;
  let high = points[0], lowPoint = points[0];
  for (const point of points) { if (point.value > high.value) high = point; if (point.value < lowPoint.value) lowPoint = point; }
  return "Highest in " + high.label + " (" + full.format(high.value) + "), lowest in " + lowPoint.label + " (" + full.format(lowPoint.value) +
    "), across " + points.length + " " + series.period + "s.";
}

// Horizontal bars for one measure. `share` sets the length; `display` is the value shown at the tip.
export function barChart(doc, items, label) {
  const list = node(doc, "ol", "", "chart-bars");
  if (label) list.setAttribute("aria-label", label);
  const longest = Math.max(...items.map(item => item.share), 0) || 1;
  for (const item of items) {
    const row = node(doc, "li");
    row.title = item.label + ": " + item.display;
    const track = node(doc, "span", "", "chart-track"), bar = node(doc, "span", "", "chart-bar");
    bar.style.width = Math.max(1, 100 * item.share / longest).toFixed(1) + "%";
    bar.style.background = chartColors.main;
    track.append(bar);
    row.append(node(doc, "span", item.label, "chart-label"), node(doc, "span", item.display, "chart-value"), track);
    list.append(row);
  }
  return list;
}

// Two stacked bars that show what a review list of a given length catches and costs.
export function tradeoffChart(doc, { caught, missed, falseAlarms, past = false }) {
  const figure = node(doc, "figure", "", "chart tradeoff");
  const legend = node(doc, "p", "", "chart-legend");
  for (const [name, color] of [["Real events", chartColors.main], ["Not real events", chartColors.contrast]]) {
    const key = node(doc, "span", "", "chart-key"), swatch = node(doc, "i");
    swatch.style.background = color;
    key.append(swatch, name); legend.append(key);
  }
  figure.append(legend);
  function stack(title, parts) {
    const total = parts.reduce((sum, part) => sum + part.count, 0);
    const row = node(doc, "div", "", "chart-stack-row");
    row.append(node(doc, "span", title, "chart-label"));
    const bar = node(doc, "div", "", "chart-stack");
    for (const part of parts) {
      if (!part.count) continue;
      const segment = node(doc, "span");
      segment.style.flex = part.count + " 0 0";
      segment.style.background = part.color;
      if (part.faded) segment.style.opacity = ".35";
      segment.title = part.name + ": " + part.count.toLocaleString("en");
      bar.append(segment);
    }
    if (!total) bar.append(node(doc, "span", "", "chart-empty"));
    row.append(bar, node(doc, "span", parts.map(part => part.count.toLocaleString("en") + " " + part.name.toLowerCase()).join(" · "), "chart-value"));
    return row;
  }
  figure.append(
    stack(past ? "Of the real events in those past entries" : "Of the real events", [{ name: "Caught", count: caught, color: chartColors.main }, { name: "Missed", count: missed, color: chartColors.main, faded: true }]),
    stack(past ? "Of the past entries this cutoff flagged" : "On your review list", [{ name: "Real", count: caught, color: chartColors.main }, { name: "False alarms", count: falseAlarms, color: chartColors.contrast }]));
  return figure;
}
