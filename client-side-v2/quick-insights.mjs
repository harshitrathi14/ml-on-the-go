import { descriptiveResult } from "./examples.mjs";
import { salesPatternsFor, renderSalesPatterns } from "./sales-patterns.mjs";
// Descriptive results are computed from the selected table in this tab.
import { dateValue } from "./data.mjs";
import { numericValue } from "./model.mjs";

const words = name => name.replace(/([a-z0-9])([A-Z])/g, "$1 $2").toLowerCase().replace(/[^a-z0-9]+/g, " ").trim();
const format = new Intl.NumberFormat("en", { maximumSignificantDigits: 6 });
const countText = n => n.toLocaleString("en");
const pretty = name => String(name).replace(/([a-z])([A-Z])/g, '$1 $2').replace(/[_-]+/g,' ').trim();
const quote = text => "“" + text + "”";
const cell = value => String(value ?? "").trim();
const sensitive = /\b(?:id|uuid|guid|ssn|imei|email|phone|password|secret|token|credential|passport|address|account number|card number|api key|private key|full name|customer name|passenger name|employee name|birth|dob)\b|^name$/;
const privateValue = /@|:\/\/|[\x00-\x1f]|^(?:sk-|ghp_|eyJ|AKIA)|^[a-f\d]{24,}$/i;
const commercial = /\b(?:revenue|sales|spend|cost|fare|price|amount|profit|turnover)\b/;
const travel = /\b(?:duration|distance|nights|passengers|visits|units|quantity)\b/;
const grouping = /\b(?:destination|origin|product|category|route|city|status|channel|region|country)\b/;

function safeColumn(column) {
  return column && column.role !== "identifier" && column.role !== "text" &&
    ["numeric", "categorical", "boolean", "date"].includes(column.type) &&
    !sensitive.test(words(column.name)) && !privateValue.test(column.name);
}

function priority(column) {
  const name = words(column.name);
  if (column.unique === 1) return 8;
  if (column.type === "numeric" && (commercial.test(name) || travel.test(name))) return 0;
  if (column.type === "categorical" && grouping.test(name)) return 1;
  if (column.role === "target") return 2;
  if (column.type === "numeric") return 3;
  if (column.type === "date") return 4;
  return 5;
}

function median(values) {
  const sorted = values.sort((a,b) => a-b), middle = Math.floor(sorted.length / 2);
  return sorted.length % 2 ? sorted[middle] : sorted[middle - 1] / 2 + sorted[middle] / 2;
}

function dateRange(values) {
  let lo = Infinity, hi = -Infinity;
  for (const value of values) { if (value < lo) lo = value; if (value > hi) hi = value; }
  const iso = stamp => new Date(stamp).toISOString().slice(0,10);
  return lo === hi ? iso(lo) : iso(lo) + " to " + iso(hi);
}

function categoryOverview(rows, column) {
  const counts = new Map();
  let observed = 0;
  for (const row of rows) {
    const value = cell(row[column.name]);
    if (!value) continue;
    counts.set(value,(counts.get(value) || 0)+1);
    observed++;
  }
  if (!observed) return "";
  const ranked = [...counts.entries()].sort((a,b) => b[1] - a[1]);
  const [leader, frequency] = ranked[0];
  if (frequency === 1 || ranked[1]?.[1] === frequency || leader.length > 64 || privateValue.test(leader)) {
    return quote(column.name) + " has " + countText(counts.size) + " distinct values across " + countText(observed) + " populated rows.";
  }
  return quote(leader) + " is the most frequent value in " + quote(column.name) + ", appearing in " + countText(frequency) +
    " of " + countText(observed) + " populated rows (" + (frequency * 100 / observed).toFixed(1) + "%).";
}

function currencyMismatch(data, columns, chosen) {
  if (!commercial.test(words(chosen.name))) return "";
  const currency = columns.find(c => /^currency(?: code)?$|^ccy$/.test(words(c.name)));
  if (!currency) return "";
  const currencies = new Set();
  for (const row of data.rows) {
    if (cell(row[chosen.name])) currencies.add(cell(row[currency.name]).toUpperCase());
    if (currencies.size > 1) return quote(chosen.name) + " has multiple or missing units in " + quote(currency.name) +
      ". Filter to a single currency before comparing amounts.";
  }
  return "";
}

function periodComparison(rows, measure, dateColumn) {
  const months = new Map();
  for (const row of rows) {
    const value = numericValue(cell(row[measure.name])), stamp = dateValue(row[dateColumn.name]);
    if (!Number.isFinite(value) || !Number.isFinite(stamp)) continue;
    const month = new Date(stamp).toISOString().slice(0,7);
    if (!months.has(month)) months.set(month, []);
    months.get(month).push(value);
  }
  const periods = [...months.keys()].sort();
  if (periods.length < 2) return "";
  const first = periods[0], last = periods.at(-1);
  const describe = month => {
    const samples = months.get(month);
    return format.format(median(samples)) + " in " + month + " (" + countText(samples.length) + (samples.length === 1 ? " row)" : " rows)");
  };
  return "By " + quote(dateColumn.name) + ", the median " + quote(measure.name) + " was " + describe(first) + " and " + describe(last) + ".";
}

export function quickInsights(data, detected, selectedName) {
  const columns = (detected?.columns || []).filter(safeColumn).sort((a,b) => priority(a)-priority(b));
  const selected = columns.find(c => c.name === selectedName) || columns[0];
  const rowCount = data?.rows?.length ?? 0;
  if (!rowCount || !selected) return {columns:[], selected:null,
    statements:[countText(rowCount) + " rows and " + countText(data?.columns?.length ?? 0) + " columns in this table."]};
  const rows = data.rows, statements = [];
  const date = columns.find(c => c.type === "date" && c.name === detected.dateColumn) || columns.find(c => c.type === "date");
  const category = columns.find(c => c.name !== selected.name && ["boolean","categorical"].includes(c.type) &&
    c.unique > 1 && (grouping.test(words(c.name)) || c.role === "target"));
  if (selected.type === "numeric") {
    const mismatch = currencyMismatch(data,columns,selected);
    if (mismatch) statements.push(mismatch);
    else {
      const numbers = rows.map(row=>numericValue(cell(row[selected.name]))).filter(Number.isFinite);
      if (numbers.length) {
        const middle = median(numbers);
        statements.push(quote(selected.name) + " had a median of " + format.format(middle) + " across " + countText(numbers.length) +
          " populated rows. Values ranged from " + format.format(numbers[0]) + " to " + format.format(numbers.at(-1)) + ".");
        if (date) statements.push(periodComparison(rows,selected,date));
      }
    }
  } else if (selected.type === "date") {
    const dates = rows.map(row=>dateValue(row[selected.name])).filter(Number.isFinite);
    if (dates.length) statements.push(quote(selected.name) + " covers " + dateRange(dates) + " across " + countText(dates.length) + " dated rows.");
  } else statements.push(categoryOverview(rows, selected));
  if (category) statements.push(categoryOverview(rows, category));
  if (selected.missing) statements.push(countText(selected.missing) + " of " + countText(rowCount) + " rows have no value for " + quote(selected.name) + ".");
  return {columns:columns.map(c=>c.name),selected:selected.name,statements:statements.filter(Boolean)};
}

function unitFor(name, data) {
  const tokens = words(name);
  const units = {minutes:" minutes",hours:" hours",nights:" nights",days:" days",km:" km",kilometres:" km",kilometers:" km",
    miles:" miles",litres:" litres",liters:" litres",kwh:" kWh",units:" units",kg:" kg",usd:" USD",eur:" EUR",gbp:" GBP",inr:" INR"};
  for (const token of tokens.split(" ")) if (Object.hasOwn(units,token)) return units[token];
  if (!commercial.test(tokens)) return "";
  const currency = data.columns.find(name=>/^(?:currency|currency code|ccy)$/.test(words(name)));
  if (!currency) return "";
  const codes = new Set(data.rows.filter(row=>cell(row[name])).map(row=>cell(row[currency]).toUpperCase()));
  if (codes.size !== 1 || !/^[A-Z]{3}$/.test([...codes][0])) return null;
  return " " + [...codes][0];
}

function salesOverview(data,columns) {
  let measure = columns.find(c=>c.type==="numeric" && /^(?:(?:net |gross |total |daily )?(?:sales|revenue)(?: amount| value)?|sale amount|sales total)(?: (?:usd|eur|gbp|inr))?$/.test(words(c.name)));
  let isSales = true;
  if (!measure && columns.some(c=>/^(?:product|item|store|shop)$/.test(words(c.name)))) {
    measure=columns.find(c=>c.type==="numeric" && /^amount(?: (?:usd|eur|gbp|inr))?$/.test(words(c.name)));
    isSales=false;
  }
  const dates = columns.filter(c=>c.type==="date");
  const date = dates.find(c=>/\b(?:order|sale|sales|sold|transaction|receipt|business)\b/.test(words(c.name))) ||
    dates.find(c=>/^(?:date|day|observed on|observation date)$/.test(words(c.name)));
  if (!measure || !date) return null;
  const question = isSales ? "Which recorded day had the highest sales?" : "Which day had the highest recorded total?", unit=unitFor(measure.name,data);
  if (unit===null) return {question,answer:"The sheet has more than one currency or a missing currency code.",action:"Choose one currency before comparing daily sales."};
  const days = new Map();
  for (const row of data.rows) {
    const amount=numericValue(cell(row[measure.name])),stamp=dateValue(row[date.name]);
    if (!Number.isFinite(amount) || !Number.isFinite(stamp)) continue;
    const day=new Date(stamp).toISOString().slice(0,10);
    days.set(day,(days.get(day) || 0)+amount);
  }
  if (!days.size) return null;
  const sorted=[...days].sort((a,b)=>b[1]-a[1] || a[0].localeCompare(b[0],"en"));
  const maximum=sorted[0][1], tied=sorted.filter(([,total])=>Math.abs(total-maximum)<=Number.EPSILON*Math.abs(maximum)*4);
  const first=tied.slice(0,3).map(([day])=>day).join(", ") + (tied.length>3?" and "+(tied.length-3)+" other days":"");
  const unknown = unit ? "" : " (currency is unspecified)";
  const measureText=isSales ? "daily sales" : "daily total";
  return {question,answer:(tied.length===1 ? "The highest recorded "+measureText+" came to " : "The highest "+measureText+" tied at ")+
    format.format(maximum)+unit+unknown+" on "+first+". This compares the daily sums of “"+pretty(measure.name)+"” across "+days.size+
    (days.size===1?" recorded day.":" recorded days."), action:"Check which orders made up the busiest day and compare it with other days of the same week."};
}

function travelOverview(data,columns) {
  const destination=columns.find(c=>/^(?:trip |travel )?(?:destination|route)(?: city| name)?$/.test(words(c.name)) && ["categorical","boolean"].includes(c.type));
  if (!destination) return null;
  const name=words(destination.name).includes("route")?"route":"destination", question="Which "+name+" appears most in my trips?";
  return {question, answer:categoryOverview(data.rows,destination),
    action:"Compare the duration or cost of those trips with the other "+(name==="route"?"routes":"destinations")+" before changing your plans."};
}

export function sheetOverview(data, detected) {
  if (!data?.rows?.length) return null;
  const example = descriptiveResult(data);
  if (example) return example;
  const sales = salesPatternsFor(data);
  const lead = sales?.items[0];
  if (lead) return {question:sales.metric === "purchase" ? "What differed between groups of potential buyers?" :
    "What seems to affect how much my customers spend?", answer:lead.evidence, action:lead.action+" "+lead.check};
  const columns=(detected?.columns||[]).filter(safeColumn);
  const tailored=salesOverview(data,columns) || travelOverview(data,columns);
  if (tailored) return tailored;
  const target=columns.find(c=>c.name===detected?.target && c.role==="target");
  if (target && detected.labels?.length===2 && detected.positiveLabel && !privateValue.test(detected.positiveLabel) && detected.positiveLabel.length<=64) {
    const label=detected.positiveLabel, matches=data.rows.filter(r=>cell(r[target.name])===label).length;
    return {question:"How often did the recorded outcome happen?",answer:"In "+countText(matches)+" of "+countText(data.rows.length)+
      " rows ("+format.format(100*matches/data.rows.length)+"%), “"+pretty(target.name)+"” was “"+label+"”.",
      action:"To find similar cases in a new file, confirm that this is the outcome you care about, then compare predictions against records with known answers."};
  }
  const facts=quickInsights(data,detected), selected=columns.find(c=>c.name===facts.selected);
  if (!selected) return {question:"What does my sheet contain?",answer:facts.statements[0],action:"Include a date, an amount or a category to compare patterns in your records."};
  const label=pretty(selected.name), unit=unitFor(selected.name,data);
  if (selected.type==="numeric") {
    const numbers=data.rows.map(row=>numericValue(cell(row[selected.name]))).filter(Number.isFinite);
    if (numbers.length && unit!==null) {
      const mid=median(numbers);
      return {question:"What is typical for "+label+"?",answer:"The middle value for “"+label+"” was "+format.format(mid)+unit+
        " across "+countText(numbers.length)+" recorded values. They ranged from "+format.format(numbers[0])+unit+" to "+format.format(numbers.at(-1))+unit+".",
        action:"Look at the rows with the lowest and highest values to see what else was recorded on those occasions."};
    }
  }
  return {question:"What stands out in "+label+"?",answer:facts.statements[0],
    action:unit===null?"Filter to one currency before comparing the amounts.":selected.missing?"Check the rows where this column is blank before using it for a decision.":
      selected.type==="date"?"Check whether the date range covers the period you wanted to study.":"Compare the counts for each group to see which ones have enough records to investigate."};
}

export function showQuickInsights(container, data, detected) {
  container.replaceChildren();
  container.hidden = !data?.rows?.length;
  if (container.hidden) return;
  const overview = sheetOverview(data,detected);
  const block = document.createElement("div"), heading = document.createElement("h3"),
    result=document.createElement("p"), next=document.createElement("h3"), action=document.createElement("p");
  block.className="sheet-answer";heading.textContent="What happened?";
  result.textContent=overview.answer;next.textContent="What could I try?";action.textContent=overview.action;
  block.append(heading,result,next,action);container.append(block);
  const sales = salesPatternsFor(data);
  if (sales) {
    const comparisons=document.createElement("div");
    renderSalesPatterns(comparisons,sales);container.append(comparisons);
  }
  const initial=quickInsights(data,detected);
  if (!initial.columns.length) return;
  const disclosure=document.createElement("details"), title=document.createElement("summary"), results=document.createElement("ul");
  disclosure.className="guide-details column-explorer";title.textContent="Explore individual columns";disclosure.append(title);
  const field=document.createElement("label"), select=document.createElement("select");
  field.className="field";field.append("Choose a column",select);
  select.replaceChildren(...initial.columns.map(name=>new Option(pretty(name),name)));select.value=initial.selected;
  function display(summary) {
    results.replaceChildren(...summary.statements.map(text=>{const item=document.createElement("li");item.textContent=text;return item;}));
  }
  select.addEventListener("change",()=>display(quickInsights(data,detected,select.value)));
  display(initial);disclosure.append(field,results);container.append(disclosure);
}
