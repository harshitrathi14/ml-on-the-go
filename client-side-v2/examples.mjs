import {dateValue} from "./data.mjs";
import {numericValue} from "./model.mjs";

// Each example is generated in this tab. Completed outcomes are available only on historical rows.
const business = "Small business", household = "Home and travel";
const money = value => value.toFixed(2);
const yesNo = (random, probability) => random() < probability ? "yes" : "no";
const dateFor = i => new Date(Date.UTC(2025, 0, 1 + i)).toISOString().slice(0, 10);

const examples = [
  {
    id:"shop-sales", group:business, question:"What seems to affect how much my customers spend?",
    sheet:"Use one row per completed order with its date and amount. Include discounts, shop location or customer groups if you already record them.",
    action:"Check which differences repeat, try one small change and compare both sales and profit with your usual approach.",
    count:2192,
    row({integer,pick},i) {
      const date=new Date(Date.UTC(2023,0,1+Math.floor(i/2)));
      const month=date.getUTCMonth(), location=pick(["Market Street","Station Road","Lakeside"]);
      const discount=pick([0,5,10,15]), customer=pick(["New","Returning","Member"]);
      const units=integer(1,4) + (month===11 ? 3 : month===10 ? 1 : 0) + (customer==="Member" ? 1 : 0);
      const price=integer(1500,3500) + (location==="Station Road" ? 650 : 0);
      return {sale_date:date.toISOString().slice(0,10), location, buyer_age:integer(19,79),customer_type:customer,
        discount_pct:discount,units_sold:units,sales_amount:money(units*price*(1-discount/100)),currency:"INR"};
    },
  },
  {
    id: "late-invoices", group: business, question: "Which invoices might be paid late?",
    sheet: "Use one row per issued invoice. Record its amount, payment terms and earlier late payments, then record whether payment missed its due date.",
    action: "Review a short reminder list before invoices fall due. Compare it with your usual reminder process.",
    context: {unit:"One issued invoice", definition:"Payment was still outstanding at the invoice due date.", horizon:"From issue to the agreed due date", asOf:"At issue, before sending a reminder"},
    row({integer, random}) {
      const prior = integer(0, 5), days = integer(1, 4) * 7;
      return {invoice_amount: money(integer(2, 70) * 25), payment_terms_days:days, earlier_late_payments:prior,
        overdue_at_due_date:yesNo(random, .08 + prior * .12 + (days < 14 ? .07 : 0))};
    },
  },
  {
    id: "stockouts", group: business, question: "Which products might run out this week?",
    sheet: "Use one row per product and stock check. Record units on hand, units sold in the last week, supplier lead time, and whether stock reached zero in the following seven days.",
    action: "Check the shelf and supplier lead time for the highest-ranked items before placing a reorder.",
    context: {unit:"One product at a stock check", definition:"Available stock reached zero during the following seven days.", horizon:"The following 7 days", asOf:"At the stock check"},
    row({integer, random}) {
      const stock = integer(2, 36), sales = integer(3, 26), lead = integer(1, 7);
      return {stock_on_hand:stock, units_sold_last_week:sales, supplier_lead_days:lead,
        stocked_out_next_7d:yesNo(random, stock < sales ? .58 + lead * .035 : .08 + lead * .015)};
    },
  },
  {
    id:"missed-appointments", group:business, question:"Which salon bookings might be missed?",
    sheet:"Use one row per salon appointment. Record the time between booking and the visit, the time slot, previous missed visits and whether the appointment was missed.",
    action:"Try a reminder for a small group of upcoming bookings and check whether attendance improves.",
    context:{unit:"One booked salon appointment",definition:"The customer did not attend the scheduled appointment.",horizon:"At the scheduled appointment",asOf:"When the appointment is booked"},
    row({integer,pick,random}) {
      const lead=integer(1,28), prior=integer(0,3);
      return {booking_lead_days:lead,time_slot:pick(["Morning","Afternoon","Evening"]),previous_missed_visits:prior,
        missed_appointment:yesNo(random,.06 + lead / 120 + prior * .13)};
    },
  },
  {
    id:"late-deliveries", group:business, question:"Which deliveries might miss the promised time?",
    sheet:"Use one row per delivery. Enter the distance, number of stops, minutes promised and whether the delivery arrived late.",
    action:"Review the tightest delivery promises with dispatch before assigning the route.",
    context:{unit:"One scheduled delivery",definition:"Delivery arrived after the promised time.",horizon:"Until the promised delivery time",asOf:"When dispatch schedules the delivery"},
    row({integer,random}) {
      const km=integer(2,35),stops=integer(1,8),minutes=integer(4,14)*10;
      return {route_km:km,planned_stops:stops,promised_minutes:minutes,
        arrived_late:yesNo(random,km*2+stops*6>minutes ? .74 : .16)};
    },
  },
  {
    id:"bakery-waste", group:business, question:"Which baked goods are left over at closing?",
    sheet:"Use one row per item and day. Count units baked and unsold at closing and use the same unit throughout.",
    action:"Try a smaller final batch of the item with the most leftovers on a comparable day. Count what remains and whether it sells out early.",
    row({integer,pick}) {
      const product=pick(["Rolls","Muffins","Loaves"]), batches=integer(3,12);
      return {product,units_baked:batches*6,unsold_units:integer(0,product==="Loaves" ? 8 : 5)};
    },
  },
  {
    id:"late-commute", group:household, question:"Which commutes might take more than 45 minutes?",
    sheet:"Use one row per commute. Record your route, departure hour and rain forecast at departure. Later, mark trips that actually took over 45 minutes.",
    action:"Compare routes and departure windows that worked for you. Try an earlier departure and record the result.",
    context:{unit:"One commute",definition:"Door-to-door travel time exceeded 45 minutes.",horizon:"Until arrival",asOf:"Immediately before leaving"},
    row({integer,pick,random}) {
      const route=pick(["Cross-town","Riverside","Ring road"]),hour=integer(7,10),rain=integer(0,10)*10;
      return {route,departure_hour:hour,forecast_rain_pct:rain,
        exceeded_45_minutes:yesNo(random,.09 + (hour===8 ? .27 : 0) + (route==="Cross-town" ? .2 : 0) + rain/400)};
    },
  },
  {
    id:"grocery-spending", group:household, question:"How much do I spend on each grocery trip?",
    sheet:"Use one row per receipt. Record the date, shop, item count and final amount in one currency.",
    action:"Review your highest receipts for repeat purchases you could change, then compare your next few trips with your usual spend.",
    row({integer,pick}) {
      const items=integer(4,30);
      return {shop:pick(["Corner shop","Market","Supermarket"]),item_count:items,
        receipt_amount:money(items * (integer(90,440)/100)),currency:"USD"};
    },
  },
  {
    id:"home-electricity", group:household, question:"How does my daily electricity use change?",
    sheet:"Use one row per day. Record electricity consumed that day in kWh and the outdoor temperature. For a cumulative meter, first subtract consecutive readings.",
    action:"Check what was running on the peak dates. Try one routine change and compare a week of readings under similar weather.",
    row({integer}) {
      const temperature=integer(8,34);
      return {outdoor_temperature_c:temperature,electricity_kwh:(integer(45,120)/10 + Math.max(0,temperature-20)*.42).toFixed(1)};
    },
  },
  {
    id:"fuel-use", group:household, question:"How much fuel do my different routes use?",
    sheet:"Use one row per measured trip. Record distance in km and litres actually consumed. Calculate litres per 100 km as 100 times litres divided by km.",
    action:"Try the lower-use route on a comparable trip. Record both fuel and travel time before deciding whether to switch.",
    row({integer,pick}) {
      const route=pick(["City","Highway","Mixed"]),km=integer(15,220);
      const rate=(route==="City" ? 8 : route==="Highway" ? 5 : 6.5) + integer(0,20)/10;
      const litres=Number((km*rate/100).toFixed(2));
      return {route,distance_km:km,litres_used:litres.toFixed(2),litres_per_100km:(100*litres/km).toFixed(2)};
    },
  },
  {
    id:"water-use", group:household, question:"Which days use the most household water?",
    sheet:"Record one row per day with litres used and laundry loads. Convert a running meter reading to daily use by subtracting the prior reading.",
    action:"Check laundry, watering and other uses on the peak dates. Try one change and compare the next readings with similar days.",
    row({integer}) {
      const loads=integer(0,3);
      return {laundry_loads:loads,water_used_litres:integer(110,350)+loads*45};
    },
  },
];

export function exampleList() {
  return examples.map(({id,group,question,sheet,action,context}) => ({id,group,question,sheet,action,predictive:Boolean(context)}));
}

export function exampleData(id) {
  const example = examples.find(item=>item.id===id);
  if (!example) throw new Error("Select an available example.");
  let state=1779033703;
  for (const ch of id) state=(Math.imul(state,31)+ch.charCodeAt(0))>>>0;
  const random=()=>((state=(Math.imul(state,1664525)+1013904223)>>>0)/4294967296);
  const integer=(min,max)=>min+Math.floor(random()*(max-min+1));
  const generator={random,integer,pick:values=>values[integer(0,values.length-1)]};
  const rows = Array.from({length:example.count ?? 160},(_,i)=>{
    const measurements=example.row(generator,i);
    const values=measurements.sale_date ? measurements : {observed_on:dateFor(i),...measurements};
    return Object.fromEntries(Object.entries(values).map(([column,value])=>[column,String(value)]));
  });
  return {name:"Example · "+example.id+".csv",exampleId:example.id,columns:Object.keys(rows[0]),rows,
    ...(example.context ? {exampleContext:{...example.context}} : {})};
}

export function mountExamples(container,{onTry}) {
  const doc=container.ownerDocument;
  const shortcuts=doc.createElement("div");
  shortcuts.className="example-quick";
  const featured = [
    ["shop-sales", "Shop sales", "bag"],
    ["bakery-waste", "Bakery", "loaf"],
    ["late-invoices", "Invoices", "receipt"],
  ];
  for (const [id, category, symbol] of featured) {
    const example = examples.find(item => item.id === id);
    const choice = doc.createElement("button");
    choice.type = "button";
    choice.className = "example-shortcut";
    choice.setAttribute("aria-label", example.question);

    const icon = doc.createElement("span");
    icon.className = "case-icon case-icon-" + symbol;
    icon.setAttribute("aria-hidden", "true");
    icon.append(doc.createElement("i"));
    const copy = doc.createElement("span");
    copy.className = "case-copy";
    const topic = doc.createElement("span");
    topic.className = "case-category";
    topic.textContent = category;
    const question = doc.createElement("span");
    question.className = "case-question";
    question.textContent = example.question;
    copy.append(topic, question);
    choice.append(icon, copy);
    choice.addEventListener("click", () => {
      select.value = id;
      update();
      onTry(exampleData(id));
    });
    shortcuts.append(choice);
  }
  const disclosure=doc.createElement("details"), title=doc.createElement("summary");
  disclosure.className="guide-details";
  title.textContent="More examples";
  const field=doc.createElement("label"), select=doc.createElement("select");
  field.className="field";field.append("What would you like to find out?",select);
  for (const category of [business,household]) {
    const group=doc.createElement("optgroup");group.label=category;
    for (const example of examples.filter(item=>item.group===category)) group.append(new Option(example.question,example.id));
    select.append(group);
  }
  const information=doc.createElement("dl"), sheet=doc.createElement("dd"), action=doc.createElement("dd");
  const sheetTitle=doc.createElement("dt"),actionTitle=doc.createElement("dt");
  information.className="guide-examples";
  sheetTitle.textContent="What to record";actionTitle.textContent="How to use the result";
  information.append(sheetTitle,sheet,actionTitle,action);
  const button=doc.createElement("button");button.className="button secondary";button.type="button";button.textContent="Try this example";
  const scope=doc.createElement("p");scope.className="hint";
  function update() {
    const example=examples.find(item=>item.id===select.value);
    sheet.textContent=example.sheet;action.textContent=example.action;
    scope.textContent=example.context ? "This fictional sheet includes historical yes/no outcomes for comparing predictive models." :
      "This fictional sheet is for exploring recorded values. Open it to see highlights immediately.";
  }
  select.addEventListener("change",update);
  button.addEventListener("click",()=>onTry(exampleData(select.value)));
  disclosure.append(title,field,information,scope,button);
  container.replaceChildren(shortcuts,disclosure);
  update();
}

const rounded = number => number.toLocaleString("en", {maximumFractionDigits:2});
const normalize = text => String(text ?? "").toLowerCase().replace(/[^a-z0-9]+/g, " ").trim();
const valueOf = (row,column) => numericValue(String(row[column] ?? "").trim());
const dayOf = row => {
  const date = dateValue(row.observed_on);
  return Number.isFinite(date) ? new Date(date).toISOString().slice(0,10) : "";
};
const inputShapes = {
  "bakery-waste": {columns:["product","units_baked","unsold_units"], asks:/left ?over|unsold|bakery waste/},
  "fuel-use": {columns:["route","distance_km","litres_used"], asks:/(?:fuel|petrol|diesel|litres|liters).*(?:route|100 km)|route.*(?:fuel|petrol|diesel|litres|liters)/},
  "grocery-spending": {columns:["receipt_amount","currency","shop"], asks:/grocery trip|grocery spend|receipt cost|typical receipt|cost per trip/},
  "water-use": {columns:["observed_on","water_used_litres"], asks:/(?:most|highest|peak|days).*water|water.*(?:most|highest|peak|days)/},
  "home-electricity": {columns:["observed_on","electricity_kwh"], asks:/electricity|daily kwh/},
};

function groupedResult(rows,id) {
  const bakery = id === "bakery-waste", group = bakery ? "product" : "route";
  const groups = new Map();
  for (const row of rows) {
    const name = String(row[group] ?? "").trim();
    const amount = valueOf(row, bakery ? "unsold_units" : "litres_used");
    const total = valueOf(row, bakery ? "units_baked" : "distance_km");
    if (!name || !Number.isFinite(amount) || !Number.isFinite(total) || amount < 0 || total <= 0 || (bakery && amount > total)) continue;
    const saved = groups.get(name) || {name, amount:0, total:0};
    saved.amount += amount; saved.total += total; groups.set(name,saved);
  }
  const ranked = [...groups.values()].map(g => ({...g, rate:100*g.amount/g.total}));
  const by = bakery ? "amount" : "rate";
  ranked.sort((a,b)=>b[by]-a[by] || a.name.localeCompare(b.name,"en"));
  if (!ranked.length) return "";
  const top = ranked[0], ties = ranked.filter(g=>Math.abs(g[by]-top[by])<1e-9);
  const leaders = ties.slice(0,3).map(g=>g.name).join(", ") + (ties.length>3 ? " and "+(ties.length-3)+" more" : "");
  if (bakery) {
    const opener = ties.length > 1 ? leaders + " tied for most leftovers with " + rounded(top.amount) + " unsold units each." :
      top.name + " had the most leftovers, with " + rounded(top.amount) + " unsold out of " + rounded(top.total) + " baked (" + rounded(top.rate) + "%).";
    return opener + (ranked.length>1 ? " Unsold totals by product, highest first, were " +
      ranked.slice(0,5).map(g=>g.name + " " + rounded(g.amount)).join(", ") + "." : "");
  }
  return leaders + (ties.length > 1 ? " tied for the highest fuel use per 100 km." : " had the highest fuel use per 100 km.") +
    " Based on total litres divided by total distance for each route, " + ranked.slice(0,5)
      .map(g=>g.name + " used " + rounded(g.rate) + " L/100 km").join(", ") + ".";
}

function groceryResult(rows) {
  const amounts = [], units = new Set();
  for (const row of rows) {
    const amount = valueOf(row,"receipt_amount");
    if (!Number.isFinite(amount) || amount < 0) continue;
    amounts.push(amount); units.add(String(row.currency ?? "").trim().toUpperCase());
  }
  if (!amounts.length) return "";
  if (units.size !== 1 || !/^[A-Z]{3}$/.test([...units][0])) return "The receipts contain mixed or missing currency codes. Choose one currency before comparing trip costs.";
  amounts.sort((a,b)=>a-b);
  const n = amounts.length, unit = [...units][0];
  const median = (amounts[Math.floor((n-1)/2)] + amounts[Math.floor(n/2)]) / 2;
  return "A typical grocery trip cost " + rounded(median) + " " + unit + " (the median of " + n + " receipts). The lowest was " +
    rounded(amounts[0]) + " " + unit + " and the highest was " + rounded(amounts.at(-1)) + " " + unit + ".";
}

function dailyResult(rows,id) {
  const water = id === "water-use", unit = water ? "litres" : "kWh", days = new Map();
  for (const row of rows) {
    const day = dayOf(row), value = valueOf(row,water ? "water_used_litres" : "electricity_kwh");
    if (!day || !Number.isFinite(value) || value < 0) continue;
    if (days.has(day)) return "There is more than one reading for " + day + ". Prepare one daily consumption total per date before comparing days.";
    days.set(day,value);
  }
  const ordered = [...days].sort(([a],[b])=>a.localeCompare(b,"en")), peaks = ordered.slice().sort((a,b)=>b[1]-a[1]);
  if (!peaks.length) return "";
  const top = peaks[0], leaders = peaks.filter(([,v])=>v===top[1]);
  let answer = (water ? "Water use" : "Electricity use") + " peaked at " + rounded(top[1]) + " " + unit + " on " +
    leaders.slice(0,3).map(([d])=>d).join(", ") + (leaders.length>3 ? " and " + (leaders.length-3) + " other dates" : "") + ".";
  if (water && peaks.length>1) return answer + " The highest recorded daily totals were " +
    peaks.slice(0,3).map(([d,v])=>d+" ("+rounded(v)+" L)").join(", ")+".";
  const n = Math.min(7,Math.floor(days.size/2));
  if (!water && n) {
    const avg = arr => arr.reduce((sum,[,v])=>sum+v,0)/arr.length;
    answer = "Average daily electricity use was " + rounded(avg(ordered.slice(0,n))) + " kWh over the first " + n +
      " recorded days and " + rounded(avg(ordered.slice(-n))) + " kWh over the last " + n + ". " + answer;
  }
  return answer;
}

export function descriptiveResult(data, question = "") {
  if (!data?.rows?.length || !data.columns) return null;
  const q = normalize(question);
  const matches = examples.filter(e => {
    const shape = inputShapes[e.id];
    return shape && (!data.exampleId || e.id === data.exampleId) && shape.columns.every(c=>data.columns.includes(c)) &&
      (!q || q === normalize(e.question) || shape.asks.test(q));
  });
  if (matches.length !== 1) return null;
  const example = matches[0], id = example.id;
  const answer = id==="bakery-waste" || id==="fuel-use" ? groupedResult(data.rows,id) :
    id==="grocery-spending" ? groceryResult(data.rows) : dailyResult(data.rows,id);
  if (!answer) return null;
  const action = answer.includes("mixed or missing currency") ? "Filter the receipts to a single currency and compare the trips again." :
    answer.startsWith("There is more than one reading") ? "Check for duplicate rows and enter the amount used on each day." : example.action;
  return {question:example.question,answer,action};
}
