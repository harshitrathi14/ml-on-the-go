import { rankedDrivers } from "./drivers.mjs";
import { numericValue } from "./model.mjs";

const cache = new WeakMap();
const pretty = text => String(text ?? "").replace(/([a-z0-9])([A-Z])/g, "$1 $2").replace(/[_-]+/g, " ").trim();
const norm = text => pretty(text).toLowerCase();
const tidy = text => String(text ?? "").trim();
const number = value => value.toLocaleString("en", {maximumSignificantDigits: 6});
const sensitive = /\b(age|gender|sex|race|religion|disability|ethnic|nationality|dob|name|id|phone|email|address|birth|postcode|zipcode)\b/i;

const familiar = {
  earlier_late_payments: "Earlier late payments", payment_terms_days: "Days allowed for payment",
  invoice_amount: "Invoice amount", supplier_lead_days: "Days a supplier takes to deliver",
  stock_on_hand: "Stock on hand", units_sold_last_week: "Units sold last week",
  previous_missed_visits: "Earlier missed appointments", booking_lead_days: "Days between booking and the appointment",
  forecast_rain_pct: "Chance of rain", departure_hour: "Departure time", promised_minutes: "Time promised for delivery",
  route_km: "Route distance", planned_stops: "Number of planned stops", tickets_30d: "Support requests in the last 30 days",
  visits_30d: "Visits in the last 30 days", tenure_months: "Months as a customer",
};
function nameFor(key) {
  if (Object.hasOwn(familiar,key)) return familiar[key];
  const label = pretty(key);
  return label.charAt(0).toUpperCase() + label.slice(1);
}

function suggestion(model, feature) {
  const target = norm(model.target), field = norm(feature), columns = model.features.map(norm).join(" ");
  const salesOutcome = /purchas|bought|buy|sale|convert|conversion/.test(target);
  if (salesOutcome && /\bage\b/.test(field)) return [
    "Ask a mix of customers what made buying easy or difficult. Try one improvement everyone can use, such as clearer prices or a simpler checkout.",
    "Compare purchases per ten offers before and after the trial, including across age groups with enough customers to compare."];
  if (sensitive.test(field)) return ["Check whether a change to the service, such as clearer instructions or easier follow-up, would help everyone. Keep personal characteristics out of individual decisions.",
    "Compare the results of that service change across groups using enough examples in each."];
  if (/late|overdue|unpaid/.test(target) && /invoice|payment|bill/.test(target+" "+columns)) {
    if (/term|due date|amount/.test(field)) return ["For a small set of upcoming invoices, confirm the amount, due date and payment instructions with the customer when sending the bill.",
      "Count how many were paid on time among those invoices and among similar invoices handled as usual."];
    return ["Try a reminder before the due date on a small set of invoices flagged for review. Use earlier late payments to decide where a check-in might help.",
      "Compare the share paid on time with similar invoices that follow your usual reminder schedule."];
  }
  if (/stock.?out|stocked out|ran out/.test(target)) return [
    /lead|suppl/.test(field) ? "Check the supplier’s delivery date for flagged items and try an earlier order on a few." :
      "Check the actual shelf count and expected deliveries for flagged items before changing an order.",
    "Track days out of stock and stock left unsold for those items alongside similar items you order as usual."];
  if (/appointment|booking|no show|missed visit/.test(target)) return [
    /slot|hour|time/.test(field) ? "Try offering a reminder with an easy way to reschedule for a few appointments in the relevant time slots." :
      "Try a confirmation reminder for a few flagged bookings, with an easy way for the customer to reschedule.",
    "Compare missed visits per ten bookings with similar bookings that received your usual reminder."];
  if (/commute|travel|trip.*45|over 45/.test(target) || /rain|departure/.test(columns) && /late|minutes/.test(target)) return [
    /departure|hour|time/.test(field) ? "Try leaving a little earlier on a few comparable trips and record the arrival time." :
      "For a few comparable trips, try allowing extra time or checking an alternative route before leaving.",
    "Compare how often you arrive on time across similar routes and days."];
  if (/late|delay/.test(target) && /deliver|route|stops|dispatch/.test(target+" "+columns)) return [
    "Review the distance, stops and promised arrival time on flagged deliveries. Try a revised schedule on a few routes.",
    "Compare on-time deliveries and total travel time with similar routes run on the usual schedule."];
  if (/churn|cancel|renew|retain/.test(target)) return [
    /ticket|support|complaint/.test(field) ? "Check unresolved support requests and try a follow-up with a small group of customers." :
      "Ask a small group of flagged customers what is getting in their way and try addressing one recurring issue.",
    "Compare how many stay through the next renewal with similar customers receiving the usual service."];
  if (salesOutcome && /discount|coupon|promo/.test(field)) return [
    "Try one discount on a small set of comparable offers and keep the usual price on the others. Record every offer, including ones nobody accepts.",
    "Compare purchases per ten offers and profit after discounts and costs. More purchases alone may still mean less profit."];
  if (salesOutcome && /location|city|region|store|branch/.test(field)) return [
    "Check whether opening hours, stock or delivery options differed between locations. Try improving one of those service differences.",
    "Compare purchases per ten offers at the same location on similar days before and after that change."];
  if (salesOutcome && /return|loyal|customer|buyer|segment|member/.test(field)) return [
    "Ask new and returning customers where they got stuck. Try clearer information or one follow-up with a small group.",
    "Compare purchases per ten offers for similar customers over the same period and track the cost of following up."];
  if (salesOutcome && /season|month|weekday|holiday|weekend/.test(field)) return [
    "Check stock and staffing around the recurring busy periods in your records before trying a small schedule change.",
    "Compare sales and unsold stock with the same period in earlier years, accounting for promotions and opening days."];
  if (salesOutcome) return [
    "Try one change to the offer or follow-up for a small group of interested customers. Keep the usual approach for a comparable group.",
    "Count purchases per ten offers in each group over the same period, along with the cost of the follow-up."];
  if (/default|delinquen|repay/.test(target)) return [
    "Review past files for repayment difficulties the team could help with, such as unclear dates or missing reminders. Use the pattern to test a support process.",
    "Compare on-time repayments and missed cases on a later group. Review individual lending decisions separately."];
  return ["Review a few past entries with different values for “" + nameFor(feature) + "”. Look for a step you control that could explain the difference.",
    "Try one small change and compare how often “" + pretty(model.target) + "” is “" + model.positiveLabel + "” with similar entries handled as usual."];
}

function comparison(entry, feature) {
  const {model, cohortSource:source} = entry;
  const ageBand = /^(?:customer |buyer |client |shopper )?age(?: years)?$/.test(norm(feature)) &&
    /purchas|bought|buy|sale|convert|conversion/.test(norm(model.target));
  if ((sensitive.test(norm(feature)) && !ageBand) || !source?.indices?.test?.length) return "";
  const observations = source.indices.test.flatMap(i => {
    const row = source.data.rows[i], value = tidy(row[feature]), observed = tidy(row[model.target]);
    return value && [model.positiveLabel,model.negativeLabel].includes(observed) ?
      [{value,hit:Number(observed === model.positiveLabel)}] : [];
  });
  if (observations.length < 10) return "";
  const fitValues = source.indices.train.map(i => tidy(source.data.rows[i][feature])).filter(Boolean);
  const numbers = fitValues.map(numericValue);
  let group = value => value.length <= 48 && !/@|:\/\/|[\r\n]/.test(value) ? "“" + value + "”" : null;
  if (ageBand) {
    group = value => {
      const age = numericValue(value);
      if (!Number.isFinite(age) || age<18 || age>110) return null;
      return age<30 ? "age 18–29" : age<45 ? "age 30–44" : age<60 ? "age 45–59" : "age 60+";
    };
  } else if (numbers.length && numbers.every(Number.isFinite)) {
    numbers.sort((a,b)=>a-b);
    const cut = numbers[Math.floor((numbers.length-1)/2)];
    group = value => {
      const n = numericValue(value);
      return Number.isFinite(n) ? n <= cut ? number(cut) + " or less" : "above " + number(cut) : null;
    };
  }
  const stats = new Map();
  for (const {value,hit} of observations) {
    const key = group(value);
    if (!key) continue;
    const bin = stats.get(key) ?? {key,count:0,hits:0};
    bin.count++; bin.hits += hit; stats.set(key,bin);
  }
  // Compare the two most common eligible groups, chosen without looking at outcomes.
  const groups = [...stats.values()].filter(g=>g.count >= (ageBand ? 10 : 5)).sort((a,b)=>b.count-a.count || a.key.localeCompare(b.key)).slice(0,2);
  if (groups.length !== 2) return "";
  const naturalEvents = {
    overdue_at_due_date:"were overdue", stocked_out_next_7d:"ran out within seven days", missed_appointment:"were missed",
    arrived_late:"arrived late", exceeded_45_minutes:"took over 45 minutes", churned:"ended in cancellation",
  };
  const event = /^(yes|true|1)$/i.test(model.positiveLabel) && Object.hasOwn(naturalEvents, model.target)
    ? naturalEvents[model.target] : "had “" + pretty(model.target) + "” marked “" + model.positiveLabel + "”";
  const sentences = groups.map(g => g.hits + " of " + g.count + " entries " + event + " (" +
    Math.round(100*g.hits/g.count) + "%) in the " + g.key + " group");
  return "Among entries kept for checking, " + sentences.join(", compared with ") + ".";
}

export function actionFindings(entry) {
  if (!entry?.model) return {items:[], caution:""};
  if (cache.has(entry)) return cache.get(entry);
  const model = entry.model;
  const ranking = rankedDrivers(model.featureImportance);
  const items = ranking.slice(0,3).map(({name})=>{
    const [action,check] = suggestion(model,name);
    return {feature:name, label:nameFor(name), evidence:comparison(entry,name), action,check};
  });
  const weak = !Number.isFinite(entry.metrics?.test?.auc) || entry.metrics.test.auc < .6;
  const small = (entry.metrics?.test?.count ?? 0) < 50;
  let caution = "These clues describe past patterns. Try the change on a small group to find out whether it helps.";
  if (weak) caution = "The past check gives little evidence that the predictions can reliably tell cases apart. Check more examples before using the pattern to decide who needs attention.";
  else if (small) caution = "The check used only " + entry.metrics.test.count + " past entries. Confirm the pattern on more entries before making a wider change.";
  const result = {items,caution,tied:ranking.length>1 && Math.abs(ranking[0].importance-ranking[1].importance)<1e-12};
  cache.set(entry,result);
  return result;
}
