import { dateValue } from "./data.mjs";
import { numericValue } from "./model.mjs";

const text = x => String(x ?? "").trim();
const key = x => text(x).replace(/([A-Z]+)([A-Z][a-z])/g, "$1 $2").replace(/([a-z0-9])([A-Z])/g, "$1 $2").replace(/[^a-zA-Z0-9]+/g, " ").toLowerCase().trim();
const num = x => numericValue(text(x));
const fmt = x => x.toLocaleString("en", { maximumFractionDigits: 2 });
const currencies = /\b(?:usd|eur|gbp|inr|cad|aud|nzd|cny|jpy|chf|brl|zar|mxn|aed|sgd|hkd|krw|sek|nok|dkk)\b/i;
const months = "January February March April May June July August September October November December".split(" ");
const days = "Sunday Monday Tuesday Wednesday Thursday Friday Saturday".split(" ");
const dayMs = 86400000;
const amountName = /^(?:(?:(?:net|gross|total|daily|monthly|annual|yearly|order|transaction|invoice|line|sale|sales) )?(?:sales|revenue|turnover)(?: amount| value| total)?|(?:sale|sales|order|basket|purchase|transaction|receipt|line) (?:value|amount|total)|amount (?:paid|spent)|total spent)$/;
const purchaseName = /^(?:(?:is|has|did|was|customer|buyer|lead|made|actual) )?(?:purchased?|buys?|bought|converted|conversion|won|sale completed|purchase made)(?: flag| status| outcome| indicator| yes no| next \d+ ?d(?:ays?)?| in \d+ ?days)?$/;
const dateName = /^(?:date|day|timestamp|(?:sale|sales|sold|order|purchase|visit|lead|contact|event|business|transaction|receipt|opportunity|record|activity) (?:date|day|time|timestamp)|(?:sold|ordered|purchased|recorded|visited|created) (?:on|at))$/;
const categoryNames = {
  age:/^(?:(?:customer|buyer|shopper|client) )?age(?: in years| years| group| band| bracket| range)?$/,
  location:/^(?:(?:customer|buyer|shopper|client|sales|store|shop|delivery|shipping) )?(?:location|region|city|state|province|country)(?: name)?$/,
  discount:/^(?:(?:applied|offer|price|coupon|promo|promotion) )?(?:discount|discounted|coupon|promotion|promo)(?: applied| used| flag| rate| percentage| percent| pct| amount| value| offered)?$|^on sale$/,
  customer:/^(?:(?:buyer|customer|shopper|client|member|membership|loyalty) (?:type|segment|tier|level|status|group)|(?:is )?(?:new|returning|repeat) (?:buyer|customer)|new (?:or )?returning|member tier)$/,
  history:/^(?:(?:buyer|customer|shopper|client|membership|account) (?:tenure|duration)(?: in)?(?: days| months| years)?|loyalty points(?: balance)?|(?:previous|prior|past) (?:purchases?|orders?)(?: count)?|(?:prior|past|previous) (?:purchase|order) frequency|(?:purchase|order|visit) frequency(?: per (?:week|month|year))?|days since (?:last|previous|prior) (?:purchase|order|visit))$/,
  channel:/^(?:(?:sales|marketing|purchase|order|acquisition|traffic) )?(?:channel|source)$/,
  product:/^(?:(?:product|item) (?:category|type|group|line|name)|(?:offered|requested|shown) product|category|product)$/
};
const quantityName=/^(?:qty|quantity|unit count|units|units sold|units purchased|item quantity|order quantity|quantity sold|items per order|number of units)$/;
const priceName=/^(?:(?:list|sale|sales|net|retail|selling|recorded) )?(?:unit price|price per unit|price per item)$/;
function recordedAmount(raw) {
  const v=text(raw);
  const simple=num(v);
  if(Number.isFinite(simple))return {value:simple,denomination:""};
  const money=/^(?:([A-Z]{3}|US\$|CA\$|AU\$|[$€£₹])\s*)?([+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)(?:\s*([A-Z]{3}|[$€£₹]))?$/i.exec(v);
  if(!money || money[1] && money[3])return {value:NaN,denomination:""};
  const tag=(money[1] || money[3] || "").toUpperCase();
  const codes={"US$":"USD","CA$":"CAD","AU$":"AUD","€":"EUR","£":"GBP","₹":"INR"};
  return {value:Number(money[2].replaceAll(",","")),denomination:codes[tag] || tag};
}
const groupNames={age:"Buyer age groups",location:"Locations",discount:"Discounts",customer:"Customer groups",history:"Buyer history",channel:"Sales channels",product:"Product groups",seasonality:"Seasonal pattern",weekday:"Days of the week"};
const buy = new Set(["yes","y","true","1","bought","purchased","converted","won","completed","sale","purchase","buyer"]);
const noBuy = new Set(["no","n","false","0","no purchase","did not purchase","not purchased","did not buy","didn t buy","not converted","no sale","lost","non buyer"]);
function purchase(x) {
  const raw = text(x).toLowerCase();
  if (raw === "-1" || raw === "+1") return NaN;
  const v=key(x);
  return buy.has(v) ? 1 : noBuy.has(v) ? 0 : NaN;
}
function acc() {return {n:0,mean:0,m2:0,sum:0};}
function add(s,y) {s.n++; const delta=y-s.mean; s.mean+=delta/s.n; s.m2+=delta*(y-s.mean); s.sum+=y;return s;}
function addGroup(map,k,y) {if(!map.has(k)) map.set(k,acc()); add(map.get(k),y);}
function uncertainty(s,binary) {
  if(binary){const p=(s.sum+1)/(s.n+2);return p*(1-p)/(s.n+2);}
  return s.m2/(s.n-1)/s.n;
}
function amountText(n,unit) {return unit==="USD"?"US$"+fmt(n):fmt(n)+" "+unit;}
function median(values) {
  const sorted=[...values].sort((a,b)=>a-b),mid=Math.floor(sorted.length/2);
  return sorted.length%2?sorted[mid]:(sorted[mid-1]+sorted[mid])/2;
}
function explainSupport(rows,method,details={}) {return {rows,method,...details};}
function sufficientGap(hi,lo,metric,mean) {
  const gap=hi.mean-lo.mean;
  return gap>=(metric==="purchase"?.03:Math.max(Math.abs(mean)*.02,1e-8)) &&
    gap>2*Math.sqrt(uncertainty(hi,metric==="purchase")+uncertainty(lo,metric==="purchase"));
}
function safeGroup(x) {
  const v=text(x);
  return v.length<=55 && !/^(?:null|unknown|n\/a|na|none|-)$|^(?:sk-|ghp_|eyJ|AKIA)|@|:\/\/|[<>\x00-\x1f]|\b\d{5,}\b/i.test(v) ? v : "";
}
function ageGroup(x) {
  const value=num(x);
  if(Number.isFinite(value) && value>=18 && value<=110)
    return value<25?"18–24":value<45?"25–44":value<65?"45–64":"65+";
  const band=/^(\d\d)\s*(?:-|–|to)\s*(\d{2,3})$/.exec(text(x));
  if(band && +band[1]>=18 && +band[2]<=110 && +band[2]-band[1]>=4)
    return band[1]+"–"+band[2];
  return /^(?:5[05]|6[05]|7[05]|80)\+$/.test(text(x))?text(x):"";
}
function discountGroup(x) {
  const raw=text(x);
  const v=num(raw.replace(/%$/,""));
  if (Number.isFinite(v)) return v<0?"":v===0?"rows without a discount":"rows with a discount";
  if (/^(?:yes|y|true|discounted|applied|used)$/i.test(raw)) return "rows with a discount";
  return /^(?:no|n|false|none|full price|not applied)$/i.test(raw)?"rows without a discount":"";
}
function buyerGroup(x,k,fromHistory) {
  if(fromHistory) {
    const recorded=num(x);
    return Number.isInteger(recorded) && recorded>=0?(recorded===0?"customers with no prior recorded purchases":"customers with prior recorded purchases"):"";
  }
  const flag=/^(?:is )?(new|returning|repeat) (?:buyer|customer)$/.exec(k);
  const value=text(x).toLowerCase();
  if(flag && /^(?:yes|no|0|1|true|false|y|n)$/.test(value)){
    const yes=/^(?:yes|1|true|y)$/.test(value);
    return yes?(flag[1]==="new"?"customers marked new":"customers marked returning"):
      (flag[1]==="new"?"other customers":"customers without the returning flag");
  }
  return safeGroup(x);
}
function actions(factor,metric) {
  const outcome=metric==="purchase"?"purchase rate among all recorded opportunities":"average recorded sale amount";
  switch(factor) {
    case "discount":return ["Test one offer on comparable baskets, keeping product and quantity similar. Discounts can coincide with larger orders.",
      "Compare "+outcome+" and margin with a comparable group offered the usual price."];
    case "age": case "location":return ["Review service availability, stock and how records were collected across these groups. Keep individual offers and eligibility independent of age or location.",
      "Track service availability and "+outcome+" in a later period to see whether the gap persists."];
    case "seasonality":return ["Check stock and staffing plans around the higher and lower months, then try a small adjustment.",
      "Compare "+outcome+" and order counts in the same months next year."];
    case "weekday":return ["Check staffing, stock and which products are offered on the two weekdays.",
      "Follow the same weekdays over the next few weeks and compare "+outcome+"."];
    case "channel":return ["Review what customers see in each channel and trial one improvement to the shopping experience.",
      "Track "+outcome+" for comparable products and customers before and after the trial."];
    case "product":return ["Check prices, availability and the quantities sold for both product groups.",
      "Compare "+outcome+" alongside units and margin on a later sample."];
    default:return ["Check how the shopping experience differs across these customer groups and trial a service improvement.",
      "Compare "+outcome+" for similar products in the next period."];
  }
}
function item(factor,field,high,low,ctx,extra="") {
  const [a,h]=high,[b,l]=low,[action,check]=actions(factor,ctx.metric);
  const prep=factor==="seasonality"?"in ":factor==="weekday"?"on ":"for ";
  const amount=x=>amountText(x,ctx.unit);
  const evidence=ctx.metric==="purchase"?"The purchase rate was "+fmt(h.mean*100)+"% "+prep+a+" ("+fmt(h.sum)+" of "+fmt(h.n)+"), compared with "+
    fmt(l.mean*100)+"% "+prep+b+" ("+fmt(l.sum)+" of "+fmt(l.n)+"), a gap of "+fmt(100*(h.mean-l.mean))+" percentage points.":"The average "+ctx.amountLabel+" was "+amount(h.mean)+" "+prep+a+" and "+
    amount(l.mean)+" "+prep+b+" ("+fmt(h.n)+" and "+fmt(l.n)+" recorded rows).";
  return {factor,field,label:factor==="history"?field.replace(/([a-z])([A-Z])/g,"$1 $2").replace(/[_-]+/g," "):groupNames[factor],
    score:h.mean-l.mean,evidence:evidence+extra,action,check,confidence:"Observed group difference",
    support:explainSupport(h.n+l.n,"group means",{groups:[{label:a,rows:h.n,mean:h.mean},{label:b,rows:l.n,mean:l.mean}]})};
}
function contrastGroups(factor,field,rows,ctx,checked) {
  const groups=new Map();
  const fieldKey=key(field);
  let middle,lowName,highName,ranged=factor==="history";
  function continuous(x){return factor==="discount"?num(text(x).replace(/%$/,"")):num(x);}
  if(factor==="discount") {
    const observed=rows.map(({row})=>row[field]).filter(x=>discountGroup(x));
    ranged=observed.length>0 && observed.every(x=>continuous(x)>0);
  }
  if(ranged) {
    const sorted=rows.map(({row})=>continuous(row[field])).filter(x=>Number.isFinite(x) && x>=0).sort((a,b)=>a-b);
    if(sorted.length<30) {checked.status="insufficient";checked.reason="Fewer than 30 usable numeric values.";return null;}
    middle=sorted[Math.floor((sorted.length-1)/2)];
    lowName="rows with "+key(field)+" up to "+fmt(middle);highName="rows with "+key(field)+" above "+fmt(middle);
  }
  for(const {row,y} of rows) {
    const x=row[field], n=ranged?continuous(x):NaN, label=ranged?(Number.isFinite(n) && n>=0?(n<=middle?lowName:highName):""):
      factor==="age"?ageGroup(x):factor==="discount"?discountGroup(x):factor==="customer"?buyerGroup(x,fieldKey,ctx.priorPurchases===field):safeGroup(x);
    if(!label) continue;
    addGroup(groups,label,y);
    if(groups.size>50) {checked.status="insufficient";checked.reason="More than 50 distinct groups. Use a broader grouping for a meaningful comparison.";return null;}
  }
  const eligible=[...groups].filter(([,s])=>s.n>=15).sort((a,b)=>b[1].mean-a[1].mean || a[0].localeCompare(b[0],"en"));
  if(eligible.length<2) {checked.status="insufficient";checked.reason="Fewer than two groups had 15 usable records each.";return null;}
  const high=eligible[0][1],low=eligible.at(-1)[1];
  const error=Math.sqrt(uncertainty(high,ctx.metric==="purchase")+uncertainty(low,ctx.metric==="purchase"));
  if(!sufficientGap(high,low,ctx.metric,ctx.mean) || high.mean-low.mean<(eligible.length>4?3.3:2.6)*error)return null;
  const result=item(factor,field,eligible[0],eligible.at(-1),ctx);
  result.support.groupsChecked=eligible.length;
  result.support.coverage=(high.n+low.n)/rows.length;
  return result;
}
function timePatterns(rows,field,ctx,notes) {
  const years=new Map(), weeks=new Map();
  for(const {row,y} of rows) {
    const stamp=dateValue(row[field]);
    if(!Number.isFinite(stamp)) continue;
    const d=new Date(stamp), year=d.getUTCFullYear(),month=d.getUTCMonth(), wd=d.getUTCDay(), day=Math.floor(stamp/dayMs);
    if(!years.has(year)) years.set(year,Array.from({length:12},()=>({value:acc(),day:acc(),weekdays:new Map(),days:new Set()})));
    const cell=years.get(year)[month]; add(cell.value,y); add(cell.day,day); addGroup(cell.weekdays,wd,y); cell.days.add(day);
    const week=Math.floor((day+3)/7);
    if(!weeks.has(week)) weeks.set(week,new Map());
    addGroup(weeks.get(week),wd,y);
    let totals=ctx.calendar.get(week);
    if(!totals) {totals={rows:0,sales:0,mask:0,units:0,quantityRows:0,priceRows:0,priceTimesUnits:0};ctx.calendar.set(week,totals);}
    totals.rows++;totals.sales+=y;totals.mask|=1<<wd;
    if(ctx.metric==="amount" && ctx.quantity) {
      const quantity=num(row[ctx.quantity]);
      if(Number.isFinite(quantity) && quantity>0 && y>=0){
        totals.units+=quantity;totals.quantityRows++;
        const price=ctx.price?num(row[ctx.price]):NaN;
        if(Number.isFinite(price) && price>=0){totals.priceRows++;totals.priceTimesUnits+=price*quantity;}
      }
    }
  }
  const results=[];
  const eligible=[...years.entries()].filter(([,m])=>m.every(c=>c.value.n>=8 && c.days.size>=4)).sort((a,b)=>a[0]-b[0]);
  if(eligible.length<2) notes.push("Seasonality needs at least two full calendar years, each with eight recorded rows on at least four dates in every month.");
  else {
    const result=seasonal(eligible,field,ctx);
    if(result) results.push(result);
    else notes.push("The monthly comparisons did not show a clear repeating high and low after allowing for the overall date trend and weekday mix.");
  }
  const result=weekday(weeks,field,ctx);
  if(result) results.push(result);
  return results;
}

function seasonal(years,field,ctx) {
  // Estimate long-run change by matching each month across years, so a December peak cannot masquerade as growth.
  const first=years[0][1],last=years.at(-1)[1];
  const slope=first.reduce((s,c,m)=>s+(last[m].value.mean-c.value.mean)/(last[m].day.mean-c.day.mean),0)/12;
  const weekdayOffsets=new Map();
  for(const [,cells] of years) for(const c of cells) for(const [wd,s] of c.weekdays) {
    const w=weekdayOffsets.get(wd) || {sum:0,n:0}; w.sum+=(s.mean-c.value.mean)*s.n;w.n+=s.n;weekdayOffsets.set(wd,w);
  }
  const adjusted=years.map(([,cells])=>cells.map(c=>{
    let offset=0;
    for(const [wd,s] of c.weekdays) {const w=weekdayOffsets.get(wd);offset+=s.n*w.sum/w.n;}
    return c.value.mean-offset/c.value.n-slope*(c.day.mean-first[0].day.mean);
  }));
  const ordered=months.map((_,m)=>({m,value:adjusted.reduce((s,row)=>s+row[m],0)/years.length})).sort((a,b)=>b.value-a.value);
  const hi=ordered[0].m,lo=ordered.at(-1).m;
  const minGap=ctx.metric==="purchase"?.03:Math.max(Math.abs(ctx.mean)*.02,1e-8);
  if(ordered[0].value-ordered.at(-1).value<minGap) return null;
  // Require the direction and a material difference in multiple full years, and reject a reversal in any eligible year.
  if(adjusted.some(row=>row[hi]-row[lo]<minGap/2)) return null;
  let supported=0;
  const combine=(c,s)=>{if(!c.n) return {...s}; const n=c.n+s.n,delta=s.mean-c.mean;
    return {n,mean:c.mean+delta*s.n/n,m2:c.m2+s.m2+delta*delta*c.n*s.n/n,sum:c.sum+s.sum};};
  let a=acc(),b=acc();
  for(let i=0;i<years.length;i++){
    const cells=years[i][1],h=cells[hi].value,l=cells[lo].value,row=adjusted[i];
    const mid=[...row].sort((x,y)=>x-y),middle=(mid[5]+mid[6])/2;
    if(row[hi]>=middle && row[lo]<=middle && row[hi]-row[lo]>2*Math.sqrt(uncertainty(h,ctx.metric==="purchase")+uncertainty(l,ctx.metric==="purchase"))) supported++;
    a=combine(a,h); b=combine(b,l);
  }
  if(supported<Math.max(2,Math.ceil(years.length*2/3)) || !sufficientGap(a,b,ctx.metric,ctx.mean)) return null;
  const result=item("seasonality",field,[months[hi],a],[months[lo],b],ctx," The difference held up in "+supported+" of "+years.length+" full years after allowing for the date trend and weekday mix.");
  result.score=ordered[0].value-ordered.at(-1).value;
  result.confidence="Repeated across years";
  Object.assign(result.support,{method:"months adjusted for date trend and weekday mix",periods:years.length,consistentPeriods:supported,years:years.map(([year])=>year)});
  return result;
}
function weekday(weeks,field,ctx) {
  const relative=days.map(()=>acc());
  for(const week of weeks.values()) {
    if(week.size<2) continue;
    const center=[...week.values()].reduce((s,x)=>s+x.mean,0)/week.size;
    for(const [d,s] of week) add(relative[d],s.mean-center);
  }
  const ranked=relative.map((s,d)=>({s,d})).filter(o=>o.s.n>=8).sort((a,b)=>b.s.mean-a.s.mean);
  if(ranked.length<2) return null;
  const hi=ranked[0].d,lo=ranked.at(-1).d,paired=acc(),raw=[acc(),acc()];
  let consistent=0;
  for(const w of weeks.values()) {
    if(!w.has(hi) || !w.has(lo))continue;
    const h=w.get(hi),l=w.get(lo),gap=h.mean-l.mean;
    add(paired,gap); if(gap>0)consistent++;
    for(const [i,s] of [h,l].entries()){const r=raw[i],delta=s.mean-r.mean,n=r.n+s.n;
      r.m2+=s.m2+delta*delta*r.n*s.n/n;r.mean+=delta*s.n/n;r.n=n;r.sum+=s.sum;}
  }
  if(paired.n<8 || consistent/paired.n<2/3 || paired.mean<=2*Math.sqrt(uncertainty(paired,false)) ||
    !sufficientGap(raw[0],raw[1],ctx.metric,ctx.mean)) return null;
  const result=item("weekday",field,[days[hi],raw[0]],[days[lo],raw[1]],ctx," "+days[hi]+" was higher in "+consistent+" of "+paired.n+" weeks containing both days.");
  result.confidence="Repeated across weeks";
  Object.assign(result.support,{method:"paired weekdays within the same weeks",periods:paired.n,consistentPeriods:consistent});
  result.score=paired.mean;return result;
}

function review(factor,field,reason) {
  return {factor,field:field || null,status:field?"unclear":"missing",reason};
}

function comparableDiscount(rows,field,pooled,ctx,audit) {
  const product=ctx.product,quantity=ctx.quantity;
  if(ctx.metric==="purchase" || !product && !quantity) return pooled;
  const strata=new Map();
  let candidates=0;
  for(const {row,y} of rows) {
    const arm=discountGroup(row[field]);
    if(!arm)continue;
    candidates++;
    const group=product?safeGroup(row[product]):"all products";
    const count=quantity?num(row[quantity]):1;
    if(!group || !Number.isFinite(count) || count<=0)continue;
    const id=group+"\t"+count;
    if(!strata.has(id))strata.set(id,[acc(),acc()]);
    add(strata.get(id)[arm==="rows with a discount"?1:0],y);
  }
  const usable=[...strata.values()].filter(([a,b])=>Math.min(a.n,b.n)>=8);
  const matching=product && quantity?"the same product and quantity":product?"the same product group":"the same recorded quantity";
  const matchedRows=usable.reduce((s,[a,b])=>s+a.n+b.n,0),coverage=matchedRows/Math.max(1,candidates);
  if(!usable.length || matchedRows<40 || coverage<.5) {
    if(pooled) {
      pooled.confidence="Unadjusted comparison";
      pooled.evidence+=" Too few discounted and usual-price rows shared "+matching+" to separate the discount from the mix of sales.";
    }
    return pooled;
  }
  let totalWeight=0,discounted=0,usual=0,variance=0,up=0,down=0;
  for(const [a,b] of usable) {
    // Balance both arms using their common support. Large one-sided groups get little weight.
    const weight=2*a.n*b.n/(a.n+b.n);
    totalWeight+=weight;usual+=weight*a.mean;discounted+=weight*b.mean;
    variance+=weight*weight*(uncertainty(a,false)+uncertainty(b,false));
    if(b.mean>a.mean)up+=weight;else if(b.mean<a.mean)down+=weight;
  }
  usual/=totalWeight;discounted/=totalWeight;
  const gap=discounted-usual,consistent=(gap>=0?up:down)/totalWeight;
  const evidence="Comparing rows with "+matching+", the average was "+amountText(usual,ctx.unit)+" without a discount and "+
    amountText(discounted,ctx.unit)+" with a discount ("+fmt(matchedRows)+" matched rows).";
  if(Math.abs(gap)<Math.max(Math.abs(ctx.mean)*.02,1e-8) || Math.abs(gap)<=2.6*Math.sqrt(variance)/totalWeight || consistent<.7) {
    audit.status="unclear";audit.reason=evidence+" There was no clear difference after accounting for the mix of comparable rows.";
    return null;
  }
  const [action,check]=actions("discount",ctx.metric);
  return {factor:"discount",field,label:"Discounts on comparable sales",score:Math.abs(gap),confidence:"Matched comparison",action,check,
    evidence:evidence+" Other differences between buyers and products can still affect this comparison.",
    support:explainSupport(matchedRows,"overlap-weighted comparison within matching groups",{strata:usable.length,coverage,usual,discounted,
      difference:gap,matchedOn:[product,quantity].filter(Boolean)})};
}

const popcount=n=>n.toString(2).replace(/0/g,"").length;
const weekStart=id=>new Date((7*id-3)*dayMs).toISOString().slice(0,10);
const weeklyLevel=(v,ctx)=>ctx.metric==="purchase"?v.sales/v.rows:v.sales;
function weekPairs(calendar) {
  const keys=[...calendar.keys()].sort((a,b)=>a-b);
  if(keys.length<16)return null;
  const end=keys.at(-1)-1; // The most recent observed week may still be in progress.
  for(const lag of [52,8]) {
    const pairs=[];
    for(let w=end-7;w<=end;w++) {
      const a=calendar.get(w-lag),b=calendar.get(w);
      if(a && b && a.mask===b.mask && popcount(a.mask)>=5) pairs.push({week:w,a,b});
    }
    if(pairs.length>=6)return {pairs,lag};
  }
  return null;
}
function combineWeeks(weeks) {
  const result={sales:0,rows:0,units:0,quantityRows:0,priceRows:0,priceTimesUnits:0};
  for(const week of weeks)for(const k of Object.keys(result))result[k]+=week[k];
  return result;
}
function comparePeriods(ctx,field,alsoChecked) {
  const found=weekPairs(ctx.calendar);
  const trend=review("trend",field,"Comparable periods need at least six paired weeks, with the same five or more weekdays recorded in each pair.");
  const basket=review("basket",ctx.quantity,"Include sale amounts and units on comparable dates to compare basket sizes and prices.");
  if(!found){trend.status="insufficient";if(ctx.quantity)basket.status="insufficient";alsoChecked.push(trend,basket);return [];}
  const {pairs,lag}=found,prior=combineWeeks(pairs.map(p=>p.a)),recent=combineWeeks(pairs.map(p=>p.b));
  const deltas=acc(),first=acc(),last=acc();
  for(const {a,b} of pairs) {add(first,weeklyLevel(a,ctx));add(last,weeklyLevel(b,ctx));add(deltas,weeklyLevel(b,ctx)-weeklyLevel(a,ctx));}
  const consistent=pairs.filter(({a,b})=>(weeklyLevel(b,ctx)-weeklyLevel(a,ctx))*deltas.mean>0).length;
  const when=lag===52?"the same weekdays 52 weeks earlier":"the same weekdays eight weeks earlier";
  const format=v=>ctx.metric==="purchase"?fmt(v*100)+"%":amountText(v,ctx.unit);
  const start=weekStart(pairs[0].week),end=weekStart(pairs.at(-1).week);
  const sample=prior.rows+recent.rows;
  const result=[];
  const scale=ctx.metric==="purchase"?1:Math.max(Math.abs(first.mean),Math.abs(last.mean),1e-8);
  if(sample>=60 && Math.min(prior.rows,recent.rows)>=24 && consistent>=Math.ceil(pairs.length*.75) &&
    Math.abs(deltas.mean)>=scale*(ctx.metric==="purchase"?.04:.08) && Math.abs(deltas.mean)>2.6*Math.sqrt(uncertainty(deltas,false)) &&
    (ctx.metric!=="purchase" || Math.abs(deltas.mean)>2.6*Math.sqrt(uncertainty({n:prior.rows,sum:prior.sales},true)+uncertainty({n:recent.rows,sum:recent.sales},true)))) {
    result.push({factor:"trend",field,label:ctx.metric==="purchase"?"Change in weekly purchase rates":"Change in recorded weekly revenue",
      evidence:(ctx.metric==="purchase"?"The average weekly purchase rate":"Average weekly recorded revenue")+" was "+format(last.mean)+
        " across "+pairs.length+" matched weeks starting between "+start+" and "+end+", compared with "+format(first.mean)+" for "+when+
        ". The direction repeated in "+consistent+" of "+pairs.length+" pairs.",
      action:"Check whether the number of recorded opportunities, product mix or opening schedule changed between these periods.",
      check:"Follow the same weekdays for another month and track both the number of rows and the "+(ctx.metric==="purchase"?"purchase rate.":"sale amount per row."),
      score:Math.abs(deltas.mean)/scale,confidence:"Repeated across matched weeks",
      support:explainSupport(sample,"paired calendar weeks with matching weekday coverage",{periods:pairs.length,consistentPeriods:consistent,lagWeeks:lag,
        earlier:first.mean,later:last.mean,earlierRows:prior.rows,laterRows:recent.rows})});
  }else{
    trend.reason="Weekly totals or rates did not show a large, consistent change on the matched weekdays.";alsoChecked.push(trend);
  }
  if(ctx.metric!=="amount" || !ctx.quantity || prior.quantityRows!==prior.rows || recent.quantityRows!==recent.rows || Math.min(prior.rows,recent.rows)<24) {
    if(ctx.quantity)basket.status="insufficient";
    basket.reason=ctx.metric==="purchase"?"Price and quantity comparisons need recorded amounts and units on completed sales.":"A basket comparison needs a positive quantity and a non-negative sale amount on every matched row.";
    alsoChecked.push(basket);return result;
  }
  const averageA=prior.sales/prior.rows,averageB=recent.sales/recent.rows;
  const unitsA=prior.units/prior.rows,unitsB=recent.units/recent.rows,priceA=prior.sales/prior.units,priceB=recent.sales/recent.units;
  const values="Units per "+ctx.grain+" went from "+fmt(unitsA)+" to "+fmt(unitsB)+" and revenue per unit from "+format(priceA)+" to "+format(priceB)+".";
  const boxed=acc();
  for(const {a,b} of pairs)add(boxed,b.sales/b.rows-a.sales/a.rows);
  if(Math.abs(averageB-averageA)<Math.max(Math.abs(averageA)*.08,1e-8) || Math.abs(boxed.mean)<=2.6*Math.sqrt(uncertainty(boxed,false)) ||
    pairs.filter(({a,b})=>(b.sales/b.rows-a.sales/a.rows)*(averageB-averageA)>0).length<Math.ceil(pairs.length*.75)){
    basket.reason=values+" The size of the average sale showed no consistent change across matched weeks.";alsoChecked.push(basket);return result;
  }
  let priceContext="Revenue per unit includes discounts and the mix of products sold.";
  if(ctx.price && prior.priceRows===prior.rows && recent.priceRows===recent.rows)priceContext+=" The quantity-weighted recorded unit price was "+
    format(prior.priceTimesUnits/prior.units)+" earlier and "+format(recent.priceTimesUnits/recent.units)+" recently.";
  result.push({factor:"basket",field:ctx.quantity,label:"What changed in the average sale",
    evidence:"Across the "+pairs.length+" matched weeks, the amount per "+ctx.grain+" changed from "+format(averageA)+" for "+when+
      " to "+format(averageB)+" recently. "+values+" "+priceContext,
    action:"Check the mix of products sold and units bought together before changing prices.",
    check:"Track units per "+ctx.grain+", realized revenue per unit and margin in the next matched period.",
    score:Math.abs(averageB-averageA)/Math.max(Math.abs(averageA),1e-8),confidence:"Matched-period accounting",
    support:explainSupport(sample,"revenue per recorded row = units per row × total revenue per unit",
      {earlierRows:prior.rows,laterRows:recent.rows,earlierUnitsPerRow:unitsA,laterUnitsPerRow:unitsB,earlierRevenuePerUnit:priceA,laterRevenuePerUnit:priceB})});
  return result;
}

function concentration(rows,factors,ctx,audit) {
  if(rows.length<80 || ctx.metric==="purchase" || rows.some(x=>x.y<0)) {
    audit.status="insufficient";audit.reason="Concentration needs at least 80 sales with non-negative amounts.";return null;
  }
  const total=rows.reduce((s,x)=>s+x.y,0);
  if(total<=0)return null;
  let best;
  for(const [kind,field] of factors.filter(([f])=>["product","channel","location"].includes(f))){
    const groups=new Map();let valid=0;
    for(const {row,y} of rows){const label=safeGroup(row[field]);if(label){addGroup(groups,label,y);valid++;}if(groups.size>100)break;}
    if(valid<rows.length*.9 || groups.size>100 || [...groups.values()].filter(v=>v.n>=10).length<3)continue;
    const [label,s]=[...groups].sort((a,b)=>b[1].sum-a[1].sum)[0],share=s.sum/total;
    if(share<.6 || s.n<30 || best && best.score>=share)continue;
    best={factor:"concentration",field,label:"Revenue concentration",score:share,confidence:"Share of recorded revenue",
      evidence:label+" accounted for "+fmt(share*100)+"% of recorded revenue ("+amountText(s.sum,ctx.unit)+" of "+amountText(total,ctx.unit)+
        ") and "+fmt(s.n/rows.length*100)+"% of rows, grouped by "+key(field)+".",
      action:kind==="location"?"Review stock and service continuity at this location.":"Check how an interruption to this "+(kind==="product"?"product group":"sales channel")+" would affect sales.",
      check:"Track the same group's revenue share and how much the other groups sell in the next period.",
      support:explainSupport(rows.length,"share of non-negative recorded sales",{groupRows:s.n,groups:groups.size,coverage:valid/rows.length,share})};
  }
  return best;
}
function unusualWeek(ctx,field,audit) {
  const weeks=[...ctx.calendar.keys()].sort((a,b)=>a-b);
  if(weeks.length<12){audit.status="insufficient";audit.reason="An unusual week needs eight prior weeks with comparable weekday coverage and a completed follow-up week.";return null;}
  function compare(w) {
    const current=ctx.calendar.get(w);
    if(!current || popcount(current.mask)<5)return null;
    const previous=[];
    for(let k=w-8;k<w;k++){const p=ctx.calendar.get(k);if(!p || p.mask!==current.mask)return null;previous.push(weeklyLevel(p,ctx));}
    const slope=median(previous.slice(1).map((v,i)=>v-previous[i]));
    const baseline=median(previous.map((v,i)=>v+slope*(8-i)));
    const mad=median(previous.map((v,i)=>Math.abs(v+slope*(8-i)-baseline)));
    const delta=weeklyLevel(current,ctx)-baseline;
    const floor=ctx.metric==="purchase"?.08:Math.max(Math.abs(baseline)*.25,1e-8);
    if(ctx.metric==="purchase" && (current.rows<40 || Math.abs(delta)<3*Math.sqrt(Math.max(.02,baseline*(1-baseline))/current.rows)))return null;
    return {current,baseline,delta,limit:Math.max(floor,4.5*mad)};
  }
  let best;
  for(const w of weeks.slice(-15,-2)){
    const test=compare(w),after=ctx.calendar.get(w+1),before=ctx.calendar.get(w-1);
    if(!test || Math.abs(test.delta)<=test.limit || !after || !before || after.mask!==test.current.mask || before.mask!==test.current.mask)continue;
    if(Math.abs(weeklyLevel(after,ctx)-test.baseline)>.5*Math.abs(test.delta) || Math.abs(weeklyLevel(before,ctx)-test.baseline)>.5*Math.abs(test.delta))continue;
    // A recurring holiday or annual sale is a separate question from an isolated disruption.
    if([w-53,w-52,w-51].some(k=>{const p=compare(k);return p && p.delta*test.delta>0 && Math.abs(p.delta)>p.limit;}))continue;
    const relative=Math.abs(test.delta)/Math.max(Math.abs(test.baseline),ctx.metric==="purchase"?.1:1e-8);
    if(best && best.score>=relative)continue;
    const display=x=>ctx.metric==="purchase"?fmt(x*100)+"%":amountText(x,ctx.unit);
    best={factor:"unusual",field,label:"An unusual recorded week",score:relative,confidence:"Isolated change worth checking",
      evidence:"For the week starting "+weekStart(w)+", "+(ctx.metric==="purchase"?"the purchase rate":"recorded revenue")+" was "+display(weeklyLevel(test.current,ctx))+
        ". The prior eight weeks with the same weekdays suggested about "+display(test.baseline)+" after allowing for recent growth or decline. The next week moved back toward that level.",
      action:"Check for a promotion, closure, large order or missing records in that week before changing your plans.",
      check:"Compare the dates and underlying transactions with the previous and following weeks.",
      support:explainSupport(test.current.rows,"weekly deviation from a robust eight-week trend",{week:weekStart(w),comparisonWeeks:8,baseline:test.baseline,observed:weeklyLevel(test.current,ctx)})};
  }
  return best;
}

function explainLeadingBasket(lead,rows,ctx) {
  if(!lead || ctx.metric!=="amount" || !ctx.quantity || !lead.support.groups ||
    !["seasonality","product","customer","age","location","channel"].includes(lead.factor))return;
  const groups=lead.support.groups, wanted=new Map(groups.map(g=>[g.label,{rows:0,units:0,sales:0}]));
  const years=new Set(lead.support.years || []);
  for(const {row,y} of rows){
    let label;
    if(lead.factor==="seasonality") {
      const date=new Date(dateValue(row[lead.field]));
      if(!years.has(date.getUTCFullYear()))continue;
      label=months[date.getUTCMonth()];
    } else label=lead.factor==="age"?ageGroup(row[lead.field]):lead.factor==="customer"?buyerGroup(row[lead.field],key(lead.field),ctx.priorPurchases===lead.field):safeGroup(row[lead.field]);
    const group=wanted.get(label),units=num(row[ctx.quantity]);
    if(!group || !Number.isFinite(units) || units<=0 || y<0)continue;
    group.rows++;group.units+=units;group.sales+=y;
  }
  if(groups.some(g=>wanted.get(g.label).rows!==g.rows))return;
  const breakdown=groups.map(g=>{const s=wanted.get(g.label);return {label:g.label,rows:s.rows,unitsPerRow:s.units/s.rows,revenuePerUnit:s.sales/s.units};});
  const [a,b]=breakdown;
  lead.support.basket=breakdown;
  lead.details=["Inside those amounts, "+a.label+" averaged "+fmt(a.unitsPerRow)+" units per "+ctx.grain+" and "+b.label+" averaged "+
    fmt(b.unitsPerRow)+". Revenue per unit was "+amountText(a.revenuePerUnit,ctx.unit)+" and "+amountText(b.revenuePerUnit,ctx.unit)+
    ", respectively. These unit values include product mix and discounts."];
}

export function salesPatterns(data) {
  if(!data?.rows?.length || !data.columns?.length) return null;
  const cols=data.columns.map(name=>({name,k:key(name)})), find=rule=>cols.find(c=>rule.test(c.k))?.name;
  const outcome=find(purchaseName);
  const amounts=cols.filter(c=>amountName.test(c.k.replace(currencies,"").trim()));
  const amount=amounts.find(c=>/net|sales amount|order value/.test(c.k))?.name || amounts[0]?.name;
  if(!amount && !outcome) return null;
  const notes=[], factors=Object.entries(categoryNames).flatMap(([type,re])=>cols.filter(c=>re.test(c.k)).slice(0,5).map(c=>[type,c.name]));
  let priorPurchases;
  if(!factors.some(([f])=>f==="customer")) {
    priorPurchases=find(/^(?:previous|past|prior) (?:orders?|purchases?)(?: count)?$/);
    if(priorPurchases)factors.push(["customer",priorPurchases]);
  }
  const date=find(dateName), fields=Object.fromEntries(factors);
  const quantity=find(quantityName), price=cols.find(c=>priceName.test(c.k.replace(currencies,"").trim()))?.name;
  const product=fields.product;
  if(date){fields.seasonality=date;fields.weekday=date;fields.trend=date;fields.unusual=date;}
  if(quantity)fields.basket=quantity;
  const mix=product || fields.channel || fields.location;
  if(mix)fields.concentration=mix;
  const binary=outcome?data.rows.map(row=>({row,y:purchase(row[outcome])})).filter(r=>Number.isFinite(r.y)):[];
  const positives=binary.reduce((s,r)=>s+r.y,0);
  const validPurchase=positives>=8 && binary.length-positives>=8;
  const metric=validPurchase || !amount?"purchase":"amount",outcomeColumn=metric==="purchase"?outcome:amount;
  const alsoChecked=[];
  const result={metric,outcomeColumn,fields,basis:"",items:[],notes,alsoChecked};
  const source=metric==="amount" && outcome && binary.some(r=>r.y===0)?binary.filter(r=>r.y===1).map(r=>r.row):data.rows;
  const rows=metric==="purchase"?binary:source.flatMap(row=>{
    const parsed=recordedAmount(row[amount]);
    return Number.isFinite(parsed.value)?[{row,y:parsed.value,denomination:parsed.denomination}]:[];
  });
  let unit="in the sheet’s units";
  if(metric==="amount") {
    const currency=find(/^(?:(?:order|sale|sales|transaction) )?(?:currency(?: code)?|ccy)$/);
    const headerCurrency=key(amount).match(currencies)?.[0].toUpperCase();
    {
      const seen=new Set();let conflict=false;
      for(const {row,denomination} of rows){
        const explicit=currency?text(row[currency]).toUpperCase():"";
        let code=explicit || headerCurrency || denomination;
        if(currency && !/^[A-Z]{3}$/.test(explicit) || headerCurrency && explicit && explicit!==headerCurrency)conflict=true;
        if(denomination==="$") {
          if(code!=="$" && !["USD","AUD","CAD","NZD","SGD","HKD"].includes(code))conflict=true;
        }else if(denomination && denomination!==code)conflict=true;
        seen.add(code);
      }
      if(conflict || seen.size>1) {
        result.basis="Sale amounts have multiple, missing or conflicting currency codes. Filter to one verified currency before comparing amounts.";
        notes.push(result.basis);alsoChecked.push({factor:"amount",field:amount,status:"insufficient",reason:result.basis});return result;
      }
      const code=[...seen][0];
      if(code)unit=code==="$"?"dollars (currency unspecified)":code;
    }
    result.basis="Compares the average “"+amount+"” per recorded row. Counting who bought requires records of purchases and non-purchases.";
  } else {
    result.basis="Compares the share of recorded opportunities with a purchase in “"+outcome+"”. Each row with a recognized outcome counts once.";
    if(!validPurchase) {notes.push("A purchase-rate comparison needs at least eight recorded purchases and eight recorded non-purchases.");
      alsoChecked.push({factor:"conversion",field:outcome,status:"insufficient",reason:notes[0]});return result;}
  }
  const period = amount && key(amount).match(/\b(daily|monthly|annual|yearly)\b/)?.[0];
  const amountLabel=period?period+" sales figure": /^(?:order|basket) /.test(key(amount))?"order value":"recorded sale amount";
  const id=find(/^(?:order|receipt|transaction) (?:id|number|no)$/), ids=id?new Set(rows.map(({row})=>text(row[id]))):null;
  const grain=ids && !ids.has("") && ids.size===rows.length?"order":"recorded row";
  const priceCode=price && key(price).match(currencies)?.[0].toUpperCase(),priceCurrency=find(/^(?:unit|list|retail|unit price|price) currency(?: code)?$/);
  const samePriceUnit=(!priceCode || priceCode===unit) && (!priceCurrency || rows.every(({row})=>text(row[priceCurrency]).toUpperCase()===unit));
  const overall=rows.reduce((s,r)=>add(s,r.y),acc()),ctx={metric,unit,mean:overall.mean,amountLabel,quantity,product,price:samePriceUnit?price:null,
    calendar:new Map(),grain,priorPurchases};
  for(const [factor,field] of factors) {
    const checked=review(factor,field,"The observed difference was too small or variable to highlight.");
    if(factor==="discount" && metric==="purchase" && /\b(?:applied|used|redeemed)\b/.test(key(field))){
      checked.status="insufficient";checked.reason="A checkout discount can be recorded only after someone buys. Include the offer shown before the purchase decision.";
      alsoChecked.push(checked);continue;
    }
    let comparison=contrastGroups(factor,field,rows,ctx,checked);
    if(factor==="discount")comparison=comparableDiscount(rows,field,comparison,ctx,checked);
    if(comparison)result.items.push(comparison);else alsoChecked.push(checked);
  }
  if(priorPurchases) {
    const customer=result.items.find(i=>i.factor==="customer" && i.field===priorPurchases);
    const duplicate=customer && result.items.find(i=>i.factor==="history" && i.field===priorPurchases && customer.score===i.score &&
      i.support.groups.every((g,j)=>g.rows===customer.support.groups[j].rows && g.mean===customer.support.groups[j].mean));
    if(duplicate)result.items.splice(result.items.indexOf(duplicate),1);
  }
  if(metric==="purchase" && result.items.some(x=>x.factor==="discount")) {
    const timing="Confirm the discount was offered before the purchase decision. Discounts entered only at checkout can make the comparison misleading.";
    notes.push(timing);
    for(const item of result.items.filter(x=>x.factor==="discount")) {item.evidence+=" "+timing;item.confidence="Unadjusted comparison";}
  }
  if(date) {
    const time=timePatterns(rows,date,ctx,notes);
    result.items.push(...time,...comparePeriods(ctx,date,alsoChecked));
    if(!time.some(i=>i.factor==="seasonality"))alsoChecked.push(review("seasonality",date,notes.find(n=>/month|seasonality/i.test(n)) || "No clear repeating annual pattern."));
    if(!time.some(i=>i.factor==="weekday"))alsoChecked.push(review("weekday",date,"No pair of weekdays showed a clear, repeated difference across at least eight matched weeks."));
    const checked=review("unusual",date,"Recent completed weeks showed no isolated gap with comparable dates before and after it.");
    const unusual=unusualWeek(ctx,date,checked);
    if(unusual)result.items.push(unusual);else alsoChecked.push(checked);
  }else {
    alsoChecked.push(review("trend",null,"A sales or opportunity date is needed to check changes, unusual weeks or recurring seasons."));
    alsoChecked.push(review("basket",quantity,"Comparable dated sales and a quantity field are needed to explain changes in the average sale."));
  }
  const mixCheck=review("concentration",mix,"No large revenue share met the checks for at least three adequately represented groups.");
  const share=mix && concentration(rows,factors,ctx,mixCheck);
  if(share)result.items.push(share);else alsoChecked.push(mix?mixCheck:review("concentration",null,"Include a product group, channel or location to check its share of revenue."));
  for(const factor of ["age","location","discount","customer","history","channel","product"])if(!fields[factor])
    alsoChecked.push(review(factor,null,"No recognized field for "+groupNames[factor].toLowerCase()+" was supplied."));
  if(metric==="amount")alsoChecked.push(review("conversion",outcome,"Purchase rates need recorded opportunities with both purchases and non-purchases."));
  for(const item of result.items) {
    const contextual=["trend","basket","concentration","unusual"].includes(item.factor);
    const effect=contextual?item.score:item.score/(metric==="purchase"?1:Math.max(Math.abs(ctx.mean),1e-8));
    const weight={seasonality:1.15,weekday:1.05,trend:.85,basket:.7,unusual:.35,concentration:.35}[item.factor] || 1;
    const reliability=item.confidence==="Unadjusted comparison"?.7:item.confidence==="Matched comparison"?1.15:1;
    item.priority=Math.min(2.5,effect)*weight*reliability*Math.min(1,.5+Math.sqrt(item.support.rows/150)/2);
  }
  result.items.sort((a,b)=>b.priority-a.priority || b.score-a.score || a.factor.localeCompare(b.factor,"en"));
  explainLeadingBasket(result.items[0],rows,ctx);
  if(!result.items.length)notes.push("No clear difference met the comparison checks. A group comparison needs at least 15 usable rows in each of two groups.");
  if(result.items.length)notes.push("Findings are ordered by the size of the difference relative to the sales measure, the records supporting it, and whether it repeated or used comparable groups. Groups can differ in other ways. Treat each comparison as a question to test.");
  return result;
}
const cache=new WeakMap();
export function salesPatternsFor(data) {
  if(!data || typeof data!=="object") return null;
  if(!cache.has(data))cache.set(data,salesPatterns(data));
  return cache.get(data);
}
export function renderSalesPatterns(container,result) {
  container.replaceChildren();container.hidden=!result;
  if(!result)return;
  const doc=container.ownerDocument;
  const element=(tag,value)=>{const el=doc.createElement(tag);el.textContent=value;return el;};
  const details=doc.createElement("details");details.className="guide-details";
  details.append(element("summary","Explore sales comparisons"),element("p",result.basis));
  if(result.items.length) {
    const list=doc.createElement("ol");
    for(const i of result.items){const li=doc.createElement("li");li.append(element("strong",i.label),element("p",i.evidence));
      for(const detail of i.details || [])li.append(element("p",detail));
      li.append(element("p",i.action+" "+i.check));
      if(i.confidence)li.append(element("small",i.confidence+" · "+fmt(i.support.rows)+" records"));list.append(li);}
    details.append(list);
  }
  for(const note of result.notes)if(note!==result.basis)details.append(element("p",note));
  if(result.alsoChecked?.length) {
    const checked=doc.createElement("details"),list=doc.createElement("ul");checked.append(element("summary","What else was checked?"));
    for(const c of result.alsoChecked)list.append(element("li",(c.field?c.field+" — ":"")+c.reason));
    checked.append(list);details.append(checked);
  }
  container.append(details);
}
