// Descriptive checks operate only on the selected table. The row sample and its two parts are deterministic.
import {dateValue} from "./data.mjs";
import {numericValue} from "./model.mjs";

const MAX_ROWS = 8192, MAX_MEASURES = 8, MAX_GROUPS = 6;
const words = s => String(s ?? "").replace(/([a-z0-9])([A-Z])/g,"$1 $2").replace(/[_-]+/g," ").trim();
const key = s => words(s).toLowerCase();
const cell = v => String(v ?? "").trim();
const number = n => n.toLocaleString("en", Number.isSafeInteger(n) ? {maximumFractionDigits:0} : {maximumSignificantDigits:4});
const percent = x => number(100 * x) + "%";
const label = c => "“" + words(c.name) + "”";
const privateName = /\b(?:id|guid|uuid|imei|ssn|pin|passport|aadhaar|pan number|email|phone|mobile number|telephone|password|credential|auth|token|secret|key|iban|card number|account number|name|address|postal|zip|postcode|lat|lon|latitude|longitude|gps|ip|username|handle|notes?|comments?|description|narrative|message|dob|birth|age|aged|gender|sex|race|ethnicity|ethnic|religion|religious|caste|tribe|nationality|citizenship|language|disability|disabled|pregnan\w*|medical|health|diagnos\w*|patient|marital|orientation|political|veteran|biometric|salary|income|neighbou?rhood)\b/i;
const lateFields = /\b(?:after|post|resolution|recovered|recovery|settlement|predicted|prediction|probability|propensity|forecast|future|next|score|target|outcome|label|ground truth)\b/i;
const currencyName = /\b(?:currenc(?:y|ies)|ccy)\b/;
const moneyName = /\b(?:sales?|spend|spending|spent|revenue|cost|price|fare|fee|fees|charge|rent|amount|profit|pay|payment|balance|budget|expenditure|invoice|billed|turnover|total value|transaction value|usd|eur|inr|gbp|jpy|cad|aud)\b/;
const unitName = /^(?:measurement |measure |quantity )?units?(?: of measure(?:ment)?| code)?$|\b(?:units? of measure(?:ment)?|uom)$|\bunits?$/;
const usualGroups = /^(?:web|online|store|shop|phone|mobile|email|wholesale|retail|in person|walk in|card|cash|delivery|pickup|standard|express|economy|weekday|weekend|morning|afternoon|evening|night|indoor|outdoor|manual|automatic|yes|no|true|false|low|medium|high|new|returning|direct|organic|paid|referral|bus|train|car|bike|walk)$/;
const confidentialValue = /@|:\/\/|[<>\x00-\x1f]|\b\d{5,}\b|^(?:sk-|ghp_|eyJ|AKIA)|^(?:male|female|nonbinary|non-binary|transgender|black|white|hispanic|asian|christian|muslim|hindu|buddhist|jewish|sikh|disabled|disability|pregnant|married|single|divorced)$/i;
const eventLabels = /^(?:yes|no|true|false|[01]|late|overdue|paid|defaulted?|churned|bought|purchased|converted|won|lost|delayed|missed|cancelled|canceled|returned|positive|negative)$/i;
const scoreSort = (a,b) => b.score-a.score || a.id.localeCompare(b.id,"en");
const ascending = (a,b) => a-b;
const iso = ms => new Date(ms).toISOString().slice(0,10);
const dayMs = 86400000;

function quantile(sorted, p) {
  const index=(sorted.length-1)*p, low=Math.floor(index), high=Math.ceil(index);
  return sorted[low]*(1-index+low) + sorted[high]*(index-low);
}
const median = sorted => quantile(sorted, .5);
const numeric = value => numericValue(cell(value));
const safeColumn = (c, targetName) => typeof c?.name==="string" && c.name.length<=76 && !/[@<>:/\\\x00-\x1f]|\d{6,}/.test(c.name) &&
  !privateName.test(key(c.name)) && !["identifier","text"].includes(c.role) &&
  (c.role!=="leakage" || !targetName && c.reason?.startsWith("Each value maps exactly"));

function sampleRows(rows) {
  let state = 0x5e7a9;
  const random=()=>{ state^=state<<13; state^=state>>>17; state^=state<<5; return (state>>>0)/4294967296; };
  const n=Math.min(MAX_ROWS,rows.length), sample=[], parts=[];
  for(let i=0;i<n;i++) {
    const start=Math.floor(i*rows.length/n), end=Math.floor((i+1)*rows.length/n);
    sample.push(rows[start+Math.floor(random()*(end-start))]); parts.push(random()<.5 ? 0 : 1);
  }
  return {sample,parts};
}
function safeGroup(value, fallback) {
  const normalized=key(value);
  return usualGroups.test(normalized) ? "“"+normalized+"”" : fallback;
}
function unitIssue(c, units) {
  const measure=key(c.name);
  return units.find(u=>{
    const unit=key(u.name);
    if (!u.missing && u.unique===1) return false;
    if (currencyName.test(unit)) return moneyName.test(measure);
    const stem=unit.replace(/\b(?:units?|code|uom|of|measurements?|measures?)\b/g,"").trim();
    return !stem || measure.split(" ").includes(stem) || measure.includes(stem+" ");
  });
}
function distribution(values) {
  return values.filter(Number.isFinite).sort(ascending);
}
function middleGroup(col) {
  const q1=quantile(col.sorted,1/3), q2=quantile(col.sorted,2/3);
  if (!(q1<q2)) return null;
  const values=col.values.map(v=>!Number.isFinite(v)?null:v<=q1?"lower":v>=q2?"upper":"middle");
  return {...col,values,bands:{lower:"at or below "+number(q1),middle:"between "+number(q1)+" and "+number(q2),upper:"at or above "+number(q2)}};
}
function groupText(col,value,fallback) {
  return col.bands ? col.bands[value] : safeGroup(value, fallback);
}
function groupValues(col, measure, parts) {
  const groups=new Map();
  col.values.forEach((g,i)=>{
    const value=measure.values[i];
    if (g==null || g==="" || !Number.isFinite(value)) return;
    if (!groups.has(g)) groups.set(g,[[],[]]);
    groups.get(g)[parts[i]].push(value);
  });
  for(const [g,sides] of groups) {
    if (sides.some(side=>side.length<9)) groups.delete(g);
    else sides.forEach(side=>side.sort(ascending));
  }
  return groups;
}
function bound(data,x,inclusive) {
  let start=0,end=data.length;
  while(start<end) {
    const mid=(start+end)>>>1;
    if (data[mid]<x || (inclusive && data[mid]===x)) start=mid+1;
    else end=mid;
  }
  return start;
}
// A rank-based confirmation rejects apparent differences driven by a few very large entries.
function confirmed(high,low) {
  if (high.length<9 || low.length<9 || median(high)<=median(low)) return false;
  let ranks=0;
  for(const n of high) ranks+=(bound(low,n,false)+bound(low,n,true))*.5;
  const share=ranks/(high.length*low.length);
  const se=Math.sqrt((high.length+low.length+1)/(12*high.length*low.length));
  return share>=.65 && (share-.5)/se>=3;
}
function difference(measure, high, low) {
  const highAll=[...high[0],...high[1]].sort(ascending), lowAll=[...low[0],...low[1]].sort(ascending);
  const hi=median(highAll),lo=median(lowAll), gap=hi-lo;
  const iqr=quantile(measure.sorted,.75)-quantile(measure.sorted,.25);
  if (gap<=Math.max(iqr*.25,Math.max(Math.abs(hi),Math.abs(lo))*1e-7)) return null;
  if (!confirmed(high[0],low[0]) || !confirmed(high[1],low[1])) return null;
  return {hi,lo,highCount:highAll.length,lowCount:lowAll.length};
}

function dependentMeasures(measures) {
  const aliases=new Set(), arithmetic=new Set();
  // Look for copies, unit conversions and identities on a bounded, spread-out set of shared records.
  const n=measures[0]?.values.length || 0, ids=[];
  for(let k=0;k<Math.min(n,180);k++) ids.push(Math.floor((k+.5)*n/Math.min(n,180)));
  const close=(a,b)=>Number.isFinite(a)&&Number.isFinite(b)&&Math.abs(a-b)<=1e-8*Math.max(1,Math.abs(a),Math.abs(b));
  for(let i=0;i<measures.length;i++) for(let j=i+1;j<measures.length;j++) {
    const a=measures[i], b=measures[j], points=ids.filter(k=>Number.isFinite(a.values[k])&&Number.isFinite(b.values[k]));
    if(points.length<20) continue;
    const first=points[0], next=points.find(k=>a.values[k]!==a.values[first]);
    if(next==null) continue;
    const slope=(b.values[next]-b.values[first])/(a.values[next]-a.values[first]), offset=b.values[first]-slope*a.values[first];
    if(slope && points.every(k=>close(b.values[k],slope*a.values[k]+offset))) aliases.add(b.name);
    if ([(x,y)=>close(y,x*x),(x,y)=>close(x,y*y),(x,y)=>close(x*y,1)].some(fn=>points.every(k=>fn(a.values[k],b.values[k]))))
      arithmetic.add([a.name,b.name].sort().join("\x00"));
    for(let m=0;m<measures.length;m++) {
      if(m===i||m===j) continue;
      const c=measures[m], common=points.filter(k=>Number.isFinite(c.values[k]));
      if(common.length<20) continue;
      const relation = [ (x,y)=>x+y, (x,y)=>x*y, (x,y)=>x-y, (x,y)=>y-x, (x,y)=>x/y, (x,y)=>y/x ]
        .some(fn=>common.every(k=>close(c.values[k],fn(a.values[k],b.values[k]))));
      if(relation) for(const pair of [[a,b],[a,c],[b,c]]) arithmetic.add([pair[0].name,pair[1].name].sort().join("\x00"));
    }
  }
  return {aliases,arithmetic};
}

const limits = {
  association:"Other differences between the records could explain this comparison.",
  time:"Changes in recording habits or in the mix of entries could affect the comparison. One period cannot establish a recurring cycle.",
  rates:"The recorded event may have other explanations. Use the comparison to review the process, not to decide an individual case.",
};
function finding(kind, cols, score, headline, evidence, whyItMatters, action, howToCheck, confidence, limitations, checked) {
  return {id:[kind,...cols.map(c=>c.name)].join("/"),kind,columns:cols.map(c=>c.name),score,headline,evidence,whyItMatters,action,howToCheck,confidence,limitations,checked};
}

function compareGroups(group, measure, parts) {
  const groups=groupValues(group,measure,parts);
  if(groups.size<2) return null;
  const ordered=[...groups].sort((a,b)=>median(a[1][0])-median(b[1][0]));
  const [lowKey, low]=ordered[0], [highKey, high]=ordered.at(-1);
  const d=difference(measure,high,low);
  if(!d) return null;
  const g=label(group), m=label(measure), highName=groupText(group,highKey,"the higher group"),lowName=groupText(group,lowKey,"the lower group");
  const bands=Boolean(group.bands);
  const evidence=bands ? "For "+g+" "+highName+", the middle "+m+" was "+number(d.hi)+" ("+number(d.highCount)+" rows). For "+g+" "+lowName+", it was "+number(d.lo)+" ("+number(d.lowCount)+" rows)." :
    "Within "+g+", the middle "+m+" was "+number(d.hi)+" for "+highName+" ("+number(d.highCount)+" rows) and "+number(d.lo)+" for "+lowName+" ("+number(d.lowCount)+" rows).";
  return finding(bands?"numeric-relationship":"group-difference",[group,measure],bands?71:74,
    bands?m+" differed across ranges of "+g:m+" varied by "+g,evidence,
    "The middle values show what was typical in each group, even when a few entries were very large.",
    "Compare a few ordinary entries from each group for a practical difference you can investigate.",
    "Repeat the same group comparison on new entries recorded under similar conditions.",
    "Repeated in two parts of the sheet",[limits.association, ...(bands?["This compares ranges. Values between or beyond them can behave differently."]:[])],
    ["Selected the strongest median contrast in the first part, then checked the same groups in the second.","Required enough rows in both parts and a consistent difference across the distributions."]);
}

function proportion(values) {return values.reduce((sum,x)=>sum+x,0)/values.length;}
function enoughRateGap(hi,lo) {
  const p=proportion(hi),q=proportion(lo), pooled=(p*hi.length+q*lo.length)/(hi.length+lo.length);
  const err=Math.sqrt(pooled*(1-pooled)*(1/hi.length+1/lo.length));
  return Math.min(hi.length,lo.length)>=12 && p-q>=.1 && err>0 && (p-q)/err>=2.8;
}
function eventDifference(group,event,parts,missing=false) {
  const groups=groupValues(group,event,parts);
  if(groups.size<2) return null;
  const sorted=[...groups].sort((a,b)=>proportion(a[1][0])-proportion(b[1][0]));
  const [lowKey,lo]=sorted[0], [highKey,hi]=sorted.at(-1);
  if(!enoughRateGap(hi[0],lo[0])||!enoughRateGap(hi[1],lo[1])) return null;
  const fullHigh=hi.flat(),fullLow=lo.flat(), ph=proportion(fullHigh),pl=proportion(fullLow);
  if(ph>=.99&&pl<=.01) return null;
  const groupName=label(group),outcome=event.description;
  const category=(k,h)=>missing?(k==="missing"?"rows with a blank":"rows with a value"):group.bands?
    "rows with "+groupName+" "+groupText(group,k,""):groupText(group,k,h?"the higher-rate group":"the lower-rate group");
  const ev=(arr,rate)=>number(Math.round(arr.length*rate))+" of "+number(arr.length)+" ("+percent(rate)+")";
  return finding(missing?"missingness-outcome":"event-rate",[group,event],missing?88:90,
    missing?"A blank in "+groupName+" coincided with a different event rate":outcome+" differed across "+groupName,
    "The sheet recorded "+outcome+" in "+ev(fullHigh,ph)+" for "+category(highKey,true)+" and "+ev(fullLow,pl)+" for "+category(lowKey,false)+".",
    missing?"How a field gets filled in may influence which cases show up in the data.":"This points to a difference worth understanding in the existing process.",
    missing?"Check when this field is entered and whether some outcomes are recorded before the field can be completed.":"Review how the groups were recorded and what was already known before the event.",
    "Recount the events and the total entries in each group on a later sheet with known outcomes.",
    "Repeated in two parts of the sheet",[limits.rates],["Required an event-rate gap in both parts and checked its size against the number of outcomes observed.","Skipped near-perfect separation that could reveal the recorded answer."]);
}

function timeChecks(date, measure) {
  const days=new Map();
  for(let i=0;i<date.values.length;i++) {
    const stamp=date.values[i],val=measure.values[i];
    if(!Number.isFinite(stamp)||!Number.isFinite(val)) continue;
    if(!days.has(stamp)) days.set(stamp,[]);
    days.get(stamp).push(val);
  }
  const daily=[...days].sort((a,b)=>a[0]-b[0]).map(([day,v])=>({day,value:median(v.sort(ascending)),count:v.length}));
  if(daily.length<18) return [];
  const result=[],m=label(measure),d=label(date),length=Math.floor(daily.length/3), early=daily.slice(0,length),late=daily.slice(-length);
  // Weight recorded days equally. Each comparison must recur on alternating days in each time period.
  const halves=items=>[0,1].map(side=>distribution(items.filter((_,i)=>i%2===side).map(x=>x.value)));
  const left=halves(early),right=halves(late);
  const typical=period=>median(distribution(period.map(p=>p.value)));
  const e=typical(early),l=typical(late),higher=l>e;
  const calendar={sorted:distribution(daily.map(day=>day.value))};
  if(difference(calendar,higher?right:left,higher?left:right)) {
    const period=items=>iso(items[0].day)+" to "+iso(items.at(-1).day)+" ("+items.length+" recorded days)";
    result.push(finding("change-over-time",[date,measure],82,
      "Typical "+m+" was "+(higher?"higher":"lower")+" later in the sheet",
      "The middle daily value was "+number(e)+" during "+period(early)+" and "+number(l)+" during "+period(late)+", using "+d+".",
      "A shift that shows up across many recorded days may be worth investigating.",
      "Check what changed between these dates, including how the entries were collected.",
      "Track the same daily measure through another comparable period.",
      "Repeated across recorded days",[limits.time],["Gave each dated day equal weight and used its median.","Compared the earliest and latest thirds of recorded days and checked each change on alternating days."]));
  }
  const weeks=new Map();
  for(const entry of daily) {
    const monday=entry.day-((new Date(entry.day).getUTCDay()+6)%7)*dayMs;
    if(!weeks.has(monday)) weeks.set(monday,[]);
    weeks.get(monday).push(entry);
  }
  const periods=[...weeks].filter(([,entries])=>entries.length>=5).map(([week,entries])=>[week,entries,typical(entries)]);
  if(periods.length<9) return result;
  const byValue=periods.slice().sort((a,b)=>a[2]-b[2]);
  const positions=new Map(byValue.map(([week],i)=>[week,i]));
  function otherQuantile(p,exclude) {
    const index=(byValue.length-2)*p, a=Math.floor(index), b=Math.ceil(index);
    const read=i=>byValue[i+(i>=exclude?1:0)][2];
    return read(a)*(1-index+a)+read(b)*(index-a);
  }
  let best=null;
  for(let i=2;i<periods.length-2;i++) {
    const [week,entries,value]=periods[i];
    if(week-periods[i-2][0]!==14*dayMs || periods[i+2][0]-week!==14*dayMs) continue;
    const index=positions.get(week);
    const center=otherQuantile(.5,index), q1=otherQuantile(.25,index),q3=otherQuantile(.75,index),spread=q3-q1;
    const dev=value-center;
    const typicalDailySpread=quantile(calendar.sorted,.75)-quantile(calendar.sorted,.25);
    const neighbors=[periods[i-2],periods[i-1],periods[i+1],periods[i+2]].map(period=>period[2]).sort(ascending);
    const localSpread=quantile(neighbors,.75)-quantile(neighbors,.25);
    const minGap=Math.max(Math.min(spread*2.5,Math.max(localSpread*3,spread*1.5)),typicalDailySpread*.85,Math.abs(center)*.05,1e-8);
    if(Math.abs(dev)<=minGap || value>=q1-1.5*spread && value<=q3+1.5*spread) continue;
    const sign=Math.sign(dev);
    if(neighbors.some(v=>sign*(value-v)<minGap*.65)) continue;
    if(halves(entries).some(side=>sign*(median(side)-center)<minGap*.65)) continue;
    const score=Math.abs(dev)/minGap;
    if(!best||score>best.score) best={week,entries,center,value,dev,score,others:periods.length-1};
  }
  if(best) {
    const which=best.dev>0?"high":"low";
    result.push(finding("unusual-period",[date,measure],86,
      "One recorded week stood out for "+m,
      "In the week starting "+iso(best.week)+", its typical daily value was "+number(best.value)+" across "+best.entries.length+" recorded days. The middle of "+best.others+" other weekly values was "+number(best.center)+".",
      "This was an unusually "+which+" week compared with the surrounding weeks.",
      "Review records for that week for a one-off change, a missing batch or a recording error.",
      "Compare the original entries with their source and track the next few complete weeks.",
      "One unusual period",[limits.time],["Compared weekly medians only for weeks with at least five recorded days.","Checked both parts of the flagged week and its four neighboring weeks."]));
  }
  return result;
}

function concentration(group,parts) {
  const counts=new Map();
  group.values.forEach((v,i)=>{
    if(!v) return;
    if(!counts.has(v)) counts.set(v,[0,0]);
    counts.get(v)[parts[i]]++;
  });
  if(counts.size<2 || counts.size>24) return null;
  const ordered=[...counts].sort((a,b)=>b[1][0]-a[1][0]);
  const [top,n]=ordered[0],tot=[0,1].map(s=>ordered.reduce((sum,[,v])=>sum+v[s],0));
  if(tot.some(t=>t<24)||tot[0]+tot[1]-n[0]-n[1]<10) return null;
  const cutoff=Math.max(.55,1/counts.size+.17);
  if(n.some((v,s)=>v/tot[s]<cutoff)||ordered.slice(1).some(([,v])=>v[1]>=n[1])) return null;
  const share=(n[0]+n[1])/(tot[0]+tot[1]);
  return finding("concentration",[group],61,"Most recorded entries shared one "+label(group)+" value",
    safeGroup(top,"One group")+" accounted for "+number(n[0]+n[1])+" of "+number(tot[0]+tot[1])+" populated entries ("+percent(share)+") across "+counts.size+" groups.",
    "The largest group has the greatest influence on overall counts.",
    "Sort the counts by group and check whether the largest group matches what you usually record.",
    "Compare these shares with a separate period and check whether any groups were left out.",
    "Direct count",["This describes representation in the sheet. It does not measure the size or value of a group outside it."],["Counted populated entries and checked that the same group led in both parts."]);
}

function valueConcentration(c,parts) {
  const additive = /\b(?:sales|revenue|cost|spend|amount|expenses?|litres|liters|kwh|kilograms|kg|distance|minutes|hours|quantity|units|volume|consumption)\b/;
  if(!additive.test(key(c.name)) || /\b(?:average|avg|median|rate|percent|pct|per|price)\b/.test(key(c.name)) ||
    c.sorted.length<60 || c.sorted[0]<0 || c.sorted.at(-1)<=0) return null;
  function topShare(values) {
    const count=Math.ceil(values.length*.1), scale=values.at(-1);
    if(!scale) return 0;
    const total=values.reduce((s,n)=>s+n/scale,0);
    return values.slice(-count).reduce((s,n)=>s+n/scale,0)/total;
  }
  const ratio=topShare(c.sorted);
  if(ratio<.48 || [0,1].some(part=>{
    const values=distribution(c.values.filter((_,i)=>parts[i]===part));
    return values.length<22 || topShare(values)<.43;
  })) return null;
  const count=Math.ceil(c.sorted.length*.1);
  return finding("value-concentration",[c],73,"A few large entries accounted for much of "+label(c),
    "The largest "+number(count)+" of "+number(c.sorted.length)+" recorded entries accounted for "+percent(ratio)+" of the summed "+label(c)+".",
    "A few large amounts can move the total even when most entries stay similar.",
    "Review the largest amounts and check whether they represent recurring activity, a one-off or a recording error.",
    "Compare both the overall total and the middle entry in the next period.",
    "Repeated in two parts of the sheet",["Large entries can be valid. The result describes their share of the sheet."],
    ["Used populated nonnegative measures and checked the largest tenth in each part."]);
}

function typicalMissing(c,total) {
  const ratio=c.missing/total;
  if(!c.missing||total<8||ratio<.1||c.missing<4) return null;
  return finding("data-health",[c],ratio>=.5?81:60,"Some entries are missing "+label(c),
    number(c.missing)+" of "+number(total)+" rows ("+percent(ratio)+") have no recorded value for "+label(c)+".",
    "Comparisons using this column describe only rows with a value.",
    "Look at the source for a few blank entries and distinguish unavailable information from zero.",
    "Count blank entries again after the next import or after updating the source.",
    "Direct count",["The file alone cannot explain why an entry was left blank."],["Counted missing values in the full detected column profile."]);
}

function checkedSelection(all,max) {
  return all.slice().sort((a,b)=>Number(/\b(?:copy|duplicate|converted|scaled|cents|normalized|index)\b/.test(key(a.name)))-Number(/\b(?:copy|duplicate|converted|scaled|cents|normalized|index)\b/.test(key(b.name)))).slice(0,max);
}

export function smartInsights(data, detected, options={}) {
  const rows=data?.rows??[], rowCount=rows.length, checked=[], candidates=[];
  if(!rowCount || !detected?.columns?.length) return {cards:[],checked:["Open a spreadsheet to check its recorded values."],rowCount,rowsChecked:0};
  const {sample,parts}=sampleRows(rows);
  const metadata=detected.columns;
  const explicit=Object.hasOwn(options,"target");
  const targetName=explicit?options.target:detected.suggestedTarget;
  const usable=metadata.filter(c=>safeColumn(c,targetName));
  const eligible=usable.filter(c=>!lateFields.test(key(c.name)) && c.name!==targetName);
  const target=usable.find(c=>c.name===targetName&&c.unique===2&&!c.missing);
  const positive=options.positiveLabel??(target?.name===detected.target?detected.suggestedPositive:"");
  const labelValues=target?new Set(sample.map(row=>cell(row[target.name]))):new Set();
  const event=target&&positive&&labelValues.size===2&&labelValues.has(positive) ?
    {...target,values:sample.map(row=>Number(cell(row[target.name])===positive)),description:label(target)+(eventLabels.test(positive)?" = “"+positive+"”":" at the selected answer")} : null;
  const unitColumns=metadata.filter(c=>currencyName.test(key(c.name))||unitName.test(key(c.name))&&c.type!=="numeric");
  const numericCols=eligible.filter(c=>c.type==="numeric"&&c.unique>1&&!unitColumns.includes(c));
  const mixed=numericCols.filter(c=>unitIssue(c,unitColumns));
  for(const c of mixed.slice(0,1)) {
    const u=unitIssue(c,unitColumns);
    const discloseUnit=safeColumn(u,targetName);
    candidates.push(finding("inconsistent-units",discloseUnit?[c,u]:[c],96,"Check the units before comparing "+label(c),
      (discloseUnit?label(u):"The unit field")+" has "+number(u.unique)+" distinct recorded values and "+number(u.missing)+" blank entries in this sheet.",
      "Amounts expressed in different or unknown units cannot be compared directly.",
      "Choose one unit or convert the values to a common unit using a documented conversion.",
      "Reopen the corrected sheet and verify the unit for each populated measurement.",
      "Direct check",["A unit problem can be assessed only when the sheet identifies its units."],["Excluded the affected measure from numeric comparisons."]));
  }
  const numerical=checkedSelection(numericCols.filter(c=>!mixed.includes(c)&&c.unique>2),MAX_MEASURES).map(c=>{
    const values=sample.map(row=>numeric(row[c.name]));
    return {...c,values,sorted:distribution(values)};
  }).filter(c=>c.sorted.length>=24);
  const {aliases,arithmetic}=dependentMeasures(numerical);
  const numbers=numerical.filter(c=>!aliases.has(c.name));
  const groups=checkedSelection(eligible.filter(c=>c.name!==targetName && !unitColumns.includes(c) &&
    ["categorical","boolean"].includes(c.type)&&c.unique>=2&&c.unique<=24),MAX_GROUPS).map(c=>({...c,values:sample.map(r=>cell(r[c.name]))}))
    .filter(c=>!c.values.some(value=>confidentialValue.test(value)));
  // If a named observed target was not explicit enough to preselect, never silently treat another binary flag as its answer.
  const dates=eligible.filter(c=>c.type==="date"&&c.unique>=18);
  const date=dates.find(c=>c.name===detected.dateColumn)||dates[0];
  const calendar=date?{...date,values:sample.map(row=>{
    const stamp=dateValue(row[date.name]); return Number.isFinite(stamp)?Math.floor(stamp/dayMs)*dayMs:NaN;
  })}:null;
  const add=f=>{if(f)candidates.push(f);};
  for(const c of eligible) if(!unitColumns.includes(c)) add(typicalMissing(c,rowCount));
  for(const g of groups) {
    add(concentration(g,parts));
    for(const n of numbers) add(compareGroups(g,n,parts));
    if(event) add(eventDifference(g,event,parts));
  }
  for (let i=0;i<numbers.length;i++) {
    const x=numbers[i],bands=middleGroup(x);
    add(valueConcentration(x,parts));
    if(calendar) for(const f of timeChecks(calendar,x)) add(f);
    if(!bands) continue;
    for(let j=i+1;j<numbers.length;j++) {
      const y=numbers[j];
      if(!arithmetic.has([x.name,y.name].sort().join("\x00"))) {
        const forward=compareGroups(bands,y,parts);
        const reverse=forward?null:middleGroup(y);
        add(forward || (reverse && compareGroups(reverse,x,parts)));
      }
    }
    if(event) {
      // A continuous value that directly separates the answers is too likely to encode their result.
      const byAnswer=[[],[]];
      x.values.forEach((v,k)=>{if(Number.isFinite(v))byAnswer[event.values[k]].push(v);});
      const [neg,pos]=byAnswer.map(distribution);
      if(neg.length && pos.length && Math.max(neg[0],pos[0])<=Math.min(neg.at(-1),pos.at(-1))) add(eventDifference(bands,event,parts));
    }
  }
  if(event) for(const c of [...numbers,...groups]) if(c.missing>=12 && rowCount-c.missing>=12) {
    add(eventDifference({...c,values:sample.map(r=>cell(r[c.name])?"present":"missing")},event,parts,true));
  }

  checked.push(sample.length<rowCount?"Compared "+number(sample.length)+" rows selected across all "+number(rowCount)+" entries. Missing-value counts and units use the full column profile.":"Checked the "+number(rowCount)+" rows in this sheet.");
  checked.push("Inspected up to "+MAX_MEASURES+" numeric columns, "+MAX_GROUPS+" group columns and one date column. Personal identifiers, sensitive traits and known outcome leaks are excluded.");
  checked.push(numbers.length?"Checked typical values across supported groups and numeric ranges. Repeated differences must appear in both parts of the sheet.":"No comparable numeric column with enough populated observations was available.");
  checked.push(calendar?"Checked recorded days and weeks for changes. Repeated seasons are outside this check.":"No eligible date column with at least 18 distinct values was available for a time comparison.");
  checked.push(event?"Compared recorded event rates, including blank versus populated fields where enough cases existed.":"Event-rate checks need a clearly identified two-answer outcome and a known answer of interest.");
  if(mixed.length) checked.push("Skipped numeric comparisons for "+mixed.length+" measurement column"+(mixed.length===1?"":"s")+" with inconsistent or missing units.");
  if(aliases.size||arithmetic.size) checked.push("Skipped copies, unit conversions or arithmetic identities when comparing numeric columns.");
  const ranking=candidates.sort(scoreSort),selected=[],kinds=new Map();
  function take(card) {
    const {score,...publicCard}=card;
    if(sample.length<rowCount && !["data-health","inconsistent-units"].includes(card.kind)) {
      publicCard.limitations=[...publicCard.limitations,"Based on "+number(sample.length)+" rows sampled across the "+number(rowCount)+" entries."];
    }
    selected.push(publicCard); kinds.set(card.kind,(kinds.get(card.kind)||0)+1);
  }
  for(const card of ranking) if(!kinds.has(card.kind)&&selected.length<8) take(card);
  for(const card of ranking) if((kinds.get(card.kind)||0)<2&&!selected.some(c=>c.id===card.id)&&selected.length<8) take(card);
  selected.sort((a,b)=>ranking.findIndex(c=>c.id===a.id)-ranking.findIndex(c=>c.id===b.id));
  if(!selected.length) checked.push("No comparison met the checks for a repeatable difference or a notable data-quality issue.");
  return {cards:selected,checked,rowCount,rowsChecked:sample.length};
}
