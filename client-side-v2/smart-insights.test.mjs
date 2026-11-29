import test from "node:test";
import assert from "node:assert/strict";
import {detectSchema} from "./schema.mjs";
import {smartInsights} from "./smart-insights.mjs";

function fixture(n,fn) {
  let state=1079045;
  const random=()=>{state=(Math.imul(1664525,state)+1013904223)>>>0;return state/4294967296;};
  const rows=Array.from({length:n},(_,i)=>fn(i,random));
  return {columns:Object.keys(rows[0]),rows};
}
function report(data,options) {return smartInsights(data,detectSchema(data),options);}
const date=day=>new Date(Date.UTC(2024,0,1+day)).toISOString().slice(0,10);
const card=(r,kind)=>r.cards.find(x=>x.kind===kind);

test("arbitrary business columns produce repeatable group, event-rate and blank-field findings",()=>{
  const data=fixture(1200,(_,rng)=>{
    const lane=rng()<.7?"standard":"express", isLate= rng()<(lane==="express"?.6:.14);
    return {dispatch_lane:lane, handling_minutes:(lane==="express"?42:16)+Math.floor(rng()*12),
      forecast_hint:isLate?"yes":"no", shipping_notes:isLate?"sensitive note 1":"sensitive note 2",
      confirmation_delay:rng()<(isLate?.70:.12)?"":Math.floor(rng()*45), arrived_late:isLate?"yes":"no"};
  });
  const r=report(data);assert.equal(r.rowsChecked,1200);
  assert.match(card(r,"group-difference").evidence,/standard|express/);
  assert.match(card(r,"event-rate").evidence,/arrived late.*of.*%/i);
  assert.match(card(r,"missingness-outcome").headline,/confirmation delay/);
  assert.ok(card(r,"data-health"));assert.ok(card(r,"concentration"));
  assert.doesNotMatch(JSON.stringify(r),/sensitive note|forecast.hint/);
  assert.deepEqual(r,report(data));
  for(const entry of r.cards) {
    for(const field of ["headline","evidence","whyItMatters","action","howToCheck","confidence"]) assert.ok(entry[field].length>10,field);
    assert.ok(entry.checked.length && entry.limitations.length);
  }
});

test("daily household readings reveal a sustained shift and one exceptional week without a seasonal claim",()=>{
  const data=fixture(196,(i,rng)=>({meter_day:date(i),water_used_litres:64+(i>=98?28:0)+(i>=70&&i<77?95:0)+Math.round(rng()*8)}));
  const r=report(data);assert.match(card(r,"change-over-time").headline,/higher later/);
  const spike=card(r,"unusual-period");assert.match(spike.evidence,/2024-03-11/);
  assert.match(spike.whyItMatters,/unusually high/);
  assert.doesNotMatch(r.cards.map(c=>c.headline).join(" "),/season|each year|recurr/);
});

test("numeric range comparisons catch a curved pattern without promising a constant slope",()=>{
  const data=fixture(1550,(_,rng)=>{const temp=Math.round(rng()*100);return {temperature_reading:temp,
    compressor_minutes:Math.round(10+Math.abs(temp-50)*1.3+rng()*14)};});
  const r=report(data), result=card(r,"numeric-relationship");
  assert.ok(result); assert.match(result.evidence,/between|at or/);
  assert.doesNotMatch(result.headline,/increases|causes|linear|always/);
});

test("a few large household bills can account for a measured share of spending",()=>{
  const r=report(fixture(780,(_,rng)=>({electricity_cost:rng()<.08?Math.round(1200+rng()*45):Math.round(21+rng()*12)})));
  assert.match(card(r,"value-concentration").evidence,/largest 78 of 780.*summed/);
});

test("explicit mixed currency and measurement units suppress affected numerical comparisons",()=>{
  const r=report(fixture(440,(i,rng)=>({route:i%3?"bus":"walk",cost_amount:i%3?900:7,currency:i%3?"JPY":"USD",
    package_weight:i%3?43:2,weight_unit:i%3?"pounds":"kilograms",packed_minutes:9+Math.floor(rng()*18)})));
  assert.ok(card(r,"inconsistent-units"));
  assert.ok(r.cards.every(c=>c.kind==="inconsistent-units"||!c.columns.some(n=>["cost_amount","package_weight"].includes(n))));
  const global=report(fixture(140,(i,rng)=>({reading:Math.round(rng()*35)+(i%2?100:0),unit:i%2?"psi":"bar",machine:i%2?"manual":"automatic"})));
  assert.ok(card(global,"inconsistent-units"));assert.ok(!card(global,"group-difference"));
});

test("private values and sensitive groups stay out, with opaque names for unrecognized category values",()=>{
  const data=fixture(500,(i,rng)=>({dispatch_team:i%2?"Jane Smith":"Arjun Rao",religion:i%2?"Christian":"Hindu",age:i%2?26:63,
    tag:i%2?"officer@example.test":"private@example.test",customer_id:"C-"+i,division:i%2?"Female":"Male",
    notes:i%2?"Personal details from call":"Confidential visit notes",
    handling_hours:(i%2?20:200)+rng()*2}));
  const r=report(data);assert.ok(card(r,"group-difference"));
  assert.doesNotMatch(JSON.stringify(r),/Jane|Smith|Arjun|Rao|religion|Christian|Hindu|@example|customer.id|Female|Male|division|personal details|confidential visit|“age”/i);
  assert.deepEqual(card(r,"group-difference").columns,["dispatch_team","handling_hours"]);
});

test("copies, affine conversions, quantity times price, and target leakage do not become discoveries",()=>{
  const data=fixture(500,(i,rng)=>{const x=1+Math.floor(rng()*40),y=1+Math.floor(rng()*18);return {
    parcel_weight:x,parcel_weight_scaled:10+x*2,unit_price:y,total_amount:x*y,
    four_squares:x*x,settled_after_event:i%2,final_probability:i%2,arrived_late:i%2?"yes":"no"};});
  const r=report(data);
  for(const c of r.cards.filter(c=>c.kind==="numeric-relationship")) {
    assert.ok(!c.columns.includes("parcel_weight_scaled"));
    for(const p of [["parcel_weight","four_squares"],["parcel_weight","total_amount"],["total_amount","unit_price"]])
      assert.notDeepEqual([...c.columns].sort(),p.sort());
  }
  assert.doesNotMatch(JSON.stringify(r),/settled.after|final.probability/);
  assert.ok(r.checked.some(msg=>/arithmetic identities/.test(msg)));
});

test("independent noise, scant groups and ambiguous binary labels do not yield comparison claims",()=>{
  const data=fixture(2500,(_,rng)=>({measurement:Math.round(rng()*1000),other_measurement:rng()*100,cohort:rng()<.5?"web":"store",
    outcome:rng()<.5?"east":"west"}));const r=report(data);
  assert.equal(r.cards.length,0);
  const small=report(fixture(16,(i)=>({channel:i%2?"mobile":"web",watts:i%2?97:16,purchased:i%2?"no":"yes"})));
  assert.ok(!small.cards.some(c=>["group-difference","numeric-relationship","event-rate"].includes(c.kind)));
  const data2=fixture(400,(i,rng)=>({section:rng()<.5?"one":"two",lane:i%3?"east":"west",amount:i%3?8+rng()*4:30+rng()*3}));
  assert.ok(!card(report(data2),"event-rate"));
  const explicit=report(data2,{target:"lane",positiveLabel:"east"});
  assert.ok(explicit.checked.some(v=>/Compared recorded event rates/.test(v)));
  assert.doesNotMatch(JSON.stringify(explicit),/“east”/);
});

test("a 50,000 row spreadsheet has bounded, deterministic work and accurately labeled sampled evidence",()=>{
  const data=fixture(50000,(_,rng)=>{const group=rng()<.7?"web":"store";return {channel:group,packing_hours:(group==="web"?60:20)+rng()*10};});
  const schema=detectSchema(data),r=smartInsights(data,schema);
  assert.equal(r.rowCount,50000);assert.equal(r.rowsChecked,8192);
  assert.ok(card(r,"group-difference").limitations.some(x=>/8,192.*50,000/.test(x)));
});
