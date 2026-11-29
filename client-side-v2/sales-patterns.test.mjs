import test from "node:test";
import assert from "node:assert/strict";
import {salesPatterns, salesPatternsFor} from "./sales-patterns.mjs";
import {sheetOverview} from "./quick-insights.mjs";
import {answerLocally} from "./chat.mjs";
import {detectSchema} from "./schema.mjs";

const table=rows=>({columns:Object.keys(rows[0]),rows});
const pack=items=>items.map(i=>i.factor);
function salesHistory() {
  const rows=[];
  for (let day=0; day<1096; day++) {
    const d=new Date(Date.UTC(2022,0,1+day)), month=d.getUTCMonth(), weekday=d.getUTCDay();
    for(let slot=0;slot<4;slot++){
      const returning=slot===1||slot===3, discounted=slot>=2, coastal=(day+slot)%2===0;
      const units=1+(month===11?2:0)+(returning?1:0);
      const sale=(units*(18+(coastal?3:0))*(discounted?.85:1))+(weekday===5?9:0)+day*.01;
      rows.push({"Order Date":d.toISOString().slice(0,10),netSalesUSD:sale.toFixed(2),"Buyer Age":String(20+(day*3+slot*11)%65),
        buyerType:returning?"Returning":"New","Shop Region":coastal?"Coast":"Inland",discount_pct:discounted?"15":"0",quantity:String(units),
        email:"unshared@example.test",buyer_id:"private-"+day+"-"+slot});
    }
  }
  return table(rows);
}

test("three years of actual dated baskets distinguish recurring months, weekdays and supported buyer, region and discount groups",()=>{
  const data=salesHistory(),s=salesPatterns(data);
  assert.equal(s.outcomeColumn,"netSalesUSD"); assert.equal(s.metric,"amount");
  assert.equal(s.items[0].factor,"seasonality");assert.match(s.items[0].evidence,/US\$[\d.]+ in December/);
  assert.match(s.items[0].evidence,/3 of 3 full years|2 of 3 full years/);
  for(const factor of ["weekday","location","customer","discount"])assert.ok(pack(s.items).includes(factor),factor);
  assert.ok(!pack(s.items).includes("age"));assert.ok(!pack(s.items).includes("quantity"));
  assert.match(s.items.find(i=>i.factor==="discount").action,/product and quantity/);
  assert.match(s.items.find(i=>i.factor==="location").action,/service availability/);
  assert.doesNotMatch(JSON.stringify(s),/private-|unshared@/);
  const ctx={data,detected:detectSchema(data)},main=sheetOverview(data,ctx.detected);
  assert.equal(main.answer,s.items[0].evidence);
  assert.match(answerLocally("Does buyer age matter for our sales?",ctx),/Buyer Age.*enough evidence/);
  assert.match(answerLocally("Do discounts affect sales?",ctx),/without a discount.*with a discount/);
  assert.match(answerLocally("What seems to affect how much my customers spend?",ctx),/December.*staffing/);
  assert.equal(salesPatternsFor(data),salesPatternsFor(data));
});

test("a monotonic calendar trend, a one-off spike, and a short file do not imply repeatable annual seasonality",()=>{
  const data=salesHistory();
  data.rows.forEach((r,i)=>{r.netSalesUSD=String(50+.1*Math.floor(i/4));});
  let summary=salesPatterns(data);assert.ok(!pack(summary.items).includes("seasonality"));
  data.rows.forEach((r,i)=>{r.netSalesUSD=String(50+.1*Math.floor(i/4)+(r["Order Date"].startsWith("2023-07")?100:0));});
  summary=salesPatterns(data);assert.ok(!pack(summary.items).includes("seasonality"));
  const short=table(data.rows.slice(0,200)),result=salesPatterns(short);
  assert.ok(!pack(result.items).includes("seasonality"));assert.match(result.notes.join(" "),/two full calendar years/);
  assert.match(answerLocally("Is seasonality a factor?",{data:short}),/two full calendar years/);
});

test("weekday mix alone cannot create an annual seasonal claim",()=>{
  const data=salesHistory();
  data.rows=data.rows.filter(r=>{
    const d=new Date(r["Order Date"]), wd=d.getUTCDay();
    return d.getUTCMonth()===11 ? wd===0||wd===6 : true;
  });
  data.rows.forEach(r=>{const wd=new Date(r["Order Date"]).getUTCDay();r.netSalesUSD=String(wd===0||wd===6?100:40);});
  const s=salesPatterns(data);
  assert.ok(!pack(s.items).includes("seasonality"),JSON.stringify(s.items));
});

test("purchase rates use observed opportunities, tolerate mixed sale currencies and reject single-outcome labels",()=>{
  const rows=Array.from({length:100},(_,i)=>({converted:i%50<(i<50?40:15)?"YES":"No",
    salesAmount:"15",salesCurrency:i%2?"USD":"EUR",acquisitionChannel:i<50?"Walk in":"Web",customerAge:i<50?"30":"55"}));
  const s=salesPatterns(table(rows));assert.equal(s.metric,"purchase");
  assert.match(s.items.find(i=>i.factor==="channel").evidence,/80%.*40 of 50.*30%.*15 of 50/);
  assert.match(s.items.find(i=>i.factor==="age").action,/service availability/);
  const onlyBuyers=table(rows.map(r=>({...r,converted:"yes",salesCurrency:"USD"})));
  const paid=salesPatterns(onlyBuyers);assert.equal(paid.metric,"amount");assert.match(paid.basis,/non-purchases/);
  assert.equal(salesPatterns(table(rows.map(r=>({purchased:"yes",region:r.acquisitionChannel})))).items.length,0);
});

test("amounts stay within one known unit, small or near-identical and confidential groups are omitted",()=>{
  const rows=Array.from({length:60},(_,i)=>({SalesAmount:i<30?"200":"100",CurrencyCode:"CAD",region:i<30?"Nairobi":"Mombasa",discount:i<5?"5":"0",buyerEmail:"a@example.test"}));
  const s=salesPatterns(table(rows));assert.match(s.items[0].evidence,/200 CAD for Nairobi and 100 CAD/);
  assert.deepEqual(pack(s.items),["location"]);assert.ok(!JSON.stringify(s).includes("a@example"));
  rows[23].CurrencyCode="";assert.match(salesPatterns(table(rows)).basis,/currency/);assert.equal(salesPatterns(table(rows)).items.length,0);
  rows[23].CurrencyCode="EUR";assert.equal(salesPatterns(table(rows)).items.length,0);
  const travel=table([{trip_date:"2024-01-06",distance_km:"20",route:"W"}]);assert.equal(salesPatterns(travel),null);
});

test("recorded history uses distinct eligible buyer columns and explicit units without comparing raw IDs",()=>{
  const data=table(Array.from({length:80},(_,i)=>({net_revenue:i>=40?"100":"40",buyerTenureMonths:i<40?"2":"12",
    loyalty_points:i%2?"8":"3",priorPurchaseCount:i<40?"1":"5",buyerID:"u"+i})));
  const s=salesPatterns(data);const fields=s.items.map(i=>i.field);
  assert.ok(fields.includes("buyerTenureMonths"));assert.ok(fields.includes("priorPurchaseCount"));assert.ok(!fields.includes("loyalty_points"));
  assert.match(s.items[0].evidence,/in the sheet’s units/);
  assert.match(answerLocally("Does buyer tenure matter?",{data}),/tenure months/);
});

function weeklyData(weeks, make) {
  const rows=[];
  for(let w=0;w<weeks;w++)for(let day=0;day<7;day++)for(let slot=0;slot<2;slot++){
    const custom=make(w,day,slot);
    if(!custom)continue;
    rows.push({saleDate:new Date(Date.UTC(2023,0,2+w*7+day)).toISOString().slice(0,10),
      saleAmount:"10",currency:"USD",orderId:"order-"+w+"-"+day+"-"+slot,...custom});
  }
  return table(rows);
}
test("matched weeks distinguish revenue growth from changes in volume and realized unit value",()=>{
  const data=weeklyData(26,(w,d,s)=>({quantity:w>=17?"3":"2",saleAmount:w>=17?"36":"20",unitPriceUSD:w>=17?"12":"10"}));
  const result=salesPatterns(data),trend=result.items.find(i=>i.factor==="trend"),basket=result.items.find(i=>i.factor==="basket");
  assert.match(trend.evidence,/US\$504.*US\$280/);assert.equal(trend.support.periods,8);assert.equal(trend.support.consistentPeriods,8);
  assert.equal(basket.support.earlierUnitsPerRow,2);assert.equal(basket.support.laterUnitsPerRow,3);
  assert.equal(basket.support.earlierRevenuePerUnit,10);assert.equal(basket.support.laterRevenuePerUnit,12);
  assert.match(basket.evidence,/Units per order went from 2 to 3.*recorded unit price/);
  for(const i of result.items)assert.ok(i.confidence && i.support?.rows>0 && Number.isFinite(i.priority));
  assert.ok(!result.items.some(i=>i.factor==="seasonality"));
  // A repeated order identifier means the file may contain line items.
  data.rows.forEach(row=>{row.orderId="same";});
  assert.match(salesPatterns(data).items.find(i=>i.factor==="basket").evidence,/per recorded row/);
});

test("unequal weekday coverage, flat revenue and smooth growth do not masquerade as a shock",()=>{
  const sparse=weeklyData(26,(w,d)=>w>=17 && d>2?null:{saleAmount:w>=17?"100":"10",quantity:"1"});
  assert.ok(!pack(salesPatterns(sparse).items).includes("trend"));
  const steady=weeklyData(80,(w)=>({saleAmount:String(40+w*1.5)}));
  const result=salesPatterns(steady);
  assert.ok(pack(result.items).includes("trend"));assert.ok(!pack(result.items).includes("unusual"));
  assert.equal(result.items.find(i=>i.factor==="trend").support.lagWeeks,52);
  const flat=salesPatterns(weeklyData(26,()=>({saleAmount:"15",quantity:"1"})));
  assert.ok(!flat.items.some(i=>["trend","unusual","basket"].includes(i.factor)));
});

test("isolated unusual weeks are checked against their local baseline and the prior year's recurring spikes",()=>{
  const changed=salesPatterns(weeklyData(76,w=>({saleAmount:w===72?"90":"25"})));
  const unusual=changed.items.find(i=>i.factor==="unusual");
  assert.ok(unusual);assert.equal(unusual.support.observed,1260);assert.equal(unusual.support.baseline,350);
  const holiday=salesPatterns(weeklyData(76,w=>({saleAmount:w===72 || w===20?"90":"25"})));
  assert.ok(!holiday.items.some(i=>i.factor==="unusual"));
  const drop=salesPatterns(weeklyData(76,w=>({saleAmount:w>=69?"9":"25"})));
  assert.ok(!drop.items.some(i=>i.factor==="unusual"));
});

function discountRows(multiplier) {
  const rows=[];
  for(const [product,qty,price] of [["Basic",1,10],["Pro",3,30]])for(let i=0;i<100;i++){
    const hasDiscount=product==="Pro"?i>=20:i>=80;
    rows.push({product,quantity:qty,discount:hasDiscount?"yes":"no",sales_amount:price*qty*(hasDiscount?multiplier:1),currency:"GBP"});
  }
  return table(rows);
}
test("discount checks suppress a pure basket mix illusion and express reversed matched evidence with both prices",()=>{
  const noEffect=salesPatterns(discountRows(1));
  assert.ok(!noEffect.items.some(i=>i.factor==="discount"));
  assert.match(noEffect.alsoChecked.find(v=>v.factor==="discount").reason,/same product and quantity.*no clear difference/);
  const cheaper=salesPatterns(discountRows(.8)),discount=cheaper.items.find(i=>i.factor==="discount");
  assert.equal(discount.confidence,"Matched comparison");
  assert.equal(discount.support.usual,50);assert.equal(discount.support.discounted,40);
  assert.equal(discount.support.difference,-10);assert.deepEqual(discount.support.matchedOn,["product","quantity"]);
  assert.match(discount.evidence,/50 GBP without a discount and 40 GBP with a discount/);assert.match(discount.check,/margin/);
});

test("concentration measures revenue shares and shows which proposed fields were unavailable",()=>{
  const rows=Array.from({length:200},(_,i)=>({sales:30,channel:i<150?"Shop":i<180?"Web":"Phone"}));
  const result=salesPatterns(table(rows)),top=result.items.find(i=>i.factor==="concentration");
  assert.equal(top.support.share,.75);assert.equal(top.support.groupRows,150);assert.match(top.evidence,/75% of recorded revenue.*75% of rows/);
  assert.equal(result.alsoChecked.find(i=>i.factor==="age").status,"missing");
  assert.equal(result.alsoChecked.find(i=>i.factor==="channel").status,"unclear");
  rows[0].sales=-3;assert.ok(!salesPatterns(table(rows)).items.some(i=>i.factor==="concentration"));
});

test("explicit monetary symbols and codes cannot quietly cross currencies or ignore unknown monetary units",()=>{
  const rows=Array.from({length:80},(_,i)=>({sales:i<40?"US$1,000.00":"USD 600",region:i<40?"East":"West"}));
  let result=salesPatterns(table(rows));assert.match(result.items[0].evidence,/US\$1,000.*US\$600/);
  rows[0].sales="EUR 900";assert.match(salesPatterns(table(rows)).basis,/multiple, missing or conflicting currency/);
  rows[0].sales="900";assert.match(salesPatterns(table(rows)).basis,/multiple, missing or conflicting currency/);
});

test("an actual recurring basket difference decomposes to quantity and realized unit value while incomplete baskets stay out",()=>{
  const data=salesHistory(),leader=salesPatterns(data).items[0];
  assert.equal(leader.factor,"seasonality");assert.equal(leader.support.basket.length,2);
  const [hi,lo]=leader.support.basket;
  assert.ok(hi.unitsPerRow>lo.unitsPerRow);
  assert.ok(Math.abs(hi.unitsPerRow*hi.revenuePerUnit-leader.support.groups[0].mean)<1e-8);
  assert.match(leader.details.join(" "),/include product mix and discounts/);
  for(const r of data.rows)if(r["Order Date"].includes("-12-"))r.quantity="";
  assert.ok(!salesPatterns(data).items[0].support.basket);
});

test("prior purchases support new-versus-returning comparisons and checkout-only discounts cannot explain conversion",()=>{
  const rows=Array.from({length:160},(_,i)=>({purchased:i%80<(i<80?20:55)?"yes":"no",previousPurchaseCount:i<80?0:4,
    couponUsed:i%80<(i<80?20:55)?"yes":"no"}));
  const result=salesPatterns(table(rows));
  assert.match(result.items.find(i=>i.factor==="customer").evidence,/customers with prior recorded purchases.*customers with no prior recorded purchases/);
  assert.ok(!result.items.some(i=>i.factor==="discount"));
  assert.match(result.alsoChecked.find(c=>c.factor==="discount").reason,/before the purchase decision/);
});

test("mixed currencies in a separate unit-price column cannot leak into recorded unit-price comparisons",()=>{
  const data=weeklyData(26,(w,d,s)=>({quantity:w>=17?"3":"2",saleAmount:w>=17?"36":"20",unitPrice:w>=17?"50":"2",priceCurrency:s?"USD":"EUR"}));
  const basket=salesPatterns(data).items.find(i=>i.factor==="basket");
  assert.ok(basket);assert.match(basket.evidence,/revenue per unit/);assert.doesNotMatch(basket.evidence,/quantity-weighted/);
});
