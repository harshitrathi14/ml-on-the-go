import test from "node:test";
import assert from "node:assert/strict";
import {exampleData, exampleList, descriptiveResult} from "./examples.mjs";
import {csvCell,parseCSV,splitData} from "./data.mjs";
import {detectSchema} from "./schema.mjs";
import {quickInsights} from "./quick-insights.mjs";
import {trainModel,scoreModel} from "./model.mjs";

test("each example roundtrips as a reproducible fictional spreadsheet with usable guidance",()=>{
  const examples=exampleList();
  assert.equal(examples.length,11);
  assert.deepEqual(new Set(examples.map(x=>x.group)),new Set(["Small business","Home and travel"]));
  for(const example of examples){
    const a=exampleData(example.id),b=exampleData(example.id);
    assert.deepEqual(a,b);assert.notEqual(a.rows,b.rows);
    const csv=[a.columns,...a.rows.map(row=>a.columns.map(name=>row[name]))].map(r=>r.map(csvCell).join(",")).join("\n");
    assert.deepEqual(parseCSV(csv),{columns:a.columns,rows:a.rows});
    assert.ok(example.question.endsWith("?") && example.sheet.length>15 && example.action.length>15);
    const schema=detectSchema(a);
    assert.ok(quickInsights(a,schema).statements.length>0,example.id);
    if (example.predictive) {
      assert.equal(schema.target,a.columns.at(-1),example.id);
      assert.deepEqual(new Set(schema.labels),new Set(["yes","no"]));
      assert.ok(a.exampleContext.definition && a.exampleContext.asOf,example.id);
      const splits=splitData(a.rows,schema.target,"yes",42,schema.dateColumn);
      for(const cohort of Object.values(splits)) assert.equal(new Set(cohort.map(r=>r[schema.target])).size,2,example.id);
      const fitted=trainModel({algorithm:"logistic",rows:splits.train,features:schema.features,
        target:schema.target,positiveLabel:"yes",seed:42});
      assert.ok(scoreModel(fitted,splits.test).every(n=>Number.isFinite(n)&&n>=0&&n<=1),example.id);
    } else {
      assert.equal(schema.target,"",example.id);
      assert.equal(a.exampleContext,undefined);
    }
  }
  assert.throws(()=>exampleData("missing"),/Select/);
});

test("derived fuel rates use distance and measured consumption from the same trip",()=>{
  for(const row of exampleData("fuel-use").rows) {
    assert.equal(row.litres_per_100km,(100*Number(row.litres_used)/Number(row.distance_km)).toFixed(2));
  }
});

test("all five descriptive examples answer their intended question and keep metadata out of spreadsheets", () => {
  const targets = {"bakery-waste":/most leftovers.*unsold out of/, "water-use":/peaked at .* litres on 2025-/,
    "fuel-use":/total litres divided by total distance/, "grocery-spending":/median of 160 receipts/, "home-electricity":/first 7 recorded days and .* last 7/};
  for (const [id,pattern] of Object.entries(targets)) {
    const data=exampleData(id), answer=descriptiveResult(data);
    assert.match(answer.answer,pattern); assert.ok(answer.action);
    assert.equal(data.exampleId,id); assert.ok(!data.columns.includes("exampleId"));
    assert.deepEqual(descriptiveResult(data,answer.question),answer);
  }
  assert.equal(descriptiveResult(exampleData("late-invoices")),null);
});

test("compatible uploads use real values, units and dates; filenames alone never activate an example",()=>{
  const data = (csv,id) => Object.assign(parseCSV(csv),{name:"Example · "+id+".csv"});
  assert.equal(descriptiveResult(data("x,y\n1,2","fuel-use")),null);
  const fuel=data("route,distance_km,litres_used\nUrban,10,2\nUrban,90,4\nRing,100,7","fuel-use");
  assert.match(descriptiveResult(fuel).answer,/Ring had the highest.*Ring used 7 L\/100 km, Urban used 6 L\/100 km/);
  const bakery=data("product,units_baked,unsold_units\nBun,100,10\nLoaf,50,8\nBun,30,1","bakery-waste");
  assert.match(descriptiveResult(bakery).answer,/Bun had the most leftovers, with 11 unsold out of 130 baked/);
  const water=data("observed_on,water_used_litres\n2025-03-02,50\n2025-03-01,90","water-use");
  assert.match(descriptiveResult(water).answer,/90 litres on 2025-03-01/);
  water.rows.push({...water.rows[0]});assert.match(descriptiveResult(water).answer,/more than one reading/);
  const receipts=data("shop,receipt_amount,currency\nCorner,9,USD\nShop,110,JPY","grocery-spending");
  assert.match(descriptiveResult(receipts).answer,/mixed or missing currency/);
});
