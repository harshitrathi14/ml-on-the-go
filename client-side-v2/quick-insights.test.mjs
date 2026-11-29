import test from "node:test";
import assert from "node:assert/strict";
import {parseCSV} from "./data.mjs";
import {detectSchema} from "./schema.mjs";
import {quickInsights} from "./quick-insights.mjs";

function report(csv, name) {
  const data = parseCSV(csv);
  return quickInsights(data, detectSchema(data), name);
}

test("sales summaries use populated amounts and match only rows with a date and amount", () => {
  const data = "order_id,order_date,revenue,channel\nO10,2024-01-02,10,web\nO11,2024-01-03,30,web\nO12,2024-02-01,50,shop\nO13,2024-02-02,,web\nO14,,1000,shop";
  const x = report(data);
  assert.equal(x.selected,"revenue");
  assert.doesNotMatch(JSON.stringify(x),/O10|order_id|turnover of|total revenue/);
  assert.match(x.statements[0],/median of 40 across 4 populated rows/);
  assert.match(x.statements[1],/20 in 2024-01 \(2 rows\) and 50 in 2024-02 \(1 row\)/);
  assert.match(x.statements.join(" "),/“web”.*3 of 5/);
  assert.match(x.statements.join(" "),/1 of 5 rows have no value/);
});

test("travel insights work without a labeled outcome and tie handling avoids inventing a winner", () => {
  const csv = "destination,nights,departure_date\nRome,3,2024-06-05\nRome,4,2024-06-13\nLima,7,2024-07-01\nOslo,2,2024-07-03";
  const x = report(csv, "destination");
  assert.equal(x.selected,"destination");assert.match(x.statements[0],/“Rome”.*2 of 4/);
  const dates = report(csv, "departure_date");
  assert.match(dates.statements[0],/2024-06-05 to 2024-07-03/);
  const tied = report("destination\nRome\nRome\nOslo\nOslo");
  assert.match(tied.statements[0],/2 distinct values across 4 populated rows/);
  assert.doesNotMatch(tied.statements[0],/most frequent/);
});

test("mixed currencies, confidential fields and categorical tokens are never presented as a likely insight", () => {
  const mixed = report("revenue,currency\n450,USD\n400,EUR\n25,USD");
  assert.match(mixed.statements[0],/single currency/);assert.doesNotMatch(mixed.statements.join(" "),/median/);
  const protectedFile = report("email,password,customer_id\nme@example.test,sk-private,X11\nher@example.test,sk-private,X12");
  assert.deepEqual(protectedFile.columns,[]);assert.equal(protectedFile.selected,null);
  assert.deepEqual(protectedFile.statements,["2 rows and 3 columns in this table."]);
  const disguised = report("category\nsk-private-secret\nsk-private-secret\npublic");
  assert.doesNotMatch(disguised.statements.join(" "),/sk-private-secret/);
});

test("everyday summaries calculate daily sales from dated rows with matching currency",async()=>{
  const {sheetOverview}=await import("./quick-insights.mjs");
  const data=parseCSV("date,sales,currency\n2025-04-01,12.50,USD\n2025-04-01,8,USD\n2025-04-02,20,USD\n,10000,USD");
  const result=sheetOverview(data,detectSchema(data));
  assert.match(result.question,/highest sales/);
  assert.match(result.answer,/20.5 USD on 2025-04-01/);
  assert.match(result.action,/orders/);
  data.rows[2].currency="EUR";
  assert.match(sheetOverview(data,detectSchema(data)).answer,/more than one currency/);
});

test("upload summaries use travel categories and units even without prediction labels",async()=>{
  const {sheetOverview}=await import("./quick-insights.mjs");
  const t=parseCSV("trip_date,destination,duration_minutes\n2025-01-01,Lima,12\n2025-01-02,Rome,20\n2025-01-03,Rome,18");
  assert.match(sheetOverview(t,detectSchema(t)).answer,/Rome.*2 of 3/);
  const amounts=parseCSV("duration_minutes\n10\n22\n25\n70");
  const result=sheetOverview(amounts,detectSchema(amounts));
  assert.match(result.answer,/middle value.*23.5 minutes.*10 minutes to 70 minutes/);
  const generic=parseCSV("Date,Item,Amount\n2025-01-01,Shoes,50\n2025-01-02,Hats,75\n2025-01-02,Bags,10");
  assert.match(sheetOverview(generic,detectSchema(generic)).answer,/daily total came to 85.*2025-01-02/);
});
