import test from "node:test";
import assert from "node:assert/strict";
import { predictionIntelligence } from "./prediction-intelligence.mjs";

function fixture() {
  const rows = [], indices = {train:[], test:[], oot:[], etrc:[]}, cohortScores = {test:[],oot:[],etrc:[]};
  const add = (split, amount, event, chance) => {
    const i = rows.length;
    rows.push({invoice_amount: String(amount), purchased: event ? "INTERNAL-YES" : "INTERNAL-NO",
      customer_name:"Private Person " + i, age: String(i + 25), exact_copy:event ? "1" : "0",
      protected_class: event ? "Redacted-personal-value" : "Other-private-value"});
    indices[split].push(i);
    if (split !== "train") cohortScores[split].push(chance);
  };
  for (let i = 0; i < 8; i++) add("train", 9000000+i, false, 0);
  for (let i = 0; i < 40; i++) {
    const event = i < 10;
    add("test",125987,event,event ? (i < 8 ? .8 : .3) : (i < 16 ? .8 : .1));
  }
  for (let i = 0; i < 40; i++) {
    const event = i < 28;
    add("test",932589,event,event ? (i < 8 ? .82 : .35) : (i < 32 ? .66 : .25));
  }
  for (let i = 0; i < 60; i++) add("oot",i,i % 2 === 0,i % 2 === 0 ? .81 : .11);
  return {model:{algorithm:"forest",threshold:.5,features:["age","customer_name","invoice_amount","protected_class","exact_copy"],
      target:"purchased",positiveLabel:"INTERNAL-YES",negativeLabel:"INTERNAL-NO"},
    cohortSource:{indices,data:{rows}},cohortScores,metrics:{train:{auc:1},test:{auc:0}}};
}

const index = result => Object.fromEntries(result.cards.map(finding=>[finding.id,finding]));

test("finds grounded event and error differences, chances, workload tradeoffs and out-of-time differences", () => {
  const entry = fixture(), result = predictionIntelligence(entry,{dateColumn:"observed_on"}), cards = index(result);
  assert.deepEqual(Object.keys(cards).sort(),["blind-spot","chances","confidence","cutoff","segment","stability"]);
  assert.match(cards.segment.evidence,/invoice amount.*28 of 40.*10 of 40/);
  assert.match(cards["blind-spot"].evidence,/20 of 28.*2 of 10/);
  assert.match(cards.cutoff.evidence,/50% flags 26 of 80/);
  assert.match(cards.stability.evidence,/16 of 38.*30 of 30.*later period/);
  assert.match(cards.chances.evidence,/under 25% range.*10%.*0 of 24/);
  assert.deepEqual(cards.chances.table.headers.length,5);
  assert.equal(cards.chances.table.rows[0][0],"Under 25%");
  assert.match(cards.chances.table.rows[0][3],/^0 of 24 \(0%\)$/);
  assert.ok(cards.chances.table.rows.every(row=>row.length===5));
  assert.match(cards.confidence.evidence,/80 rows kept aside, 38 had the event and 42 did not/);
  assert.equal(result.monitoring[0].id,"blind-spot");
  assert.equal(new Set(result.monitoring.map(item=>item.id)).size,result.monitoring.length);
  for (const row of [...result.cards,...result.monitoring]) {
    assert.deepEqual(Object.keys(row).filter(key=>row.id!=="chances" || !["summary","table"].includes(key)).sort(),["action","evidence","howToCheck","id","title"]);
    assert.ok(row.evidence && row.action && row.howToCheck);
  }
});

test("all cutoff alternatives reproduce the exact counts including tied scores", () => {
  const entry = fixture(), card = index(predictionIntelligence(entry)).cutoff;
  const metrics = at => {
    let flags = 0, catches = 0;
    for (const [i, ix] of entry.cohortSource.indices.test.entries()) {
      if (entry.cohortScores.test[i] < at) continue;
      flags++; catches += Number(entry.cohortSource.data.rows[ix].purchased === entry.model.positiveLabel);
    }
    return {flags,catches,falseAlarms:flags-catches};
  };
  const starting = metrics(.5);
  const lower = card.evidence.match(/At ([\d.]+)%, (\d+) more entries would be flagged, with (\d+) extra real events found and (\d+) extra false alarms/);
  const higher = card.evidence.match(/At ([\d.]+)%, (\d+) fewer entries would be flagged, with (\d+) real events no longer caught and (\d+) false alarms avoided/);
  for (const match of [lower,higher]) {
    assert.ok(match);
    const alternative = metrics(Number(match[1])/100);
    assert.deepEqual(match.slice(2).map(Number),["flags","catches","falseAlarms"].map(key=>Math.abs(alternative[key]-starting[key])));
  }
});

test("small and single-outcome groups do not trigger speculative patterns or cutoff choices", () => {
  for (const mode of ["short", "single", "mismatch", "invalidCutoff"]) {
    const entry = fixture();
    if (mode === "short") {
      entry.cohortSource.indices.test = entry.cohortSource.indices.test.slice(0,8);
      entry.cohortScores.test = entry.cohortScores.test.slice(0,8);
    }
    if (mode === "single") for (const id of entry.cohortSource.indices.test) entry.cohortSource.data.rows[id].purchased="INTERNAL-NO";
    if (mode === "mismatch") entry.cohortScores.test.pop();
    if (mode === "invalidCutoff") entry.model.threshold=null;
    const result=predictionIntelligence(entry);
    assert.deepEqual(result.cards.map(c=>c.id),["confidence"]);
    assert.match(result.cards[0].title,/More checked examples/);
    assert.deepEqual(result.monitoring.map(c=>c.id),["confidence"]);
    assert.match(result.monitoring[0].title,/Record the next set/);
  }
  assert.deepEqual(predictionIntelligence(null),{cards:[],monitoring:[]});
});

test("private rows, raw categories, protected features, disguised answer copies and training information stay out", () => {
  const entry=fixture();
  // Even an operational-sounding field must not be used when it is a binary copy of the selected answer.
  for (const row of entry.cohortSource.data.rows) row.quantity=row.exact_copy;
  entry.model.features.push("quantity","purchased","after_payment","home_postcode");
  for(const id of entry.cohortSource.indices.train) entry.cohortSource.data.rows[id]=new Proxy({}, {
    get(){throw new Error("Read a training row");}, getOwnPropertyDescriptor(){throw new Error("Inspected a training row");}
  });
  const duplicate=entry.cohortSource.indices.test[0];
  entry.cohortSource.indices.test.push(entry.cohortSource.indices.train[0],duplicate);
  entry.cohortScores.test.push(.6,.8);
  const result=predictionIntelligence(entry,{predictionContext:{idColumn:"invoice_amount"}});
  assert.ok(!index(result).segment && !index(result)["blind-spot"]);
  assert.match(index(result).confidence.evidence,/80 rows kept aside/);
  assert.doesNotMatch(JSON.stringify(result),/invoice_amount|quantity|protected_class|exact_copy|personal-value|customer_name|Private Person|INTERNAL-|125987|932589|9000000|after_payment|postcode|\bage\b|algorithm|\bAUC\b|forest/i);
});

test("random sets stay distinct from later periods, with deterministic output across equivalent inputs", () => {
  const entry=fixture();
  const first=predictionIntelligence(entry);
  assert.deepEqual(first,predictionIntelligence(structuredClone(entry)));
  assert.equal(first,predictionIntelligence(entry));
  assert.match(index(first).stability.evidence,/first separate group/);
  const dated=predictionIntelligence(entry,{dateColumn:"when"});
  assert.match(index(dated).stability.evidence,/later period/);
  assert.deepEqual(first.cards.filter(c=>c.id!=="stability"),dated.cards.filter(c=>c.id!=="stability"));
});

test("tiny or duplicate reserve sets cannot create a stability or error finding", () => {
  const entry=fixture();
  entry.cohortSource.indices.oot=[...entry.cohortSource.indices.test];
  entry.cohortScores.oot=[...entry.cohortScores.test];
  assert.ok(!index(predictionIntelligence(entry)).stability);
  const another=fixture();
  another.model.features=["quantity"];
  for(const [i,id] of another.cohortSource.indices.test.entries()) another.cohortSource.data.rows[id].quantity=String(i<4 ? 5 : 11);
  const report=index(predictionIntelligence(another));
  assert.ok(!report.segment && !report["blind-spot"]);
});

test("segment exploration stays bounded for large sheets and labels its sample; whole-check counts cover every row", () => {
  const entry = fixture(), source = entry.cohortSource;
  const originals = source.indices.test.map((index,i)=>[source.data.rows[index],entry.cohortScores.test[i]]);
  for (let i = 0; i < 14000; i++) {
    const [row, score] = originals[i % originals.length];
    source.indices.test.push(source.data.rows.length); source.data.rows.push({...row}); entry.cohortScores.test.push(score);
  }
  const result = index(predictionIntelligence(entry));
  assert.match(result.confidence.evidence,/14080 rows kept aside/);
  assert.match(result.segment.evidence,/fixed sample of 12000 of 14080 checked entries/);
  assert.match(result["blind-spot"].evidence,/fixed sample/);
  assert.deepEqual(predictionIntelligence(structuredClone(entry)),predictionIntelligence(entry));
});
