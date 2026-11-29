import test from "node:test";
import assert from "node:assert/strict";
import { actionFindings } from "./action-findings.mjs";

function invoiceEntry(overrides = {}) {
  const rows = Array.from({length:30},(_,i)=>({earlier_late_payments:String(i%2 ? 4 : 0), overdue_at_due_date:i%2 ? "yes" : "no"}));
  return {
    model:{target:"overdue_at_due_date", positiveLabel:"yes", negativeLabel:"no",
      features:["earlier_late_payments"],featureImportance:[{feature:"earlier_late_payments",importance:1}]},
    cohortSource:{data:{rows},indices:{train:[0,1,2,3,4,5,6,7,8,9],test:[10,11,12,13,14,15,16,17,18,19]}},
    metrics:{test:{count:10,auc:.88}},...overrides
  };
}
test("invoice clues use actual checking rows, an action, and a measurable follow-up",()=>{
  const report=actionFindings(invoiceEntry()), lead=report.items[0];
  assert.equal(lead.label,"Earlier late payments");
  assert.match(lead.evidence,/5 of 5 entries were overdue/);
  assert.match(lead.evidence,/0 of 5 entries were overdue/);
  assert.match(lead.action,/reminder before the due date/);
  assert.match(lead.check,/share paid on time/);
  assert.match(report.caution,/only 10/);
});
test("reversing the chosen label keeps group counts and the meaning of the event aligned",()=>{
  const e=invoiceEntry(); Object.assign(e.model,{positiveLabel:"no",negativeLabel:"yes"});
  const out=actionFindings(e);
  assert.match(out.items[0].evidence,/marked “no”/);
  assert.doesNotMatch(out.items[0].evidence,/were overdue/);
});
test("hide unsupported comparisons and sensitive categories and flag weak or absent performance",()=>{
  const e=invoiceEntry();
  e.cohortSource.indices.test.pop();e.metrics.test.auc=.49;
  const data=actionFindings(e);
  assert.equal(data.items[0].evidence,"");
  assert.match(data.caution,/little evidence/);
  const m={target:"purchased",features:["age"],positiveLabel:"yes",negativeLabel:"no",featureImportance:[{feature:"age",importance:1}]};
  const sensitive=actionFindings({model:m}).items[0];
  assert.equal(sensitive.evidence,"");assert.match(sensitive.action,/everyone/);
  assert.deepEqual(actionFindings({model:{...m,featureImportance:[]}}).items,[]);
});
