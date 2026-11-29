import test from "node:test";
import assert from "node:assert/strict";
import {testCurve,testCounts} from "./test-roc.mjs";
import {evaluateScores} from "./data.mjs";

function fitted(rows,indices,scores) {
  return {model:{target:"paid_late",positiveLabel:"yes",negativeLabel:"no",threshold:.5},
    cohortSource:{data:{rows:rows.map(label=>({paid_late:label}))},indices:{test:indices}},cohortScores:{test:scores}};
}
test("actual held-out rows, including tied scores, match evaluation AUC and operating counts at every cutoff",()=>{
  const entry=fitted(["yes","no","yes","yes","no","no","no"],[5,2,3,0,1],[.8,.8,0,1,.2]);
  const rows=entry.cohortSource.indices.test.map(i=>entry.cohortSource.data.rows[i]), scores=entry.cohortScores.test;
  const curve=testCurve(entry);
  assert.equal(curve.groups.length,4);assert.equal(curve.positives,3);assert.equal(curve.negatives,2);
  for (const cutoff of [0,.01,.2,.201,.5,.8,.81,1]) {
    const official=evaluateScores(rows,scores,"paid_late","yes",cutoff);
    assert.equal(curve.auc,official.auc);
    assert.deepEqual(testCounts(curve,cutoff),official.confusion);
  }
  assert.equal(entry.model.threshold,.5);
});
test("single classes have usable counts without an invented curve; unusable and duplicate observations are excluded",()=>{
  const single=fitted(["yes","?","yes","no"],[0,1,2,2,7,3],[1,.8,0,.9,1,NaN]);
  const curve=testCurve(single);
  assert.equal(curve.auc,null);assert.equal(curve.skipped,4);assert.deepEqual(testCounts(curve,.5),{tp:1,fn:1,fp:0,tn:0});
  assert.equal(testCurve(null),null);
  assert.equal(testCurve(fitted(["yes"],[0,1],[.4])),null);
});
test("equal scores give exactly chance AUC and enter the predicted group together",()=>{
  const curve=testCurve(fitted(["yes","no","no"],[0,1,2],[.45,.45,.45]));
  assert.equal(curve.auc,.5);
  assert.deepEqual(testCounts(curve,.45),{tp:1,fn:0,fp:2,tn:0});
  assert.deepEqual(testCounts(curve,.4501),{tp:0,fn:1,fp:0,tn:2});
});
