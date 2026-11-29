import test from "node:test";
import assert from "node:assert/strict";
import { plainValidation, validationGuidance } from "./validation-guidance.mjs";

const testMetrics = {count: 100, auc: .81, confusion: {tp: 20, fn: 10, fp: 3, tn: 67}, psi: .012, maxCsi: .044, brier: .12, logLoss: .37};
const regular = {train: testMetrics, test: testMetrics, oot: testMetrics, etrc: testMetrics};
const active = {algorithm: "logistic", target:"purchased_next_30d", trainingThreshold:.5, threshold:.65, metrics:regular};
const full = result => [result.assessment, ...result.actions].join(" ");

test("ordinary, domain-specific advice uses actual held-out errors and the evaluation cutoff", () => {
  const result = full(validationGuidance(active));
  assert.match(result, /100 test cases \(30 positives and 70 negatives\)/);
  assert.match(result, /0\.5, the test had 10 missed positives and 3 false alerts/);
  assert.match(result, /lower cutoff/);
  assert.match(result, /number of leads your team can contact/);
  assert.doesNotMatch(result, /0\.65|higher cutoff|0\.25 review threshold|limited evidence|gap of 0\.10/);
  const loan = { ...active, target:"defaulted_within_90d", metrics:{...regular, test:{...testMetrics, confusion:{tp:28,fn:2,fp:27,tn:43}}} };
  const loanText = full(validationGuidance(loan));
  assert.match(loanText, /27 false alerts/);
  assert.match(loanText, /higher cutoff/);
  assert.match(loanText, /known repayment outcomes/);
});

test("overfit, time-ordered decline and distribution shifts have separate observed reasons", () => {
  const result = full(validationGuidance({...active,metrics:{
    ...regular,train:{...testMetrics,auc:.99},oot:{...testMetrics,auc:.67,psi:.36},etrc:{...testMetrics,maxCsi:.29}
  }},{dateColumn:"as_of"}));
  assert.match(result,/Training AUC was 0\.99 and test AUC was 0\.81/);
  assert.match(result,/Holdout 1 \(0\.67\)/);
  assert.match(result,/dates, case mix/);
  assert.match(result,/Holdout 1 \(score PSI 0\.36\).*Holdout 2 \(highest input CSI 0\.29\)/);
});

test("unobserved, single-class and weak results avoid unsupported recommendations", () => {
  assert.deepEqual(validationGuidance(null).actions, []);
  assert.match(validationGuidance({algorithm:"onnx"}).assessment,/no training or holdout/);
  assert.match(validationGuidance({...active,metrics:{test:{count:0}}}).assessment,/no labeled test/);
  const oneClass = {count:6,auc:null,confusion:{tp:0,fn:0,fp:0,tn:6}};
  assert.match(validationGuidance({...active,metrics:{test:oneClass}}).assessment,/only one outcome/);
  const sparse = {...testMetrics,count:5,auc:.45,confusion:{tp:1,fn:1,fp:1,tn:2}};
  const result = full(validationGuidance({...active,metrics:{test:sparse}}));
  assert.match(result,/chance baseline/);
  assert.match(result,/Test, Holdout 1, and Holdout 2 have limited evidence/);
  assert.match(result,/Check the selected positive label/);
  assert.doesNotMatch(result,/null|NaN|undefined/);
});

test("probability losses are compared to the training event rate on the same test cases", () => {
  const result = full(validationGuidance({...active,metrics:{...regular,test:{...testMetrics,brier:.34}}}));
  assert.match(result,/Brier score was 0\.34 versus 0\.21/);
  assert.match(result,/predicted chance with the observed event rate/);
  const other = full(validationGuidance({...active,metrics:{...regular,test:{...testMetrics,brier:.11,logLoss:1.4}}}));
  assert.match(other,/Log loss was 1\.4 versus 0\.611/);
});

test("plain-language evidence uses real errors, defines the pair-ranking score and preserves unsupported measures", () => {
  const model = {...active,positiveLabel:"yes",metrics:{test:{...testMetrics,auc:.82,precision:20/23,recall:2/3,ks:.48,accuracy:.87,gini:.64}}};
  const plain = plainValidation(model);
  assert.match(plain.intro,/100 rows kept aside.*30 had “yes” recorded for “purchased next 30 days”/);
  assert.deepEqual(plain.counts.map(row=>[row.label,row.value]),[["Caught",20],["Missed",10],["False alarms",3]]);
  assert.match(plain.versusGuessing,/^Is it better than guessing\? The check flagged \d+ of these 100 entries/);
  assert.match(plain.versusGuessing,/at random would be expected to find about/);
  assert.doesNotMatch(plain.workedOut+plain.versusGuessing,/\b(model|training|trained|AUC|algorithm|feature)\b/i);
  assert.match(plain.usefulness,/82% of the time, counting ties as half a win/);
  const meanings = Object.fromEntries(plain.translations.map(([label,value,meaning])=>[label,[value,meaning]]));
  assert.deepEqual(meanings.Recall,["66.7%","20 of the 30 actual events were caught."]);
  assert.match(meanings.Precision[1],/20 of the 23 flagged rows/);
  assert.match(meanings.KS[1],/48 percentage points/);
  assert.equal(meanings.F1[0],"—");
  assert.equal(plainValidation(null),null);
  const fresh = plainValidation({target:"late",positiveLabel:"yes",threshold:.6},null,{metrics:{count:4,auc:null,confusion:{fn:0,tp:0,fp:1,tn:3}}});
  assert.match(fresh.intro,/4 new rows with known answers/);
  assert.match(fresh.usefulness,/need examples where the outcome happened/);
  assert.match(fresh.next,/both answers/);
});
