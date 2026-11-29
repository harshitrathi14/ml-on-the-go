import test from 'node:test';
import assert from 'node:assert/strict';
import {mountReportSiteTools} from './report-site-tools.mjs';
import {formatDriverPrompt} from './drivers.mjs';
import {formatInsightPrompt} from './insights.mjs';

const nextTick = () => new Promise(resolve => setImmediate(resolve));
const summary = {algorithm:'forest', auc:0.81, featureCount:5, trainCount:150, testCount:50};
const drivers = [{name:'monthly_income',importance:0.65},{name:'tenure',importance:0.35}];
const outcome = {target:'loan_default',positiveLabel:'delinquent'};
const comparison = {
  criterion:'recall', status:'winner', leader:'forest', leaders:['forest'],
  candidates:[
    {algorithm:'forest', score:0.9, testRows:50, positives:10, negatives:40, threshold:0.5, holdout1:0.8, holdout2:0.7, file:'PRIVATE-CANDIDATE-FILE'},
    {algorithm:'logistic', score:0.6, testRows:50, positives:10, negatives:40, threshold:0.5, holdout1:0.7, holdout2:null},
  ], unrelated:'PRIVATE-COMPARISON-DATA',
};
const recommendation = {criterion:'recall', evidence:comparison, explanation:'PRIVATE-UNAPPROVED-FREE-TEXT'};
function fixture({supported = true, refuse = false} = {}) {
  const registry = new Map(), elements = new Map(), win = new EventTarget();
  const getElementById = id => {
    if (!elements.has(id)) elements.set(id, Object.assign(new EventTarget(), {textContent:'', checked:false, hidden:false,disabled:false}));
    return elements.get(id);
  };
  win.document = {getElementById,modelContext: supported ? {registerTool(tool, {signal}) {
    registry.set(tool.name,tool);
    signal.addEventListener('abort', () => registry.delete(tool.name),{once:true});
  }} : null};
  const state = {snapshot:null,explanations:[]};
  const controller = mountReportSiteTools({getSnapshot:()=>state.snapshot,presentExplanation:text=>{
    if (refuse) return false;
    state.explanations.push(text);
    controller.refresh();
    return true;
  }},win);
  function consent(value) {
    const checkbox = getElementById('report-site-consent');
    checkbox.checked = value;
    checkbox.dispatchEvent(new Event('change'));
  }
  return {registry,win,el:getElementById,state,controller,consent};
}
const snapshot = () => ({identity:'PRIVATE-LOCAL-IDENTITY', summary:{...summary,target:'PRIVATE-NOT-APPROVED',
  filename:'PRIVATE-FILENAME',rows:['PRIVATE-ROW'],vocab:['PRIVATE-VOCAB'],definition:'PRIVATE-DEFINITION',
  negativeLabel:'PRIVATE-OTHER-LABEL'},drivers,outcome,unselectedPredictors:['PRIVATE-MODEL-INPUT']});

test('report tools require explicit consent and return the exact preview with only the approved names and outcome',async t=>{
  const h=fixture();t.after(h.controller.dispose);await nextTick();
  assert.deepEqual([...h.registry.keys()],['read_report_summary','stage_report_explanation']);
  const read=h.registry.get('read_report_summary').execute, write=h.registry.get('stage_report_explanation').execute;
  assert.throws(()=>read({}),/allow sharing/);
  h.state.snapshot=snapshot();h.controller.refresh();
  assert.throws(()=>read({}),/allow sharing/);assert.equal(h.el('report-site-consent').checked,false);
  const exact=formatDriverPrompt(summary,drivers,outcome);
  assert.equal(h.el('report-site-preview').textContent,exact);
  h.consent(true);
  assert.throws(()=>read({includeRows:true}),/no arguments/);
  const approved=read({});
  assert.deepEqual(Object.keys(approved).sort(),['prompt','revision']);
  assert.equal(approved.prompt,exact);
  assert.ok(approved.prompt.includes('monthly_income') && approved.prompt.includes('delinquent') && approved.prompt.includes('loan_default'));
  assert.doesNotMatch(JSON.stringify(approved),/PRIVATE/);
  assert.doesNotMatch(formatInsightPrompt(h.state.snapshot.summary),/monthly_income|loan_default|delinquent|PRIVATE/);
  assert.throws(()=>write({...approved,text:'explain',charge:true}));
  assert.throws(()=>write({revision:approved.revision,text:'<script>alert(1)</script>'}));
  assert.throws(()=>write({revision:approved.revision,text:'a'.repeat(4001)}));
  assert.deepEqual(write({revision:approved.revision,text:' Income ranked highest. '}),{added:true});
  assert.deepEqual(h.state.explanations,['Income ranked highest.']);
  assert.throws(()=>write({revision:approved.revision,text:'Duplicate'}),/Read/);
});

test('changed model, metrics, predictors, label or opt-in invalidates previous authorization and captured revisions',async t=>{
  const h=fixture();t.after(h.controller.dispose);await nextTick();
  const read=h.registry.get('read_report_summary').execute, write=h.registry.get('stage_report_explanation').execute;
  h.state.snapshot=snapshot();h.controller.refresh();h.consent(true);
  for (const delta of [
    {identity:'NEW-IDENTITY'},
    {summary:{...summary,auc:0.75}},
    {drivers:[{name:'tenure',importance:1}]},
    {outcome:{target:'loan_default',positiveLabel:'repaid'}},
    {recommendation},
    {recommendation:{evidence:{...comparison,criterion:'precision'}}},
    {recommendation:{evidence:{...comparison,criterion:'precision',candidates:[comparison.candidates[0]]}}},
  ]) {
    const {revision}=read({});
    h.state.snapshot={...h.state.snapshot,...delta};
    assert.throws(()=>write({revision,text:'Out of date'}),/allow sharing/);
    assert.equal(h.el('report-site-consent').checked,false);
    h.consent(true);
    assert.throws(()=>write({revision,text:'Still out of date'}),/Read/);
  }
  const before=read({});
  const after=read({});
  assert.notEqual(before.revision,after.revision);
  assert.throws(()=>write({revision:before.revision,text:'Old concurrent request'}),/Read/);
  h.consent(false);
  assert.throws(()=>write({revision:after.revision,text:'Consent revoked'}),/allow sharing/);
  assert.deepEqual(h.state.explanations,[]);
  h.state.snapshot={...h.state.snapshot,identity:'UNSEEN-REPORT'};
  h.consent(true); // The checkbox that was displayed belonged to the previous report.
  assert.throws(()=>read({}),/allow sharing/);
});

test('the additional comparison in a ChatGPT preview contains only approved numeric evidence and built-in choices',async t=>{
  const h=fixture();t.after(h.controller.dispose);await nextTick();
  const snapshotWithComparison={...snapshot(),recommendation};
  h.state.snapshot=snapshotWithComparison;h.controller.refresh();
  const preview=h.el('report-site-preview').textContent;
  assert.equal(preview,formatDriverPrompt(summary,drivers,outcome,recommendation));
  assert.match(preview,/"modelComparison"/);assert.match(preview,/"criterion": "recall"/);
  assert.match(preview,/"leader": "forest"/);assert.match(preview,/"score": 0.9,/);
  assert.match(preview,/"algorithm": "logistic"/);assert.match(preview,/"holdout2": null/);
  assert.doesNotMatch(preview,/PRIVATE/);
  const read=h.registry.get('read_report_summary').execute;
  assert.throws(()=>read({}),/allow sharing/);h.consent(true);
  assert.equal(read({}).prompt,preview);
  assert.doesNotMatch(formatInsightPrompt(snapshotWithComparison.summary),/modelComparison|holdout1|PRIVATE/);
});

test('cohort validation in the approved preview excludes dates, rows, per-variable CSI and free text',async t=>{
  const h=fixture();t.after(h.controller.dispose);await nextTick();
  const validation={chronological:true,threshold:.5,metrics:{
    train:{count:100,auc:.9,brier:.1,logLoss:.45,psi:0,maxCsi:0},
    test:{count:25,auc:.8,brier:.2,logLoss:.56,psi:.22,maxCsi:.18,confusion:{tp:5,fp:2,fn:2,tn:16,raw:'PRIVATE-ROWS'},
      csi:[{feature:'PRIVATE-FEATURE',value:123}], date:'PRIVATE-DATE',extra:'PRIVATE-NOTE'},
    oot:{count:12,auc:null},'PRIVATE-COHORT':{auc:.5},
  },rawDates:['PRIVATE-DATE']};
  h.state.snapshot={...snapshot(),validation};h.controller.refresh();h.consent(true);
  const read=h.registry.get('read_report_summary').execute;
  const shared=read({});
  assert.equal(shared.prompt,h.el('report-site-preview').textContent);
  assert.match(shared.prompt,/"splitOrder": "time-ordered"/);assert.match(shared.prompt,/"brier": 0.2/);
  assert.match(shared.prompt,/"tp": 5/);assert.match(shared.prompt,/"maxCsi": 0.18/);
  assert.doesNotMatch(shared.prompt,/PRIVATE/);
  h.state.snapshot.validation={...validation,chronological:false};
  assert.throws(()=>read({}),/allow sharing/);
  assert.equal(h.el('report-site-consent').checked,false);
});

test('unsupported hosts, refused writes and restored pages never report an unapproved action',async t=>{
  const unavailable=fixture({supported:false});t.after(unavailable.controller.dispose);
  unavailable.state.snapshot=snapshot();unavailable.controller.refresh();
  assert.equal(unavailable.el('report-site-controls').hidden,true);
  assert.equal(unavailable.registry.size,0);
  const h=fixture({refuse:true});t.after(h.controller.dispose);await nextTick();
  h.state.snapshot=snapshot();h.controller.refresh();h.consent(true);
  const read=h.registry.get('read_report_summary').execute;
  const {revision}=read({});
  assert.throws(()=>h.registry.get('stage_report_explanation').execute({revision,text:'Review this.'}),/could not accept/);
  h.win.dispatchEvent(new Event('pagehide'));
  assert.throws(()=>read({}),/unavailable/);
  assert.equal(h.el('report-site-consent').checked,false);
  h.win.dispatchEvent(Object.assign(new Event('pageshow'),{persisted:true}));await nextTick();
  assert.equal(h.registry.size,2);
  assert.throws(()=>h.registry.get('read_report_summary').execute({}),/allow sharing/);
});
