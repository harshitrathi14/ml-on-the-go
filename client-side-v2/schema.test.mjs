import test from 'node:test';
import assert from 'node:assert/strict';
import {parseCSV, profileData, splitData} from './data.mjs';
import {trainModel} from './model.mjs';
import {detectSchema, trainingTemplateCSV, scoringTemplateCSV} from './schema.mjs';

test('the training template imports, suggests roles, and trains after a time split', () => {
  const data = parseCSV(trainingTemplateCSV());
  const schema = detectSchema(data, {profile: profileData(data.rows, data.columns)});
  assert.equal(schema.rowCount, 30);
  assert.equal(schema.target, 'churned');
  assert.deepEqual(schema.labels, ['no', 'yes']);
  assert.equal(schema.positiveLabel, 'yes');
  assert.equal(schema.dateColumn, 'snapshot_date');
  assert.deepEqual(schema.features, ['tenure_months', 'visits_30d', 'plan']);
  assert.ok(schema.columns.every(col => col.reason.length > 0));
  assert.equal(schema.columns.find(col => col.name === 'visits_30d').missing, 2);
  const {train} = splitData(data.rows, schema.target, schema.positiveLabel, 42, schema.dateColumn);
  const model = trainModel({...schema, rows: train, algorithm: 'logistic'});
  assert.deepEqual(parseCSV(scoringTemplateCSV(model)), {columns: schema.features, rows: []});
});

test('high uniqueness alone keeps numeric measurements, and strong ID formats suggest exclusion', () => {
  const rows = Array.from({length: 30}, (_, i) => ({
    quantity: String(1 + i), temperature: String(22.27 + i / 100), batch: 'INV-' + String(100 + i),
    customerID: String(i % 5), notes: 'Sample customer note with multiple words ' + i,
    empty: ' ', same: 'constant', opposite: i % 2 ? 'X' : 'Y',
    similar: i % 2 || i === 0 ? 'X' : 'Y', outcome: i % 2 ? 'yes' : 'no',
  }));
  const schema = detectSchema({columns: Object.keys(rows[0]), rows});
  const roles = Object.fromEntries(schema.columns.map(c => [c.name, c.role]));
  assert.deepEqual(roles, {quantity:'predictor', temperature:'predictor', batch:'identifier',
    customerID:'identifier', notes:'text', empty:'empty', same:'constant', opposite:'leakage', similar:'predictor', outcome:'target'});
  assert.equal(schema.columns.find(c => c.name === 'outcome').type, 'boolean');
  const swapped = detectSchema({columns: Object.keys(rows[0]), rows}, {target: 'opposite'});
  assert.equal(swapped.columns.find(c => c.name === 'outcome').role, 'leakage');
  assert.ok(!swapped.features.includes('opposite'));
});

test('numeric and date suggestions use the same parsers as browser training and time splitting', () => {
  const rows = [
    {outcome:'yes', snapshot_date:'2025-01-01', raw_time:'01/02/25', birth_date:'1990-01-01', amount:'1e2', code:'0x10'},
    {outcome:'no', snapshot_date:'2025-01-02', raw_time:'01/03/25', birth_date:'1991-01-01', amount:'-1.2', code:'0x11'},
    {outcome:'yes', snapshot_date:'2025-01-03', raw_time:'01/04/25', birth_date:'1992-01-01', amount:'.5', code:'0x12'},
  ];
  const dataset = {columns:Object.keys(rows[0]), rows};
  const result = detectSchema(dataset);
  assert.equal(result.dateColumn,'snapshot_date');
  assert.equal(result.columns.find(c=>c.name==='amount').type,'numeric');
  assert.equal(result.columns.find(c=>c.name==='code').type,'categorical');
  assert.equal(result.columns.find(c=>c.name==='raw_time').role,'time');
  const damaged = rows.map((row,i)=>({...row,snapshot_date:i===0?'':row.snapshot_date}));
  assert.equal(detectSchema({...dataset,rows:damaged}).dateColumn,'');
  const futureClass = rows.map((row,i)=>({...row,outcome:i===2?'no':'yes'}));
  assert.equal(detectSchema({...dataset,rows:futureClass}).dateColumn,'');
});

test('empty, incomplete and continuous targets are never silently proposed as binary', () => {
  const data = parseCSV('id,a,label\n1,3,yes\n2,5,no\n3,8,');
  const result = detectSchema(data);
  assert.equal(result.target,'');
  assert.deepEqual(result.targetCandidates,[]);
  const explicit = detectSchema(data,{target:'label'});
  assert.equal(explicit.target,'label');
  assert.deepEqual(explicit.labels,[]);
  assert.ok(!explicit.features.includes('label'));
});

test('uploaded binary events outrank unrelated flags and keep pre-event history available as inputs', () => {
  for (const [target, history, estimate, post, event, other] of [
    ['defaulted_within_90d', 'previous_default', 'default_probability', 'post_default_recovery_amount', 'Defaulted', 'Paid'],
    ['purchased_next_30d', 'purchased_last_30d', 'purchase_propensity_score', 'days_after_purchase', 'Bought', 'Skipped'],
  ]) {
    const rows = Array.from({length:16}, (_, i) => ({
      [target]:i % 3 === 0 ? event : other, [history]:String(i % 2),
      credit_score:String(600 + i), estimated_income:String(3000 + i * 11),
      [estimate]:String(i % 2), [post]:String(i + 1), newsletter_opt_in:String(i % 4 === 0),
      application_approved:String(i % 5 < 2),
      mobile_user:String(i % 4 < 2),
    }));
    const schema = detectSchema({columns:Object.keys(rows[0]),rows});
    assert.equal(schema.target,target);
    assert.equal(schema.positiveLabel,event);
    assert.ok(schema.features.includes(history));
    assert.ok(schema.features.includes('credit_score'));
    assert.ok(schema.features.includes('estimated_income'));
    assert.ok(schema.features.includes('newsletter_opt_in'));
    for (const name of [estimate,post]) {
      assert.ok(!schema.targetCandidates.includes(name));
      assert.equal(schema.columns.find(c => c.name === name).role,'leakage');
      assert.ok(!schema.features.includes(name));
    }
    const explicit = detectSchema({columns:Object.keys(rows[0]),rows},{target:'mobile_user'});
    assert.equal(explicit.target,'mobile_user');
  }
});

test('a binary propensity score and a historical event flag alone do not imply an observed future outcome', () => {
  const data = parseCSV('loan_id,purchase_propensity,defaulted_previous_90d,newsletter_opt_in\nL1,0.8,yes,false\nL2,0.2,no,true\nL3,0.8,no,true');
  assert.equal(detectSchema(data).target,'');
});

test('a timestamp for the selected event cannot become its suggested observation date', () => {
  const data = parseCSV('purchase_date,purchased_next_30d,lead_score\n2025-01-01,yes,4\n2025-01-03,no,7\n2025-01-04,no,9');
  const schema = detectSchema(data);
  assert.equal(schema.dateColumn,'');
  assert.equal(schema.columns.find(c => c.name === 'purchase_date').role,'leakage');
});

test('scoring templates preserve exact model order and never include fitted category values or labels', () => {
  const model = {features:['last "month", total','name with\nnewline','__proto__'],target:'private-label',
    preprocessing:[{categories:['private-value']}]};
  const source = scoringTemplateCSV(model);
  assert.deepEqual(parseCSV(source),{columns:model.features,rows:[]});
  assert.doesNotMatch(source,/private/);
  assert.throws(()=>scoringTemplateCSV({features:['=SUM(1)']}),/formula/);
  assert.throws(()=>scoringTemplateCSV({features:[]}),/Select a model/);
});

test('automatic setup distinguishes a named event from an arbitrary two-value column and ambiguous answers', () => {
  const observations = parseCSV('visits,region,channel\n3,east,web\n7,west,shop\n6,west,web\n4,east,shop');
  assert.equal(detectSchema(observations).suggestedTarget, '');
  assert.equal(detectSchema(observations, {target:'region'}).suggestedPositive, '');

  const sales = parseCSV('visits,stocked_out\n3,no\n7,yes\n6,no\n4,no');
  assert.equal(detectSchema(sales).suggestedTarget, 'stocked_out');
  assert.equal(detectSchema(sales).suggestedPositive, 'yes');

  const competing = parseCSV('visits,paid_late,purchased\n3,yes,no\n7,no,yes\n6,no,no\n4,yes,yes');
  assert.equal(detectSchema(competing).suggestedTarget, '');

  const unknown = parseCSV('visits,outcome\n3,east\n7,west\n6,east\n4,east');
  assert.equal(detectSchema(unknown).suggestedTarget, 'outcome');
  assert.equal(detectSchema(unknown).suggestedPositive, '');

  const mixed = parseCSV('visits,outcome\n3,true\n7,yes\n6,true\n4,true');
  assert.equal(detectSchema(mixed).suggestedPositive, '');
});
