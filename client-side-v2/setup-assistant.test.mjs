import test from 'node:test';
import assert from 'node:assert/strict';
import {buildSetupPayload, formatSetupPrompt, localSetupDraft, parseSetupDraft} from './setup-assistant.mjs';

function detected(target = 'invoice_overdue_next_30d', positiveLabel = 'yes') {
  return {columns:[{name:'invoice_id',type:'categorical',samples:['private-id']},
    {name:'as_of_date',type:'date'}, {name:'usage_last_90d',type:'numeric'},
    {name:target,type:'boolean'}], target, labels:['no','yes'], positiveLabel,
    filename:'secret.csv', rows:[{invoice_id:'private-id'}], vocab:['private-category'],
    context:{definition:'secret home note'}, key:'sensitive-key'};
}
const emptyResponse = {definition:null,unit:null,asOf:null,horizon:null};

test('local proposals ground row unit, observation point, event and window independently', () => {
  const result = localSetupDraft(detected());
  assert.equal(result.source,'local');
  assert.equal(result.fields.unit,'One invoice observation');
  assert.ok(result.fields.asOf.includes('as_of_date'));
  assert.ok(result.fields.definition.includes('“yes” when a payment is recorded as overdue'));
  assert.equal(result.fields.horizon,'The following 30 days');
  assert.ok(Object.values(result.reasons).every(Boolean));
  const opposite = localSetupDraft(detected(undefined,'no'));
  assert.ok(opposite.fields.definition.includes('equals “no”. The alternative label “yes”'));
  assert.ok(!opposite.fields.definition.includes('equals “no” when a payment'));
});

test('loan-default and sales setup use the selected outcome, forward window, and exact event label', () => {
  for (const [target, entity, labels, eventLabel, eventText, days] of [
    ['defaulted_within_90d','loan',['Defaulted','Repaid'],'Defaulted','a default event is recorded',90],
    ['purchased_next_30d','lead',['Bought','Skipped'],'Bought','a purchase is recorded',30],
    ['closedWonWithin2Weeks','opportunity',['lost','won'],'won','a sale is recorded',null],
  ]) {
    const schema = {columns:[{name:entity + '_id',type:'categorical'},{name:'snapshot_date',type:'date'},
      {name:'usage_last_7d',type:'numeric'}, {name:target,type:'categorical'}],target,labels,positiveLabel:eventLabel};
    for (const positiveLabel of labels) {
      const draft = localSetupDraft(schema,{positiveLabel});
      assert.equal(draft.fields.unit,'One ' + entity + ' observation');
      assert.equal(draft.fields.horizon,days ? 'The following ' + days + ' days' : 'The following 2 weeks');
      assert.ok(draft.fields.definition.includes('equals “' + positiveLabel + '”'));
      const expected = positiveLabel === eventLabel ? 'when ' + eventText : 'alternative label “' + eventLabel + '” records this event: ' + eventText;
      assert.ok(draft.fields.definition.includes(expected));
      const payload = buildSetupPayload(schema,{positiveLabel});
      const proposed = parseSetupDraft(JSON.stringify({...emptyResponse,definition:'event',horizon:'target-window'}),payload);
      assert.equal(proposed.fields.definition,draft.fields.definition);
      assert.equal(proposed.fields.horizon,draft.fields.horizon);
    }
  }
  const opaque = detected('purchase_propensity_next_30d');
  assert.equal(localSetupDraft(opaque).fields.horizon,'');
  const wire = buildSetupPayload(opaque);
  assert.throws(() => parseSetupDraft(JSON.stringify({...emptyResponse,definition:'event'}),wire),/unsupported/);
});

test('unavailable timing and ambiguous entities stay open for human selection', () => {
  const generic = {columns:[{name:'customer_id',type:'numeric'},{name:'invoice_id',type:'numeric'},
    {name:'date_of_birth',type:'date'},{name:'visits_previous_90d',type:'numeric'},{name:'label',type:'boolean'}],
    target:'label',labels:['A','B'],positiveLabel:'A'};
  const draft = localSetupDraft(generic);
  assert.equal(draft.fields.unit,'');
  assert.equal(draft.fields.asOf,'');
  assert.equal(draft.fields.horizon,'');
  assert.equal(draft.fields.definition,'The recorded outcome “label” equals “A”.');
  assert.deepEqual(draft.questions.map(q=>q.field),['definition','unit','asOf','horizon']);
  assert.ok(draft.questions.every(q=>q.question.endsWith('?') && q.choices.length>1));
  const context = {unit:'One booking',horizon:'The next six billing cycles'};
  const confirmed = localSetupDraft(generic,{context});
  assert.equal(confirmed.fields.horizon,context.horizon);
  assert.ok(!formatSetupPrompt(buildSetupPayload({...generic,context})).includes('billing cycles'));
  assert.equal(localSetupDraft(detected('invoice_30_days_past_due')).fields.horizon,'');
  assert.equal(localSetupDraft(detected('churn_14d')).fields.horizon,'14 days (confirm its start and end points)');
});

test('prompt projection discloses only allowed schema fields and uses stable ordering', () => {
  const input = detected();
  const payload = buildSetupPayload(input);
  assert.deepEqual(Object.keys(payload),['columns','target','labels','positiveLabel']);
  assert.deepEqual(Object.keys(payload.columns[0]),['name','type']);
  const prompt = formatSetupPrompt(payload);
  assert.doesNotMatch(prompt,/secret\.csv|private-id|private-category|secret home note|sensitive-key/);
  const reordered = {positiveLabel:payload.positiveLabel,labels:payload.labels,target:payload.target,
    columns:payload.columns.map(c=>({type:c.type,name:c.name}))};
  assert.equal(formatSetupPrompt(reordered),prompt);
  assert.throws(()=>formatSetupPrompt({...payload,rows:[]}));
  assert.throws(()=>formatSetupPrompt({...payload,columns:[...payload.columns,{name:'new',type:'numeric',examples:['secret']}] }));
  assert.throws(()=>formatSetupPrompt({...payload,labels:['no','yes'],positiveLabel:'not an offered label'}));
  assert.throws(()=>formatSetupPrompt({...payload,columns: Array.from({length:65},(_,i)=>({name:'c'+i,type:'numeric'}))}),/64/);
  assert.throws(()=>formatSetupPrompt({...payload,labels:['yes','sk-proj-someLONGSecretKey8888']}));
});

test('local drafts remain available for wide schemas and headers that cannot be sent', () => {
  const source = detected();
  source.columns.push(...Array.from({length: 75}, (_, i) => ({name: 'measurement_' + i, type: 'numeric'})),
    {name:'s'.repeat(300), type:'date'}, {name:'private.user@example.test', type:'text'});
  assert.throws(() => buildSetupPayload(source), /64/);
  assert.equal(localSetupDraft(source).fields.unit, 'One invoice observation');
  const long = 'target_' + 's'.repeat(650);
  const unusuallyNamed = detected(long);
  assert.throws(()=>buildSetupPayload(unusuallyNamed));
  const draft = localSetupDraft(unusuallyNamed);
  assert.equal(draft.fields.definition,'');
  assert.ok(draft.questions.some(q => q.field === 'definition'));
});

test('provider-authored event and unit are supported with explicit header evidence and label polarity', () => {
  const payload = buildSetupPayload(detected('invoice_overdue','no'));
  const result = parseSetupDraft(JSON.stringify({
    definition:{text:'The invoice is marked overdue',eventLabel:'yes',evidence:['invoice_overdue','invoice_id']},
    unit:{text:'One invoice per observation',evidence:['invoice_id']},asOf:'date-1',horizon:null,
  }),payload);
  assert.equal(result.source,'provider');
  assert.equal(result.fields.unit,'One invoice per observation');
  assert.equal(result.fields.definition,'“invoice_overdue” equals “no”. The alternative label “yes” records this event: The invoice is marked overdue.');
  assert.equal(result.fields.horizon,'');
  assert.ok(result.reasons.definition.includes('invoice_overdue'));
  assert.deepEqual(result.questions.map(q=>q.field),['horizon']);
});

test('provider responses cannot invent a horizon or reference unavailable schema choices', () => {
  const payload = buildSetupPayload(detected('invoice_overdue','no'));
  function parse(part) { return parseSetupDraft(JSON.stringify({...emptyResponse,...part}),payload); }
  assert.throws(()=>parse({horizon:'Next 90 days'}));
  assert.throws(()=>parse({horizon:'target-window'}));
  assert.throws(()=>parse({asOf:'date-0'}));
  assert.throws(()=>parse({foo:'unexpected'}));
  assert.throws(()=>parse({unit:{text:'One invoice per patient',evidence:['patient']}}));
  assert.throws(()=>parse({definition:{text:'Invoice overdue in 30 days',evidence:['invoice_overdue'],eventLabel:'yes'}}));
  assert.throws(()=>parse({definition:{text:'Invoice overdue',evidence:['invoice_overdue'],eventLabel:'no'}}));
  assert.throws(()=>parse({definition:{text:'The zebras disagree',evidence:['invoice_overdue'],eventLabel:'yes'}}));
  assert.throws(()=>parse({definition:{text:'invoice equals no',evidence:['invoice_overdue'],eventLabel:'yes'}}));
  assert.throws(()=>parseSetupDraft('Not JSON',payload));
  assert.throws(()=>parseSetupDraft('x'.repeat(6001),payload));
  assert.ok(parse({unit:'entity-0'}).fields.unit.includes('invoice'));
});
