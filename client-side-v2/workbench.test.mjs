import test from 'node:test';
import assert from 'node:assert/strict';
import {splitData, evaluateScores, driftReport} from './data.mjs';
import {churnSample} from './demo.mjs';
import {trainModel, scoreModel, validateModel} from './model.mjs';
import {formatInsightPrompt, requestInsight} from './insights.mjs';

const features = ['tenure_months', 'visits_30d', 'tickets_30d', 'plan'];
const options = {features, target: 'churned', positiveLabel: 'yes', seed: 23};
const {rows} = churnSample();

test('seeded cohorts are repeatable and disjoint, and date cohorts are chronological', () => {
  const split = seed => splitData(rows, options.target, options.positiveLabel, seed);
  const cohorts = split(23);
  assert.deepEqual(cohorts, split(23));
  assert.notDeepEqual(cohorts.train, split(24).train);
  const members = Object.values(cohorts).flat();
  assert.equal(members.length, rows.length);
  assert.equal(new Set(members).size, rows.length);
  assert.equal(new Set(cohorts.train.map(row => row.churned)).size, 2);
  const chronological = splitData([...rows].reverse(), options.target, options.positiveLabel, 23, 'observed_on');
  assert.deepEqual(Object.values(chronological).flat().map(row => row.observed_on), rows.map(row => row.observed_on));
});

for (const algorithm of ['logistic', 'forest', 'boosting']) {
  test(algorithm + ' exports fitted preprocessing and reproduces held-out probabilities', () => {
    const split = splitData(rows, options.target, options.positiveLabel, options.seed);
    const args = {...options, algorithm, rows: split.train};
    const trained = trainModel(args);
    const portable = validateModel(JSON.parse(JSON.stringify(trained)));
    assert.deepEqual(trained, trainModel(args));
    const scores = scoreModel(trained, split.test);
    assert.deepEqual(scoreModel(portable, split.test), scores);
    assert.ok(scores.every(p => Number.isFinite(p) && p >= 0 && p <= 1));
    const metrics = evaluateScores(split.test, scores, options.target, options.positiveLabel);
    assert.equal(metrics.count, split.test.length);
    assert.ok(metrics.auc > 0.55);
    const novel = {...split.test[0], plan: 'New category in holdout', visits_30d: ''};
    assert.ok(Number.isFinite(scoreModel(portable, [novel])[0]));
    assert.ok(!JSON.stringify(portable.preprocessing).includes(novel.plan));
    assert.throws(() => scoreModel(portable, [{}]), /column/);
    assert.throws(() => validateModel({...portable, parameters: {}}));
    const unchanged = driftReport(split.test, split.test, features, scores, scores);
    assert.equal(unchanged.psi, 0);
    assert.ok(unchanged.csi.every(item => item.value === 0));
  });
}

test('provider requests send exactly the previewed aggregate prompt to the selected destination', async t => {
  const summary = {algorithm: 'forest', trainCount: 100, auc: 0.768, classes: ['private-label'],
    rows: [{private_id: 'private-value'}], featureNames: ['private-feature']};
  const preview = formatInsightPrompt(summary);
  assert.doesNotMatch(preview, /private/);
  assert.throws(() => formatInsightPrompt({...summary, trainCount: 'private-value'}));
  const answer = 'Model summary';
  const cases = [
    ['openai', 'https://api.openai.com/v1/responses',
      {output: [{type: 'message', content: [{type: 'output_text', text: answer}]}]}],
    ['anthropic', 'https://api.anthropic.com/v1/messages', {content: [{type: 'text', text: answer}]}],
    ['gemini', 'https://generativelanguage.googleapis.com/v1beta/models/example:generateContent',
      {candidates: [{content: {parts: [{thought: true, text: 'internal'}, {text: answer}]}}]}],
    ['ollama', 'http://localhost:11434/api/chat', {done: true, message: {content: answer}}],
    ['lmstudio', 'http://localhost:1234/v1/chat/completions', {choices: [{message: {content: answer}}]}],
  ];
  const token = 'SYNTHETIC-TEST-KEY';
  const transport = t.mock.method(globalThis, 'fetch');
  for (const [provider, destination, response] of cases) {
    const local = provider === 'ollama' || provider === 'lmstudio';
    transport.mock.mockImplementation(async (url, init) => {
      assert.equal(url, destination);
      assert.equal(init.credentials, 'omit');
      assert.equal(init.redirect, 'error');
      assert.equal(init.referrerPolicy, 'no-referrer');
      assert.equal(JSON.stringify(init.headers).includes(token), !local);
      assert.ok(!init.body.includes(token));
      const body = JSON.parse(init.body);
      assert.equal(body.input || body.messages?.[0].content || body.contents?.[0].parts[0].text, preview);
      if (provider === 'openai') assert.equal(body.store, false);
      return Response.json(response);
    });
    assert.equal(await requestInsight({provider, model: 'example', key: token, summary,
      endpoint: local ? '' : 'https://unrelated.example'}), answer);
  }
  assert.equal(transport.mock.callCount(), cases.length);
});

test('local requests reject remote endpoints and a cancelled request sends no prompt', async t => {
  const transport = t.mock.method(globalThis, 'fetch', () => { throw new Error('Unexpected network request'); });
  const request = {provider: 'ollama', model: 'local', summary: {algorithm: 'onnx', featureCount: 3}};
  for (const endpoint of ['https://outside.example', 'http://localhost.example', 'http://user@localhost:1234']) {
    await assert.rejects(requestInsight({...request, endpoint}), /loopback/);
  }
  await assert.rejects(requestInsight({...request, signal: AbortSignal.abort()}), /cancelled/);
  assert.equal(transport.mock.callCount(), 0);
});
