// The public functions accept typed data. Each task builds its own allowlisted prompt.
import { formatSetupPrompt, parseSetupDraft } from "./setup-assistant.mjs";
const COUNT_FIELDS = ['trainCount', 'testCount', 'scoredCount', 'featureCount'];
const METRIC_FIELDS = ['threshold', 'auc', 'ks', 'gini', 'accuracy', 'precision', 'recall', 'f1', 'psi', 'maxCsi'];
const ALGORITHMS = new Set(['logistic', 'forest', 'boosting', 'onnx']);
const LOCAL_PROVIDERS = new Set(['ollama', 'lmstudio']);
const TIMEOUT_MS = 120000;

function check(condition, message) {
  if (!condition) throw new Error(message);
}

export function formatInsightPrompt(summary) {
  check(summary && typeof summary === 'object' && !Array.isArray(summary), 'A model summary is required.');
  const aggregate = {};
  if (summary.algorithm != null) {
    check(ALGORITHMS.has(summary.algorithm), 'Invalid summary algorithm.');
    aggregate.algorithm = summary.algorithm;
  }
  for (const field of COUNT_FIELDS) {
    const value = summary[field];
    if (value == null) continue;
    check(Number.isSafeInteger(value) && value >= 0, 'Invalid summary count for ' + field + '.');
    aggregate[field] = value;
  }
  for (const field of METRIC_FIELDS) {
    const value = summary[field];
    if (value == null) continue;
    const min = field === 'gini' ? -1 : 0;
    const max = field === 'psi' || field === 'maxCsi' ? Infinity : 1;
    check(Number.isFinite(value) && value >= min && value <= max, 'Invalid summary metric for ' + field + '.');
    aggregate[field] = Number(value.toFixed(5));
  }
  check(Object.keys(aggregate).length > 0, 'Train or score a model to generate a summary.');
  return [
    'Explain this binary-classification run to the person reviewing the model. Use plain text and at most 150 words.',
    'Use only the supplied aggregate statistics. Explain the available performance or drift metrics and mention a limitation supported by the data.',
    'Omitted fields are unavailable. Do not infer individual outcomes, data provenance, or suitability for deployment.',
    JSON.stringify(aggregate, null, 2),
  ].join('\n\n');
}

function localOrigin(provider, endpoint) {
  let url;
  try {
    url = new URL(endpoint || (provider === 'ollama' ? 'http://localhost:11434' : 'http://localhost:1234'));
  } catch {
    throw new Error('Enter a valid local model server URL.');
  }
  const loopback = ['localhost', '127.0.0.1', '[::1]'].includes(url.hostname);
  check(loopback && ['http:', 'https:'].includes(url.protocol) && !url.username && !url.password &&
    !url.search && !url.hash && ['/', '/v1', '/v1/'].includes(url.pathname),
  'Enter a loopback URL using localhost, 127.0.0.1, or [::1], with an optional port and /v1.');
  return url.origin;
}

function makeRequest(provider, model, key, endpoint, prompt) {
  check(typeof model === 'string' && model.trim() && model.length <= 256 && !/[\u0000-\u001f\u007f]/.test(model),
    'Enter a valid model ID.');
  model = model.trim();
  const headers = {'Content-Type': 'application/json'};
  const messages = [{role: 'user', content: prompt}];
  if (LOCAL_PROVIDERS.has(provider)) {
    const origin = localOrigin(provider, endpoint);
    if (provider === 'ollama') {
      check(!/[:-]cloud$/i.test(model), 'Choose an installed local Ollama model for this connection.');
      return {url: origin + '/api/chat', headers, body: {model, messages, stream: false, options: {num_predict: 1024}}};
    }
    return {url: origin + '/v1/chat/completions', headers, body: {model, messages, stream: false, max_tokens: 1024}};
  }
  check(['openai', 'anthropic', 'gemini'].includes(provider), 'Choose a supported AI provider.');
  check(typeof key === 'string' && key.trim() && !/\s/.test(key.trim()) && key.length <= 4096,
    'Enter a valid key for the selected provider.');
  const apiKey = key.trim();
  if (provider === 'openai') {
    headers.Authorization = 'Bearer ' + apiKey;
    return {url: 'https://api.openai.com/v1/responses', headers,
      body: {model, input: prompt, store: false, max_output_tokens: 2048}};
  }
  if (provider === 'anthropic') {
    headers['x-api-key'] = apiKey;
    headers['anthropic-version'] = '2023-06-01';
    headers['anthropic-dangerous-direct-browser-access'] = 'true';
    return {url: 'https://api.anthropic.com/v1/messages', headers, body: {model, messages, max_tokens: 1024}};
  }
  const id = model.replace(/^models\//, '');
  check(/^[A-Za-z0-9][A-Za-z0-9_.-]*$/.test(id), 'Enter a Gemini model ID, for example a model name from the Google API console.');
  headers['x-goog-api-key'] = apiKey;
  return {url: 'https://generativelanguage.googleapis.com/v1beta/models/' + id + ':generateContent', headers,
    body: {contents: [{role: 'user', parts: [{text: prompt}]}], generationConfig: {maxOutputTokens: 2048}}};
}

function joinText(parts, accept) {
  return Array.isArray(parts) ? parts.filter(p => p && typeof p.text === 'string' && accept(p)).map(p => p.text).join('\n') : '';
}

function responseText(provider, json) {
  check(json && typeof json === 'object' && !json.error, 'The provider returned an invalid response.');
  let output;
  const interrupted = 'The model stopped before completing its response. Try a different model or request a new response.';
  switch (provider) {
    case 'openai': {
      check(!json.status || json.status === 'completed', interrupted);
      const messages = (Array.isArray(json.output) ? json.output : []).filter(item => item?.type === 'message');
      output = messages.map(item => joinText(item.content, part => part.type === 'output_text')).join('\n');
      break;
    }
    case 'anthropic':
      check(!json.stop_reason || ['end_turn', 'stop_sequence'].includes(json.stop_reason), interrupted);
      output = joinText(json.content, part => part.type === 'text');
      break;
    case 'gemini': {
      const candidate = json.candidates?.[0];
      check(!candidate?.finishReason || candidate.finishReason === 'STOP', interrupted);
      output = joinText(candidate?.content?.parts, part => !part.thought);
      break;
    }
    case 'ollama':
      check(json.done !== false && json.done_reason !== 'length', interrupted);
      output = json.message?.content;
      break;
    case 'lmstudio': {
      const choice = json.choices?.[0];
      check(!choice?.finish_reason || choice.finish_reason === 'stop', interrupted);
      output = choice?.message?.content;
      break;
    }
  }
  check(typeof output === 'string' && output.trim(), 'The provider returned no text. Check that the model supports text generation.');
  return output.trim();
}

function httpError(status) {
  const hints = {
    400: 'Check the model ID and its supported request format.',
    401: 'Check the API key and the provider’s browser-access settings.',
    403: 'Check provider permissions and allowed browser origins.',
    404: 'Check that this model is available on the selected service.',
    429: 'The provider has reached a rate or quota limit.',
  };
  return new Error('Provider returned HTTP ' + status + '. ' + (hints[status] || 'Check the provider or local server status.'));
}

export async function requestText({provider, model, key, endpoint, signal}, prompt, task) {
  const {url, headers, body} = makeRequest(provider, model, key, endpoint, prompt);
  check(!signal?.aborted, task + ' request cancelled.');
  const controller = new AbortController();
  const abort = () => controller.abort();
  signal?.addEventListener('abort', abort, {once: true});
  const timeout = setTimeout(abort, TIMEOUT_MS);
  try {
    let response;
    try {
      response = await fetch(url, {
        method: 'POST', mode: 'cors', credentials: 'omit', redirect: 'error', cache: 'no-store',
        referrerPolicy: 'no-referrer', headers, body: JSON.stringify(body), signal: controller.signal,
      });
    } catch {
      throw new Error(LOCAL_PROVIDERS.has(provider)
        ? 'Could not reach the local model. Check the server, allowed browser origin, and local-network permission.'
        : 'Could not reach the provider. Check your connection and whether browser access is allowed.');
    }
    if (!response.ok) throw httpError(response.status);
    let json;
    try {
      json = await response.json();
    } catch {
      throw new Error('The provider returned an unreadable or interrupted response.');
    }
    return responseText(provider, json);
  } catch (error) {
    if (controller.signal.aborted) {
      throw new Error(task + (signal?.aborted ? ' request cancelled.' : ' request timed out after two minutes.'));
    }
    throw error;
  } finally {
    clearTimeout(timeout);
    signal?.removeEventListener('abort', abort);
  }
}

export async function requestInsight(options) {
  return requestText(options, formatInsightPrompt(options.summary), "Explanation");
}

export async function requestSetup(options) {
  const prompt = formatSetupPrompt(options.schema);
  // Column selections can change while a provider is running. Interpret its reply
  // against the schema whose preview was sent.
  const schema = structuredClone(options.schema);
  const text = await requestText(options, prompt, "Setup");
  return parseSetupDraft(text, schema);
}
