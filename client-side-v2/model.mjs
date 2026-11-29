// Portable client-side binary classifiers. Preprocessing is fitted on the rows supplied to trainModel.
const ALGORITHMS = new Set(['logistic', 'forest', 'boosting']);
const MAX_FEATURES = 128;
const MAX_COLUMNS = 512;
const MAX_CATEGORIES = 16;
const MAX_TRAINING_ROWS = 50000;
const MAX_TRAINING_CELLS = 5000000;
const MAX_TREES = 64;
const MAX_DEPTH = 6;
const MAX_BINS = 16;
const has = (obj, key) => Object.prototype.hasOwnProperty.call(obj, key);
const record = obj => obj !== null && typeof obj === 'object' && !Array.isArray(obj);
const finite = Number.isFinite;
const name = s => typeof s === 'string' && !!s.trim() && s.length <= 1024;
const cmpText = (a, b) => a < b ? -1 : a > b ? 1 : 0;
const clip = (x, lo, hi) => Math.max(lo, Math.min(hi, x));
const sigmoid = x => 1 / (1 + Math.exp(-clip(x, -40, 40)));

function requireThat(condition, message) {
  if (!condition) throw new Error(message);
}

function randomGenerator(seed) {
  let state = seed >>> 0;
  return () => {
    state = (state + 0x6D2B79F5) >>> 0;
    let value = Math.imul(state ^ (state >>> 15), 1 | state);
    value = (value + Math.imul(value ^ (value >>> 7), 61 | value)) ^ value;
    return ((value ^ (value >>> 14)) >>> 0) / 4294967296;
  };
}

function shuffle(values, random) {
  for (let i = values.length - 1; i > 0; i--) {
    const j = Math.floor(random() * (i + 1));
    [values[i], values[j]] = [values[j], values[i]];
  }
  return values;
}

function checkFeatureList(features) {
  requireThat(Array.isArray(features) && features.length > 0 && features.length <= MAX_FEATURES,
    'Select between 1 and ' + MAX_FEATURES + ' predictor columns.');
  requireThat(features.every(name) && new Set(features).size === features.length,
    'Predictor names must be distinct and nonempty.');
}

function cellText(value) {
  if (value == null) return '';
  requireThat(['string', 'number', 'boolean'].includes(typeof value), 'Expected a scalar data value.');
  requireThat(typeof value !== 'number' || finite(value), 'Numeric values must be finite.');
  return String(value).trim();
}

function field(row, column) {
  requireThat(record(row) && has(row, column), 'Missing required column "' + column + '".');
  return cellText(row[column]);
}

export function numericValue(text) {
  return /^[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?$/.test(text) ? Number(text) : NaN;
}

function fitFeature(rows, column) {
  const numbers = [];
  let magnitude = 0;
  let numeric = true;
  for (const row of rows) {
    const text = field(row, column);
    if (!text) continue;
    const value = numericValue(text);
    if (!finite(value)) {
      numeric = false;
      break;
    }
    magnitude = Math.max(magnitude, Math.abs(value));
    numbers.push(value);
  }
  if (numeric) {
    // Normalize by magnitude first so that sums and squares stay finite for large input values.
    magnitude ||= 1;
    let mean = 0;
    for (const value of numbers) mean += value / magnitude;
    mean /= Math.max(1, numbers.length);
    let variance = 0;
    for (const value of numbers) variance += (value / magnitude - mean) ** 2;
    const deviation = Math.sqrt(variance / Math.max(1, numbers.length)) || 1;
    return {kind: 'numeric', magnitude, mean, deviation};
  }

  const counts = new Map();
  for (const row of rows) {
    const text = field(row, column);
    // Very long strings share the "other" column and never enter the artifact vocabulary.
    if (text && text.length <= 1024) counts.set(text, (counts.get(text) || 0) + 1);
  }
  const categories = [...counts.keys()].sort((a, b) => counts.get(b) - counts.get(a) || cmpText(a, b))
    .slice(0, MAX_CATEGORIES);
  return {kind: 'categorical', categories};
}

function encodingWidth(spec) {
  return spec.kind === 'numeric' ? 2 : spec.categories.length + 2;
}

function makeEncoder(features, specs) {
  let width = 0;
  const layouts = specs.map((spec, i) => {
    const offset = width;
    width += encodingWidth(spec);
    const categories = spec.kind === 'categorical' ? new Map(spec.categories.map((v, j) => [v, j])) : null;
    return {column: features[i], spec, offset, categories};
  });
  requireThat(width <= MAX_COLUMNS, 'The selected features expand beyond ' + MAX_COLUMNS + ' encoded columns. Select fewer predictors.');
  return {
    width,
    write(row, vector) {
      vector.fill(0);
      for (const {column, spec, offset, categories} of layouts) {
        const text = field(row, column);
        if (spec.kind === 'numeric') {
          if (!text) {
            vector[offset + 1] = 1;
          } else {
            const value = numericValue(text);
            requireThat(finite(value), 'Column "' + column + '" expects a number or an empty value.');
            vector[offset] = clip((value / spec.magnitude - spec.mean) / spec.deviation, -12, 12);
          }
        } else {
          const known = categories.get(text);
          const index = text ? (known ?? categories.size + 1) : categories.size;
          vector[offset + index] = 1;
        }
      }
    }
  };
}

function dot(weights, row, intercept) {
  let value = intercept;
  for (let j = 0; j < weights.length; j++) value += weights[j] * row[j];
  return value;
}

// Adam minimizes L2-regularized binary cross-entropy with deterministic mini-batches.
function fitLogistic(matrix, labels, prevalence, random) {
  const n = labels.length;
  const width = matrix[0].length;
  const coefficients = new Float64Array(width + 1);
  coefficients[width] = Math.log(prevalence / (1 - prevalence));
  const first = new Float64Array(width + 1);
  const second = new Float64Array(width + 1);
  const gradient = new Float64Array(width + 1);
  const weights = coefficients.subarray(0, width);
  const order = Array.from(labels.keys());
  const batchSize = Math.min(64, Math.max(4, Math.ceil(n / 8)));
  const epochs = clip(Math.floor(16000000 / (n * width)), 3, 64);
  let step = 0;
  for (let epoch = 0; epoch < epochs; epoch++) {
    shuffle(order, random);
    for (let begin = 0; begin < n; begin += batchSize) {
      gradient.fill(0);
      const end = Math.min(begin + batchSize, n);
      for (let k = begin; k < end; k++) {
        const i = order[k];
        const error = sigmoid(dot(weights, matrix[i], coefficients[width])) - labels[i];
        gradient[width] += error;
        for (let j = 0; j < width; j++) gradient[j] += error * matrix[i][j];
      }
      step++;
      const correction = 0.035 * Math.sqrt(1 - 0.999 ** step) / (1 - 0.9 ** step);
      for (let j = 0; j <= width; j++) {
        const g = gradient[j] / (end - begin) + (j < width ? 0.002 * coefficients[j] : 0);
        first[j] = 0.9 * first[j] + 0.1 * g;
        second[j] = 0.999 * second[j] + 0.001 * g * g;
        coefficients[j] -= correction * first[j] / (Math.sqrt(second[j]) + 1e-8);
      }
    }
  }
  return {parameters: {weights: Array.from(weights), intercept: coefficients[width]}, importance: weights.map(Math.abs)};
}

// Quantile cuts limit split search cost. Binary and low-cardinality columns preserve all distinct cuts.
function prepareBins(matrix) {
  const width = matrix[0].length;
  const n = matrix.length;
  const columns = [];
  for (let j = 0; j < width; j++) {
    let min = Infinity;
    let max = -Infinity;
    for (const row of matrix) {
      min = Math.min(min, row[j]);
      max = Math.max(max, row[j]);
    }
    if (min === max) continue;
    const sampleSize = Math.min(n, 1024);
    const sample = Array.from({length: sampleSize}, (_, k) => matrix[Math.floor(k * n / sampleSize)][j]);
    sample.push(min, max);
    sample.sort((a, b) => a - b);
    const unique = [...new Set(sample)];
    let cuts;
    if (unique.length <= MAX_BINS) {
      cuts = unique.slice(0, -1);
    } else {
      const quantiles = [];
      for (let k = 1; k < MAX_BINS; k++) quantiles.push(sample[Math.floor(k * sample.length / MAX_BINS)]);
      cuts = [...new Set(quantiles)].filter(value => value < max);
      if (!cuts.length) cuts.push(min);
    }
    const bins = new Uint8Array(n);
    for (let i = 0; i < n; i++) {
      let b = 0;
      while (b < cuts.length && matrix[i][j] > cuts[b]) b++;
      bins[i] = b;
    }
    columns.push({index: j, bins, cuts});
  }
  return columns;
}

function growTree(indices, depth, context) {
  const {columns, gradient, hessian, random, candidates, importance, boosting} = context;
  let totalG = 0;
  let totalH = 0;
  for (const i of indices) {
    totalG += gradient[i];
    totalH += hessian[i];
  }
  const lambda = boosting ? 0.5 : 0;
  const leafValue = boosting ? clip(totalG / (totalH + lambda), -3, 3) : (totalG + 0.5) / (totalH + 1);
  const leaf = {value: leafValue};
  if (!depth || indices.length < 4 || (!boosting && (totalG === 0 || totalG === indices.length))) return leaf;
  const chosen = columns.length > candidates ? shuffle(columns.slice(), random).slice(0, candidates) : columns;
  const baseGain = totalG * totalG / (totalH + lambda);
  let best = null;
  let bestGain = 1e-12;
  const counts = new Uint32Array(MAX_BINS);
  const g = new Float64Array(MAX_BINS);
  const h = new Float64Array(MAX_BINS);
  for (const col of chosen) {
    counts.fill(0);
    g.fill(0);
    h.fill(0);
    for (const i of indices) {
      const b = col.bins[i];
      counts[b]++;
      g[b] += gradient[i];
      h[b] += hessian[i];
    }
    let leftN = 0;
    let leftG = 0;
    let leftH = 0;
    for (let b = 0; b < col.cuts.length; b++) {
      leftN += counts[b];
      leftG += g[b];
      leftH += h[b];
      if (leftN < 2 || indices.length - leftN < 2) continue;
      const rightG = totalG - leftG;
      const gain = leftG * leftG / (leftH + lambda) + rightG * rightG / (totalH - leftH + lambda) - baseGain;
      if (gain > bestGain) {
        bestGain = gain;
        best = {col, b};
      }
    }
  }
  if (!best) return leaf;
  const left = [];
  const right = [];
  for (const i of indices) (best.col.bins[i] <= best.b ? left : right).push(i);
  importance[best.col.index] += bestGain;
  return {column: best.col.index, cut: best.col.cuts[best.b],
    left: growTree(left, depth - 1, context), right: growTree(right, depth - 1, context)};
}

function treeValue(node, row) {
  while (!has(node, 'value')) node = row[node.column] <= node.cut ? node.left : node.right;
  return node.value;
}

function fitTrees(matrix, labels, prevalence, random, boosting) {
  const n = matrix.length;
  const columns = prepareBins(matrix);
  const importance = new Float64Array(matrix[0].length);
  const trees = [];
  const intercept = Math.log(prevalence / (1 - prevalence));
  const learningRate = 0.18;
  const logits = boosting ? new Float64Array(n).fill(intercept) : null;
  const gradient = boosting ? new Float64Array(n) : labels;
  const hessian = new Float64Array(n).fill(1);
  const candidates = boosting ? 24 : Math.max(1, Math.ceil(Math.sqrt(columns.length)));
  const context = {columns, importance, random, gradient, hessian, boosting, candidates};
  const all = Array.from(labels.keys());
  for (let t = 0; t < (boosting ? 34 : 31); t++) {
    if (boosting) {
      for (let i = 0; i < n; i++) {
        const p = sigmoid(logits[i]);
        gradient[i] = labels[i] - p;
        hessian[i] = p * (1 - p);
      }
    }
    // Forest trees bootstrap with replacement. Large boosting runs use stochastic gradient samples.
    const subset = boosting && n <= 1536 ? all :
      Array.from({length: Math.min(n, 1536)}, () => Math.floor(random() * n));
    const tree = growTree(subset, boosting ? 2 : MAX_DEPTH, context);
    trees.push(tree);
    if (boosting) for (let i = 0; i < n; i++) logits[i] += learningRate * treeValue(tree, matrix[i]);
  }
  return {parameters: boosting ? {trees, intercept, learningRate} : {trees}, importance};
}

function groupedImportance(features, specs, importance) {
  let i = 0;
  let total = 0;
  const result = features.map((feature, j) => {
    let sum = 0;
    for (let k = 0; k < encodingWidth(specs[j]); k++) sum += importance[i++];
    total += sum;
    return {feature, importance: sum};
  });
  if (total > 0) for (const item of result) item.importance /= total;
  return result.sort((a, b) => b.importance - a.importance || cmpText(a.feature, b.feature));
}

export function trainModel({algorithm, rows, features, target, positiveLabel, seed = 42, options = {}}) {
  requireThat(ALGORITHMS.has(algorithm), 'Choose logistic, forest or boosting.');
  checkFeatureList(features);
  requireThat(name(target) && !features.includes(target), 'Select a target distinct from all predictors.');
  requireThat(Array.isArray(rows) && rows.length >= 2 && rows.length <= MAX_TRAINING_ROWS,
    'Training supports between 2 and ' + MAX_TRAINING_ROWS + ' rows.');
  requireThat(Number.isInteger(seed) && seed >= 0 && seed <= 0xffffffff, 'Seed must be an unsigned 32-bit integer.');
  positiveLabel = cellText(positiveLabel);
  const labels = rows.map(row => field(row, target));
  const classes = [...new Set(labels)];
  requireThat(classes.length === 2 && classes.every(name) && classes.includes(positiveLabel),
    'Training requires two nonempty target classes including the selected positive class.');
  const negativeLabel = classes.find(label => label !== positiveLabel);
  const y = Uint8Array.from(labels, label => Number(label === positiveLabel));
  const prevalence = y.reduce((a, b) => a + b, 0) / y.length;
  const threshold = options.threshold ?? 0.5;
  requireThat(finite(threshold) && threshold >= 0 && threshold <= 1, 'Threshold must be between 0 and 1.');
  const preprocessing = features.map(column => fitFeature(rows, column));
  const encoder = makeEncoder(features, preprocessing);
  requireThat(rows.length * encoder.width <= MAX_TRAINING_CELLS,
    'Training exceeds ' + MAX_TRAINING_CELLS.toLocaleString('en-US') + ' encoded cells. Select fewer features or rows.');
  const matrix = rows.map(row => {
    const vector = new Float64Array(encoder.width);
    encoder.write(row, vector);
    return vector;
  });
  const random = randomGenerator(seed);
  const fit = algorithm === 'logistic' ? fitLogistic(matrix, y, prevalence, random) :
    fitTrees(matrix, y, prevalence, random, algorithm === 'boosting');
  return {
    schemaVersion: 1, algorithm, target, features: features.slice(), positiveLabel, negativeLabel, threshold,
    seed, preprocessing, parameters: fit.parameters, featureImportance: groupedImportance(features, preprocessing, fit.importance)
  };
}

function checkTree(node, width, depth, boosting) {
  requireThat(record(node) && depth <= MAX_DEPTH, 'Invalid model tree structure or depth.');
  if (has(node, 'value')) {
    const value = node.value;
    requireThat(finite(value) && (boosting ? Math.abs(value) <= 3 : value >= 0 && value <= 1), 'Invalid tree leaf value.');
    return;
  }
  requireThat(depth < MAX_DEPTH && Number.isInteger(node.column) && node.column >= 0 && node.column < width &&
    finite(node.cut), 'Invalid tree split.');
  checkTree(node.left, width, depth + 1, boosting);
  checkTree(node.right, width, depth + 1, boosting);
}

export function validateModel(model) {
  requireThat(record(model) && model.schemaVersion === 1 && ALGORITHMS.has(model.algorithm),
    'Select a supported browser model JSON with schemaVersion 1.');
  checkFeatureList(model.features);
  requireThat(name(model.target) && !model.features.includes(model.target), 'Invalid model target.');
  requireThat(name(model.positiveLabel) && name(model.negativeLabel) && model.positiveLabel !== model.negativeLabel,
    'Invalid model class labels.');
  requireThat(finite(model.threshold) && model.threshold >= 0 && model.threshold <= 1, 'Invalid model threshold.');
  requireThat(Number.isInteger(model.seed) && model.seed >= 0 && model.seed <= 0xffffffff, 'Invalid model seed.');
  requireThat(Array.isArray(model.preprocessing) && model.preprocessing.length === model.features.length,
    'Preprocessing must match the feature list.');
  for (const spec of model.preprocessing) {
    requireThat(record(spec), 'Invalid feature preprocessing.');
    if (spec.kind === 'numeric') {
      requireThat(finite(spec.magnitude) && spec.magnitude > 0 && finite(spec.mean) && Math.abs(spec.mean) <= 1.000001 &&
        finite(spec.deviation) && spec.deviation > 0, 'Invalid numeric preprocessing.');
    } else {
      requireThat(spec.kind === 'categorical' && Array.isArray(spec.categories) && spec.categories.length <= MAX_CATEGORIES &&
        spec.categories.every(name) && new Set(spec.categories).size === spec.categories.length, 'Invalid categorical preprocessing.');
    }
  }
  const width = model.preprocessing.reduce((sum, spec) => sum + encodingWidth(spec), 0);
  requireThat(width <= MAX_COLUMNS, 'Model exceeds the supported encoded feature count.');
  const p = model.parameters;
  requireThat(record(p), 'Missing model parameters.');
  const coefficient = value => finite(value) && Math.abs(value) <= 1e8;
  if (model.algorithm === 'logistic') {
    requireThat(coefficient(p.intercept) && Array.isArray(p.weights) && p.weights.length === width && p.weights.every(coefficient),
      'Invalid logistic coefficients.');
  } else {
    const boosting = model.algorithm === 'boosting';
    requireThat(Array.isArray(p.trees) && p.trees.length > 0 && p.trees.length <= MAX_TREES, 'Invalid ensemble size.');
    if (boosting) requireThat(coefficient(p.intercept) && finite(p.learningRate) && p.learningRate > 0 &&
      p.learningRate <= 1, 'Invalid boosting parameters.');
    for (const tree of p.trees) checkTree(tree, width, 0, boosting);
  }
  const importance = model.featureImportance;
  requireThat(Array.isArray(importance) && importance.length === model.features.length &&
    importance.every(item => record(item) && model.features.includes(item.feature) && finite(item.importance) &&
      item.importance >= 0 && item.importance <= 1) && new Set(importance.map(item => item.feature)).size === importance.length,
    'Invalid feature importance.');
  return model;
}

export function scoreModel(model, rows) {
  validateModel(model);
  requireThat(Array.isArray(rows), 'Select tabular data to score.');
  const encoder = makeEncoder(model.features, model.preprocessing);
  const vector = new Float64Array(encoder.width);
  const p = model.parameters;
  return rows.map(row => {
    encoder.write(row, vector);
    if (model.algorithm === 'logistic') return sigmoid(dot(p.weights, vector, p.intercept));
    let sum = 0;
    for (const tree of p.trees) sum += treeValue(tree, vector);
    return model.algorithm === 'forest' ? sum / p.trees.length : sigmoid(p.intercept + p.learningRate * sum);
  });
}
