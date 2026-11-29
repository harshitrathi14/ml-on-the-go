"""Portable binary classifiers for the workbench's on-device Python worker.

fit_model accepts training records only. Its JSON-compatible v1 artifact includes
the fitted preprocessing that score_model uses for every subsequent dataset.
"""
from array import array
from bisect import bisect_left
from collections import Counter
from math import ceil, exp, isfinite, log, sqrt
import re


_ALGORITHMS = ("logistic", "forest", "boosting")
_NUMBER = re.compile(r"[+-]?(?:[0-9]+\.?[0-9]*|\.[0-9]+)(?:[eE][+-]?[0-9]+)?")
_MAX_BINS = 16


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _clip(value, low, high):
    return max(low, min(value, high))


def _sigmoid(value):
    return 1.0 / (1.0 + exp(-_clip(value, -40.0, 40.0)))


def _utf16(text):
    return text.encode("utf-16-be", "surrogatepass")


def _name(value):
    return isinstance(value, str) and bool(value.strip()) and len(_utf16(value)) <= 2048


def _text(value):
    if value is None:
        return ""
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, bool):
        return "true" if value else "false"
    _require(isinstance(value, (float, int)) and isfinite(value), "Expected a finite scalar data value.")
    if isinstance(value, float) and value.is_integer() and abs(value) < 1e21:
        return str(int(value))
    return str(value)


def _field(row, column):
    _require(isinstance(row, dict) and column in row, f'Missing required column "{column}".')
    return _text(row[column])


def _numeric(text):
    if _NUMBER.fullmatch(text):
        value = float(text)
        if isfinite(value):
            return value
    return None


def _fit_feature(rows, column):
    values = []
    magnitude = 0.0
    for row in rows:
        text = _field(row, column)
        if not text:
            continue
        value = _numeric(text)
        if value is None:
            counts = Counter()
            for item in rows:
                category = _field(item, column)
                if category and len(_utf16(category)) <= 2048:
                    counts[category] += 1
            categories = sorted(counts, key=lambda c: (-counts[c], _utf16(c)))[:16]
            return {"kind": "categorical", "categories": categories}
        magnitude = max(magnitude, abs(value))
        values.append(value)
    magnitude = magnitude or 1.0
    count = max(1, len(values))
    normalized = [n / magnitude for n in values]
    mean = sum(normalized) / count
    deviation = sqrt(sum((n - mean) ** 2 for n in normalized) / count) or 1.0
    return {"kind": "numeric", "magnitude": magnitude, "mean": mean, "deviation": deviation}


class _Encoder:
    def __init__(self, features, specs):
        self.layout = []
        self.width = 0
        for column, spec in zip(features, specs):
            categories = None
            if spec["kind"] == "categorical":
                categories = {name: index for index, name in enumerate(spec["categories"])}
            width = 2 if categories is None else len(categories) + 2
            self.layout.append((column, spec, categories, self.width, width))
            self.width += width
        _require(self.width <= 512, "Select fewer predictors. The model exceeds 512 encoded columns.")

    def row(self, row):
        vector = array("d", [0.0]) * self.width
        for column, spec, categories, offset, width in self.layout:
            text = _field(row, column)
            if categories is not None:
                index = categories.get(text, width - 1) if text else width - 2
                vector[offset + index] = 1.0
            elif not text:
                vector[offset + 1] = 1.0
            else:
                value = _numeric(text)
                _require(value is not None, f'Column "{column}" expects a number or an empty value.')
                z = (value / spec["magnitude"] - spec["mean"]) / spec["deviation"]
                vector[offset] = _clip(z, -12.0, 12.0)
        return vector


class _Random:
    """Same deterministic, unsigned 32-bit generator as existing workbench models."""
    def __init__(self, seed):
        self.state = seed

    def index(self, size):
        mask = 0xFFFFFFFF
        self.state = (self.state + 0x6D2B79F5) & mask
        value = ((self.state ^ (self.state >> 15)) * (1 | self.state)) & mask
        value ^= (value + ((value ^ (value >> 7)) * (61 | value))) & mask
        return ((value ^ (value >> 14)) * size) >> 32

    def shuffle(self, items):
        for i in range(len(items) - 1, 0, -1):
            j = self.index(i + 1)
            items[i], items[j] = items[j], items[i]
        return items


def _dot(weights, vector, intercept):
    result = intercept
    for index, value in enumerate(vector):
        result += weights[index] * value
    return result


def _fit_logistic(matrix, labels, intercept, random):
    n, width = len(labels), len(matrix[0])
    coefficients = [0.0] * width + [intercept]
    first = [0.0] * (width + 1)
    second = [0.0] * (width + 1)
    order = list(range(n))
    batch_size = min(64, max(4, ceil(n / 8)))
    epochs = _clip(16_000_000 // (n * width), 3, 64)
    step = 0
    for _ in range(epochs):
        random.shuffle(order)
        for start in range(0, n, batch_size):
            batch = order[start:start + batch_size]
            gradient = [0.0] * (width + 1)
            for index in batch:
                vector = matrix[index]
                error = _sigmoid(_dot(coefficients, vector, coefficients[-1])) - labels[index]
                gradient[-1] += error
                for j, value in enumerate(vector):
                    gradient[j] += error * value
            step += 1
            correction = .035 * sqrt(1 - .999 ** step) / (1 - .9 ** step)
            for j, total in enumerate(gradient):
                g = total / len(batch) + (.002 * coefficients[j] if j < width else 0)
                first[j] = .9 * first[j] + .1 * g
                second[j] = .999 * second[j] + .001 * g * g
                coefficients[j] -= correction * first[j] / (sqrt(second[j]) + 1e-8)
    weights = coefficients[:-1]
    return {"weights": weights, "intercept": coefficients[-1]}, list(map(abs, weights))


def _prepare_bins(matrix):
    n = len(matrix)
    columns = []
    sample_size = min(n, 1024)
    for index in range(len(matrix[0])):
        values = [row[index] for row in matrix]
        low, high = min(values), max(values)
        if low == high:
            continue
        sample = sorted([values[k * n // sample_size] for k in range(sample_size)] + [low, high])
        unique = sorted(set(sample))
        if len(unique) <= _MAX_BINS:
            cuts = unique[:-1]
        else:
            cuts = sorted({sample[k * len(sample) // _MAX_BINS] for k in range(1, _MAX_BINS)} - {high}) or [low]
        bins = bytes(bisect_left(cuts, value) for value in values)
        columns.append((index, bins, cuts))
    return columns


def _tree_value(tree, vector):
    while "value" not in tree:
        tree = tree["left"] if vector[tree["column"]] <= tree["cut"] else tree["right"]
    return tree["value"]


def _fit_trees(matrix, labels, intercept, random, boosting):
    n = len(labels)
    columns = _prepare_bins(matrix)
    importance = [0.0] * len(matrix[0])
    learning_rate = .18
    gradient = list(labels)
    hessian = [1.0] * n
    logits = [intercept] * n
    candidates = 24 if boosting else max(1, ceil(sqrt(len(columns))))
    penalty = .5 if boosting else 0
    all_rows = list(range(n))

    def grow(indices, depth):
        total_g = sum(gradient[i] for i in indices)
        total_h = sum(hessian[i] for i in indices)
        leaf = (_clip(total_g / (total_h + penalty), -3, 3) if boosting else
                (total_g + .5) / (total_h + 1))
        if not depth or len(indices) < 4 or (not boosting and total_g in (0, len(indices))):
            return {"value": leaf}
        shortlist = random.shuffle(columns.copy())[:candidates] if len(columns) > candidates else columns
        base_gain = total_g * total_g / (total_h + penalty)
        best_gain, best = 1e-12, None
        for column, bins, cuts in shortlist:
            counts, gs, hs = [0] * _MAX_BINS, [0.0] * _MAX_BINS, [0.0] * _MAX_BINS
            for i in indices:
                b = bins[i]
                counts[b] += 1
                gs[b] += gradient[i]
                hs[b] += hessian[i]
            left_count = 0
            left_g = left_h = 0.0
            for b, cut in enumerate(cuts):
                left_count += counts[b]
                left_g += gs[b]
                left_h += hs[b]
                if left_count < 2 or len(indices) - left_count < 2:
                    continue
                right_g = total_g - left_g
                gain = left_g ** 2 / (left_h + penalty) + right_g ** 2 / (total_h - left_h + penalty) - base_gain
                if gain > best_gain:
                    best_gain, best = gain, (column, bins, cut, b)
        if best is None:
            return {"value": leaf}
        column, bins, cut, split_bin = best
        left, right = [], []
        for i in indices:
            (left if bins[i] <= split_bin else right).append(i)
        importance[column] += best_gain
        return {"column": column, "cut": cut, "left": grow(left, depth - 1), "right": grow(right, depth - 1)}

    trees = []
    for _ in range(34 if boosting else 31):
        if boosting:
            for i, value in enumerate(logits):
                p = _sigmoid(value)
                gradient[i], hessian[i] = labels[i] - p, p * (1 - p)
        indices = all_rows if boosting and n <= 1536 else [random.index(n) for _ in range(min(n, 1536))]
        tree = grow(indices, 2 if boosting else 6)
        trees.append(tree)
        if boosting:
            for i, vector in enumerate(matrix):
                logits[i] += learning_rate * _tree_value(tree, vector)
    parameters = {"trees": trees}
    if boosting:
        parameters.update(intercept=intercept, learningRate=learning_rate)
    return parameters, importance


def _check_features(features):
    _require(isinstance(features, list) and 1 <= len(features) <= 128 and all(map(_name, features)) and
             len(set(features)) == len(features), "Select between 1 and 128 distinct predictor columns.")


def fit_model(rows, features, target, positive_label, algorithm, seed=42, threshold=.5):
    """Fit on training rows, returning a portable workbench schemaVersion 1 model."""
    _require(algorithm in _ALGORITHMS, "Choose logistic, forest or boosting.")
    _check_features(features)
    _require(_name(target) and target not in features, "Select a target distinct from all predictors.")
    _require(isinstance(rows, list) and 2 <= len(rows) <= 50000, "Training supports between 2 and 50,000 rows.")
    _require(type(seed) is int and 0 <= seed <= 0xffffffff, "Seed must be an unsigned 32-bit integer.")
    _require(type(threshold) in (float, int) and 0 <= threshold <= 1, "Threshold must be between 0 and 1.")
    positive_label = _text(positive_label)
    labels = [_field(row, target) for row in rows]
    classes = set(labels)
    _require(len(classes) == 2 and all(map(_name, classes)) and positive_label in classes,
             "Training requires two nonempty target classes including the selected positive class.")
    y = [int(label == positive_label) for label in labels]
    prevalence = sum(y) / len(y)
    intercept = log(prevalence / (1 - prevalence))
    specs = [_fit_feature(rows, feature) for feature in features]
    encoder = _Encoder(features, specs)
    _require(len(rows) * encoder.width <= 5_000_000, "Training exceeds 5,000,000 encoded cells. Select fewer predictors or rows.")
    matrix = [encoder.row(row) for row in rows]
    random = _Random(seed)
    if algorithm == "logistic":
        parameters, importance = _fit_logistic(matrix, y, intercept, random)
    else:
        parameters, importance = _fit_trees(matrix, y, intercept, random, algorithm == "boosting")
    grouped = [{"feature": name, "importance": sum(importance[offset:offset + width])}
               for name, _, _, offset, width in encoder.layout]
    total = sum(item["importance"] for item in grouped)
    if total:
        for item in grouped:
            item["importance"] /= total
    grouped.sort(key=lambda item: (-item["importance"], _utf16(item["feature"])))
    return {"schemaVersion": 1, "algorithm": algorithm, "features": features.copy(), "target": target,
            "positiveLabel": positive_label, "negativeLabel": next(iter(classes - {positive_label})),
            "threshold": threshold, "seed": seed, "preprocessing": specs,
            "parameters": parameters, "featureImportance": grouped}


def _predictor(model):
    _require(isinstance(model, dict) and model.get("schemaVersion") == 1 and model.get("algorithm") in _ALGORITHMS,
             "Select a supported browser model JSON with schemaVersion 1.")
    _check_features(model["features"])
    _require(len(model["features"]) == len(model["preprocessing"]), "Preprocessing must match the feature list.")
    encoder = _Encoder(model["features"], model["preprocessing"])
    parameters, algorithm = model["parameters"], model["algorithm"]

    def predict(vector):
        if algorithm == "logistic":
            return _sigmoid(_dot(parameters["weights"], vector, parameters["intercept"]))
        if algorithm == "forest":
            trees = parameters["trees"]
            return sum(_tree_value(tree, vector) for tree in trees) / len(trees)
        total = sum(_tree_value(tree, vector) for tree in parameters["trees"])
        return _sigmoid(parameters["intercept"] + parameters["learningRate"] * total)

    return encoder, predict


def score_model(model, rows):
    """Score with the fitted preprocessing and parameters from a validated workbench artifact."""
    encoder, predict = _predictor(model)
    _require(isinstance(rows, list), "Select tabular data to score.")
    return [predict(encoder.row(row)) for row in rows]


def explain_model(model, rows, limit=3):
    """List, per row, the inputs that raise its estimate most against a typical training entry.

    Each input is swapped for its typical training value (the mean of a number, the most
    common category) while the others stay as recorded. The result holds up to `limit`
    [feature index, drop in estimate] pairs per row, largest first.
    """
    encoder, predict = _predictor(model)
    _require(isinstance(rows, list), "Select tabular data to explain.")
    _require(type(limit) is int and 1 <= limit <= 8, "Choose between 1 and 8 reasons.")
    result = []
    for row in rows:
        vector = encoder.row(row)
        estimate = predict(vector)
        found = []
        for index, (_, _, categories, offset, width) in enumerate(encoder.layout):
            if categories is not None and width == 2:
                continue
            recorded = vector[offset:offset + width]
            typical = array("d", [0.0]) * width
            if categories is not None:
                typical[0] = 1.0
            if recorded == typical:
                continue
            vector[offset:offset + width] = typical
            change = estimate - predict(vector)
            vector[offset:offset + width] = recorded
            if change > .005:
                found.append([index, change])
        found.sort(key=lambda item: (-item[1], item[0]))
        result.append(found[:limit])
    return result
