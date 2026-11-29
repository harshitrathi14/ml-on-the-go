"""Exercise the Python worker against real native workbench imports/exports."""
import json
from pathlib import Path
import shutil
import subprocess
import unittest

from browser_pipeline import explain_model, fit_model, score_model


ROOT = Path(__file__).resolve().parent
FEATURES = ["utilisation", "segment", "touches"]
ALGORITHMS = ("logistic", "forest", "boosting")
ROWS = [
    {"utilisation": str(i % 13), "segment": ["one", "two", "three"][i % 3],
     "touches": "" if i % 11 == 0 else str((i * 5) % 8),
     "event": "yes" if (i % 13 > 7 or i % 3 == 2 and i % 13 > 4) else "no"}
    for i in range(192)
]
BATCH = [
    {"utilisation": "1", "segment": "one", "touches": ""},
    {"utilisation": "11", "segment": "unseen after training", "touches": "2"},
    {"utilisation": "", "segment": "", "touches": "3"},
]


def train(algorithm, **options):
    return fit_model(ROWS, FEATURES, "event", "yes", algorithm, **options)


class BrowserPipelineTests(unittest.TestCase):
    def test_reasons_name_the_inputs_that_raise_an_estimate(self):
        high = {"utilisation": "12", "segment": "three", "touches": "2"}
        low = {"utilisation": "0", "segment": "one", "touches": "2"}
        for algorithm in ALGORITHMS:
            with self.subTest(algorithm=algorithm):
                model = train(algorithm, seed=23)
                before = score_model(model, [high, low])
                reasons, quiet = explain_model(model, [high, low])
                self.assertEqual(before, score_model(model, [high, low]))
                self.assertEqual(reasons[0][0], 0)
                self.assertTrue(all(0 < change <= 1 for _, change in reasons))
                self.assertEqual(reasons, sorted(reasons, key=lambda item: -item[1]))
                self.assertLessEqual(len(reasons), 3)
                self.assertNotIn(0, [index for index, _ in quiet])
                self.assertEqual(len(explain_model(model, [high], limit=1)[0]), 1)
        with self.assertRaisesRegex(ValueError, "between 1 and 8"):
            explain_model(train("logistic"), [high], limit=0)

    def test_models_fit_predict_and_keep_training_preprocessing(self):
        for algorithm in ALGORITHMS:
            with self.subTest(algorithm=algorithm):
                model = train(algorithm, seed=23)
                self.assertEqual(model, train(algorithm, seed=23))
                self.assertEqual(model["schemaVersion"], 1)
                self.assertEqual(model["algorithm"], algorithm)
                self.assertEqual({f["feature"] for f in model["featureImportance"][:2]}, {"utilisation", "segment"})
                self.assertAlmostEqual(sum(f["importance"] for f in model["featureImportance"]), 1)
                self.assertEqual(model["preprocessing"][0]["magnitude"], 12.0)
                self.assertEqual(model["preprocessing"][1]["categories"], ["one", "three", "two"])
                predicted = score_model(model, BATCH)
                self.assertTrue(all(0 <= p <= 1 for p in predicted))
                self.assertGreater(predicted[1] - predicted[0], .5)
                self.assertEqual(predicted, score_model(json.loads(json.dumps(model)), BATCH))
                self.assertNotIn("unseen after training", json.dumps(model))
                if algorithm == "logistic":
                    self.assertIn("weights", model["parameters"])
                else:
                    self.assertEqual(len(model["parameters"]["trees"]), 31 if algorithm == "forest" else 34)

    def test_seed_cutoff_target_and_validation(self):
        native = train("forest", seed=23, threshold=.72)
        self.assertEqual(native["threshold"], .72)
        self.assertNotEqual(native["parameters"], train("forest", seed=24)["parameters"])
        with self.assertRaisesRegex(ValueError, "Seed"):
            train("forest", seed=-1)
        with self.assertRaisesRegex(ValueError, "nonempty target"):
            fit_model(ROWS[:2], FEATURES, "event", "yes", "forest")
        with self.assertRaisesRegex(ValueError, 'column "segment"'):
            score_model(native, [{"utilisation": "1"}])
        with self.assertRaisesRegex(ValueError, "number"):
            score_model(native, [{**BATCH[0], "utilisation": "not a number"}])

    @unittest.skipUnless(shutil.which("node"), "Node.js checks artifact interoperability")
    def test_existing_native_and_new_python_models_score_in_both_engines(self):
        models = [train(algorithm, seed=23) for algorithm in ALGORITHMS]
        script = """
import {readFileSync} from 'node:fs';
import {trainModel,validateModel,scoreModel} from './model.mjs';
const {rows,features,batch,models}=JSON.parse(readFileSync(0,'utf8'));
const results=models.map(model=>{
  validateModel(model);
  const native=trainModel({algorithm:model.algorithm,rows,features,target:'event',positiveLabel:'yes',seed:23});
  return {imported:scoreModel(model,batch),self:scoreModel(native,batch),native};
});
console.log(JSON.stringify(results));
"""
        command = subprocess.run(
            ["node", "--input-type=module", "-e", script], cwd=ROOT, check=True,
            input=json.dumps({"rows": ROWS, "features": FEATURES, "batch": BATCH, "models": models}),
            capture_output=True, text=True)
        for model, result in zip(models, json.loads(command.stdout)):
            with self.subTest(algorithm=model["algorithm"]):
                own = score_model(model, BATCH)
                for native_score, python_score in zip(result["imported"], own):
                    self.assertAlmostEqual(native_score, python_score, places=12)
                for native_score, python_score in zip(result["self"], score_model(result["native"], BATCH)):
                    self.assertAlmostEqual(native_score, python_score, places=12)
                for native_score, python_score in zip(result["self"], own):
                    self.assertAlmostEqual(native_score, python_score, places=12)


if __name__ == "__main__":
    unittest.main()
