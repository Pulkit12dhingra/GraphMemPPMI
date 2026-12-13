import ast
import importlib
import sys
import types
import unittest
from pathlib import Path

import numpy as np


def _install_lightweight_import_stubs():
    tensorflow = types.ModuleType("tensorflow")
    sklearn = types.ModuleType("sklearn")
    metrics = types.SimpleNamespace(
        roc_curve=lambda labels, predictions: (np.array([0, 1]), np.array([0, 1]), None),
        auc=lambda fpr, tpr: 0.9,
        accuracy_score=lambda labels, predictions: 0.75,
    )
    sklearn.metrics = metrics
    scipy = types.ModuleType("scipy")
    scipy.sparse = types.ModuleType("scipy.sparse")
    graph = types.ModuleType("graph")
    sys.modules.update({
        "tensorflow": tensorflow,
        "sklearn": sklearn,
        "scipy": scipy,
        "scipy.sparse": scipy.sparse,
        "graph": graph,
    })


_install_lightweight_import_stubs()
models = importlib.import_module("models")


class FakeSession:
    def __init__(self, predictions, loss=2.0):
        self.predictions = predictions
        self.loss = loss
        self.calls = []

    def run(self, fetches, feed_dict):
        self.calls.append((fetches, feed_dict))
        if isinstance(fetches, list):
            return self.predictions, self.loss
        return self.predictions


class TestPredict(unittest.TestCase):
    def make_model(self, session):
        model = models.base_model()
        model.batch_size = 2
        model.ph_data = "data"
        model.ph_recs = "recs"
        model.ph_labels = "labels"
        model.ph_dropout = "dropout"
        model.op_prediction = "prediction"
        model.op_loss = "loss"
        model._get_session = lambda supplied: session
        return model

    def inputs(self, count=3):
        data = np.arange(count * 2, dtype=float).reshape(count, 1, 1, 2)
        recs = data.copy()
        return data, recs

    def test_labelled_prediction_handles_partial_final_batch(self):
        session = FakeSession(np.array([0.1, 0.2]))
        model = self.make_model(session)
        data, recs = self.inputs()
        predictions, loss = model.predict(data, recs, np.array([0, 1, 1]))
        np.testing.assert_allclose(predictions, [0.1, 0.2, 0.1])
        self.assertAlmostEqual(loss, 2.0 * 2 * 2 / 3)
        self.assertEqual(len(session.calls), 2)
        final_feed = session.calls[-1][1]
        self.assertEqual(final_feed["data"].shape[0], 2)
        np.testing.assert_array_equal(final_feed["data"][1], np.zeros((1, 1, 2)))

    def test_unlabelled_prediction_handles_partial_final_batch(self):
        session = FakeSession(np.array([0.3, 0.4]))
        model = self.make_model(session)
        data, recs = self.inputs()
        predictions = model.predict(data, recs)
        np.testing.assert_allclose(predictions, [0.3, 0.4, 0.3])
        self.assertEqual(session.calls[0][0], "prediction")
        self.assertEqual(len(session.calls), 2)

    def test_training_caller_unpacks_five_evaluate_values(self):
        tree = ast.parse(Path("train.py").read_text())
        evaluate_assignments = [
            node for node in ast.walk(tree)
            if isinstance(node, ast.Assign)
            and isinstance(node.value, ast.Call)
            and getattr(node.value.func, "attr", None) == "evaluate"
        ]
        self.assertEqual(len(evaluate_assignments), 1)
        self.assertEqual(len(evaluate_assignments[0].targets[0].elts), 5)

    def test_evaluate_preserves_five_value_return_contract(self):
        session = FakeSession(np.array([0, 1, 1, 0]))
        model = self.make_model(session)
        model.batch_size = 4
        data, recs = self.inputs(4)
        result = model.evaluate(data, recs, np.array([0, 1, 1, 0]), session)
        self.assertEqual(len(result), 5)
        self.assertEqual(result[1], 90.0)
        self.assertEqual(result[2], 75.0)
        np.testing.assert_array_equal(result[4], [0, 1, 1, 0])


if __name__ == "__main__":
    unittest.main()
