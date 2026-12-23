# -*- coding: utf-8 -*-
"""Тесты метрик качества и анализа ошибок."""

import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from antidushnila.metrics import (  # noqa: E402
    LABELS,
    error_analysis,
    evaluate_classifier,
    evaluate_predictions,
    format_metrics_table,
    save_confusion_matrix,
)


class DummyClassifier:
    name = "dummy"

    def __init__(self, preds):
        self.preds = np.asarray(preds, dtype=int)

    def predict(self, texts):
        return self.preds[: len(list(texts))]


class MetricsTests(unittest.TestCase):
    def test_perfect_predictions(self):
        metrics = evaluate_predictions([0, 0, 1, 1, 2, 2], [0, 0, 1, 1, 2, 2])
        self.assertEqual(metrics["accuracy"], 1.0)
        self.assertEqual(metrics["macro_f1"], 1.0)
        self.assertEqual(metrics["weighted_f1"], 1.0)
        self.assertEqual(metrics["confusion_matrix"], [[2, 0, 0], [0, 2, 0], [0, 0, 2]])
        self.assertEqual(metrics["support"], 6)
        for cls in ("0", "1", "2"):
            self.assertEqual(metrics["per_class"][cls]["precision"], 1.0)
            self.assertEqual(metrics["per_class"][cls]["recall"], 1.0)
            self.assertEqual(metrics["per_class"][cls]["f1"], 1.0)
            self.assertEqual(metrics["per_class"][cls]["support"], 2)
        self.assertIn("precision", metrics["classification_report"])

    def test_known_errors(self):
        y_true = [0, 0, 1, 1, 2, 2]
        y_pred = [0, 1, 1, 2, 2, 2]
        metrics = evaluate_predictions(y_true, y_pred)
        self.assertAlmostEqual(metrics["accuracy"], 4 / 6, places=4)
        self.assertEqual(metrics["confusion_matrix"], [[1, 1, 0], [0, 1, 1], [0, 0, 2]])
        pc = metrics["per_class"]
        self.assertAlmostEqual(pc["0"]["precision"], 1.0, places=4)
        self.assertAlmostEqual(pc["0"]["recall"], 0.5, places=4)
        self.assertAlmostEqual(pc["0"]["f1"], 2 / 3, places=3)
        self.assertAlmostEqual(pc["1"]["precision"], 0.5, places=4)
        self.assertAlmostEqual(pc["1"]["recall"], 0.5, places=4)
        self.assertAlmostEqual(pc["1"]["f1"], 0.5, places=4)
        # Класс 2: два верных срабатывания и одно ложное (истинный класс 1)
        self.assertAlmostEqual(pc["2"]["precision"], 2 / 3, places=3)
        self.assertAlmostEqual(pc["2"]["recall"], 1.0, places=4)
        self.assertAlmostEqual(pc["2"]["f1"], 0.8, places=3)
        self.assertAlmostEqual(metrics["macro_f1"], (2 / 3 + 0.5 + 0.8) / 3, places=3)
        self.assertEqual([pc[str(c)]["support"] for c in LABELS], [2, 2, 2])

    def test_validation_errors(self):
        with self.assertRaises(ValueError):
            evaluate_predictions([], [])
        with self.assertRaises(ValueError):
            evaluate_predictions([0, 1], [0])

    def test_evaluate_classifier(self):
        clf = DummyClassifier([0, 1, 2, 2])
        metrics = evaluate_classifier(clf, ["a", "b", "c", "d"], [0, 1, 2, 1])
        self.assertEqual(metrics["classifier"], "dummy")
        self.assertEqual(metrics["accuracy"], 0.75)
        self.assertEqual(metrics["confusion_matrix"], [[1, 0, 0], [0, 1, 1], [0, 0, 1]])

    def test_error_analysis(self):
        df = pd.DataFrame(
            {
                "id": ["1", "2", "3", "4"],
                "group_id": ["g1", "g2", "g3", "g4"],
                "text": ["a", "b", "c", "d"],
                "label": [0, 1, 2, 1],
            }
        )
        probs = np.array(
            [
                [0.9, 0.05, 0.05],
                [0.1, 0.6, 0.3],
                [0.05, 0.25, 0.7],
                [0.2, 0.55, 0.25],
            ]
        )
        errors = error_analysis(df, [0, 1, 2, 2], probabilities=probs)
        self.assertEqual(list(errors["id"]), ["4"])
        self.assertEqual(int(errors.iloc[0]["label"]), 1)
        self.assertEqual(int(errors.iloc[0]["predicted_label"]), 2)
        self.assertAlmostEqual(float(errors.iloc[0]["confidence"]), 0.55, places=4)
        self.assertAlmostEqual(float(errors.iloc[0]["prob_2"]), 0.25, places=4)
        limited = error_analysis(df, [1, 0, 0, 2], probabilities=probs, max_errors=1)
        self.assertEqual(len(limited), 1)
        # Ошибки сортируются по убыванию уверенности модели: id=1 (0.9) — первая
        self.assertEqual(list(limited["id"]), ["1"])
        with self.assertRaises(ValueError):
            error_analysis(df, [0, 1])

    def test_format_metrics_table(self):
        m1 = evaluate_predictions([0, 1, 2], [0, 1, 2])
        m2 = evaluate_predictions([0, 1, 2], [0, 0, 2])
        table = format_metrics_table({"Правила": m1, "Модель TF-IDF + LogReg": m2})
        self.assertIn("Правила", table)
        self.assertIn("TF-IDF + LogReg", table)
        self.assertIn("Macro-F1", table)
        self.assertIn("1.0000", table)

    def test_save_confusion_matrix(self):
        cm = [[1, 1, 0], [0, 1, 1], [0, 0, 2]]
        with tempfile.TemporaryDirectory() as tmp:
            path = save_confusion_matrix(cm, Path(tmp) / "sub" / "cm.png", title="Тест")
            self.assertTrue(Path(path).exists())
            self.assertGreater(Path(path).stat().st_size, 1000)


if __name__ == "__main__":
    unittest.main()
