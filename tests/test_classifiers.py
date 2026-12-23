# -*- coding: utf-8 -*-
"""Тесты классификаторов: правила, TF-IDF + LogReg, разрешение бэкендов."""

import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from antidushnila.classifiers import (  # noqa: E402
    ENGINE_LABELS,
    RuleBasedClassifier,
    SklearnClassifier,
    TransformerClassifier,
    available_backends,
    resolve_classifier,
    transformer_dependencies_available,
    transformer_model_exists,
)
from antidushnila.config import DATA_DIR, RAW_DATASET_PATH, TEST_PATH, TRAIN_PATH  # noqa: E402
from antidushnila.rules import analyze_rules  # noqa: E402

EXAMPLES_PATH = DATA_DIR / "examples.csv"


class RuleClassifierTests(unittest.TestCase):
    def test_predict_proba_and_predict(self):
        clf = RuleBasedClassifier()
        texts = [
            "Привет! Скинь, пожалуйста, конспект по истории.",
            "В связи с тем, что я заболел, не смогу прийти.",
            "В целях осуществления вышеуказанных мероприятий в установленном порядке необходимо произвести проверку.",
        ]
        probs = clf.predict_proba(texts)
        self.assertEqual(probs.shape, (3, 3))
        np.testing.assert_allclose(probs.sum(axis=1), 1.0, atol=1e-9)
        # Профили классов: низкая / средняя / высокая
        np.testing.assert_allclose(probs[0], [0.86, 0.12, 0.02])
        np.testing.assert_allclose(probs[1], [0.07, 0.78, 0.15])
        np.testing.assert_allclose(probs[2], [0.02, 0.18, 0.80])
        self.assertEqual(clf.predict(texts).tolist(), [0, 1, 2])
        self.assertEqual(clf.predict(texts).tolist(), [analyze_rules(t).level for t in texts])

    def test_single_string_input_and_empty(self):
        clf = RuleBasedClassifier()
        probs = clf.predict_proba("Привет, как дела?")
        self.assertEqual(probs.shape, (1, 3))
        probs_empty = clf.predict_proba([])
        self.assertEqual(probs_empty.shape, (0, 3))

    def test_predict_with_confidence(self):
        clf = RuleBasedClassifier()
        labels, conf = clf.predict_with_confidence(["Привет, как дела?"])
        self.assertEqual(labels.tolist(), [0])
        self.assertAlmostEqual(float(conf[0]), 0.86, places=6)
        self.assertEqual(clf.info()["name"], "rules")


@unittest.skipUnless(EXAMPLES_PATH.exists(), "нет data/examples.csv")
class SklearnClassifierTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import pandas as pd

        cls.df = pd.read_csv(EXAMPLES_PATH, dtype={"id": str, "group_id": str})
        cls.clf = SklearnClassifier.train_from_dataframe(cls.df, seed=42)

    def test_predict_proba_shape_and_normalization(self):
        texts = self.df["text"].astype(str).head(10).tolist()
        probs = self.clf.predict_proba(texts)
        self.assertEqual(probs.shape, (10, 3))
        np.testing.assert_allclose(probs.sum(axis=1), 1.0, atol=1e-6)
        self.assertTrue((probs >= 0).all())
        labels = self.clf.predict(texts)
        self.assertEqual(labels.shape, (10,))
        self.assertTrue(set(labels.tolist()).issubset({0, 1, 2}))

    def test_single_and_empty_input(self):
        one = self.clf.predict_proba("Привет, как дела?")
        self.assertEqual(one.shape, (1, 3))
        empty = self.clf.predict_proba([])
        self.assertEqual(empty.shape, (0, 3))

    def test_quality_on_dataset(self):
        texts = self.df["text"].astype(str).tolist()
        y = self.df["label"].astype(int).to_numpy()
        pred = self.clf.predict(texts)
        accuracy = float((pred == y).mean())
        self.assertGreater(accuracy, 0.85)
        names = self.clf.info()
        self.assertEqual(names["name"], "tfidf-logreg")
        self.assertIn("TF-IDF", names["label"])

    def test_save_and_load_roundtrip(self):
        texts = self.df["text"].astype(str).head(15).tolist()
        expected = self.clf.predict_proba(texts)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "model.joblib"
            saved = self.clf.save(path)
            self.assertTrue(Path(saved).exists())
            loaded = SklearnClassifier.load(saved)
            np.testing.assert_allclose(loaded.predict_proba(texts), expected, atol=1e-9)
            self.assertEqual(loaded.name, "tfidf-logreg")

    def test_train_from_csv(self):
        with tempfile.TemporaryDirectory() as tmp:
            model_path = Path(tmp) / "model.joblib"
            clf = SklearnClassifier.train_from_csv(EXAMPLES_PATH, seed=42)
            probs = clf.predict_proba(
                [
                    "Привет! Скинь, пожалуйста, конспект.",
                    "В целях осуществления вышеуказанных мероприятий необходимо произвести проверку.",
                ]
            )
            self.assertEqual(probs.shape, (2, 3))
            clf.save(model_path)
            self.assertTrue(model_path.exists())

    def test_custom_meta_preserved(self):
        clf = SklearnClassifier.train_from_dataframe(self.df, seed=7)
        clf.meta["note"] = "test"
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "m.joblib"
            clf.save(path)
            loaded = SklearnClassifier.load(path)
            self.assertEqual(loaded.meta.get("note"), "test")


class BackendResolutionTests(unittest.TestCase):
    def test_available_backends_keys(self):
        info = available_backends()
        for key in ("rules", "sklearn", "sklearn_model", "transformer_deps", "transformer_model"):
            self.assertIn(key, info)
        self.assertTrue(info["rules"])
        self.assertIsInstance(info["transformer_deps"], bool)
        self.assertIsInstance(info["transformer_model"], bool)

    def test_transformer_model_exists_false_for_empty_dir(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertFalse(transformer_model_exists(tmp))

    def test_resolve_rules(self):
        clf = resolve_classifier("rules")
        self.assertIsInstance(clf, RuleBasedClassifier)

    def test_resolve_sklearn_trains_and_saves(self):
        with tempfile.TemporaryDirectory() as tmp:
            model_path = Path(tmp) / "m.joblib"
            clf = resolve_classifier(
                "sklearn",
                raw_data_path=EXAMPLES_PATH,
                sklearn_model_path=model_path,
                train_if_missing=True,
            )
            self.assertIsInstance(clf, SklearnClassifier)
            self.assertTrue(model_path.exists())
            # Повторный вызов загружает сохранённую модель
            clf2 = resolve_classifier(
                "sklearn",
                raw_data_path=EXAMPLES_PATH,
                sklearn_model_path=model_path,
                train_if_missing=True,
            )
            self.assertIsInstance(clf2, SklearnClassifier)
            probs1 = clf.predict_proba(["Привет, как дела?"])
            probs2 = clf2.predict_proba(["Привет, как дела?"])
            np.testing.assert_allclose(probs1, probs2, atol=1e-9)

    def test_resolve_sklearn_missing_everything_raises(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(FileNotFoundError):
                resolve_classifier(
                    "sklearn",
                    raw_data_path=Path(tmp) / "no.csv",
                    sklearn_model_path=Path(tmp) / "no.joblib",
                    train_if_missing=True,
                )

    def test_resolve_auto_falls_back_to_sklearn_or_rules(self):
        with tempfile.TemporaryDirectory() as tmp:
            model_path = Path(tmp) / "m.joblib"
            clf = resolve_classifier(
                "auto",
                raw_data_path=EXAMPLES_PATH,
                sklearn_model_path=model_path,
                transformer_dir=Path(tmp) / "transformer",
            )
            if transformer_dependencies_available():
                self.assertIn(clf.name, {"tfidf-logreg", "rubert-tiny2"})
            else:
                self.assertIsInstance(clf, SklearnClassifier)
            # Если данных и модели нет — остаются правила
            clf_rules = resolve_classifier(
                "auto",
                raw_data_path=Path(tmp) / "no.csv",
                sklearn_model_path=Path(tmp) / "no.joblib",
                transformer_dir=Path(tmp) / "transformer",
            )
            self.assertIsInstance(clf_rules, RuleBasedClassifier)

    def test_resolve_transformer_missing_raises(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(FileNotFoundError):
                resolve_classifier(
                    "transformer",
                    transformer_dir=Path(tmp) / "no-transformer",
                )

    def test_transformer_classifier_unavailable_raises(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises((ImportError, FileNotFoundError)):
                TransformerClassifier(tmp)

    def test_engine_labels_defined(self):
        self.assertIn("rules", ENGINE_LABELS)
        self.assertIn("tfidf-logreg", ENGINE_LABELS)
        self.assertIn("rubert-tiny2", ENGINE_LABELS)


if __name__ == "__main__":
    unittest.main()
