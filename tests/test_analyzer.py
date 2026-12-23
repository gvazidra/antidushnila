# -*- coding: utf-8 -*-
"""Тесты объединённого анализатора и конфигурации уровней."""

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from antidushnila import analyzer as analyzer_module  # noqa: E402
from antidushnila.analyzer import (  # noqa: E402
    CLASS_INDEX_ANCHORS,
    MODEL_WEIGHT,
    RULE_WEIGHT,
    Analyzer,
    analyze_text,
    get_default_analyzer,
    reset_default_analyzers,
)
from antidushnila.classifiers import SklearnClassifier  # noqa: E402
from antidushnila.config import (  # noqa: E402
    DATA_DIR,
    INDEX_HIGH_MIN,
    INDEX_MEDIUM_MIN,
    clamp_index,
    level_from_index,
    level_label,
)
from antidushnila.rules import analyze_rules  # noqa: E402

EXAMPLES_PATH = DATA_DIR / "examples.csv"


class ConfigTests(unittest.TestCase):
    def test_level_thresholds(self):
        self.assertEqual(INDEX_MEDIUM_MIN, 18)
        self.assertEqual(INDEX_HIGH_MIN, 55)
        expected = {0: 0, 10: 0, 17: 0, 18: 1, 40: 1, 54: 1, 55: 2, 90: 2, 100: 2}
        for index, level in expected.items():
            self.assertEqual(level_from_index(index), level, index)
        self.assertEqual(level_label(0), "Низкая")
        self.assertEqual(level_label(1), "Средняя")
        self.assertEqual(level_label(2), "Высокая")
        with self.assertRaises(ValueError):
            level_label(3)

    def test_clamp_index(self):
        self.assertEqual(clamp_index(-5), 0)
        self.assertEqual(clamp_index(10.4), 10)
        self.assertEqual(clamp_index(10.6), 11)
        self.assertEqual(clamp_index(120), 100)


class RuleAnalyzerTests(unittest.TestCase):
    def setUp(self):
        self.analyzer = Analyzer(engine="rules")

    def test_rules_only_engine(self):
        self.assertFalse(self.analyzer.uses_model)
        self.assertEqual(self.analyzer.engine, "rules")
        result = self.analyzer.analyze(
            "В целях осуществления вышеуказанных мероприятий в установленном порядке "
            "необходимо произвести проверку."
        )
        rule = analyze_rules(result.text)
        self.assertEqual(result.index, rule.index)
        self.assertEqual(result.rule_index, rule.index)
        self.assertEqual(result.rule_level, rule.level)
        self.assertEqual(result.level, 2)
        self.assertEqual(result.level_label, "Высокая")
        self.assertEqual(result.word_count, rule.word_count)
        self.assertEqual(result.sentence_count, rule.sentence_count)

    def test_multi_sentence_result(self):
        text = (
            "Привет! В связи с тем, что я заболел, не смогу прийти. "
            "В соответствии с вышеизложенным, в связи с тем, что вы не предоставили документы, "
            "мы вынуждены сообщить, что дальнейшее рассмотрение данного вопроса является "
            "нецелесообразным."
        )
        result = self.analyzer.analyze(text)
        self.assertEqual([s.level for s in result.sentences], [0, 1, 2])
        self.assertEqual(len(result.sentences), 3)
        for sentence in result.sentences:
            self.assertEqual(text[sentence.start : sentence.end], sentence.text)
            self.assertEqual(sentence.level, level_from_index(sentence.index))
            self.assertEqual(sentence.level_label, ("Низкая", "Средняя", "Высокая")[sentence.level])
            self.assertAlmostEqual(sum(sentence.probabilities), 1.0, places=3)
            self.assertEqual(sentence.rule_index, analyze_rules(sentence.text).index if sentence.text.strip() else 0)
        self.assertEqual(len(result.probabilities), 3)
        self.assertAlmostEqual(sum(result.probabilities), 1.0, places=3)
        self.assertTrue(result.recommendations)

    def test_empty_text(self):
        result = self.analyzer.analyze("")
        self.assertEqual(result.index, 0)
        self.assertEqual(result.level, 0)
        self.assertEqual(result.word_count, 0)
        self.assertEqual(result.sentence_count, 0)
        self.assertEqual(result.sentences, [])
        self.assertEqual(result.issues, [])
        self.assertEqual(result.recommendations, [])
        self.assertEqual(result.to_dict()["index"], 0)

    def test_recommendations_are_deduplicated_with_counts(self):
        text = (
            "В связи с тем, что поезд отменили, и в связи с тем, что автобус не ходит, "
            "мы остались дома."
        )
        result = self.analyzer.analyze(text)
        related = [r for r in result.recommendations if "В связи с тем, что" in r]
        self.assertEqual(len(related), 1)
        self.assertIn("встречается 2 раз", related[0])

    def test_recommendations_have_no_duplicates(self):
        result = self.analyzer.analyze(
            "В настоящее время в настоящее время осуществляется проверка вышеуказанных документов."
        )
        self.assertEqual(len(result.recommendations), len(set(result.recommendations)))

    def test_to_dict_is_json_friendly(self):
        import json

        result = self.analyzer.analyze("Добрый день! В связи с тем, что я заболел, не смогу прийти.")
        payload = result.to_dict()
        encoded = json.dumps(payload, ensure_ascii=False)
        decoded = json.loads(encoded)
        self.assertEqual(decoded["index"], result.index)
        self.assertEqual(decoded["level"], result.level)
        self.assertEqual(len(decoded["sentences"]), len(result.sentences))
        self.assertIn("issues", decoded["sentences"][0])


@unittest.skipUnless(EXAMPLES_PATH.exists(), "нет data/examples.csv")
class BlendedAnalyzerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import pandas as pd

        df = pd.read_csv(EXAMPLES_PATH, dtype={"id": str, "group_id": str})
        cls.df = df
        cls.classifier = SklearnClassifier.train_from_dataframe(df, seed=42)
        cls.analyzer = Analyzer(classifier=cls.classifier)

    def test_blending_formula_and_level_consistency(self):
        self.assertTrue(self.analyzer.uses_model)
        self.assertEqual(self.analyzer.engine, "tfidf-logreg")
        # Проверяем на нескольких текстах разной тяжести
        texts = [
            "Привет! Скинь, пожалуйста, конспект по истории.",
            "Добрый день! В связи с тем, что я заболел, не смогу прийти на пару завтра.",
            "В целях осуществления вышеуказанных мероприятий в установленном порядке необходимо произвести проверку.",
        ]
        for text in texts:
            result = self.analyzer.analyze(text)
            rule = analyze_rules(text)
            self.assertEqual(result.rule_index, rule.index)
            probs = np.asarray(result.probabilities, dtype=float)
            expected_index = clamp_index(
                RULE_WEIGHT * rule.index + MODEL_WEIGHT * float(np.dot(probs, CLASS_INDEX_ANCHORS))
            )
            self.assertEqual(result.index, expected_index)
            self.assertEqual(result.level, level_from_index(result.index))
            self.assertEqual(result.rule_level, rule.level)
            self.assertAlmostEqual(sum(result.probabilities), 1.0, places=3)
            for sentence in result.sentences:
                self.assertEqual(sentence.level, level_from_index(sentence.index))
                self.assertTrue(0 <= sentence.index <= 100)

    def test_blending_constants(self):
        self.assertAlmostEqual(RULE_WEIGHT + MODEL_WEIGHT, 1.0)
        self.assertEqual(list(CLASS_INDEX_ANCHORS), [6.0, 40.0, 82.0])

    def test_sentences_get_blended_indices(self):
        text = (
            "Привет! В связи с тем, что я заболел, не смогу прийти. "
            "До завтра!"
        )
        result = self.analyzer.analyze(text)
        self.assertEqual(len(result.sentences), 3)
        # Правила дают 0, 26, 0; смешивание может слегка изменить индексы,
        # но уровень среднего предложения должен остаться выше остальных.
        self.assertGreater(result.sentences[1].index, result.sentences[0].index)
        self.assertGreater(result.sentences[1].index, result.sentences[2].index)

    def test_accuracy_on_train_is_high(self):
        texts = self.df["text"].astype(str).tolist()
        y = self.df["label"].astype(int).to_numpy()
        pred = self.classifier.predict(texts)
        accuracy = float((pred == y).mean())
        self.assertGreater(accuracy, 0.85)


class DefaultAnalyzerTests(unittest.TestCase):
    def setUp(self):
        reset_default_analyzers()

    def tearDown(self):
        reset_default_analyzers()

    def test_get_default_analyzer_caches_by_mode(self):
        a1 = get_default_analyzer("rules")
        a2 = get_default_analyzer("rules")
        self.assertIs(a1, a2)
        self.assertEqual(a1.engine, "rules")
        self.assertIn("rules", analyzer_module._DEFAULT_ANALYZERS)

    def test_analyze_text_shortcut(self):
        result = analyze_text("В связи с тем, что я заболел, не смогу прийти.", mode="rules")
        self.assertEqual(result.level, 1)
        self.assertEqual(result.engine, "rules")

    def test_reset_cache(self):
        a1 = get_default_analyzer("rules")
        reset_default_analyzers()
        a2 = get_default_analyzer("rules")
        self.assertIsNot(a1, a2)


if __name__ == "__main__":
    unittest.main()
