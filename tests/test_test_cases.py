# -*- coding: utf-8 -*-
"""Data-driven тесты по data/test_cases.json: разбор и упрощение примеров."""

import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from antidushnila.analyzer import Analyzer  # noqa: E402
from antidushnila.config import TEST_CASES_PATH, level_from_index  # noqa: E402
from antidushnila.simplify import simplify_text  # noqa: E402
from antidushnila.text_utils import extract_numbers, extract_proper_nouns  # noqa: E402


def load_cases():
    return json.loads(TEST_CASES_PATH.read_text(encoding="utf-8"))


class TestCasesFileTests(unittest.TestCase):
    def test_structure_and_ids(self):
        cases = load_cases()
        self.assertEqual(cases["version"], 1)
        self.assertTrue(cases.get("description"))
        for section in ("analysis_cases", "simplification_cases", "unchanged_cases"):
            self.assertIn(section, cases)
            self.assertGreater(len(cases[section]), 0, section)
        all_ids = []
        for section in ("analysis_cases", "simplification_cases", "unchanged_cases"):
            ids = [c["id"] for c in cases[section]]
            self.assertEqual(len(ids), len(set(ids)), f"повторяющиеся id в {section}")
            all_ids.extend(ids)
        self.assertEqual(len(all_ids), len(set(all_ids)))

    def test_minimum_coverage(self):
        cases = load_cases()
        self.assertGreaterEqual(len(cases["analysis_cases"]), 15)
        self.assertGreaterEqual(len(cases["simplification_cases"]), 12)
        self.assertGreaterEqual(len(cases["unchanged_cases"]), 3)
        levels = {c["expected_level"] for c in cases["analysis_cases"]}
        self.assertEqual(levels, {0, 1, 2})

    def test_analysis_cases_have_required_fields(self):
        cases = load_cases()
        for case in cases["analysis_cases"]:
            for key in ("id", "text", "expected_level", "index_min", "index_max"):
                self.assertIn(key, case, case.get("id"))
            self.assertIn(case["expected_level"], (0, 1, 2), case["id"])
            self.assertTrue(0 <= case["index_min"] <= case["index_max"] <= 100, case["id"])
            self.assertIsInstance(case.get("expected_rules", []), list, case["id"])
        for case in cases["simplification_cases"]:
            for key in ("id", "text", "must_contain", "must_not_contain"):
                self.assertIn(key, case, case.get("id"))
            self.assertTrue(case["must_contain"], case["id"])


class AnalysisCasesTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.analyzer = Analyzer(engine="rules")
        cls.cases = load_cases()["analysis_cases"]

    def test_all_analysis_cases(self):
        for case in self.cases:
            with self.subTest(case=case["id"]):
                result = self.analyzer.analyze(case["text"])
                self.assertEqual(result.level, case["expected_level"])
                self.assertEqual(result.level_label, ("Низкая", "Средняя", "Высокая")[case["expected_level"]])
                self.assertGreaterEqual(result.index, case["index_min"])
                self.assertLessEqual(result.index, case["index_max"])
                self.assertEqual(result.level, level_from_index(result.index))
                self.assertTrue(0 <= result.index <= 100)

                rules = {issue.rule for issue in result.issues}
                categories = {issue.category for issue in result.issues}
                for expected_rule in case.get("expected_rules", []):
                    self.assertIn(expected_rule, rules)
                for expected_category in case.get("expected_categories", []):
                    self.assertIn(expected_category, categories)

                if "expected_words" in case:
                    self.assertEqual(result.word_count, case["expected_words"])
                if "expected_sentences" in case:
                    self.assertEqual(result.sentence_count, case["expected_sentences"])
                if "sentence_levels" in case:
                    self.assertEqual([s.level for s in result.sentences], case["sentence_levels"])
                    self.assertEqual(result.sentence_count, len(case["sentence_levels"]))
                if "sentence_words" in case:
                    self.assertEqual([s.word_count for s in result.sentences], case["sentence_words"])

                # Для непустых текстов предложения покрывают текст и имеют согласованные уровни
                if case["text"].strip():
                    for sentence in result.sentences:
                        self.assertEqual(sentence.level, level_from_index(sentence.index))
                        self.assertEqual(sentence.level_label, ("Низкая", "Средняя", "Высокая")[sentence.level])
                        self.assertEqual(case["text"][sentence.start : sentence.end], sentence.text)
                    covered = "".join(s.text for s in result.sentences)
                    for sentence in result.sentences:
                        self.assertIn(sentence.text, case["text"])
                    self.assertTrue(covered)
                else:
                    self.assertEqual(result.sentences, [])
                    self.assertEqual(result.recommendations, [])

    def test_expected_rule_descriptions_are_human_readable(self):
        for case in self.cases:
            result = self.analyzer.analyze(case["text"])
            # Рекомендации уникальны и непусты
            self.assertEqual(len(result.recommendations), len(set(result.recommendations)))
            for rec in result.recommendations:
                self.assertGreater(len(rec), 10)
            # Каждое замечание указывает на реальный фрагмент текста
            for issue in result.issues:
                fragment = case["text"][issue.start : issue.end]
                if issue.rule == "complexity.long_words":
                    # Для длинных слов phrase — перечисление через запятую,
                    # а span указывает на предложение целиком.
                    for word in issue.phrase.split(","):
                        self.assertIn(word.strip(), fragment)
                else:
                    self.assertEqual(fragment, issue.phrase, issue.rule)
                self.assertGreater(issue.points, 0)

    def test_high_cases_have_several_problems(self):
        for case in self.cases:
            if case["expected_level"] == 2:
                result = self.analyzer.analyze(case["text"])
                self.assertGreaterEqual(len(result.issues), 2, case["id"])
                self.assertTrue(result.recommendations, case["id"])

    def test_low_cases_with_long_text_are_not_punished_for_length(self):
        for case in self.cases:
            if case["expected_level"] == 0 and case.get("expected_words", 0) > 20:
                result = self.analyzer.analyze(case["text"])
                self.assertLessEqual(result.index, 17, case["id"])


class SimplificationCasesTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.analyzer = Analyzer(engine="rules")
        payload = load_cases()
        cls.cases = payload["simplification_cases"]
        cls.unchanged = payload["unchanged_cases"]

    def test_all_simplification_cases(self):
        for case in self.cases:
            with self.subTest(case=case["id"]):
                before = self.analyzer.analyze(case["text"])
                result = simplify_text(case["text"], analyzer=self.analyzer, use_paraphraser=False)
                simplified = result.simplified

                self.assertTrue(result.accepted, case["id"])
                self.assertEqual(result.source, "rules", case["id"])
                self.assertTrue(simplified.strip(), case["id"])
                self.assertNotEqual(simplified, case["text"], case["id"])

                for fragment in case.get("must_contain", []):
                    self.assertIn(fragment, simplified)
                for fragment in case.get("must_not_contain", []):
                    self.assertNotIn(fragment, simplified)

                if case.get("expect_improved"):
                    self.assertTrue(result.is_improvement, case["id"])
                    self.assertLess(result.simplified_index, result.original_index, case["id"])
                if "max_simplified_index" in case:
                    self.assertLessEqual(result.simplified_index, case["max_simplified_index"])
                    self.assertLessEqual(self.analyzer.analyze(simplified).index, case["max_simplified_index"])
                self.assertGreaterEqual(len(result.changes), case.get("min_changes", 0))

                # Индекс и уровни согласованы с повторным анализом
                self.assertEqual(result.original_index, before.index)
                self.assertEqual(result.original_level, before.level)
                after = self.analyzer.analyze(simplified)
                self.assertEqual(result.simplified_index, after.index)
                self.assertEqual(result.simplified_level, after.level)
                self.assertEqual(result.index_delta, result.simplified_index - result.original_index)
                self.assertEqual(result.original_words, before.word_count)
                self.assertEqual(result.simplified_words, after.word_count)
                self.assertEqual(result.word_delta, result.simplified_words - result.original_words)
                self.assertLessEqual(len(simplified.split()), len(case["text"].split()))

                # Проверки сохранения смысла
                checks = result.checks
                for key, value in checks.items():
                    if key == "content_overlap":
                        self.assertIsInstance(value, float)
                        self.assertGreaterEqual(value, 0.35, case["id"])
                    else:
                        self.assertTrue(value, f"{case['id']}: проверка {key} не пройдена")
                self.assertFalse(result.warnings, f"{case['id']}: неожиданные предупреждения {result.warnings}")

                # Явные проверки фактов
                self.assertEqual(
                    sorted(extract_numbers(simplified)),
                    sorted(extract_numbers(case["text"])),
                    case["id"],
                )
                for number in case.get("preserved_numbers", []):
                    self.assertIn(number, simplified)
                for proper in case.get("preserved_proper_nouns", []):
                    self.assertIn(proper, simplified)
                    self.assertIn(proper, extract_proper_nouns(case["text"]))
                self.assertEqual(
                    sorted(extract_proper_nouns(simplified)),
                    sorted(extract_proper_nouns(case["text"])),
                    case["id"],
                )

                # Изменения описывают реальные замены
                for change in result.changes:
                    self.assertTrue(change.rule)
                    self.assertTrue(change.before)
                    self.assertIn(change.before, case["text"])
                    self.assertGreaterEqual(change.sentence_index, 0)
                    self.assertLess(change.sentence_index, before.sentence_count)
                    if change.before != change.after:
                        self.assertNotIn(change.before, simplified, f"{case['id']}: {change.before!r} осталось")

                # Упрощённый текст содержит только разрешённые символы (нет мусора от удаления)
                self.assertNotIn("  ", simplified)
                self.assertNotIn(" ,", simplified)
                self.assertNotIn(" .", simplified)
                self.assertEqual(simplified, simplified.strip())

    def test_unchanged_cases(self):
        for case in self.unchanged:
            with self.subTest(case=case["id"]):
                result = simplify_text(case["text"], analyzer=self.analyzer, use_paraphraser=False)
                self.assertEqual(result.simplified, case["text"])
                self.assertEqual(result.changes, [])
                self.assertFalse(result.is_improvement)
                self.assertTrue(result.accepted)
                self.assertEqual(result.index_delta, 0)
                self.assertTrue(
                    any(case["warning_contains"] in warning for warning in result.warnings),
                    result.warnings,
                )

    def test_simplified_never_loses_checks(self):
        # Для всех примеров датасета, где правила что-то меняют, проверки должны проходить
        # (это защищает от регрессий в словаре замен).
        import pandas as pd

        from antidushnila.config import RAW_DATASET_PATH

        df = pd.read_csv(RAW_DATASET_PATH, dtype={"id": str, "group_id": str})
        for row in df.itertuples(index=False):
            result = simplify_text(row.text, analyzer=self.analyzer, use_paraphraser=False)
            with self.subTest(id=row.id):
                self.assertTrue(result.accepted)
                if result.changes:
                    self.assertTrue(result.is_improvement, result.warnings)
                    self.assertLessEqual(result.simplified_index, result.original_index)
                    for key, value in result.checks.items():
                        if key != "content_overlap":
                            self.assertTrue(value, f"{row.id}: {key}")
                    self.assertNotIn("  ", result.simplified)
                    self.assertNotIn(" ,", result.simplified)
                    self.assertNotIn(" .", result.simplified)


if __name__ == "__main__":
    unittest.main()
