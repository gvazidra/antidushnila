# -*- coding: utf-8 -*-
"""Тесты упрощения текста, проверок сохранения смысла и парафразера."""

import sys
import unittest
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from antidushnila.analyzer import Analyzer  # noqa: E402
from antidushnila.config import level_from_index  # noqa: E402
from antidushnila.simplify import (  # noqa: E402
    Change,
    SimplificationResult,
    apply_rule_replacements,
    check_meaning_preservation,
    cleanup_text,
    rule_based_simplify,
    simplify_text,
)
from antidushnila.text_utils import extract_negations, extract_numbers, extract_proper_nouns  # noqa: E402


class FakeParaphraser:
    """Заглушка парафразера: возвращает заранее заданные варианты."""

    name = "fake-paraphraser"

    def __init__(self, outputs):
        self.outputs = list(outputs)
        self.calls = []

    def generate(self, text, num_return_sequences=3):
        self.calls.append((text, num_return_sequences))
        return list(self.outputs)


class CleanupAndReplacementTests(unittest.TestCase):
    def test_cleanup_text_removes_artifacts(self):
        self.assertEqual(cleanup_text("  привет ,  мир !  "), "Привет, мир!")
        self.assertEqual(cleanup_text("Поэтому, мы ушли."), "Поэтому мы ушли.")
        self.assertEqual(cleanup_text("Поэтому , всё готово."), "Поэтому всё готово.")
        self.assertEqual(cleanup_text(""), "")
        self.assertEqual(cleanup_text("   "), "")

    def test_cleanup_does_not_capitalize_word_after_digit(self):
        self.assertEqual(
            cleanup_text("15 мая Иван Петров должен сдать отчёт."),
            "15 мая Иван Петров должен сдать отчёт.",
        )

    def test_cleanup_capitalizes_new_sentence_after_filler_removal(self):
        self.assertEqual(
            cleanup_text("Первый текст. я хотел бы сказать, что всё готово."),
            "Первый текст. Я хотел бы сказать, что всё готово.",
        )

    def test_apply_rule_replacements_case_aware(self):
        text, changes = apply_rule_replacements("Данный вопрос является важным.")
        self.assertIn("Этот вопрос", text)
        self.assertIn("важно", text)
        self.assertEqual(len(changes), 2)
        self.assertEqual(changes[0].before, "Данный")
        self.assertEqual(changes[0].after, "Этот")

    def test_removes_filler_with_surrounding_commas(self):
        text, changes = rule_based_simplify("На самом деле, я, в общем-то, хотел сказать, что всё готово.")
        self.assertEqual(text, "Я хотел сказать, что всё готово.")
        self.assertEqual(len(changes), 2)

    def test_removes_phrase_if_please_already_present(self):
        text, _ = rule_based_simplify("Если вас не затруднит, пришлите, пожалуйста, отчёт до пятницы.")
        self.assertEqual(text, "Пришлите, пожалуйста, отчёт до пятницы.")
        self.assertEqual(text.lower().count("пожалуйста"), 1)
        text2, _ = rule_based_simplify("Пришли, пожалуйста, отчёт, если вас не затруднит.")
        self.assertEqual(text2, "Пришли, пожалуйста, отчёт.")

    def test_deduplicates_adjacent_words(self):
        text, changes = rule_based_simplify("Он очень очень долго ждал.")
        self.assertEqual(text, "Он очень долго ждал.")
        self.assertEqual(len(changes), 1)
        self.assertEqual(changes[0].rule, "repetition.adjacent")

    def test_does_not_replace_grammar_unsafe_phrases_without_context(self):
        # Без контекстных правок «в рамках» и «прошу вас» не заменяются
        text, changes = rule_based_simplify(
            "В рамках подготовки к семинару прошу вас прислать конспект.", contextual=False
        )
        self.assertEqual(changes, [])
        self.assertEqual(text, "В рамках подготовки к семинару прошу вас прислать конспект.")

    def test_contextual_rewrites_apply_recommendations(self):
        text, changes = rule_based_simplify("В рамках подготовки к семинару прошу вас прислать конспект.")
        self.assertEqual(text, "При подготовке к семинару пришлите, пожалуйста, конспект.")
        self.assertEqual(
            [c.rule for c in changes], ["officialese.в рамках", "officialese.прошу вас"]
        )

    def test_empty_text_unchanged(self):
        self.assertEqual(rule_based_simplify(""), ("", []))
        self.assertEqual(rule_based_simplify("   "), ("   ", []))


class MeaningPreservationTests(unittest.TestCase):
    def test_identical_text_passes(self):
        text = "Завтра в 10:00 встреча в аудитории 305. Не забудь конспект."
        ok, checks, warnings = check_meaning_preservation(text, text)
        self.assertTrue(ok, warnings)
        self.assertEqual(warnings, [])
        self.assertEqual(checks["content_overlap"], 1.0)
        self.assertTrue(all(v for v in checks.values()))

    def test_lost_number_fails(self):
        ok, checks, warnings = check_meaning_preservation(
            "Встреча в 15:00 в аудитории 305.", "Встреча в 15:00 в аудитории."
        )
        self.assertFalse(ok)
        self.assertFalse(checks["numbers_preserved"])
        self.assertTrue(any("числ" in w.lower() or "номер" in w.lower() for w in warnings))

    def test_new_number_fails(self):
        ok, checks, _ = check_meaning_preservation("Встреча в 15:00.", "Встреча в 16:00.")
        self.assertFalse(ok)
        self.assertFalse(checks["numbers_preserved"])
        self.assertFalse(checks["no_new_numbers"])

    def test_lost_negation_fails_but_allowed_removal_passes(self):
        original = "Если вас не затруднит, пришлите отчёт."
        candidate = "Пришлите отчёт."
        ok, checks, _ = check_meaning_preservation(original, candidate)
        self.assertFalse(ok)
        self.assertFalse(checks["negations_preserved"])
        allowed = Counter(extract_negations(original))
        ok_allowed, checks_allowed, _ = check_meaning_preservation(
            original, candidate, reference=candidate, allowed_removed_negations=allowed
        )
        self.assertTrue(ok_allowed)
        self.assertTrue(checks_allowed["negations_preserved"])

    def test_lost_proper_noun_fails(self):
        ok, checks, _ = check_meaning_preservation(
            "Завтра Иван Петров сдаст отчёт.", "Завтра он сдаст отчёт."
        )
        self.assertFalse(ok)
        self.assertFalse(checks["proper_nouns_preserved"])

    def test_new_proper_noun_fails(self):
        ok, checks, _ = check_meaning_preservation("Завтра сдаём отчёт.", "Завтра сдаём отчёт в Москве.")
        self.assertFalse(ok)
        self.assertFalse(checks["no_new_proper_nouns"])

    def test_proper_noun_at_sentence_start_after_removal_is_preserved(self):
        original = "Ни для кого не секрет, что Иван Петров сдаст проект 15 мая."
        candidate = "Иван Петров сдаст проект 15 мая."
        allowed = Counter(extract_negations(original))
        ok, checks, warnings = check_meaning_preservation(
            original, candidate, reference=candidate, allowed_removed_negations=allowed
        )
        self.assertTrue(ok, warnings)
        self.assertEqual(extract_numbers(candidate), ["15"])
        # Первое слово предложения не считается именем собственным при извлечении,
        # но проверка сохранения смысла должна учесть и его (через reference).
        self.assertIn("Иван", extract_proper_nouns(original))
        self.assertIn("Петров", extract_proper_nouns(candidate))

    def test_low_content_overlap_fails(self):
        ok, checks, _ = check_meaning_preservation(
            "Проверка документов прошла успешно, бухгалтерия подготовила отчёт.",
            "Всё хорошо.",
        )
        self.assertFalse(ok)
        self.assertFalse(checks["content_overlap_ok"])

    def test_empty_candidate_fails(self):
        ok, checks, _ = check_meaning_preservation("Привет, как дела?", "   ")
        self.assertFalse(ok)
        self.assertFalse(checks["non_empty"])


class RuleSimplificationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.analyzer = Analyzer(engine="rules")

    def test_heavy_text_is_simplified(self):
        text = (
            "В целях осуществления вышеуказанных мероприятий в установленном порядке "
            "необходимо произвести проверку."
        )
        result = simplify_text(text, analyzer=self.analyzer, use_paraphraser=False)
        self.assertEqual(result.source, "rules")
        self.assertTrue(result.accepted)
        self.assertTrue(result.is_improvement)
        self.assertEqual(result.original_index, 100)
        self.assertLessEqual(result.simplified_index, 17)
        self.assertEqual(result.original_level, 2)
        self.assertEqual(result.simplified_level, 0)
        self.assertIn("Для выполнения", result.simplified)
        self.assertNotIn("осуществления", result.simplified)
        self.assertGreaterEqual(len(result.changes), 4)
        self.assertLess(result.simplified_words, result.original_words)
        self.assertTrue(result.checks["numbers_preserved"])
        self.assertTrue(result.checks["negations_preserved"])
        self.assertEqual(result.warnings, [])

    def test_clean_text_is_returned_unchanged_with_warning(self):
        text = "Привет! Скинь, пожалуйста, конспект по истории."
        result = simplify_text(text, analyzer=self.analyzer, use_paraphraser=False)
        self.assertEqual(result.simplified, text)
        self.assertEqual(result.changes, [])
        self.assertFalse(result.is_improvement)
        self.assertTrue(result.accepted)
        self.assertEqual(result.index_delta, 0)
        self.assertTrue(any("достаточно простой" in w for w in result.warnings))

    def test_numbers_negations_and_names_preserved(self):
        text = "15 мая Иван Петров не сможет прийти в связи с тем, что заболел."
        result = simplify_text(text, analyzer=self.analyzer, use_paraphraser=False)
        self.assertTrue(result.is_improvement)
        simplified = result.simplified
        self.assertIn("15", simplified)
        self.assertIn("Иван", simplified)
        self.assertIn("Петров", simplified)
        self.assertIn("не сможет", simplified)
        self.assertIn("так как", simplified)
        for key in ("numbers_preserved", "no_new_numbers", "negations_preserved", "proper_nouns_preserved", "no_new_proper_nouns", "content_overlap_ok", "non_empty"):
            self.assertTrue(result.checks[key], key)

    def test_result_to_dict(self):
        text = "Данный вопрос является важным."
        result = simplify_text(text, analyzer=self.analyzer, use_paraphraser=False)
        payload = result.to_dict()
        self.assertEqual(payload["original"], text)
        self.assertEqual(payload["simplified"], result.simplified)
        self.assertEqual(payload["original_level_label"], "Средняя")
        self.assertEqual(payload["simplified_level_label"], "Низкая")
        self.assertIsInstance(payload["changes"], list)
        self.assertEqual(payload["changes"][0]["before"], "Данный")
        self.assertIsInstance(result.simplified_level, int)
        self.assertEqual(result.simplified_level, level_from_index(result.simplified_index))

    def test_removal_only_candidate_accepted(self):
        text = "На самом деле, всё готово."
        result = simplify_text(text, analyzer=self.analyzer, use_paraphraser=False)
        self.assertEqual(result.simplified, "Всё готово.")
        self.assertEqual(len(result.changes), 1)
        self.assertEqual(result.changes[0].after, "")
        self.assertIsInstance(result.changes[0], Change)

    def test_text_without_safe_replacements_is_unchanged(self):
        # Имя собственное после «в рамках» не склоняем — правка пропускается
        text = "В рамках Олимпиады мы решили пять задач."
        result = simplify_text(text, analyzer=self.analyzer, use_paraphraser=False)
        self.assertEqual(result.simplified, text)
        self.assertEqual(result.changes, [])
        self.assertFalse(result.is_improvement)
        self.assertTrue(any("Безопасных автоматических замен" in w for w in result.warnings))

    def test_empty_text(self):
        result = simplify_text("", analyzer=self.analyzer, use_paraphraser=False)
        self.assertEqual(result.simplified, "")
        self.assertFalse(result.is_improvement)
        self.assertTrue(result.accepted)
        self.assertEqual(result.original_index, 0)


class ParaphraserIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.analyzer = Analyzer(engine="rules")

    def test_valid_paraphrase_is_chosen(self):
        text = "Я думаю, что завтра мы сможем встретиться в 18:00."
        fake = FakeParaphraser(["Завтра мы сможем встретиться в 18:00."])
        result = simplify_text(text, analyzer=self.analyzer, paraphraser=fake)
        self.assertEqual(len(fake.calls), 1)
        self.assertEqual(result.simplified, "Завтра мы сможем встретиться в 18:00.")
        self.assertEqual(result.source, "rut5")
        self.assertEqual(result.changes, [])
        self.assertTrue(result.accepted)
        self.assertTrue(result.is_improvement)
        self.assertLess(result.simplified_words, result.original_words)
        self.assertTrue(result.checks["numbers_preserved"])
        self.assertGreaterEqual(result.candidates_considered, 2)

    def test_candidate_dropping_negation_is_rejected(self):
        text = "Я думаю, что завтра мы не сможем встретиться в 18:00."
        fake = FakeParaphraser(["Завтра мы сможем встретиться в 18:00."])
        result = simplify_text(text, analyzer=self.analyzer, paraphraser=fake)
        self.assertEqual(len(fake.calls), 1)
        self.assertEqual(result.simplified, text)
        self.assertEqual(result.source, "rules")
        self.assertEqual(result.changes, [])
        self.assertFalse(result.is_improvement)
        # Кандидат от парафразера не прошёл проверку отрицаний
        self.assertNotEqual(result.simplified, fake.outputs[0])

    def test_candidate_dropping_number_or_name_is_rejected(self):
        text = "Завтра Иван Петров сможет встретиться с нами в 18:00."
        for bad in (
            "Завтра Иван Петров сможет встретиться с нами в 19:00.",  # новое число
            "Завтра он сможет встретиться с нами в 18:00.",  # потеряно имя
        ):
            fake = FakeParaphraser([bad])
            result = simplify_text(text, analyzer=self.analyzer, paraphraser=fake)
            self.assertEqual(result.simplified, text, bad)
            self.assertFalse(result.is_improvement)

    def test_best_valid_candidate_is_selected(self):
        text = "Я думаю, что завтра мы сможем встретиться в 18:00."
        fake = FakeParaphraser(
            [
                "Завтра мы сможем встретиться в 18:00.",  # короче — лучше
                "Завтра мы, вероятно, сможем встретиться в 18:00.",  # длиннее исходного
            ]
        )
        result = simplify_text(text, analyzer=self.analyzer, paraphraser=fake)
        self.assertEqual(result.simplified, "Завтра мы сможем встретиться в 18:00.")
        self.assertEqual(result.source, "rut5")
        self.assertGreaterEqual(result.candidates_considered, 3)

    def test_duplicate_candidates_are_ignored(self):
        text = "Я думаю, что завтра мы сможем встретиться в 18:00."
        fake = FakeParaphraser([text, text, "  "])
        result = simplify_text(text, analyzer=self.analyzer, paraphraser=fake)
        self.assertEqual(result.simplified, text)
        self.assertFalse(result.is_improvement)

    def test_paraphraser_exception_is_handled_gracefully(self):
        class BrokenParaphraser:
            def generate(self, text, num_return_sequences=3):
                raise RuntimeError("model exploded")

        text = "Я думаю, что завтра мы сможем встретиться в 18:00."
        result = simplify_text(text, analyzer=self.analyzer, paraphraser=BrokenParaphraser())
        self.assertEqual(result.simplified, text)
        self.assertTrue(any("Ошибка перефразирования" in w for w in result.warnings))

    def test_paraphraser_applied_to_rule_output(self):
        text = "В связи с тем, что я заболел, не смогу прийти."
        # Парафразер получает и исходный текст, и результат правил
        fake = FakeParaphraser(["Не смогу прийти, так как я заболел."])
        result = simplify_text(text, analyzer=self.analyzer, paraphraser=fake)
        self.assertEqual(len(fake.calls), 2)
        self.assertEqual(fake.calls[0][0], text)
        self.assertIn("Так как я заболел", fake.calls[1][0])
        self.assertTrue(result.accepted)
        self.assertTrue(result.is_improvement)
        self.assertIn("заболел", result.simplified)


if __name__ == "__main__":
    unittest.main()
