# -*- coding: utf-8 -*-
"""Тесты правил: словарь канцеляризмов, повторы, сложность, индекс."""

import re
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from antidushnila.config import INDEX_HIGH_MIN, INDEX_MEDIUM_MIN, level_from_index  # noqa: E402
from antidushnila.rules import (  # noqa: E402
    ENTRIES,
    analyze_rules,
    analyze_sentence_rules,
    find_dictionary_matches,
    phrase_to_pattern,
    score_rule_text,
)


class RuleDictionaryTests(unittest.TestCase):
    def test_entries_unique_rules_and_patterns_compile(self):
        rules = [e.rule for e in ENTRIES]
        self.assertGreater(len(ENTRIES), 100)
        self.assertGreater(len(set(rules)), 100)
        # Пара (rule, phrase) должна быть уникальной
        keys = [(e.rule, e.phrase) for e in ENTRIES]
        self.assertEqual(len(keys), len(set(keys)))
        for entry in ENTRIES:
            self.assertTrue(hasattr(entry.pattern, "search"), entry.rule)
            self.assertTrue(entry.rule.strip())
            self.assertGreater(entry.severity, 0)

    def test_phrase_to_pattern_handles_case_yo_and_comma(self):
        pat = re.compile(phrase_to_pattern("в связи с тем, что"), re.IGNORECASE)
        self.assertIsNotNone(pat.search("В связи с тем, что я заболел"))
        self.assertIsNotNone(pat.search("в связи с тем что я заболел"))
        pat_yo = re.compile(phrase_to_pattern("на сегодняшний день"), re.IGNORECASE)
        self.assertIsNotNone(pat_yo.search("НА СЕГОДНЯШНИЙ ДЕНЬ"))
        self.assertIsNone(pat.search("в связи с этим"))

    def test_find_dictionary_matches_prefers_longest(self):
        text = "Как бы то ни было, всё готово."
        matches = find_dictionary_matches(text)
        found = [m.entry.phrase for m in matches]
        self.assertIn("как бы то ни было", found)
        self.assertNotIn("как бы", found)

    def test_matches_do_not_overlap(self):
        text = "В целях осуществления вышеуказанных мероприятий в установленном порядке необходимо произвести проверку."
        matches = find_dictionary_matches(text)
        self.assertGreaterEqual(len(matches), 4)
        ordered = sorted(matches, key=lambda m: m.start)
        for prev, nxt in zip(ordered, ordered[1:]):
            self.assertLessEqual(prev.end, nxt.start)

    def test_yo_variants_match(self):
        report = analyze_rules("В соответствии с вышеизложенным, учитывая вышеизложенное.")
        rules = {i.rule for i in report.issues}
        self.assertIn("officialese.в соответствии с вышеизложенным", rules)


class RuleAnalysisTests(unittest.TestCase):
    def test_clean_text_has_zero_index(self):
        report = analyze_rules("Привет! Скинь, пожалуйста, конспект по истории.")
        self.assertEqual(report.index, 0)
        self.assertEqual(report.level, 0)
        self.assertEqual(report.issues, [])
        self.assertEqual(report.sentence_count, 2)

    def test_empty_text(self):
        report = analyze_rules("")
        self.assertEqual(report.index, 0)
        self.assertEqual(report.level, 0)
        self.assertEqual(report.word_count, 0)
        self.assertEqual(report.sentences, [])

    def test_single_officialese_gives_medium_level(self):
        report = analyze_rules("В связи с тем, что я заболел, не смогу прийти.")
        self.assertEqual(report.level, 1)
        self.assertGreaterEqual(report.index, INDEX_MEDIUM_MIN)
        self.assertLess(report.index, INDEX_HIGH_MIN)
        rules = {i.rule for i in report.issues}
        self.assertIn("officialese.в связи с тем, что", rules)

    def test_heavy_text_gives_high_level_capped_at_100(self):
        report = analyze_rules(
            "В целях осуществления вышеуказанных мероприятий в установленном порядке "
            "необходимо произвести проверку."
        )
        self.assertEqual(report.level, 2)
        self.assertEqual(report.index, 100)
        self.assertLessEqual(score_rule_text(report.text), 100)

    def test_issue_points_and_offsets(self):
        text = "Прошу вас прислать отчёт."
        report = analyze_rules(text)
        self.assertEqual(len(report.issues), 1)
        issue = report.issues[0]
        self.assertEqual(issue.rule, "officialese.прошу вас")
        self.assertEqual(text[issue.start : issue.end], "Прошу вас")
        self.assertEqual(issue.phrase, "Прошу вас")
        self.assertEqual(issue.sentence_index, 0)
        self.assertAlmostEqual(issue.points, 20 * 0.9, places=3)
        self.assertEqual(report.index, round(issue.points))

    def test_pleonasm_and_filler(self):
        report = analyze_rules("Он на самом деле вернулся обратно в офис.")
        rules = {i.rule for i in report.issues}
        self.assertIn("pleonasm.вернулся обратно", rules)
        self.assertIn("filler.на самом деле", rules)
        self.assertEqual(report.level, 1)

    def test_repetition_adjacent_detected(self):
        report = analyze_rules("Он очень очень долго ждал.")
        rules = {i.rule for i in report.issues}
        self.assertIn("repetition.adjacent", rules)
        self.assertTrue(any(i.category == "repetition" for i in report.issues))

    def test_repetition_of_content_word(self):
        text = (
            "Проверка показала, что проверка документов прошла успешно, "
            "а проверка отчётов ещё продолжается."
        )
        report = analyze_rules(text)
        self.assertTrue(any(i.category == "repetition" for i in report.issues))

    def test_long_sentence_but_low_index(self):
        text = (
            "Я подготовил план на неделю: в понедельник встреча с куратором, "
            "во вторник семинар, в среду сдаём отчёт, в четверг консультация, "
            "а в пятницу можно спокойно заняться дипломом."
        )
        report = analyze_rules(text)
        self.assertIn("complexity.long_sentence", {i.rule for i in report.issues})
        self.assertEqual(report.level, 0)
        self.assertLessEqual(report.index, 17)

    def test_long_words_detected(self):
        text = "Вышеуказанный документ регламентирует взаимодействие подразделений."
        report = analyze_rules(text)
        self.assertIn("complexity.long_words", {i.rule for i in report.issues})

    def test_passive_construction_detected(self):
        text = "Проверка проводится ежедневно, а отчёт осуществляется вовремя."
        report = analyze_rules(text)
        rules = {i.rule for i in report.issues}
        self.assertIn("passive.standard", rules)
        self.assertIn("officialese.osushchestvlyat", rules)
        self.assertTrue(any(i.category == "passive" for i in report.issues))

    def test_sentence_levels_and_indices(self):
        text = (
            "Привет! В связи с тем, что я заболел, не смогу прийти. "
            "В целях осуществления вышеуказанных мероприятий в установленном порядке "
            "необходимо произвести проверку."
        )
        report = analyze_rules(text)
        self.assertEqual([s.level for s in report.sentences], [0, 1, 2])
        self.assertEqual(report.level, 2)
        for s in report.sentences:
            self.assertEqual(s.level, level_from_index(s.index))
            self.assertTrue(0 <= s.index <= 100)
            self.assertEqual(text[s.start : s.end], s.text)

    def test_phrase_with_comma_variants(self):
        for text in ["Следует отметить, что всё готово.", "Следует отметить что всё готово."]:
            report = analyze_rules(text)
            self.assertIn("officialese.следует отметить, что", {i.rule for i in report.issues})

    def test_analyze_sentence_rules_matches_single_sentence(self):
        sentence = "В целях осуществления проверки необходимо произвести проверку."
        result = analyze_sentence_rules(sentence, sentence_index=0, offset=5)
        self.assertEqual(result.sentence_index, 0)
        self.assertEqual(result.start, 5)
        self.assertTrue(all(i.start >= 5 for i in result.issues))
        self.assertEqual(result.level, level_from_index(result.index))


if __name__ == "__main__":
    unittest.main()
