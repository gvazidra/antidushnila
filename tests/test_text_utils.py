# -*- coding: utf-8 -*-
"""Тесты базовых утилит обработки русского текста."""

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from antidushnila.text_utils import (  # noqa: E402
    contains_pii,
    content_words,
    extract_negations,
    extract_numbers,
    extract_proper_nouns,
    normalize_for_match,
    normalize_space,
    reconstruct_from_spans,
    scrub_pii,
    split_sentence_spans,
    split_sentences,
    stem,
    text_overlap_ratio,
    word_count,
    words,
)


class TextUtilsTests(unittest.TestCase):
    def test_words_and_word_count(self):
        text = "Привет, мир! Это тест-драйв на 2 часа."
        self.assertEqual(
            words(text), ["Привет", "мир", "Это", "тест-драйв", "на", "2", "часа"]
        )
        self.assertEqual(word_count(text), 7)
        self.assertEqual(word_count(""), 0)
        self.assertEqual(word_count("   ...  "), 0)

    def test_split_sentences_basic(self):
        text = "Привет! Как дела? Всё хорошо… Отлично."
        self.assertEqual(
            split_sentences(text),
            ["Привет!", "Как дела?", "Всё хорошо…", "Отлично."],
        )

    def test_split_sentences_keeps_quotes_and_abbreviations(self):
        text = "Он сказал: «Привет!» И ушёл. См. рис. 5. Там всё нарисовано."
        parts = split_sentences(text)
        self.assertEqual(parts[0], "Он сказал: «Привет!»")
        self.assertEqual(parts[1], "И ушёл.")
        # «рис.» — сокращение, поэтому предложение не заканчивается на нём
        self.assertEqual(parts[2], "См. рис. 5.")
        self.assertEqual(parts[3], "Там всё нарисовано.")

    def test_split_sentences_empty_and_spans_reconstruct(self):
        self.assertEqual(split_sentences(""), [])
        self.assertEqual(split_sentences("   \n\t "), [])
        text = "Привет!  Как дела?\n\nОтлично."
        spans = split_sentence_spans(text)
        self.assertEqual(len(spans), 3)
        self.assertEqual(reconstruct_from_spans(text, spans), text)
        self.assertEqual(text_overlap_ratio("", "что угодно"), 1.0)

    def test_split_sentences_initials(self):
        text = "А. С. Пушкин родился в Москве. Он написал много книг."
        parts = split_sentences(text)
        self.assertEqual(parts, ["А. С. Пушкин родился в Москве.", "Он написал много книг."])

    def test_negation_start_does_not_break_sentence(self):
        # Предложение после точки с маленькой буквы не считаем новым
        text = "Мы пришли. потом ушли."
        self.assertEqual(len(split_sentences(text)), 1)

    def test_normalize_space_and_match(self):
        self.assertEqual(normalize_space("  Привет\u00a0\u200b мир!  "), "Привет мир!")
        self.assertEqual(normalize_for_match("  Ёжик   в ТУМАНЕ! "), "ежик в тумане")

    def test_stem_and_content_words(self):
        self.assertEqual(stem("проверки"), stem("проверка"))
        self.assertEqual(stem("документов"), stem("документы"))
        content = content_words("В целях осуществления проверки документов")
        self.assertNotIn("в", content)
        self.assertTrue(all(len(w) >= 3 for w in content))
        self.assertGreater(text_overlap_ratio("проверка документов", "проверку документов"), 0.9)

    def test_pii_detection_and_scrubbing(self):
        text = "Пишите на test@example.com, ссылка https://example.com/x, тел. +7 999 123-45-67."
        self.assertTrue(contains_pii(text))
        scrubbed = scrub_pii(text)
        self.assertNotIn("test@example.com", scrubbed)
        self.assertNotIn("https://example.com/x", scrubbed)
        self.assertNotIn("999", scrubbed)
        self.assertIn("[EMAIL]", scrubbed)
        self.assertIn("[URL]", scrubbed)
        self.assertIn("[PHONE]", scrubbed)
        self.assertFalse(contains_pii("Обычный текст без персональных данных."))
        self.assertEqual(scrub_pii(""), "")

    def test_extract_facts(self):
        text = "15 мая Иван Петров сдаст проект в 18:30, но не получит зачёт."
        self.assertEqual(extract_numbers(text), ["15", "18:30"])
        self.assertEqual(extract_proper_nouns(text), ["Иван", "Петров"])
        self.assertEqual(extract_negations(text), ["не"])
        self.assertEqual(extract_negations("Никогда ничего не говорил"), ["никогда", "ничего", "не"])
        # Первое слово предложения не считается именем собственным
        self.assertEqual(extract_proper_nouns("Москва — столица России."), ["России"])
        # Полностью заглавные аббревиатуры внутри предложения сохраняются
        self.assertIn("МГУ", extract_proper_nouns("Он учится в МГУ."))

    def test_sentence_splitting_is_linear_on_long_text(self):
        import time

        text = "Мы купили хлеб и т. д. Потом пошли домой. Всё было хорошо! " * 1500
        started = time.perf_counter()
        spans = split_sentence_spans(text)
        elapsed = time.perf_counter() - started
        self.assertEqual(len(spans), 4500)
        # Раньше поиск цепочек сокращений шёл по всему префиксу (квадратично)
        self.assertLess(elapsed, 2.0)


if __name__ == "__main__":
    unittest.main()
