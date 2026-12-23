# -*- coding: utf-8 -*-
"""Тесты логики отображения: подсветка HTML, экранирование, сравнение версий."""

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

from antidushnila.analyzer import Analyzer  # noqa: E402
from antidushnila.simplify import simplify_text  # noqa: E402
from antidushnila.ui_logic import (  # noqa: E402
    LEVEL_BACKGROUNDS,
    LEVEL_BORDERS,
    UI_EXAMPLES,
    analyze_for_ui,
    comparison_html,
    highlight_sentences_html,
    recommendations_html,
    recommendations_markdown,
    sentences_dataframe,
    simplified_markdown,
    summary_html,
)

HEAVY_TEXT = (
    "В целях осуществления вышеуказанных мероприятий в установленном порядке "
    "необходимо произвести проверку."
)
MULTI_TEXT = (
    "Привет! В связи с тем, что я заболел, не смогу прийти. "
    "В соответствии с вышеизложенным, в связи с тем, что вы не предоставили документы, "
    "мы вынуждены сообщить, что дальнейшее рассмотрение данного вопроса является "
    "нецелесообразным."
)


class HighlightTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.analyzer = Analyzer(engine="rules")

    def test_empty_state(self):
        html = highlight_sentences_html(None)
        self.assertIn("ad-empty", html)
        empty_result = self.analyzer.analyze("")
        self.assertIn("ad-empty", highlight_sentences_html(empty_result))
        custom = highlight_sentences_html(None, empty_message="<Нет текста>")
        self.assertIn("&lt;Нет текста&gt;", custom)
        self.assertNotIn("<Нет текста>", custom)

    def test_returns_html_with_sentence_spans(self):
        result = self.analyzer.analyze(MULTI_TEXT)
        html = highlight_sentences_html(result)
        self.assertEqual(html.count('class="ad-sentence'), 3)
        self.assertIn('data-level="0"', html)
        self.assertIn('data-level="1"', html)
        self.assertIn('data-level="2"', html)
        # Уровни идут в порядке предложений
        self.assertLess(html.index('data-level="0"'), html.index('data-level="1"'))
        self.assertLess(html.index('data-level="1"'), html.index('data-level="2"'))
        # Цвета уровней
        self.assertIn(LEVEL_BORDERS[0], html)
        self.assertIn(LEVEL_BORDERS[1], html)
        self.assertIn(LEVEL_BORDERS[2], html)
        self.assertIn(LEVEL_BACKGROUNDS[2], html)
        # Текст предложений присутствует
        self.assertIn("Привет!", html)
        self.assertIn("не смогу прийти", html)
        # Подсказка содержит индекс и уровень
        self.assertIn("индекс", html)
        self.assertIn("уровень «Высокая»", html)

    def test_html_is_escaped(self):
        text = 'В связи с тем, что <script>alert("xss")</script> и <b>Иван</b> заболели, не смогу прийти.'
        result = self.analyzer.analyze(text)
        html = highlight_sentences_html(result)
        self.assertNotIn("<script>", html)
        self.assertNotIn("<b>", html)
        self.assertIn("&lt;script&gt;alert(&quot;xss&quot;)&lt;/script&gt;", html)
        self.assertIn("&lt;b&gt;Иван&lt;/b&gt;", html)

    def test_full_text_is_preserved_without_spans(self):
        # Если предложений нет, но текст есть — он всё равно экранируется и выводится
        result = self.analyzer.analyze("Просто текст")
        html = highlight_sentences_html(result)
        self.assertIn("Просто текст", html)
        self.assertIn("ad-sentence", html)

    def test_empty_result_with_text_placeholder(self):
        fake = SimpleNamespace(text="", sentences=[])
        html = highlight_sentences_html(fake)
        self.assertIn("ad-empty", html)


class SummaryAndRecommendationsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.analyzer = Analyzer(engine="rules")

    def test_summary_html(self):
        result = self.analyzer.analyze(HEAVY_TEXT)
        html = summary_html(result)
        self.assertIn(">100<", html)
        self.assertIn("Высокая", html)
        self.assertIn("класс 2", html)
        self.assertIn("индекс из 100", html)
        self.assertIn("Движок: Правила (без нейросети)", html)
        self.assertIn("Вероятности классов", html)
        self.assertIn("80.0%", html)  # вероятность класса 2 по профилю правил

    def test_summary_empty(self):
        self.assertIn("ad-empty", summary_html(None))
        self.assertIn("ad-empty", summary_html(self.analyzer.analyze("")))

    def test_recommendations_html_and_escaping(self):
        result = self.analyzer.analyze(
            "В связи с тем, что я заболел, не смогу прийти. Прошу перенести занятие."
        )
        html = recommendations_html(result)
        self.assertIn("В связи с тем, что", html)
        self.assertIn("<ol", html)
        fake = SimpleNamespace(text="Есть текст", recommendations=['<script>alert("x")</script>', "Обычная рекомендация"])
        escaped = recommendations_html(fake)
        self.assertNotIn("<script>", escaped)
        self.assertIn("&lt;script&gt;alert(&quot;x&quot;)&lt;/script&gt;", escaped)
        self.assertIn("Обычная рекомендация", escaped)

    def test_recommendations_empty_and_clean(self):
        self.assertIn("Рекомендации появятся", recommendations_html(None))
        clean = self.analyzer.analyze("Привет! Как дела?")
        html = recommendations_html(clean)
        self.assertIn("Существенных замечаний нет", html)
        self.assertIn("Существенных замечаний нет", recommendations_markdown(clean))
        self.assertEqual(recommendations_markdown(None), "")

    def test_recommendations_markdown_numbering(self):
        result = self.analyzer.analyze(HEAVY_TEXT)
        md = recommendations_markdown(result)
        lines = md.splitlines()
        self.assertGreaterEqual(len(lines), 4)
        self.assertTrue(lines[0].startswith("1. "))
        self.assertTrue(lines[1].startswith("2. "))

    def test_sentences_dataframe(self):
        empty = sentences_dataframe(None)
        self.assertEqual(list(empty.columns), ["№", "Предложение", "Слов", "Индекс", "Уровень", "Замечания"])
        self.assertEqual(len(empty), 0)

        result = self.analyzer.analyze(MULTI_TEXT)
        df = sentences_dataframe(result)
        self.assertIsInstance(df, pd.DataFrame)
        self.assertEqual(len(df), 3)
        self.assertEqual(list(df["№"]), [1, 2, 3])
        self.assertEqual(df.iloc[0]["Уровень"], "Низкая (0)")
        self.assertEqual(df.iloc[1]["Уровень"], "Средняя (1)")
        self.assertEqual(df.iloc[2]["Уровень"], "Высокая (2)")
        self.assertIn("Канцеляризм", df.iloc[2]["Замечания"])
        self.assertEqual(df.iloc[0]["Замечания"], "")
        self.assertEqual(list(df.columns), ["№", "Предложение", "Слов", "Индекс", "Уровень", "Замечания"])


class ComparisonTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.analyzer = Analyzer(engine="rules")

    def test_comparison_for_heavy_text(self):
        sim = simplify_text(HEAVY_TEXT, analyzer=self.analyzer, use_paraphraser=False)
        html = comparison_html(sim)
        self.assertIn("Индекс «душности»", html)
        self.assertIn("100 (Высокая)", html)
        self.assertIn("0 (Низкая)", html)
        self.assertIn("Что изменено", html)
        self.assertIn("В целях", html)
        self.assertIn(">Для<", html)
        self.assertIn("Проверка сохранения смысла пройдена", html)
        self.assertIn("ad-comparison-table", html)

    def test_comparison_for_clean_text_and_removal(self):
        clean = simplify_text("Привет! Как дела?", analyzer=self.analyzer, use_paraphraser=False)
        html = comparison_html(clean)
        self.assertIn("Автоматических замен не", html)
        self.assertIn("без изменений", html)

        removal = simplify_text("На самом деле, всё готово.", analyzer=self.analyzer, use_paraphraser=False)
        html2 = comparison_html(removal)
        self.assertIn("(удалено)", html2)

    def test_comparison_escapes_text(self):
        sim = simplify_text(
            "В связи с тем, что <script>alert(1)</script> заболел, не смогу прийти.",
            analyzer=self.analyzer,
            use_paraphraser=False,
        )
        html = comparison_html(sim)
        # Исходный/упрощённый текст в таблицу не попадает, но и в ней не должно
        # быть неэкранированных тегов; замены экранируются.
        self.assertNotIn("<script>", html)
        fake = SimpleNamespace(
            original="Текст",
            simplified="Текст",
            original_index=0,
            simplified_index=0,
            original_level=0,
            simplified_level=0,
            index_delta=0,
            original_words=1,
            simplified_words=1,
            word_delta=0,
            reduction_percent=0.0,
            changes=[SimpleNamespace(rule="x", title="<b>", before="<script>", after="</script>")],
            warnings=[],
            checks={},
        )
        escaped = comparison_html(fake)
        self.assertNotIn("<script>", escaped)
        self.assertNotIn("<b>", escaped)
        self.assertIn("&lt;script&gt;", escaped)
        self.assertIn("&lt;/script&gt;", escaped)

    def test_comparison_empty(self):
        self.assertIn("ad-empty", comparison_html(None))

    def test_comparison_warnings_are_escaped(self):
        fake = SimpleNamespace(
            original="Текст",
            simplified="Текст",
            original_index=0,
            simplified_index=0,
            original_level=0,
            simplified_level=0,
            index_delta=0,
            original_words=1,
            simplified_words=1,
            word_delta=0,
            reduction_percent=0.0,
            changes=[],
            warnings=['<img src=x onerror="alert(1)">'],
            checks={},
        )
        html = comparison_html(fake)
        self.assertNotIn("<img", html)
        self.assertIn("&lt;img src=x onerror=&quot;alert(1)&quot;&gt;", html)

    def test_simplified_markdown(self):
        self.assertIn("Здесь появится", simplified_markdown(None))
        clean = simplify_text("Привет! Как дела?", analyzer=self.analyzer, use_paraphraser=False)
        self.assertIn("Упрощение не требуется", simplified_markdown(clean))
        heavy = simplify_text(HEAVY_TEXT, analyzer=self.analyzer, use_paraphraser=False)
        md = simplified_markdown(heavy)
        self.assertIn("**Индекс:** 100 → 0", md)
        self.assertIn("−", md)  # сокращение объёма отображается как уменьшение
        self.assertIn("Для выполнения", md)

    def test_simplified_markdown_keeps_line_breaks(self):
        sim = simplify_text(
            "Первая строка с целью проверки.\nВторая строка.\n\nНовый абзац.",
            analyzer=self.analyzer,
            use_paraphraser=False,
        )
        md = simplified_markdown(sim)
        self.assertIn("Первая строка для проверки.  \nВторая строка.\n\nНовый абзац.", md)


class AnalyzeForUiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.analyzer = Analyzer(engine="rules")

    def test_full_payload(self):
        payload = analyze_for_ui(MULTI_TEXT, analyzer=self.analyzer)
        expected_keys = {
            "text",
            "result",
            "simplification",
            "highlight_html",
            "summary_html",
            "recommendations_html",
            "recommendations_markdown",
            "sentences_df",
            "simplified_markdown",
            "comparison_html",
        }
        self.assertEqual(set(payload), expected_keys)
        self.assertEqual(payload["text"], MULTI_TEXT)
        self.assertEqual(payload["result"].level, 2)
        self.assertIsInstance(payload["sentences_df"], pd.DataFrame)
        self.assertEqual(len(payload["sentences_df"]), 3)
        self.assertIn("**Индекс:**", payload["simplified_markdown"])
        self.assertIn(payload["simplification"].simplified, payload["simplified_markdown"])
        for key in ("highlight_html", "summary_html", "recommendations_html", "comparison_html"):
            self.assertIsInstance(payload[key], str)
            self.assertGreater(len(payload[key]), 50)

    def test_empty_text_payload(self):
        payload = analyze_for_ui("   ", analyzer=self.analyzer)
        self.assertEqual(payload["text"], "")
        self.assertIn("ad-empty", payload["highlight_html"])
        self.assertIn("ad-empty", payload["summary_html"])
        self.assertEqual(len(payload["sentences_df"]), 0)
        self.assertIn("Здесь появится", payload["simplified_markdown"])
        self.assertIn("ad-empty", payload["comparison_html"])

    def test_text_is_stripped(self):
        payload = analyze_for_ui("  Привет! Как дела?  ", analyzer=self.analyzer)
        self.assertEqual(payload["text"], "Привет! Как дела?")
        self.assertEqual(payload["result"].level, 0)

    def test_ui_examples_cover_all_levels(self):
        self.assertGreaterEqual(len(UI_EXAMPLES), 6)
        levels = set()
        for example in UI_EXAMPLES:
            self.assertTrue(example["title"])
            self.assertTrue(example["text"])
            result = self.analyzer.analyze(example["text"])
            levels.add(result.level)
            payload = analyze_for_ui(example["text"], analyzer=self.analyzer)
            self.assertGreater(len(payload["highlight_html"]), 50)
        self.assertEqual(levels, {0, 1, 2})

    def test_ui_examples_are_unique(self):
        texts = [ex["text"] for ex in UI_EXAMPLES]
        self.assertEqual(len(texts), len(set(texts)))


if __name__ == "__main__":
    unittest.main()
