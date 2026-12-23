# -*- coding: utf-8 -*-
"""Тесты Gradio-приложения (пропускаются, если gradio не установлен)."""

import importlib.util
import sys
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

HAS_GRADIO = importlib.util.find_spec("gradio") is not None

HEAVY_TEXT = (
    "В целях осуществления вышеуказанных мероприятий в установленном порядке "
    "необходимо произвести проверку."
)


@unittest.skipUnless(HAS_GRADIO, "gradio не установлен")
class GradioAppTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import app

        cls.app = app
        cls.demo = app.build_demo()

    def test_build_demo_returns_blocks(self):
        import gradio as gr

        self.assertIsInstance(self.demo, gr.Blocks)
        self.assertEqual(self.app.DEFAULT_MODE_LABEL, self.app.MODE_LABELS[0])
        self.assertEqual(len(self.app.MODE_LABELS), 4)

    def test_run_analysis_ui_returns_six_outputs(self):
        outputs = self.app.run_analysis_ui(HEAVY_TEXT, "Только правила (индекс по словарю)", False)
        self.assertEqual(len(outputs), 6)
        highlight, summary, recommendations, table, simplified_md, comparison = outputs
        self.assertIn('data-level="2"', highlight)
        self.assertIn(">100<", summary)
        self.assertIn("Высокая", summary)
        self.assertIn("Канцеляризм", recommendations)
        self.assertEqual(len(table), 1)
        self.assertIn("Для выполнения", simplified_md)
        self.assertIn("Индекс «душности»", comparison)
        self.assertIn("Проверка сохранения смысла пройдена", comparison)

    def test_run_analysis_ui_empty_text(self):
        outputs = self.app.run_analysis_ui("   ", self.app.DEFAULT_MODE_LABEL, False)
        self.assertEqual(len(outputs), 6)
        highlight, summary, recommendations, table, simplified_md, comparison = outputs
        self.assertIn("ad-empty", highlight)
        self.assertIn("ad-empty", summary)
        self.assertIn("Рекомендации появятся", recommendations)
        self.assertEqual(len(table), 0)
        self.assertIn("Здесь появится", simplified_md)
        self.assertIn("ad-empty", comparison)

    def test_run_analysis_ui_escapes_html(self):
        outputs = self.app.run_analysis_ui(
            "<script>alert(1)</script> Привет! В связи с тем, что <b>я</b> заболел, не смогу прийти.",
            "Только правила (индекс по словарю)",
            False,
        )
        highlight, summary, recommendations, table, simplified_md, comparison = outputs
        self.assertNotIn("<script>", highlight)
        self.assertIn("&lt;script&gt;", highlight)
        self.assertNotIn("<b>я</b>", highlight)
        self.assertNotIn("<script>", comparison)

    def test_run_analysis_ui_falls_back_to_rules_with_warning(self):
        real_get = self.app.get_default_analyzer

        def fake_get(mode):
            if mode == "rules":
                return real_get("rules")
            raise RuntimeError("движок недоступен")

        with mock.patch.object(self.app, "get_default_analyzer", side_effect=fake_get):
            outputs = self.app.run_analysis_ui("Привет!", self.app.DEFAULT_MODE_LABEL, False)
        summary = outputs[1]
        self.assertIn("недоступен", summary)
        self.assertIn("Используется анализ по правилам", summary)
        self.assertIn("ad-summary", summary)
        self.assertEqual(outputs[0].count('class="ad-sentence'), 1)

    def test_clear_ui_returns_empty_state(self):
        outputs = self.app.clear_ui()
        self.assertEqual(len(outputs), 7)
        self.assertEqual(outputs[0], "")
        self.assertIn("ad-empty", outputs[1])
        self.assertIn("ad-empty", outputs[2])
        self.assertEqual(len(outputs[4]), 0)

    def test_all_examples_work_in_ui(self):
        for example in self.app.UI_EXAMPLES:
            with self.subTest(title=example["title"]):
                outputs = self.app.run_analysis_ui(
                    example["text"], "Только правила (индекс по словарю)", False
                )
                self.assertEqual(len(outputs), 6)
                self.assertIn("ad-highlight", outputs[0])
                self.assertIn("ad-summary", outputs[1])
                self.assertGreaterEqual(len(outputs[3]), 1)


if __name__ == "__main__":
    unittest.main()
