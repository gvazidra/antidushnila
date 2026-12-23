# -*- coding: utf-8 -*-
"""Тесты командной строки ``python -m antidushnila``."""

import io
import json
import sys
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from antidushnila import cli  # noqa: E402
from antidushnila.simplify import simplify_text  # noqa: E402
from antidushnila.analyzer import Analyzer  # noqa: E402

HEAVY_TEXT = (
    "В целях осуществления вышеуказанных мероприятий в установленном порядке "
    "необходимо произвести проверку."
)


def run_cli(argv):
    stdout, stderr = io.StringIO(), io.StringIO()
    with redirect_stdout(stdout), redirect_stderr(stderr):
        code = cli.main(argv)
    return code, stdout.getvalue(), stderr.getvalue()


class FormatTests(unittest.TestCase):
    def test_format_analysis_text(self):
        analyzer = Analyzer(engine="rules")
        result = analyzer.analyze(
            "Добрый день! В связи с тем, что я заболел, не смогу прийти. Прошу перенести занятие."
        )
        text = cli.format_analysis_text(result)
        self.assertIn("Индекс «душности»:", text)
        self.assertIn("Средняя перегруженность (класс 1)", text)
        self.assertIn("Предложения:", text)
        self.assertIn("[1 · Средняя · индекс 26]", text)
        self.assertIn("Рекомендации:", text)
        self.assertIn("Канцеляризм", text)

    def test_format_analysis_text_without_issues(self):
        analyzer = Analyzer(engine="rules")
        text = cli.format_analysis_text(analyzer.analyze("Привет! Как дела?"))
        self.assertIn("Замечаний нет", text)
        self.assertNotIn("Рекомендации:", text)

    def test_format_simplification_text(self):
        analyzer = Analyzer(engine="rules")
        sim = simplify_text(HEAVY_TEXT, analyzer=analyzer, use_paraphraser=False)
        text = cli.format_simplification_text(sim)
        self.assertIn("Упрощённый текст:", text)
        self.assertIn("Для выполнения", text)
        self.assertIn("Индекс: 100 → 0", text)
        self.assertIn("Что изменено:", text)
        self.assertIn("→", text)
        self.assertIn("Проверка смысла пройдена", text)

    def test_format_simplification_warnings(self):
        analyzer = Analyzer(engine="rules")
        sim = simplify_text("Привет! Как дела?", analyzer=analyzer, use_paraphraser=False)
        text = cli.format_simplification_text(sim)
        self.assertIn("⚠️", text)
        self.assertIn("Текст уже достаточно простой", text)


class CliCommandTests(unittest.TestCase):
    def test_analyze_json(self):
        code, out, err = run_cli(["analyze", HEAVY_TEXT, "--mode", "rules", "--json"])
        self.assertEqual(code, 0, err)
        payload = json.loads(out)
        self.assertEqual(payload["index"], 100)
        self.assertEqual(payload["level"], 2)
        self.assertEqual(payload["level_label"], "Высокая")
        self.assertEqual(payload["engine"], "rules")
        self.assertEqual(len(payload["sentences"]), 1)
        self.assertTrue(payload["recommendations"])

    def test_analyze_text(self):
        code, out, err = run_cli(["analyze", "Привет!", "--mode", "rules"])
        self.assertEqual(code, 0, err)
        self.assertIn("Индекс «душности»: 0/100", out)
        self.assertIn("Низкая перегруженность (класс 0)", out)

    def test_simplify_json(self):
        code, out, err = run_cli(
            ["simplify", "В связи с тем, что я заболел, не смогу прийти.", "--mode", "rules", "--json"]
        )
        self.assertEqual(code, 0, err)
        payload = json.loads(out)
        self.assertEqual(payload["original_index"], 26)
        self.assertEqual(payload["simplified_index"], 0)
        self.assertIn("Так как я заболел", payload["simplified"])
        self.assertTrue(payload["checks"]["negations_preserved"])
        self.assertIsInstance(payload["changes"], list)
        self.assertEqual(payload["original_level_label"], "Средняя")
        self.assertEqual(payload["simplified_level_label"], "Низкая")

    def test_full_command(self):
        code, out, err = run_cli(["full", HEAVY_TEXT, "--mode", "rules"])
        self.assertEqual(code, 0, err)
        self.assertIn("Индекс «душности»: 100/100", out)
        self.assertIn("Упрощённый текст:", out)
        self.assertIn("=" * 60, out)

    def test_full_command_json(self):
        code, out, err = run_cli(["full", "Данный вопрос является важным.", "--mode", "rules", "--json"])
        self.assertEqual(code, 0, err)
        payload = json.loads(out)
        self.assertIn("analysis", payload)
        self.assertIn("simplification", payload)
        self.assertEqual(payload["analysis"]["level"], 1)

    def test_sentences_command(self):
        code, out, err = run_cli(["sentences", "Привет! Как дела? Всё хорошо."])
        self.assertEqual(code, 0, err)
        self.assertEqual(out.strip().splitlines(), ["1. Привет!", "2. Как дела?", "3. Всё хорошо."])
        code, out_json, _ = run_cli(["sentences", "Привет! Как дела?", "--json"])
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(out_json), ["Привет!", "Как дела?"])

    def test_stdin_input(self):
        with mock.patch("sys.stdin", io.StringIO("В связи с тем, что я заболел, не смогу прийти.")):
            code, out, err = run_cli(["analyze", "--mode", "rules", "--json"])
        self.assertEqual(code, 0, err)
        payload = json.loads(out)
        self.assertEqual(payload["level"], 1)
        self.assertEqual(payload["index"], 26)

    def test_empty_text_returns_error(self):
        code, out, err = run_cli(["analyze", "   ", "--mode", "rules"])
        self.assertEqual(code, 2)
        self.assertIn("пустой текст", err)
        self.assertEqual(out, "")

    def test_missing_text_without_stdin_returns_error(self):
        class TtyStdin(io.StringIO):
            def isatty(self):
                return True

        with mock.patch("sys.stdin", TtyStdin()):
            code, out, err = run_cli(["simplify", "--mode", "rules"])
        self.assertEqual(code, 2)
        self.assertIn("пустой текст", err)

    def test_parser_help(self):
        parser = cli.build_parser()
        help_text = parser.format_help()
        self.assertIn("analyze", help_text)
        self.assertIn("simplify", help_text)
        self.assertIn("full", help_text)
        self.assertIn("sentences", help_text)

    def test_unknown_mode_rejected(self):
        with self.assertRaises(SystemExit):
            run_cli(["analyze", "Привет", "--mode", "unknown"])


if __name__ == "__main__":
    unittest.main()
