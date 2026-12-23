# -*- coding: utf-8 -*-
"""Тесты загрузки файлов .txt/.docx, подсветки формулировок и справки."""

import io
import json
import re
import sys
import tempfile
import unittest
import zipfile
from contextlib import redirect_stderr, redirect_stdout
from html import unescape
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import app  # noqa: E402
from antidushnila import cli  # noqa: E402
from antidushnila.analyzer import Analyzer  # noqa: E402
from antidushnila.files import (  # noqa: E402
    FileLoadError,
    decode_text_bytes,
    extract_docx_bytes,
    extract_text_from_bytes,
    extract_text_from_path,
    extract_txt_bytes,
    load_uploaded_file,
)
from antidushnila.ui_logic import (  # noqa: E402
    highlight_sentences_html,
    methodology_html,
)

HEAVY_TEXT = (
    "В целях осуществления вышеуказанных мероприятий в установленном порядке "
    "необходимо произвести проверку."
)
RULES_LABEL = "Только правила (индекс по словарю)"
W_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"


def make_docx_bytes(paragraphs):
    """Собрать минимальный корректный .docx из списка абзацев (или XML-строк)."""
    body = []
    for item in paragraphs:
        if isinstance(item, tuple) and item[0] == "table":
            cells = "".join(
                f"<w:tc><w:p><w:r><w:t>{cell}</w:t></w:r></w:p></w:tc>"
                for cell in item[1]
            )
            body.append(f"<w:tbl><w:tr>{cells}</w:tr></w:tbl>")
        else:
            body.append(f"<w:p><w:r><w:t>{item}</w:t></w:r></w:p>")
    document = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        f'<w:document xmlns:w="{W_NS}"><w:body>{"".join(body)}</w:body></w:document>'
    )
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("word/document.xml", document)
    return buffer.getvalue()


class TxtLoadingTests(unittest.TestCase):
    def test_utf8_and_bom(self):
        self.assertEqual(extract_txt_bytes("Привет, мир!".encode("utf-8")), "Привет, мир!")
        self.assertEqual(
            extract_txt_bytes("\ufeffПривет!".encode("utf-8")), "Привет!"
        )

    def test_cp1251(self):
        self.assertEqual(
            extract_txt_bytes("В целях проверки".encode("cp1251")), "В целях проверки"
        )

    def test_utf16_with_and_without_bom(self):
        text = "Привет, UTF-16!"
        self.assertEqual(extract_txt_bytes(text.encode("utf-16")), text)
        self.assertEqual(extract_txt_bytes(text.encode("utf-16-le")), text)
        self.assertEqual(extract_txt_bytes(text.encode("utf-16-be")), text)

    def test_newlines_and_whitespace_normalized(self):
        raw = "  Первая строка.  \r\n\r\n\r\n\r\nВторая строка.  \r\n"
        self.assertEqual(extract_txt_bytes(raw.encode("utf-8")), "Первая строка.\n\nВторая строка.")

    def test_decode_text_bytes_never_crashes(self):
        self.assertIsInstance(decode_text_bytes(b"\xff\xfe\xfd"), str)


class DocxLoadingTests(unittest.TestCase):
    def test_paragraphs_and_table(self):
        data = make_docx_bytes(
            ["Первый абзац.", "В целях проверки.", ("table", ["Ячейка 1", "Ячейка 2"])]
        )
        text = extract_docx_bytes(data)
        self.assertEqual(text, "Первый абзац.\nВ целях проверки.\nЯчейка 1\nЯчейка 2")

    def test_tabs_and_line_breaks(self):
        document = (
            '<?xml version="1.0" encoding="UTF-8"?>'
            f'<w:document xmlns:w="{W_NS}"><w:body><w:p>'
            "<w:r><w:t>Раз</w:t><w:tab/><w:t>два</w:t><w:br/><w:t>три</w:t></w:r>"
            "</w:p></w:body></w:document>"
        )
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w") as archive:
            archive.writestr("word/document.xml", document)
        self.assertEqual(extract_docx_bytes(buffer.getvalue()), "Раз\tдва\nтри")

    def test_invalid_docx_raises_file_load_error(self):
        with self.assertRaises(FileLoadError) as ctx:
            extract_docx_bytes(b"not a zip")
        self.assertIn(".docx", str(ctx.exception))
        self.assertIsInstance(ctx.exception, ValueError)

    def test_docx_without_document_xml(self):
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w") as archive:
            archive.writestr("other.txt", "x")
        with self.assertRaises(FileLoadError):
            extract_docx_bytes(buffer.getvalue())

    def test_legacy_doc_is_rejected_with_hint(self):
        with self.assertRaises(FileLoadError) as ctx:
            extract_text_from_bytes(b"\xd0\xcf\x11\xe0legacy", "oldschool.doc")
        self.assertIn(".doc", str(ctx.exception))
        self.assertIn(".docx", str(ctx.exception))

    def test_doc_that_is_actually_docx_is_read(self):
        data = make_docx_bytes(["Современный файл"])
        self.assertEqual(extract_text_from_bytes(data, "renamed.doc"), "Современный файл")

    def test_unknown_extension_rejected(self):
        with self.assertRaises(FileLoadError) as ctx:
            extract_text_from_bytes(b"text", "file.pdf")
        self.assertIn("не поддерживается", str(ctx.exception))

    def test_empty_docx_rejected(self):
        with self.assertRaises(FileLoadError):
            extract_docx_bytes(b"")


class PathAndUploadTests(unittest.TestCase):
    def test_extract_text_from_path_txt_and_docx(self):
        with tempfile.TemporaryDirectory() as tmp:
            txt = Path(tmp) / "message.txt"
            txt.write_bytes(HEAVY_TEXT.encode("cp1251"))
            self.assertEqual(extract_text_from_path(txt), HEAVY_TEXT)

            docx = Path(tmp) / "message.docx"
            docx.write_bytes(make_docx_bytes([HEAVY_TEXT]))
            self.assertEqual(extract_text_from_path(docx), HEAVY_TEXT)

    def test_missing_and_directory_and_unknown(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(FileLoadError):
                extract_text_from_path(Path(tmp) / "nope.txt")
            with self.assertRaises(FileLoadError):
                extract_text_from_path(Path(tmp))
            pdf = Path(tmp) / "file.pdf"
            pdf.write_text("x", encoding="utf-8")
            with self.assertRaises(FileLoadError):
                extract_text_from_path(pdf)

    def test_load_uploaded_file_accepts_gradio_values(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "a.txt"
            path.write_text("Привет!", encoding="utf-8")
            self.assertEqual(load_uploaded_file(str(path)), "Привет!")
            self.assertEqual(load_uploaded_file(path), "Привет!")
            self.assertEqual(load_uploaded_file({"path": str(path)}), "Привет!")

            class FakeFile:
                name = str(path)

            self.assertEqual(load_uploaded_file(FakeFile()), "Привет!")
            with self.assertRaises(FileLoadError):
                load_uploaded_file(None)


class PhraseHighlightTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.analyzer = Analyzer(engine="rules")

    def test_overloaded_phrases_are_marked_inside_sentence(self):
        result = self.analyzer.analyze(HEAVY_TEXT)
        html = highlight_sentences_html(result)
        self.assertIn('<mark class="ad-issue ad-cat-officialese"', html)
        self.assertIn('data-rule="officialese.в целях"', html)
        self.assertIn(">В целях</mark>", html)
        self.assertIn("Можно сказать проще: «для»", html)
        self.assertIn("Канцеляризм · +24", html)
        self.assertIn("перегруженные формулировки", html)

    def test_phrase_highlight_preserves_original_text(self):
        result = self.analyzer.analyze(HEAVY_TEXT)
        html = highlight_sentences_html(result)
        # Вырезаем служебную шапку и теги — должен остаться исходный текст.
        body = html.split('<div class="ad-text"', 1)[1]
        body = body.split(">", 1)[1].rsplit("</div>", 1)[0]
        plain = unescape(re.sub(r"<[^>]+>", "", body))
        self.assertEqual(plain, HEAVY_TEXT)

    def test_clean_text_has_no_phrase_marks(self):
        result = self.analyzer.analyze("Привет! Как дела?")
        html = highlight_sentences_html(result)
        self.assertNotIn("<mark", html)
        self.assertIn('class="ad-sentence', html)

    def test_marks_do_not_cross_sentence_boundaries(self):
        result = self.analyzer.analyze(
            "Привет! В связи с тем, что я заболел, не смогу прийти. Пока!"
        )
        html = highlight_sentences_html(result)
        for sentence_html in html.split('class="ad-sentence')[1:]:
            segment = sentence_html.split("</span>", 1)[0]
            self.assertEqual(segment.count("<mark"), segment.count("</mark>"))

    def test_plural_categories_have_colors(self):
        result = self.analyzer.analyze(
            "На самом деле он вернулся обратно, потому что проверка проводится."
        )
        html = highlight_sentences_html(result)
        self.assertIn("ad-cat-filler", html)
        self.assertIn("ad-cat-pleonasm", html)
        self.assertIn("ad-cat-passive", html)

    def test_methodology_html_explains_grounds(self):
        html = methodology_html()
        for fragment in (
            "На каких основаниях",
            "Канцеляризм",
            "плеоназм",
            "20 × тяжесть",
            "min(100, round(сумма баллов))",
            "18–54",
            "55–100",
            "TF-IDF",
            "rubert-tiny2",
            "0.55 × правила",
            'class="ad-methodology"',
        ):
            self.assertIn(fragment, html)


class FileUiAndCliTests(unittest.TestCase):
    def test_load_file_ui_txt(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "heavy.txt"
            path.write_text(HEAVY_TEXT, encoding="utf-8")
            outputs = app.load_file_ui(str(path), RULES_LABEL, False)
        self.assertEqual(len(outputs), 7)
        text, highlight, summary, recommendations, table, simplified_md, comparison = outputs
        self.assertEqual(text, HEAVY_TEXT)
        self.assertIn("ad-issue", highlight)
        self.assertIn("Загружен файл «heavy.txt»", summary)
        self.assertIn(">100<", summary)
        self.assertIn("Канцеляризм", recommendations)
        self.assertEqual(len(table), 1)
        self.assertIn("Для выполнения", simplified_md)
        self.assertIn("Индекс «душности»", comparison)

    def test_load_file_ui_docx(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "doc.docx"
            path.write_bytes(make_docx_bytes(["Привет!", HEAVY_TEXT]))
            outputs = app.load_file_ui(path, RULES_LABEL, False)
        self.assertEqual(len(outputs), 7)
        self.assertIn("В целях", outputs[0])
        self.assertIn("ad-level-2", outputs[1])
        self.assertIn("Загружен файл «doc.docx»", outputs[2])

    def test_load_file_ui_errors_show_warning(self):
        with tempfile.TemporaryDirectory() as tmp:
            doc = Path(tmp) / "old.doc"
            doc.write_bytes(b"\xd0\xcf\x11\xe0legacy")
            outputs = app.load_file_ui(str(doc), RULES_LABEL, False)
            self.assertEqual(len(outputs), 7)
            self.assertEqual(outputs[0], "")
            self.assertIn("Не удалось загрузить файл", outputs[2])
            self.assertIn(".docx", outputs[2])
            self.assertIn("ad-empty", outputs[1])

            empty = Path(tmp) / "empty.txt"
            empty.write_text("   \n", encoding="utf-8")
            outputs = app.load_file_ui(str(empty), RULES_LABEL, False)
            self.assertIn("не найден текст", outputs[2])

    def test_load_file_ui_none_clears(self):
        outputs = app.load_file_ui(None, RULES_LABEL, False)
        self.assertEqual(len(outputs), 7)
        self.assertEqual(outputs[0], "")
        self.assertIn("ad-empty", outputs[1])
        self.assertIn("ad-empty", outputs[2])

    def test_cli_file_option(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "heavy.txt"
            path.write_text(HEAVY_TEXT, encoding="utf-8")
            stdout, stderr = io.StringIO(), io.StringIO()
            with redirect_stdout(stdout), redirect_stderr(stderr):
                code = cli.main(["analyze", "--file", str(path), "--mode", "rules", "--json"])
            self.assertEqual(code, 0, stderr.getvalue())
            payload = json.loads(stdout.getvalue())
            self.assertEqual(payload["index"], 100)
            self.assertEqual(payload["level"], 2)

    def test_cli_file_errors(self):
        with tempfile.TemporaryDirectory() as tmp:
            bad = Path(tmp) / "old.doc"
            bad.write_bytes(b"\xd0\xcf\x11\xe0legacy")
            stdout, stderr = io.StringIO(), io.StringIO()
            with redirect_stdout(stdout), redirect_stderr(stderr):
                code = cli.main(["analyze", "--file", str(bad)])
            self.assertEqual(code, 2)
            self.assertIn("не поддерживается", stderr.getvalue())
            with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                code = cli.main(["sentences", "--file", str(bad)])
            self.assertEqual(code, 2)


if __name__ == "__main__":
    unittest.main()
