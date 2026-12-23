"""Загрузка текста из файлов .txt и .docx без внешних зависимостей.

Модуль используется веб-интерфейсом (Gradio) и командной строкой. Для .docx
достаточно стандартной библиотеки: файл .docx — это ZIP-архив с XML
``word/document.xml``, из которого извлекаются абзацы (включая таблицы).
Старый бинарный формат .doc (Word 97–2003) не поддерживается — пользователю
выдаётся понятная ошибка с предложением пересохранить файл в .docx или .txt.
"""

from __future__ import annotations

import codecs
import zipfile
from pathlib import Path
from typing import Union
from xml.etree import ElementTree as ET

SUPPORTED_EXTENSIONS = (".txt", ".docx")
# Расширение .doc принимаем в поле загрузки, чтобы честно объяснить, что делать
# со старым форматом (или прочитать его, если это на самом деле .docx).
UPLOAD_EXTENSIONS = (".txt", ".docx", ".doc")

_W_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
_W_T = f"{{{_W_NS}}}t"
_W_P = f"{{{_W_NS}}}p"
_W_TAB = f"{{{_W_NS}}}tab"
_W_BR = f"{{{_W_NS}}}br"
_W_CR = f"{{{_W_NS}}}cr"

_MAX_DOCX_XML_BYTES = 20 * 1024 * 1024


class FileLoadError(ValueError):
    """Не удалось прочитать текст из загруженного файла."""


def _normalize_newlines(text: str) -> str:
    text = (text or "").replace("\ufeff", "").replace("\u200b", "")
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    lines = [line.rstrip() for line in text.split("\n")]
    text = "\n".join(lines)
    while "\n\n\n" in text:
        text = text.replace("\n\n\n", "\n\n")
    return text.strip()


def decode_text_bytes(data: bytes) -> str:
    """Декодировать байты текстового файла (UTF-8, UTF-16, CP1251)."""
    if data.startswith(codecs.BOM_UTF8):
        return data.decode("utf-8-sig")
    if data.startswith(codecs.BOM_UTF16_LE) or data.startswith(codecs.BOM_UTF16_BE):
        try:
            return data.decode("utf-16")
        except UnicodeDecodeError:
            pass

    # UTF-16 без BOM: много нулевых байтов вперемешку с текстом
    if b"\x00" in data and len(data) % 2 == 0:
        sample = data[:200]
        even_zero = sample[0::2].count(0)
        odd_zero = sample[1::2].count(0)
        if odd_zero > len(sample) // 4 and even_zero == 0:
            return data.decode("utf-16-le")
        if even_zero > len(sample) // 4 and odd_zero == 0:
            return data.decode("utf-16-be")

    for encoding in ("utf-8", "cp1251", "cp1252"):
        try:
            return data.decode(encoding)
        except UnicodeDecodeError:
            continue
    return data.decode("utf-8", errors="replace")


def extract_txt_bytes(data: bytes) -> str:
    return _normalize_newlines(decode_text_bytes(data))


def extract_docx_bytes(data: bytes) -> str:
    """Достать текст из .docx (абзацы и таблицы) через zipfile + XML."""
    if not data:
        raise FileLoadError("Файл пуст.")
    import io

    try:
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            names = set(archive.namelist())
            if "word/document.xml" not in names:
                raise FileLoadError(
                    "В файле .docx не найден word/document.xml — возможно, файл повреждён."
                )
            info = archive.getinfo("word/document.xml")
            if info.file_size > _MAX_DOCX_XML_BYTES:
                raise FileLoadError("Документ слишком большой для анализа.")
            xml_bytes = archive.read("word/document.xml")
    except FileLoadError:
        raise
    except zipfile.BadZipFile as exc:
        raise FileLoadError(
            "Не удалось открыть файл .docx: это не ZIP-архив Word. "
            "Если файл создан в старом Word, пересохраните его как .docx или .txt."
        ) from exc

    try:
        root = ET.fromstring(xml_bytes)
    except ET.ParseError as exc:
        raise FileLoadError(f"Не удалось разобрать XML документа: {exc}") from exc

    paragraphs = []
    for paragraph in root.iter(_W_P):
        parts = []
        for node in paragraph.iter():
            if node.tag == _W_T:
                parts.append(node.text or "")
            elif node.tag == _W_TAB:
                parts.append("\t")
            elif node.tag in (_W_BR, _W_CR):
                parts.append("\n")
        paragraphs.append("".join(parts))
    return _normalize_newlines("\n".join(paragraphs))


def extract_text_from_bytes(data: bytes, filename: str) -> str:
    """Извлечь текст из содержимого файла по расширению имени."""
    suffix = Path(str(filename or "")).suffix.lower()
    if suffix == ".txt":
        return extract_txt_bytes(data)
    if suffix == ".docx":
        return extract_docx_bytes(data)
    if suffix == ".doc":
        # Иногда под расширением .doc лежит современный .docx (ZIP).
        if data[:4] == b"PK\x03\x04":
            return extract_docx_bytes(data)
        raise FileLoadError(
            "Старый формат .doc (Word 97–2003) не поддерживается. "
            "Откройте файл в Word и сохраните как .docx или .txt."
        )
    raise FileLoadError(
        f"Формат «{suffix or 'без расширения'}» не поддерживается. "
        "Загрузите файл .txt или .docx."
    )


def extract_text_from_path(path: Union[str, Path]) -> str:
    """Прочитать файл .txt/.docx с диска и вернуть нормализованный текст."""
    file_path = Path(path)
    if not file_path.exists():
        raise FileLoadError(f"Файл не найден: {file_path}")
    if not file_path.is_file():
        raise FileLoadError(f"Это не файл: {file_path}")
    suffix = file_path.suffix.lower()
    if suffix not in UPLOAD_EXTENSIONS:
        raise FileLoadError(
            f"Формат «{suffix or 'без расширения'}» не поддерживается. "
            "Загрузите файл .txt или .docx."
        )
    try:
        data = file_path.read_bytes()
    except OSError as exc:
        raise FileLoadError(f"Не удалось прочитать файл: {exc}") from exc
    return extract_text_from_bytes(data, file_path.name)


def load_uploaded_file(file_value: object) -> str:
    """Принять значение из Gradio File (путь, объект с .name или dict)."""
    if isinstance(file_value, (list, tuple)):
        file_value = file_value[0] if file_value else None
    if file_value is None or file_value == "":
        raise FileLoadError("Файл не выбран.")
    if isinstance(file_value, dict):
        file_value = file_value.get("path") or file_value.get("name")
    elif not isinstance(file_value, (str, Path)) and hasattr(file_value, "name"):
        file_value = getattr(file_value, "name")
    if not file_value:
        raise FileLoadError("Файл не выбран.")
    return extract_text_from_path(file_value)


__all__ = [
    "FileLoadError",
    "SUPPORTED_EXTENSIONS",
    "UPLOAD_EXTENSIONS",
    "decode_text_bytes",
    "extract_docx_bytes",
    "extract_text_from_bytes",
    "extract_text_from_path",
    "extract_txt_bytes",
    "load_uploaded_file",
]
