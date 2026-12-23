"""Командная строка «Антидушнилы».

Примеры:
    python -m antidushnila analyze "В целях осуществления проверки..."
    python -m antidushnila simplify "В связи с тем, что я заболел, не смогу прийти."
    python -m antidushnila full "Довожу до вашего сведения, что проверка будет осуществлена."
    echo "Текст" | python -m antidushnila analyze --mode rules
    python -m antidushnila analyze "Текст" --json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List, Optional

from .analyzer import Analyzer, get_default_analyzer
from .config import LEVEL_LABELS
from .files import FileLoadError, load_uploaded_file
from .simplify import SimplificationResult, simplify_text
from .text_utils import split_sentences

ROOT_DIR = Path(__file__).resolve().parent.parent


def _setup_console() -> None:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass


def _read_text(args) -> str:
    file_path = getattr(args, "file", None)
    if file_path:
        return load_uploaded_file(file_path)
    parts: List[str] = list(args.text or [])
    if parts:
        return " ".join(parts).strip()
    if not sys.stdin.isatty():
        return sys.stdin.read().strip()
    return ""


def format_analysis_text(result) -> str:
    """Человекочитаемый вывод разбора сообщения."""
    lines = [
        f"Индекс «душности»: {result.index}/100 — {result.level_label} перегруженность (класс {result.level})",
        f"{result.level_description}",
        f"Движок: {result.engine_label} · слов: {result.word_count} · предложений: {result.sentence_count}",
        "",
        "Предложения:",
    ]
    for s in result.sentences:
        lines.append(f"  [{s.level} · {s.level_label} · индекс {s.index}] {s.text}")
    if result.recommendations:
        lines.append("")
        lines.append("Рекомендации:")
        for i, rec in enumerate(result.recommendations, start=1):
            lines.append(f"  {i}. {rec}")
    else:
        lines.append("")
        lines.append("Замечаний нет — текст звучит просто и понятно.")
    return "\n".join(lines)


def format_simplification_text(sim: SimplificationResult) -> str:
    """Человекочитаемый вывод упрощения и сравнения «до / после»."""
    lines = [
        "Упрощённый текст:",
        sim.simplified,
        "",
        (
            f"Индекс: {sim.original_index} → {sim.simplified_index} "
            f"({LEVEL_LABELS[sim.original_level]} → {LEVEL_LABELS[sim.simplified_level]})"
        ),
        (
            f"Слов: {sim.original_words} → {sim.simplified_words} "
            f"(сокращение на {sim.reduction_percent:.1f}%)"
        ),
        f"Замен: {len(sim.changes)} · источник: {sim.source} · кандидатов проверено: {sim.candidates_considered}",
    ]
    if sim.changes:
        lines.append("")
        lines.append("Что изменено:")
        for change in sim.changes:
            after = change.after if change.after else "(удалено)"
            lines.append(f"  • {change.before} → {after}  [{change.title}]")
    if sim.warnings:
        lines.append("")
        for warning in sim.warnings:
            lines.append(f"⚠️ {warning}")
    checks = sim.checks or {}
    if checks:
        failed = [k for k, v in checks.items() if k != "content_overlap" and not v]
        if failed:
            lines.append(f"⚠️ Проверка смысла: проблемы — {', '.join(failed)}")
        else:
            lines.append(
                "✅ Проверка смысла пройдена: числа, отрицания и имена собственные сохранены "
                f"(совпадение лексики {float(checks.get('content_overlap', 0.0)) * 100:.0f}%)."
            )
    return "\n".join(lines)


def _get_analyzer(mode: str) -> Analyzer:
    try:
        return get_default_analyzer(mode)
    except Exception as exc:
        print(f"Не удалось загрузить движок «{mode}»: {exc}", file=sys.stderr)
        raise


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="antidushnila",
        description="«Антидушнила» — анализ речевой перегруженности русскоязычных сообщений",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    def add_common(p: argparse.ArgumentParser) -> None:
        p.add_argument("text", nargs="*", help="Текст сообщения (если не указан — читается из stdin)")
        p.add_argument(
            "--file",
            help="Прочитать текст из файла .txt или .docx (вместо текста/stdin)",
        )
        p.add_argument(
            "--mode",
            choices=["auto", "rules", "sklearn", "transformer"],
            default="auto",
            help="Движок классификации (по умолчанию auto)",
        )
        p.add_argument("--json", action="store_true", help="Вывести результат в JSON")

    p_analyze = sub.add_parser("analyze", help="Оценить перегруженность сообщения")
    add_common(p_analyze)

    p_simplify = sub.add_parser("simplify", help="Упростить сообщение и сравнить «до / после»")
    add_common(p_simplify)
    p_simplify.add_argument(
        "--paraphraser",
        action="store_true",
        help="Разрешить экспериментальное перефразирование через rut5-base-paraphraser",
    )

    p_full = sub.add_parser("full", help="Разбор и упрощение за один запуск")
    add_common(p_full)
    p_full.add_argument("--paraphraser", action="store_true", help="Разрешить rut5-парафразер")

    p_sent = sub.add_parser("sentences", help="Показать только разбиение на предложения")
    p_sent.add_argument("text", nargs="*", help="Текст сообщения")
    p_sent.add_argument("--file", help="Прочитать текст из файла .txt или .docx")
    p_sent.add_argument("--json", action="store_true", help="Вывести результат в JSON")

    return parser


def main(argv: Optional[List[str]] = None) -> int:
    _setup_console()
    args = build_parser().parse_args(argv)

    if args.command == "sentences":
        try:
            text = _read_text(args)
        except FileLoadError as exc:
            print(f"Ошибка: {exc}", file=sys.stderr)
            return 2
        parts = split_sentences(text)
        print(
            json.dumps(parts, ensure_ascii=False, indent=2)
            if args.json
            else "\n".join(f"{i + 1}. {p}" for i, p in enumerate(parts))
        )
        return 0

    try:
        text = _read_text(args)
    except FileLoadError as exc:
        print(f"Ошибка: {exc}", file=sys.stderr)
        return 2
    if not text:
        print(
            "Ошибка: пустой текст. Передайте сообщение аргументом, через stdin или --file.",
            file=sys.stderr,
        )
        return 2

    if args.command in ("analyze", "full"):
        try:
            analyzer = _get_analyzer(args.mode)
        except Exception:
            return 2
        result = analyzer.analyze(text)
        if args.command == "analyze":
            print(json.dumps(result.to_dict(), ensure_ascii=False, indent=2) if args.json else format_analysis_text(result))
            return 0
        sim = simplify_text(
            text,
            analyzer=analyzer,
            use_paraphraser=bool(getattr(args, "paraphraser", False)),
        )
        if args.json:
            print(json.dumps({"analysis": result.to_dict(), "simplification": sim.to_dict()}, ensure_ascii=False, indent=2))
        else:
            print(format_analysis_text(result))
            print()
            print("=" * 60)
            print()
            print(format_simplification_text(sim))
        return 0

    if args.command == "simplify":
        try:
            analyzer = _get_analyzer(args.mode)
        except Exception:
            return 2
        sim = simplify_text(
            text,
            analyzer=analyzer,
            use_paraphraser=bool(getattr(args, "paraphraser", False)),
        )
        print(json.dumps(sim.to_dict(), ensure_ascii=False, indent=2) if args.json else format_simplification_text(sim))
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
