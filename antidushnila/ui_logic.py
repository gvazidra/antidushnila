"""Логика отображения результатов для веб-интерфейса и CLI.

Модуль не зависит от Gradio: здесь только подготовка HTML/таблиц/текстов,
поэтому его легко тестировать и переиспользовать.
"""

from __future__ import annotations

import html
import re
from typing import Dict, List, Optional, Sequence

import pandas as pd

from .analyzer import AnalysisResult, Analyzer, SentenceAnalysis, get_default_analyzer
from .config import INDEX_HIGH_MIN, INDEX_MEDIUM_MIN, LEVEL_LABELS
from .rules import CATEGORY_POINTS, CATEGORY_TITLES, Issue
from .simplify import SimplificationResult, simplify_text

LEVEL_COLORS = {0: "#2e7d32", 1: "#b26a00", 2: "#c62828"}
LEVEL_BACKGROUNDS = {0: "#e8f5e9", 1: "#fff8e1", 2: "#ffebee"}
LEVEL_BORDERS = {0: "#66bb6a", 1: "#ffa726", 2: "#ef5350"}
LEVEL_EMOJI = {0: "🟢", 1: "🟠", 2: "🔴"}

# Категории, которые относятся к предложению целиком (а не к отдельной фразе):
# их не нужно оборачивать в <mark> внутри уже подсвеченного предложения.
_SENTENCE_WIDE_CATEGORIES = frozenset({"long_sentence", "clauses", "punctuation", "long_words"})

# Оформление подсвеченных перегруженных формулировок: (фон, цвет подчёркивания).
ISSUE_COLORS: Dict[str, tuple] = {
    "officialese": ("#ffcdd2", "#b71c1c"),
    "pleonasm": ("#ffe0b2", "#bf360c"),
    "filler": ("#e1bee7", "#6a1b9a"),
    "passive": ("#b3e5fc", "#01579b"),
    "repetition": ("#fff59d", "#827717"),
    "default": ("#ffcdd2", "#c62828"),
}

# Примеры для вкладки «Примеры» в интерфейсе (и для быстрой ручной проверки).
UI_EXAMPLES: List[Dict[str, str]] = [
    {
        "title": "Низкая перегруженность (0)",
        "text": "Привет! Скинь, пожалуйста, конспект по истории. Я пропустил последнюю лекцию.",
    },
    {
        "title": "Низкая перегруженность (0), длинное, но понятное",
        "text": (
            "Я подготовил план на неделю: в понедельник встреча с куратором, "
            "во вторник семинар, в среду сдаём отчёт, в четверг консультация, "
            "а в пятницу можно спокойно заняться дипломом."
        ),
    },
    {
        "title": "Средняя перегруженность (1)",
        "text": (
            "Добрый день! В связи с тем, что я заболел, не смогу прийти на пару завтра. "
            "Прошу перенести занятие на следующую неделю."
        ),
    },
    {
        "title": "Средняя перегруженность (1), повторы и вводные слова",
        "text": "Он на самом деле вернулся обратно в офис, потому что забыл ключи.",
    },
    {
        "title": "Высокая перегруженность (2)",
        "text": (
            "В целях осуществления вышеуказанных мероприятий в установленном порядке "
            "необходимо произвести проверку."
        ),
    },
    {
        "title": "Высокая перегруженность (2), короткое, но тяжёлое",
        "text": (
            "Довожу до вашего сведения, что в ближайшее время будет осуществлена проверка "
            "вышеуказанных документов в установленном порядке."
        ),
    },
    {
        "title": "Высокая перегруженность (2), несколько предложений",
        "text": (
            "Привет! В связи с тем, что я заболел, не смогу прийти. "
            "В соответствии с вышеизложенным, в связи с тем, что вы не предоставили документы, "
            "мы вынуждены сообщить, что дальнейшее рассмотрение данного вопроса является "
            "нецелесообразным."
        ),
    },
]


def _esc(value: object) -> str:
    """Экранировать текст для безопасной вставки в HTML."""
    return html.escape("" if value is None else str(value), quote=True)


def _pct(prob: float) -> str:
    return f"{max(0.0, min(1.0, float(prob))) * 100:.1f}%"


# ---------------------------------------------------------------------------
# Подсветка предложений
# ---------------------------------------------------------------------------

def _sentence_style(level: int) -> str:
    bg = LEVEL_BACKGROUNDS.get(level, "#f5f5f5")
    border = LEVEL_BORDERS.get(level, "#9e9e9e")
    return (
        f"background-color:{bg};"
        f"border-bottom:3px solid {border};"
        "border-radius:4px;padding:1px 3px;"
        "box-decoration-break:clone;-webkit-box-decoration-break:clone;"
    )


def _sentence_title(sentence: SentenceAnalysis) -> str:
    issues = len(sentence.issues)
    base = (
        f"Предложение {sentence.sentence_index + 1}: индекс {sentence.index}, "
        f"уровень «{sentence.level_label}», слов: {sentence.word_count}"
    )
    if issues:
        base += f", замечаний: {issues}"
    return base


def _inline_style(category: str) -> str:
    background, accent = ISSUE_COLORS.get(category, ISSUE_COLORS["default"])
    return (
        f"background-color:{background};"
        f"text-decoration:underline wavy {accent};"
        "text-underline-offset:2px;"
        "border-radius:3px;padding:0 1px;cursor:help;"
    )


def _inline_issue_title(issue: Issue) -> str:
    points = f"{issue.points:g}"
    return f"{issue.title} · +{points} балл. · {issue.message}"


def _select_inline_issues(sentence: SentenceAnalysis) -> List[tuple]:
    """Выбрать непересекающиеся фразы-замечания внутри одного предложения."""
    candidates: List[tuple] = []
    seen = set()
    sent_start = sentence.start
    sent_end = sentence.end
    for issue in sentence.issues:
        if issue.category in _SENTENCE_WIDE_CATEGORIES:
            continue
        # Повторы латинских слов (фрагменты кода, HTML, ссылок) не выделяем внутри
        # текста: это не «формулировка», а техническая деталь.
        if issue.rule == "repetition.root" and issue.phrase.isascii():
            continue
        start = max(issue.start, sent_start)
        end = min(issue.end, sent_end)
        if end <= start:
            continue
        if (start, end) in seen:
            continue
        seen.add((start, end))
        candidates.append((start, end, issue))
    # Сначала более длинные фразы: они информативнее коротких вложенных совпадений.
    candidates.sort(key=lambda item: (item[0], -(item[1] - item[0]), -item[2].points))
    selected: List[tuple] = []
    last_end = -1
    for start, end, issue in candidates:
        if start >= last_end:
            selected.append((start, end, issue))
            last_end = end
    return selected


def _render_sentence_inner(sentence: SentenceAnalysis, text: str) -> str:
    """HTML содержимого предложения с <mark>-подсветкой перегруженных фраз."""
    start = max(0, min(len(text), sentence.start))
    end = max(start, min(len(text), sentence.end))
    inline = _select_inline_issues(sentence)
    if not inline:
        return _esc(text[start:end])
    parts: List[str] = []
    cursor = start
    for issue_start, issue_end, issue in inline:
        issue_start = max(start, min(end, issue_start))
        issue_end = max(issue_start, min(end, issue_end))
        if issue_start > cursor:
            parts.append(_esc(text[cursor:issue_start]))
        if issue_end > issue_start:
            parts.append(
                f'<mark class="ad-issue ad-cat-{_esc(issue.category)}" '
                f'data-category="{_esc(issue.category)}" '
                f'data-rule="{_esc(issue.rule)}" '
                f'style="{_inline_style(issue.category)}" '
                f'title="{_esc(_inline_issue_title(issue))}">'
                f"{_esc(text[issue_start:issue_end])}</mark>"
            )
            cursor = issue_end
    if cursor < end:
        parts.append(_esc(text[cursor:end]))
    return "".join(parts)


def highlight_sentences_html(
    result: Optional[AnalysisResult],
    *,
    empty_message: str = "Введите сообщение, чтобы увидеть разбор.",
) -> str:
    """Собрать HTML с подсветкой предложений по уровню перегруженности.

    Весь исходный текст экранируется; переносы строк и пробелы сохраняются.
    Предложения оборачиваются в ``<span>`` с цветом уровня и всплывающей
    подсказкой (индекс, уровень, число слов).
    """
    if result is None or not str(result.text or "").strip():
        return (
            '<div class="ad-highlight ad-empty" style="padding:14px;border:1px dashed #bdbdbd;'
            'border-radius:8px;color:#616161;">'
            f"{_esc(empty_message)}</div>"
        )
    text = result.text
    parts: List[str] = []
    cursor = 0
    spans = sorted(result.sentences, key=lambda s: s.start)
    for sentence in spans:
        start = max(0, min(len(text), sentence.start))
        end = max(start, min(len(text), sentence.end))
        if start > cursor:
            parts.append(_esc(text[cursor:start]))
        elif start < cursor:
            # Пересекающиеся/некорректные спаны не должны ломать вывод
            start = cursor
        if end <= start:
            continue
        parts.append(
            f'<span class="ad-sentence ad-level-{sentence.level}" '
            f'data-level="{sentence.level}" data-index="{sentence.index}" '
            f'style="{_sentence_style(sentence.level)}" '
            f'title="{_esc(_sentence_title(sentence))}">'
            f"{_render_sentence_inner(sentence, text)}</span>"
        )
        cursor = end
    if cursor < len(text):
        parts.append(_esc(text[cursor:]))

    legend = " ".join(
        f'<span style="display:inline-block;margin-right:12px;white-space:nowrap;">'
        f'<span style="display:inline-block;width:12px;height:12px;border-radius:3px;'
        f'background:{LEVEL_BORDERS[lv]};vertical-align:middle;margin-right:4px;"></span>'
        f"{_esc(LEVEL_LABELS[lv])} ({lv})</span>"
        for lv in (0, 1, 2)
    )
    phrase_hint = (
        '<div style="font-size:13px;color:#616161;margin-bottom:8px;">'
        '<span style="background-color:#ffcdd2;text-decoration:underline wavy #c62828;'
        'text-underline-offset:2px;border-radius:3px;padding:0 3px;">перегруженные формулировки</span> '
        "выделены цветом и волнистым подчёркиванием — наведите курсор, чтобы увидеть "
        "основание, баллы и предлагаемую замену."
        "</div>"
    )
    body = "".join(parts).replace("\n", "<br>")
    return (
        '<div class="ad-highlight" style="line-height:1.9;font-size:17px;">'
        f'<div style="font-size:13px;color:#616161;margin-bottom:8px;">{legend}</div>'
        f"{phrase_hint}"
        f'<div class="ad-text" style="white-space:pre-wrap;">{body}</div>'
        "</div>"
    )


# ---------------------------------------------------------------------------
# Сводка и рекомендации
# ---------------------------------------------------------------------------

def _probability_bars_html(probabilities: Sequence[float]) -> str:
    rows = []
    for lv in (0, 1, 2):
        prob = float(probabilities[lv]) if lv < len(probabilities) else 0.0
        width = max(0.0, min(1.0, prob)) * 100.0
        rows.append(
            '<div style="display:flex;align-items:center;gap:8px;margin:3px 0;font-size:13px;">'
            f'<span style="width:88px;flex:none;">{_esc(LEVEL_LABELS[lv])} ({lv})</span>'
            '<div style="flex:1;background:#eceff1;border-radius:6px;height:12px;overflow:hidden;">'
            f'<div style="width:{width:.1f}%;background:{LEVEL_BORDERS[lv]};height:12px;"></div>'
            "</div>"
            f'<span style="width:52px;text-align:right;flex:none;">{_pct(prob)}</span>'
            "</div>"
        )
    return '<div class="ad-probs">' + "".join(rows) + "</div>"


def summary_html(result: Optional[AnalysisResult]) -> str:
    """HTML-карточка с индексом, уровнем, вероятностями и метаданными."""
    if result is None or not str(result.text or "").strip():
        return (
            '<div class="ad-summary ad-empty" style="padding:14px;border:1px dashed #bdbdbd;'
            'border-radius:8px;color:#616161;">Здесь появится индекс «душности» и уровень '
            "перегруженности.</div>"
        )
    color = LEVEL_COLORS.get(result.level, "#424242")
    bg = LEVEL_BACKGROUNDS.get(result.level, "#f5f5f5")
    emoji = LEVEL_EMOJI.get(result.level, "")
    return (
        f'<div class="ad-summary" style="border:1px solid {color}33;border-radius:10px;'
        f'padding:14px 16px;background:{bg};">'
        '<div style="display:flex;gap:18px;align-items:center;flex-wrap:wrap;">'
        '<div style="text-align:center;min-width:104px;">'
        f'<div style="font-size:40px;font-weight:800;line-height:1;color:{color};">{result.index}</div>'
        '<div style="font-size:12px;color:#616161;">индекс из 100</div>'
        "</div>"
        "<div style=\"flex:1;min-width:220px;\">"
        f'<div style="display:inline-block;background:{color};color:#fff;font-weight:700;'
        f'padding:4px 12px;border-radius:999px;font-size:15px;">{emoji} {_esc(result.level_label)} '
        f"перегруженность · класс {result.level}</div>"
        f'<div style="margin-top:6px;color:#37474f;">{_esc(result.level_description)}</div>'
        f'<div style="margin-top:6px;font-size:12px;color:#616161;">Движок: {_esc(result.engine_label)} · '
        f"слов: {result.word_count} · предложений: {result.sentence_count} · "
        f"индекс по правилам: {result.rule_index}</div>"
        "</div></div>"
        '<div style="margin-top:12px;">'
        '<div style="font-size:12px;color:#616161;margin-bottom:2px;">Вероятности классов</div>'
        f"{_probability_bars_html(result.probabilities)}"
        "</div></div>"
    )


def recommendations_html(result: Optional[AnalysisResult]) -> str:
    """HTML-список рекомендаций (или сообщение об их отсутствии)."""
    if result is None or not str(result.text or "").strip():
        return '<p class="ad-muted" style="color:#616161;">Рекомендации появятся после разбора текста.</p>'
    if not result.recommendations:
        return (
            '<p class="ad-ok" style="color:#2e7d32;">✅ Существенных замечаний нет — '
            "текст звучит естественно и понятно.</p>"
        )
    items = "".join(f"<li>{_esc(rec)}</li>" for rec in result.recommendations)
    return f'<ol class="ad-recommendations" style="padding-left:20px;margin:0;">{items}</ol>'


def recommendations_markdown(result: Optional[AnalysisResult]) -> str:
    """Рекомендации в виде Markdown-списка (для CLI и экспорта)."""
    if result is None or not str(result.text or "").strip():
        return ""
    if not result.recommendations:
        return "✅ Существенных замечаний нет — текст звучит естественно и понятно."
    return "\n".join(f"{i}. {rec}" for i, rec in enumerate(result.recommendations, start=1))


def sentences_dataframe(result: Optional[AnalysisResult]) -> pd.DataFrame:
    """Таблица предложений: номер, текст, слова, индекс, уровень, замечания."""
    columns = ["№", "Предложение", "Слов", "Индекс", "Уровень", "Замечания"]
    if result is None or not result.sentences:
        return pd.DataFrame(columns=columns)
    rows = []
    for sentence in result.sentences:
        issues = "; ".join(dict.fromkeys(i.title for i in sentence.issues))
        rows.append(
            {
                "№": sentence.sentence_index + 1,
                "Предложение": sentence.text,
                "Слов": sentence.word_count,
                "Индекс": sentence.index,
                "Уровень": f"{sentence.level_label} ({sentence.level})",
                "Замечания": issues,
            }
        )
    return pd.DataFrame(rows, columns=columns)


# ---------------------------------------------------------------------------
# Сравнение «до / после»
# ---------------------------------------------------------------------------

def _format_delta(delta: int, *, invert: bool = False) -> str:
    """Оформить изменение: для индекса/слов уменьшение — хорошо (зелёным)."""
    if delta == 0:
        return '<span style="color:#757575;">без изменений</span>'
    better = delta < 0
    if invert:
        better = not better
    color = "#2e7d32" if better else "#c62828"
    sign = "+" if delta > 0 else ""
    return f'<span style="color:{color};font-weight:700;">{sign}{delta}</span>'


def comparison_html(sim: Optional[SimplificationResult]) -> str:
    """HTML-таблица «до / после» и список применённых замен."""
    if sim is None or not str(sim.original or "").strip():
        return (
            '<div class="ad-comparison ad-empty" style="padding:14px;border:1px dashed #bdbdbd;'
            'border-radius:8px;color:#616161;">Здесь появится сравнение исходного и '
            "упрощённого текста.</div>"
        )
    rows = [
        (
            "Индекс «душности»",
            f"{sim.original_index} ({LEVEL_LABELS[sim.original_level]})",
            f"{sim.simplified_index} ({LEVEL_LABELS[sim.simplified_level]})",
            _format_delta(sim.index_delta),
        ),
        (
            "Слов в тексте",
            str(sim.original_words),
            str(sim.simplified_words),
            _format_delta(sim.word_delta),
        ),
        (
            "Сокращение объёма",
            "—",
            f"{sim.reduction_percent:.1f}%",
            (
                f'<span style="color:#2e7d32;font-weight:700;">−{sim.reduction_percent:.1f}%</span>'
                if sim.reduction_percent > 0
                else '<span style="color:#757575;">0%</span>'
            ),
        ),
        (
            "Применено замен",
            "—",
            str(len(sim.changes)),
            "",
        ),
    ]
    table_rows = "".join(
        "<tr>"
        f'<td style="padding:5px 8px;border-bottom:1px solid #e0e0e0;">{_esc(a)}</td>'
        f'<td style="padding:5px 8px;border-bottom:1px solid #e0e0e0;">{_esc(b)}</td>'
        f'<td style="padding:5px 8px;border-bottom:1px solid #e0e0e0;">{_esc(c)}</td>'
        f'<td style="padding:5px 8px;border-bottom:1px solid #e0e0e0;">{d}</td>'
        "</tr>"
        for a, b, c, d in rows
    )
    summary = (
        '<table class="ad-comparison-table" style="border-collapse:collapse;width:100%;'
        'font-size:14px;margin-bottom:10px;">'
        "<thead><tr>"
        '<th style="text-align:left;padding:5px 8px;border-bottom:2px solid #b0bec5;">Показатель</th>'
        '<th style="text-align:left;padding:5px 8px;border-bottom:2px solid #b0bec5;">Было</th>'
        '<th style="text-align:left;padding:5px 8px;border-bottom:2px solid #b0bec5;">Стало</th>'
        '<th style="text-align:left;padding:5px 8px;border-bottom:2px solid #b0bec5;">Изменение</th>'
        f"</tr></thead><tbody>{table_rows}</tbody></table>"
    )

    if sim.changes:
        change_items = "".join(
            "<li>"
            f'<span style="color:#757575;">{_esc(c.title)}:</span> '
            f'<span style="background:#ffebee;padding:0 3px;border-radius:3px;">{_esc(c.before)}</span>'
            " → "
            f'<span style="background:#e8f5e9;padding:0 3px;border-radius:3px;">'
            f"{_esc(c.after) if c.after else '<i>(удалено)</i>'}</span>"
            "</li>"
            for c in sim.changes
        )
        changes_block = (
            '<div style="font-weight:600;margin:8px 0 4px;">Что изменено</div>'
            f'<ul style="margin:0;padding-left:20px;">{change_items}</ul>'
        )
    else:
        changes_block = (
            '<div style="color:#616161;margin:8px 0 4px;">Автоматических замен не '
            "применялось.</div>"
        )

    if sim.warnings:
        warnings_block = "".join(
            f'<div style="color:#8d6e00;font-size:13px;margin-top:4px;">⚠️ {_esc(w)}</div>'
            for w in sim.warnings
        )
    else:
        warnings_block = ""

    checks = sim.checks or {}
    checks_block = ""
    if checks:
        ok = all(bool(v) for k, v in checks.items() if k != "content_overlap")
        overlap = float(checks.get("content_overlap", 0.0) or 0.0)
        if ok:
            checks_block = (
                '<div style="color:#2e7d32;font-size:13px;margin-top:6px;">✅ Проверка сохранения '
                f"смысла пройдена: числа, отрицания и имена собственные сохранены; "
                f"совпадение лексики — {overlap * 100:.0f}%.</div>"
            )
        else:
            failed = [k for k, v in checks.items() if k != "content_overlap" and not v]
            checks_block = (
                '<div style="color:#c62828;font-size:13px;margin-top:6px;">⚠️ Проверка сохранения '
                f"смысла: проблемы ({_esc(', '.join(failed))}).</div>"
            )

    return (
        '<div class="ad-comparison">'
        f"{summary}{changes_block}{checks_block}{warnings_block}"
        "</div>"
    )


def simplified_markdown(sim: Optional[SimplificationResult]) -> str:
    """Упрощённый текст + краткая сводка в Markdown."""
    if sim is None or not str(sim.original or "").strip():
        return "*Здесь появится упрощённый вариант текста.*"
    if not sim.is_improvement and sim.simplified == sim.original:
        header = "**Упрощение не требуется:** текст уже достаточно простой или безопасных замен не найдено."
    else:
        reduction = sim.reduction_percent
        reduction_text = (
            f"−{reduction:.1f}%" if reduction > 0 else (f"+{abs(reduction):.1f}%" if reduction < 0 else "0%")
        )
        header = (
            f"**Индекс:** {sim.original_index} → {sim.simplified_index} · "
            f"**слов:** {sim.original_words} → {sim.simplified_words} "
            f"({reduction_text}) · **изменений:** {len(sim.changes)}"
        )
    # Одиночный перенос строки в Markdown не виден — делаем явный разрыв строки
    body = re.sub(r"(?<!\n)\n(?!\n)", "  \n", str(sim.simplified))
    return f"{header}\n\n{body}"


# ---------------------------------------------------------------------------
# Пояснение: на каких основаниях формулировки считаются перегруженными
# ---------------------------------------------------------------------------

_CATEGORY_EXAMPLES: Dict[str, str] = {
    "officialese": "«в целях», «в связи с тем, что», «осуществлять», «вышеуказанный», «в установленном порядке»",
    "pleonasm": "«вернулся обратно», «свободная вакансия», «главная суть»",
    "filler": "«на самом деле», «как бы», «собственно говоря», «так сказать»",
    "passive": "«проверка осуществляется», «документы рассматриваются»",
    "repetition": "«очень очень»; однокоренные слова рядом (в пределах 4 слов)",
    "long_sentence": "предложение от 24 слов; тяжесть растёт с длиной",
    "clauses": "3+ показателя придаточных («который», «что», «если», «чтобы»…) в предложении от 12 слов",
    "punctuation": "3+ знака из скобок, тире, «;» и «/» в одном предложении",
    "long_words": "2+ слова длиной от 13 букв, если они занимают от 12% слов предложения",
}


def methodology_html() -> str:
    """HTML-справка: правила, веса и пороги, по которым считается перегруженность."""
    rows = []
    for category, points in sorted(CATEGORY_POINTS.items(), key=lambda kv: (-kv[1], kv[0])):
        title = CATEGORY_TITLES.get(category, category)
        example = _CATEGORY_EXAMPLES.get(category, "")
        rows.append(
            "<tr>"
            f'<td style="padding:5px 8px;border-bottom:1px solid #e0e0e0;">{_esc(title)}</td>'
            f'<td style="padding:5px 8px;border-bottom:1px solid #e0e0e0;white-space:nowrap;">'
            f"{_esc(f'{points:g}')} × тяжесть</td>"
            f'<td style="padding:5px 8px;border-bottom:1px solid #e0e0e0;">{_esc(example)}</td>'
            "</tr>"
        )
    table = (
        '<table class="ad-methodology-table" style="border-collapse:collapse;width:100%;'
        'font-size:14px;margin:8px 0 12px;">'
        "<thead><tr>"
        '<th style="text-align:left;padding:5px 8px;border-bottom:2px solid #b0bec5;">Категория</th>'
        '<th style="text-align:left;padding:5px 8px;border-bottom:2px solid #b0bec5;">Баллы</th>'
        '<th style="text-align:left;padding:5px 8px;border-bottom:2px solid #b0bec5;">Что считается</th>'
        "</tr></thead>"
        f"<tbody>{''.join(rows)}</tbody></table>"
    )
    return (
        '<div class="ad-methodology" style="font-size:14px;line-height:1.55;color:#263238;">'
        "<h3 style=\"margin:0 0 6px;\">На каких основаниях формулировки считаются перегруженными</h3>"
        "<p style=\"margin:0 0 8px;\">Анализ детерминированный: словарь канцеляризмов, плеоназмов и "
        "вводных оборотов (несколько сотен словоформ) плюс эвристики для повторов, пассивных "
        "конструкций и сложности предложения. Каждое найденное замечание даёт "
        "<b>базовый вес × тяжесть</b> (тяжесть обычно 0.5–1.5; у длинных предложений, "
        "нагромождения придаточных и пунктуации — до 2.5). Итоговый балл — сумма замечаний "
        "всего текста.</p>"
        f"{table}"
        "<p style=\"margin:0 0 8px;\"><b>Индекс «душности»</b> = "
        "<code>min(100, round(сумма баллов))</code>. Уровни: "
        f"🟢 низкая — 0–{INDEX_MEDIUM_MIN - 1}, "
        f"🟠 средняя — {INDEX_MEDIUM_MIN}–{INDEX_HIGH_MIN - 1}, "
        f"🔴 высокая — {INDEX_HIGH_MIN}–100.</p>"
        "<p style=\"margin:0 0 8px;\">Один канцеляризм («в целях» — 20 × 1.2 = 24 балла) уже даёт "
        "среднюю перегруженность; высокая — это обычно сочетание канцеляризмов, пассива, "
        "повторов и длинных конструкций. Длина сама по себе не штрафуется: длинное, но "
        "прозрачное перечисление может остаться зелёным. Разговорные слова и сленг тоже "
        "не штрафуются.</p>"
        "<p style=\"margin:0 0 8px;\"><b>Подсветка:</b> цвет фона предложения показывает его уровень "
        "(зелёный / жёлтый / красный), а цветные слова с волнистым подчёркиванием внутри "
        "предложения — конкретные перегруженные формулировки. Наведите курсор на слово, чтобы "
        "увидеть категорию, баллы и почему так считается; готовые замены перечислены во вкладке "
        "«Рекомендации».</p>"
        "<p style=\"margin:0;\"><b>Модели:</b> «Правила» — только словарь и эвристики выше. "
        "«TF-IDF + логистическая регрессия» — обученный на размеченных примерах "
        "(126 синтетических сообщений) классификатор; его вероятности классов смешиваются с "
        "индексом правил: <code>0.55 × правила + 0.45 × (p₀×6 + p₁×40 + p₂×82)</code>. "
        "«rubert-tiny2» — опционально дообученный трансформер (в текущей поставке не обучен и "
        "требует torch/transformers). В режиме «Авто» берётся лучший доступный движок; "
        "если модель не установлена, используется TF-IDF или правила.</p>"
        "</div>"
    )


# ---------------------------------------------------------------------------
# Единая точка входа для интерфейса
# ---------------------------------------------------------------------------

def analyze_for_ui(
    text: str,
    *,
    analyzer: Optional[Analyzer] = None,
    use_paraphraser: bool = False,
) -> Dict[str, object]:
    """Полный цикл для UI: разбор + упрощение + готовые блоки отображения."""
    raw = "" if text is None else str(text)
    stripped = raw.strip()
    active_analyzer = analyzer or get_default_analyzer()
    if not stripped:
        empty_result = active_analyzer.analyze("")
        empty_sim = simplify_text("", analyzer=active_analyzer, use_paraphraser=False)
        return {
            "text": "",
            "result": empty_result,
            "simplification": empty_sim,
            "highlight_html": highlight_sentences_html(empty_result),
            "summary_html": summary_html(empty_result),
            "recommendations_html": recommendations_html(empty_result),
            "recommendations_markdown": recommendations_markdown(empty_result),
            "sentences_df": sentences_dataframe(empty_result),
            "simplified_markdown": simplified_markdown(empty_sim),
            "comparison_html": comparison_html(empty_sim),
        }
    result = active_analyzer.analyze(stripped)
    sim = simplify_text(
        stripped,
        analyzer=active_analyzer,
        use_paraphraser=use_paraphraser,
    )
    return {
        "text": stripped,
        "result": result,
        "simplification": sim,
        "highlight_html": highlight_sentences_html(result),
        "summary_html": summary_html(result),
        "recommendations_html": recommendations_html(result),
        "recommendations_markdown": recommendations_markdown(result),
        "sentences_df": sentences_dataframe(result),
        "simplified_markdown": simplified_markdown(sim),
        "comparison_html": comparison_html(sim),
    }


__all__ = [
    "LEVEL_COLORS",
    "LEVEL_BACKGROUNDS",
    "LEVEL_BORDERS",
    "ISSUE_COLORS",
    "UI_EXAMPLES",
    "analyze_for_ui",
    "comparison_html",
    "highlight_sentences_html",
    "methodology_html",
    "recommendations_html",
    "recommendations_markdown",
    "sentences_dataframe",
    "simplified_markdown",
    "summary_html",
]
