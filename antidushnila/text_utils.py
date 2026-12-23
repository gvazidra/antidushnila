"""Базовая обработка русского текста: предложения, слова, нормализация, PII."""

from __future__ import annotations

import re
from typing import List, Sequence, Tuple

# Слово: буквы/цифры, допускается внутренний дефис.
WORD_RE = re.compile(r"[A-Za-zА-Яа-яЁё0-9]+(?:-[A-Za-zА-Яа-яЁё0-9]+)*")
LETTER_WORD_RE = re.compile(r"^[A-Za-zА-Яа-яЁё-]+$")

# Сокращения, после которых точка обычно НЕ завершает предложение.
NON_TERMINAL_ABBREVIATIONS = {
    "г", "гг", "в", "вв", "н", "э", "стр", "с", "ул", "д", "кв", "руб", "коп",
    "им", "тыс", "млн", "млрд", "проф", "доц", "акад", "рис", "табл", "гл",
    "пп", "ч", "см", "ср", "напр", "т", "п", "е", "к", "др", "пр", "т.д", "т.п",
}
# Цепочки вида «т. д.», «т. е.», «т. к.» перед заглавной буквой всё же
# считаются концом предложения («купил хлеб и т. д. Потом пошёл домой»).
CHAIN_ABBREVIATIONS = {"д", "п", "е", "к"}

CLOSING_CHARS = "»\"')]}”’"
OPENING_CHARS = "«\"'([{“‘—–-"
SENTENCE_TERMINATORS = ".!?…"

STOPWORDS = frozenset(
    """
    и в во не что он на я с со как а то все всё она так его но да ты к у же вы за бы по
    только ее её мне было вот от меня еще ещё нет о об обо из ему теперь когда даже ну
    вдруг ли если уже или ни быть был была было были него до вас нибудь опять уж вам ведь
    там потом себя ничего ей может они тут где есть надо ней для мы тебя их чем была сам
    чтоб без будто чего раз тоже себе под будет ж тогда кто этот того потому этого какой
    совсем ним здесь тем чтобы мой моя моё мое твой твоя твоё твое свой своя своё свое наш
    наша наше наши ваш ваша ваше ваши тот та те такой такая такое такие весь вся всё все
    они оно мы вы ты я нас них ним ней нему неё нее через после перед между около возле
    также очень просто можно нужно который которая которое которые которого которой которых
    которым которыми которую поэтому при про над изо подо тебе нам им эта эти этих этим
    этих тому тем той ту тою ой ая ое ые ие ый ий ую юю ом ем ам ям ах ях ов ев
    пожалуйста спасибо привет здравствуйте добрый день вечер утро
    """.split()
)

# Список окончаний для очень лёгкого «стемминга» (сравнение повторов и смысла).
_STEM_ENDINGS = sorted(
    {
        "иями", "ями", "ами", "ого", "его", "ому", "ему", "ыми", "ими", "ией", "иях",
        "иям", "ием", "ию", "ия", "ие", "ии", "ых", "их", "ая", "яя", "ое", "ее",
        "ые", "ой", "ей", "ую", "юю", "ом", "ем", "ам", "ям", "ах", "ях", "ов", "ев",
        "ий", "ый", "ать", "ять", "ить", "еть", "уть", "ыть", "ют", "ут", "ат", "ят",
        "ет", "ёт", "ит", "ешь", "ишь", "ла", "ло", "ли", "л", "а", "я", "о", "е",
        "ы", "и", "у", "ю", "ь", "й",
    },
    key=len,
    reverse=True,
)


def normalize_space(text: str) -> str:
    """Убрать zero-width символы, неразрывные пробелы; схлопнуть пробелы."""
    if not text:
        return ""
    text = text.replace("\u00a0", " ").replace("\ufeff", "").replace("\u200b", "")
    return re.sub(r"[ \t]+", " ", text).strip()


def normalize_for_match(text: str) -> str:
    """Нормализация для сравнения: нижний регистр, ё→е, только буквы и цифры."""
    text = (text or "").lower().replace("ё", "е")
    return " ".join(WORD_RE.findall(text))


def words(text: str) -> List[str]:
    """Слова и числа текста в исходном виде."""
    return WORD_RE.findall(text or "")


def word_count(text: str) -> int:
    """Количество слов (числительные и числа считаются словами)."""
    return len(words(text))


def content_words(text: str) -> List[str]:
    """Знаменательные слова (без стоп-слов), в нижнем регистре."""
    result = []
    for token in words(text):
        low = token.lower().replace("ё", "е")
        if len(low) >= 3 and low not in STOPWORDS and not low.isdigit():
            result.append(low)
    return result


def stem(word: str) -> str:
    """Упрощённая основа слова (без полноценной морфологии)."""
    w = (word or "").lower().replace("ё", "е")
    if len(w) <= 4:
        return w
    for ending in _STEM_ENDINGS:
        if w.endswith(ending) and len(w) - len(ending) >= 4:
            return w[: -len(ending)]
    return w


def stems(text: str) -> List[str]:
    """Основы знаменательных слов текста."""
    return [stem(w) for w in content_words(text)]


_CHAIN_ABBR_RE = re.compile(r"((?:[A-Za-zА-Яа-яЁё]\.\s*)+[A-Za-zА-Яа-яЁё])$")
_CHAIN_WINDOW = 64


def is_abbreviation_before_dot(text: str, dot_pos: int) -> Tuple[bool, bool]:
    """Проверить, стоит ли перед точкой сокращение.

    Возвращает пару (это_сокращение, это_цепочка_вида_т.д.).
    """
    # Цепочки сокращений короткие — смотрим только хвост перед точкой, иначе
    # поиск по всему префиксу делает разбиение длинного текста квадратичным.
    prefix = text[max(0, dot_pos - _CHAIN_WINDOW) : dot_pos]
    # Цепочка сокращений: «т.д.», «т. е.», «и т. п.»
    chain = _CHAIN_ABBR_RE.search(prefix)
    if chain:
        parts = re.findall(r"[A-Za-zА-Яа-яЁё]", chain.group(1))
        if (
            len(parts) >= 2
            and parts[-1].lower() in CHAIN_ABBREVIATIONS
            and all(part.islower() for part in parts)
        ):
            return True, True

    i = dot_pos - 1
    while i >= 0 and text[i].isalpha():
        i -= 1
    chunk = text[i + 1 : dot_pos]
    if not chunk:
        return False, False
    if len(chunk) == 1 and chunk.isalpha() and chunk.isupper():
        # Инициал: «А. С. Пушкин»
        return True, False
    token = chunk.lower()
    return (token.isalpha() and token in NON_TERMINAL_ABBREVIATIONS), False


def split_sentence_spans(text: str) -> List[Tuple[int, int]]:
    """Разбить текст на предложения, вернув пары (начало, конец) в исходной строке.

    Пробелы между предложениями в спаны не входят; конкатенация текста по
    спанам вместе с промежутками даёт исходный текст без изменений.
    """
    if not text or not text.strip():
        return []
    n = len(text)
    spans: List[Tuple[int, int]] = []
    start = 0
    i = 0

    def skip_ws(pos: int) -> int:
        while pos < n and text[pos].isspace():
            pos += 1
        return pos

    start = skip_ws(start)
    while i < n:
        ch = text[i]
        if ch not in SENTENCE_TERMINATORS:
            i += 1
            continue

        # Собираем серию знаков препинания («?!», «...»)
        j = i
        while j + 1 < n and text[j + 1] in SENTENCE_TERMINATORS:
            j += 1
        end = j + 1
        # Закрывающие кавычки/скобки сразу после знака принадлежат предложению
        while end < n and text[end] in CLOSING_CHARS:
            end += 1

        next_pos = skip_ws(end)
        is_end = next_pos >= n
        if not is_end:
            nxt = text[next_pos]
            # Следующее предложение начинается с заглавной буквы, цифры,
            # открывающей кавычки/скобки или тире.
            starts_new = nxt.isupper() or nxt.isdigit() or nxt in OPENING_CHARS
            if not starts_new:
                i = j + 1
                continue

            # Точка после сокращения/инициала обычно не завершает предложение
            if ch == "." and end == j + 1:
                is_abbr, is_chain = is_abbreviation_before_dot(text, i)
                if is_abbr and not is_chain:
                    i = j + 1
                    continue
                if is_abbr and is_chain and not nxt.isupper():
                    i = j + 1
                    continue

        # Конец предложения
        seg_start = start
        seg_end = end
        # Обрезаем хвостовые пробелы (на всякий случай)
        while seg_end > seg_start and text[seg_end - 1].isspace():
            seg_end -= 1
        if seg_end > seg_start:
            spans.append((seg_start, seg_end))
        start = skip_ws(end)
        i = end if end > i else i + 1
        if start >= n:
            break
        i = max(i, start)

    if start < n:
        seg_end = n
        while seg_end > start and text[seg_end - 1].isspace():
            seg_end -= 1
        if seg_end > start:
            spans.append((start, seg_end))
    return spans


def split_sentences(text: str) -> List[str]:
    """Разбить текст на предложения (строки)."""
    return [text[s:e] for s, e in split_sentence_spans(text)]


def reconstruct_from_spans(text: str, spans: Sequence[Tuple[int, int]]) -> str:
    """Собрать текст из спанов (для проверок корректности разбиения)."""
    if not spans:
        return text if not text.strip() else ""
    parts = []
    prev = 0
    for s, e in spans:
        parts.append(text[prev:s])
        parts.append(text[s:e])
        prev = e
    parts.append(text[prev:])
    return "".join(parts)


# --- Персональные данные ----------------------------------------------------

_EMAIL_RE = re.compile(r"\b[\w.+-]+@[\w-]+(?:\.[\w-]+)+\b", re.UNICODE)
_URL_RE = re.compile(r"(?:https?://|www\.)\S+", re.IGNORECASE)
_PHONE_RE = re.compile(
    r"(?<![\w])(?:\+?7|8)[\s\-()]*\d{3}[\s\-()]*\d{3}[\s\-]*\d{2}[\s\-]*\d{2}(?!\w)"
)
_CARD_RE = re.compile(r"(?<!\d)(?:\d[ -]?){13,19}(?!\d)")

PII_REPLACEMENTS = ("[EMAIL]", "[PHONE]", "[URL]", "[CARD]")


def scrub_pii(text: str) -> str:
    """Заменить e-mail, телефоны, ссылки и длинные номера на маркеры."""
    if not text:
        return ""
    text = _EMAIL_RE.sub("[EMAIL]", text)
    text = _URL_RE.sub("[URL]", text)
    text = _PHONE_RE.sub("[PHONE]", text)
    text = _CARD_RE.sub("[CARD]", text)
    return text


def contains_pii(text: str) -> bool:
    """Есть ли в тексте персональные данные по нашим шаблонам."""
    return scrub_pii(text) != (text or "")


def text_overlap_ratio(original: str, candidate: str) -> float:
    """Доля основ знаменательных слов оригинала, сохранившихся в кандидате."""
    orig = stems(original)
    if not orig:
        return 1.0
    cand = set(stems(candidate))
    return sum(1 for s in orig if s in cand) / len(orig)


def extract_numbers(text: str) -> List[str]:
    """Числовые токены текста (для проверки сохранения фактов)."""
    return re.findall(r"\d+(?:[.,:]\d+)*", text or "")


def extract_proper_nouns(text: str) -> List[str]:
    """Слова с заглавной буквы, не являющиеся началом предложения."""
    result: List[str] = []
    spans = split_sentence_spans(text)
    for s, e in spans:
        sentence = text[s:e]
        for idx, match in enumerate(WORD_RE.finditer(sentence)):
            token = match.group(0)
            if idx == 0:
                continue
            if any(ch.isupper() for ch in token):
                # Полностью заглавные аббревиатуры (МГУ, РФ) тоже считаем важными
                result.append(token)
    return result


def extract_negations(text: str) -> List[str]:
    """Отрицательные частицы и слова."""
    pattern = re.compile(
        r"(?<![\w-])(не|ни|нет|нельзя|невозможно|никогда|ничего|никто|никак|никуда|"
        r"нигде|некуда|негде|без)(?![\w-])",
        re.IGNORECASE,
    )
    return [m.group(0).lower().replace("ё", "е") for m in pattern.finditer(text or "")]
