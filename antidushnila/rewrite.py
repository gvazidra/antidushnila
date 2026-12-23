"""Контекстные правки для упрощения: то, что нельзя сделать простой заменой.

Часть канцеляризмов («с целью», «является», «в рамках», «в соответствии с»…)
нельзя заменить одной строкой: после замены нужно поменять падеж зависимых
слов («в рамках подготовки» → «при подготовке», «паролем является фамилия» →
«пароль — фамилия»). Модуль делает такие правки с помощью морфологического
анализатора pymorphy3. Если pymorphy3 не установлен или разбор слова
неоднозначен, правка пропускается — текст не портится.

Здесь же — разбиение длинных предложений по безопасным границам
(«;», «, а затем», «, но», «, однако», «, поэтому» …).
"""

from __future__ import annotations

import re
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from .text_utils import WORD_RE

# (начало, конец, новый фрагмент) — координаты внутри предложения
Rewrite = Tuple[int, int, str]

# ---------------------------------------------------------------------------
# Морфология (ленивая загрузка pymorphy3)
# ---------------------------------------------------------------------------

_MORPH = None
_MORPH_LOADED = False


def get_morph():
    """Вернуть общий экземпляр pymorphy3.MorphAnalyzer или None, если его нет."""
    global _MORPH, _MORPH_LOADED
    if not _MORPH_LOADED:
        _MORPH_LOADED = True
        try:
            import pymorphy3

            _MORPH = pymorphy3.MorphAnalyzer()
        except Exception:  # pragma: no cover - зависит от окружения
            _MORPH = None
    return _MORPH


def morphology_available() -> bool:
    return get_morph() is not None


# ---------------------------------------------------------------------------
# Вспомогательные функции
# ---------------------------------------------------------------------------

_CYR_WORD_RE = re.compile(r"[А-Яа-яЁё]+(?:-[А-Яа-яЁё]+)*")
_VOWELS = set("аеёиоуыэюяАЕЁИОУЫЭЮЯ")
_ADJ_POS = {"ADJF", "PRTF"}


def apply_case(original: str, new: str) -> str:
    """Перенести регистр исходного слова на новое (ВСЕ ЗАГЛАВНЫЕ / С заглавной / строчные)."""
    if not new:
        return new
    letters = [c for c in original if c.isalpha()]
    if len(letters) > 1 and all(c.isupper() for c in letters):
        return new.upper()
    if original[:1].isupper():
        return new[:1].upper() + new[1:]
    return new


def _is_caps(word: str) -> bool:
    letters = [c for c in word if c.isalpha()]
    return len(letters) > 1 and all(c.isupper() for c in letters)


def _starts_sentence(sentence: str, pos: int) -> bool:
    """Стоит ли позиция в начале предложения (до неё только кавычки и пробелы)."""
    return not re.search(r"[A-Za-zА-Яа-яЁё0-9]", sentence[:pos])


def _inflectable(sentence: str, match: re.Match) -> bool:
    """Можно ли менять форму слова, не задев имя собственное или аббревиатуру.

    Проверка смысла сравнивает слова с заглавной буквы буквально, поэтому
    меняем только строчные слова и первое слово предложения в обычном регистре.
    Текст, набранный КАПСОМ целиком, тоже можно склонять: регистр сохраняется.
    """
    word = match.group(0)
    if word.islower():
        return True
    if _starts_sentence(sentence, match.start()) and word[1:].islower():
        return True
    return False


def _prep_v(next_word: str) -> str:
    low = next_word.lower()
    if len(low) > 1 and low[0] in "вф" and low[1] not in _VOWELS:
        return "во"
    return "в"


def _prep_o(next_word: str) -> str:
    low = next_word.lower()
    if low[:1] in "аоуэи":
        return "об"
    return "о"


def _next_words(sentence: str, pos: int, limit: int = 5) -> List[re.Match]:
    """Слова сразу после позиции, разделённые только пробелами (без знаков)."""
    result: List[re.Match] = []
    cursor = pos
    while len(result) < limit:
        m = WORD_RE.search(sentence, cursor)
        if not m:
            break
        gap = sentence[cursor : m.start()]
        if gap.strip():
            break
        result.append(m)
        cursor = m.end()
    return result


def _prev_words(sentence: str, pos: int, limit: int = 4) -> List[re.Match]:
    """Слова непосредственно перед позицией (ближайшее — первым)."""
    matches = [m for m in WORD_RE.finditer(sentence[:pos])]
    result: List[re.Match] = []
    cursor = pos
    for m in reversed(matches):
        gap = sentence[m.end() : cursor]
        if gap.strip():
            break
        result.append(m)
        cursor = m.start()
        if len(result) >= limit:
            break
    return result


def _pick_parse(word: str, case: str, pos_set: Sequence[str]):
    morph = get_morph()
    if morph is None or not _CYR_WORD_RE.fullmatch(word):
        return None
    for p in morph.parse(word.lower()):
        if p.tag.POS in pos_set and p.tag.case == case and p.score >= 0.05:
            return p
    return None


def _inflect_word(parse, case: str, original: str) -> Optional[str]:
    grammemes = {case}
    target = parse.inflect(grammemes)
    if target is None:
        return None
    word = target.word
    if "ё" not in original.lower():
        word = word.replace("ё", "е")
    return apply_case(original, word)


def _noun_phrase(
    sentence: str, words: Sequence[re.Match], src_case: str
) -> Optional[List[Tuple[re.Match, object]]]:
    """Именная группа «прилагательные* + существительное» в падеже src_case."""
    group: List[Tuple[re.Match, object]] = []
    for m in words:
        if not _inflectable(sentence, m):
            return None
        word = m.group(0)
        noun = _pick_parse(word, src_case, ("NOUN",))
        adj = _pick_parse(word, src_case, ("ADJF", "PRTF"))
        if noun is not None and (adj is None or noun.score >= adj.score):
            group.append((m, noun))
            return group
        if adj is not None:
            group.append((m, adj))
            continue
        return None
    return None


def _inflect_phrase(group, case: str) -> Optional[str]:
    noun_number = group[-1][1].tag.number
    parts: List[str] = []
    for m, parse in group:
        grammemes = {case}
        if parse.tag.POS in _ADJ_POS and noun_number == "plur":
            grammemes.add("plur")
        target = parse.inflect(grammemes)
        if target is None:
            return None
        word = target.word
        if "ё" not in m.group(0).lower():
            word = word.replace("ё", "е")
        parts.append(apply_case(m.group(0), word))
    return " ".join(parts)


def _phrase_after(
    sentence: str, pos: int, src_case: str, dst_case: str
) -> Optional[Tuple[int, str, str]]:
    """Найти группу после pos и вернуть (конец, новый текст, первое слово)."""
    words = _next_words(sentence, pos, limit=4)
    if not words:
        return None
    group = _noun_phrase(sentence, words, src_case)
    if not group:
        return None
    text = _inflect_phrase(group, dst_case)
    if not text:
        return None
    return group[-1][0].end(), text, text.split()[0]


def _is_infinitive(word: str) -> bool:
    morph = get_morph()
    if morph is not None and _CYR_WORD_RE.fullmatch(word):
        return any(p.tag.POS == "INFN" and p.score >= 0.1 for p in morph.parse(word.lower()))
    return bool(re.search(r"(?:ть|ти|чь|ться|тись|чься)$", word.lower()))


def _imperative_plural(word: str) -> Optional[str]:
    morph = get_morph()
    if morph is None or not _CYR_WORD_RE.fullmatch(word):
        return None
    for p in morph.parse(word.lower()):
        if p.tag.POS == "INFN":
            target = p.inflect({"impr", "excl", "plur"})
            if target is not None:
                return target.word
    return None


def _has_please(sentence: str) -> bool:
    return bool(re.search(r"(?<![\w-])пожалуйста(?![\w-])", sentence, re.IGNORECASE))


# ---------------------------------------------------------------------------
# Правила контекстных правок
# ---------------------------------------------------------------------------

# Простые замены, которым не нужен разбор соседних слов.
CONSTANT_REWRITES: Dict[str, str] = {
    "officialese.хочу отметить, что": "",
    "officialese.хочу сказать, что": "",
    "officialese.я хотел бы сказать, что": "",
    "officialese.хотелось бы сказать, что": "",
    "officialese.в соответствии с вышеизложенным": "поэтому",
    "officialese.учитывая вышеизложенное": "поэтому",
    "officialese.в связи с вышеизложенным": "поэтому",
    "officialese.в рамках реализации": "при выполнении",
}


def _with_comma(sentence: str, start: int, end: int, text: str) -> Rewrite:
    """Подчинительный союз посреди предложения отделяется запятой."""
    prefix = sentence[:start].rstrip()
    if prefix and (prefix[-1].isalnum() or prefix[-1] in "»\")"):
        return len(prefix), end, ", " + text
    return start, end, text


def _rw_s_celyu(sentence: str, start: int, end: int, found: str) -> Optional[Rewrite]:
    tail = re.match(r"\s+того\s*,?\s+чтобы(?![\w-])", sentence[end:], re.IGNORECASE)
    if tail:
        return _with_comma(sentence, start, end + tail.end(), apply_case(found, "чтобы"))
    words = _next_words(sentence, end, limit=3)
    if words:
        first = words[0].group(0)
        if _is_infinitive(first):
            return _with_comma(sentence, start, end, apply_case(found, "чтобы"))
        if get_morph() is None or _pick_parse(
            first, "gent", ("NOUN", "ADJF", "PRTF", "NPRO", "NUMR")
        ) is not None:
            return start, end, apply_case(found, "для")
        # «с целью 3 раза проверить код» → «чтобы 3 раза проверить код»
        if any(_is_infinitive(m.group(0)) for m in words[1:]):
            return _with_comma(sentence, start, end, apply_case(found, "чтобы"))
        return None
    # «с целью «обмана»» — после оборота кавычка: родительный падеж → «для»
    if re.match(r"\s*[«\"„(]", sentence[end:]):
        return start, end, apply_case(found, "для")
    return None


def _rw_case_phrase(
    prep_for: Callable[[str, object], str], src_case: str, dst_case: str
) -> Callable[[str, int, int, str], Optional[Rewrite]]:
    def rewrite(sentence: str, start: int, end: int, found: str) -> Optional[Rewrite]:
        res = _phrase_after(sentence, end, src_case, dst_case)
        if res is None:
            return None
        phrase_end, text, first = res
        prep = apply_case(found, prep_for(first, None))
        return start, phrase_end, f"{prep} {text}"

    return rewrite


# Процессы: «при подготовке», «при проведении», «при организации»
_PROCESS_NOUNS = frozenset(
    """подготовка проведение организация выполнение реализация разработка проверка
    обсуждение изучение написание создание оформление рассмотрение прохождение
    обучение планирование исследование тестирование внедрение""".split()
)
# Нормы и договорённости: «по договорённости», «по действующему законодательству»
_NORM_NOUNS = frozenset(
    """договорённость договоренность договор соглашение закон законодательство правило
    регламент требование условие положение приказ инструкция стандарт""".split()
)
# События, с которыми употребляется предлог «на»: «на конференции», «на семинаре»
_EVENT_NOUNS = frozenset(
    """конференция семинар встреча лекция занятие практика олимпиада выставка форум
    мероприятие урок экзамен собрание совещание презентация защита""".split()
)


def _rw_v_ramkah(sentence: str, start: int, end: int, found: str) -> Optional[Rewrite]:
    words = _next_words(sentence, end, limit=4)
    group = _noun_phrase(sentence, words, "gent") if words else None
    if not group:
        return None
    noun_lemma = group[-1][1].normal_form.replace("ё", "е")
    if noun_lemma in {n.replace("ё", "е") for n in _NORM_NOUNS}:
        text = _inflect_phrase(group, "datv")
        prep = "по"
    else:
        text = _inflect_phrase(group, "loct")
        if noun_lemma in _EVENT_NOUNS:
            prep = "на"
        elif noun_lemma in _PROCESS_NOUNS:
            prep = "при"
        else:
            prep = _prep_v(text.split()[0]) if text else "в"
    if not text:
        return None
    return start, group[-1][0].end(), f"{apply_case(found, prep)} {text}"


def _rw_na_osnovanii(sentence: str, start: int, end: int, found: str) -> Optional[Rewrite]:
    tail = re.match(r"\s+того\s*,?\s+что(?![\w-])", sentence[end:], re.IGNORECASE)
    if tail:
        return start, end + tail.end(), apply_case(found, "так как")
    res = _phrase_after(sentence, end, "gent", "datv")
    if res is not None:
        phrase_end, text, _ = res
        return start, phrase_end, f"{apply_case(found, 'по')} {text}"
    return None


def _rw_yavlyaetsya(sentence: str, start: int, end: int, found: str) -> Optional[Rewrite]:
    dash = "—"
    prev = _prev_words(sentence, start, limit=1)
    negated = bool(prev) and prev[0].group(0).lower() == "не"

    # 1) Прямой порядок: «X является важной частью Y» → «X — важная часть Y»
    res = _phrase_after(sentence, end, "ablt", "nomn")
    if res is not None:
        phrase_end, text, _ = res
        if negated:
            # «Это не является ошибкой» → «Это не ошибка»
            return start, phrase_end, text
        if _starts_sentence(sentence, start):
            return None
        return start, phrase_end, f"{dash} {text}"

    # 2) Краткое прилагательное: «Явка является обязательной» → «Явка обязательна»
    short = _short_adjective_after(sentence, start, end)
    if short is not None:
        return short

    # 3) Обратный порядок: «Паролем является фамилия» → «Пароль — фамилия»
    if negated:
        return None
    before = _prev_words(sentence, start, limit=3)
    if not before:
        return None
    group: List[Tuple[re.Match, object]] = []
    noun = _pick_parse(before[0].group(0), "ablt", ("NOUN",)) if _inflectable(sentence, before[0]) else None
    if noun is None:
        # «Наиболее актуальной является тема» → «Наиболее актуальна тема»
        return _short_adjective_before(sentence, start, end, before[0])
    group.append((before[0], noun))
    for m in before[1:]:
        if not _inflectable(sentence, m):
            break
        adj = _pick_parse(m.group(0), "ablt", ("ADJF", "PRTF"))
        if adj is None:
            break
        group.insert(0, (m, adj))
    text = _inflect_phrase(group, "nomn")
    if not text:
        return None
    # «является» должно быть последним в группе и перед подлежащим
    if not _next_words(sentence, end, limit=1):
        return None
    return group[0][0].start(), end, f"{text} {dash}"


def _short_form(adj, gender: Optional[str], number: str, original: str) -> Optional[str]:
    grammemes = {"ADJS", "plur"} if number == "plur" else {"ADJS", gender or "masc", "sing"}
    target = adj.inflect(grammemes)
    if target is None:
        return None
    word = target.word
    if "ё" not in original.lower():
        word = word.replace("ё", "е")
    return apply_case(original, word)


def _subject_before(sentence: str, pos: int):
    """Ближайшее существительное в именительном падеже левее pos (подлежащее)."""
    for m in _prev_words(sentence, pos, limit=8):
        parse = _pick_parse(m.group(0), "nomn", ("NOUN",))
        if parse is not None:
            return parse
    return None


def _short_adjective_after(sentence: str, start: int, end: int) -> Optional[Rewrite]:
    words = _next_words(sentence, end, limit=2)
    if not words or not _inflectable(sentence, words[0]):
        return None
    adj = _pick_parse(words[0].group(0), "ablt", ("ADJF",))
    if adj is None or adj.tag.POS != "ADJF" or "Apro" in adj.tag:
        return None
    if len(words) > 1 and _pick_parse(words[1].group(0), "ablt", ("NOUN",)) is not None:
        return None  # это именная группа, а не краткое прилагательное
    if adj.tag.number == "plur":
        gender, number = None, "plur"
    elif adj.tag.gender == "femn":
        gender, number = "femn", "sing"
    else:
        # «-ым» бывает и мужского, и среднего рода — род берём у подлежащего
        subject = _subject_before(sentence, start)
        if subject is None or subject.tag.number == "plur":
            return None
        gender, number = subject.tag.gender, "sing"
        if gender not in ("masc", "neut"):
            return None
    short = _short_form(adj, gender, number, words[0].group(0))
    if short is None:
        return None
    return start, words[0].end(), short


def _short_adjective_before(
    sentence: str, start: int, end: int, adj_match: re.Match
) -> Optional[Rewrite]:
    if not _inflectable(sentence, adj_match):
        return None
    adj = _pick_parse(adj_match.group(0), "ablt", ("ADJF",))
    if adj is None or "Apro" in adj.tag:
        return None
    words = _next_words(sentence, end, limit=3)
    subject = None
    for m in words:
        subject = _pick_parse(m.group(0), "nomn", ("NOUN",))
        if subject is not None:
            break
        if _pick_parse(m.group(0), "nomn", ("ADJF", "PRTF")) is None:
            return None
    if subject is None:
        return None
    short = _short_form(adj, subject.tag.gender, subject.tag.number, adj_match.group(0))
    if short is None:
        return None
    return adj_match.start(), end, short


def _rw_predstavlyaet_soboy(sentence: str, start: int, end: int, found: str) -> Optional[Rewrite]:
    if _starts_sentence(sentence, start):
        return None
    res = _phrase_after(sentence, end, "accs", "nomn")
    if res is None:
        return None
    phrase_end, text, _ = res
    return start, phrase_end, f"— {text}"


def _please_imperative(
    sentence: str, start: int, end: int, found: str, verb: re.Match
) -> Optional[Rewrite]:
    verb_end = verb.end()
    verb_word = verb.group(0)
    # Канцелярский глагол сразу заменяем простым: «прошу вас осуществить
    # проверку» → «проверьте, пожалуйста», «прошу вас осуществить» → «сделайте».
    from .rules import find_dictionary_matches

    for dm in find_dictionary_matches(sentence[verb.start() :]):
        # Только замена самого глагола («осуществить» → «сделать»): обороты вроде
        # «произвести проверку» меняют управление и обрабатываются словарём.
        if dm.start == 0 and dm.end == len(verb.group(0)) and dm.replacement and dm.entry.can_replace:
            plain = dm.replacement.split()
            if len(plain) == 1 and _is_infinitive(plain[0]):
                verb_word = plain[0]
                verb_end = verb.start() + dm.end
        break
    imperative = _imperative_plural(verb_word)
    if imperative is None:
        return None
    imperative = apply_case(found, imperative) if _starts_sentence(sentence, start) else imperative
    if _is_caps(verb.group(0)):
        imperative = imperative.upper()
    if _has_please(sentence):
        return start, verb_end, imperative
    follows_word = bool(re.match(r"\s+[A-Za-zА-Яа-яЁё0-9«\"(]", sentence[verb_end:]))
    please = "ПОЖАЛУЙСТА" if _is_caps(found) else "пожалуйста"
    suffix = f", {please}," if follows_word else f", {please}"
    return start, verb_end, imperative + suffix


def _rw_proshu_vas(sentence: str, start: int, end: int, found: str) -> Optional[Rewrite]:
    words = _next_words(sentence, end, limit=1)
    if words and _is_infinitive(words[0].group(0)):
        return _please_imperative(sentence, start, end, found, words[0])
    return None


def _rw_ne_mogli_by_vy(sentence: str, start: int, end: int, found: str) -> Optional[Rewrite]:
    words = _next_words(sentence, end, limit=1)
    if not words or not _is_infinitive(words[0].group(0)):
        return None
    if sentence.rstrip().endswith("?"):
        return start, end, apply_case(found, "можете")
    return _please_imperative(sentence, start, end, found, words[0])


def _rw_v_kolichestve(sentence: str, start: int, end: int, found: str) -> Optional[Rewrite]:
    if re.match(r"\s+\d", sentence[end:]):
        return start, end, ""
    return None


def _rw_po_voprosu(sentence: str, start: int, end: int, found: str) -> Optional[Rewrite]:
    res = _phrase_after(sentence, end, "gent", "loct")
    if res is None:
        return None
    phrase_end, text, first = res
    return start, phrase_end, f"{apply_case(found, _prep_o(first))} {text}"


def _rw_na_predmet(sentence: str, start: int, end: int, found: str) -> Optional[Rewrite]:
    res = _phrase_after(sentence, end, "gent", "accs")
    if res is None:
        return None
    phrase_end, text, _ = res
    return start, phrase_end, f"{apply_case(found, 'на')} {text}"


_REWRITERS: Dict[str, Callable[[str, int, int, str], Optional[Rewrite]]] = {
    "officialese.с целью": _rw_s_celyu,
    "officialese.в рамках": _rw_v_ramkah,
    "officialese.в соответствии с": _rw_case_phrase(lambda w, _p: "по", "ablt", "datv"),
    "officialese.на основании": _rw_na_osnovanii,
    "officialese.является": _rw_yavlyaetsya,
    "officialese.представляет собой": _rw_predstavlyaet_soboy,
    "officialese.прошу вас": _rw_proshu_vas,
    "officialese.не могли бы вы": _rw_ne_mogli_by_vy,
    "officialese.в части": _rw_case_phrase(lambda w, _p: "по", "gent", "datv"),
    "officialese.в плане": _rw_case_phrase(lambda w, _p: _prep_v(w), "gent", "loct"),
    "officialese.в контексте": _rw_case_phrase(lambda w, _p: _prep_v(w), "gent", "loct"),
    "officialese.в области": _rw_case_phrase(lambda w, _p: _prep_v(w), "gent", "loct"),
    "officialese.в сфере": _rw_case_phrase(lambda w, _p: _prep_v(w), "gent", "loct"),
    "officialese.по вопросу": _rw_po_voprosu,
    "officialese.на предмет": _rw_na_predmet,
    "officialese.в количестве": _rw_v_kolichestve,
}


_SKIP = None  # для читаемости: правка не подходит → оборот пропускается


def _rw_v_svyazi_s(sentence: str, start: int, end: int, found: str) -> Optional[Rewrite]:
    """«в связи с болезнью» → «из-за болезни», «, в связи с чем» → «, поэтому»."""
    tail = re.match(r"\s+чем(?![\w-])", sentence[end:], re.IGNORECASE)
    if tail:
        return start, end + tail.end(), apply_case(found, "поэтому")
    res = _phrase_after(sentence, end, "ablt", "gent")
    if res is None:
        return _SKIP
    phrase_end, text, _ = res
    return start, phrase_end, f"{apply_case(found, 'из-за')} {text}"


def _rw_posredstvom(sentence: str, start: int, end: int, found: str) -> Optional[Rewrite]:
    """«посредством электронной почты» → «через электронную почту»."""
    res = _phrase_after(sentence, end, "gent", "accs")
    if res is None:
        return _SKIP
    phrase_end, text, _ = res
    return start, phrase_end, f"{apply_case(found, 'через')} {text}"


_NEED_FORMS = {"masc": "нужен", "femn": "нужна", "neut": "нужно", "plur": "нужны"}


def _rw_if_needed(sentence: str, start: int, end: int, found: str) -> Optional[Rewrite]:
    """«в случае необходимости» / «при необходимости» → «если нужно».

    «В случае необходимости могу помочь» → «Если нужно, могу помочь»;
    «в случае необходимости уточнения данных прошу…» →
    «если нужно уточнение данных, прошу…».
    """
    words = _next_words(sentence, end, limit=4)
    group = _noun_phrase(sentence, words, "gent") if words else None
    head = apply_case(found, "если")
    phrase_end = end
    if group:
        text = _inflect_phrase(group, "nomn")
        if not text:
            return _SKIP
        noun = group[-1][1].inflect({"nomn"})
        key = "plur" if noun is not None and noun.tag.number == "plur" else group[-1][1].tag.gender
        need = _NEED_FORMS.get(key or "", "нужно")
        body = f"{head} {need} {text}"
        phrase_end = group[-1][0].end()
        # Родительные дополнения остаются как есть: «уточнение данных»
        for m in _next_words(sentence, phrase_end, limit=4):
            if _pick_parse(m.group(0), "gent", ("NOUN", "ADJF", "PRTF", "NPRO")) is None:
                break
            if _is_infinitive(m.group(0)):
                break
            body += sentence[phrase_end : m.end()]
            phrase_end = m.end()
    else:
        body = f"{head} нужно"
    # Запятая после придаточного, если дальше идёт главная часть
    if re.match(r"\s+[A-Za-zА-Яа-яЁё0-9«\"(]", sentence[phrase_end:]):
        body += ","
    return _with_comma(sentence, start, phrase_end, body)


_DICTIONARY_OVERRIDES: Dict[str, Callable[[str, int, int, str], Optional[Rewrite]]] = {
    "officialese.в связи с": _rw_v_svyazi_s,
    "officialese.посредством": _rw_posredstvom,
    "officialese.в случае необходимости": _rw_if_needed,
    "officialese.при необходимости": _rw_if_needed,
    "officialese.по мере необходимости": _rw_if_needed,
}


def _rw_verbal_noun(
    sentence: str, start: int, end: int, found: str, replacement: str
) -> Optional[Rewrite]:
    """«провести проверку документов» → «проверить документы» (род. → вин. падеж)."""
    res = _phrase_after(sentence, end, "gent", "accs")
    if res is None:
        return None  # дополнения в родительном нет — словарная замена подходит
    phrase_end, text, _ = res
    return start, phrase_end, f"{apply_case(found, replacement)} {text}"


def _is_verb_for_noun_phrase(found: str, replacement: Optional[str]) -> bool:
    """Оборот «глагол + отглагольное существительное», заменяемый одним глаголом."""
    morph = get_morph()
    if morph is None or not replacement or " " in replacement:
        return False
    words = WORD_RE.findall(found)
    if len(words) < 2:
        return False
    last = morph.parse(words[-1].lower())[0]
    repl = morph.parse(replacement.lower())[0]
    return last.tag.POS == "NOUN" and repl.tag.POS in ("INFN", "VERB")


def override_dictionary_rewrite(
    sentence: str, rule: str, start: int, end: int, replacement: Optional[str] = None
) -> Optional[Rewrite]:
    """Уточнить словарную замену, если она не подходит по контексту.

    «является важной» → «важна» верно в «Задача является важной», но не в
    «Проект является важной частью курса»: там прилагательное относится к
    существительному, и правильно «Проект — важная часть курса».
    Возвращает правку взамен словарной, ``(start, start, "")`` — чтобы
    пропустить оборот, или None — словарная замена подходит.
    """
    if get_morph() is None:
        return None
    handler = _DICTIONARY_OVERRIDES.get(rule)
    if handler is not None:
        try:
            rewrite = handler(sentence, start, end, sentence[start:end])
        except Exception:
            rewrite = None
        return rewrite if rewrite is not None else (start, start, "")
    if _is_verb_for_noun_phrase(sentence[start:end], replacement):
        try:
            return _rw_verbal_noun(sentence, start, end, sentence[start:end], replacement or "")
        except Exception:
            return None
    if not rule.startswith("officialese.является "):
        return None
    words = _next_words(sentence, end, limit=1)
    if not words or _pick_parse(words[0].group(0), "ablt", ("NOUN",)) is None:
        return None
    verb_end = start + len("является")
    try:
        rewrite = _rw_yavlyaetsya(sentence, start, verb_end, sentence[start:verb_end])
    except Exception:
        rewrite = None
    return rewrite if rewrite is not None else (start, start, "")


def contextual_rewrite(sentence: str, rule: str, start: int, end: int) -> Optional[Rewrite]:
    """Подобрать правку для оборота без простой замены.

    Возвращает (начало, конец, новый текст) в координатах предложения или None,
    если безопасной правки нет. Пустая строка означает удаление оборота.
    """
    found = sentence[start:end]
    if rule in CONSTANT_REWRITES:
        return start, end, apply_case(found, CONSTANT_REWRITES[rule])
    handler = _REWRITERS.get(rule)
    if handler is None:
        return None
    try:
        return handler(sentence, start, end, found)
    except Exception:  # морфология не должна ронять упрощение
        return None


# ---------------------------------------------------------------------------
# Разбиение длинных предложений
# ---------------------------------------------------------------------------

# Граница → начало нового предложения
_SPLIT_POINTS: Sequence[Tuple[str, str]] = (
    (r"\s*;\s+", ""),
    (r",\s+а\s+затем\s+", "затем"),
    (r",\s+а\s+потом\s+", "потом"),
    (r",\s+но\s+", "но"),
    (r",\s+однако\s+", "однако"),
    (r",\s+поэтому\s+", "поэтому"),
    (r",\s+причём\s+", "причём"),
    (r",\s+причем\s+", "причем"),
    (r",\s+а\s+также\s+", "также"),
)
_SPLIT_RE = re.compile(
    "|".join(f"(?P<p{i}>{pattern})" for i, (pattern, _) in enumerate(_SPLIT_POINTS)),
    re.IGNORECASE,
)
MIN_SPLIT_PART_WORDS = 5


def _depth_map(sentence: str) -> List[int]:
    """Глубина вложенности скобок и кавычек для каждой позиции."""
    depth = 0
    result: List[int] = []
    for ch in sentence:
        if ch in "(«“":
            depth += 1
        result.append(depth)
        if ch in ")»”" and depth > 0:
            depth -= 1
    return result


def split_long_sentence(
    sentence: str, min_words: int
) -> Tuple[str, List[Tuple[int, int, str, str]]]:
    """Разбить длинное предложение на несколько по безопасным границам.

    Возвращает новый текст и список правок (начало, конец, было, стало)
    в координатах исходного предложения.
    """
    if len(WORD_RE.findall(sentence)) < min_words:
        return sentence, []
    depth = _depth_map(sentence)
    edits: List[Tuple[int, int, str, str]] = []
    last = 0
    for m in _SPLIT_RE.finditer(sentence):
        if depth[m.start()] > 0:
            continue
        left_words = len(WORD_RE.findall(sentence[last : m.start()]))
        right_words = len(WORD_RE.findall(sentence[m.end() :]))
        if left_words < MIN_SPLIT_PART_WORDS or right_words < MIN_SPLIT_PART_WORDS:
            continue
        idx = int(m.lastgroup[1:])
        lead = _SPLIT_POINTS[idx][1]
        before = m.group(0)
        if lead:
            lead_text = lead.upper() if _is_caps(before) else lead[:1].upper() + lead[1:]
            after = f". {lead_text} "
        else:
            after = ". "
        edits.append((m.start(), m.end(), before, after))
        last = m.end()
    if not edits:
        return sentence, []
    pieces: List[str] = []
    cursor = 0
    for s, e, _before, after in edits:
        pieces.append(sentence[cursor:s])
        pieces.append(after)
        cursor = e
    pieces.append(sentence[cursor:])
    return "".join(pieces), edits


__all__ = [
    "CONSTANT_REWRITES",
    "apply_case",
    "contextual_rewrite",
    "override_dictionary_rewrite",
    "get_morph",
    "morphology_available",
    "split_long_sentence",
]
