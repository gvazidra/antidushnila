"""Правила анализа речевой перегруженности и словарь канцеляризмов.

Компонент полностью детерминированный и не требует нейросетей. Он решает
три задачи:
    * находит в предложениях канцеляризмы, плеоназмы, вводные слова,
      повторы, пассивные конструкции и признаки синтаксической сложности;
    * рассчитывает «сырой» балл и индекс перегруженности 0–100;
    * хранит для каждого оборота безопасную замену для модуля упрощения.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from .config import clamp_index, level_from_index
from .text_utils import (
    STOPWORDS,
    WORD_RE,
    content_words,
    split_sentence_spans,
    stem,
    word_count,
)

# ---------------------------------------------------------------------------
# Категории замечаний
# ---------------------------------------------------------------------------

CATEGORY_TITLES: Dict[str, str] = {
    "officialese": "Канцеляризм",
    "pleonasm": "Лишние слова (плеоназм)",
    "filler": "Вводная фраза / слово-паразит",
    "passive": "Пассивная конструкция",
    "repetition": "Повтор",
    "long_sentence": "Длинное предложение",
    "clauses": "Сложная конструкция",
    "punctuation": "Перегруженная пунктуация",
    "long_words": "Длинные слова",
}

# Базовые баллы за одну единицу тяжести (severity) замечания.
CATEGORY_POINTS: Dict[str, float] = {
    "officialese": 20.0,
    "pleonasm": 16.0,
    "filler": 9.0,
    "passive": 8.0,
    "repetition": 11.0,
    "long_sentence": 12.0,
    "clauses": 12.0,
    "punctuation": 6.0,
    "long_words": 8.0,
}

# Приоритет при совпадении границ (канцеляризм важнее пассивной конструкции)
_CATEGORY_PRIORITY = {
    "officialese": 3,
    "pleonasm": 3,
    "filler": 3,
    "passive": 1,
}

# Пороговые значения для «сложных» предложений
LONG_SENTENCE_WORDS = 24
CLAUSE_MIN_WORDS = 12
CLAUSE_MIN_COUNT = 3
LONG_WORD_LENGTH = 13
LONG_WORD_MIN_COUNT = 2
LONG_WORD_MIN_SHARE = 0.12


@dataclass(frozen=True)
class RuleEntry:
    """Словарная статья: шаблон, замена и вес."""

    rule: str
    category: str
    phrase: str  # каноническая запись оборота (для документации)
    pattern: re.Pattern
    replacement: Optional[str]
    severity: float
    hint: Optional[str] = None
    priority: int = 3
    can_replace: bool = True


@dataclass
class Issue:
    """Найденная проблема в конкретном фрагменте текста."""

    rule: str
    category: str
    title: str
    phrase: str
    start: int
    end: int
    sentence_index: int
    severity: float
    points: float
    replacement: Optional[str]
    message: str

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class RuleSentenceResult:
    """Результат проверки одного предложения по правилам."""

    sentence_index: int
    text: str
    start: int
    end: int
    word_count: int
    raw_score: float
    index: int
    level: int
    issues: List[Issue] = field(default_factory=list)

    def to_dict(self) -> dict:
        data = asdict(self)
        data["level_label"] = ("Низкая", "Средняя", "Высокая")[self.level]
        data["issues"] = [i.to_dict() for i in self.issues]
        return data


@dataclass
class RuleReport:
    """Результат проверки всего сообщения по правилам."""

    text: str
    word_count: int
    sentence_count: int
    raw_score: float
    index: int
    level: int
    sentences: List[RuleSentenceResult] = field(default_factory=list)
    issues: List[Issue] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "text": self.text,
            "word_count": self.word_count,
            "sentence_count": self.sentence_count,
            "raw_score": round(self.raw_score, 3),
            "index": self.index,
            "level": self.level,
            "sentences": [s.to_dict() for s in self.sentences],
            "issues": [i.to_dict() for i in self.issues],
        }


# ---------------------------------------------------------------------------
# Построение регулярных выражений для словарных оборотов
# ---------------------------------------------------------------------------

def _word_regex(word: str) -> str:
    """Шаблон слова: «е» и «ё» взаимозаменяемы, регистр не важен."""
    parts: List[str] = []
    for ch in word.lower():
        if ch in ("е", "ё"):
            parts.append("[её]")
        else:
            parts.append(re.escape(ch))
    return "".join(parts)


def phrase_to_pattern(phrase: str) -> str:
    """Превратить словосочетание в regex с необязательной запятой.

    Пример: «стоит отметить, что» → «стоит\\s*,?\\s+отметить\\s*,?\\s+что».
    Запятая в канонической записи считается необязательной, поэтому шаблон
    находит оборот и с запятой, и без неё, и с «ё» вместо «е».
    """
    tokens = re.findall(r"[A-Za-zА-Яа-яЁё0-9-]+|,", phrase.strip())
    parts: List[str] = []
    prev: Optional[str] = None
    for token in tokens:
        if token == ",":
            parts.append(r"\s*,?")
        else:
            if prev is not None:
                parts.append(r"\s*" if prev == "," else r"\s+")
            parts.append(_word_regex(token))
        prev = token
    body = "".join(parts)
    return rf"(?<![\w-]){body}(?![\w-])"


# ---------------------------------------------------------------------------
# Словарь оборотов
# ---------------------------------------------------------------------------

ENTRIES: List[RuleEntry] = []
_ENTRY_INDEX: Dict[Tuple[str, str], RuleEntry] = {}


def _add_phrase(
    rule: str,
    category: str,
    phrase: str,
    replacement: Optional[str] = None,
    severity: float = 1.0,
    hint: Optional[str] = None,
    pattern: Optional[str] = None,
    can_replace: bool = True,
) -> None:
    regex = pattern if pattern is not None else phrase_to_pattern(phrase)
    compiled = re.compile(regex, re.IGNORECASE | re.UNICODE)
    entry = RuleEntry(
        rule=rule,
        category=category,
        phrase=phrase,
        pattern=compiled,
        replacement=replacement,
        severity=float(severity),
        hint=hint,
        priority=_CATEGORY_PRIORITY.get(category, 1),
        can_replace=can_replace and replacement is not None,
    )
    ENTRIES.append(entry)
    _ENTRY_INDEX[(rule, phrase)] = entry


def _add_forms(
    rule: str,
    category: str,
    forms: Sequence[Tuple[str, Optional[str]]],
    severity: float,
    hint: Optional[str] = None,
    can_replace: bool = True,
) -> None:
    for phrase, replacement in forms:
        _add_phrase(
            rule,
            category,
            phrase,
            replacement=replacement,
            severity=severity,
            hint=hint,
            can_replace=can_replace,
        )


def _add_regex(
    rule: str,
    category: str,
    phrase: str,
    pattern: str,
    replacement: Optional[str],
    severity: float,
    hint: Optional[str] = None,
    can_replace: bool = True,
) -> None:
    _add_phrase(
        rule,
        category,
        phrase,
        replacement=replacement,
        severity=severity,
        hint=hint,
        pattern=pattern,
        can_replace=can_replace,
    )


def _build_dictionary() -> None:
    """Заполнить словарь оборотов (вызывается один раз при импорте)."""
    if ENTRIES:
        return

    # --- Канцеляризмы с безопасной автозаменой ---------------------------
    o = "officialese"
    for phrase, repl, sev in [
        ("в целях", "для", 1.2),
        ("на сегодняшний день", "сегодня", 1.2),
        ("на сегодняшний", "сегодняшний", 1.2),
        ("на данный момент", "сейчас", 1.1),
        ("в настоящее время", "сейчас", 1.2),
        ("в данный момент", "сейчас", 1.1),
        ("на текущий момент", "сейчас", 1.0),
        ("в текущий момент", "сейчас", 1.0),
        ("в связи с тем, что", "так как", 1.3),
        ("ввиду того, что", "потому что", 1.3),
        ("в силу того, что", "потому что", 1.3),
        ("вследствие того, что", "потому что", 1.3),
        ("по причине того, что", "потому что", 1.3),
        ("из-за того, что", "потому что", 0.9),
        ("несмотря на тот факт, что", "хотя", 1.4),
        ("несмотря на то, что", "хотя", 1.1),
        ("в соответствии с действующим законодательством", "по закону", 1.2),
        ("в установленном порядке", "как положено", 1.2),
        ("надлежащим образом", "как надо", 1.2),
        ("должным образом", "как надо", 1.1),
        ("в полной мере", "полностью", 1.0),
        ("в значительной степени", "сильно", 1.0),
        ("в определённой степени", "отчасти", 1.0),
        ("в некоторой степени", "немного", 1.0),
        ("принимая во внимание", "учитывая", 1.1),
        ("в связи с этим", "поэтому", 0.8),
        ("в этой связи", "поэтому", 0.9),
        ("в связи с", "из-за", 0.8),
        ("по причине", "из-за", 0.8),
        ("ввиду", "из-за", 0.9),
        ("в силу", "из-за", 0.8),
        ("в конечном итоге", "в итоге", 1.0),
        ("в конечном счёте", "в итоге", 0.9),
        ("до настоящего времени", "до сих пор", 0.9),
        ("вплоть до настоящего момента", "до сих пор", 1.2),
        ("до настоящего момента", "до сих пор", 0.9),
        ("в ближайшее время", "скоро", 0.7),
        ("в самое ближайшее время", "скоро", 1.0),
        ("в недалеком будущем", "скоро", 0.8),
        ("в общей сложности", "всего", 0.7),
        ("в случае необходимости", "если нужно", 1.0),
        ("по мере необходимости", "если нужно", 0.9),
        ("при необходимости", "если нужно", 0.7),
        ("в случае, если", "если", 0.9),
        ("на постоянной основе", "постоянно", 1.0),
        ("на регулярной основе", "регулярно", 1.0),
        ("в оперативном порядке", "быстро", 1.1),
        ("в индивидуальном порядке", "отдельно", 1.0),
        ("в обязательном порядке", "обязательно", 1.0),
        ("в добровольном порядке", "добровольно", 1.0),
        ("в кратчайшие сроки", "быстро", 1.0),
        ("в максимально сжатые сроки", "быстро", 1.2),
        ("касательно", "насчёт", 1.0),
        ("посредством", "через", 0.9),
        ("по состоянию на", "на", 0.9),
        ("по истечении", "после", 0.7),
        ("в ходе", "во время", 0.6),
        ("в процессе", "во время", 0.7),
        ("по итогам", "после", 0.7),
        ("беря во внимание", "учитывая", 1.0),
    ]:
        _add_phrase(f"officialese.{phrase}", o, phrase, replacement=repl, severity=sev)

    # Обороты, для которых автозамена может испортить грамматику:
    # выводим рекомендацию без автоматической замены.
    for phrase, sev, hint, repl in [
        ("в соответствии с вышеизложенным", 1.3, "Замените на «поэтому» или «исходя из этого» и перестройте фразу, чтобы она звучала естественно.", None),
        ("учитывая вышеизложенное", 1.2, "Скажите проще: «поэтому» или «с учётом сказанного».", None),
        ("в связи с вышеизложенным", 1.3, "Скажите проще: «поэтому» или «из-за этого».", None),
        ("в рамках", 1.2, "Скажите проще: «в» + предложный падеж («в проекте»), «при» + предложный («при подготовке») или «для» + родительный («для подготовки»).", None),
        ("с целью", 1.2, "Замените на «для» + родительный падеж («для повышения») или «чтобы» + инфинитив («чтобы повысить»).", None),
        ("в соответствии с", 1.1, "Часто можно сказать «по» + дательный падеж («по договору») или «согласно» + дательный.", None),
        ("на основании", 1.0, "Замените на «по» + дательный падеж («по результатам») или «на основе» + родительный.", None),
        ("является", 0.9, "Замените конструкцию с «является» на тире, «это» или перестройте фразу.", None),
        ("представляет собой", 1.1, "Скажите проще: «это» или поставьте тире: «Система — приложение».", None),
        ("прошу вас", 0.9, "Сформулируйте просьбу прямо: «пришлите, пожалуйста, …».", None),
        ("не могли бы вы", 0.9, "Скажите прямо: «пришлите…» или «можете прислать?».", None),
        ("в части", 0.8, "Часто «в части» можно просто убрать или заменить на «в»/«по».", None),
        ("в плане", 0.8, "Замените на «в» или «для».", None),
        ("в контексте", 0.8, "Можно заменить на «в» или «учитывая».", None),
        ("в области", 0.7, "Скажите проще: «в» + предложный падеж (например, «в образовании»).", None),
        ("в сфере", 0.7, "Скажите проще: «в» + предложный падеж (например, «в торговле»).", None),
        ("по вопросу", 1.0, "Замените на «о» или «про»: «о сдаче», «про отчёт».", None),
        ("на предмет", 0.9, "Замените на «чтобы проверить» или «о».", None),
        ("в количестве", 0.9, "Уберите «в количестве»: «5 человек» вместо «в количестве 5 человек».", None),
        ("в рамках реализации", 1.2, "Скажите проще: «по» или «при выполнении».", None),
        ("хочу отметить, что", 0.9, "Скажите сразу по делу, без «хочу отметить».", None),
        ("хочу сказать, что", 0.8, "Скажите сразу по делу, без «хочу сказать».", None),
        ("я хотел бы сказать, что", 0.9, "Скажите сразу по делу, без «я хотел бы сказать».", None),
        ("хотелось бы сказать, что", 0.9, "Скажите сразу по делу, без «хотелось бы сказать».", None),
    ]:
        _add_phrase(f"officialese.{phrase}", o, phrase, replacement=repl, severity=sev, hint=hint)

    # «является + краткое прилагательное» — безопасные замены
    for phrase, repl in [
        ("является важным", "важно"),
        ("является важной", "важна"),
        ("является необходимым", "нужно"),
        ("является необходимой", "нужна"),
        ("является возможным", "можно"),
        ("является очевидным", "очевидно"),
        ("является сложным", "сложно"),
        ("является простым", "просто"),
        ("является интересным", "интересно"),
        ("является интересной", "интересна"),
        ("является полезным", "полезно"),
        ("является полезной", "полезна"),
    ]:
        _add_phrase(f"officialese.{phrase}", o, phrase, replacement=repl, severity=1.1)
    _add_phrase(
        "officialese.hochu-vyrazit-blagodarnost",
        o,
        "хочу выразить благодарность",
        replacement="спасибо",
        severity=1.0,
    )
    _add_phrase(
        "officialese.vyrazit-blagodarnost",
        o,
        "выразить благодарность",
        replacement="поблагодарить",
        severity=1.0,
    )

    # Формы указательных местоимений (канцелярские «данный», «вышеуказанный»)
    _add_forms(
        "officialese.dannyj",
        o,
        [
            ("данный", "этот"),
            ("данная", "эта"),
            ("данное", "это"),
            ("данного", "этого"),
            ("данной", "этой"),
            ("данному", "этому"),
            ("данным", "этим"),
            ("данную", "эту"),
            ("данном", "этом"),
        ],
        severity=1.0,
    )
    _add_forms(
        "officialese.vysheukazannyj",
        o,
        [
            ("вышеуказанный", "этот"),
            ("вышеуказанная", "эта"),
            ("вышеуказанное", "это"),
            ("вышеуказанные", "эти"),
            ("вышеуказанного", "этого"),
            ("вышеуказанной", "этой"),
            ("вышеуказанному", "этому"),
            ("вышеуказанным", "этим"),
            ("вышеуказанную", "эту"),
            ("вышеуказанных", "этих"),
            ("вышеуказанными", "этими"),
            ("вышеуказанном", "этом"),
        ],
        severity=1.2,
    )
    _add_forms(
        "officialese.vysheizlozhennyj",
        o,
        [
            ("вышеизложенный", "этот"),
            ("вышеизложенная", "эта"),
            ("вышеизложенное", "это"),
            ("вышеизложенные", "эти"),
            ("вышеизложенного", "этого"),
            ("вышеизложенной", "этой"),
            ("вышеизложенному", "этому"),
            ("вышеизложенным", "этим"),
            ("вышеизложенную", "эту"),
            ("вышеизложенных", "этих"),
            ("вышеизложенными", "этими"),
            ("вышеизложенном", "этом"),
        ],
        severity=1.1,
    )
    _add_forms(
        "officialese.nizhesleduyushchij",
        o,
        [
            ("нижеследующий", "следующий"),
            ("нижеследующая", "следующая"),
            ("нижеследующее", "следующее"),
            ("нижеследующие", "следующие"),
            ("нижеследующего", "следующего"),
            ("нижеследующей", "следующей"),
            ("нижеследующему", "следующему"),
            ("нижеследующим", "следующим"),
            ("нижеследующую", "следующую"),
            ("нижеследующих", "следующих"),
            ("нижеследующими", "следующими"),
            ("нижеследующем", "следующем"),
        ],
        severity=1.1,
    )

    # Глаголы с канцелярской окраской
    _add_forms(
        "officialese.osushchestvlyat",
        o,
        [
            ("осуществлять", "делать"),
            ("осуществляю", "делаю"),
            ("осуществляешь", "делаешь"),
            ("осуществляет", "делает"),
            ("осуществляем", "делаем"),
            ("осуществляете", "делаете"),
            ("осуществляют", "делают"),
            ("осуществлял", "делал"),
            ("осуществляла", "делала"),
            ("осуществляло", "делало"),
            ("осуществляли", "делали"),
            ("осуществляя", "делая"),
            ("осуществляться", "делаться"),
            ("осуществляется", "делается"),
            ("осуществляются", "делаются"),
            ("осуществлялся", "делался"),
            ("осуществлялась", "делалась"),
            ("осуществлялось", "делалось"),
            ("осуществлялись", "делались"),
        ],
        severity=1.2,
    )
    _add_forms(
        "officialese.osushchestvit",
        o,
        [
            ("осуществить", "сделать"),
            ("осуществлю", "сделаю"),
            ("осуществишь", "сделаешь"),
            ("осуществит", "сделает"),
            ("осуществим", "сделаем"),
            ("осуществите", "сделаете"),
            ("осуществят", "сделают"),
            ("осуществил", "сделал"),
            ("осуществила", "сделала"),
            ("осуществило", "сделало"),
            ("осуществили", "сделали"),
            ("осуществив", "сделав"),
            ("осуществлён", "сделан"),
            ("осуществлена", "сделана"),
            ("осуществлено", "сделано"),
            ("осуществлены", "сделаны"),
        ],
        severity=1.2,
    )
    _add_forms(
        "officialese.osushchestvlenie",
        o,
        [
            ("осуществление", "выполнение"),
            ("осуществления", "выполнения"),
            ("осуществлению", "выполнению"),
            ("осуществлением", "выполнением"),
            ("осуществлении", "выполнении"),
        ],
        severity=1.1,
    )

    # Глагольно-именные обороты «провести проверку» и т. п.
    for phrase, repl, sev in [
        ("проводить проверку", "проверять", 1.1),
        ("проводит проверку", "проверяет", 1.1),
        ("проводят проверку", "проверяют", 1.1),
        ("провести проверку", "проверить", 1.1),
        ("осуществить проверку", "проверить", 1.1),
        ("осуществят проверку", "проверят", 1.1),
        ("провел проверку", "проверил", 1.0),
        ("провела проверку", "проверила", 1.0),
        ("провели проверку", "проверили", 1.0),
        ("проведение проверки", "проверка", 1.1),
        ("производить проверку", "проверять", 1.1),
        ("производит проверку", "проверяет", 1.1),
        ("произвести проверку", "проверить", 1.1),
        ("произвел проверку", "проверил", 1.0),
        ("осуществлять проверку", "проверять", 1.1),
        ("осуществляет проверку", "проверяет", 1.1),
        ("осуществление проверки", "проверка", 1.1),
        ("оказать помощь", "помочь", 1.0),
        ("оказывать помощь", "помогать", 1.0),
        ("оказание помощи", "помощь", 0.9),
        ("принять участие", "поучаствовать", 0.8),
        ("принимать участие", "участвовать", 0.8),
        ("внести предложение", "предложить", 0.8),
        ("вносить предложение", "предлагать", 0.8),
        ("дать ответ", "ответить", 0.8),
        ("сделать запрос", "запросить", 0.8),
        ("направить запрос", "запросить", 0.8),
        ("довожу до вашего сведения", "сообщаю", 1.3),
        ("ставлю вас в известность", "сообщаю", 1.3),
        ("информирую вас о том, что", "сообщаю, что", 1.2),
        ("уведомляю вас о том, что", "сообщаю, что", 1.2),
        ("сообщаю вам о том, что", "сообщаю, что", 0.9),
        ("будьте любезны", "пожалуйста", 0.9),
        ("если вас не затруднит", "", 0.9),
        ("следует отметить, что", "", 1.1),
        ("стоит отметить, что", "", 1.1),
        ("необходимо отметить, что", "", 1.1),
        ("хотелось бы отметить, что", "", 1.2),
        ("следует подчеркнуть, что", "", 1.1),
        ("необходимо подчеркнуть, что", "", 1.1),
        ("важно отметить, что", "", 1.0),
        ("стоит сказать, что", "", 1.0),
        ("нужно сказать, что", "", 0.9),
        ("я хочу сказать, что", "", 0.8),
        ("следует учитывать, что", "учитывайте, что", 1.0),
        ("необходимо учитывать, что", "учитывайте, что", 1.0),
        ("стоит учитывать, что", "учитывайте, что", 0.9),
        ("следует помнить, что", "помните, что", 0.8),
        ("имеет место быть", "есть", 1.5),
        ("имеет место", "есть", 1.2),
    ]:
        _add_phrase(f"officialese.{phrase}", o, phrase, replacement=repl, severity=sev)

    # Специальные regex-правила для пассивных конструкций
    _add_regex(
        "passive.standard",
        "passive",
        "пассивная конструкция",
        r"(?<![\w-])(?:(?:производ|выполня|провод|обеспечива|рассматрива|предоставля|"
        r"устанавлива|определя|использу|применя|реализу|формиру|создава|обсужда)"
        r"(?:ится|ятся|ился|илась|ились)|созда(?:ется|ются|вался|валась|вались))"
        r"(?![\w-])",
        replacement=None,
        severity=0.6,
        hint="Лучше назвать того, кто выполняет действие, и использовать активный глагол.",
        can_replace=False,
    )

    # --- Плеоназмы (лишние слова) -----------------------------------------
    p = "pleonasm"
    for phrase, repl, sev in [
        ("лично я", "я", 1.0),
        ("лично моё мнение", "моё мнение", 1.0),
        ("свободная вакансия", "вакансия", 1.0),
        ("памятный сувенир", "сувенир", 1.0),
        ("главная суть", "суть", 1.0),
        ("впервые дебютировал", "дебютировал", 1.0),
        ("первый дебют", "дебют", 1.0),
        ("вернуться обратно", "вернуться", 1.0),
        ("вернулся обратно", "вернулся", 1.0),
        ("вернулась обратно", "вернулась", 1.0),
        ("вернулись обратно", "вернулись", 1.0),
        ("вернусь обратно", "вернусь", 1.0),
        ("возвращаться обратно", "возвращаться", 1.0),
        ("подняться вверх", "подняться", 1.0),
        ("спуститься вниз", "спуститься", 1.0),
        ("бесплатный подарок", "подарок", 1.0),
        ("перспектива на будущее", "перспектива", 1.0),
        ("планы на будущее", "планы", 1.0),
        ("самый оптимальный", "оптимальный", 1.0),
        ("самая оптимальная", "оптимальная", 1.0),
        ("самое оптимальное", "оптимальное", 1.0),
        ("самые оптимальные", "оптимальные", 1.0),
        ("более лучший", "лучше", 1.0),
        ("более лучшая", "лучше", 1.0),
        ("более лучшее", "лучше", 1.0),
        ("более лучшие", "лучше", 1.0),
        ("около примерно", "примерно", 1.0),
        ("примерно около", "примерно", 1.0),
        ("взаимное сотрудничество", "сотрудничество", 1.0),
        ("совместное сотрудничество", "сотрудничество", 1.0),
        ("коллега по работе", "коллега", 1.0),
        ("прейскурант цен", "прейскурант", 1.0),
        ("хронометраж времени", "хронометраж", 1.0),
        ("автобиография жизни", "автобиография", 1.0),
        ("реальная действительность", "действительность", 1.0),
        ("каждая минута времени", "каждая минута", 1.0),
        ("кивнул головой", "кивнул", 1.0),
        ("жестикулировать руками", "жестикулировать", 1.0),
        ("народный фольклор", "фольклор", 1.0),
        ("информационное сообщение", "сообщение", 0.9),
        ("внутренний интерьер", "интерьер", 1.0),
        ("ведущий лидер", "лидер", 1.0),
    ]:
        _add_phrase(f"pleonasm.{phrase}", p, phrase, replacement=repl, severity=sev)
    _add_phrase(
        "pleonasm.moya-lichnaya",
        p,
        "моя личная",
        replacement="моя",
        severity=1.0,
    )
    _add_phrase(
        "pleonasm.moe-lichnoe",
        p,
        "моё личное",
        replacement="моё",
        severity=1.0,
    )

    # --- Вводные слова и «мусорные» обороты --------------------------------
    f = "filler"
    for phrase, repl, sev in [
        ("как бы то ни было", "", 0.9),
        ("как бы ни было", "", 0.8),
        ("как бы", "", 0.8),
        ("в общем-то", "", 0.8),
        ("в общем", "", 0.7),
        ("собственно говоря", "", 0.9),
        ("собственно", "", 0.7),
        ("так сказать", "", 0.9),
        ("по большому счёту", "", 0.9),
        ("по сути", "", 0.7),
        ("на самом деле", "", 0.7),
        ("фактически", "", 0.6),
        ("в принципе", "", 0.7),
        ("так или иначе", "", 0.6),
        ("в любом случае", "", 0.5),
        ("в целом", "", 0.5),
        ("в общем и целом", "", 0.9),
        ("короче говоря", "", 0.9),
        ("это самое", "", 0.9),
        ("видишь ли", "", 0.8),
        ("знаешь ли", "", 0.8),
        ("дело в том, что", "", 0.9),
        ("так вот", "", 0.8),
        ("ни для кого не секрет, что", "", 1.0),
        ("честно говоря", "", 0.5),
        ("откровенно говоря", "", 0.6),
        ("мягко говоря", "", 0.6),
        ("грубо говоря", "", 0.6),
        ("иными словами", "", 0.5),
        ("другими словами", "", 0.5),
        ("если честно", "", 0.5),
        ("в некотором роде", "", 0.6),
        ("в каком-то смысле", "", 0.5),
        ("так называемый", "", 0.6),
        ("так называемая", "", 0.6),
        ("так называемое", "", 0.6),
        ("так называемые", "", 0.6),
    ]:
        _add_phrase(f"filler.{phrase}", f, phrase, replacement=repl, severity=sev)

    # Сортируем по убыванию длины шаблона — не обязательно, но удобно для отладки
    ENTRIES.sort(key=lambda e: (-len(e.phrase), e.rule))


_build_dictionary()


# ---------------------------------------------------------------------------
# Поиск словарных совпадений
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class RuleMatch:
    entry: RuleEntry
    start: int  # относительно проверяемого фрагмента
    end: int
    found: str
    replacement: Optional[str]


def find_dictionary_matches(text: str) -> List[RuleMatch]:
    """Найти все словарные обороты в тексте без перекрытий.

    Если несколько шаблонов перекрываются, остаётся самый длинный (при равной
    длине — более приоритетный по категории).
    """
    if not text:
        return []
    raw: List[RuleMatch] = []
    for entry in ENTRIES:
        for m in entry.pattern.finditer(text):
            if m.end() == m.start():
                continue
            raw.append(
                RuleMatch(
                    entry=entry,
                    start=m.start(),
                    end=m.end(),
                    found=m.group(0),
                    replacement=entry.replacement,
                )
            )
    raw.sort(
        key=lambda mm: (
            mm.start,
            -(mm.end - mm.start),
            -mm.entry.priority,
            mm.entry.rule,
        )
    )
    selected: List[RuleMatch] = []
    last_end = -1
    for match in raw:
        if match.start >= last_end:
            selected.append(match)
            last_end = match.end
    return selected


def _format_message(m: RuleMatch) -> str:
    cat = m.entry.category
    found = m.found
    repl = m.replacement
    hint = m.entry.hint
    if cat == "officialese":
        if repl:
            return f"Канцеляризм «{found}». Можно сказать проще: «{repl}»."
        if hint:
            return f"Канцеляризм «{found}». {hint}"
        return f"Канцеляризм «{found}». Замените его более простым выражением."
    if cat == "pleonasm":
        if repl:
            return f"Лишние слова «{found}». Достаточно: «{repl}»."
        return f"Лишние слова «{found}». Уберите лишнее слово."
    if cat == "filler":
        if repl:
            return f"Вводная фраза «{found}». Можно заменить на «{repl}»."
        return f"Вводная фраза «{found}» не несёт смысла — её можно убрать."
    if cat == "passive":
        return (
            f"Пассивная конструкция «{found}». {hint}"
            if hint
            else f"Пассивная конструкция «{found}». Лучше использовать активный глагол."
        )
    return f"«{found}». {hint or ''}".strip()


def _make_issue(
    m: RuleMatch, sentence_index: int, offset: int
) -> Issue:
    entry = m.entry
    points = round(CATEGORY_POINTS.get(entry.category, 10.0) * entry.severity, 4)
    return Issue(
        rule=entry.rule,
        category=entry.category,
        title=CATEGORY_TITLES.get(entry.category, entry.category),
        phrase=m.found,
        start=offset + m.start,
        end=offset + m.end,
        sentence_index=sentence_index,
        severity=entry.severity,
        points=points,
        replacement=m.replacement,
        message=_format_message(m),
    )


# ---------------------------------------------------------------------------
# Повторы
# ---------------------------------------------------------------------------

_ADJACENT_REPEAT_RE = re.compile(
    r"(?<![\w-])([A-Za-zА-Яа-яЁё]{2,})(\s+)(\1)(?![\w-])", re.IGNORECASE | re.UNICODE
)


def _detect_repetitions(
    sentence: str, sentence_index: int, offset: int, existing: Sequence[Issue]
) -> List[Issue]:
    issues: List[Issue] = []
    occupied: List[Tuple[int, int]] = [(i.start - offset, i.end - offset) for i in existing]

    def overlaps(start: int, end: int) -> bool:
        return any(start < e and end > s for s, e in occupied)

    # 1) Непосредственный повтор слова: «очень очень», «я я»
    for m in _ADJACENT_REPEAT_RE.finditer(sentence):
        s, e = m.start(), m.end()
        if overlaps(s, e):
            continue
        found = m.group(0)
        first = m.group(1)
        sev = 1.0
        points = round(CATEGORY_POINTS["repetition"] * sev, 4)
        issues.append(
            Issue(
                rule="repetition.adjacent",
                category="repetition",
                title=CATEGORY_TITLES["repetition"],
                phrase=found,
                start=offset + s,
                end=offset + e,
                sentence_index=sentence_index,
                severity=sev,
                points=points,
                replacement=first,
                message=f"Повтор «{found}». Достаточно одного слова: «{first}».",
            )
        )
        occupied.append((s, e))

    # 2) Повтор однокоренных знаменательных слов рядом (в пределах 4 слов)
    token_matches = list(WORD_RE.finditer(sentence))
    content: List[Tuple[int, str, str, int, int]] = []  # (token_idx, word, stem, start, end)
    for idx, tm in enumerate(token_matches):
        token = tm.group(0)
        low = token.lower().replace("ё", "е")
        if len(low) < 4 or low in STOPWORDS or low.isdigit():
            continue
        if re.fullmatch(r"\d+", low):
            continue
        st = stem(low)
        if len(st) < 4:
            continue
        content.append((idx, token, st, tm.start(), tm.end()))

    flagged = 0
    last_for_stem: Dict[str, Tuple[int, int, int]] = {}
    for idx, token, st, s, e in content:
        if st in last_for_stem:
            prev_idx, prev_start, prev_end = last_for_stem[st]
            if idx - prev_idx <= 4 and flagged < 3 and not overlaps(s, e):
                # Игнорируем слова, входящие в уже найденные словарные совпадения
                inside_match = any(
                    s >= occ_s and e <= occ_e for occ_s, occ_e in occupied
                )
                if not inside_match:
                    sev = 0.8
                    points = round(CATEGORY_POINTS["repetition"] * sev, 4)
                    word_found = sentence[prev_start:prev_end] + " … " + token
                    issues.append(
                        Issue(
                            rule="repetition.root",
                            category="repetition",
                            title=CATEGORY_TITLES["repetition"],
                            phrase=token,
                            start=offset + s,
                            end=offset + e,
                            sentence_index=sentence_index,
                            severity=sev,
                            points=points,
                            replacement=None,
                            message=(
                                f"Однокоренное слово «{token}» повторяется слишком близко "
                                f"(ранее: «{sentence[prev_start:prev_end]}»). "
                                "Замените или уберите повтор."
                            ),
                        )
                    )
                    occupied.append((s, e))
                    flagged += 1
        last_for_stem[st] = (idx, s, e)

    return issues


# ---------------------------------------------------------------------------
# Синтаксическая сложность предложения
# ---------------------------------------------------------------------------

_CLAUSE_MARKERS = [
    r"потому\s+что",
    r"так\s+как",
    r"для\s+того\s+чтобы",
    r"с\s+тем\s+чтобы",
    r"несмотря\s+на\s+то,?\s+что",
    r"в\s+то\s+время\s+как",
    r"после\s+того\s+как",
    r"перед\s+тем\s+как",
    r"с\s+тех\s+пор\s+как",
    r"так\s+что",
    r"как\s+будто",
    r"котор(?:ый|ая|ое|ые|ого|ой|ому|ым|ую|ых|ыми|ом)",
    r"чей|чья|чьё|чье|чьи",
    r"чтобы|чтоб",
    r"если",
    r"когда",
    r"куда",
    r"откуда",
    r"хотя",
    r"пока",
    r"поскольку",
    r"будто",
    r"словно",
    r"что",
]
_CLAUSE_RE = re.compile(
    r"(?<![\w-])(?:" + "|".join(_CLAUSE_MARKERS) + r")(?![\w-])",
    re.IGNORECASE | re.UNICODE,
)


def count_clause_markers(sentence: str) -> int:
    """Количество показателей придаточных/осложняющих конструкций."""
    return sum(1 for _ in _CLAUSE_RE.finditer(sentence or ""))


def _detect_complexity(
    sentence: str, sentence_index: int, offset: int
) -> List[Issue]:
    issues: List[Issue] = []
    tokens = WORD_RE.findall(sentence)
    n_words = len(tokens)
    s_start, s_end = 0, len(sentence)

    # Длинное предложение
    if n_words >= LONG_SENTENCE_WORDS:
        sev = min(2.5, 1.0 + (n_words - LONG_SENTENCE_WORDS) / 15.0)
        points = round(CATEGORY_POINTS["long_sentence"] * sev, 4)
        issues.append(
            Issue(
                rule="complexity.long_sentence",
                category="long_sentence",
                title=CATEGORY_TITLES["long_sentence"],
                phrase=sentence,
                start=offset + s_start,
                end=offset + s_end,
                sentence_index=sentence_index,
                severity=round(sev, 4),
                points=points,
                replacement=None,
                message=(
                    f"Длинное предложение ({n_words} слов). "
                    "Разбейте его на 2–3 коротких."
                ),
            )
        )

    # Много придаточных конструкций
    clauses = count_clause_markers(sentence)
    if clauses >= CLAUSE_MIN_COUNT and n_words >= CLAUSE_MIN_WORDS:
        sev = min(2.0, 0.8 + 0.3 * (clauses - CLAUSE_MIN_COUNT))
        points = round(CATEGORY_POINTS["clauses"] * sev, 4)
        issues.append(
            Issue(
                rule="complexity.clauses",
                category="clauses",
                title=CATEGORY_TITLES["clauses"],
                phrase=sentence,
                start=offset + s_start,
                end=offset + s_end,
                sentence_index=sentence_index,
                severity=round(sev, 4),
                points=points,
                replacement=None,
                message=(
                    f"Много придаточных конструкций ({clauses}). "
                    "Упростите структуру предложения."
                ),
            )
        )

    # Перегруженная пунктуация
    heavy = sum(sentence.count(ch) for ch in "();/")
    dashes = sentence.count("—") + sentence.count("–")
    punct_total = heavy + dashes
    if punct_total >= 3:
        sev = min(1.5, 0.7 + 0.2 * (punct_total - 3))
        points = round(CATEGORY_POINTS["punctuation"] * sev, 4)
        issues.append(
            Issue(
                rule="complexity.punctuation",
                category="punctuation",
                title=CATEGORY_TITLES["punctuation"],
                phrase=sentence,
                start=offset + s_start,
                end=offset + s_end,
                sentence_index=sentence_index,
                severity=round(sev, 4),
                points=points,
                replacement=None,
                message=(
                    f"Перегруженная пунктуация ({punct_total} знаков: скобки, тире, "
                    "точка с запятой или слэш). Попробуйте разделить мысль на несколько "
                    "предложений."
                ),
            )
        )

    # Длинные слова
    long_words = [t for t in tokens if len(t) >= LONG_WORD_LENGTH and t.isalpha()]
    if (
        len(long_words) >= LONG_WORD_MIN_COUNT
        and n_words > 0
        and len(long_words) / n_words >= LONG_WORD_MIN_SHARE
    ):
        sev = min(1.6, 0.8 + 0.2 * (len(long_words) - LONG_WORD_MIN_COUNT))
        points = round(CATEGORY_POINTS["long_words"] * sev, 4)
        sample = ", ".join(f"«{w}»" for w in long_words[:5])
        issues.append(
            Issue(
                rule="complexity.long_words",
                category="long_words",
                title=CATEGORY_TITLES["long_words"],
                phrase=", ".join(long_words),
                start=offset + s_start,
                end=offset + s_end,
                sentence_index=sentence_index,
                severity=round(sev, 4),
                points=points,
                replacement=None,
                message=(
                    f"Много длинных слов ({len(long_words)}: {sample}). "
                    "Замените их более короткими, если можно."
                ),
            )
        )

    return issues


# ---------------------------------------------------------------------------
# Анализ предложения и текста
# ---------------------------------------------------------------------------

def analyze_sentence_rules(
    sentence: str, sentence_index: int = 0, offset: int = 0
) -> RuleSentenceResult:
    """Проверить одно предложение по правилам."""
    matches = find_dictionary_matches(sentence)
    issues: List[Issue] = [_make_issue(m, sentence_index, offset) for m in matches]
    issues.extend(_detect_repetitions(sentence, sentence_index, offset, issues))
    issues.extend(_detect_complexity(sentence, sentence_index, offset))
    issues.sort(key=lambda i: (i.start, i.end, -i.points))

    raw = sum(i.points for i in issues)
    index = clamp_index(raw)
    return RuleSentenceResult(
        sentence_index=sentence_index,
        text=sentence,
        start=offset,
        end=offset + len(sentence),
        word_count=word_count(sentence),
        raw_score=round(raw, 4),
        index=index,
        level=level_from_index(index),
        issues=issues,
    )


def analyze_rules(text: str) -> RuleReport:
    """Полный анализ текста по правилам (без нейросетевых моделей)."""
    if not text or not text.strip():
        return RuleReport(
            text=text or "",
            word_count=0,
            sentence_count=0,
            raw_score=0.0,
            index=0,
            level=0,
            sentences=[],
            issues=[],
        )

    spans = split_sentence_spans(text)
    sentence_results: List[RuleSentenceResult] = []
    all_issues: List[Issue] = []
    raw_total = 0.0
    for idx, (s, e) in enumerate(spans):
        sentence_text = text[s:e]
        res = analyze_sentence_rules(sentence_text, idx, s)
        sentence_results.append(res)
        all_issues.extend(res.issues)
        raw_total += res.raw_score

    index = clamp_index(raw_total)
    return RuleReport(
        text=text,
        word_count=word_count(text),
        sentence_count=len(sentence_results),
        raw_score=round(raw_total, 4),
        index=index,
        level=level_from_index(index),
        sentences=sentence_results,
        issues=all_issues,
    )


def score_rule_text(text: str) -> int:
    """Быстро вернуть индекс перегруженности по правилам."""
    return analyze_rules(text).index


__all__ = [
    "CATEGORY_POINTS",
    "CATEGORY_TITLES",
    "ENTRIES",
    "Issue",
    "RuleEntry",
    "RuleMatch",
    "RuleReport",
    "RuleSentenceResult",
    "analyze_rules",
    "analyze_sentence_rules",
    "count_clause_markers",
    "find_dictionary_matches",
    "phrase_to_pattern",
    "score_rule_text",
]
