"""Упрощение текста: замены по словарю, чистка и проверка сохранения смысла.

Модуль работает в два слоя:
    1. Надёжный слой правил: безопасные замены канцеляризмов, удаление
       вводных слов и повторов, аккуратная чистка пробелов и пунктуации.
    2. Экспериментальный слой перефразирования (rut5-base-paraphraser):
       его варианты принимаются только если они проходят проверки сохранения
       смысла и действительно улучшают текст.
"""

from __future__ import annotations

import os
import re
from collections import Counter
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

from .analyzer import Analyzer, get_default_analyzer
from .config import level_from_index
from .rewrite import (
    contextual_rewrite,
    override_dictionary_rewrite,
    split_long_sentence,
)
from .rules import (
    CATEGORY_TITLES,
    LONG_SENTENCE_WORDS,
    RuleMatch,
    find_dictionary_matches,
)
from .text_utils import (
    WORD_RE,
    extract_negations,
    extract_numbers,
    extract_proper_nouns,
    split_sentence_spans,
    text_overlap_ratio,
    word_count,
)

# Минимальная доля сохранённых основ знаменательных слов
MIN_CONTENT_OVERLAP = 0.35

PARAPHRASER_MODEL_NAME = "cointegrated/rut5-base-paraphraser"


@dataclass
class Change:
    """Одна применённая замена."""

    rule: str
    category: str
    title: str
    before: str
    after: str
    start: int
    end: int
    sentence_index: int

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class SimplificationResult:
    """Результат упрощения и сравнения версий."""

    original: str
    simplified: str
    original_words: int
    simplified_words: int
    word_delta: int
    reduction_percent: float
    original_index: int
    simplified_index: int
    index_delta: int
    original_level: int
    simplified_level: int
    changes: List[Change] = field(default_factory=list)
    checks: Dict[str, object] = field(default_factory=dict)
    accepted: bool = True
    is_improvement: bool = False
    source: str = "rules"
    warnings: List[str] = field(default_factory=list)
    candidates_considered: int = 1

    def to_dict(self) -> dict:
        data = asdict(self)
        data["changes"] = [c.to_dict() for c in self.changes]
        data["original_level_label"] = ("Низкая", "Средняя", "Высокая")[self.original_level]
        data["simplified_level_label"] = ("Низкая", "Средняя", "Высокая")[self.simplified_level]
        return data


# ---------------------------------------------------------------------------
# Применение словарных замен
# ---------------------------------------------------------------------------

def _match_case(matched: str, replacement: str) -> str:
    if not replacement or replacement == "—":
        return replacement
    if matched.isupper() and len(matched) > 1 and any(c.isalpha() for c in matched):
        return replacement.upper()
    if matched[:1].isupper() and replacement[:1].isalpha():
        return replacement[:1].upper() + replacement[1:]
    return replacement


_ADJACENT_DUP_RE = re.compile(
    r"(?<![\w-])([A-Za-zА-Яа-яЁё]{2,})(\s+)\1(?![\w-])", re.IGNORECASE | re.UNICODE
)


def apply_rule_replacements(
    text: str, *, contextual: bool = True
) -> Tuple[str, List[Change]]:
    """Применить замены к тексту.

    Кроме безопасных словарных замен (``contextual=False``) по умолчанию
    применяются и контекстные правки из рекомендаций: замены с согласованием
    падежа («с целью увеличения» → «для увеличения», «паролем является» →
    «пароль —») и разбиение длинных предложений.
    """
    if not text or not text.strip():
        return text or "", []
    spans = split_sentence_spans(text)
    pieces: List[str] = []
    changes: List[Change] = []
    cursor = 0
    for s_idx, (s, e) in enumerate(spans):
        pieces.append(text[cursor:s])
        sentence = text[s:e]
        # Каждое предложение проверяется отдельно: если правка в нём не прошла
        # проверку смысла, откатываем только это предложение (сначала к
        # безопасным словарным заменам, затем к исходному виду), а не весь текст.
        modes = (True, False) if contextual else (False,)
        sentence_out, sentence_changes = sentence, []
        for mode in modes:
            candidate, cand_changes = _simplify_sentence(sentence, s, s_idx, contextual=mode)
            if candidate == sentence or _sentence_rewrite_ok(sentence, candidate):
                sentence_out, sentence_changes = candidate, cand_changes
                break
        pieces.append(sentence_out)
        changes.extend(sentence_changes)
        cursor = e
    pieces.append(text[cursor:])
    return "".join(pieces), changes


def _sentence_rewrite_ok(original: str, candidate: str) -> bool:
    """Проверить смысл одного изменённого предложения (числа, имена, отрицания)."""
    removed: Counter = Counter()
    orig_negs = Counter(extract_negations(original))
    cand_negs = Counter(extract_negations(candidate))
    for token, count in orig_negs.items():
        if count > cand_negs.get(token, 0):
            removed[token] = count - cand_negs.get(token, 0)
    ok, _, _ = check_meaning_preservation(
        original, candidate, reference=candidate, allowed_removed_negations=removed
    )
    return ok


def _simplify_sentence(
    sentence: str, s: int, s_idx: int, *, contextual: bool
) -> Tuple[str, List[Change]]:
    """Применить замены к одному предложению (s — его смещение в тексте)."""
    changes: List[Change] = []
    matches = find_dictionary_matches(sentence)
    local_pieces: List[str] = []
    local_cursor = 0
    for m in matches:
        entry = m.entry
        if m.start < local_cursor:
            # Оборот уже поглощён предыдущей контекстной правкой
            continue
        rewrite = None
        if m.replacement is None or not entry.can_replace:
            if not contextual:
                continue
            rewrite = contextual_rewrite(sentence, entry.rule, m.start, m.end)
            if rewrite is None:
                continue
        elif contextual:
            rewrite = override_dictionary_rewrite(
                sentence, entry.rule, m.start, m.end, replacement=m.replacement
            )
            if rewrite is not None and rewrite[0] == rewrite[1] and not rewrite[2]:
                continue  # словарная замена не подходит по контексту
        if rewrite is not None:
            rw_start, rw_end, rw_text = rewrite
            if rw_text == "":
                # Удаление — через общую ветку ниже (с чисткой запятых)
                m = RuleMatch(entry, m.start, m.end, m.found, "")
            else:
                if rw_start < local_cursor:
                    continue
                local_pieces.append(sentence[local_cursor:rw_start])
                local_pieces.append(rw_text)
                changes.append(
                    Change(
                        rule=entry.rule,
                        category=entry.category,
                        title=CATEGORY_TITLES.get(entry.category, entry.category),
                        before=sentence[rw_start:rw_end],
                        after=rw_text,
                        start=s + rw_start,
                        end=s + rw_end,
                        sentence_index=s_idx,
                    )
                )
                local_cursor = rw_end
                continue
        rep = m.replacement
        # Не дублируем «пожалуйста», если оно уже есть в предложении:
        # «Пришли, пожалуйста, …, если вас не затруднит» → «Пришли, пожалуйста, …»,
        # «Если вас не затруднит, пришлите, пожалуйста, …» → «Пришлите, пожалуйста, …».
        if (
            rep
            and rep.lower() == "пожалуйста"
            and re.search(r"(?<![\w-])пожалуйста(?![\w-])", sentence, re.IGNORECASE)
        ):
            rep = ""
        new_fragment = _match_case(m.found, rep)
        rep_start, rep_end = m.start, m.end
        if rep and "," in entry.phrase and "," not in rep:
            # Союзный оборот посреди предложения: запятая перед ним нужна
            # и после замены: «не обнуляются в случае, если …» →
            # «не обнуляются, если …», «опоздал в связи с тем, что» →
            # «опоздал, так как».
            prefix = sentence[: m.start].rstrip()
            if prefix and (prefix[-1].isalnum() or prefix[-1] in "»\")"):
                new_fragment = ", " + new_fragment
                rep_start = len(prefix)
        if rep == "":
            # Удаляемую вводную конструкцию аккуратно убираем вместе с
            # окружающими её запятыми: «я, в общем-то, пришёл» → «я пришёл».
            left = m.start - 1
            while left >= 0 and sentence[left].isspace():
                left -= 1
            right = m.end
            while right < len(sentence) and sentence[right].isspace():
                right += 1
            has_left_comma = left >= 0 and sentence[left] == ","
            has_right_comma = right < len(sentence) and sentence[right] == ","
            before_empty = not sentence[: m.start].strip()
            after_empty = not sentence[m.end :].strip()
            if has_left_comma and has_right_comma:
                rep_start = left
                rep_end = right + 1
            elif has_right_comma and before_empty:
                rep_end = right + 1
            elif has_left_comma and after_empty:
                rep_start = left
            elif has_right_comma and not before_empty and not after_empty:
                # «Он, в общем, пришёл» уже покрыт выше; одиночная запятая
                # перед удалённой фразой в середине предложения остаётся
                # допустимой, а ведущая/хвостовая — чистятся ниже.
                pass
        if rep_end <= local_cursor:
            continue
        if rep_start < local_cursor:
            # Запятая/пробел уже были удалены предыдущей заменой —
            # начинаем удаление с текущей позиции, не откатываясь назад.
            rep_start = local_cursor
        local_pieces.append(sentence[local_cursor:rep_start])
        local_pieces.append(new_fragment)
        changes.append(
            Change(
                rule=entry.rule,
                category=entry.category,
                title=CATEGORY_TITLES.get(entry.category, entry.category),
                before=sentence[rep_start:rep_end].strip() or sentence[rep_start:rep_end],
                after=new_fragment.lstrip(", ") if rep else new_fragment,
                start=s + rep_start,
                end=s + rep_end,
                sentence_index=s_idx,
            )
        )
        local_cursor = rep_end
    local_pieces.append(sentence[local_cursor:])
    sentence_out = "".join(local_pieces)

    # Непосредственный повтор слова: «очень очень» → «очень».
    deduped = _ADJACENT_DUP_RE.sub(lambda mm: mm.group(1), sentence_out)
    if deduped != sentence_out:
        for mm in _ADJACENT_DUP_RE.finditer(sentence_out):
            changes.append(
                Change(
                    rule="repetition.adjacent",
                    category="repetition",
                    title=CATEGORY_TITLES.get("repetition", "Повтор"),
                    before=mm.group(0),
                    after=mm.group(1),
                    start=s + mm.start(),
                    end=s + mm.end(),
                    sentence_index=s_idx,
                )
            )

    # Длинное предложение: разбиваем по безопасным границам
    # («;», «, а затем», «, но», «, однако», «, поэтому» …).
    if contextual:
        split_text, split_edits = split_long_sentence(deduped, LONG_SENTENCE_WORDS)
        for sp_start, sp_end, sp_before, sp_after in split_edits:
            changes.append(
                Change(
                    rule="complexity.split",
                    category="long_sentence",
                    title=CATEGORY_TITLES.get("long_sentence", "Длинное предложение"),
                    before=sp_before,
                    after=sp_after.strip(),
                    start=s + sp_start,
                    end=s + sp_end,
                    sentence_index=s_idx,
                )
            )
        deduped = split_text
    return deduped, changes


_PUNCT_BEFORE_RE = re.compile(r"[ \t]+([,.;:!?…])")
_REPEATED_PUNCT_RE = re.compile(r"([,;:])(?:\s*[,;:])+")
_COMMA_BEFORE_END_RE = re.compile(r",\s*([.!?…])")
_EMPTY_BRACKETS_RE = re.compile(r"\(\s*[,;:]?\s*\)")
_REPEATED_DASH_RE = re.compile(r"—(?:\s*—)+")
_LEADING_PUNCT_RE = re.compile(r"^[,;:—–-]+\s*")
# Запятая после «поэтому» лишняя, но перед придаточным она нужна:
# «Поэтому, так как вы не предоставили документы, мы …».
_THEREFORE_COMMA_RE = re.compile(
    r"(?<![\w-])(Поэтому|поэтому)\s*,"
    r"(?!\s*(?:так\s+как|если|когда|хотя|потому\s+что|чтобы|пока|поскольку|раз)(?![\w-]))"
    r"\s*",
    re.IGNORECASE,
)


def _collapse_ws(text: str) -> str:
    """Схлопнуть пробелы, сохранив переносы строк и пустые строки между абзацами."""

    def repl(mm: re.Match) -> str:
        newlines = mm.group(0).count("\n")
        if newlines >= 2:
            return "\n\n"
        return "\n" if newlines == 1 else " "

    return re.sub(r"\s+", repl, text).strip()


def cleanup_text(text: str) -> str:
    """Аккуратно убрать следы удалённых оборотов и выровнять регистр."""
    if not text:
        return ""
    t = text.replace("\u00a0", " ").replace("\u200b", "").replace("\r\n", "\n").replace("\r", "\n")
    t = _collapse_ws(t)
    t = _PUNCT_BEFORE_RE.sub(r"\1", t)
    t = _REPEATED_PUNCT_RE.sub(r"\1", t)
    t = _COMMA_BEFORE_END_RE.sub(r"\1", t)
    t = _EMPTY_BRACKETS_RE.sub("", t)
    t = _REPEATED_DASH_RE.sub("—", t)
    t = _collapse_ws(t)
    t = _LEADING_PUNCT_RE.sub("", t)
    t = _THEREFORE_COMMA_RE.sub(r"\1 ", t)
    t = re.sub(r"([,;:])\1+", r"\1", t)
    t = re.sub(r"[ \t]+([,.;:!?…])", r"\1", t).strip()
    if not t:
        return ""

    # Заглавная буква в начале каждого предложения
    spans = split_sentence_spans(t) or [(0, len(t))]
    chars = list(t)
    opening = "«\"'(["
    for s, e in spans:
        i = s
        while i < e and (chars[i].isspace() or chars[i] in opening):
            i += 1
        # Поднимаем регистр только если предложение реально начинается с буквы:
        # «15 мая …» не должно превращаться в «15 Мая …».
        if i < e and chars[i].isalpha() and chars[i].islower():
            chars[i] = chars[i].upper()
    result = "".join(chars)
    # После удаления вводных оборотов новое предложение может начинаться
    # с маленькой буквы — поднимаем регистр после знака конца предложения.
    result = re.sub(
        r"([.!?…])(\s+)([a-zа-яё])",
        lambda mm: mm.group(1) + mm.group(2) + mm.group(3).upper(),
        result,
    )
    return result


def rule_based_simplify(text: str, *, contextual: bool = True) -> Tuple[str, List[Change]]:
    """Упростить текст только правилами: замены + чистка."""
    replaced, changes = apply_rule_replacements(text, contextual=contextual)
    cleaned = cleanup_text(replaced)
    if not cleaned.strip():
        # Не допускаем «упрощение» до пустого текста
        return text, []
    return cleaned, changes


# ---------------------------------------------------------------------------
# Проверки сохранения смысла
# ---------------------------------------------------------------------------

def check_meaning_preservation(
    original: str,
    candidate: str,
    *,
    reference: Optional[str] = None,
    allowed_removed_negations: Optional[Counter] = None,
) -> Tuple[bool, Dict[str, object], List[str]]:
    """Эвристически проверить, что кандидат не потерял важные сведения.

    Числа, отрицания и имена собственные сверяются с исходным текстом.
    Доля сохранённых знаменательных слов считается относительно ``reference``
    (для правил это текст после замен, для перефразирования — исходный вариант,
    который перефразировался).
    """
    warnings: List[str] = []
    allowed = allowed_removed_negations or Counter()
    ref = original if reference is None else reference

    orig_nums = Counter(extract_numbers(original))
    cand_nums = Counter(extract_numbers(candidate))
    numbers_preserved = all(cand_nums[k] >= v for k, v in orig_nums.items())
    no_new_numbers = all(orig_nums[k] >= v for k, v in cand_nums.items())
    if not numbers_preserved:
        warnings.append("Потеряны числа или сроки из исходного текста.")
    if not no_new_numbers:
        warnings.append("В упрощённом тексте появились числа, которых не было в исходном.")

    orig_negs = Counter(extract_negations(original))
    cand_negs = Counter(extract_negations(candidate))
    negations_preserved = all(
        cand_negs[k] + int(allowed.get(k, 0)) >= v for k, v in orig_negs.items()
    )
    if not negations_preserved:
        warnings.append("Потеряно отрицание («не», «нет», «нельзя» и т. п.).")

    orig_proper = Counter(extract_proper_nouns(original))
    cand_proper = Counter(extract_proper_nouns(candidate))
    # Слово с заглавной буквы в начале предложения не считается именем
    # собственным, но если имя собственное оказалось в начале предложения после
    # удаления вводной фразы («Ни для кого не секрет, что Иван…» → «Иван…»),
    # оно не должно выглядеть потерянным.
    cand_first_words: Counter = Counter()
    for s, e in split_sentence_spans(candidate):
        match = WORD_RE.search(candidate[s:e])
        if match:
            cand_first_words[match.group(0)] += 1
    proper_preserved = all(
        cand_proper[k] + cand_first_words.get(k, 0) >= v for k, v in orig_proper.items()
    )
    no_new_proper = all(orig_proper[k] >= v for k, v in cand_proper.items())
    if not proper_preserved:
        warnings.append("Потеряны имена собственные или названия из исходного текста.")
    if not no_new_proper:
        warnings.append("В упрощённом тексте появились новые имена собственные или названия.")

    overlap = round(text_overlap_ratio(ref, candidate), 4)
    overlap_ok = overlap >= MIN_CONTENT_OVERLAP or not ref.strip()
    if not overlap_ok:
        warnings.append(
            "Сохранено слишком мало значимых слов оригинала — возможна потеря смысла."
        )

    non_empty = bool(candidate.strip()) or not original.strip()
    if not non_empty:
        warnings.append("Упрощённый текст получился пустым.")

    checks: Dict[str, object] = {
        "numbers_preserved": numbers_preserved,
        "no_new_numbers": no_new_numbers,
        "negations_preserved": negations_preserved,
        "proper_nouns_preserved": proper_preserved,
        "no_new_proper_nouns": no_new_proper,
        "content_overlap": overlap,
        "content_overlap_ok": overlap_ok,
        "non_empty": non_empty,
    }
    ok = (
        numbers_preserved
        and no_new_numbers
        and negations_preserved
        and proper_preserved
        and no_new_proper
        and overlap_ok
        and non_empty
    )
    return ok, checks, warnings


# ---------------------------------------------------------------------------
# Опциональный перефразер rut5-base-paraphraser
# ---------------------------------------------------------------------------

class Rut5Paraphraser:
    """Обёртка над cointegrated/rut5-base-paraphraser (загружается лениво)."""

    name = "rut5-base-paraphraser"

    def __init__(
        self,
        model_name: str = PARAPHRASER_MODEL_NAME,
        *,
        device: Optional[str] = None,
        max_length: int = 256,
        max_new_tokens: int = 128,
        num_beams: int = 5,
        do_sample: bool = False,
        top_p: float = 0.9,
        temperature: float = 1.0,
        repetition_penalty: float = 1.2,
        prefix: str = "",
        **generation_kwargs,
    ):
        try:
            import torch
            from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
        except Exception as exc:  # pragma: no cover - зависит от окружения
            raise ImportError(
                "Для модуля перефразирования установите torch и transformers: "
                "pip install torch transformers"
            ) from exc
        self._torch = torch
        self.model_name = model_name
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
        if device in (None, "auto"):
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        self.model.to(self.device)
        self.model.eval()
        self.max_length = max_length
        self.max_new_tokens = max_new_tokens
        self.num_beams = num_beams
        self.do_sample = do_sample
        self.top_p = top_p
        self.temperature = temperature
        self.repetition_penalty = repetition_penalty
        self.prefix = prefix
        self.generation_kwargs = generation_kwargs

    def generate(self, text: str, num_return_sequences: int = 3) -> List[str]:
        torch = self._torch
        if not text or not text.strip():
            return []
        prompt = f"{self.prefix}{text}" if self.prefix else text
        enc = self.tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=self.max_length,
        )
        enc = {k: v.to(self.device) for k, v in enc.items()}
        n = max(1, int(num_return_sequences))
        gen_kwargs = dict(
            max_new_tokens=self.max_new_tokens,
            num_beams=max(self.num_beams, n) if not self.do_sample else self.num_beams,
            num_return_sequences=n,
            repetition_penalty=self.repetition_penalty,
            do_sample=self.do_sample,
            **self.generation_kwargs,
        )
        if self.do_sample:
            gen_kwargs.update(top_p=self.top_p, temperature=self.temperature)
        with torch.no_grad():
            outputs = self.model.generate(**enc, **gen_kwargs)
        decoded = self.tokenizer.batch_decode(outputs, skip_special_tokens=True)
        results: List[str] = []
        for item in decoded:
            cleaned = " ".join(item.split()).strip()
            if cleaned and cleaned not in results:
                results.append(cleaned)
        return results


def paraphraser_enabled_by_env() -> bool:
    return os.environ.get("ANTIDUSHNILA_USE_PARAPHRASER", "0").lower() in ("1", "true", "yes")


# ---------------------------------------------------------------------------
# Основная функция упрощения
# ---------------------------------------------------------------------------

def _make_result(
    *,
    original: str,
    simplified: str,
    analyzer: Analyzer,
    changes: List[Change],
    checks: Dict[str, object],
    accepted: bool,
    source: str,
    warnings: List[str],
    candidates_considered: int,
) -> SimplificationResult:
    orig_rep = analyzer.analyze(original)
    simp_rep = analyzer.analyze(simplified) if simplified != original else orig_rep
    ow = word_count(original)
    sw = word_count(simplified)
    word_delta = sw - ow
    reduction_percent = round((ow - sw) / ow * 100.0, 2) if ow else 0.0
    is_improvement = bool(
        simplified.strip() and (simp_rep.index < orig_rep.index or sw < ow)
    )
    return SimplificationResult(
        original=original,
        simplified=simplified,
        original_words=ow,
        simplified_words=sw,
        word_delta=word_delta,
        reduction_percent=reduction_percent,
        original_index=orig_rep.index,
        simplified_index=simp_rep.index,
        index_delta=simp_rep.index - orig_rep.index,
        original_level=orig_rep.level,
        simplified_level=simp_rep.level,
        changes=changes,
        checks=checks,
        accepted=accepted,
        is_improvement=is_improvement,
        source=source,
        warnings=warnings,
        candidates_considered=candidates_considered,
    )


def simplify_text(
    text: str,
    *,
    analyzer: Optional[Analyzer] = None,
    paraphraser=None,
    use_paraphraser: bool = False,
    num_paraphrases: int = 3,
) -> SimplificationResult:
    """Предложить упрощённую версию текста с проверкой сохранения смысла.

    Параметры:
        text: исходное сообщение;
        analyzer: анализатор для расчёта индекса (по умолчанию общий);
        paraphraser: объект с методом generate(text, num_return_sequences) -> list[str];
        use_paraphraser: попытаться лениво загрузить rut5-парафразер;
        num_paraphrases: сколько вариантов запросить у парафразера.
    """
    raw_text = "" if text is None else str(text)
    analyzer = analyzer or get_default_analyzer()
    extra_warnings: List[str] = []

    if not raw_text.strip():
        return SimplificationResult(
            original=raw_text,
            simplified="",
            original_words=0,
            simplified_words=0,
            word_delta=0,
            reduction_percent=0.0,
            original_index=0,
            simplified_index=0,
            index_delta=0,
            original_level=0,
            simplified_level=0,
            changes=[],
            checks={"non_empty": True},
            accepted=True,
            is_improvement=False,
            source="rules",
            warnings=["Пустой текст: упрощать нечего."],
            candidates_considered=0,
        )

    # 1. Надёжный кандидат по правилам: сначала со всеми правками из
    # рекомендаций, а если проверка смысла не пройдена — только безопасные замены.
    for contextual in (True, False):
        rule_text, rule_changes = rule_based_simplify(raw_text, contextual=contextual)

        removed_by_rules: Counter = Counter()
        if rule_changes:
            orig_negs = Counter(extract_negations(raw_text))
            rule_negs = Counter(extract_negations(rule_text))
            for token, count in orig_negs.items():
                diff = count - rule_negs.get(token, 0)
                if diff > 0:
                    removed_by_rules[token] = diff

        rule_ok, rule_checks, rule_warnings = check_meaning_preservation(
            raw_text,
            rule_text,
            reference=rule_text,
            allowed_removed_negations=removed_by_rules,
        )
        if rule_ok:
            break
    if not rule_ok:
        # Если правила неожиданно испортили текст — возвращаем оригинал
        rule_text = raw_text
        rule_changes = []
        removed_by_rules = Counter()
        rule_ok, rule_checks, rule_warnings = check_meaning_preservation(
            raw_text, rule_text, reference=rule_text
        )

    # 2. Дополнительные кандидаты от парафразера
    active_paraphraser = paraphraser
    if active_paraphraser is None and (use_paraphraser or paraphraser_enabled_by_env()):
        try:
            active_paraphraser = Rut5Paraphraser()
        except Exception as exc:  # pragma: no cover - зависит от окружения
            extra_warnings.append(
                f"Парафразер недоступен, используется только упрощение по правилам: {exc}"
            )
            active_paraphraser = None

    # Кандидат: (текст, изменения, источник, опорный текст, допустимые утраты отрицаний)
    candidates: List[Tuple[str, List[Change], str, str, Counter]] = [
        (rule_text, rule_changes, "rules", rule_text, removed_by_rules)
    ]

    if active_paraphraser is not None:
        seen = {raw_text, rule_text}
        for base_text, base_source in ((raw_text, "rut5"), (rule_text, "rules+rut5")):
            if not base_text.strip():
                continue
            if base_source == "rules+rut5" and base_text == raw_text:
                continue
            try:
                generated = active_paraphraser.generate(base_text, num_return_sequences=num_paraphrases)
            except Exception as exc:  # pragma: no cover
                extra_warnings.append(f"Ошибка перефразирования: {exc}")
                continue
            for raw_cand in generated or []:
                cand_clean = cleanup_text(str(raw_cand))
                if not cand_clean or cand_clean in seen:
                    continue
                seen.add(cand_clean)
                if base_source == "rut5":
                    candidates.append((cand_clean, [], "rut5", raw_text, Counter()))
                else:
                    candidates.append(
                        (cand_clean, rule_changes, "rules+rut5", rule_text, removed_by_rules)
                    )

    # 3. Оценка кандидатов
    orig_words = word_count(raw_text)
    orig_report = analyzer.analyze(raw_text)
    best = None  # (score, text, changes, checks, warnings, source)
    best_rule_fallback = None
    evaluated = 0
    for cand_text, cand_changes, source, reference, allowed_negs in candidates:
        evaluated += 1
        checks_ok, checks, warnings = check_meaning_preservation(
            raw_text,
            cand_text,
            reference=reference,
            allowed_removed_negations=allowed_negs,
        )
        if not checks_ok:
            continue
        cand_rep = analyzer.analyze(cand_text)
        cand_words = word_count(cand_text)
        if cand_text == raw_text:
            continue
        improvement = (orig_report.index - cand_rep.index) * 1.0 + (orig_words - cand_words) * 2.0
        score = improvement + 0.01 * float(checks.get("content_overlap", 0.0))
        if source == "rules" and best_rule_fallback is None:
            best_rule_fallback = (score, cand_text, cand_changes, checks, warnings, source)
        if cand_rep.index < orig_report.index or cand_words < orig_words:
            if best is None or score > best[0]:
                best = (score, cand_text, cand_changes, checks, warnings, source)

    if best is not None:
        _, chosen_text, chosen_changes, chosen_checks, chosen_warnings, chosen_source = best
        result = _make_result(
            original=raw_text,
            simplified=chosen_text,
            analyzer=analyzer,
            changes=chosen_changes,
            checks=chosen_checks,
            accepted=True,
            source=chosen_source,
            warnings=list(chosen_warnings) + extra_warnings,
            candidates_considered=evaluated,
        )
        if chosen_text == rule_text:
            result.source = "rules"
        return result

    # Улучшающего варианта нет — возвращаем исходный текст
    if rule_text != raw_text and rule_ok:
        # Правила текст изменили, но индекс/длина не улучшились
        chosen_warnings = list(rule_warnings) + [
            "Формально текст изменился, но заметного упрощения не произошло — проверьте вариант вручную."
        ]
        return _make_result(
            original=raw_text,
            simplified=rule_text,
            analyzer=analyzer,
            changes=rule_changes,
            checks=rule_checks,
            accepted=True,
            source="rules",
            warnings=chosen_warnings + extra_warnings,
            candidates_considered=evaluated,
        )

    if orig_report.level == 0 and not rule_changes:
        warnings = ["Текст уже достаточно простой: упрощение не требуется."]
    else:
        warnings = [
            "Безопасных автоматических замен не найдено — текст оставлен без изменений. "
            "Учтите рекомендации из разбора."
        ]
    return _make_result(
        original=raw_text,
        simplified=raw_text,
        analyzer=analyzer,
        changes=[],
        checks=rule_checks,
        accepted=True,
        source="rules",
        warnings=warnings + extra_warnings,
        candidates_considered=evaluated,
    )


__all__ = [
    "Change",
    "MIN_CONTENT_OVERLAP",
    "PARAPHRASER_MODEL_NAME",
    "Rut5Paraphraser",
    "SimplificationResult",
    "apply_rule_replacements",
    "check_meaning_preservation",
    "cleanup_text",
    "paraphraser_enabled_by_env",
    "rule_based_simplify",
    "simplify_text",
]
