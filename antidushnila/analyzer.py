"""Объединённый анализ сообщения: правила + классификатор + индекс."""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional

import numpy as np

from .classifiers import (
    ENGINE_LABELS,
    BaseClassifier,
    RuleBasedClassifier,
    resolve_classifier,
)
from .config import (
    LEVEL_DESCRIPTIONS,
    LEVEL_LABELS,
    clamp_index,
    level_from_index,
)
from .rules import Issue, analyze_rules

# Ожидаемые значения индекса для каждого класса (используются при смешивании
# вероятностей классификатора с индексом по правилам).
CLASS_INDEX_ANCHORS = np.array([6.0, 40.0, 82.0])
RULE_WEIGHT = 0.55
MODEL_WEIGHT = 0.45


@dataclass
class SentenceAnalysis:
    """Результат анализа одного предложения."""

    sentence_index: int
    text: str
    start: int
    end: int
    word_count: int
    index: int
    level: int
    level_label: str
    rule_index: int
    probabilities: List[float]
    issues: List[Issue] = field(default_factory=list)

    def to_dict(self) -> dict:
        data = asdict(self)
        data["issues"] = [i.to_dict() for i in self.issues]
        return data


@dataclass
class AnalysisResult:
    """Полный результат анализа сообщения."""

    text: str
    word_count: int
    sentence_count: int
    index: int
    level: int
    level_label: str
    level_description: str
    rule_index: int
    rule_level: int
    probabilities: List[float]
    engine: str
    engine_label: str
    sentences: List[SentenceAnalysis] = field(default_factory=list)
    issues: List[Issue] = field(default_factory=list)
    recommendations: List[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "text": self.text,
            "word_count": self.word_count,
            "sentence_count": self.sentence_count,
            "index": self.index,
            "level": self.level,
            "level_label": self.level_label,
            "level_description": self.level_description,
            "rule_index": self.rule_index,
            "rule_level": self.rule_level,
            "probabilities": [round(float(p), 4) for p in self.probabilities],
            "engine": self.engine,
            "engine_label": self.engine_label,
            "sentences": [s.to_dict() for s in self.sentences],
            "issues": [i.to_dict() for i in self.issues],
            "recommendations": list(self.recommendations),
        }


def _blend_index(rule_index: int, probabilities: np.ndarray) -> int:
    ml_index = float(np.dot(probabilities, CLASS_INDEX_ANCHORS))
    return clamp_index(RULE_WEIGHT * rule_index + MODEL_WEIGHT * ml_index)


def _build_recommendations(issues: List[Issue]) -> List[str]:
    """Уникальные рекомендации в порядке появления с указанием числа повторов."""
    order: List[tuple] = []
    counts: Dict[tuple, int] = {}
    messages: Dict[tuple, str] = {}
    for issue in issues:
        key = (issue.rule, issue.phrase.lower())
        if key not in counts:
            order.append(key)
            counts[key] = 0
            messages[key] = issue.message
        counts[key] += 1
    result = []
    for key in order:
        msg = messages[key]
        if counts[key] > 1:
            msg = f"{msg} (встречается {counts[key]} раз(а))"
        result.append(msg)
    return result


class Analyzer:
    """Анализ текста: правила, классификатор, индекс и подсветка предложений."""

    def __init__(
        self,
        classifier: Optional[BaseClassifier] = None,
        *,
        engine: str = "auto",
        raw_data_path=None,
        sklearn_model_path=None,
        transformer_dir=None,
    ):
        if classifier is not None:
            self.classifier = classifier
        elif engine == "rules":
            self.classifier = RuleBasedClassifier()
        else:
            self.classifier = resolve_classifier(
                engine,
                raw_data_path=raw_data_path or _default_raw_path(),
                sklearn_model_path=sklearn_model_path or _default_sklearn_path(),
                transformer_dir=transformer_dir or _default_transformer_dir(),
            )
        self.uses_model = not isinstance(self.classifier, RuleBasedClassifier)
        self.engine = self.classifier.name
        self.engine_label = ENGINE_LABELS.get(self.engine, self.classifier.engine_label or self.engine)

    def rule_report(self, text: str):
        return analyze_rules(str(text or ""))

    def analyze(self, text: str) -> AnalysisResult:
        raw_text = "" if text is None else str(text)
        rule = analyze_rules(raw_text)

        if not raw_text.strip():
            probs = np.array([0.86, 0.12, 0.02], dtype=float)
            return AnalysisResult(
                text=raw_text,
                word_count=0,
                sentence_count=0,
                index=0,
                level=0,
                level_label=LEVEL_LABELS[0],
                level_description=LEVEL_DESCRIPTIONS[0],
                rule_index=0,
                rule_level=0,
                probabilities=probs.tolist(),
                engine=self.engine,
                engine_label=self.engine_label,
                sentences=[],
                issues=[],
                recommendations=[],
            )

        if self.uses_model:
            doc_probs = np.asarray(self.classifier.predict_proba([raw_text])[0], dtype=float)
        else:
            doc_probs = np.asarray(
                RuleBasedClassifier().predict_proba([raw_text])[0], dtype=float
            )

        if self.uses_model:
            index = _blend_index(rule.index, doc_probs)
        else:
            index = rule.index
        level = level_from_index(index)

        # Предложения: классификатор оценивает каждое предложение отдельно
        sentence_probs: Optional[np.ndarray] = None
        if self.uses_model and rule.sentences:
            sentence_texts = [s.text for s in rule.sentences]
            try:
                sentence_probs = np.asarray(
                    self.classifier.predict_proba(sentence_texts), dtype=float
                )
                if sentence_probs.shape != (len(sentence_texts), 3):
                    sentence_probs = None
            except Exception:
                sentence_probs = None

        sentences: List[SentenceAnalysis] = []
        for pos, s in enumerate(rule.sentences):
            if sentence_probs is not None:
                s_probs = sentence_probs[pos]
                s_index = _blend_index(s.index, s_probs)
            else:
                s_probs = np.asarray(
                    RuleBasedClassifier().predict_proba([s.text])[0], dtype=float
                )
                s_index = s.index
            s_level = level_from_index(s_index)
            sentences.append(
                SentenceAnalysis(
                    sentence_index=s.sentence_index,
                    text=s.text,
                    start=s.start,
                    end=s.end,
                    word_count=s.word_count,
                    index=s_index,
                    level=s_level,
                    level_label=LEVEL_LABELS[s_level],
                    rule_index=s.index,
                    probabilities=[round(float(p), 4) for p in s_probs],
                    issues=list(s.issues),
                )
            )

        return AnalysisResult(
            text=raw_text,
            word_count=rule.word_count,
            sentence_count=rule.sentence_count,
            index=index,
            level=level,
            level_label=LEVEL_LABELS[level],
            level_description=LEVEL_DESCRIPTIONS[level],
            rule_index=rule.index,
            rule_level=rule.level,
            probabilities=[round(float(p), 4) for p in doc_probs],
            engine=self.engine,
            engine_label=self.engine_label,
            sentences=sentences,
            issues=list(rule.issues),
            recommendations=_build_recommendations(rule.issues),
        )


# ---------------------------------------------------------------------------
# Глобальный анализатор по умолчанию
# ---------------------------------------------------------------------------

_DEFAULT_ANALYZERS: Dict[str, Analyzer] = {}


def _env_or(value, env_name: str, default):
    return value if value is not None else os.environ.get(env_name, default)


def _default_raw_path():
    return _env_or(None, "ANTIDUSHNILA_DATA", None) or _config().RAW_DATASET_PATH


def _default_sklearn_path():
    return _env_or(None, "ANTIDUSHNILA_SKLEARN_MODEL", None) or _config().SKLEARN_MODEL_PATH


def _default_transformer_dir():
    return _env_or(None, "ANTIDUSHNILA_TRANSFORMER_DIR", None) or _config().TRANSFORMER_MODEL_DIR


def _config():
    from . import config

    return config


def get_default_engine_mode() -> str:
    """Режим бэкенда: auto / transformer / sklearn / rules (env ANTIDUSHNILA_ENGINE)."""
    return os.environ.get("ANTIDUSHNILA_ENGINE", "auto").lower()


def get_default_analyzer(mode: Optional[str] = None) -> Analyzer:
    """Вернуть кэшированный анализатор для указанного режима."""
    mode = (mode or get_default_engine_mode()).lower()
    if mode not in _DEFAULT_ANALYZERS:
        _DEFAULT_ANALYZERS[mode] = Analyzer(engine=mode)
    return _DEFAULT_ANALYZERS[mode]


def analyze_text(text: str, mode: Optional[str] = None) -> AnalysisResult:
    """Быстрый способ проанализировать текст анализатором по умолчанию."""
    return get_default_analyzer(mode).analyze(text)


def reset_default_analyzers() -> None:
    """Сбросить кэш анализаторов (полезно в тестах и после переобучения)."""
    _DEFAULT_ANALYZERS.clear()


__all__ = [
    "Analyzer",
    "AnalysisResult",
    "SentenceAnalysis",
    "analyze_text",
    "get_default_analyzer",
    "get_default_engine_mode",
    "reset_default_analyzers",
]
