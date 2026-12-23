"""«Антидушнила» — анализ речевой перегруженности русскоязычных сообщений.

Пакет предоставляет:
    * :func:`analyze_text` — полный разбор сообщения (индекс, уровень,
      подсветка предложений, замечания);
    * :func:`simplify_text` — упрощение текста по правилам (и опционально
      с помощью rut5-парафразера) с проверкой сохранения смысла;
    * готовые классификаторы (правила, TF-IDF + логистическая регрессия,
      опционально rubert-tiny2) и утилиты для работы с датасетом.
"""

from .analyzer import Analyzer, analyze_text, get_default_analyzer
from .config import (
    INDEX_HIGH_MIN,
    INDEX_MEDIUM_MIN,
    LEVEL_DESCRIPTIONS,
    LEVEL_LABELS,
    level_from_index,
    level_label,
)
from .simplify import SimplificationResult, simplify_text

__all__ = [
    "Analyzer",
    "analyze_text",
    "get_default_analyzer",
    "simplify_text",
    "SimplificationResult",
    "INDEX_MEDIUM_MIN",
    "INDEX_HIGH_MIN",
    "LEVEL_LABELS",
    "LEVEL_DESCRIPTIONS",
    "level_from_index",
    "level_label",
]

__version__ = "1.0.0"
