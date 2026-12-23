"""Общие константы и настройки приложения."""

from __future__ import annotations

import os
from pathlib import Path

# Каталоги проекта
ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
MODELS_DIR = ROOT_DIR / "models"
REPORTS_DIR = ROOT_DIR / "reports"

# Пути к данным и моделям (переопределяются переменными окружения)
RAW_DATASET_PATH = Path(os.environ.get("ANTIDUSHNILA_DATA", DATA_DIR / "examples.csv"))
TRAIN_PATH = Path(os.environ.get("ANTIDUSHNILA_TRAIN", DATA_DIR / "train.csv"))
VAL_PATH = Path(os.environ.get("ANTIDUSHNILA_VAL", DATA_DIR / "val.csv"))
TEST_PATH = Path(os.environ.get("ANTIDUSHNILA_TEST", DATA_DIR / "test.csv"))
TEST_CASES_PATH = Path(os.environ.get("ANTIDUSHNILA_TEST_CASES", DATA_DIR / "test_cases.json"))

SKLEARN_MODEL_PATH = Path(
    os.environ.get("ANTIDUSHNILA_SKLEARN_MODEL", MODELS_DIR / "tfidf_logreg.joblib")
)
TRANSFORMER_MODEL_DIR = Path(
    os.environ.get("ANTIDUSHNILA_TRANSFORMER_DIR", MODELS_DIR / "rubert-tiny2-antidushnila")
)

# Названия уровней перегруженности (классы 0, 1, 2)
LEVEL_LABELS = ("Низкая", "Средняя", "Высокая")
LEVEL_DESCRIPTIONS = (
    "Сообщение понятное, существенного упрощения не требуется.",
    "Есть отдельные избыточные или сложные формулировки — их стоит упростить.",
    "Сообщение существенно перегружено и требует переработки.",
)

# Границы индекса «душности» (0–100):
#   0..17  — низкая перегруженность  (класс 0)
#   18..54 — средняя перегруженность (класс 1)
#   55..100 — высокая перегруженность (класс 2)
INDEX_MEDIUM_MIN = 18
INDEX_HIGH_MIN = 55


def level_from_index(index: float) -> int:
    """Перевести числовой индекс 0–100 в класс перегруженности 0/1/2."""
    if index >= INDEX_HIGH_MIN:
        return 2
    if index >= INDEX_MEDIUM_MIN:
        return 1
    return 0


def level_label(level: int) -> str:
    """Название уровня по номеру класса."""
    if level not in (0, 1, 2):
        raise ValueError(f"Недопустимый уровень перегруженности: {level!r}")
    return LEVEL_LABELS[level]


def clamp_index(value: float) -> int:
    """Округлить и ограничить индекс диапазоном 0–100."""
    return int(max(0, min(100, round(float(value)))))


# Соотношение выборок и seed для воспроизводимости
SPLIT_FRACTIONS = (0.70, 0.15, 0.15)
RANDOM_SEED = 42
