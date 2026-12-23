"""Классификаторы перегруженности: правила, TF-IDF + LogReg и rubert-tiny2.

Все классификаторы возвращают вероятности трёх классов в порядке [0, 1, 2]
(низкая, средняя, высокая перегруженность).
"""

from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from .config import (
    LEVEL_LABELS,
    RANDOM_SEED,
    RAW_DATASET_PATH,
    SKLEARN_MODEL_PATH,
    TRANSFORMER_MODEL_DIR,
)
from .dataset import load_labeled, validate_labeled
from .rules import analyze_rules

NUM_CLASSES = 3
CLASSES = np.array([0, 1, 2])

ENGINE_LABELS = {
    "rules": "Правила (без нейросети)",
    "tfidf-logreg": "TF-IDF + логистическая регрессия",
    "rubert-tiny2": "rubert-tiny2 (дообученная)",
}


def _as_list(texts: Iterable[str] | str) -> List[str]:
    if isinstance(texts, str):
        return [texts]
    return [str(t) if t is not None else "" for t in texts]


class BaseClassifier:
    """Общий интерфейс классификатора."""

    name: str = "base"
    engine_label: str = ""

    def predict_proba(self, texts: Iterable[str] | str) -> np.ndarray:  # pragma: no cover
        raise NotImplementedError

    def predict(self, texts: Iterable[str] | str) -> np.ndarray:
        probs = self.predict_proba(texts)
        return probs.argmax(axis=1)

    def predict_with_confidence(self, texts: Iterable[str] | str) -> Tuple[np.ndarray, np.ndarray]:
        probs = self.predict_proba(texts)
        return probs.argmax(axis=1), probs.max(axis=1)

    def info(self) -> Dict[str, str]:
        return {"name": self.name, "label": self.engine_label or self.name}


# ---------------------------------------------------------------------------
# Классификатор по правилам
# ---------------------------------------------------------------------------

class RuleBasedClassifier(BaseClassifier):
    """Классификатор, основанный только на правилах и индексе перегруженности."""

    name = "rules"
    engine_label = ENGINE_LABELS["rules"]

    _PROFILES = {
        0: (0.86, 0.12, 0.02),
        1: (0.07, 0.78, 0.15),
        2: (0.02, 0.18, 0.80),
    }

    def predict_proba(self, texts: Iterable[str] | str) -> np.ndarray:
        rows = []
        for text in _as_list(texts):
            report = analyze_rules(text)
            rows.append(self._PROFILES[report.level])
        if not rows:
            return np.zeros((0, 3), dtype=float)
        return np.asarray(rows, dtype=float)

    def predict(self, texts: Iterable[str] | str) -> np.ndarray:
        return np.asarray([analyze_rules(t).level for t in _as_list(texts)], dtype=int)


# ---------------------------------------------------------------------------
# TF-IDF + логистическая регрессия
# ---------------------------------------------------------------------------

def _normalize_for_vectorizer(text: str) -> str:
    """Нижний регистр, ё→е, схлопывание пробелов (для TF-IDF)."""
    return " ".join((text or "").lower().replace("ё", "е").split())


class SklearnClassifier(BaseClassifier):
    """Базовая модель: TF-IDF (слова + символьные n-граммы) + LogReg."""

    name = "tfidf-logreg"
    engine_label = ENGINE_LABELS["tfidf-logreg"]

    def __init__(self, pipeline=None, classes: Optional[Sequence[int]] = None, meta: Optional[dict] = None):
        self.pipeline = pipeline
        self.classes_ = np.asarray(sorted(int(c) for c in (classes if classes is not None else CLASSES)))
        self.meta = meta or {}

    @staticmethod
    def build_pipeline(seed: int = RANDOM_SEED, C: float = 5.0):
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import FeatureUnion, Pipeline

        features = FeatureUnion(
            [
                (
                    "word",
                    TfidfVectorizer(
                        analyzer="word",
                        ngram_range=(1, 2),
                        lowercase=False,
                        preprocessor=_normalize_for_vectorizer,
                        sublinear_tf=True,
                        min_df=1,
                    ),
                ),
                (
                    "char",
                    TfidfVectorizer(
                        analyzer="char_wb",
                        ngram_range=(3, 5),
                        lowercase=False,
                        preprocessor=_normalize_for_vectorizer,
                        sublinear_tf=True,
                        min_df=1,
                    ),
                ),
            ]
        )
        clf = LogisticRegression(
            max_iter=4000,
            C=C,
            class_weight="balanced",
            random_state=seed,
        )
        return Pipeline([("features", features), ("clf", clf)])

    def fit(self, texts: Sequence[str], labels: Sequence[int], seed: int = RANDOM_SEED) -> "SklearnClassifier":
        texts = [str(t) for t in texts]
        y = np.asarray(labels, dtype=int)
        present = sorted(set(int(v) for v in y))
        if not present:
            raise ValueError("Нельзя обучить классификатор на пустой выборке")
        self.pipeline = self.build_pipeline(seed=seed)
        self.pipeline.fit(texts, y)
        self.classes_ = np.asarray(sorted(int(c) for c in self.pipeline.classes_))
        self.meta = {"train_size": len(texts), "seed": seed}
        return self

    def predict_proba(self, texts: Iterable[str] | str) -> np.ndarray:
        if self.pipeline is None:
            raise RuntimeError("Модель не обучена")
        items = _as_list(texts)
        if not items:
            return np.zeros((0, NUM_CLASSES), dtype=float)
        raw = np.asarray(self.pipeline.predict_proba(items), dtype=float)
        out = np.zeros((len(items), NUM_CLASSES), dtype=float)
        for col, cls in enumerate(self.pipeline.classes_):
            out[:, int(cls)] = raw[:, col]
        # Нормируем на случай отсутствующих классов
        sums = out.sum(axis=1, keepdims=True)
        sums[sums == 0] = 1.0
        return out / sums

    def save(self, path: str | Path) -> Path:
        import joblib

        if self.pipeline is None:
            raise RuntimeError("Нечего сохранять: модель не обучена")
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "model": self.pipeline,
            "classes": [int(c) for c in self.classes_],
            "meta": self.meta,
            "format": "antidushnila-sklearn-v1",
        }
        joblib.dump(payload, path)
        return path

    @classmethod
    def load(cls, path: str | Path) -> "SklearnClassifier":
        import joblib

        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Модель не найдена: {path}")
        payload = joblib.load(path)
        if not isinstance(payload, dict) or "model" not in payload:
            raise ValueError(f"Некорректный формат файла модели: {path}")
        return cls(payload["model"], payload.get("classes"), payload.get("meta"))

    @classmethod
    def train_from_dataframe(cls, df, seed: int = RANDOM_SEED) -> "SklearnClassifier":
        return cls().fit(df["text"].astype(str).tolist(), df["label"].astype(int).tolist(), seed=seed)

    @classmethod
    def train_from_csv(
        cls, path: str | Path = RAW_DATASET_PATH, seed: int = RANDOM_SEED, save_to: Optional[str | Path] = None
    ) -> "SklearnClassifier":
        df = load_labeled(path)
        validate_labeled(df)
        model = cls.train_from_dataframe(df, seed=seed)
        if save_to is not None:
            model.save(save_to)
        return model


# ---------------------------------------------------------------------------
# rubert-tiny2 (Hugging Face Transformers)
# ---------------------------------------------------------------------------

def transformer_dependencies_available() -> bool:
    """Установлены ли torch и transformers."""
    try:
        import torch  # noqa: F401
        import transformers  # noqa: F401

        return True
    except Exception:
        return False


class TransformerClassifier(BaseClassifier):
    """Обёртка над дообученной моделью AutoModelForSequenceClassification."""

    name = "rubert-tiny2"
    engine_label = ENGINE_LABELS["rubert-tiny2"]

    def __init__(
        self,
        model_dir: str | Path = TRANSFORMER_MODEL_DIR,
        *,
        device: Optional[str] = None,
        max_length: int = 128,
        batch_size: int = 32,
    ):
        try:
            import torch
            from transformers import AutoModelForSequenceClassification, AutoTokenizer
        except Exception as exc:  # pragma: no cover - зависит от окружения
            raise ImportError(
                "Для работы rubert-tiny2 установите torch и transformers: "
                "pip install torch transformers"
            ) from exc

        self._torch = torch
        self.model_dir = Path(model_dir)
        if not self.model_dir.exists():
            raise FileNotFoundError(
                f"Каталог с дообученной моделью не найден: {self.model_dir}. "
                "Обучите её командой: python -m scripts.train_transformer"
            )
        self.tokenizer = AutoTokenizer.from_pretrained(str(self.model_dir))
        self.model = AutoModelForSequenceClassification.from_pretrained(str(self.model_dir))
        if device in (None, "auto"):
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        self.model.to(self.device)
        self.model.eval()
        self.max_length = max_length
        self.batch_size = batch_size

        # Соответствие выходных столбцов модели классам 0/1/2.
        # Наш скрипт обучения использует метки 0/1/2 как id классов, поэтому
        # по умолчанию столбец i соответствует классу i; при необходимости
        # порядок можно переопределить в label_map.json.
        self._output_to_class = [0, 1, 2]
        label_map_path = self.model_dir / "label_map.json"
        if label_map_path.exists():
            mapping = json.loads(label_map_path.read_text(encoding="utf-8"))
            columns = mapping.get("output_columns")
            if isinstance(columns, list) and len(columns) == NUM_CLASSES:
                self._output_to_class = [int(c) for c in columns]

    def predict_proba(self, texts: Iterable[str] | str) -> np.ndarray:
        torch = self._torch
        items = _as_list(texts)
        if not items:
            return np.zeros((0, NUM_CLASSES), dtype=float)
        result: List[np.ndarray] = []
        for start in range(0, len(items), self.batch_size):
            batch = items[start : start + self.batch_size]
            enc = self.tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            )
            enc = {k: v.to(self.device) for k, v in enc.items()}
            with torch.no_grad():
                logits = self.model(**enc).logits
                probs = torch.softmax(logits, dim=-1).cpu().numpy()
            out = np.zeros((len(batch), NUM_CLASSES), dtype=float)
            for out_idx, cls in enumerate(self._output_to_class[: probs.shape[1]]):
                out[:, int(cls)] = probs[:, out_idx]
            result.append(out)
        return np.vstack(result)


# ---------------------------------------------------------------------------
# Выбор бэкенда
# ---------------------------------------------------------------------------

def transformer_model_exists(path: str | Path = TRANSFORMER_MODEL_DIR) -> bool:
    path = Path(path)
    return (path / "config.json").exists() and (
        (path / "model.safetensors").exists() or (path / "pytorch_model.bin").exists()
    )


def available_backends(
    *,
    sklearn_model_path: str | Path = SKLEARN_MODEL_PATH,
    transformer_dir: str | Path = TRANSFORMER_MODEL_DIR,
) -> Dict[str, bool]:
    """Какие бэкенды доступны в текущем окружении."""
    return {
        "rules": True,
        "sklearn": importlib.util.find_spec("sklearn") is not None,
        "sklearn_model": Path(sklearn_model_path).exists(),
        "transformer_deps": transformer_dependencies_available(),
        "transformer_model": transformer_model_exists(transformer_dir),
    }


def resolve_classifier(
    mode: str = "auto",
    *,
    raw_data_path: str | Path = RAW_DATASET_PATH,
    sklearn_model_path: str | Path = SKLEARN_MODEL_PATH,
    transformer_dir: str | Path = TRANSFORMER_MODEL_DIR,
    seed: int = RANDOM_SEED,
    train_if_missing: bool = True,
) -> BaseClassifier:
    """Подобрать классификатор согласно режиму.

    Режимы:
        * ``auto`` — rubert-tiny2 (если обученная модель и зависимости есть),
          иначе сохранённая/обученная TF-IDF-модель, иначе правила;
        * ``transformer`` — только rubert-tiny2;
        * ``sklearn`` — только TF-IDF + LogReg (при отсутствии файла обучается);
        * ``rules`` — только правила.
    """
    mode = (mode or "auto").lower()
    if mode == "rules":
        return RuleBasedClassifier()

    raw_data_path = Path(raw_data_path)
    transformer_dir = Path(transformer_dir)
    sklearn_model_path = Path(sklearn_model_path)

    if mode in ("auto", "transformer"):
        if transformer_model_exists(transformer_dir) and transformer_dependencies_available():
            try:
                return TransformerClassifier(transformer_dir)
            except Exception:
                if mode == "transformer":
                    raise
        elif mode == "transformer":
            if not transformer_model_exists(transformer_dir):
                raise FileNotFoundError(
                    f"Дообученная модель не найдена: {transformer_dir}. "
                    "Запустите python -m scripts.train_transformer"
                )
            raise ImportError(
                "Установите torch и transformers: pip install torch transformers"
            )

    if mode in ("auto", "sklearn"):
        if sklearn_model_path.exists():
            try:
                # Если датасет новее модели — переобучаем, чтобы модель не устарела
                if raw_data_path.exists() and raw_data_path.stat().st_mtime > sklearn_model_path.stat().st_mtime:
                    if train_if_missing:
                        model = SklearnClassifier.train_from_csv(raw_data_path, seed=seed)
                        model.save(sklearn_model_path)
                        return model
                return SklearnClassifier.load(sklearn_model_path)
            except Exception:
                if mode == "sklearn" and not train_if_missing:
                    raise
        if raw_data_path.exists() and train_if_missing:
            try:
                model = SklearnClassifier.train_from_csv(raw_data_path, seed=seed)
                model.save(sklearn_model_path)
                return model
            except Exception:
                if mode == "sklearn":
                    raise
        if mode == "sklearn":
            raise FileNotFoundError(
                f"Модель {sklearn_model_path} не найдена, а датасет {raw_data_path} недоступен"
            )

    return RuleBasedClassifier()


__all__ = [
    "BaseClassifier",
    "ENGINE_LABELS",
    "RuleBasedClassifier",
    "SklearnClassifier",
    "TransformerClassifier",
    "available_backends",
    "resolve_classifier",
    "transformer_dependencies_available",
    "transformer_model_exists",
]
