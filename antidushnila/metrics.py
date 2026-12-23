"""Метрики качества классификации и анализ ошибок."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence

import numpy as np
import pandas as pd

LABELS = [0, 1, 2]
LABEL_DISPLAY = {0: "Низкая (0)", 1: "Средняя (1)", 2: "Высокая (2)"}


def evaluate_predictions(
    y_true: Sequence[int], y_pred: Sequence[int]
) -> Dict[str, object]:
    """Посчитать accuracy, macro-F1, precision/recall по классам и матрицу ошибок."""
    from sklearn.metrics import (
        accuracy_score,
        classification_report,
        confusion_matrix,
        f1_score,
        precision_recall_fscore_support,
    )

    y_true = np.asarray(list(y_true), dtype=int)
    y_pred = np.asarray(list(y_pred), dtype=int)
    if y_true.shape != y_pred.shape:
        raise ValueError("Длины y_true и y_pred должны совпадать")
    if y_true.size == 0:
        raise ValueError("Пустые списки меток")

    accuracy = float(accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, labels=LABELS, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(y_true, y_pred, labels=LABELS, average="weighted", zero_division=0))
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=LABELS, zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=LABELS)

    per_class = {}
    for i, label in enumerate(LABELS):
        per_class[str(label)] = {
            "precision": round(float(precision[i]), 4),
            "recall": round(float(recall[i]), 4),
            "f1": round(float(f1[i]), 4),
            "support": int(support[i]),
            "name": LABEL_DISPLAY[label],
        }

    report_text = classification_report(
        y_true,
        y_pred,
        labels=LABELS,
        target_names=[LABEL_DISPLAY[l] for l in LABELS],
        zero_division=0,
        digits=4,
    )
    return {
        "accuracy": round(accuracy, 4),
        "macro_f1": round(macro_f1, 4),
        "weighted_f1": round(weighted_f1, 4),
        "per_class": per_class,
        "confusion_matrix": cm.astype(int).tolist(),
        "support": int(y_true.size),
        "classification_report": report_text,
    }


def evaluate_classifier(classifier, texts: Sequence[str], y_true: Sequence[int]) -> Dict[str, object]:
    """Оценить классификатор с интерфейсом predict/predict_proba."""
    y_pred = np.asarray(classifier.predict(list(texts)), dtype=int)
    metrics = evaluate_predictions(y_true, y_pred)
    metrics["classifier"] = getattr(classifier, "name", classifier.__class__.__name__)
    return metrics


def confusion_matrix_figure(
    cm: Sequence[Sequence[int]],
    *,
    title: str = "Матрица ошибок",
    labels: Optional[Sequence[str]] = None,
):
    """Построить рисунок матрицы ошибок (matplotlib, без seaborn)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cm_arr = np.asarray(cm, dtype=float)
    if labels is None:
        labels = ["Низкая", "Средняя", "Высокая"]
    fig, ax = plt.subplots(figsize=(5.2, 4.4), dpi=120)
    im = ax.imshow(cm_arr, interpolation="nearest", cmap="Blues")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set(
        xticks=np.arange(len(labels)),
        yticks=np.arange(len(labels)),
        xticklabels=labels,
        yticklabels=labels,
        ylabel="Истинный класс",
        xlabel="Предсказанный класс",
        title=title,
    )
    thresh = cm_arr.max() / 2.0 if cm_arr.size else 0.0
    for i in range(cm_arr.shape[0]):
        for j in range(cm_arr.shape[1]):
            ax.text(
                j,
                i,
                int(cm_arr[i, j]),
                ha="center",
                va="center",
                color="white" if cm_arr[i, j] > thresh else "black",
                fontsize=11,
            )
    fig.tight_layout()
    return fig


def save_confusion_matrix(
    cm: Sequence[Sequence[int]],
    path: str | Path,
    *,
    title: str = "Матрица ошибок",
) -> Path:
    """Сохранить матрицу ошибок в PNG."""
    import matplotlib.pyplot as plt

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig = confusion_matrix_figure(cm, title=title)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def error_analysis(
    df: pd.DataFrame,
    y_pred: Sequence[int],
    *,
    probabilities: Optional[np.ndarray] = None,
    max_errors: Optional[int] = None,
) -> pd.DataFrame:
    """Таблица ошибочно классифицированных примеров (с уверенностью модели)."""
    work = df.copy().reset_index(drop=True)
    preds = np.asarray(list(y_pred), dtype=int)
    if len(work) != len(preds):
        raise ValueError("Число предсказаний не совпадает с числом примеров")
    work["predicted_label"] = preds
    if probabilities is not None:
        probs = np.asarray(probabilities, dtype=float)
        work["confidence"] = np.round(probs.max(axis=1), 4)
        for cls in LABELS:
            work[f"prob_{cls}"] = np.round(probs[:, cls], 4)
    wrong = work[work["label"].astype(int) != work["predicted_label"]]
    if "confidence" in wrong.columns:
        wrong = wrong.sort_values("confidence", ascending=False)
    if max_errors is not None:
        wrong = wrong.head(max_errors)
    cols = [c for c in ["id", "text", "label", "predicted_label", "confidence", "prob_0", "prob_1", "prob_2"] if c in wrong.columns]
    return wrong[cols].reset_index(drop=True)


def format_metrics_table(results: Dict[str, Dict[str, object]]) -> str:
    """Текстовая таблица сравнения моделей."""
    lines = [
        f"{'Модель':<34} {'Accuracy':>9} {'Macro-F1':>9} {'F1(0)':>7} {'F1(1)':>7} {'F1(2)':>7}",
        "-" * 79,
    ]
    for name, metrics in results.items():
        pc = metrics.get("per_class", {})
        f1 = [pc.get(str(c), {}).get("f1", 0.0) for c in LABELS]
        lines.append(
            f"{name[:34]:<34} {metrics.get('accuracy', 0.0):>9.4f} "
            f"{metrics.get('macro_f1', 0.0):>9.4f} {f1[0]:>7.4f} {f1[1]:>7.4f} {f1[2]:>7.4f}"
        )
    return "\n".join(lines)


__all__ = [
    "LABELS",
    "LABEL_DISPLAY",
    "confusion_matrix_figure",
    "error_analysis",
    "evaluate_classifier",
    "evaluate_predictions",
    "format_metrics_table",
    "save_confusion_matrix",
]
