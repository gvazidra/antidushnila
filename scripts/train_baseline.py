"""Обучение базовой модели TF-IDF + логистическая регрессия.

Запуск:
    python -m scripts.train_baseline
    python -m scripts.train_baseline --model models/tfidf_logreg.joblib
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from antidushnila.classifiers import SklearnClassifier  # noqa: E402
from antidushnila.config import (  # noqa: E402
    RANDOM_SEED,
    REPORTS_DIR,
    SKLEARN_MODEL_PATH,
    TEST_PATH,
    TRAIN_PATH,
    VAL_PATH,
)
from antidushnila.dataset import load_labeled, validate_labeled  # noqa: E402
from antidushnila.metrics import (  # noqa: E402
    evaluate_classifier,
    evaluate_predictions,
    format_metrics_table,
    save_confusion_matrix,
)
from scripts._common import setup_console  # noqa: E402


def cross_validate_macro_f1(train_df, n_splits: int = 5, seed: int = RANDOM_SEED):
    """Кросс-валидация по группам на обучающей выборке (macro-F1)."""
    n_groups = train_df["group_id"].nunique()
    n_splits = min(n_splits, n_groups)
    if n_splits < 2:
        return None
    try:
        from sklearn.base import clone
        from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict

        cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        pipe = SklearnClassifier.build_pipeline(seed=seed)
        y = train_df["label"].astype(int).to_numpy()
        pred = cross_val_predict(
            pipe,
            train_df["text"].astype(str).tolist(),
            y,
            groups=train_df["group_id"].astype(str).to_numpy(),
            cv=cv,
            method="predict",
        )
        metrics = evaluate_predictions(y, pred)
        return {
            "n_splits": n_splits,
            "macro_f1": metrics["macro_f1"],
            "accuracy": metrics["accuracy"],
        }
    except Exception as exc:  # pragma: no cover - зависит от версии sklearn
        return {"error": str(exc)}


def train_and_save(
    *,
    train_path=TRAIN_PATH,
    val_path=VAL_PATH,
    test_path=TEST_PATH,
    model_path=SKLEARN_MODEL_PATH,
    metrics_path=None,
    seed: int = RANDOM_SEED,
    cv_splits: int = 5,
) -> dict:
    train_df = load_labeled(train_path)
    validate_labeled(train_df)
    val_df = load_labeled(val_path) if Path(val_path).exists() else None
    test_df = load_labeled(test_path) if Path(test_path).exists() else None

    model = SklearnClassifier.train_from_dataframe(train_df, seed=seed)
    cv_result = cross_validate_macro_f1(train_df, n_splits=cv_splits, seed=seed)
    model.meta.update(
        {
            "train_size": int(len(train_df)),
            "seed": seed,
            "cv_macro_f1": (cv_result or {}).get("macro_f1"),
            "trained_on": str(Path(train_path).name),
        }
    )
    saved_path = model.save(model_path)

    results = {
        "model": "tfidf_logreg",
        "seed": seed,
        "train_size": int(len(train_df)),
        "cross_validation": cv_result,
        "metrics": {"train": evaluate_classifier(model, train_df["text"], train_df["label"])},
        "saved_model": str(saved_path),
    }
    if val_df is not None:
        results["metrics"]["val"] = evaluate_classifier(model, val_df["text"], val_df["label"])
    if test_df is not None:
        results["metrics"]["test"] = evaluate_classifier(model, test_df["text"], test_df["label"])

    if metrics_path is not None:
        metrics_path = Path(metrics_path)
        metrics_path.parent.mkdir(parents=True, exist_ok=True)
        metrics_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
        if test_df is not None:
            save_confusion_matrix(
                results["metrics"]["test"]["confusion_matrix"],
                metrics_path.parent / "confusion_matrix_tfidf_logreg.png",
                title="TF-IDF + LogReg: тестовая выборка",
            )
    return results


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Обучение TF-IDF + LogReg")
    parser.add_argument("--train", default=str(TRAIN_PATH))
    parser.add_argument("--val", default=str(VAL_PATH))
    parser.add_argument("--test", default=str(TEST_PATH))
    parser.add_argument("--model", default=str(SKLEARN_MODEL_PATH))
    parser.add_argument("--metrics", default=str(REPORTS_DIR / "baseline_metrics.json"))
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    parser.add_argument("--cv", type=int, default=5)
    return parser


def main(argv=None) -> int:
    setup_console()
    args = build_parser().parse_args(argv)
    results = train_and_save(
        train_path=args.train,
        val_path=args.val,
        test_path=args.test,
        model_path=args.model,
        metrics_path=args.metrics,
        seed=args.seed,
        cv_splits=args.cv,
    )
    print("Модель сохранена:", results["saved_model"])
    cv = results.get("cross_validation") or {}
    if "macro_f1" in cv:
        print(f"Кросс-валидация ({cv['n_splits']} фолдов по группам): macro-F1 = {cv['macro_f1']:.4f}")
    table = format_metrics_table(
        {f"{key}": value for key, value in results["metrics"].items()}
    )
    print(table)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
