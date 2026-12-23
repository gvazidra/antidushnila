"""Сравнение нейросетевого подхода с базовыми методами на тестовой выборке.

Запуск:
    python -m scripts.evaluate
    python -m scripts.evaluate --transformer-dir models/rubert-tiny2-antidushnila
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
import pandas as pd  # noqa: E402

from antidushnila.classifiers import (  # noqa: E402
    RuleBasedClassifier,
    SklearnClassifier,
    TransformerClassifier,
    transformer_dependencies_available,
    transformer_model_exists,
)
from antidushnila.config import (  # noqa: E402
    RANDOM_SEED,
    REPORTS_DIR,
    TEST_PATH,
    TRAIN_PATH,
    TRANSFORMER_MODEL_DIR,
    VAL_PATH,
)
from antidushnila.dataset import load_labeled, validate_labeled  # noqa: E402
from antidushnila.metrics import (  # noqa: E402
    error_analysis,
    evaluate_classifier,
    format_metrics_table,
    save_confusion_matrix,
)
from scripts._common import setup_console  # noqa: E402


def _safe_name(name: str) -> str:
    return name.replace("-", "_").replace(" ", "_")


def run_evaluation(
    *,
    train_path=TRAIN_PATH,
    val_path=VAL_PATH,
    test_path=TEST_PATH,
    reports_dir=REPORTS_DIR,
    transformer_dir=TRANSFORMER_MODEL_DIR,
    seed: int = RANDOM_SEED,
    include_transformer: bool = True,
    save_files: bool = True,
) -> dict:
    reports_dir = Path(reports_dir)
    train_df = load_labeled(train_path)
    validate_labeled(train_df)
    val_df = load_labeled(val_path) if Path(val_path).exists() else None
    test_df = load_labeled(test_path)
    validate_labeled(test_df)

    classifiers = {}
    rules_clf = RuleBasedClassifier()
    classifiers["rules"] = ("Правила (индекс)", rules_clf)

    sklearn_clf = SklearnClassifier.train_from_dataframe(train_df, seed=seed)
    classifiers["tfidf_logreg"] = ("TF-IDF + LogReg", sklearn_clf)

    notes = []
    if include_transformer:
        if transformer_model_exists(transformer_dir) and transformer_dependencies_available():
            try:
                classifiers["rubert_tiny2"] = (
                    "rubert-tiny2",
                    TransformerClassifier(transformer_dir),
                )
            except Exception as exc:  # pragma: no cover
                notes.append(f"rubert-tiny2 не загружена: {exc}")
        else:
            notes.append(
                "rubert-tiny2 не оценена: модель не обучена или не установлены torch/transformers "
                "(см. python -m scripts.train_transformer)."
            )

    display_names = {}
    results_by_split = {"test": {}, "val": {}}
    outputs = {"models": {}, "notes": notes, "seed": seed}

    for key, (display, clf) in classifiers.items():
        display_names[key] = display
        outputs["models"][key] = {"display_name": display}

        for split_name, df in (("val", val_df), ("test", test_df)):
            if df is None or df.empty:
                continue
            texts = df["text"].astype(str).tolist()
            y_true = df["label"].astype(int).to_numpy()
            probs = clf.predict_proba(texts)
            y_pred = np.asarray(probs, dtype=float).argmax(axis=1)
            metrics = evaluate_classifier(clf, texts, y_true)
            metrics["display_name"] = display
            results_by_split[split_name][key] = metrics

            if save_files and split_name == "test":
                save_confusion_matrix(
                    metrics["confusion_matrix"],
                    reports_dir / f"confusion_matrix_{_safe_name(key)}.png",
                    title=f"{display}: тестовая выборка",
                )
                errors = error_analysis(df, y_pred, probabilities=probs)
                errors.to_csv(reports_dir / f"errors_{_safe_name(key)}.csv", index=False, encoding="utf-8")
                outputs["models"][key]["errors_count"] = int(len(errors))

    outputs["results"] = results_by_split
    outputs["split_sizes"] = {
        "train": int(len(train_df)),
        "val": int(len(val_df)) if val_df is not None else 0,
        "test": int(len(test_df)),
    }

    if save_files:
        reports_dir.mkdir(parents=True, exist_ok=True)
        (reports_dir / "evaluation.json").write_text(
            json.dumps(outputs, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    return outputs


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Оценка качества моделей")
    parser.add_argument("--train", default=str(TRAIN_PATH))
    parser.add_argument("--val", default=str(VAL_PATH))
    parser.add_argument("--test", default=str(TEST_PATH))
    parser.add_argument("--reports-dir", default=str(REPORTS_DIR))
    parser.add_argument("--transformer-dir", default=str(TRANSFORMER_MODEL_DIR))
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    parser.add_argument("--no-transformer", action="store_true")
    parser.add_argument("--no-save", action="store_true")
    return parser


def main(argv=None) -> int:
    setup_console()
    args = build_parser().parse_args(argv)
    outputs = run_evaluation(
        train_path=args.train,
        val_path=args.val,
        test_path=args.test,
        reports_dir=args.reports_dir,
        transformer_dir=args.transformer_dir,
        seed=args.seed,
        include_transformer=not args.no_transformer,
        save_files=not args.no_save,
    )
    names = {k: v["display_name"] for k, v in outputs["models"].items()}
    for note in outputs["notes"]:
        print("Примечание:", note)
    print("\nТестовая выборка:")
    table = format_metrics_table(
        {names[k]: v for k, v in outputs["results"]["test"].items()}
    )
    print(table)
    for key, metrics in outputs["results"]["test"].items():
        print(f"\n--- {names[key]} ---")
        print(metrics["classification_report"])
    if not args.no_save:
        print("Отчёт сохранён:", Path(args.reports_dir) / "evaluation.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
