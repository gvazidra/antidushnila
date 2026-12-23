"""Дообучение cointegrated/rubert-tiny2 для классификации перегруженности.

Требует torch и transformers (в базовую установку не входят):
    pip install torch transformers

Запуск:
    python -m scripts.train_transformer
    python -m scripts.train_transformer --epochs 5 --batch-size 16 --lr 3e-5
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from antidushnila.config import (  # noqa: E402
    RANDOM_SEED,
    REPORTS_DIR,
    TEST_PATH,
    TRAIN_PATH,
    TRANSFORMER_MODEL_DIR,
    VAL_PATH,
)
from antidushnila.dataset import load_labeled, validate_labeled  # noqa: E402
from antidushnila.metrics import evaluate_predictions, format_metrics_table  # noqa: E402
from scripts._common import setup_console  # noqa: E402

DEFAULT_BASE_MODEL = "cointegrated/rubert-tiny2"
ID2LABEL = {0: "low", 1: "medium", 2: "high"}
LABEL2ID = {v: k for k, v in ID2LABEL.items()}


def _require_dependencies():
    try:
        import torch  # noqa: F401
        import transformers  # noqa: F401
    except Exception as exc:  # pragma: no cover - зависит от окружения
        raise ImportError(
            "Для обучения rubert-tiny2 установите torch и transformers: "
            "pip install torch transformers"
        ) from exc


def _set_seed(seed: int) -> None:
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def encode_texts(tokenizer, texts, labels=None, max_length: int = 128):
    """Токенизировать тексты в тензоры input_ids / attention_mask (/ labels)."""
    import torch

    enc = tokenizer(
        list(texts),
        padding="max_length",
        truncation=True,
        max_length=max_length,
        return_tensors="pt",
    )
    input_ids = enc["input_ids"].long()
    attention_mask = enc["attention_mask"].long()
    if labels is None:
        return input_ids, attention_mask
    return input_ids, attention_mask, torch.tensor(list(labels), dtype=torch.long)


def _collect_logits(model, loader, device) -> np.ndarray:
    import torch

    model.eval()
    chunks = []
    with torch.no_grad():
        for batch in loader:
            input_ids, attention_mask = batch[0].to(device), batch[1].to(device)
            logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
            chunks.append(logits.detach().cpu().numpy())
    return np.vstack(chunks) if chunks else np.zeros((0, 3))


def train_transformer(
    *,
    train_path=TRAIN_PATH,
    val_path=VAL_PATH,
    test_path=TEST_PATH,
    output_dir=TRANSFORMER_MODEL_DIR,
    base_model: str = DEFAULT_BASE_MODEL,
    epochs: int = 5,
    batch_size: int = 16,
    lr: float = 3e-5,
    weight_decay: float = 0.01,
    max_length: int = 128,
    warmup_ratio: float = 0.1,
    seed: int = RANDOM_SEED,
    device: str | None = None,
    report_path=None,
) -> dict:
    """Дообучить модель классификации и сохранить лучшую по macro-F1 на val."""
    _require_dependencies()
    import torch
    from torch.utils.data import DataLoader, TensorDataset
    from transformers import (
        AutoModelForSequenceClassification,
        AutoTokenizer,
        get_linear_schedule_with_warmup,
    )

    _set_seed(seed)
    output_dir = Path(output_dir)
    train_df = load_labeled(train_path)
    validate_labeled(train_df, require_balanced=True)
    val_df = load_labeled(val_path)
    validate_labeled(val_df, require_balanced=True)
    test_df = load_labeled(test_path) if Path(test_path).exists() else None
    if test_df is not None:
        validate_labeled(test_df)

    if device in (None, "auto"):
        device = "cuda" if torch.cuda.is_available() else "cpu"
    device_obj = torch.device(device)

    tokenizer = AutoTokenizer.from_pretrained(base_model)
    model = AutoModelForSequenceClassification.from_pretrained(
        base_model,
        num_labels=3,
        id2label=ID2LABEL,
        label2id=LABEL2ID,
    )
    model.to(device_obj)

    def make_tensors(df):
        return encode_texts(
            tokenizer,
            df["text"].astype(str).tolist(),
            df["label"].astype(int).tolist(),
            max_length=max_length,
        )

    train_ids, train_mask, train_y = make_tensors(train_df)
    val_ids, val_mask, val_y = make_tensors(val_df)
    y_val = val_df["label"].astype(int).to_numpy()

    generator = torch.Generator()
    generator.manual_seed(seed)
    train_loader = DataLoader(
        TensorDataset(train_ids, train_mask, train_y),
        batch_size=batch_size,
        shuffle=True,
        generator=generator,
    )
    val_loader = DataLoader(TensorDataset(val_ids, val_mask, val_y), batch_size=batch_size)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    total_steps = max(1, len(train_loader) * epochs)
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(total_steps * warmup_ratio),
        num_training_steps=total_steps,
    )

    history = []
    best_f1 = -1.0
    best_epoch = 0
    best_state = None
    started = time.time()

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for input_ids, attention_mask, labels in train_loader:
            input_ids = input_ids.to(device_obj)
            attention_mask = attention_mask.to(device_obj)
            labels = labels.to(device_obj)
            optimizer.zero_grad()
            outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
            loss = outputs.loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            total_loss += float(loss.item()) * len(labels)

        train_loss = total_loss / max(1, len(train_df))
        val_logits = _collect_logits(model, val_loader, device_obj)
        val_pred = val_logits.argmax(axis=1)
        val_metrics = evaluate_predictions(y_val, val_pred)
        history.append(
            {
                "epoch": epoch,
                "train_loss": round(train_loss, 4),
                "val_accuracy": val_metrics["accuracy"],
                "val_macro_f1": val_metrics["macro_f1"],
            }
        )
        print(
            f"Эпоха {epoch}/{epochs}: loss={train_loss:.4f}, "
            f"val accuracy={val_metrics['accuracy']:.4f}, val macro-F1={val_metrics['macro_f1']:.4f}"
        )
        if val_metrics["macro_f1"] > best_f1 + 1e-9:
            best_f1 = val_metrics["macro_f1"]
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)

    # Финальная оценка
    val_logits = _collect_logits(model, val_loader, device_obj)
    final_metrics = {
        "val": evaluate_predictions(y_val, val_logits.argmax(axis=1)),
    }
    if test_df is not None:
        test_ids, test_mask = encode_texts(
            tokenizer, test_df["text"].astype(str).tolist(), max_length=max_length
        )
        test_loader = DataLoader(TensorDataset(test_ids, test_mask), batch_size=batch_size)
        test_logits = _collect_logits(model, test_loader, device_obj)
        test_metrics = evaluate_predictions(
            test_df["label"].astype(int).to_numpy(), test_logits.argmax(axis=1)
        )
        final_metrics["test"] = test_metrics
        print("\nТестовая выборка (лучшая эпоха):")
        print(format_metrics_table({"rubert-tiny2": test_metrics}))

    # Сохранение модели и метаданных
    output_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    (output_dir / "label_map.json").write_text(
        json.dumps(
            {"output_columns": [0, 1, 2], "class_names": ["low", "medium", "high"]},
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    summary = {
        "base_model": base_model,
        "output_dir": str(output_dir),
        "args": {
            "epochs": epochs,
            "batch_size": batch_size,
            "lr": lr,
            "weight_decay": weight_decay,
            "max_length": max_length,
            "warmup_ratio": warmup_ratio,
            "seed": seed,
            "device": str(device_obj),
        },
        "best_epoch": best_epoch,
        "best_val_macro_f1": round(best_f1, 4),
        "history": history,
        "metrics": final_metrics,
        "elapsed_seconds": round(time.time() - started, 2),
        "split_sizes": {
            "train": int(len(train_df)),
            "val": int(len(val_df)),
            "test": int(len(test_df)) if test_df is not None else 0,
        },
    }
    (output_dir / "training_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    if report_path is not None:
        report_path = Path(report_path)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Дообучение rubert-tiny2")
    parser.add_argument("--train", default=str(TRAIN_PATH))
    parser.add_argument("--val", default=str(VAL_PATH))
    parser.add_argument("--test", default=str(TEST_PATH))
    parser.add_argument("--output", default=str(TRANSFORMER_MODEL_DIR))
    parser.add_argument("--base-model", default=DEFAULT_BASE_MODEL)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--warmup-ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    parser.add_argument("--device", default=None, help="cpu / cuda / auto")
    parser.add_argument("--report", default=str(REPORTS_DIR / "transformer_metrics.json"))
    return parser


def main(argv=None) -> int:
    setup_console()
    args = build_parser().parse_args(argv)
    try:
        summary = train_transformer(
            train_path=args.train,
            val_path=args.val,
            test_path=args.test,
            output_dir=args.output,
            base_model=args.base_model,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            weight_decay=args.weight_decay,
            max_length=args.max_length,
            warmup_ratio=args.warmup_ratio,
            seed=args.seed,
            device=args.device,
            report_path=args.report,
        )
    except ImportError as exc:
        print("Ошибка:", exc, file=sys.stderr)
        return 2
    print("Лучшая эпоха:", summary["best_epoch"], "val macro-F1:", summary["best_val_macro_f1"])
    print("Модель сохранена в", summary["output_dir"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
