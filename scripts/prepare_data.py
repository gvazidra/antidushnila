"""Подготовка датасета: очистка, удаление PII и дубликатов, разбиение 70/15/15.

Запуск:
    python -m scripts.prepare_data
    python -m scripts.prepare_data --input data/examples.csv --output-dir data --seed 42
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from antidushnila.config import DATA_DIR, RANDOM_SEED, RAW_DATASET_PATH  # noqa: E402
from antidushnila.dataset import prepare_dataset  # noqa: E402
from scripts._common import setup_console  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Подготовка и разбиение датасета")
    parser.add_argument("--input", default=str(RAW_DATASET_PATH), help="Исходный CSV с разметкой")
    parser.add_argument("--output-dir", default=str(DATA_DIR), help="Каталог для train/val/test.csv")
    parser.add_argument("--seed", type=int, default=RANDOM_SEED, help="Seed разбиения")
    parser.add_argument(
        "--fractions",
        type=float,
        nargs=3,
        default=[0.70, 0.15, 0.15],
        metavar=("TRAIN", "VAL", "TEST"),
        help="Доли выборок (по умолчанию 0.70 0.15 0.15)",
    )
    parser.add_argument("--no-scrub", action="store_true", help="Не заменять PII на маркеры")
    return parser


def main(argv=None) -> int:
    setup_console()
    args = build_parser().parse_args(argv)
    fractions = args.fractions
    if abs(sum(fractions) - 1.0) > 1e-6:
        print("Ошибка: сумма долей должна быть равна 1.0", file=sys.stderr)
        return 2
    summary = prepare_dataset(
        args.input,
        args.output_dir,
        seed=args.seed,
        fractions=fractions,
        scrub=not args.no_scrub,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print("\nГотово: train.csv, val.csv, test.csv сохранены в", args.output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
