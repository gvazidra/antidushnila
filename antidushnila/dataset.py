"""Подготовка данных: очистка, удаление PII, дубликатов и групповая стратификация."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .config import RANDOM_SEED, SPLIT_FRACTIONS
from .text_utils import normalize_for_match, normalize_space, scrub_pii, word_count

REQUIRED_COLUMNS = ("id", "group_id", "text", "label")
VALID_LABELS = (0, 1, 2)


def load_labeled(path: str | Path) -> pd.DataFrame:
    """Загрузить размеченный CSV с колонками id, group_id, text, label."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Файл с данными не найден: {path}")
    if path.suffix.lower() == ".json":
        payload = json.loads(path.read_text(encoding="utf-8"))
        rows = payload["examples"] if isinstance(payload, dict) else payload
        df = pd.DataFrame(rows)
    else:
        df = pd.read_csv(path, dtype={"id": str, "group_id": str})
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"В датасете отсутствуют колонки: {missing}")
    df = df[list(REQUIRED_COLUMNS)].copy()
    df["text"] = df["text"].fillna("").astype(str)
    df["id"] = df["id"].astype(str)
    df["group_id"] = df["group_id"].fillna(df["id"]).astype(str)
    df["label"] = pd.to_numeric(df["label"], errors="coerce")
    return df


def validate_labeled(df: pd.DataFrame, *, require_balanced: bool = False) -> None:
    """Проверить корректность размеченного датафрейма (бросает ValueError)."""
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Отсутствуют обязательные колонки: {missing}")
    if df.empty:
        raise ValueError("Датасет пуст")
    if df["text"].astype(str).str.strip().eq("").any():
        raise ValueError("В датасете есть примеры с пустым текстом")
    if df["label"].isna().any():
        raise ValueError("В колонке label есть пропуски или нечисловые значения")
    bad_labels = sorted(set(df["label"].astype(int)) - set(VALID_LABELS))
    if bad_labels:
        raise ValueError(f"Недопустимые метки классов: {bad_labels}")
    if df["id"].astype(str).duplicated().any():
        dups = df.loc[df["id"].astype(str).duplicated(), "id"].tolist()
        raise ValueError(f"Повторяющиеся id: {dups[:5]}")
    if df["group_id"].isna().any() or (df["group_id"].astype(str).str.strip() == "").any():
        raise ValueError("У каждого примера должен быть заполнен group_id")
    norms = df["text"].map(normalize_for_match)
    if norms.duplicated().any():
        raise ValueError("В датасете есть точные дубликаты текста (после нормализации)")
    if require_balanced:
        counts = df["label"].astype(int).value_counts().to_dict()
        if set(counts) != set(VALID_LABELS):
            raise ValueError(f"Нужны примеры всех трёх классов, получено: {counts}")


def clean_dataframe(
    df: pd.DataFrame, *, scrub: bool = True
) -> Tuple[pd.DataFrame, Dict[str, int]]:
    """Очистить датасет: пробелы, PII, пустые тексты, точные дубликаты.

    Возвращает очищенный датафрейм и отчёт о количестве изменений.
    """
    report = {
        "rows_before": int(len(df)),
        "removed_empty": 0,
        "removed_duplicates": 0,
        "pii_replaced": 0,
        "removed_invalid_label": 0,
    }
    work = df.copy()
    work["text"] = work["text"].fillna("").astype(str).map(normalize_space)
    if scrub:
        scrubbed = work["text"].map(scrub_pii)
        report["pii_replaced"] = int((scrubbed != work["text"]).sum())
        work["text"] = scrubbed

    labels = pd.to_numeric(work["label"], errors="coerce")
    valid_mask = labels.isin(VALID_LABELS)
    report["removed_invalid_label"] = int((~valid_mask).sum())
    work = work.loc[valid_mask].copy()
    work["label"] = labels.loc[valid_mask].astype(int)

    empty_mask = work["text"].str.strip().eq("")
    report["removed_empty"] = int(empty_mask.sum())
    work = work.loc[~empty_mask].copy()

    work["_norm"] = work["text"].map(normalize_for_match)
    empty_norm = work["_norm"].eq("")
    report["removed_empty"] += int(empty_norm.sum())
    work = work.loc[~empty_norm].copy()

    dup_mask = work["_norm"].duplicated(keep="first")
    report["removed_duplicates"] = int(dup_mask.sum())
    work = work.loc[~dup_mask].copy()
    work = work.drop(columns=["_norm"]).reset_index(drop=True)
    work["id"] = work["id"].astype(str)
    work["group_id"] = work["group_id"].fillna(work["id"]).astype(str)
    report["rows_after"] = int(len(work))
    return work, report


def grouped_stratified_split(
    df: pd.DataFrame,
    fractions: Sequence[float] = SPLIT_FRACTIONS,
    seed: int = RANDOM_SEED,
) -> Dict[str, pd.DataFrame]:
    """Разбить датасет на train/val/test с сохранением групп и баланса классов.

    Все примеры одной группы (близкие варианты одного сообщения) попадают в
    одну выборку. Распределение классов по возможности близко к заданным долям.
    """
    if len(fractions) != 3:
        raise ValueError("Ожидаются три доли: train, val, test")
    total_frac = float(sum(fractions))
    if abs(total_frac - 1.0) > 1e-6:
        raise ValueError("Сумма долей должна быть равна 1.0")
    if df.empty:
        raise ValueError("Нельзя разбить пустой датасет")

    split_names = ("train", "val", "test")
    rng = np.random.default_rng(seed)
    classes = list(VALID_LABELS)
    n_classes = len(classes)

    # Статистика по группам
    group_stats: Dict[str, np.ndarray] = {}
    for gid, part in df.groupby("group_id", sort=False):
        counts = np.array(
            [int((part["label"] == c).sum()) for c in classes], dtype=float
        )
        group_stats[str(gid)] = counts

    total_counts = np.array(
        [int((df["label"] == c).sum()) for c in classes], dtype=float
    )
    fractions_arr = np.array(fractions, dtype=float)
    targets = np.outer(fractions_arr, total_counts)  # (3, n_classes)
    total_targets = fractions_arr * len(df)

    # Перемешиваем группы, крупные обрабатываем первыми
    group_ids = list(group_stats.keys())
    order = rng.permutation(len(group_ids))
    shuffled = [group_ids[i] for i in order]
    shuffled.sort(key=lambda g: -group_stats[g].sum())

    assigned_counts = np.zeros((3, n_classes), dtype=float)
    assigned_totals = np.zeros(3, dtype=float)
    assignments: Dict[str, int] = {}

    for gid in shuffled:
        g = group_stats[gid]
        best_split = 0
        best_cost = float("inf")
        for s in range(3):
            old_counts = assigned_counts[s]
            new_counts = old_counts + g
            old_total = assigned_totals[s]
            new_total = old_total + g.sum()
            # Маржинальное изменение квадратичного отклонения от целевого
            # распределения: пока выборка недобрана, оно отрицательное, поэтому
            # алгоритм сначала наполняет все три выборки, а не только одну.
            cost = float(np.sum((new_counts - targets[s]) ** 2) - np.sum((old_counts - targets[s]) ** 2))
            cost += 0.5 * float((new_total - total_targets[s]) ** 2 - (old_total - total_targets[s]) ** 2)
            # Штраф за переполнение доли
            cost += 2.0 * float(
                np.sum(np.maximum(0.0, new_counts - targets[s]))
                - np.sum(np.maximum(0.0, old_counts - targets[s]))
            )
            if cost < best_cost - 1e-9:
                best_cost = cost
                best_split = s
        assignments[gid] = best_split
        assigned_counts[best_split] += g
        assigned_totals[best_split] += g.sum()

    # Если какая-то выборка осталась пустой или без класса — перекидываем группу
    # из самой большой выборки (валидность важнее идеального баланса).
    def _split_has_all_classes(s: int) -> bool:
        return bool(np.all(assigned_counts[s] > 0))

    if any(not _split_has_all_classes(s) for s in (1, 2)):
        for s in (1, 2):
            if not _split_has_all_classes(s):
                # Ищем группу из train, в которой есть недостающие классы
                missing = [c_i for c_i in range(n_classes) if assigned_counts[s][c_i] == 0]
                for gid in shuffled:
                    if assignments[gid] != 0:
                        continue
                    g = group_stats[gid]
                    if all(g[c_i] > 0 for c_i in missing):
                        assignments[gid] = s
                        assigned_counts[0] -= g
                        assigned_counts[s] += g
                        assigned_totals[0] -= g.sum()
                        assigned_totals[s] += g.sum()
                        break

    result: Dict[str, pd.DataFrame] = {}
    split_col = df["group_id"].astype(str).map(assignments)
    if split_col.isna().any():
        raise ValueError("Не удалось распределить все группы по выборкам")
    for s, name in enumerate(split_names):
        part = df.loc[split_col == s].copy().reset_index(drop=True)
        result[name] = part
    return result


def split_report(splits: Mapping[str, pd.DataFrame]) -> Dict[str, dict]:
    """Краткая статистика по выборкам: размер, доли классов, число групп."""
    report: Dict[str, dict] = {}
    for name, part in splits.items():
        counts = {str(c): int((part["label"] == c).sum()) for c in VALID_LABELS}
        report[name] = {
            "rows": int(len(part)),
            "groups": int(part["group_id"].nunique()),
            "class_counts": counts,
            "share": round(len(part) / max(1, sum(len(p) for p in splits.values())), 4),
        }
    return report


def dataset_stats(df: pd.DataFrame) -> Dict[str, object]:
    """Статистика датасета для отчётов и README."""
    texts = df["text"].astype(str)
    return {
        "rows": int(len(df)),
        "groups": int(df["group_id"].nunique()),
        "class_counts": {str(c): int((df["label"] == c).sum()) for c in VALID_LABELS},
        "avg_words": round(float(np.mean([word_count(t) for t in texts])), 2),
        "min_words": int(min(word_count(t) for t in texts)),
        "max_words": int(max(word_count(t) for t in texts)),
    }


def check_split_integrity(
    raw: pd.DataFrame, splits: Mapping[str, pd.DataFrame]
) -> List[str]:
    """Проверить, что выборки не пересекаются по id и group_id и покрывают датасет."""
    problems: List[str] = []
    names = list(splits.keys())
    seen_ids: Dict[str, str] = {}
    seen_groups: Dict[str, str] = {}
    for name in names:
        part = splits[name]
        for row_id in part["id"].astype(str):
            if row_id in seen_ids:
                problems.append(f"id {row_id} встречается в {seen_ids[row_id]} и {name}")
            seen_ids[row_id] = name
        for gid in part["group_id"].astype(str).unique():
            if gid in seen_groups:
                problems.append(f"group_id {gid} встречается в {seen_groups[gid]} и {name}")
            seen_groups[gid] = name
    missing = set(raw["id"].astype(str)) - set(seen_ids)
    if missing:
        problems.append(f"Часть примеров не попала в выборки: {sorted(missing)[:5]}")
    return problems


def prepare_dataset(
    raw_path: str | Path,
    out_dir: str | Path,
    *,
    seed: int = RANDOM_SEED,
    fractions: Sequence[float] = SPLIT_FRACTIONS,
    scrub: bool = True,
) -> Dict[str, object]:
    """Полный цикл подготовки: загрузка → очистка → разбиение → сохранение CSV."""
    raw = load_labeled(raw_path)
    cleaned, clean_report = clean_dataframe(raw, scrub=scrub)
    validate_labeled(cleaned, require_balanced=False)
    splits = grouped_stratified_split(cleaned, fractions=fractions, seed=seed)
    problems = check_split_integrity(cleaned, splits)
    if problems:
        raise ValueError("Нарушена целостность разбиения: " + "; ".join(problems))

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, part in splits.items():
        part.to_csv(out_dir / f"{name}.csv", index=False, encoding="utf-8")

    summary = {
        "clean": clean_report,
        "dataset": dataset_stats(cleaned),
        "splits": split_report(splits),
        "seed": seed,
        "fractions": list(fractions),
    }
    return summary


__all__ = [
    "REQUIRED_COLUMNS",
    "VALID_LABELS",
    "check_split_integrity",
    "clean_dataframe",
    "dataset_stats",
    "grouped_stratified_split",
    "load_labeled",
    "prepare_dataset",
    "split_report",
    "validate_labeled",
]
