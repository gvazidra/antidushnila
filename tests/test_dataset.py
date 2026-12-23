# -*- coding: utf-8 -*-
"""Тесты подготовки датасета: очистка, PII, групповое разбиение 70/15/15."""

import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

from antidushnila.config import DATA_DIR, RAW_DATASET_PATH, TEST_PATH, TRAIN_PATH, VAL_PATH  # noqa: E402
from antidushnila.dataset import (  # noqa: E402
    check_split_integrity,
    clean_dataframe,
    dataset_stats,
    grouped_stratified_split,
    load_labeled,
    prepare_dataset,
    split_report,
    validate_labeled,
)
from antidushnila.rules import analyze_rules  # noqa: E402


def sample_frame():
    return pd.DataFrame(
        [
            {"id": "a1", "group_id": "ga", "text": "  Привет!   Скинь отчёт.  ", "label": 0},
            {"id": "a2", "group_id": "ga", "text": "привет! скинь отчёт.", "label": 0},
            {"id": "b1", "group_id": "gb", "text": "   ", "label": 1},
            {"id": "c1", "group_id": "gc", "text": "Текст с неверной меткой", "label": 5},
            {"id": "d1", "group_id": "gd", "text": "Пишите на test@example.com или звоните +7 999 123-45-67", "label": 1},
            {"id": "e1", "group_id": "ge", "text": "Обычный текст про учёбу.", "label": 2},
        ]
    )


class CleaningTests(unittest.TestCase):
    def test_clean_dataframe(self):
        cleaned, report = clean_dataframe(sample_frame(), scrub=True)
        self.assertEqual(report["rows_before"], 6)
        self.assertEqual(report["removed_duplicates"], 1)
        self.assertEqual(report["removed_empty"], 1)
        self.assertEqual(report["removed_invalid_label"], 1)
        self.assertEqual(report["pii_replaced"], 1)
        self.assertEqual(report["rows_after"], 3)
        self.assertEqual(list(cleaned["id"]), ["a1", "d1", "e1"])
        row_a = cleaned.loc[cleaned["id"] == "a1"].iloc[0]
        self.assertEqual(row_a["text"], "Привет! Скинь отчёт.")
        self.assertEqual(int(row_a["label"]), 0)
        row_d = cleaned.loc[cleaned["id"] == "d1"].iloc[0]
        self.assertIn("[EMAIL]", row_d["text"])
        self.assertIn("[PHONE]", row_d["text"])
        self.assertNotIn("test@example.com", row_d["text"])
        self.assertEqual(cleaned["label"].dtype.kind, "i")

    def test_clean_without_scrub_keeps_pii(self):
        cleaned, report = clean_dataframe(sample_frame(), scrub=False)
        self.assertEqual(report["pii_replaced"], 0)
        row_d = cleaned.loc[cleaned["id"] == "d1"].iloc[0]
        self.assertIn("test@example.com", row_d["text"])

    def test_clean_restores_missing_group_id(self):
        df = pd.DataFrame([{"id": "x1", "group_id": None, "text": "Привет, мир!", "label": 0}])
        cleaned, _ = clean_dataframe(df, scrub=False)
        self.assertEqual(cleaned.iloc[0]["group_id"], "x1")

    def test_validate_labeled_accepts_clean_frame(self):
        cleaned, _ = clean_dataframe(sample_frame())
        validate_labeled(cleaned)  # не должно бросать исключение

    def test_validate_labeled_rejects_problems(self):
        bad_frames = [
            pd.DataFrame([{"id": "1", "group_id": "g", "text": "", "label": 0}]),
            pd.DataFrame([{"id": "1", "group_id": "g", "text": "Текст", "label": 7}]),
            pd.DataFrame([{"id": "1", "group_id": "g", "text": "Текст", "label": None}]),
            pd.DataFrame(
                [
                    {"id": "1", "group_id": "g", "text": "Текст", "label": 0},
                    {"id": "1", "group_id": "g2", "text": "Другой", "label": 1},
                ]
            ),
            pd.DataFrame(
                [
                    {"id": "1", "group_id": "g", "text": "Один и тот же текст!", "label": 0},
                    {"id": "2", "group_id": "g2", "text": "один и тот же текст", "label": 1},
                ]
            ),
            pd.DataFrame([{"id": "1", "group_id": " ", "text": "Текст", "label": 0}]),
            pd.DataFrame(columns=["id", "group_id", "text", "label"]),
        ]
        for frame in bad_frames:
            with self.assertRaises(ValueError, msg=str(frame.to_dict("records"))):
                validate_labeled(frame)

    def test_validate_balanced_requires_all_classes(self):
        df = pd.DataFrame(
            [
                {"id": "1", "group_id": "g1", "text": "Первый текст", "label": 0},
                {"id": "2", "group_id": "g2", "text": "Второй текст", "label": 0},
            ]
        )
        validate_labeled(df)
        with self.assertRaises(ValueError):
            validate_labeled(df, require_balanced=True)

    def test_load_labeled_missing_columns_and_missing_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            bad_path = Path(tmp) / "bad.csv"
            pd.DataFrame([{"id": "1", "text": "Без группы и метки"}]).to_csv(bad_path, index=False)
            with self.assertRaises(ValueError):
                load_labeled(bad_path)
            with self.assertRaises(FileNotFoundError):
                load_labeled(Path(tmp) / "nope.csv")

    def test_load_labeled_json(self):
        import json

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "data.json"
            path.write_text(
                json.dumps(
                    {"examples": [{"id": "1", "group_id": "g", "text": "Привет", "label": 0}]},
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            df = load_labeled(path)
            self.assertEqual(len(df), 1)
            self.assertEqual(df.iloc[0]["group_id"], "g")


class SplitTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw = load_labeled(RAW_DATASET_PATH)
        cls.cleaned, _ = clean_dataframe(cls.raw, scrub=False)

    def test_grouped_split_integrity_and_reproducibility(self):
        splits = grouped_stratified_split(self.cleaned, fractions=(0.70, 0.15, 0.15), seed=42)
        self.assertEqual(set(splits), {"train", "val", "test"})
        self.assertEqual(check_split_integrity(self.cleaned, splits), [])
        # Все примеры ровно один раз
        total = sum(len(part) for part in splits.values())
        self.assertEqual(total, len(self.cleaned))
        # Группы не пересекаются между выборками
        group_sets = [set(part["group_id"]) for part in splits.values()]
        self.assertFalse(group_sets[0] & group_sets[1])
        self.assertFalse(group_sets[0] & group_sets[2])
        self.assertFalse(group_sets[1] & group_sets[2])
        # В каждой выборке есть все три класса
        for name, part in splits.items():
            self.assertEqual(set(part["label"].astype(int)), {0, 1, 2}, name)
        # Доли близки к 70/15/15
        report = split_report(splits)
        self.assertAlmostEqual(report["train"]["share"], 0.70, delta=0.05)
        self.assertAlmostEqual(report["val"]["share"], 0.15, delta=0.05)
        self.assertAlmostEqual(report["test"]["share"], 0.15, delta=0.05)

        # Повторный запуск с тем же seed даёт то же разбиение
        splits2 = grouped_stratified_split(self.cleaned, fractions=(0.70, 0.15, 0.15), seed=42)
        for name in splits:
            self.assertEqual(list(splits[name]["id"]), list(splits2[name]["id"]))
        # Другой seed (обычно) меняет состав
        splits3 = grouped_stratified_split(self.cleaned, fractions=(0.70, 0.15, 0.15), seed=7)
        self.assertEqual(check_split_integrity(self.cleaned, splits3), [])

    def test_grouped_split_bad_fractions(self):
        with self.assertRaises(ValueError):
            grouped_stratified_split(self.cleaned, fractions=(0.5, 0.5))
        with self.assertRaises(ValueError):
            grouped_stratified_split(self.cleaned, fractions=(0.5, 0.2, 0.1))
        empty = self.cleaned.iloc[0:0]
        with self.assertRaises(ValueError):
            grouped_stratified_split(empty)

    def test_check_split_integrity_reports_leaks(self):
        splits = grouped_stratified_split(self.cleaned, seed=42)
        leaked = {name: part.copy() for name, part in splits.items()}
        moved = leaked["train"].iloc[[0]].copy()
        leaked["test"] = pd.concat([leaked["test"], moved], ignore_index=True)
        problems = check_split_integrity(self.cleaned, leaked)
        self.assertTrue(any("id" in p or "group_id" in p for p in problems))

    def test_prepare_dataset_writes_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            summary = prepare_dataset(RAW_DATASET_PATH, tmp, seed=42)
            self.assertEqual(summary["clean"]["rows_before"], 126)
            self.assertEqual(summary["clean"]["rows_after"], 126)
            self.assertEqual(summary["dataset"]["rows"], 126)
            self.assertEqual(summary["dataset"]["class_counts"], {"0": 42, "1": 42, "2": 42})
            for name in ("train", "val", "test"):
                path = Path(tmp) / f"{name}.csv"
                self.assertTrue(path.exists(), name)
                part = load_labeled(path)
                self.assertGreater(len(part), 0)
            loaded = {name: load_labeled(Path(tmp) / f"{name}.csv") for name in ("train", "val", "test")}
            self.assertEqual(check_split_integrity(self.cleaned, loaded), [])

    def test_dataset_stats(self):
        stats = dataset_stats(self.cleaned)
        self.assertEqual(stats["rows"], 126)
        self.assertEqual(stats["groups"], 40)
        self.assertEqual(stats["class_counts"], {"0": 42, "1": 42, "2": 42})
        self.assertGreater(stats["avg_words"], 5)
        self.assertLessEqual(stats["min_words"], stats["avg_words"])
        self.assertGreaterEqual(stats["max_words"], stats["avg_words"])


class RepositoryDataTests(unittest.TestCase):
    def test_examples_dataset_is_valid_and_balanced(self):
        self.assertTrue(RAW_DATASET_PATH.exists(), RAW_DATASET_PATH)
        df = load_labeled(RAW_DATASET_PATH)
        validate_labeled(df, require_balanced=True)
        self.assertEqual(len(df), 126)
        self.assertEqual(sorted(df["label"].astype(int).value_counts().tolist()), [42, 42, 42])
        # Сценарии состоят из трёх вариантов одного сообщения (0/1/2)
        sizes = df.groupby("group_id").size()
        self.assertTrue((sizes == 3).sum() >= 36)
        scenario_groups = 0
        for gid, part in df.groupby("group_id"):
            # Краевые случаи (edge_*) могут состоять из трёх однотипных вариантов,
            # а сценарные группы — это всегда три уровня одного сообщения.
            if len(part) == 3 and not str(gid).startswith("edge_"):
                scenario_groups += 1
                self.assertEqual(set(part["label"].astype(int)), {0, 1, 2}, gid)
        self.assertGreaterEqual(scenario_groups, 36)

    def test_examples_labels_match_rule_engine(self):
        df = load_labeled(RAW_DATASET_PATH)
        mismatches = []
        for row in df.itertuples(index=False):
            level = analyze_rules(row.text).level
            if level != int(row.label):
                mismatches.append((row.id, int(row.label), level))
        self.assertEqual(mismatches, [])

    def test_saved_splits_exist_and_are_consistent(self):
        for path in (TRAIN_PATH, VAL_PATH, TEST_PATH):
            self.assertTrue(path.exists(), f"Запустите python -m scripts.prepare_data (нет {path})")
        splits = {name: load_labeled(path) for name, path in (("train", TRAIN_PATH), ("val", VAL_PATH), ("test", TEST_PATH))}
        self.assertEqual(sum(len(p) for p in splits.values()), 126)
        groups = [set(p["group_id"]) for p in splits.values()]
        self.assertFalse(groups[0] & groups[1])
        self.assertFalse(groups[0] & groups[2])
        self.assertFalse(groups[1] & groups[2])
        for name, part in splits.items():
            self.assertEqual(set(part["label"].astype(int)), {0, 1, 2}, name)

    def test_test_cases_file_exists_and_valid_json(self):
        import json

        payload = json.loads(TEST_PATH.parent.joinpath("test_cases.json").read_text(encoding="utf-8"))
        self.assertEqual(payload["version"], 1)
        self.assertGreaterEqual(len(payload["analysis_cases"]), 15)
        self.assertGreaterEqual(len(payload["simplification_cases"]), 12)
        self.assertGreaterEqual(len(payload["unchanged_cases"]), 3)
        self.assertTrue(TEST_PATH.with_name("test_cases.json").exists())
        self.assertTrue(Path(TEST_PATH.with_name("test_cases.json")).exists())


if __name__ == "__main__":
    unittest.main()
