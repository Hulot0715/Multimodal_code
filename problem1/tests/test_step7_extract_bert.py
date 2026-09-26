"""阶段七文本分词映射和特征聚合测试。"""

from __future__ import annotations

import csv
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from openpyxl import Workbook


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
sys.path.insert(0, str(SRC_DIR))

import step7_extract_bert as text_features  # noqa: E402


class TextScreeningTests(unittest.TestCase):
    def test_speaker_annotation_is_removed_before_feature_extraction(self) -> None:
        raw = '” [President Ronald Reagan:] "Look at the record'
        spoken, annotations = text_features.prepare_spoken_text(raw)
        self.assertEqual(spoken, "Look at the record")
        self.assertEqual(annotations, ["[President Ronald Reagan:]"])

    def test_caret_marker_is_removed_without_changing_apostrophe(self) -> None:
        spoken, annotations = text_features.prepare_spoken_text("^it's amazing")
        self.assertEqual(spoken, "it's amazing")
        self.assertEqual(annotations, [])

    def test_normal_punctuation_is_preserved(self) -> None:
        raw = "They've found solutions, haven't they?"
        spoken, annotations = text_features.prepare_spoken_text(raw)
        self.assertEqual(spoken, raw)
        self.assertEqual(annotations, [])


class WordSpanTests(unittest.TestCase):
    def test_words_and_contractions(self) -> None:
        text = "They've found two solutions, haven't they?"
        words, spans = text_features.extract_word_spans(text)
        self.assertEqual(words, ["They've", "found", "two", "solutions", "haven't", "they"])
        self.assertEqual([text[start:end] for start, end in spans], words)


class TokenMappingTests(unittest.TestCase):
    def test_special_and_punctuation_tokens(self) -> None:
        text = "playing, well"
        _, word_spans = text_features.extract_word_spans(text)
        offsets = [(0, 0), (0, 4), (4, 7), (7, 8), (9, 13), (0, 0)]
        special = [1, 0, 0, 0, 0, 1]
        mapping = text_features.map_tokens_to_words(offsets, special, word_spans)
        self.assertEqual(mapping, [-1, 0, 0, -1, 1, -1])

    def test_word_feature_mean(self) -> None:
        token_features = np.asarray(
            [[0.0, 0.0], [1.0, 3.0], [3.0, 5.0], [9.0, 9.0]],
            dtype=np.float32,
        )
        aggregated, unmapped = text_features.aggregate_word_features(
            token_features, [-1, 0, 0, 1], 2
        )
        np.testing.assert_allclose(aggregated, [[2.0, 4.0], [9.0, 9.0]])
        self.assertEqual(unmapped, [])

    def test_unmapped_word_is_reported(self) -> None:
        aggregated, unmapped = text_features.aggregate_word_features(
            np.ones((2, 3), dtype=np.float32), [-1, 0], 2
        )
        self.assertEqual(unmapped, [1])
        np.testing.assert_allclose(aggregated[1], np.zeros(3))


class ManifestTests(unittest.TestCase):
    @staticmethod
    def write_problem_inputs(directory: Path) -> tuple[Path, Path]:
        manifest = directory / "quality.csv"
        with manifest.open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=["video_id", "clip_id", "source_final_decision"],
            )
            writer.writeheader()
            writer.writerow(
                {"video_id": "a", "clip_id": "1", "source_final_decision": "keep"}
            )
            writer.writerow(
                {"video_id": "b", "clip_id": "2", "source_final_decision": "exclude"}
            )
        excel = directory / "label.xlsx"
        workbook = Workbook()
        sheet = workbook.active
        sheet.title = "label"
        sheet.append(["video_id", "clip_id", "text", "label", "annotation"])
        sheet.append(["a", "1", "normal text", "0", "Neutral"])
        sheet.append(["b", "2", "[Speaker:] excluded source", "0", "Neutral"])
        workbook.save(excel)
        workbook.close()
        return manifest, excel

    def test_all_samples_are_read_from_excel_by_index(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            manifest, excel = self.write_problem_inputs(Path(temp_dir))
            rows = text_features.read_text_samples(
                manifest, excel, "label", process_all_samples=True
            )
            self.assertEqual([row["sample_id"] for row in rows], ["a$_$1", "b$_$2"])
            self.assertEqual(rows[1]["raw_text"], "[Speaker:] excluded source")
            self.assertEqual(rows[1]["spoken_text"], "excluded source")
            self.assertEqual(rows[1]["source_final_decision"], "exclude")

    def test_kept_only_mode_remains_available(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            manifest, excel = self.write_problem_inputs(Path(temp_dir))
            rows = text_features.read_text_samples(
                manifest, excel, "label", process_all_samples=False
            )
            self.assertEqual([row["sample_id"] for row in rows], ["a$_$1"])

    def test_only_final_kept_samples_are_read(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "manifest.csv"
            with path.open("w", encoding="utf-8-sig", newline="") as handle:
                writer = csv.DictWriter(
                    handle,
                    fieldnames=["sample_id", "raw_text", "final_decision"],
                )
                writer.writeheader()
                writer.writerow(
                    {"sample_id": "a$_$1", "raw_text": "kept text", "final_decision": "keep"}
                )
                writer.writerow(
                    {"sample_id": "b$_$2", "raw_text": "bad text", "final_decision": "exclude"}
                )
            rows = text_features.read_kept_samples(path)
            self.assertEqual(
                rows,
                [
                    {
                        "sample_id": "a$_$1",
                        "raw_text": "kept text",
                        "spoken_text": "kept text",
                        "removed_annotations": [],
                    }
                ],
            )

    def test_manifest_keeps_raw_text_and_adds_spoken_text(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "manifest.csv"
            with path.open("w", encoding="utf-8-sig", newline="") as handle:
                writer = csv.DictWriter(
                    handle,
                    fieldnames=["sample_id", "raw_text", "final_decision"],
                )
                writer.writeheader()
                writer.writerow(
                    {
                        "sample_id": "a$_$2",
                        "raw_text": "[Speaker:] hello",
                        "final_decision": "keep",
                    }
                )
            rows = text_features.read_kept_samples(path)
            self.assertEqual(rows[0]["raw_text"], "[Speaker:] hello")
            self.assertEqual(rows[0]["spoken_text"], "hello")
            self.assertEqual(rows[0]["removed_annotations"], ["[Speaker:]"])

    def test_duplicate_sample_id_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "manifest.csv"
            with path.open("w", encoding="utf-8-sig", newline="") as handle:
                writer = csv.DictWriter(
                    handle,
                    fieldnames=["sample_id", "raw_text", "final_decision"],
                )
                writer.writeheader()
                writer.writerow({"sample_id": "x", "raw_text": "one", "final_decision": "keep"})
                writer.writerow({"sample_id": "x", "raw_text": "two", "final_decision": "keep"})
            with self.assertRaisesRegex(ValueError, "重复 sample_id"):
                text_features.read_kept_samples(path)


if __name__ == "__main__":
    unittest.main()
