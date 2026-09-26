"""Tests for the step-9 alignment review report."""

from __future__ import annotations

import csv
import sys
import tempfile
import unittest
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
LEGACY_DIR = PROJECT_ROOT / "scripts" / "legacy"
sys.path.insert(0, str(SRC_DIR))
sys.path.insert(0, str(LEGACY_DIR))

import step9_review_alignment as review  # noqa: E402


class TextNormalizationTests(unittest.TestCase):
    def test_speaker_annotation_is_removed(self) -> None:
        source = '” [President Ronald Reagan:] "Look at the record'
        self.assertEqual(review.strip_speaker_annotations(source), "Look at the record")

    def test_caret_marker_is_removed(self) -> None:
        self.assertEqual(
            review.strip_speaker_annotations("^it's amazing"), "it's amazing"
        )


class SampleIdTests(unittest.TestCase):
    def test_sample_id_with_underscores(self) -> None:
        self.assertEqual(
            review.split_sample_id("-lzEya4AM_4$_$6"), ("-lzEya4AM_4", "6")
        )

    def test_invalid_sample_id(self) -> None:
        with self.assertRaises(ValueError):
            review.split_sample_id("invalid")


class ReportTests(unittest.TestCase):
    def make_config(self, root: Path) -> review.ReviewConfig:
        video_root = root / "videos"
        video_root.mkdir()
        return review.ReviewConfig(
            alignment_pkl=root / "alignment.pkl",
            alignment_inventory_csv=root / "inventory.csv",
            video_root=video_root,
            output_html=root / "review.html",
            output_csv=root / "review.csv",
            review_only=True,
            low_confidence_threshold=0.25,
            medium_confidence_threshold=0.50,
            playback_padding_seconds=0.50,
        )

    def test_review_only_selection_and_flagged_words(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            config = self.make_config(root)
            inventory = [
                {
                    "sample_id": "video$_$1",
                    "word_count": "2",
                    "mean_word_confidence": "0.55",
                    "min_word_confidence": "0.10",
                    "low_confidence_word_count": "1",
                    "low_confidence_word_ratio": "0.5",
                    "review_recommended": "True",
                    "review_reasons": "very_low_word_confidence",
                },
                {
                    "sample_id": "video$_$2",
                    "word_count": "1",
                    "mean_word_confidence": "0.9",
                    "min_word_confidence": "0.9",
                    "low_confidence_word_count": "0",
                    "low_confidence_word_ratio": "0",
                    "review_recommended": "False",
                    "review_reasons": "",
                },
            ]
            samples = {
                "video$_$1": {
                    "text": "hello world",
                    "words": ["hello", "world"],
                    "word_intervals": [[0.1, 0.3], [0.4, 0.7]],
                    "word_confidence": [0.1, 0.99],
                    "ctc_transcript": "HELLO WORLD",
                },
                "video$_$2": {
                    "text": "fine",
                    "words": ["fine"],
                    "word_intervals": [[0.1, 0.3]],
                    "word_confidence": [0.9],
                    "ctc_transcript": "FINE",
                },
            }
            records = review.make_review_records(
                inventory, samples, config, include_all=False
            )
            self.assertEqual(len(records), 1)
            self.assertEqual(records[0]["sample_id"], "video$_$1")
            self.assertEqual(records[0]["flagged_words"][0]["word"], "hello")

    def test_html_and_csv_outputs(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            config = self.make_config(root)
            record = {
                "sample_id": "video$_$1",
                "video_path": config.video_root / "video" / "1.mp4",
                "video_exists": False,
                "original_text": "hello",
                "suggested_spoken_text": "hello",
                "speaker_annotation_detected": False,
                "ctc_transcript": "HELLO",
                "word_items": [
                    {
                        "word": "hello",
                        "start": 0.1,
                        "end": 0.4,
                        "confidence": 0.1,
                        "css_class": "confidence-low",
                    }
                ],
                "flagged_words": [
                    {
                        "word": "hello",
                        "start_seconds": 0.1,
                        "end_seconds": 0.4,
                        "confidence": 0.1,
                    }
                ],
                "word_count": 1,
                "mean_word_confidence": 0.1,
                "min_word_confidence": 0.1,
                "low_confidence_word_count": 1,
                "low_confidence_word_ratio": 1.0,
                "review_reasons": "very_low_word_confidence",
            }
            page = review.build_html([record], config)
            self.assertIn("playInterval", page)
            self.assertIn("confidence-low", page)
            self.assertIn("video$_$1", page)

            review.write_review_csv([record], config.output_csv)
            with config.output_csv.open(
                "r", encoding="utf-8-sig", newline=""
            ) as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(rows[0]["human_decision"], "")
            self.assertEqual(rows[0]["sample_id"], "video$_$1")


if __name__ == "__main__":
    unittest.main()
