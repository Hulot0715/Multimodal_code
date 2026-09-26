"""阶段九CTC强制对齐核心逻辑测试。"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
sys.path.insert(0, str(SRC_DIR))

import step9_ctc_forced_alignment as alignment  # noqa: E402


class TextInputTests(unittest.TestCase):
    def test_spoken_text_is_used_while_raw_text_is_verified(self) -> None:
        sample = {
            "raw_text": '[President Ronald Reagan:] "Look at the record',
            "text": "Look at the record",
            "spoken_text": "Look at the record",
        }
        raw, spoken = alignment.resolve_alignment_text(
            sample, '[President Ronald Reagan:] "Look at the record'
        )
        self.assertEqual(raw, '[President Ronald Reagan:] "Look at the record')
        self.assertEqual(spoken, "Look at the record")

    def test_raw_text_mismatch_is_rejected(self) -> None:
        sample = {"raw_text": "one", "spoken_text": "one", "text": "one"}
        with self.assertRaisesRegex(ValueError, "原始文本"):
            alignment.resolve_alignment_text(sample, "two")

    def test_legacy_text_payload_remains_supported(self) -> None:
        raw, spoken = alignment.resolve_alignment_text(
            {"text": "legacy text"}, "legacy text"
        )
        self.assertEqual(raw, "legacy text")
        self.assertEqual(spoken, "legacy text")


class NumberNormalizationTests(unittest.TestCase):
    def test_year_has_multiple_pronunciations(self) -> None:
        values = alignment.number_pronunciations("1989")
        self.assertIn("NINETEEN EIGHTY NINE", values)
        self.assertIn("ONE THOUSAND NINE HUNDRED EIGHTY NINE", values)

    def test_ordinal_word(self) -> None:
        self.assertEqual(alignment.word_pronunciations("10th"), ("TENTH",))

    def test_comma_separated_number_is_one_alignment_unit(self) -> None:
        text = "more than 1,500 people"
        words = ["more", "than", "1", "500", "people"]
        spans = np.asarray([[0, 4], [5, 9], [10, 11], [12, 15], [16, 22]])
        units = alignment.build_alignment_units(text, words, spans)
        self.assertEqual(units[2].original_indices, (2, 3))
        self.assertEqual(units[2].source_text, "1,500")
        self.assertIn("ONE THOUSAND FIVE HUNDRED", units[2].pronunciations)


class TranscriptTests(unittest.TestCase):
    def test_variant_keeps_unit_mapping(self) -> None:
        units = [
            alignment.AlignmentUnit((0,), "I've", ("I'VE",)),
            alignment.AlignmentUnit((1,), "won", ("WON",)),
        ]
        variants = alignment.transcript_variants(units, 4)
        text, symbols, mapping, choices = variants[0]
        self.assertEqual(text, "I'VE WON")
        self.assertEqual(symbols, ["I", "'", "V", "E", "|", "W", "O", "N"])
        self.assertEqual(mapping.tolist(), [0, 0, 0, 0, -1, 1, 1, 1])
        self.assertEqual(choices, ("I'VE", "WON"))


class CtcViterbiTests(unittest.TestCase):
    def test_repeated_character_requires_blank(self) -> None:
        probabilities = np.asarray(
            [
                [0.98, 0.01, 0.01],
                [0.01, 0.98, 0.01],
                [0.98, 0.01, 0.01],
                [0.01, 0.98, 0.01],
                [0.98, 0.01, 0.01],
            ],
            dtype=np.float64,
        )
        result = alignment.ctc_viterbi_align(np.log(probabilities), np.asarray([1, 1]), 0)
        self.assertEqual(result["token_start_frames"].tolist(), [1, 3])
        self.assertEqual(result["token_end_frames"].tolist(), [2, 4])
        self.assertTrue(np.all(result["token_confidence"] > 0.9))

    def test_word_aggregation_duplicates_numeric_fragment_interval(self) -> None:
        units = [alignment.AlignmentUnit((0, 1), "1,500", ("FIFTEEN HUNDRED",))]
        result = {
            "token_start_frames": np.arange(14),
            "token_end_frames": np.arange(1, 15),
            "token_confidence": np.full(14, 0.8),
            "token_to_unit": np.asarray([0] * 7 + [-1] + [0] * 6),
            "chosen_pronunciations": ("FIFTEEN HUNDRED",),
        }
        output = alignment.aggregate_word_alignment(result, units, 2, 0.02)
        np.testing.assert_allclose(output["word_intervals"][0], output["word_intervals"][1])
        np.testing.assert_allclose(output["word_confidence"], [0.8, 0.8])
        self.assertEqual(output["word_to_alignment_unit"].tolist(), [0, 0])


class ReviewTests(unittest.TestCase):
    def test_low_confidence_only_recommends_review(self) -> None:
        config = alignment.AlignmentConfig(
            Path("source.csv"), Path("audio.csv"), Path("label.xlsx"), "label",
            Path("text.pkl"), Path("audio.pkl"), "model", "cpu", 16000, 32,
            0.25, 0.50, 0.10, 0.25,
            Path("out.pkl"), Path("inventory.csv"), Path("summary.json"), Path("run.log"),
        )
        metrics = alignment.review_metrics(np.asarray([0.8, 0.2, 0.05]), config)
        self.assertTrue(metrics["review_recommended"])
        self.assertIn("very_low_word_confidence", metrics["review_reasons"])
        self.assertEqual(metrics["low_confidence_word_count"], 2)


if __name__ == "__main__":
    unittest.main()
