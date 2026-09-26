"""阶段五核心逻辑测试；测试过程不会下载或加载 Whisper 模型。"""

from __future__ import annotations

import sys
import tempfile
import unittest
import wave
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
sys.path.insert(0, str(SRC_DIR))

import step5_asr_text_check as asr_check  # noqa: E402


def make_config() -> asr_check.AsrConfig:
    base = Path("unused")
    return asr_check.AsrConfig(
        input_inventory_csv=base,
        output_inventory_csv=base,
        summary_output_json=base,
        log_file=base,
        model_name="openai/whisper-base.en",
        expected_sample_rate=16000,
        max_new_tokens=128,
        consistent_max_wer=0.40,
        consistent_max_cer=0.30,
        high_risk_min_wer=0.90,
        high_risk_min_cer=0.70,
        high_risk_max_word_recall=0.20,
        min_reference_words_for_high_risk=4,
    )


class TextNormalizationTests(unittest.TestCase):
    def test_normalize_case_punctuation_and_whitespace(self) -> None:
        self.assertEqual(
            asr_check.normalize_text("  We're, REALLY ready!  "),
            "were really ready",
        )


class MetricAndClassificationTests(unittest.TestCase):
    def test_exact_match_is_consistent(self) -> None:
        metrics = asr_check.calculate_metrics("this is a test", "this is a test")
        self.assertEqual(metrics.wer, 0.0)
        self.assertEqual(metrics.cer, 0.0)
        self.assertEqual(metrics.word_recall, 1.0)
        self.assertEqual(
            asr_check.classify_text_match(metrics, make_config()),
            ("consistent", "keep_candidate"),
        )

    def test_unrelated_long_text_is_high_risk(self) -> None:
        metrics = asr_check.calculate_metrics(
            "the original sentence has several important words",
            "completely different audio content appears here",
        )
        self.assertEqual(
            asr_check.classify_text_match(metrics, make_config()),
            ("high_risk", "manual_review"),
        )

    def test_short_uncertain_text_is_not_automatically_high_risk(self) -> None:
        metrics = asr_check.calculate_metrics("thank you", "goodbye now")
        self.assertEqual(
            asr_check.classify_text_match(metrics, make_config()),
            ("manual_review", "manual_review"),
        )


class WavReaderTests(unittest.TestCase):
    def test_read_pcm16_mono_wav(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            wav_path = Path(temp_dir) / "sample.wav"
            samples = np.array([0, 1000, -1000, 32767], dtype="<i2")
            with wave.open(str(wav_path), "wb") as wav_file:
                wav_file.setnchannels(1)
                wav_file.setsampwidth(2)
                wav_file.setframerate(16000)
                wav_file.writeframes(samples.tobytes())
            result = asr_check.read_pcm16_mono_wav(wav_path, 16000)
            self.assertEqual(result.dtype, np.float32)
            self.assertEqual(len(result), 4)

    def test_reject_wrong_sample_rate(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            wav_path = Path(temp_dir) / "sample.wav"
            with wave.open(str(wav_path), "wb") as wav_file:
                wav_file.setnchannels(1)
                wav_file.setsampwidth(2)
                wav_file.setframerate(8000)
                wav_file.writeframes(np.zeros(10, dtype="<i2").tobytes())
            with self.assertRaisesRegex(ValueError, "采样率不符"):
                asr_check.read_pcm16_mono_wav(wav_path, 16000)


class SummaryTests(unittest.TestCase):
    def test_known_silence_does_not_make_run_incomplete(self) -> None:
        results = [
            {
                "sample_id": "a$_$1",
                "text_check_status": "consistent",
                "recommended_action": "keep_candidate",
            },
            {
                "sample_id": "b$_$1",
                "text_check_status": "skipped_no_speech",
                "recommended_action": "exclude_no_speech",
            },
        ]
        summary, exit_code = asr_check.build_summary(
            make_config(),
            results,
            "start",
            "finish",
        )
        self.assertTrue(summary["audit_complete"])
        self.assertEqual(exit_code, 0)


if __name__ == "__main__":
    unittest.main()
