"""阶段四音频预处理程序的基础单元测试。"""

from __future__ import annotations

import sys
import tempfile
import unittest
import wave
from pathlib import Path

import numpy as np


SRC_DIR = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC_DIR))

import step4_prepare_audio as audio  # noqa: E402


def write_pcm16_wave(path: Path, samples: np.ndarray, sample_rate: int = 16000) -> None:
    with wave.open(str(path), "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(sample_rate)
        wav_file.writeframes(samples.astype("<i2").tobytes())


class AudioSignalAnalysisTests(unittest.TestCase):
    def test_safe_audio_name(self) -> None:
        self.assertEqual(audio.safe_audio_name("abc$_$12"), "abc__12.wav")

    def test_silent_wave_has_zero_activity(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "silence.wav"
            write_pcm16_wave(path, np.zeros(16000, dtype=np.int16))
            result = audio.analyse_pcm16_wave(path, frame_ms=30, silence_dbfs_threshold=-45.0)
            self.assertEqual(result["active_frame_count"], 0)
            self.assertEqual(result["active_frame_ratio"], 0.0)
            self.assertIsNone(result["rms_dbfs"])

    def test_tone_wave_has_high_activity(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "tone.wav"
            t = np.arange(16000, dtype=np.float64) / 16000.0
            samples = np.round(10000.0 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.int16)
            write_pcm16_wave(path, samples)
            result = audio.analyse_pcm16_wave(path, frame_ms=30, silence_dbfs_threshold=-45.0)
            self.assertGreater(result["active_frame_ratio"], 0.95)
            self.assertGreater(result["rms"], 1000.0)
            self.assertIsNotNone(result["rms_dbfs"])


if __name__ == "__main__":
    unittest.main()
