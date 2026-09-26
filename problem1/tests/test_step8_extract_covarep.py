"""阶段八COVAREP封装逻辑测试。"""

from __future__ import annotations

import csv
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from scipy.io import savemat


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
sys.path.insert(0, str(SRC_DIR))

import step8_extract_covarep as covarep  # noqa: E402


class MatFileTests(unittest.TestCase):
    def test_read_74_dimensional_features(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "sample.mat"
            names = np.asarray([f"f{i}" for i in range(74)], dtype=object)
            savemat(path, {"features": np.ones((5, 74)), "names": names})
            features, loaded_names = covarep.read_covarep_mat(path, 74)
            self.assertEqual(features.shape, (5, 74))
            self.assertEqual(loaded_names, [f"f{i}" for i in range(74)])

    def test_wrong_dimension_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "sample.mat"
            savemat(
                path,
                {
                    "features": np.ones((5, 35)),
                    "names": np.asarray([f"f{i}" for i in range(35)], dtype=object),
                },
            )
            with self.assertRaisesRegex(ValueError, "实际为"):
                covarep.read_covarep_mat(path, 74)

    def test_nonfinite_value_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "sample.mat"
            features = np.ones((2, 74))
            features[0, 0] = np.inf
            savemat(
                path,
                {"features": features, "names": np.asarray([f"f{i}" for i in range(74)], dtype=object)},
            )
            with self.assertRaisesRegex(ValueError, "NaN 或 Inf"):
                covarep.read_covarep_mat(path, 74)


class TimeTests(unittest.TestCase):
    def test_ten_millisecond_frame_times(self) -> None:
        timestamps, intervals = covarep.frame_times(3, 0.01, 0.03)
        np.testing.assert_allclose(timestamps, [0.005, 0.015, 0.025])
        np.testing.assert_allclose(intervals, [[0.0, 0.01], [0.01, 0.02], [0.02, 0.03]])


class MatlabCommandTests(unittest.TestCase):
    def test_windows_command_waits_for_matlab(self) -> None:
        command = covarep.build_matlab_command("matlab", "disp(version)", "win32")
        self.assertEqual(command, ["matlab", "-wait", "-batch", "disp(version)"])

    def test_non_windows_command_does_not_use_wait(self) -> None:
        command = covarep.build_matlab_command("matlab", "disp(version)", "linux")
        self.assertEqual(command, ["matlab", "-batch", "disp(version)"])

    def test_matlab_wrapper_appends_covarep_path(self) -> None:
        wrapper = (SRC_DIR / "step8_run_covarep.m").read_text(encoding="utf-8")
        self.assertIn("addpath(genpath(covarep_root), '-end')", wrapper)
        self.assertIn("which('audioread')", wrapper)


class SelectionTests(unittest.TestCase):
    def test_only_kept_audio_is_selected(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            wav = root / "a.wav"
            wav.write_bytes(b"test")
            quality = root / "source.csv"
            audio = root / "audio.csv"
            with quality.open("w", encoding="utf-8-sig", newline="") as handle:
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
            with audio.open("w", encoding="utf-8-sig", newline="") as handle:
                fields = ["sample_id", "audio_path", "status", "sample_rate", "channels", "duration_seconds"]
                writer = csv.DictWriter(handle, fieldnames=fields)
                writer.writeheader()
                writer.writerow({"sample_id": "a$_$1", "audio_path": str(wav), "status": "success", "sample_rate": 16000, "channels": 1, "duration_seconds": 1.0})
                writer.writerow({"sample_id": "b$_$2", "audio_path": str(wav), "status": "success", "sample_rate": 16000, "channels": 1, "duration_seconds": 1.0})
            config = covarep.CovarepConfig(
                quality, audio, root, "matlab", 0.01, 74, 60,
                root / "work", root / "out.pkl", root / "inventory.csv",
                root / "summary.json", root / "run.log",
            )
            selected = covarep.select_audio_samples(config)
            self.assertEqual([row["sample_id"] for row in selected], ["a$_$1"])


if __name__ == "__main__":
    unittest.main()
