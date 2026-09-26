"""step3_extract_openface.py 的核心数据处理测试。"""

from __future__ import annotations

import csv
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np


SRC_DIR = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC_DIR))

import step3_extract_openface as step3  # noqa: E402


class ParseOpenFaceCsvTests(unittest.TestCase):
    def write_csv(
        self,
        path: Path,
        rows: list[dict[str, float]],
        feature_order: list[str] | None = None,
    ) -> None:
        feature_order = feature_order or list(step3.VISION_FEATURE_NAMES)
        header = list(step3.OPENFACE_METADATA_COLUMNS) + feature_order
        with path.open("w", encoding="utf-8", newline="") as handle:
            # extrasaction="ignore" 允许测试故意从表头删除某个特征列。
            writer = csv.DictWriter(handle, fieldnames=header, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)

    def make_row(
        self,
        frame: int,
        timestamp: float,
        confidence: float = 0.98,
        success: int = 1,
    ) -> dict[str, float]:
        row: dict[str, float] = {
            "frame": frame,
            "face_id": 0,
            "timestamp": timestamp,
            "confidence": confidence,
            "success": success,
        }
        for index, name in enumerate(step3.VISION_FEATURE_NAMES):
            row[name] = float(index + frame * 100)
        return row

    def test_selects_49_columns_by_name_in_fixed_order(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "sample.csv"
            reversed_order = list(reversed(step3.VISION_FEATURE_NAMES))
            self.write_csv(path, [self.make_row(1, 0.0)], reversed_order)

            parsed = step3.parse_openface_csv(path, confidence_threshold=0.8)

            self.assertEqual(parsed["features"].shape, (1, 49))
            expected = np.asarray(
                [100.0 + index for index in range(49)], dtype=np.float32
            )
            np.testing.assert_array_equal(parsed["features"][0], expected)

    def test_invalid_frame_is_preserved_and_masked(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "sample.csv"
            rows = [
                self.make_row(1, 0.000, confidence=0.98, success=1),
                self.make_row(2, 0.033, confidence=0.70, success=1),
                self.make_row(3, 0.067, confidence=0.99, success=0),
            ]
            self.write_csv(path, rows)

            parsed = step3.parse_openface_csv(path, confidence_threshold=0.8)

            self.assertEqual(parsed["features"].shape[0], 3)
            np.testing.assert_array_equal(
                parsed["valid_mask"], np.asarray([True, False, False])
            )
            np.testing.assert_allclose(
                parsed["openface_timestamps"], [0.000, 0.033, 0.067]
            )

    def test_non_increasing_timestamp_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "sample.csv"
            self.write_csv(
                path,
                [self.make_row(1, 0.0), self.make_row(2, 0.0)],
            )
            with self.assertRaisesRegex(step3.Step3Error, "时间戳不是严格递增"):
                step3.parse_openface_csv(path, confidence_threshold=0.8)

    def test_missing_feature_column_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "sample.csv"
            feature_names = list(step3.VISION_FEATURE_NAMES[:-1])
            self.write_csv(path, [self.make_row(1, 0.0)], feature_names)
            with self.assertRaisesRegex(step3.Step3Error, "缺少字段"):
                step3.parse_openface_csv(path, confidence_threshold=0.8)


class TimingTests(unittest.TestCase):
    def test_audio_and_video_offsets_share_container_timeline(self) -> None:
        payload = {
            "format": {"start_time": "0.000000"},
            "streams": [
                {"codec_type": "video", "start_time": "0.000000"},
                {"codec_type": "audio", "start_time": "0.154000"},
            ],
        }
        timing = step3.derive_stream_timing(payload)
        self.assertAlmostEqual(timing["video_offset_seconds"], 0.0)
        self.assertAlmostEqual(timing["audio_offset_seconds"], 0.154)
        self.assertFalse(timing["video_start_time_assumed"])
        self.assertFalse(timing["audio_start_time_assumed"])

    def test_missing_stream_start_time_is_explicitly_marked(self) -> None:
        payload = {
            "format": {},
            "streams": [
                {"codec_type": "video"},
                {"codec_type": "audio"},
            ],
        }
        timing = step3.derive_stream_timing(payload)
        self.assertEqual(timing["timeline_origin_source"], "assumed_zero")
        self.assertTrue(timing["video_start_time_assumed"])
        self.assertTrue(timing["audio_start_time_assumed"])

    def test_output_stem_is_windows_safe(self) -> None:
        stem = step3.safe_output_stem(7, "a:b/c", "1?2")
        self.assertEqual(stem, "007_a_b_c__1_2")


if __name__ == "__main__":
    unittest.main()
