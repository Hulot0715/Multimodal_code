"""阶段十词级三模态汇聚的单元测试。"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np


SRC_DIR = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC_DIR))

import step10_align_modalities as align  # noqa: E402


class FrameIntervalTests(unittest.TestCase):
    def test_midpoint_intervals(self) -> None:
        result = align.frame_intervals_from_timestamps(np.asarray([0.0, 0.1, 0.2]))
        np.testing.assert_allclose(
            result,
            np.asarray([[0.0, 0.05], [0.05, 0.15], [0.15, 0.25]]),
        )

    def test_non_increasing_timestamps_are_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "严格递增"):
            align.frame_intervals_from_timestamps(np.asarray([0.1, 0.1]))


class PoolingTests(unittest.TestCase):
    def test_overlap_weighted_mean(self) -> None:
        features = np.asarray([[0.0], [10.0]], dtype=np.float32)
        frames = np.asarray([[0.0, 0.1], [0.1, 0.2]], dtype=np.float64)
        targets = np.asarray([[0.05, 0.15]], dtype=np.float64)
        pooled, mask, counts, overlap = align.overlap_weighted_pool(
            features, frames, targets
        )
        np.testing.assert_allclose(pooled, [[5.0]])
        np.testing.assert_array_equal(mask, [True])
        np.testing.assert_array_equal(counts, [2])
        np.testing.assert_allclose(overlap, [0.1])

    def test_invalid_frames_produce_zero_and_false_mask(self) -> None:
        features = np.asarray([[3.0], [7.0]], dtype=np.float32)
        frames = np.asarray([[0.0, 0.1], [0.1, 0.2]], dtype=np.float64)
        targets = np.asarray([[0.02, 0.18]], dtype=np.float64)
        pooled, mask, counts, overlap = align.overlap_weighted_pool(
            features, frames, targets, np.asarray([False, False])
        )
        np.testing.assert_array_equal(pooled, [[0.0]])
        np.testing.assert_array_equal(mask, [False])
        np.testing.assert_array_equal(counts, [0])
        np.testing.assert_array_equal(overlap, [0.0])


class SampleAlignmentTests(unittest.TestCase):
    def setUp(self) -> None:
        self.row = {
            "sample_id": "video$_$1",
            "video_id": "video",
            "clip_id": "1",
            "raw_text": "hello world",
            "label": "1.0",
            "annotation": "Positive",
        }
        self.text = {
            "raw_text": "hello world",
            "spoken_text": "hello world",
            "removed_annotations": [],
            "words": ["hello", "world"],
            "word_spans": np.asarray([[0, 5], [6, 11]], dtype=np.int32),
            "word_features": np.ones((2, 768), dtype=np.float32),
        }
        self.audio = {
            "features": np.vstack(
                [np.full((1, 74), 2.0), np.full((1, 74), 4.0)]
            ).astype(np.float32),
            "intervals": np.asarray([[0.0, 0.1], [0.1, 0.2]], dtype=np.float64),
        }
        self.vision = {
            "raw_text": "hello world",
            "features": np.vstack(
                [np.full((1, 49), 10.0), np.full((1, 49), 20.0)]
            ).astype(np.float32),
            "timestamps": np.asarray([0.05, 0.15], dtype=np.float64),
            "valid_mask": np.asarray([True, True]),
            "confidence": np.asarray([0.9, 0.8], dtype=np.float32),
            "stream_timing": {"audio_offset_seconds": 0.2},
        }
        self.alignment = {
            "raw_text": "hello world",
            "spoken_text": "hello world",
            "words": ["hello", "world"],
            "word_intervals": np.asarray([[0.0, 0.1], [0.1, 0.2]], dtype=np.float64),
            "word_confidence": np.asarray([0.9, 0.8], dtype=np.float32),
            "word_to_alignment_unit": np.asarray([0, 1], dtype=np.int32),
            "review_recommended": False,
            "review_reasons": [],
        }

    def test_audio_offset_is_applied_only_to_visual_timeline(self) -> None:
        # 将视觉帧移到容器时间轴 0.2~0.4 秒，使其与加偏移后的词窗重合。
        self.vision["timestamps"] = np.asarray([0.25, 0.35], dtype=np.float64)
        sample = align.build_aligned_sample(
            self.row, self.text, self.audio, self.vision, self.alignment
        )
        np.testing.assert_allclose(
            sample["word_intervals_audio"], [[0.0, 0.1], [0.1, 0.2]]
        )
        np.testing.assert_allclose(
            sample["word_intervals_video"], [[0.2, 0.3], [0.3, 0.4]]
        )
        np.testing.assert_array_equal(sample["audio_mask"], [True, True])
        np.testing.assert_array_equal(sample["vision_mask"], [True, True])
        self.assertEqual(sample["text"].shape, (2, 768))
        self.assertEqual(sample["audio"].shape, (2, 74))
        self.assertEqual(sample["vision"].shape, (2, 49))

    def test_text_mismatch_is_rejected(self) -> None:
        self.alignment["words"] = ["wrong", "words"]
        with self.assertRaisesRegex(ValueError, "词序列不一致"):
            align.build_aligned_sample(
                self.row, self.text, self.audio, self.vision, self.alignment
            )

    def test_nonfinite_features_are_rejected(self) -> None:
        self.audio["features"][0, 0] = np.nan
        with self.assertRaisesRegex(ValueError, "非数值或非有限值"):
            align.build_aligned_sample(
                self.row, self.text, self.audio, self.vision, self.alignment
            )


if __name__ == "__main__":
    unittest.main()
