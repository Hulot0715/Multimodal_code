"""阶段六核心决策逻辑测试。"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
LEGACY_DIR = PROJECT_ROOT / "scripts" / "legacy"
sys.path.insert(0, str(SRC_DIR))
sys.path.insert(0, str(LEGACY_DIR))

import step6_finalize_quality as quality  # noqa: E402


class HumanDecisionTests(unittest.TestCase):
    def test_exclude_terms(self) -> None:
        self.assertEqual(quality.normalize_human_decision("异常", "完全不匹配"), "exclude")

    def test_keep_terms(self) -> None:
        self.assertEqual(quality.normalize_human_decision("完整出现有冗余", ""), "keep")
        self.assertEqual(quality.normalize_human_decision("是能对应的", "ASR错误判断"), "keep")

    def test_unknown_term(self) -> None:
        self.assertEqual(quality.normalize_human_decision("需要再看", ""), "unresolved")


class AutomaticDecisionTests(unittest.TestCase):
    def test_near_silent_is_excluded(self) -> None:
        audio = {"status": "success", "signal_activity_status": "near_silent"}
        asr = {"text_check_status": "skipped_no_speech"}
        self.assertEqual(quality.automatic_decision(audio, asr), ("exclude", "no_speech"))

    def test_high_risk_is_excluded(self) -> None:
        audio = {"status": "success", "signal_activity_status": "active_candidate"}
        asr = {"text_check_status": "high_risk"}
        self.assertEqual(quality.automatic_decision(audio, asr), ("exclude", "asr_high_risk"))

    def test_manual_review_is_kept_by_baseline_rule(self) -> None:
        audio = {"status": "success", "signal_activity_status": "active_candidate"}
        asr = {"text_check_status": "manual_review"}
        self.assertEqual(quality.automatic_decision(audio, asr), ("keep", ""))


class HumanCorrectionTests(unittest.TestCase):
    def test_human_keep_overrides_auto_exclude(self) -> None:
        review = quality.HumanReview("keep", "是能对应的", "ASR错误判断", "", "人工复核")
        self.assertEqual(
            quality.corrected_decision("exclude", "asr_high_risk", review),
            ("keep", "", "audio_human_review"),
        )

    def test_human_exclude_overrides_auto_keep(self) -> None:
        review = quality.HumanReview("exclude", "异常", "完全不匹配", "", "人工复核")
        self.assertEqual(
            quality.corrected_decision("keep", "", review),
            ("exclude", "audio_text_mismatch", "audio_human_review"),
        )


class FinalMergeTests(unittest.TestCase):
    def test_low_visual_quality_keep_does_not_override_audio_exclusion(self) -> None:
        review = quality.VisionReview(
            "keep",
            "vision_low_confidence",
            "limited_usable",
            "occlusion",
            "内容对应但视觉短暂",
        )
        self.assertEqual(
            quality.merge_final_decision(
                "exclude", "audio_text_mismatch", "audio_human_review", review
            ),
            (
                "exclude",
                "audio_text_mismatch",
                "audio_human_review|vision_human_review",
            ),
        )

    def test_vision_review_exclusion_can_exclude_audio_keep(self) -> None:
        review = quality.VisionReview(
            "exclude",
            "vision_low_confidence",
            "unusable",
            "visual_content_mismatch",
            "画面与样本不对应",
        )
        self.assertEqual(
            quality.merge_final_decision(
                "keep", "", "audio_automatic_rule", review
            ),
            (
                "exclude",
                "visual_content_mismatch",
                "audio_automatic_rule|vision_human_review",
            ),
        )

    def test_low_ratio_flag_alone_does_not_exclude(self) -> None:
        self.assertEqual(
            quality.merge_final_decision(
                "keep", "", "audio_automatic_rule", None
            ),
            ("keep", "", "audio_automatic_rule"),
        )


class MetricTests(unittest.TestCase):
    def test_expected_confusion_matrix(self) -> None:
        rows = []
        rows.extend(
            {"audio_auto_decision": "exclude", "audio_review_decision": "exclude"}
            for _ in range(17)
        )
        rows.append(
            {"audio_auto_decision": "exclude", "audio_review_decision": "keep"}
        )
        rows.append(
            {"audio_auto_decision": "keep", "audio_review_decision": "exclude"}
        )
        rows.extend(
            {"audio_auto_decision": "keep", "audio_review_decision": "keep"}
            for _ in range(11)
        )
        metrics = quality.binary_metrics(rows)
        self.assertEqual(metrics["reviewed_count"], 30)
        self.assertEqual(metrics["true_positive"], 17)
        self.assertEqual(metrics["false_positive"], 1)
        self.assertEqual(metrics["false_negative"], 1)
        self.assertEqual(metrics["true_negative"], 11)
        self.assertAlmostEqual(metrics["accuracy"], 28 / 30)
        self.assertAlmostEqual(metrics["f1"], 17 / 18)


class VisionFlagTests(unittest.TestCase):
    def test_low_ratio_is_only_a_flag(self) -> None:
        row = {"status": "success", "valid_ratio": "0.25"}
        self.assertEqual(quality.vision_quality_flag(row, 0.8), "low_valid_ratio")


if __name__ == "__main__":
    unittest.main()
