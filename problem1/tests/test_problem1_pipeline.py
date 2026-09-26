"""问题一统一测试入口。

当前首先覆盖最终PKL接口。后续特征提取、质量控制、对齐和端到端测试继续
添加到本文件中的独立测试类，不再创建多个测试入口。
"""

from __future__ import annotations

import csv
import pickle
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import yaml


SRC_DIR = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC_DIR))

from problem1.config import (  # noqa: E402
    ConfigurationError,
    load_pipeline_config,
    validate_external_tools,
    validate_project_inputs,
)
from problem1.manifest import (  # noqa: E402
    QUALITY_MANIFEST_FIELDS,
    SOURCE_MANIFEST_FIELDS,
    ManifestDataError,
    assemble_quality_manifest,
    assemble_source_manifest,
    write_quality_manifest,
    write_source_manifest,
)
from problem1.package import (  # noqa: E402
    PackagingError,
    assemble_final_package,
    overlapping_frame_ranges,
)
from problem1.review import (  # noqa: E402
    PendingReviewError,
    ReviewDataError,
    automatic_alignment_decision,
    automatic_source_decision,
    merge_alignment_review,
    merge_source_review,
    read_review_csv,
    source_agreement_statistics,
    write_alignment_review_template,
    write_source_review_template,
)
from problem1.runner import (  # noqa: E402
    STAGES,
    STAGE_NAMES,
    StageExecutionError,
    build_stage_command,
    ensure_output_directories,
    resolve_stage_names,
    runtime_config_payloads,
    run_pipeline,
)
from problem1.schema import load_feature_package, validate_feature_package  # noqa: E402
from problem1_pipeline import _write_split_review_table  # noqa: E402


PROJECT_DIR = Path(__file__).resolve().parents[1]
PUBLIC_CONFIG = PROJECT_DIR / "configs" / "problem1.yaml"
LOCAL_CONFIG = PROJECT_DIR / "configs" / "problem1.local.example.yaml"


def build_valid_package() -> dict:
    """构造一条正常样本和一条源材料异常样本。"""
    lengths = np.asarray([2, 3], dtype=np.int32)
    valid_text = np.ones((2, 768), dtype=np.float32)
    valid_audio = np.ones((2, 74), dtype=np.float32)
    valid_vision = np.ones((2, 49), dtype=np.float32)
    invalid_text = np.ones((3, 768), dtype=np.float32)
    invalid_audio = np.zeros((3, 74), dtype=np.float32)
    invalid_vision = np.zeros((3, 49), dtype=np.float32)
    return {
        "metadata": {
            "format_version": "2.0",
            "sample_count": 2,
            "valid_sample_count": 1,
            "invalid_source_sample_count": 1,
            "alignment_unusable_sample_count": 0,
            "alignment_level": "word",
            "padding_rule": "none_variable_length",
            "missing_feature_rule": "zero_vector_with_explicit_mask",
            "invalid_interval_value": -1.0,
            "feature_dims": {"text": 768, "audio": 74, "vision": 49},
            "label_mapping": {"Negative": 0, "Neutral": 1, "Positive": 2},
            "extractors": {
                "text": "BERT",
                "audio": "COVAREP",
                "vision": "OpenFace",
                "alignment": "Wav2Vec2 CTC",
            },
            "feature_names": {"audio": [f"a{i}" for i in range(74)], "vision": [f"v{i}" for i in range(49)]},
        },
        "all": {
            "id": ["videoA$_$1", "videoB$_$2"],
            "raw_text": ["good result", "wrong source material"],
            "spoken_text": ["good result", "wrong source material"],
            "text": [valid_text, invalid_text],
            "audio": [valid_audio, invalid_audio],
            "vision": [valid_vision, invalid_vision],
            "annotations": ["Positive", "Negative"],
            "classification_labels": np.asarray([2, 0], dtype=np.int64),
            "regression_labels": np.asarray([1.0, -1.0], dtype=np.float32),
            "lengths": lengths,
            "text_mask": [np.ones(2, bool), np.ones(3, bool)],
            "audio_mask": [np.ones(2, bool), np.zeros(3, bool)],
            "vision_mask": [np.ones(2, bool), np.zeros(3, bool)],
            "alignment_mask": [np.ones(2, bool), np.zeros(3, bool)],
            "text_valid_lengths": np.asarray([2, 3], dtype=np.int32),
            "audio_valid_lengths": np.asarray([2, 0], dtype=np.int32),
            "vision_valid_lengths": np.asarray([2, 0], dtype=np.int32),
            "words": [["good", "result"], ["wrong", "source", "material"]],
            "word_intervals_audio": [
                np.asarray([[0.1, 0.3], [0.4, 0.7]], dtype=np.float64),
                np.full((3, 2), -1.0, dtype=np.float64),
            ],
            "word_intervals_video": [
                np.asarray([[0.1, 0.3], [0.4, 0.7]], dtype=np.float64),
                np.full((3, 2), -1.0, dtype=np.float64),
            ],
            "audio_frame_ranges": [
                np.asarray([[10, 30], [40, 70]], dtype=np.int32),
                np.full((3, 2), -1, dtype=np.int32),
            ],
            "vision_frame_ranges": [
                np.asarray([[3, 9], [12, 21]], dtype=np.int32),
                np.full((3, 2), -1, dtype=np.int32),
            ],
            "alignment_confidence": [
                np.asarray([0.9, 0.8], dtype=np.float32),
                np.zeros(3, dtype=np.float32),
            ],
            "video_id": ["videoA", "videoB"],
            "clip_id": ["1", "2"],
            "video_path": ["data/videoA/1.mp4", "data/videoB/2.mp4"],
            "audio_path": ["cache/audio/videoA__1.wav", "cache/audio/videoB__2.wav"],
            "duration_seconds": np.asarray([1.0, 2.0], dtype=np.float64),
            "source_quality_status": ["valid", "invalid_source"],
            "source_quality_reason": ["", "audio_text_mismatch"],
            "source_auto_decision": ["keep", "exclude"],
            "source_auto_reason": ["", "audio_text_mismatch"],
            "source_review_required": np.asarray([False, True], dtype=bool),
            "source_review_status": ["not_required", "completed"],
            "source_review_decision": ["not_reviewed", "exclude"],
            "source_final_decision": ["keep", "exclude"],
            "source_decision_source": ["automatic_rule", "human_confirmation"],
            "alignment_status": ["aligned", "not_applicable"],
            "alignment_auto_status": ["aligned", "not_applicable"],
            "alignment_review_required": np.asarray([False, False], dtype=bool),
            "alignment_review_status": ["not_required", "not_required"],
            "alignment_review_decision": ["not_reviewed", "not_reviewed"],
            "alignment_final_status": ["aligned", "not_applicable"],
            "alignment_decision_source": ["automatic_rule", "not_applicable"],
            "model_usable": np.asarray([True, False], dtype=bool),
        },
    }


def build_packaging_inputs() -> dict:
    """构造与阶段7、8、10及质量总账接口一致的两条样本。"""
    valid_text = np.ones((2, 768), dtype=np.float32)
    invalid_text = np.full((3, 768), 2.0, dtype=np.float32)
    quality_rows = [
        {
            "video_id": "videoA", "clip_id": "1",
            "source_auto_decision": "keep", "source_auto_reason": "",
            "source_review_required": "False", "source_review_status": "not_required",
            "source_review_decision": "not_reviewed", "source_final_decision": "keep",
            "source_final_reason": "", "source_decision_source": "automatic_rule",
            "alignment_auto_status": "aligned", "alignment_review_required": "False",
            "alignment_review_status": "not_required",
            "alignment_review_decision": "not_reviewed",
            "alignment_final_status": "aligned",
            "alignment_decision_source": "automatic_rule", "model_usable": "True",
        },
        {
            "video_id": "videoB", "clip_id": "2",
            "source_auto_decision": "exclude",
            "source_auto_reason": "audio_text_mismatch",
            "source_review_required": "True", "source_review_status": "completed",
            "source_review_decision": "exclude", "source_final_decision": "exclude",
            "source_final_reason": "audio_text_mismatch",
            "source_decision_source": "human_confirmation",
            "alignment_auto_status": "not_applicable",
            "alignment_review_required": "False",
            "alignment_review_status": "not_required",
            "alignment_review_decision": "not_reviewed",
            "alignment_final_status": "not_applicable",
            "alignment_decision_source": "not_applicable", "model_usable": "False",
        },
    ]
    labels = [
        {
            "sample_id": "videoA$_$1", "video_id": "videoA", "clip_id": "1",
            "text": "good result", "label": "1.0", "annotation": "Positive",
        },
        {
            "sample_id": "videoB$_$2", "video_id": "videoB", "clip_id": "2",
            "text": "wrong source material", "label": "-1.0", "annotation": "Negative",
        },
    ]
    text_payload = {
        "metadata": {"model_name": "bert"},
        "samples": {
            "videoA$_$1": {
                "raw_text": "good result", "spoken_text": "good result",
                "words": ["good", "result"], "word_features": valid_text,
            },
            "videoB$_$2": {
                "raw_text": "wrong source material",
                "spoken_text": "wrong source material",
                "words": ["wrong", "source", "material"],
                "word_features": invalid_text,
            },
        },
    }
    word_audio = np.asarray([[0.1, 0.3], [0.4, 0.7]], dtype=np.float64)
    aligned_payload = {
        "metadata": {
            "audio_feature_names": [f"a{i}" for i in range(74)],
            "vision_feature_names": [f"v{i}" for i in range(49)],
        },
        "samples": {
            "videoA$_$1": {
                "raw_text": "good result", "spoken_text": "good result",
                "words": ["good", "result"], "text": valid_text.copy(),
                "audio": np.ones((2, 74), dtype=np.float32),
                "vision": np.ones((2, 49), dtype=np.float32),
                "audio_mask": np.ones(2, dtype=bool),
                "vision_mask": np.ones(2, dtype=bool),
                "word_intervals_audio": word_audio,
                "word_intervals_video": word_audio.copy(),
                "alignment_confidence": np.asarray([0.9, 0.8], dtype=np.float32),
            }
        },
    }
    frame_intervals = np.asarray(
        [[0.0, 0.2], [0.2, 0.4], [0.4, 0.6], [0.6, 0.8]],
        dtype=np.float64,
    )
    audio_payload = {
        "metadata": {"feature_names": [f"a{i}" for i in range(74)]},
        "samples": {"videoA$_$1": {"intervals": frame_intervals}},
    }
    vision_payload = {
        "feature_names": [f"v{i}" for i in range(49)],
        "samples": {
            "videoA$_$1": {
                "timestamps": np.asarray([0.1, 0.3, 0.5, 0.7], dtype=np.float64),
                "valid_mask": np.ones(4, dtype=bool),
                "frame_indices": np.asarray([1, 2, 3, 4], dtype=np.int32),
            }
        },
    }
    audit = {
        "videoA$_$1": {"video_path": "data/videoA/1.mp4", "duration_seconds": "1.0"},
        "videoB$_$2": {"video_path": "data/videoB/2.mp4", "duration_seconds": "2.0"},
    }
    audio_inventory = {
        "videoA$_$1": {"audio_path": "outputs/audio/videoA__1.wav"},
        "videoB$_$2": {"audio_path": "outputs/audio/videoB__2.wav"},
    }
    return {
        "label_rows": labels,
        "quality_rows": quality_rows,
        "audit_rows": audit,
        "audio_inventory_rows": audio_inventory,
        "text_payload": text_payload,
        "aligned_payload": aligned_payload,
        "audio_frame_payload": audio_payload,
        "vision_frame_payload": vision_payload,
        "expected_sample_count": 2,
        "text_model_name": "google-bert/bert-base-uncased",
        "alignment_model_name": "facebook/wav2vec2-base-960h",
        "openface_version": "2.2.0",
    }


class PackagingTests(unittest.TestCase):
    def test_final_packager_keeps_all_samples_and_masks_invalid_source(self) -> None:
        payload, inventory = assemble_final_package(**build_packaging_inputs())
        report = validate_feature_package(payload, expected_sample_count=2)
        self.assertTrue(report.ok, report.errors)
        self.assertEqual(payload["all"]["id"], ["videoA$_$1", "videoB$_$2"])
        self.assertEqual(len(inventory), 2)
        self.assertTrue(payload["all"]["text_mask"][1].all())
        self.assertFalse(payload["all"]["audio_mask"][1].any())
        self.assertFalse(payload["all"]["vision_mask"][1].any())
        self.assertTrue(np.all(payload["all"]["audio"][1] == 0.0))
        self.assertTrue(np.all(payload["all"]["vision"][1] == 0.0))

    def test_final_packager_restores_original_frame_ranges(self) -> None:
        payload, _ = assemble_final_package(**build_packaging_inputs())
        group = payload["all"]
        np.testing.assert_array_equal(
            group["audio_frame_ranges"][0], np.asarray([[0, 2], [2, 4]], np.int32)
        )
        np.testing.assert_array_equal(
            group["vision_frame_ranges"][0], np.asarray([[1, 3], [3, 5]], np.int32)
        )

    def test_final_packager_requires_text_for_all_samples(self) -> None:
        inputs = build_packaging_inputs()
        del inputs["text_payload"]["samples"]["videoB$_$2"]
        with self.assertRaisesRegex(PackagingError, "文本特征索引不一致"):
            assemble_final_package(**inputs)

    def test_final_packager_uses_new_step7_text_after_bert_rerun(self) -> None:
        inputs = build_packaging_inputs()
        inputs["aligned_payload"]["samples"]["videoA$_$1"]["text"][0, 0] = 9.0
        payload, _ = assemble_final_package(**inputs)
        self.assertEqual(float(payload["all"]["text"][0][0, 0]), 1.0)

    def test_final_packager_rejects_stale_step10_word_index(self) -> None:
        inputs = build_packaging_inputs()
        inputs["aligned_payload"]["samples"]["videoA$_$1"]["words"] = ["result", "good"]
        with self.assertRaisesRegex(PackagingError, "文本索引不一致"):
            assemble_final_package(**inputs)

    def test_frame_ranges_respect_valid_mask(self) -> None:
        frame_intervals = np.asarray([[0.0, 0.5], [0.5, 1.0]], dtype=np.float64)
        word_intervals = np.asarray([[0.0, 1.0]], dtype=np.float64)
        ranges, covered = overlapping_frame_ranges(
            frame_intervals,
            word_intervals,
            valid_mask=np.asarray([False, True]),
            frame_indices=np.asarray([10, 11]),
        )
        np.testing.assert_array_equal(ranges, np.asarray([[11, 12]], np.int32))
        np.testing.assert_array_equal(covered, np.asarray([True]))


class SchemaTests(unittest.TestCase):
    def test_valid_official_style_package(self) -> None:
        report = validate_feature_package(build_valid_package(), expected_sample_count=2)
        self.assertTrue(report.ok, report.errors)
        self.assertEqual(report.statistics["sample_count"], 2)
        self.assertEqual(report.statistics["valid_sample_count"], 1)
        self.assertEqual(report.statistics["invalid_source_sample_count"], 1)

    def test_fields_share_the_same_index(self) -> None:
        package = build_valid_package()
        group = package["all"]
        self.assertEqual(group["id"][0], "videoA$_$1")
        self.assertEqual(group["text"][0].shape, (2, 768))
        self.assertEqual(group["audio"][0].shape, (2, 74))
        self.assertEqual(group["vision"][0].shape, (2, 49))
        self.assertEqual(float(group["regression_labels"][0]), 1.0)

    def test_wrong_sample_count_is_rejected(self) -> None:
        report = validate_feature_package(build_valid_package(), expected_sample_count=100)
        self.assertFalse(report.ok)
        self.assertTrue(any("样本数应为100" in error for error in report.errors))

    def test_duplicate_id_is_rejected(self) -> None:
        package = build_valid_package()
        package["all"]["id"][1] = package["all"]["id"][0]
        report = validate_feature_package(package, expected_sample_count=2)
        self.assertFalse(report.ok)
        self.assertTrue(any("重复样本" in error for error in report.errors))

    def test_wrong_feature_dimension_is_rejected(self) -> None:
        package = build_valid_package()
        package["all"]["vision"][0] = np.ones((2, 35), dtype=np.float32)
        report = validate_feature_package(package, expected_sample_count=2)
        self.assertFalse(report.ok)
        self.assertTrue(any("vision必须为shape=(2,49)" in error for error in report.errors))

    def test_masked_feature_must_be_zero(self) -> None:
        package = build_valid_package()
        package["all"]["vision_mask"][0][1] = False
        report = validate_feature_package(package, expected_sample_count=2)
        self.assertFalse(report.ok)
        self.assertTrue(any("掩码为False的位置必须为零向量" in error for error in report.errors))

    def test_invalid_source_cannot_contain_aligned_audio(self) -> None:
        package = build_valid_package()
        package["all"]["audio"][1][0, 0] = 1.0
        report = validate_feature_package(package, expected_sample_count=2)
        self.assertFalse(report.ok)
        self.assertTrue(any("不可用于建模样本的audio必须为零矩阵" in error for error in report.errors))

    def test_absolute_path_is_rejected(self) -> None:
        package = build_valid_package()
        package["all"]["video_path"][0] = "D:\\data\\videoA\\1.mp4"
        report = validate_feature_package(package, expected_sample_count=2)
        self.assertFalse(report.ok)
        self.assertTrue(any("项目相对路径" in error for error in report.errors))

    def test_label_mapping_is_checked(self) -> None:
        package = build_valid_package()
        package["all"]["classification_labels"][0] = 0
        report = validate_feature_package(package, expected_sample_count=2)
        self.assertFalse(report.ok)
        self.assertTrue(any("classification_labels与annotations不一致" in error for error in report.errors))

    def test_pickle_can_be_loaded_by_safe_loader(self) -> None:
        package = build_valid_package()
        with tempfile.TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "features.pkl"
            with path.open("wb") as handle:
                pickle.dump(package, handle, protocol=pickle.HIGHEST_PROTOCOL)
            loaded = load_feature_package(path)
        report = validate_feature_package(loaded, expected_sample_count=2)
        self.assertTrue(report.ok, report.errors)

    def test_alignment_warning_can_use_automatic_fallback(self) -> None:
        package = build_valid_package()
        group = package["all"]
        group["alignment_auto_status"][0] = "aligned_with_warning"
        group["alignment_review_required"][0] = True
        group["alignment_review_status"][0] = "not_provided"
        group["alignment_final_status"][0] = "aligned_with_warning"
        group["alignment_decision_source"][0] = "automatic_fallback"
        report = validate_feature_package(package, expected_sample_count=2)
        self.assertTrue(report.ok, report.errors)

    def test_source_review_can_fall_back_to_automatic_exclusion(self) -> None:
        package = build_valid_package()
        group = package["all"]
        group["source_review_status"][1] = "not_provided"
        group["source_review_decision"][1] = "not_reviewed"
        group["source_decision_source"][1] = "automatic_fallback"
        report = validate_feature_package(package, expected_sample_count=2)
        self.assertTrue(report.ok, report.errors)

    def test_alignment_failure_is_distinct_from_invalid_source(self) -> None:
        package = build_valid_package()
        metadata = package["metadata"]
        group = package["all"]
        metadata["valid_sample_count"] = 0
        metadata["alignment_unusable_sample_count"] = 1
        group["audio"][0][:] = 0.0
        group["vision"][0][:] = 0.0
        group["audio_mask"][0][:] = False
        group["vision_mask"][0][:] = False
        group["alignment_mask"][0][:] = False
        group["audio_valid_lengths"][0] = 0
        group["vision_valid_lengths"][0] = 0
        group["word_intervals_audio"][0][:] = -1.0
        group["word_intervals_video"][0][:] = -1.0
        group["audio_frame_ranges"][0][:] = -1
        group["vision_frame_ranges"][0][:] = -1
        group["alignment_confidence"][0][:] = 0.0
        group["alignment_status"][0] = "not_aligned"
        group["alignment_auto_status"][0] = "alignment_failed"
        group["alignment_review_required"][0] = True
        group["alignment_review_status"][0] = "not_provided"
        group["alignment_final_status"][0] = "alignment_failed"
        group["alignment_decision_source"][0] = "automatic_fallback"
        group["model_usable"][0] = False
        report = validate_feature_package(package, expected_sample_count=2)
        self.assertTrue(report.ok, report.errors)


class ReviewTests(unittest.TestCase):
    def source_row(self, **overrides) -> dict:
        row = {
            "sample_id": "videoA$_$1",
            "signal_activity_status": "active_candidate",
            "asr_status": "consistent",
            "vision_status": "success",
            "vision_quality_flag": "acceptable",
            "wer": "0.1",
            "cer": "0.1",
            "word_recall": "1.0",
        }
        row.update(overrides)
        return row

    def alignment_row(self, **overrides) -> dict:
        row = {
            "sample_id": "videoA$_$1",
            "status": "success",
            "review_recommended": "False",
            "review_reasons": "",
            "mean_word_confidence": "0.9",
            "min_word_confidence": "0.4",
            "low_confidence_word_ratio": "0.0",
        }
        row.update(overrides)
        return row

    def test_automatic_source_rules(self) -> None:
        normal = automatic_source_decision(self.source_row())
        self.assertEqual((normal.decision, normal.review_required), ("keep", False))

        silent = automatic_source_decision(
            self.source_row(signal_activity_status="near_silent", asr_status="skipped_no_speech")
        )
        self.assertEqual((silent.decision, silent.reason), ("exclude", "no_speech"))

        high_risk = automatic_source_decision(self.source_row(asr_status="high_risk"))
        self.assertEqual(
            (high_risk.decision, high_risk.reason, high_risk.review_required),
            ("exclude", "audio_text_mismatch", True),
        )

        visual_warning = automatic_source_decision(
            self.source_row(vision_quality_flag="no_valid_face")
        )
        self.assertEqual(visual_warning.decision, "keep")
        self.assertTrue(visual_warning.review_required)

    def test_optional_mode_falls_back_when_review_is_missing(self) -> None:
        automatic = automatic_source_decision(self.source_row(asr_status="manual_review"))
        result = merge_source_review("videoA$_$1", automatic, {}, "optional")
        self.assertEqual(result.review_status, "not_provided")
        self.assertEqual(result.final_decision, "keep")
        self.assertEqual(result.decision_source, "automatic_fallback")

    def test_automatic_mode_ignores_human_feedback(self) -> None:
        automatic = automatic_source_decision(self.source_row(asr_status="manual_review"))
        reviews = {
            "videoA$_$1": {
                "human_decision": "exclude",
                "human_reason": "audio_text_mismatch",
            }
        }
        result = merge_source_review("videoA$_$1", automatic, reviews, "automatic")
        self.assertEqual(result.review_status, "not_used")
        self.assertEqual(result.final_decision, "keep")

    def test_optional_human_feedback_can_confirm_or_override(self) -> None:
        automatic = automatic_source_decision(self.source_row(asr_status="high_risk"))
        reviews = {
            "videoA$_$1": {
                "human_decision": "keep",
                "human_reason": "",
            }
        }
        result = merge_source_review("videoA$_$1", automatic, reviews, "optional")
        self.assertEqual(result.final_decision, "keep")
        self.assertEqual(result.decision_source, "human_override")

    def test_human_can_exclude_an_automatically_passed_sample(self) -> None:
        automatic = automatic_source_decision(self.source_row())
        self.assertFalse(automatic.review_required)
        reviews = {
            "videoA$_$1": {
                "human_decision": "exclude",
                "human_reason": "audio_text_mismatch",
            }
        }
        result = merge_source_review("videoA$_$1", automatic, reviews, "optional")
        self.assertEqual(result.review_status, "completed")
        self.assertEqual(result.final_decision, "exclude")
        self.assertEqual(result.decision_source, "human_override")

    def test_required_mode_rejects_pending_review(self) -> None:
        automatic = automatic_source_decision(self.source_row(asr_status="manual_review"))
        with self.assertRaises(PendingReviewError):
            merge_source_review("videoA$_$1", automatic, {}, "required")

    def test_human_exclusion_requires_reason(self) -> None:
        automatic = automatic_source_decision(self.source_row(asr_status="manual_review"))
        reviews = {
            "videoA$_$1": {
                "human_decision": "exclude",
                "human_reason": "",
            }
        }
        with self.assertRaisesRegex(ReviewDataError, "human_reason"):
            merge_source_review("videoA$_$1", automatic, reviews, "optional")

    def test_alignment_warning_is_accepted_automatically_or_by_human(self) -> None:
        automatic = automatic_alignment_decision(
            self.alignment_row(
                review_recommended="True",
                review_reasons="very_low_word_confidence",
            )
        )
        fallback = merge_alignment_review("videoA$_$1", automatic, {}, "optional")
        self.assertEqual(fallback.final_status, "aligned_with_warning")
        self.assertTrue(fallback.model_usable)

        reviews = {
            "videoA$_$1": {
                "human_decision": "accept",
            }
        }
        accepted = merge_alignment_review("videoA$_$1", automatic, reviews, "optional")
        self.assertEqual(accepted.final_status, "aligned")
        self.assertEqual(accepted.decision_source, "human_confirmation")

    def test_failed_alignment_cannot_be_accepted_without_realigning(self) -> None:
        automatic = automatic_alignment_decision(self.alignment_row(status="failed"))
        reviews = {
            "videoA$_$1": {"human_decision": "accept"}
        }
        with self.assertRaisesRegex(ReviewDataError, "不能直接"):
            merge_alignment_review("videoA$_$1", automatic, reviews, "optional")

    def test_review_templates_only_contain_flagged_samples(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            directory = Path(temporary_directory)
            source_path = directory / "source.csv"
            alignment_path = directory / "alignment.csv"
            source_count = write_source_review_template(
                source_path,
                [self.source_row(), self.source_row(sample_id="videoB$_$2", asr_status="high_risk")],
            )
            alignment_count = write_alignment_review_template(
                alignment_path,
                [
                    self.alignment_row(),
                    self.alignment_row(
                        sample_id="videoB$_$2",
                        review_recommended="True",
                        review_reasons="very_low_word_confidence",
                    ),
                ],
            )
            self.assertEqual(source_count, 1)
            self.assertEqual(alignment_count, 1)
            with source_path.open("r", encoding="utf-8-sig", newline="") as handle:
                source_reader = csv.DictReader(handle)
                source_records = list(source_reader)
            with alignment_path.open("r", encoding="utf-8-sig", newline="") as handle:
                alignment_reader = csv.DictReader(handle)
                alignment_records = list(alignment_reader)
            self.assertEqual(
                source_reader.fieldnames,
                [
                    "video_id",
                    "clip_id",
                    "human_decision",
                    "human_reason",
                ],
            )
            self.assertEqual(
                alignment_reader.fieldnames,
                [
                    "video_id",
                    "clip_id",
                    "human_decision",
                ],
            )
            self.assertEqual(
                (source_records[0]["video_id"], source_records[0]["clip_id"]),
                ("videoB", "2"),
            )
            self.assertEqual(
                (alignment_records[0]["video_id"], alignment_records[0]["clip_id"]),
                ("videoB", "2"),
            )

    def test_review_reader_accepts_problem_table_key_fields(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "review.csv"
            path.write_text(
                "video_id,clip_id,human_decision,human_reason\n"
                "-abc,2,exclude,audio_text_mismatch\n",
                encoding="utf-8-sig",
            )
            rows = read_review_csv(path, allowed_decisions={"keep", "exclude"})
            self.assertEqual(set(rows), {"-abc$_$2"})
            self.assertEqual(rows["-abc$_$2"]["human_decision"], "exclude")

    def test_review_reader_remains_compatible_with_sample_id(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "review.csv"
            path.write_text(
                "sample_id,human_decision\n-abc$_$2,accept\n",
                encoding="utf-8-sig",
            )
            rows = read_review_csv(path, allowed_decisions={"accept", "exclude", "realign"})
            self.assertEqual(set(rows), {"-abc$_$2"})

    def test_agreement_statistics(self) -> None:
        auto_exclude = automatic_source_decision(self.source_row(asr_status="high_risk"))
        true_positive = merge_source_review(
            "a$_$1",
            auto_exclude,
            {"a$_$1": {"human_decision": "exclude", "human_reason": "audio_text_mismatch"}},
            "optional",
        )
        false_positive = merge_source_review(
            "b$_$1",
            auto_exclude,
            {"b$_$1": {"human_decision": "keep", "human_reason": ""}},
            "optional",
        )
        stats = source_agreement_statistics([true_positive, false_positive])
        self.assertEqual(stats["reviewed_count"], 2)
        self.assertEqual(stats["true_positive"], 1)
        self.assertEqual(stats["false_positive"], 1)
        self.assertAlmostEqual(stats["precision"], 0.5)


class ManifestTests(unittest.TestCase):
    def build_inputs(self) -> dict:
        label_rows = [
            {"sample_id": "a$_$1", "video_id": "a", "clip_id": "1"},
            {"sample_id": "b$_$2", "video_id": "b", "clip_id": "2"},
            {"sample_id": "c$_$3", "video_id": "c", "clip_id": "3"},
        ]
        audit = {row["sample_id"]: {"status": "ok"} for row in label_rows}
        vision = {
            "a$_$1": {"status": "success", "valid_frame_count": "10", "valid_ratio": "1.0"},
            "b$_$2": {"status": "success", "valid_frame_count": "2", "valid_ratio": "0.2"},
            "c$_$3": {"status": "success", "valid_frame_count": "0", "valid_ratio": "0.0"},
        }
        audio = {
            "a$_$1": {"signal_activity_status": "active_candidate"},
            "b$_$2": {"signal_activity_status": "active_candidate"},
            "c$_$3": {"signal_activity_status": "near_silent"},
        }
        asr = {
            "a$_$1": {"text_check_status": "consistent"},
            "b$_$2": {"text_check_status": "high_risk"},
            "c$_$3": {"text_check_status": "skipped_no_speech"},
        }
        alignment = {
            "a$_$1": {
                "status": "success",
                "review_recommended": "False",
                "review_reasons": "",
            },
            "b$_$2": {
                "status": "success",
                "review_recommended": "True",
                "review_reasons": "very_low_word_confidence",
            },
        }
        return {
            "label_rows": label_rows,
            "audit_rows": audit,
            "vision_rows": vision,
            "audio_rows": audio,
            "asr_rows": asr,
            "alignment_rows": alignment,
            "source_reviews": {
                "b$_$2": {"human_decision": "keep", "human_reason": ""},
                "c$_$3": {"human_decision": "exclude", "human_reason": "no_speech"},
            },
            "alignment_reviews": {
                "b$_$2": {"human_decision": "accept"},
            },
            "review_mode": "optional",
            "vision_low_valid_ratio": 0.8,
        }

    def test_manifest_merges_automatic_and_human_decisions(self) -> None:
        result = assemble_quality_manifest(**self.build_inputs())
        self.assertEqual(len(result.rows), 3)
        self.assertEqual([row["video_id"] for row in result.rows], ["a", "b", "c"])
        self.assertEqual(result.rows[1]["source_auto_decision"], "exclude")
        self.assertEqual(result.rows[1]["source_final_decision"], "keep")
        self.assertEqual(result.rows[1]["source_decision_source"], "human_override")
        self.assertEqual(result.rows[1]["alignment_final_status"], "aligned")
        self.assertEqual(result.rows[2]["alignment_final_status"], "not_applicable")
        self.assertEqual(result.summary["source_keep_count"], 2)
        self.assertEqual(result.summary["source_exclude_count"], 1)
        self.assertEqual(result.summary["model_usable_count"], 2)

    def test_source_manifest_is_independent_of_alignment(self) -> None:
        inputs = self.build_inputs()
        source_inputs = {
            key: value
            for key, value in inputs.items()
            if key not in {"alignment_rows", "alignment_reviews"}
        }
        result = assemble_source_manifest(**source_inputs)
        self.assertEqual(len(result.rows), 3)
        self.assertEqual(result.summary["source_keep_count"], 2)
        self.assertEqual(result.summary["source_exclude_count"], 1)
        self.assertNotIn("alignment_final_status", result.rows[0])
        self.assertNotIn("model_usable", result.rows[0])

    def test_source_and_final_manifests_share_identical_source_decisions(self) -> None:
        inputs = self.build_inputs()
        final_result = assemble_quality_manifest(**inputs)
        source_inputs = {
            key: value
            for key, value in inputs.items()
            if key not in {"alignment_rows", "alignment_reviews"}
        }
        source_result = assemble_source_manifest(**source_inputs)
        source_fields = set(SOURCE_MANIFEST_FIELDS)
        for source_row, final_row in zip(source_result.rows, final_result.rows):
            self.assertEqual(
                {key: final_row[key] for key in source_fields}, source_row
            )

    def test_manifest_requires_complete_stage_indices(self) -> None:
        inputs = self.build_inputs()
        del inputs["audio_rows"]["c$_$3"]
        with self.assertRaisesRegex(ManifestDataError, "音频清单与标签索引不一致"):
            assemble_quality_manifest(**inputs)

    def test_kept_sample_requires_alignment_record(self) -> None:
        inputs = self.build_inputs()
        del inputs["alignment_rows"]["a$_$1"]
        with self.assertRaisesRegex(ManifestDataError, "缺少CTC对齐记录"):
            assemble_quality_manifest(**inputs)

    def test_manifest_csv_contains_no_source_text(self) -> None:
        result = assemble_quality_manifest(**self.build_inputs())
        self.assertNotIn("text", QUALITY_MANIFEST_FIELDS)
        self.assertNotIn("raw_text", QUALITY_MANIFEST_FIELDS)
        with tempfile.TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "manifest.csv"
            write_quality_manifest(path, result)
            with path.open("r", encoding="utf-8-sig", newline="") as handle:
                reader = csv.DictReader(handle)
                rows = list(reader)
            self.assertEqual(reader.fieldnames, QUALITY_MANIFEST_FIELDS)
            self.assertEqual(len(rows), 3)

    def test_source_manifest_csv_contains_only_pre_alignment_fields(self) -> None:
        inputs = self.build_inputs()
        source_inputs = {
            key: value
            for key, value in inputs.items()
            if key not in {"alignment_rows", "alignment_reviews"}
        }
        result = assemble_source_manifest(**source_inputs)
        self.assertNotIn("text", SOURCE_MANIFEST_FIELDS)
        self.assertNotIn("raw_text", SOURCE_MANIFEST_FIELDS)
        self.assertFalse(any(name.startswith("alignment_") for name in SOURCE_MANIFEST_FIELDS))
        with tempfile.TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "source_manifest.csv"
            write_source_manifest(path, result)
            with path.open("r", encoding="utf-8-sig", newline="") as handle:
                reader = csv.DictReader(handle)
                rows = list(reader)
            self.assertEqual(reader.fieldnames, SOURCE_MANIFEST_FIELDS)
            self.assertEqual(len(rows), 3)


class ConfigurationTests(unittest.TestCase):
    def load_public_mapping(self) -> dict:
        with PUBLIC_CONFIG.open("r", encoding="utf-8") as handle:
            return yaml.safe_load(handle)

    def write_yaml(self, directory: Path, name: str, payload: dict) -> Path:
        path = directory / name
        path.write_text(
            yaml.safe_dump(payload, allow_unicode=True, sort_keys=False),
            encoding="utf-8",
        )
        return path

    def test_public_and_local_configuration_merge(self) -> None:
        config = load_pipeline_config(PUBLIC_CONFIG, LOCAL_CONFIG, project_root=PROJECT_DIR)
        self.assertEqual(config.value("project", "expected_sample_count"), 100)
        self.assertEqual(config.value("runtime", "device"), "cpu")
        self.assertEqual(
            config.value("tools", "openface_executable"),
            "C:/tools/OpenFace_2.2.0/FeatureExtraction.exe",
        )
        self.assertEqual(config.value("tools", "ffmpeg"), "ffmpeg")

    def test_public_configuration_is_portable_without_local_paths(self) -> None:
        config = load_pipeline_config(PUBLIC_CONFIG, project_root=PROJECT_DIR)
        self.assertIsNone(config.value("tools", "openface_executable"))
        self.assertIsNone(config.value("tools", "covarep_root"))
        self.assertFalse(Path(config.value("data", "excel_path")).is_absolute())

    def test_project_and_output_paths_are_resolved_from_project_root(self) -> None:
        config = load_pipeline_config(PUBLIC_CONFIG, LOCAL_CONFIG, project_root=PROJECT_DIR)
        self.assertEqual(
            config.project_path("data", "excel_path"),
            (PROJECT_DIR / "data/MOSEI数据集部分原始视频-100条/label-100.xlsx").resolve(),
        )
        self.assertEqual(
            config.output_path("final_pkl"),
            (PROJECT_DIR / "outputs/problem1_features_all100.pkl").resolve(),
        )
        self.assertEqual(
            config.output_path("source_manifest_csv"),
            (PROJECT_DIR / "outputs/problem1_source_manifest.csv").resolve(),
        )

    def test_local_configuration_can_only_override_tools(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            directory = Path(temporary_directory)
            local_path = self.write_yaml(
                directory,
                "bad_local.yaml",
                {"tools": {"ffmpeg": "ffmpeg"}, "runtime": {"device": "cuda"}},
            )
            with self.assertRaisesRegex(ConfigurationError, "只能包含一个 tools"):
                load_pipeline_config(PUBLIC_CONFIG, local_path, project_root=PROJECT_DIR)

    def test_absolute_project_data_path_is_rejected(self) -> None:
        payload = self.load_public_mapping()
        payload["data"]["excel_path"] = "D:/private/label.xlsx"
        with tempfile.TemporaryDirectory() as temporary_directory:
            path = self.write_yaml(Path(temporary_directory), "absolute.yaml", payload)
            with self.assertRaisesRegex(ConfigurationError, "项目相对路径"):
                load_pipeline_config(path, project_root=PROJECT_DIR)

    def test_unknown_configuration_key_is_rejected(self) -> None:
        payload = self.load_public_mapping()
        payload["audio"]["unknown_option"] = 1
        with tempfile.TemporaryDirectory() as temporary_directory:
            path = self.write_yaml(Path(temporary_directory), "unknown.yaml", payload)
            with self.assertRaisesRegex(ConfigurationError, "未知字段"):
                load_pipeline_config(path, project_root=PROJECT_DIR)

    def test_threshold_outside_unit_interval_is_rejected(self) -> None:
        payload = self.load_public_mapping()
        payload["vision"]["confidence_threshold"] = 1.1
        with tempfile.TemporaryDirectory() as temporary_directory:
            path = self.write_yaml(Path(temporary_directory), "threshold.yaml", payload)
            with self.assertRaisesRegex(ConfigurationError, "必须位于"):
                load_pipeline_config(path, project_root=PROJECT_DIR)

    def test_all_samples_text_and_raw_acoustic_cache_are_enabled(self) -> None:
        config = load_pipeline_config(PUBLIC_CONFIG, LOCAL_CONFIG, project_root=PROJECT_DIR)
        self.assertTrue(config.value("text", "process_all_samples"))
        self.assertTrue(config.value("acoustic", "extract_invalid_source_cache"))

    def test_external_tool_validation_without_running_tools(self) -> None:
        payload = self.load_public_mapping()
        with tempfile.TemporaryDirectory() as temporary_directory:
            directory = Path(temporary_directory)
            openface = directory / "FeatureExtraction.exe"
            openface.touch()
            covarep = directory / "covarep"
            entry = covarep / "feature_extraction" / "COVAREP_feature_extraction.m"
            entry.parent.mkdir(parents=True)
            entry.touch()
            local_path = self.write_yaml(
                directory,
                "local.yaml",
                {
                    "tools": {
                        "ffmpeg": "ffmpeg",
                        "ffprobe": "ffprobe",
                        "matlab": "matlab",
                        "openface_executable": str(openface),
                        "covarep_root": str(covarep),
                    }
                },
            )
            public_path = self.write_yaml(directory, "public.yaml", payload)
            config = load_pipeline_config(public_path, local_path, project_root=PROJECT_DIR)
            with patch("problem1.config.shutil.which", side_effect=lambda command: f"/tools/{command}"):
                resolved = validate_external_tools(config)
        self.assertEqual(resolved["ffmpeg"], "/tools/ffmpeg")
        self.assertTrue(resolved["openface_executable"].endswith("FeatureExtraction.exe"))


class RunnerTests(unittest.TestCase):
    def pipeline_config(self):
        return load_pipeline_config(
            PUBLIC_CONFIG, LOCAL_CONFIG, project_root=PROJECT_DIR
        )

    def test_all_group_uses_canonical_stage_order(self) -> None:
        self.assertEqual(resolve_stage_names("all"), STAGE_NAMES)
        self.assertEqual(resolve_stage_names("preprocess")[-1], "asr")
        self.assertEqual(
            resolve_stage_names("finalize"), ("quality", "align", "package")
        )

    def test_single_stage_command_uses_current_python_and_project_paths(self) -> None:
        stage = next(item for item in STAGES if item.name == "ctc")
        command = build_stage_command(
            stage,
            project_root=PROJECT_DIR,
            python_executable="python-for-test",
            smoke_test=True,
        )
        self.assertEqual(command[0], "python-for-test")
        self.assertEqual(Path(command[1]).name, "step9_ctc_forced_alignment.py")
        self.assertEqual(Path(command[3]).name, "step9_ctc_alignment.yaml")
        self.assertEqual(command[-1], "--smoke-test")

    def test_warning_exit_code_is_recorded_but_not_fatal(self) -> None:
        completed = subprocess.CompletedProcess([], 1)
        results = run_pipeline(
            self.pipeline_config(),
            selection="audit",
            project_root=PROJECT_DIR,
            subprocess_runner=lambda *args, **kwargs: completed,
        )
        self.assertEqual(results[0].status, "completed_with_warnings")
        self.assertEqual(results[0].return_code, 1)

    def test_fatal_exit_code_stops_pipeline(self) -> None:
        completed = subprocess.CompletedProcess([], 2)
        with self.assertRaises(StageExecutionError):
            run_pipeline(
                self.pipeline_config(),
                selection="audit",
                project_root=PROJECT_DIR,
                subprocess_runner=lambda *args, **kwargs: completed,
            )

    def test_feature_extraction_warning_code_is_fatal(self) -> None:
        completed = subprocess.CompletedProcess([], 1)
        with self.assertRaises(StageExecutionError):
            run_pipeline(
                self.pipeline_config(),
                selection="acoustic",
                project_root=PROJECT_DIR,
                subprocess_runner=lambda *args, **kwargs: completed,
            )

    def test_dry_run_does_not_start_subprocess(self) -> None:
        calls: list[object] = []

        def forbidden(*args, **kwargs):
            calls.append((args, kwargs))
            raise AssertionError("dry-run不应启动子进程")

        results = run_pipeline(
            self.pipeline_config(),
            selection="preprocess",
            project_root=PROJECT_DIR,
            dry_run=True,
            subprocess_runner=forbidden,
        )
        self.assertEqual(
            [item.name for item in results], list(resolve_stage_names("preprocess"))
        )
        self.assertTrue(all(item.status == "planned" for item in results))
        self.assertEqual(calls, [])

    def test_output_directory_is_created_without_creating_input_directory(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            project_root = Path(temporary_directory)
            config = load_pipeline_config(
                PUBLIC_CONFIG,
                LOCAL_CONFIG,
                project_root=project_root,
            )
            created = ensure_output_directories(config)

            self.assertEqual(created, (project_root / "outputs",))
            self.assertTrue(all(path.is_dir() for path in created))
            self.assertFalse((project_root / "data").exists())

    def test_missing_input_is_reported_without_creating_input_directory(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            project_root = Path(temporary_directory)
            config = load_pipeline_config(
                PUBLIC_CONFIG,
                LOCAL_CONFIG,
                project_root=project_root,
            )

            with self.assertRaisesRegex(ConfigurationError, "输入数据不存在"):
                validate_project_inputs(config)

            self.assertFalse((project_root / "data").exists())

    def test_regenerating_split_table_preserves_human_decision(self) -> None:
        rows = [
            {
                "video_id": "videoA",
                "clip_id": "1",
                "source_auto_decision": "keep",
            }
        ]
        preserved = {
            "videoA$_$1": {
                "human_decision": "exclude",
                "human_reason": "audio_text_mismatch",
            }
        }
        with tempfile.TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "auto_pass.csv"
            count = _write_split_review_table(
                path,
                rows,
                automatic_decision="keep",
                preserved=preserved,
            )
            with path.open("r", encoding="utf-8-sig", newline="") as handle:
                output = list(csv.DictReader(handle))
        self.assertEqual(count, 1)
        self.assertEqual(output[0]["human_decision"], "exclude")
        self.assertEqual(output[0]["human_reason"], "audio_text_mismatch")

    def test_smoke_test_rejects_stage_group(self) -> None:
        with self.assertRaises(StageExecutionError):
            run_pipeline(
                self.pipeline_config(),
                selection="all",
                project_root=PROJECT_DIR,
                smoke_test=True,
                dry_run=True,
            )

    def test_runtime_configs_use_new_source_and_final_manifests(self) -> None:
        payloads = runtime_config_payloads(self.pipeline_config())
        self.assertTrue(
            payloads["acoustic"]["source_manifest_csv"].endswith(
                "problem1_source_manifest.csv"
            )
        )
        self.assertTrue(
            payloads["ctc"]["source_manifest_csv"].endswith(
                "problem1_source_manifest.csv"
            )
        )
        self.assertTrue(
            payloads["align"]["quality_manifest_csv"].endswith(
                "problem1_quality_manifest.csv"
            )
        )
        self.assertNotIn("step6_quality_manifest.csv", str(payloads))


if __name__ == "__main__":
    unittest.main()
