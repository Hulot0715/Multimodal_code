"""问题一阶段一数据审计程序的单元测试与工作区结构检查。

单元测试在临时目录中构造数据，并模拟 ffprobe 返回结果，用于验证审计程序的
字段处理、视频匹配、媒体信息解析和异常统计逻辑。真实数据测试仅进行只读检查。
"""

from __future__ import annotations

import json
import logging
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from openpyxl import Workbook, load_workbook


SRC_DIR = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC_DIR))

import step1_audit_data as audit  # noqa: E402


def completed(returncode: int = 0, stdout: str = "", stderr: str = ""):
    return SimpleNamespace(returncode=returncode, stdout=stdout, stderr=stderr)


def create_test_logger(log_path: Path) -> logging.Logger:
    """创建仅写文件的测试日志器，避免单元测试过程在控制台重复输出审计日志。"""
    logger = logging.getLogger(f"step1_audit_test_{log_path}")
    logger.setLevel(logging.CRITICAL)
    logger.propagate = False
    for handler in list(logger.handlers):
        handler.close()
        logger.removeHandler(handler)
    logger.addHandler(logging.FileHandler(log_path, mode="w", encoding="utf-8"))
    return logger


class AuditTestCase(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.data_dir = self.root / "data"
        self.video_root = self.data_dir / "videos"
        self.output_dir = self.root / "outputs"
        self.config_dir = self.root / "configs"
        for directory in (
            self.data_dir,
            self.video_root,
            self.output_dir,
            self.config_dir,
        ):
            directory.mkdir(parents=True, exist_ok=True)

        self.excel_path = self.data_dir / "labels.xlsx"
        self.config_path = self.config_dir / "step1_audit.yaml"

    def tearDown(self):
        self.temp.cleanup()

    def write_excel(self, rows, add_blank_row: bool = False):
        workbook = Workbook()
        sheet = workbook.active
        sheet.title = "label"
        sheet.append(["video_id", "clip_id", "text", "label", "annotation"])
        for row in rows:
            sheet.append(row)
        if add_blank_row:
            sheet.append([None, None, None, None, None])
        note = workbook.create_sheet("修复说明")
        note.append(["说明"])
        note.append(["只记录结构，不参与异常判定"])
        workbook.save(self.excel_path)

    def add_video(self, video_id: str, filename: str):
        directory = self.video_root / video_id
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / filename
        path.write_bytes(b"mock mp4")
        return path

    def write_config(self, expected_count: int | None = None):
        lines = [
            f'excel_path: "{self.excel_path.as_posix()}"',
            f'video_root: "{self.video_root.as_posix()}"',
            'main_sheet: "label"',
            f"expected_record_count: {expected_count if expected_count is not None else 'null'}",
            "label_min: -3",
            "label_max: 3",
            'ffprobe_executable: "ffprobe"',
            "ffprobe_timeout_seconds: 5",
            f'inventory_csv: "{(self.output_dir / "inventory.csv").as_posix()}"',
            f'summary_json: "{(self.output_dir / "summary.json").as_posix()}"',
            f'log_file: "{(self.output_dir / "audit.log").as_posix()}"',
        ]
        self.config_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    @staticmethod
    def media_payload(
        *,
        duration="2.5",
        avg_frame_rate="30000/1001",
        r_frame_rate="30/1",
        audio=True,
        stream_duration=None,
        duration_ts=None,
        time_base=None,
    ):
        video = {
            "codec_type": "video",
            "codec_name": "h264",
            "width": 640,
            "height": 360,
            "avg_frame_rate": avg_frame_rate,
            "r_frame_rate": r_frame_rate,
        }
        if stream_duration is not None:
            video["duration"] = stream_duration
        if duration_ts is not None:
            video["duration_ts"] = duration_ts
        if time_base is not None:
            video["time_base"] = time_base
        streams = [video]
        if audio:
            streams.append(
                {
                    "codec_type": "audio",
                    "codec_name": "aac",
                    "sample_rate": "48000",
                    "channels": 2,
                }
            )
        format_info = {} if duration is None else {"duration": duration}
        return json.dumps({"streams": streams, "format": format_info})

    def successful_subprocess(self, **payload_kwargs):
        payload = self.media_payload(**payload_kwargs)

        def fake_run(command, **kwargs):
            if "-version" in command:
                return completed(stdout="ffprobe version test\n")
            return completed(stdout=payload)

        return fake_run

    def run_with_ffprobe(self, side_effect=None):
        if side_effect is None:
            side_effect = self.successful_subprocess()
        with (
            patch.object(audit.shutil, "which", return_value="/mock/ffprobe"),
            patch.object(audit.subprocess, "run", side_effect=side_effect) as mocked_run,
            patch.object(audit, "setup_logger", side_effect=create_test_logger),
        ):
            result = audit.run_audit(self.config_path)
        return result, mocked_run

    def test_normal_sample(self):
        self.write_excel([["vid1", "1", "  hello   world  ", 1.2, "positive"]])
        self.add_video("vid1", "1.mp4")
        self.write_config(expected_count=1)

        result, _ = self.run_with_ffprobe()

        self.assertEqual(result.exit_code, 0)
        record = result.records[0]
        self.assertEqual(record["sample_id"], "vid1$_$1")
        self.assertEqual(record["normalized_text"], "hello world")
        self.assertEqual(record["word_count"], 2)
        self.assertEqual(record["video_match_status"], "matched")
        self.assertEqual(record["probe_status"], "probe_ok")
        self.assertAlmostEqual(record["fps"], 30000 / 1001)
        self.assertTrue(record["annotation_consistent"])
        self.assertTrue((self.output_dir / "inventory.csv").is_file())
        self.assertTrue((self.output_dir / "summary.json").is_file())

    def test_duplicate_excel_key_is_probed_only_once(self):
        self.write_excel(
            [
                ["vid1", "1", "first", 1, "Positive"],
                ["vid1", "1", "second", 1, "Positive"],
            ],
            add_blank_row=True,
        )
        self.add_video("vid1", "1.mp4")
        self.write_config(expected_count=2)

        result, mocked_run = self.run_with_ffprobe()

        self.assertEqual(result.exit_code, 1)
        counts = result.summary["counts"]
        self.assertEqual(counts["duplicate_sample_key_count"], 1)
        self.assertEqual(counts["duplicate_excel_row_count"], 1)
        self.assertEqual(counts["blank_row_count"], 1)
        # 一次查询版本、一次探测视频；重复 Excel 行不应重复探测同一 MP4。
        self.assertEqual(mocked_run.call_count, 2)

    def test_missing_multiple_and_extra_video(self):
        self.write_excel(
            [
                ["missing", "1", "a", 0, "Neutral"],
                ["multi", "2", "b", -1, "Negative"],
            ]
        )
        # 两个不同路径具有相同的父目录名和文件主干，因此映射到同一数据键。
        # 该构造不依赖文件名大小写，可在 Windows、Linux 和 macOS 上运行。
        self.add_video(str(Path("copy_a") / "multi"), "2.mp4")
        self.add_video(str(Path("copy_b") / "multi"), "2.mp4")
        self.add_video("extra", "9.mp4")
        self.write_config(expected_count=2)

        result, _ = self.run_with_ffprobe()

        counts = result.summary["counts"]
        self.assertEqual(counts["missing_video_key_count"], 1)
        self.assertEqual(counts["multiple_video_key_count"], 1)
        self.assertEqual(counts["multiple_video_file_count"], 2)
        self.assertEqual(counts["extra_video_key_count"], 1)
        self.assertEqual(counts["extra_video_file_count"], 1)
        self.assertEqual(counts["probe_not_checked_count"], 2)
        self.assertEqual(
            [record["video_match_status"] for record in result.records],
            ["missing", "multiple"],
        )

    def test_invalid_labels_do_not_create_annotation_mismatch(self):
        self.write_excel(
            [
                ["v", "1", "", "not-a-number", "Positive"],
                ["v", "2", "ok", 4, "Negative"],
                ["v", "3", "ok", -1, "Positive"],
            ]
        )
        for clip in ("1", "2", "3"):
            self.add_video("v", f"{clip}.mp4")
        self.write_config(expected_count=3)

        result, _ = self.run_with_ffprobe()

        counts = result.summary["counts"]
        self.assertEqual(counts["empty_text_count"], 1)
        self.assertEqual(counts["invalid_label_count"], 1)
        self.assertEqual(counts["out_of_range_label_count"], 1)
        self.assertEqual(counts["annotation_mismatch_count"], 1)
        self.assertIsNone(result.records[0]["annotation_consistent"])
        self.assertIsNone(result.records[1]["annotation_consistent"])
        self.assertFalse(result.records[2]["annotation_consistent"])

    def test_no_audio_is_data_anomaly_not_probe_failure(self):
        self.write_excel([["v", "1", "ok", 0, "Neutral"]])
        self.add_video("v", "1.mp4")
        self.write_config(expected_count=1)

        result, _ = self.run_with_ffprobe(
            self.successful_subprocess(audio=False)
        )

        self.assertEqual(result.exit_code, 1)
        self.assertEqual(result.records[0]["probe_status"], "probe_ok")
        self.assertFalse(result.records[0]["has_audio"])
        self.assertEqual(result.summary["counts"]["no_audio_count"], 1)
        self.assertEqual(result.summary["counts"]["probe_failed_count"], 0)

    def test_duration_and_fps_fallbacks(self):
        self.write_excel([["v", "1", "one two three", 0, "Neutral"]])
        self.add_video("v", "1.mp4")
        self.write_config(expected_count=1)

        result, _ = self.run_with_ffprobe(
            self.successful_subprocess(
                duration=None,
                avg_frame_rate="0/0",
                r_frame_rate="25/1",
                duration_ts="250",
                time_base="1/100",
            )
        )

        record = result.records[0]
        self.assertEqual(record["duration_seconds"], 2.5)
        self.assertEqual(record["duration_source"], "stream.duration_ts*time_base")
        self.assertEqual(record["fps"], 25.0)
        self.assertEqual(record["fps_source"], "r_frame_rate")
        self.assertEqual(result.summary["statistics"]["word_count"]["median"], 3)
        self.assertEqual(result.summary["statistics"]["duration_seconds"]["median"], 2.5)

    def test_one_probe_failure_does_not_stop_other_samples(self):
        self.write_excel(
            [
                ["v", "1", "a", 0, "Neutral"],
                ["v", "2", "b", 0, "Neutral"],
            ]
        )
        self.add_video("v", "1.mp4")
        self.add_video("v", "2.mp4")
        self.write_config(expected_count=2)

        payload = self.media_payload()

        def fake_run(command, **kwargs):
            if "-version" in command:
                return completed(stdout="ffprobe version test\n")
            if str(command[-1]).endswith("1.mp4"):
                return completed(returncode=1, stderr="broken file")
            return completed(stdout=payload)

        result, _ = self.run_with_ffprobe(fake_run)

        self.assertEqual(result.exit_code, 1)
        self.assertEqual(result.summary["counts"]["probe_failed_count"], 1)
        self.assertEqual(
            [record["probe_status"] for record in result.records],
            ["probe_failed", "probe_ok"],
        )

    def test_missing_ffprobe_still_writes_partial_reports(self):
        self.write_excel([["v", "1", "ok", 0, "Neutral"]])
        self.add_video("v", "1.mp4")
        self.write_config(expected_count=1)

        with (
            patch.object(audit.shutil, "which", return_value=None),
            patch.object(audit, "setup_logger", side_effect=create_test_logger),
        ):
            result = audit.run_audit(self.config_path)

        self.assertEqual(result.exit_code, 2)
        self.assertFalse(result.summary["audit_complete"])
        self.assertEqual(result.records[0]["probe_status"], "not_checked")
        self.assertEqual(result.summary["counts"]["probe_failed_count"], 0)
        self.assertEqual(result.summary["counts"]["probe_not_checked_count"], 1)
        self.assertTrue((self.output_dir / "inventory.csv").is_file())
        self.assertTrue((self.output_dir / "summary.json").is_file())

    def test_output_directory_is_not_created_automatically(self):
        self.write_excel([["v", "1", "ok", 0, "Neutral"]])
        self.add_video("v", "1.mp4")
        self.write_config(expected_count=1)
        for path in self.output_dir.iterdir():
            path.unlink()
        self.output_dir.rmdir()

        with self.assertRaises(audit.AuditError):
            audit.run_audit(self.config_path)
        self.assertFalse(self.output_dir.exists())


class RealDataStructureTest(unittest.TestCase):
    DATASET_DIR = audit.PROJECT_ROOT / "data" / "MOSEI数据集部分原始视频-100条"
    EXCEL_PATH = DATASET_DIR / "label-100.xlsx"

    @unittest.skipUnless(EXCEL_PATH.is_file(), "当前测试环境没有真实数据，跳过只读结构检查")
    def test_current_dataset_has_one_hundred_matching_keys(self):
        """检查工作区中 Excel 数据键与 MP4 数据键是否一一对应。"""
        workbook = load_workbook(self.EXCEL_PATH, read_only=True, data_only=True)
        try:
            sheet = workbook["label"]
            rows = list(sheet.iter_rows(values_only=True))
        finally:
            workbook.close()
        headers = [audit.normalize_header(value) for value in rows[0]]
        video_index = headers.index("video_id")
        clip_index = headers.index("clip_id")
        excel_keys = {
            (
                audit.normalize_identifier(row[video_index]),
                audit.normalize_identifier(row[clip_index]),
            )
            for row in rows[1:]
            if any(value is not None and str(value).strip() for value in row)
        }
        video_mapping, video_files = audit.build_video_index(self.DATASET_DIR)
        video_keys = set(video_mapping)
        multiple_video_key_count = sum(
            len(paths) > 1 for paths in video_mapping.values()
        )
        mapping_complete = (
            len(excel_keys) == 100
            and len(video_files) == 100
            and excel_keys == video_keys
            and multiple_video_key_count == 0
        )

        print(
            "\n[工作区数据检测] "
            f"Excel唯一键={len(excel_keys)}，"
            f"MP4文件={len(video_files)}，"
            f"视频唯一键={len(video_keys)}，"
            f"重复视频键={multiple_video_key_count}，"
            f"对应完整={'是' if mapping_complete else '否'}"
        )

        self.assertEqual(len(excel_keys), 100)
        self.assertEqual(len(video_files), 100)
        self.assertEqual(len(video_keys), 100)
        self.assertEqual(multiple_video_key_count, 0)
        self.assertEqual(excel_keys, video_keys)


if __name__ == "__main__":
    unittest.main(verbosity=2)
