"""C3v2 单元测试：基于有效长度的 occlusion_windows + faithfulness_test。

覆盖（2026-09-25 P0 修正清单）：
- 窗口严格 ⊆ [0, L_eff)，r = max(1, ⌊0.05·L_eff⌋)，stride=r 固定，尾窗对齐等长；
- Top 与 Random 同一有效窗口集合、相同数量；删除帧并集计数 ≤ L_eff；
- deleted_valid_ratio_top 与 random_deleted_valid_ratio_mean 一致（预算对称）；
- 同种子可复现；mask 逐位不变。

运行（problem3/ 目录下）：
    python -m unittest tests.test_attribution_c3 -v
"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # problem3/ 为根

import numpy as np
import torch

from experiments.baseline_cross_attn.attribution import (
    faithfulness_test, occlusion_windows)
from experiments.baseline_cross_attn.models.model import MultimodalEmotionNet
from src.config import ModelConfig
from src.utils import set_seed

VALID_LEN = 200          # 有效长度（padded 长度为 500，v1 bug 即混淆二者）


def make_sample(seed: int = 0):
    g = torch.Generator().manual_seed(seed)
    return {
        "text": torch.randn(1, 50, 768, generator=g),
        "audio": torch.randn(1, 500, 74, generator=g),
        "vision": torch.randn(1, 500, 35, generator=g),
        "audio_mask": torch.arange(500)[None, :] < VALID_LEN,
        "vision_mask": torch.arange(500)[None, :] < 300,
    }


class TestOcclusionWindowsValidLen(unittest.TestCase):
    def test_window_size_based_on_valid_len(self):
        # r 基于有效长度：L_eff=100 → r=5（而非 padded 的 25）
        starts, r, stride = occlusion_windows(100, 0.05)
        self.assertEqual((r, stride), (5, 5))
        self.assertTrue(all(s + r <= 100 for s in starts))       # ⊆ [0, L_eff)

    def test_typical_test_lengths(self):
        # test 中位有效长度：audio≈135 → r=6；vision≈83 → r=4
        for L_eff, r_exp in ((135, 6), (83, 4)):
            starts, r, _ = occlusion_windows(L_eff, 0.05)
            self.assertEqual(r, r_exp)
            self.assertTrue(all(s + r <= L_eff for s in starts))

    def test_tail_alignment_equal_length(self):
        starts, r, _ = occlusion_windows(103, 0.05)
        self.assertEqual(r, 5)
        self.assertEqual(starts[-1], 103 - 5)
        self.assertTrue(all(s + r <= 103 for s in starts))

    def test_tiny_length(self):
        starts, r, _ = occlusion_windows(4, 0.05)
        self.assertEqual(r, 1)
        self.assertEqual(starts, [0, 1, 2, 3])


class TestFaithfulnessV2(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        set_seed(42)
        cls.model = MultimodalEmotionNet(ModelConfig())
        cls.model.eval()
        cls.text_ref = np.random.default_rng(7).normal(
            size=(50, 768)).astype(np.float32)
        cls.t = make_sample()
        with torch.no_grad():
            _, logits0, _ = cls.model(cls.t["text"], cls.t["audio"], cls.t["vision"],
                                      cls.t["audio_mask"], cls.t["vision_mask"])
        cls.c_star = logits0.float().argmax(dim=1)

    @staticmethod
    def _scores(kind="l1"):
        # 集中在有效段第 100~110 帧的合成帧分数
        s = np.zeros(500)
        if kind == "l1":
            s[100:110] = 1.0
        else:  # signed：前半正、后半负，正向证据集中在 100~110
            s[:100] = -0.1
            s[100:110] = 2.0
            s[110:VALID_LEN] = -0.1
        return s

    def _run(self, kind="l1", seed=123):
        return faithfulness_test(self.model, self.t, "audio", self._scores(kind),
                                 self.text_ref, "regression", VALID_LEN,
                                 0.05, 0.1, 5, seed)

    def test_windows_within_valid_segment(self):
        fr = self._run()
        self.assertEqual(fr["valid_len"], VALID_LEN)
        self.assertEqual(fr["window_r"], 10)             # floor(0.05*200)
        self.assertEqual(fr["stride"], 10)
        self.assertEqual(fr["n_windows"], 20)
        tops = [int(x) for x in fr["top_windows"].split("|")]
        self.assertTrue(all(s + fr["window_r"] <= VALID_LEN for s in tops))

    def test_valid_frame_budget_columns(self):
        fr = self._run()
        self.assertGreater(fr["deleted_valid_frames_top"], 0)
        self.assertLessEqual(fr["deleted_valid_frames_top"], VALID_LEN)
        self.assertAlmostEqual(fr["deleted_valid_ratio_top"],
                               fr["random_deleted_valid_ratio_mean"], places=4)
        self.assertLess(fr["deleted_valid_ratio_top"], 0.2)   # ≈10% 删除预算

    def test_top_windows_match_scores(self):
        fr = self._run()
        tops = [int(x) for x in fr["top_windows"].split("|")]
        self.assertIn(100, tops)                        # 窗口起点 100 命中高分区
        self.assertFalse(any(s >= VALID_LEN for s in tops))

    def test_reproducible_and_mask_unchanged(self):
        am, vm = self.t["audio_mask"].clone(), self.t["vision_mask"].clone()
        a = self._run(seed=999)
        b = self._run(seed=999)
        self.assertEqual(a["faithfulness_gain_signed"], b["faithfulness_gain_signed"])
        self.assertEqual(a["d_rand_mean_abs"], b["d_rand_mean_abs"])
        self.assertTrue(torch.equal(self.t["audio_mask"], am))
        self.assertTrue(torch.equal(self.t["vision_mask"], vm))

    def test_signed_ranking_variant(self):
        # supportive 变体：signed 排序同样命中正向证据窗（起点 100）
        fr = self._run(kind="signed", seed=7)
        tops = [int(x) for x in fr["top_windows"].split("|")]
        self.assertIn(100, tops)
        self.assertIn("faithfulness_gain_signed", fr)


if __name__ == "__main__":
    unittest.main(verbosity=2)
