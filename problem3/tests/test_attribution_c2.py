"""C2a 单元测试：integrated_gradients + completeness（不依赖 checkpoint/大数据，CPU）。

覆盖（执行方案 §9 + 2026-09-25 修订 7）：
- completeness（硬验收）：Σ_{k,d} IG_m ≈ f(x) − f(x_{m←ref_m})，reg/cls 双目标；
- torch.autograd.grad 不在参数上累积梯度；
- frame_importance：归一化与 insufficient 路径；
- cls 目标缺 c_star 必须报错。

运行（problem3/ 目录下）：
    python -m unittest tests.test_attribution_c2 -v
"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # problem3/ 为根

import numpy as np
import torch

from experiments.baseline_cross_attn.attribution import (
    classification_target, frame_importance, integrated_gradients)
from experiments.baseline_cross_attn.models.model import MultimodalEmotionNet
from src.config import ModelConfig
from src.utils import set_seed

STEPS = 32


def make_sample(seed: int = 0):
    g = torch.Generator().manual_seed(seed)
    la, lv = 200, 300
    return {
        "text": torch.randn(1, 50, 768, generator=g),
        "audio": torch.randn(1, 500, 74, generator=g),
        "vision": torch.randn(1, 500, 35, generator=g),
        "audio_mask": torch.arange(500)[None, :] < la,
        "vision_mask": torch.arange(500)[None, :] < lv,
    }, la, lv


class TestIntegratedGradients(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        set_seed(42)
        cls.model = MultimodalEmotionNet(ModelConfig())
        cls.model.eval()
        cls.text_ref = np.random.default_rng(7).normal(
            size=(50, 768)).astype(np.float32)
        cls.t, cls.la, cls.lv = make_sample()
        with torch.no_grad():
            _, logits0, _ = cls.model(cls.t["text"], cls.t["audio"], cls.t["vision"],
                                      cls.t["audio_mask"], cls.t["vision_mask"])
        cls.c_star = logits0.float().argmax(dim=1)

    def _rel_err(self, res):
        delta = res["f_x"] - res["f_base"]
        return abs(res["ig_sum"] - delta) / max(abs(delta), 0.05), delta

    def test_completeness_regression_audio(self):
        res = integrated_gradients(self.model, self.t, "audio", self.text_ref,
                                   "regression", STEPS)
        rel, delta = self._rel_err(res)
        # 中点 Riemann（二阶精度）K=32：随机权重模型上实测 <0.5%，阈值收紧到 5%
        self.assertLess(rel, 0.05, f"completeness 偏差过大: rel={rel:.4f}, Δ={delta:.4f}")

    def test_completeness_regression_vision(self):
        res = integrated_gradients(self.model, self.t, "vision", self.text_ref,
                                   "regression", STEPS)
        rel, _ = self._rel_err(res)
        self.assertLess(rel, 0.05)

    def test_completeness_cls_margin(self):
        res = integrated_gradients(self.model, self.t, "audio", self.text_ref,
                                   "cls", STEPS, c_star=self.c_star)
        rel, _ = self._rel_err(res)
        self.assertLess(rel, 0.05)

    def test_cls_target_requires_c_star(self):
        with self.assertRaises(ValueError):
            integrated_gradients(self.model, self.t, "audio", self.text_ref,
                                 "cls", STEPS, c_star=None)

    def test_no_param_grad_accumulation(self):
        integrated_gradients(self.model, self.t, "audio", self.text_ref,
                             "regression", 8)
        for p in self.model.parameters():
            self.assertIsNone(p.grad, "autograd.grad 在参数上累积了梯度")

    def test_ig_sum_equals_element_sum(self):
        res = integrated_gradients(self.model, self.t, "vision", self.text_ref,
                                   "regression", 8)
        self.assertAlmostEqual(res["ig_sum"], float(np.sum(res["ig"])), places=5)


class TestFrameImportance(unittest.TestCase):
    def test_normalized_and_topk(self):
        ig = np.zeros((1, 500, 74))
        ig[0, 10, 0] = 0.5
        ig[0, 11, 3] = 0.3
        ig[0, 400, 0] = 99.0          # 无效帧（valid_len=200），应被置零
        d, top5, argmax_f, status = frame_importance(ig, 200, 1e-10)
        self.assertEqual(status, "ok")
        self.assertAlmostEqual(d.sum(), 1.0, places=12)
        self.assertEqual(argmax_f, 10)
        self.assertGreater(top5, 0.7)  # 质量集中于前两帧
        self.assertEqual(d[400], 0.0)

    def test_insufficient(self):
        ig = np.zeros((1, 500, 74))
        d, top5, argmax_f, status = frame_importance(ig, 200, 1e-10)
        self.assertEqual(status, "insufficient")
        self.assertEqual(top5, 0.0)
        self.assertEqual(argmax_f, -1)
        self.assertTrue(np.all(d == 0.0))


if __name__ == "__main__":
    unittest.main(verbosity=2)
