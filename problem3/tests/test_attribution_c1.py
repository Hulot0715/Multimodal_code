"""C1a 单元测试：attribution.py 核心算子（不依赖 checkpoint / 大数据，CPU 即可）。

覆盖（执行方案 §5–§7 + 修订 1/3/4/5）：
- normalize_contribution：严格归一化（修订 3）与 degenerate 路径；
- pick_main：argmax + tie 检测（修订 4）；
- classification_target：logit margin 数值与 c* 固定语义（修订 5）；
- make_modality_reference：text=train 均值广播、audio/vision=0（修订 1）；
- attribution_forward 端到端：Σ C≈1 或 degenerate、mask 逐位不变（红线 C1.2）、
  无 NaN、tie/degenerate 不产生 main modality。

运行（problem3/ 目录下）：
    python -m unittest tests.test_attribution_c1 -v
"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # problem3/ 为根

import numpy as np
import torch

from experiments.baseline_cross_attn.attribution import (
    MODALITIES, attribution_forward, classification_target,
    make_modality_reference, normalize_contribution, per_sample_spearman, pick_main)
from experiments.baseline_cross_attn.models.model import MultimodalEmotionNet
from src.config import ModelConfig
from src.utils import set_seed


def make_batch(B: int = 4, seed: int = 0) -> dict:
    g = torch.Generator().manual_seed(seed)
    lengths_a = torch.randint(80, 400, (B,), generator=g)
    lengths_v = torch.randint(80, 400, (B,), generator=g)
    return {
        "id": [f"test_{i}" for i in range(B)],
        "label": torch.randn(B, generator=g).clamp(-3, 3),
        "cls_label": torch.randint(0, 3, (B,), generator=g),
        "text": torch.randn(B, 50, 768, generator=g),
        "audio": torch.randn(B, 500, 74, generator=g),
        "vision": torch.randn(B, 500, 35, generator=g),
        "audio_mask": torch.arange(500)[None, :] < lengths_a[:, None],
        "vision_mask": torch.arange(500)[None, :] < lengths_v[:, None],
    }


def make_model(seed: int = 42) -> MultimodalEmotionNet:
    set_seed(seed)
    m = MultimodalEmotionNet(ModelConfig())
    m.eval()
    return m


class TestNormalizeContribution(unittest.TestCase):
    def test_ok_strict_division(self):
        # 修订 3：Σ|Δ| > eps 时严格除以 Σ|Δ|，分母不加 eps
        deltas = {"text": 0.2, "audio": -0.6, "vision": 0.2}
        c, status = normalize_contribution(deltas, eps=1e-12)
        self.assertEqual(status, "ok")
        self.assertAlmostEqual(sum(c.values()), 1.0, places=12)
        self.assertAlmostEqual(c["audio"], 0.6 / 1.0, places=12)
        self.assertAlmostEqual(c["text"], c["vision"], places=12)

    def test_degenerate_all_zero(self):
        c, status = normalize_contribution({m: 0.0 for m in MODALITIES}, eps=1e-12)
        self.assertEqual(status, "degenerate")
        self.assertTrue(all(v == 0.0 for v in c.values()))
        # 微小但低于 eps 的扰动同样 degenerate
        c2, s2 = normalize_contribution({m: 1e-14 for m in MODALITIES}, eps=1e-12)
        self.assertEqual(s2, "degenerate")
        self.assertTrue(all(v == 0.0 for v in c2.values()))


class TestPickMain(unittest.TestCase):
    def test_unique_max(self):
        main, tie = pick_main({"text": 0.1, "audio": 0.5, "vision": 0.4})
        self.assertEqual((main, tie), ("audio", False))

    def test_tie_detected(self):
        main, tie = pick_main({"text": 0.5, "audio": 0.5, "vision": 0.0})
        self.assertEqual((main, tie), ("", True))
        # 全零（degenerate 输入）也判 tie
        main2, tie2 = pick_main({m: 0.0 for m in MODALITIES})
        self.assertEqual((main2, tie2), ("", True))


class TestClassificationTarget(unittest.TestCase):
    def test_margin_values(self):
        logits = torch.tensor([[3.0, 1.0, -2.0],   # c*=0, margin=3-1=2
                               [0.5, 4.0, 1.0],    # c*=1, margin=4-1=3
                               [-1.0, 0.0, 5.0]])  # c*=2, margin=5-0=5
        c_star = logits.argmax(dim=1)
        g = classification_target(logits, c_star)
        self.assertTrue(torch.allclose(g, torch.tensor([2.0, 3.0, 5.0])))

    def test_c_star_fixed_semantics(self):
        # c* 必须来自原始输入；扰动后 logits 完全不同也仍用原 c* 计算 margin
        logits0 = torch.tensor([[3.0, 1.0, -2.0]])
        logits_p = torch.tensor([[-5.0, 2.0, 9.0]])   # 扰动后 argmax 变成 2
        c_star = logits0.argmax(dim=1)
        g0 = classification_target(logits0, c_star)
        g_p = classification_target(logits_p, c_star)
        self.assertAlmostEqual(float(g0), 2.0)
        self.assertAlmostEqual(float(g_p), -5.0 - 9.0)   # o_0 - max(o_1,o_2)


class TestReference(unittest.TestCase):
    def test_text_ref_broadcast_and_zeros(self):
        batch = make_batch()
        text_ref = np.full((50, 768), 0.25, dtype=np.float32)
        r_text = make_modality_reference(batch["text"], "text", text_ref)
        self.assertEqual(tuple(r_text.shape), (4, 50, 768))
        self.assertTrue(torch.allclose(r_text, torch.full_like(r_text, 0.25)))
        r_audio = make_modality_reference(batch["audio"], "audio", text_ref)
        self.assertTrue(torch.all(r_audio == 0))
        self.assertEqual(tuple(r_audio.shape), (4, 500, 74))
        # text 缺 reference 必须报错（修订 1）
        with self.assertRaises(ValueError):
            make_modality_reference(batch["text"], "text", None)


class TestEndToEnd(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = make_model()
        cls.batch = make_batch()
        cls.text_ref = np.random.default_rng(7).normal(
            size=(50, 768)).astype(np.float32)
        cls.rows = attribution_forward(cls.model, cls.batch, "cpu", cls.text_ref, 1e-12)

    def test_row_count_and_no_nan(self):
        self.assertEqual(len(self.rows), 4)
        for r in self.rows:
            for k in ("pred", "contrib_reg_text", "contrib_cls_audio", "p_max"):
                self.assertFalse(np.isnan(float(r[k])), f"{k} 含 NaN")

    def test_contribution_sums_to_one_or_degenerate(self):
        for r in self.rows:
            for st, pref in (("status_reg", "contrib_reg"), ("status_cls", "contrib_cls")):
                vals = [r[f"{pref}_{m}"] for m in MODALITIES]
                if r[st] == "ok":
                    # 行内数值按 6 位小数舍入，ΣC 与 1 的偏差上限 ≈ 3×5e-7，
                    # 内部严格归一化已由 test_ok_strict_division 精确覆盖
                    self.assertAlmostEqual(sum(vals), 1.0, delta=2e-6,
                                           msg=f"{st}=ok 但 ΣC={sum(vals)}")
                else:
                    self.assertTrue(all(v == 0.0 for v in vals))
                    self.assertEqual(r[f"main_contributing_modality_{pref.split('_')[1]}"], "")

    def test_mask_unchanged_redline(self):
        # 红线 C1.2：扰动只替换特征张量，mask 逐位保持原样（前后比较整批输入）
        am_before = self.batch["audio_mask"].clone()
        vm_before = self.batch["vision_mask"].clone()
        attribution_forward(self.model, self.batch, "cpu", self.text_ref, 1e-12)
        self.assertTrue(torch.equal(self.batch["audio_mask"], am_before))
        self.assertTrue(torch.equal(self.batch["vision_mask"], vm_before))

    def test_degenerate_or_tie_have_no_main_and_invalid(self):
        for r in self.rows:
            for pref in ("reg", "cls"):
                if r[f"status_{pref}"] == "degenerate" or r[f"tie_{pref}"] or r["tie_w"]:
                    self.assertEqual(r[f"main_contributing_modality_{pref}"], "")
                    self.assertEqual(r[f"valid_{pref}"], 0)
                    self.assertEqual(r[f"spearman_{pref}"], "")

    def test_spearman_sanity(self):
        w = np.array([0.5, 0.3, 0.2])
        self.assertAlmostEqual(per_sample_spearman(w, np.array([0.5, 0.3, 0.2])), 1.0)
        self.assertAlmostEqual(per_sample_spearman(w, np.array([0.2, 0.3, 0.5])), -1.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
