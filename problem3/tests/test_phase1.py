"""CPU regression checks. Run from problem3 with python -m unittest tests.test_phase1."""
import logging
import pickle
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import default_collate

from src.config import ModelConfig
from src.dataset import MOSEIDataset, load_unlabeled_sample
from src.runs import check_model_config
from experiments.baseline_cross_attn.attribution import attribution_forward, integrated_gradients
from experiments.baseline_cross_attn import evaluate, explain
from experiments.baseline_cross_attn.models.model import MultimodalEmotionNet


class TextMaskTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        self.cfg = ModelConfig(text_dim=4, audio_dim=2, vision_dim=3, text_len=5,
                               audio_len=8, vision_len=8, d_model=8, nhead=2,
                               enc_layers=1, use_text_mask=True)
        self.model = MultimodalEmotionNet(self.cfg).eval()
        self.item = dict(id="clip", raw_text="text", label=0.2, cls_label=2,
                         text=torch.randn(5, 4), audio=torch.randn(8, 2), vision=torch.randn(8, 3),
                         text_mask=torch.tensor([True, False, True, False, False]),
                         audio_mask=torch.ones(8, dtype=torch.bool),
                         vision_mask=torch.ones(8, dtype=torch.bool))

    def test_predictions_diagnostics_and_saliency(self):
        expected = None
        for pad in (0., 100.):
            sample = self.item
            sample["text"][~sample["text_mask"]] = pad
            loader = [default_collate([sample])]
            pred, _, logits, _ = evaluate.predict_split(self.model, loader, "cpu")
            rows = explain.collect_labeled(self.model, loader, "cpu", logging.getLogger())
            row, maps = explain.explain_one(self.model, sample, "cpu", 1., 1e-10)
            self.assertAlmostEqual(maps["pred"], float(pred[0]), places=6)
            self.assertEqual(rows[0]["pred"], round(float(pred[0]), 4))
            self.assertEqual(rows[0]["cls_pred_idx"], int(logits[0].argmax()))
            self.assertEqual(set(row["text_token_top3"].split("|")), {"0", "2"})
            actual = (pred, logits, maps["sal_a"], maps["sal_v"], maps["A_a"], maps["A_v"])
            if expected is not None:
                for a, b in zip(actual, expected):
                    np.testing.assert_allclose(a, b, atol=1e-6)
            expected = actual

    def test_attribution_uses_same_mask(self):
        batch = default_collate([self.item])
        ref = np.zeros((5, 4), dtype=np.float32)
        pred = evaluate.predict_split(self.model, [batch], "cpu")[0][0]
        row = attribution_forward(self.model, batch, "cpu", ref, 1e-12)[0]
        self.assertEqual(row["pred"], round(float(pred), 6))
        ig = integrated_gradients(self.model, batch, "audio", ref, "regression", steps=2)
        self.assertAlmostEqual(ig["f_x"], float(pred), places=6)

    def test_checkpoint_compatibility(self):
        from dataclasses import asdict
        check_model_config({"config_path": "legacy.yaml"}, self.cfg)
        ckpt = {"config_snapshot": {"model": asdict(self.cfg)}}
        check_model_config(ckpt, self.cfg)
        self.cfg.use_text_mask = False
        with self.assertRaisesRegex(ValueError, "use_text_mask"):
            check_model_config(ckpt, self.cfg)

    def test_default_ignores_text_mask(self):
        self.cfg.use_text_mask = False
        x = default_collate([self.item])
        args = [x[k] for k in ("text", "audio", "vision", "audio_mask", "vision_mask")]
        a, b = self.model(*args), self.model(*args, text_mask=x["text_mask"])
        for i in (0, 1):
            self.assertTrue(torch.equal(a[i], b[i]))

    def test_reverse_masks_text_keys(self):
        self.cfg.use_reverse_cross = True
        model = MultimodalEmotionNet(self.cfg).eval()
        x = default_collate([self.item])
        args = [x[k] for k in ("text", "audio", "vision", "audio_mask", "vision_mask")]
        with self.assertRaises(ValueError):
            model(*args)
        _, _, ex = model(*args, text_mask=x["text_mask"])
        self.assertEqual(ex["attn_t2a"][..., ~self.item["text_mask"]].count_nonzero(), 0)

    def test_missing_or_invalid_mask_fails_only_in_strict_mode(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for split in ("train", "valid", "test"):
                d = root / split
                d.mkdir()
                np.savez(d / "meta.npz", ids=["a"], labels=[0.], cls_labels=[1],
                         audio_lengths=[8], vision_lengths=[8], seq_lens=[5, 8, 8])
                self.assertIsNone(MOSEIDataset(root, split).text_masks)
                with self.assertRaises(FileNotFoundError):
                    MOSEIDataset(root, split, require_text_mask=True)
                for invalid in ([[1, 0]], [[0]*5], [[2]*5], [[1]*5]*2):
                    np.save(d / "text_mask.npy", invalid)
                    with self.assertRaises(ValueError):
                        MOSEIDataset(root, split, require_text_mask=True)
                np.save(d / "text_mask.npy", [[1, 0, 1, 0, 0]])
                MOSEIDataset(root, split, require_text_mask=True)

    def test_unlabeled_mask(self):
        with tempfile.TemporaryDirectory() as temp:
            stats, path = Path(temp) / "stats.npz", Path(temp) / "sample.pkl"
            np.savez(stats, audio_mean=0., audio_std=1., vision_mean=0., vision_std=1.)
            sample = {k: self.item[k].numpy() for k in ("audio", "vision", "text")}
            sample["id"] = "clip"
            path.write_bytes(pickle.dumps(sample))
            self.assertTrue(load_unlabeled_sample(path, stats)["text_mask"].all())
            with self.assertRaises(ValueError):
                load_unlabeled_sample(path, stats, require_text_mask=True)
            sample["text_bert"] = np.zeros((3, 5))
            sample["text_bert"][1] = self.item["text_mask"].numpy()
            path.write_bytes(pickle.dumps(sample))
            loaded = load_unlabeled_sample(path, stats, require_text_mask=True)
            self.assertTrue(torch.equal(loaded["text_mask"], self.item["text_mask"]))
