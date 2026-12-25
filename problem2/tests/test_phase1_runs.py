"""From problem2: python -m unittest discover -s tests -p test_phase1_runs.py"""
import csv
import json
import logging
import os
import pickle
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
import yaml

from src import evaluate, train
from src.config import load_config
from src.dataset import clear_pkl_cache
from src.models.model import MRNet, MRNetConfig


class IsolatedRunsTest(unittest.TestCase):
    def test_f2_definition(self):
        cfg = load_config(train.ROOT / "configs" / "f2_mask_only.yaml")
        self.assertEqual(set(asdict(cfg.model).values()), {False})
        self.assertEqual((cfg.mask.mask_prob, cfg.train.lambda_rec), (0.5, 0.2))
        fusion = MRNet(MRNetConfig(**asdict(cfg.model))).fusion.eval()
        self.assertFalse(fusion.use_availability)
        self.assertFalse(fusion.hard_mask)
        zs = [torch.randn(3, 128) for _ in range(3)]
        _, weights, _ = fusion(zs, torch.ones(3, 3, dtype=torch.bool),
                               torch.ones(3, 3), torch.ones(3))
        torch.testing.assert_close(weights, fusion.gate(torch.cat(zs, -1)).softmax(-1))

    def test_archives_untouched_on_repeat(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.addCleanup(os.chdir, Path.cwd())
        self.addCleanup(clear_pkl_cache)
        root = Path(temp.name)
        outputs = root / "outputs"
        old = outputs / "f2"
        (old / "checkpoints").mkdir(parents=True)
        (root / "results").mkdir()
        for path in (old / "predictions.csv", old / "valid_metrics.json",
                     root / "results" / "leaderboard.csv"):
            path.write_bytes(b"archive")
        torch.manual_seed(123)
        model_cfg = MRNetConfig(text_dim=4, audio_dim=2, vision_dim=3, d_model=8,
                                nhead=2, enc_layers=1, recon_hidden=8)
        torch.save(dict(model_config=asdict(model_cfg), model_state=MRNet(model_cfg).state_dict(),
                        epoch=1, config_snapshot={"seed": 7}, valid_metrics={"MAE": 0.5}),
                   old / "checkpoints" / "best.pt")
        frozen = {p: p.read_bytes() for p in root.rglob("*") if p.is_file()}
        rng = np.random.default_rng(123)
        split = dict(id=["a", "b", "c"], text_bert=np.ones((3, 3, 50), dtype=np.int64),
                     classification_labels=[0, 1, 2], regression_labels=[-1., 0., 1.])
        for mod, dim in (("text", 4), ("audio", 2), ("vision", 3)):
            split[mod] = rng.normal(size=(3, 50, dim)).astype(np.float32)
        (root / "clean.pkl").write_bytes(pickle.dumps({"train": split, "valid": split}))
        split["audio"][:, 2:5] = 0
        (root / "masked.pkl").write_bytes(pickle.dumps({"valid": split}))
        (root / "static.csv").write_text(
            "split,sample_index,id,valid_len,missing_modalities,num_missing_modalities,"
            "start,end_exclusive,missing_len,missing_rate,position_category\n" +
            "".join(f"valid,{i},{sid},50,audio,1,2,5,3,0.06,front\n"
                    for i, sid in enumerate(split["id"])), encoding="utf-8")
        cfg = root / "test.yaml"
        with patch.object(evaluate, "ROOT", root), patch.object(train, "ROOT", root), \
                patch.object(evaluate, "get_logger", return_value=logging.getLogger("test")):
            with self.assertRaises(FileExistsError):
                train.reserve_run_dir("f2", False)
            train.reserve_run_dir("f2", True)
            with self.assertRaises(FileExistsError):
                train.reserve_run_dir("f2", True)
            for source, seed in (("static", 42), ("online", 42), ("online", 123)):
                cfg.write_text(yaml.safe_dump(dict(seed=seed, data=dict(
                    pkl_path="clean.pkl", static_mask_pkl="masked.pkl", static_mask_csv="static.csv"),
                    train=dict(lambda_con=0.0))), encoding="utf-8")
                self.assertEqual(evaluate.main(["--config", str(cfg), "--run-name", "f2",
                                                "--device", "cpu", "--mask-source", source,
                                                "--splits", "valid"]), 0)
        for path, content in frozen.items():
            self.assertEqual(path.read_bytes(), content)
        runs = list((outputs / "runs").iterdir())
        self.assertEqual(len(runs), 3)
        online = []
        for run in runs:
            with (run / "leaderboard.csv").open(encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 2)
            row = rows[1]
            self.assertEqual((row["run_id"], row["seed"], row["eval_mask_seed"]), (run.name, "7", "42"))
            metrics = json.loads((run / "valid_metrics.json").read_text(encoding="utf-8"))
            self.assertEqual(metrics["valid/masked"]["q_md5"], row["q_md5"])
            if row["mask_source"] == "online":
                online.append(row["q_md5"])
        self.assertEqual(len(online), 2)
        self.assertEqual(online[0], online[1])
