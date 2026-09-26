"""Phase E（E_textmask 前置）：把文本 attention mask 物化进缓存，供 MOSEIDataset 读取。

数据来源：T0 Mapping Audit 已从原始 pkl 的 `text_bert[:,1,:]`（= attention mask，1=有效）
提取并落盘 `outputs/text_evidence_v1/T0_extract_{split}.npz`；本脚本按 id 与
`data/cache/{split}/meta.npz` 对齐后写 `data/cache/{split}/text_mask.npy`（N,50）bool。

工程边界（只增不改）：
  - 只新增 `text_mask.npy` 这一个文件；不触碰 text/audio/vision/meta 任何既有产物；
  - 不改 default.yaml、不改 E0 checkpoint、不改任何解释产物；
  - 幂等：重复运行写出同一内容（同源同序）。
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.utils import get_logger

EXP_DIR = Path(__file__).parent
ROOT = EXP_DIR.parents[1]  # problem3/
SPLITS = ("train", "valid", "test")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(EXP_DIR / "configs" / "default.yaml"))
    ap.add_argument("--extract-dir", default=str(EXP_DIR / "outputs" / "text_evidence_v1"))
    args = ap.parse_args()

    import yaml
    cache_dir = ROOT / (yaml.safe_load(open(args.config, encoding="utf-8"))["data"]["cache_dir"])
    log = get_logger("make_text_mask")
    log.info("cache_dir=%s", cache_dir)

    for split in SPLITS:
        src = Path(args.extract_dir) / f"T0_extract_{split}.npz"
        dst_dir = cache_dir / split
        if not src.exists():
            log.warning("[%s] 缺少 %s，跳过", split, src)
            continue
        with np.load(src, allow_pickle=False) as e:
            ext_ids = [str(s) for s in e["ids"]]
            attn = e["attn_mask"].astype(bool)
        with np.load(dst_dir / "meta.npz", allow_pickle=False) as z:
            cache_ids = [str(s) for s in z["ids"]]
        assert len(ext_ids) == len(set(ext_ids)), f"[{split}] T0_extract ids 重复"
        m = {s: attn[i] for i, s in enumerate(ext_ids)}
        missing = [s for s in cache_ids if s not in m]
        assert not missing, f"[{split}] {len(missing)} 个缓存 id 在 T0_extract 中缺失，如 {missing[:3]}"
        out = np.stack([m[s] for s in cache_ids])  # (N, 50) 按缓存 id 顺序
        np.save(dst_dir / "text_mask.npy", out)
        lt = out.sum(axis=1)
        log.info("[%s] n=%d 已写 text_mask.npy | L_t min/med/max=%d/%.0f/%d | PAD 行占比 %.1f%%",
                 split, len(cache_ids), lt.min(), np.median(lt), lt.max(),
                 100 * float((~out).mean()))
    log.info("完成（只新增 text_mask.npy，未改动其他产物）")


if __name__ == "__main__":
    main()
