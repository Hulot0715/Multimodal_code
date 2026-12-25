"""MOSEIDataset：加载 preprocess.py 生成的标准化缓存（data/cache/{split}/）。

缓存布局：text.npy / audio.npy / vision.npy 为大数组（.npy 格式支持真正的 mmap），
meta.npz 存放 ids / lengths / labels 小数组。标签已在 preprocess 阶段按 pkl 的 id
（格式 "{video_id}$_${clip_id}"）与 label.xlsx 的 (video_id, clip_id, mode) 对齐。

mask 约定：audio_mask / vision_mask 为 True=有效帧；
传给 PyTorch 注意力（src_key_padding_mask / key_padding_mask）时需取反 ~mask。
"""
import pickle
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from .utils import lengths_to_mask

AUDIO_LEN, VISION_LEN = 500, 500
BIG_ARRAYS = ("text", "audio", "vision")


def model_inputs(data: dict, device, *, single: bool = False) -> dict:
    """训练、评测、解释统一传入全部模态和掩码。单样本补 batch 维。"""
    keys = ("text", "audio", "vision", "audio_mask", "vision_mask", "text_mask")
    return {k: (data[k].unsqueeze(0) if single else data[k]).to(device) for k in keys}


def _validate_text_mask(mask, shape, source):
    if (mask is None or mask.shape != shape or not np.isin(mask, [0, 1]).all()
            or not mask.any(axis=-1).all()):
        raise ValueError(f"{source}: 需要形状 {shape} 的二值 text_mask，每行至少一个有效 token")


class MOSEIDataset(Dataset):
    """从缓存目录读取指定 split（train/valid/test）。

    大数组以 mmap 方式按行读取（不常驻内存）；mmap 文件句柄无法 pickle 给
    Windows spawn 的 DataLoader worker，因此延迟到各进程内首次访问时再打开。
    """

    def __init__(self, cache_dir: str | Path, split: str, *, require_text_mask: bool = False):
        self._dir = Path(cache_dir) / split
        if not (self._dir / "meta.npz").exists():
            raise FileNotFoundError(f"缓存不存在: {self._dir}，请先运行 python -m src.preprocess")
        with np.load(self._dir / "meta.npz", allow_pickle=False) as z:
            self.ids = [str(s) for s in z["ids"]]
            # 原始转写文本：供 explain.py 回溯「关键证据 → 文本片段」（赛题问题3要求）
            self.raw_texts = [str(t) for t in z["raw_text"]] if "raw_text" in z.files else None
            self.labels = z["labels"]
            self.cls_labels = z["cls_labels"]
            # 序列长度取自缓存（unaligned=(50,500,500) / aligned=(50,50,50)），不硬编码
            seq = z["seq_lens"] if "seq_lens" in z.files else np.asarray([50, AUDIO_LEN, VISION_LEN])
            self.seq_len = {"text": int(seq[0]), "audio": int(seq[1]), "vision": int(seq[2])}
            self.audio_masks = lengths_to_mask(z["audio_lengths"], self.seq_len["audio"])   # True=有效帧
            self.vision_masks = lengths_to_mask(z["vision_lengths"], self.seq_len["vision"])
        # Phase E（E_textmask）：文本 attention mask（True=有效），由 make_text_mask.py 从 pkl
        # 的 text_bert[:,1,:] 写入；缺失时退化为全 True（等价于「无 text mask」，E0 不受影响）。
        tm_path = self._dir / "text_mask.npy"
        self.text_masks = np.load(tm_path) if tm_path.exists() else None
        self.n = len(self.ids)
        if require_text_mask:
            if self.text_masks is None:
                raise FileNotFoundError(f"缺少 {tm_path}，请先运行 make_text_mask.py")
            _validate_text_mask(self.text_masks, (self.n, self.seq_len["text"]), tm_path)
        self._mmap = None  # 各进程内惰性打开

    def _arrays(self, name: str) -> np.ndarray:
        if self._mmap is None:
            self._mmap = {k: np.load(self._dir / f"{k}.npy", mmap_mode="r") for k in BIG_ARRAYS}
        return self._mmap[name]

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, i: int) -> dict:
        if self.text_masks is not None:
            text_mask = torch.from_numpy(self.text_masks[i].astype(bool))
        else:
            text_mask = torch.ones(self.seq_len["text"], dtype=torch.bool)
        return {
            "id": self.ids[i],
            "text": torch.from_numpy(self._arrays("text")[i].copy()),     # (50, 768) float32
            "audio": torch.from_numpy(self._arrays("audio")[i].copy()),   # (500, 74) float32，已标准化
            "vision": torch.from_numpy(self._arrays("vision")[i].copy()), # (500, 35) float32，已标准化
            "audio_mask": torch.from_numpy(self.audio_masks[i]),          # True=有效帧
            "vision_mask": torch.from_numpy(self.vision_masks[i]),
            "text_mask": text_mask,                                       # True=有效 token（E_textmask 用）
            "label": np.float32(self.labels[i]),                          # 回归标签 [-3,3]
            "cls_label": np.int64(self.cls_labels[i]),                    # 0/1/2
        }


def _text_mask_from_bert(tb, seq_len: int) -> "np.ndarray | None":
    """从 pkl 的 text_bert 取 attention mask（通道 1）。text_bert 结构为 (N,3,L) 或 (3,L)；
    通道轴是「3」所在的那一维，不做位置假设。无法识别结构时返回 None。"""
    tb = np.asarray(tb)
    if tb.ndim == 2:
        tb = tb[None]
    if tb.ndim != 3:
        return None
    if tb.shape[1] == 3:
        mask = tb[:, 1, :]
    elif tb.shape[2] == 3:
        mask = tb.transpose(0, 2, 1)[:, 1, :]
    else:
        return None
    return mask[0] if mask.shape == (1, seq_len) else None


def load_unlabeled_sample(path: str | Path, stats_path: str | Path, *,
                          require_text_mask: bool = False) -> dict:
    """加载 data/test/未对齐版本/*.pkl 单样本（无标签），用训练统计量标准化。

    返回与 MOSEIDataset.__getitem__ 同构的 dict（无 label / cls_label）。
    """
    with open(path, "rb") as f:
        d = pickle.load(f)
    stats = np.load(stats_path)
    audio = d["audio"].astype(np.float32)
    vision = d["vision"].astype(np.float32)
    # aligned 版本无 lengths 字段：全部帧有效
    al = int(d["audio_lengths"]) if "audio_lengths" in d else audio.shape[0]
    vl = int(d["vision_lengths"]) if "vision_lengths" in d else vision.shape[0]
    audio = (audio - stats["audio_mean"]) / stats["audio_std"]
    vision = (vision - stats["vision_mean"]) / stats["vision_std"]
    # mask 长度按样本实际序列长（自动适配 aligned 50 / unaligned 500）
    am = lengths_to_mask([al], d["audio"].shape[0])[0]
    vm = lengths_to_mask([vl], d["vision"].shape[0])[0]
    audio[~am] = 0.0   # 标准化后重新将填充帧置零
    vision[~vm] = 0.0
    text = d["text"].astype(np.float32)
    tm = _text_mask_from_bert(d["text_bert"], text.shape[0]) if "text_bert" in d else None
    if require_text_mask:
        _validate_text_mask(tm, (text.shape[0],), path)
    return {
        "id": str(d["id"]),
        "raw_text": str(d.get("raw_text", "")),
        "text": torch.from_numpy(text),
        "audio": torch.from_numpy(audio),
        "vision": torch.from_numpy(vision),
        "audio_mask": torch.from_numpy(am),
        "vision_mask": torch.from_numpy(vm),
        # text_bert 缺失时退化为全 True（等价无 text mask），与 MOSEIDataset 口径一致
        "text_mask": torch.from_numpy(tm.astype(bool)) if tm is not None
        else torch.ones(text.shape[0], dtype=torch.bool),
    }
