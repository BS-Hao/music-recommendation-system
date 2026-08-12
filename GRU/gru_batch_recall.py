#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
GRU 批量召回：加载 best_model.pt，一次生成 train / val / test 三份候选文件。

默认目录结构
------------
benteng-song/
├── data/
│   ├── IVI_data_music/all_users_music_history.csv
│   └── recall_and_candicate_pool/gru_recall/best_model.pt
└── GRU/
    ├── train_gru.py
    └── gru_batch_recall.py

直接运行
--------
python gru_batch_recall.py

输出
----
data/recall_and_candicate_pool/gru_recall/
├── gru_recall_train.csv
├── gru_recall_val.csv
├── gru_recall_test.csv
└── gru_recall_metrics.json

注意
----
- 本脚本不会重新训练模型，只进行离线批量推理。
- 默认候选池沿用 checkpoint 中保存的 user_seen_items，与原 GRU seen-item 评估口径一致。
- 每个样本的上下文严格只取目标时刻之前最多 max_seq_len 条记录。
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
import json
import math
import os
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

# 在导入 torch 前设置默认可见显卡。多卡机器可在运行前设置环境变量覆盖。
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset


# ============================================================
# 1. 相对路径
# ============================================================

SCRIPT_DIR = Path(__file__).resolve().parent
if (SCRIPT_DIR / "data").exists():
    PROJECT_ROOT = SCRIPT_DIR
elif (SCRIPT_DIR.parent / "data").exists():
    PROJECT_ROOT = SCRIPT_DIR.parent
else:
    PROJECT_ROOT = SCRIPT_DIR.parent

DATA_DIR = PROJECT_ROOT / "data"
DEFAULT_OUTPUT_DIR = DATA_DIR / "recall_and_candicate_pool" / "gru_recall"
DEFAULT_CHECKPOINT = DEFAULT_OUTPUT_DIR / "best_model.pt"

OUTPUT_COLUMNS = [
    "sample_id",
    "split",
    "user_id",
    "target_position",
    "target_history_id",
    "target_time",
    "rank",
    "item_id",
    "style_tag",
    "mood_tag",
    "recall_source",
    "gru_score",
    "gru_item_log_prob",
    "gru_style_log_prob",
    "gru_mood_log_prob",
    "gru_combo_log_prob",
    "context_event_count",
    "candidate_pool_size",
    "seen_before_target",
    "true_item_id",
    "true_style_tag",
    "true_mood_tag",
    "joint_label",
    "exact_item_label",
]

REQUIRED_COLUMNS = {
    "user_id",
    "history_id",
    "start_time",
    "item_id",
    "style_tag",
    "mood_tag",
    "played_seconds",
    "play_ratio",
}


# ============================================================
# 2. 参数与工具
# ============================================================

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate GRU batch recall candidates.")
    parser.add_argument("--checkpoint", default=str(DEFAULT_CHECKPOINT))
    parser.add_argument("--history-data", default="", help="历史 CSV、目录或 ZIP；为空时自动查找。")
    parser.add_argument("--train-gru", default="", help="train_gru.py 路径；为空时自动查找。")
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--top-k", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda", "mps"])
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--splits", default="train,val,test")
    parser.add_argument("--max-samples-per-split", type=int, default=0)
    parser.add_argument("--flush-rows", type=int, default=100_000)
    return parser.parse_args()


def parse_splits(text: str) -> Tuple[str, ...]:
    values = tuple(part.strip().lower() for part in text.split(",") if part.strip())
    allowed = {"train", "val", "test"}
    if not values:
        raise ValueError("--splits 不能为空。")
    unknown = sorted(set(values) - allowed)
    if unknown:
        raise ValueError(f"未知 split：{unknown}")
    return tuple(dict.fromkeys(values))


def choose_device(name: str) -> torch.device:
    if name == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("请求 CUDA，但当前 PyTorch 无法访问 NVIDIA GPU。")
    if name == "mps" and not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()):
        raise RuntimeError("请求 MPS，但当前环境不可用。")
    return torch.device(name)


def locate_train_gru(explicit: str = "") -> Path:
    if explicit:
        path = Path(explicit).expanduser().resolve()
        if not path.exists():
            raise FileNotFoundError(f"train_gru.py 不存在：{path}")
        return path
    candidates = [
        SCRIPT_DIR / "train_gru.py",
        PROJECT_ROOT / "GRU" / "train_gru.py",
        PROJECT_ROOT / "gru" / "train_gru.py",
    ]
    for path in candidates:
        if path.exists():
            return path.resolve()
    matches = sorted(
        [p for p in PROJECT_ROOT.rglob("train_gru.py") if "site-packages" not in str(p)],
        key=lambda p: (len(p.parts), str(p)),
    )
    if matches:
        return matches[0].resolve()
    raise FileNotFoundError("没有找到 train_gru.py。请通过 --train-gru 显式指定。")


def load_train_gru_module(path: Path):
    spec = importlib.util.spec_from_file_location("train_gru_for_batch_recall", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"无法加载：{path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def first_existing(paths: Sequence[Path]) -> Optional[Path]:
    for path in paths:
        if path.exists():
            return path.resolve()
    return None


def discover_history_source(data_dir: Path) -> Path:
    preferred = [
        data_dir / "all_users_music_history.csv",
        data_dir / "IVI_data_music" / "all_users_music_history.csv",
        data_dir / "IVI_14Users_MusicOnly_LabeledHistory.zip",
        data_dir / "IVI_14Users_LabeledHistory.zip",
        data_dir / "IVI_14Users_PlayHistory.zip",
    ]
    found = first_existing(preferred)
    if found is not None:
        return found
    merged = sorted(data_dir.rglob("all_users_music_history.csv"), key=lambda p: (len(p.parts), str(p)))
    if merged:
        return merged[0].resolve()
    zips = sorted([p for p in data_dir.rglob("*.zip") if "history" in p.name.lower()], key=lambda p: (len(p.parts), str(p)))
    if zips:
        return zips[0].resolve()
    raise FileNotFoundError(f"在 {data_dir} 下没有找到播放历史。")


def read_csv_robust(source) -> pd.DataFrame:
    try:
        return pd.read_csv(source, encoding="utf-8-sig")
    except UnicodeDecodeError:
        return pd.read_csv(source, encoding="utf-8")


def load_history(source: Path) -> pd.DataFrame:
    source = source.expanduser().resolve()
    if source.is_file() and source.suffix.lower() == ".csv":
        df = read_csv_robust(source)
    elif source.is_file() and source.suffix.lower() == ".zip":
        with zipfile.ZipFile(source) as zf:
            names = [n for n in zf.namelist() if n.lower().endswith(".csv")]
            preferred = [n for n in names if n.lower().endswith("all_users_music_history.csv")]
            if not preferred:
                preferred = [n for n in names if "all_users" in n.lower()]
            if not preferred:
                raise FileNotFoundError(f"ZIP 中没有找到合并历史 CSV：{source}")
            with zf.open(sorted(preferred, key=len)[0]) as fp:
                df = read_csv_robust(fp)
    elif source.is_dir():
        merged = sorted(source.rglob("all_users_music_history.csv"))
        if not merged:
            raise FileNotFoundError(f"目录中没有找到 all_users_music_history.csv：{source}")
        df = read_csv_robust(merged[0])
    else:
        raise FileNotFoundError(f"历史数据不存在：{source}")

    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(f"历史数据缺少字段：{sorted(missing)}")
    df = df.copy()
    df["start_time"] = pd.to_datetime(df["start_time"], errors="coerce")
    for col in ("user_id", "history_id", "item_id", "played_seconds", "play_ratio"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["user_id", "history_id", "start_time", "item_id", "style_tag", "mood_tag", "played_seconds", "play_ratio"]).copy()
    df["user_id"] = df["user_id"].astype(np.int64)
    df["history_id"] = df["history_id"].astype(np.int64)
    df["item_id"] = df["item_id"].astype(np.int64)
    df["style_tag"] = df["style_tag"].astype(str).str.strip()
    df["mood_tag"] = df["mood_tag"].astype(str).str.strip()
    return df.sort_values(["user_id", "start_time", "history_id"], kind="stable").reset_index(drop=True)


def filter_history(df: pd.DataFrame, train_cfg: Mapping[str, object]) -> pd.DataFrame:
    min_seconds = float(train_cfg.get("min_played_seconds", 15.0))
    min_ratio = float(train_cfg.get("min_play_ratio", 0.10))
    min_events = int(train_cfg.get("min_user_events", 3))
    filtered = df[df["played_seconds"].ge(min_seconds) & df["play_ratio"].ge(min_ratio)].copy()
    counts = filtered.groupby("user_id").size()
    users = counts[counts >= min_events].index
    filtered = filtered[filtered["user_id"].isin(users)].copy()
    filtered["play_ratio"] = filtered["play_ratio"].fillna(0.0).clip(0.0, 1.0)
    filtered = filtered.sort_values(["user_id", "start_time", "history_id"], kind="stable").reset_index(drop=True)
    if filtered.empty:
        raise ValueError("过滤后没有可用记录。")
    return filtered


def compute_boundaries(df: pd.DataFrame, train_ratio: float, val_ratio: float) -> Tuple[Dict[int, dict], List[dict]]:
    boundaries: Dict[int, dict] = {}
    summary: List[dict] = []
    for user_id, part in df.groupby("user_id", sort=True):
        indices = part.index.to_numpy()
        n = len(indices)
        if n < 3:
            continue
        train_end = max(1, int(math.floor(n * train_ratio)))
        val_end = max(train_end + 1, int(math.floor(n * (train_ratio + val_ratio))))
        val_end = min(val_end, n - 1)
        boundaries[int(user_id)] = {"indices": indices.tolist(), "train_end": train_end, "val_end": val_end}
        summary.append({"user_id": int(user_id), "total_events": n, "train_events": train_end, "val_events": val_end - train_end, "test_events": n - val_end})
    return boundaries, summary


def invert_mapping(mapping: Mapping[str, int]) -> Dict[int, str]:
    return {int(v): str(k) for k, v in mapping.items()}


# ============================================================
# 3. Dataset
# ============================================================

@dataclass
class RecallSample:
    sample_id: str
    split: str
    raw_user_id: int
    model_user_id: int
    target_position: int
    target_history_id: int
    target_time: pd.Timestamp
    true_item_id: int
    true_style_tag: str
    true_mood_tag: str
    item_seq: List[int]
    style_seq: List[int]
    mood_seq: List[int]
    hour_seq: List[int]
    weekday_seq: List[int]
    play_ratio_seq: List[float]


class RecallDataset(Dataset):
    def __init__(self, samples: Sequence[RecallSample], max_seq_len: int) -> None:
        self.samples = list(samples)
        self.max_seq_len = int(max_seq_len)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> dict:
        sample = self.samples[index]
        length = len(sample.item_seq)

        def pad(values, dtype):
            out = np.zeros(self.max_seq_len, dtype=dtype)
            out[:length] = np.asarray(values, dtype=dtype)
            return torch.from_numpy(out)

        return {
            "index": torch.tensor(index, dtype=torch.long),
            "item_seq": pad(sample.item_seq, np.int64),
            "style_seq": pad(sample.style_seq, np.int64),
            "mood_seq": pad(sample.mood_seq, np.int64),
            "hour_seq": pad(sample.hour_seq, np.int64),
            "weekday_seq": pad(sample.weekday_seq, np.int64),
            "play_ratio_seq": pad(sample.play_ratio_seq, np.float32),
            "length": torch.tensor(length, dtype=torch.long),
            "user_id": torch.tensor(sample.model_user_id, dtype=torch.long),
        }


def split_positions(n: int, train_end: int, val_end: int, split: str) -> range:
    if split == "train":
        return range(1, train_end)
    if split == "val":
        return range(train_end, val_end)
    return range(val_end, n)


def build_samples(
    history: pd.DataFrame,
    boundaries: Mapping[int, dict],
    split: str,
    raw_user_to_model: Mapping[int, int],
    raw_item_to_model: Mapping[int, int],
    style_to_model: Mapping[str, int],
    mood_to_model: Mapping[str, int],
    max_seq_len: int,
    max_samples: int,
) -> Tuple[List[RecallSample], Dict[int, Dict[int, int]], int]:
    samples: List[RecallSample] = []
    first_positions: Dict[int, Dict[int, int]] = {}
    expected = sum(
        len(list(split_positions(len(boundary["indices"]), boundary["train_end"], boundary["val_end"], split)))
        for boundary in boundaries.values()
    )

    for raw_user, boundary in boundaries.items():
        model_user = raw_user_to_model.get(int(raw_user))
        if model_user is None:
            continue
        rows = history.loc[boundary["indices"]].sort_values(["start_time", "history_id"], kind="stable").reset_index(drop=True)
        first_pos: Dict[int, int] = {}
        for pos, item in enumerate(rows["item_id"].astype(np.int64).tolist()):
            first_pos.setdefault(int(item), int(pos))
        first_positions[int(raw_user)] = first_pos

        positions = list(split_positions(len(rows), boundary["train_end"], boundary["val_end"], split))
        for target_pos in positions:
            if max_samples > 0 and len(samples) >= max_samples:
                break
            start = max(0, target_pos - max_seq_len)
            context = rows.iloc[start:target_pos]
            target = rows.iloc[target_pos]
            samples.append(
                RecallSample(
                    sample_id=f"{split}_u{int(raw_user)}_p{int(target_pos)}",
                    split=split,
                    raw_user_id=int(raw_user),
                    model_user_id=int(model_user),
                    target_position=int(target_pos),
                    target_history_id=int(target["history_id"]),
                    target_time=target["start_time"],
                    true_item_id=int(target["item_id"]),
                    true_style_tag=str(target["style_tag"]),
                    true_mood_tag=str(target["mood_tag"]),
                    item_seq=[raw_item_to_model.get(int(x), 0) for x in context["item_id"]],
                    style_seq=[style_to_model.get(str(x), 0) for x in context["style_tag"]],
                    mood_seq=[mood_to_model.get(str(x), 0) for x in context["mood_tag"]],
                    hour_seq=(context["start_time"].dt.hour.astype(np.int64) + 1).tolist(),
                    weekday_seq=(context["start_time"].dt.weekday.astype(np.int64) + 1).tolist(),
                    play_ratio_seq=context["play_ratio"].astype(np.float32).tolist(),
                )
            )
        if max_samples > 0 and len(samples) >= max_samples:
            break
    return samples, first_positions, expected


def move_batch(batch: Mapping[str, torch.Tensor], device: torch.device) -> Dict[str, torch.Tensor]:
    return {k: v.to(device, non_blocking=True) for k, v in batch.items() if k != "index"}


def append_rows(path: Path, rows: List[dict], wrote_header: bool) -> bool:
    if not rows:
        return wrote_header
    pd.DataFrame(rows, columns=OUTPUT_COLUMNS).to_csv(path, mode="a", header=not wrote_header, index=False, encoding="utf-8-sig")
    rows.clear()
    return True


def summarize_sample(candidate_rows: List[dict], true_style: str, true_mood: str, true_item: int) -> dict:
    joint = [int(r["style_tag"] == true_style and r["mood_tag"] == true_mood) for r in candidate_rows]
    exact = [int(int(r["item_id"]) == true_item) for r in candidate_rows]
    if candidate_rows:
        top = candidate_rows[0]
        style_h1 = int(top["style_tag"] == true_style)
        mood_h1 = int(top["mood_tag"] == true_mood)
    else:
        style_h1 = mood_h1 = 0
    return {
        "style_hit_at_1": style_h1,
        "mood_hit_at_1": mood_h1,
        "joint_hit_at_1": int(joint[0] == 1) if joint else 0,
        "exact_item_hit_at_1": int(exact[0] == 1) if exact else 0,
        "candidate_count": len(candidate_rows),
        "joint_recall_at_10": int(any(joint[:10])),
        "exact_item_recall_at_10": int(any(exact[:10])),
        "joint_recall_at_20": int(any(joint[:20])),
        "exact_item_recall_at_20": int(any(exact[:20])),
        "joint_recall_at_50": int(any(joint[:50])),
        "exact_item_recall_at_50": int(any(exact[:50])),
    }


def metrics_from_summary(summary: List[dict], expected: int) -> dict:
    if not summary:
        return {"expected_samples": expected, "scored_samples": 0, "query_coverage": 0.0}
    df = pd.DataFrame(summary)
    result = {"expected_samples": int(expected), "scored_samples": int(len(df)), "query_coverage": float(len(df) / expected) if expected else 0.0}
    for col in df.columns:
        result[col if col != "candidate_count" else "mean_candidate_count"] = float(df[col].mean())
    return result


# ============================================================
# 4. 推理
# ============================================================

def generate_split(
    split: str,
    samples: Sequence[RecallSample],
    first_positions: Mapping[int, Mapping[int, int]],
    expected: int,
    model,
    checkpoint: Mapping[str, object],
    model_to_raw_item: Mapping[int, int],
    model_to_style: Mapping[int, str],
    model_to_mood: Mapping[int, str],
    device: torch.device,
    batch_size: int,
    num_workers: int,
    top_k: int,
    use_amp: bool,
    flush_rows: int,
    output_path: Path,
) -> dict:
    if output_path.exists():
        output_path.unlink()

    train_cfg = checkpoint["train_config"]
    item_labels = checkpoint["item_labels"]
    item_style = torch.tensor(item_labels["style"], dtype=torch.long, device=device)
    item_mood = torch.tensor(item_labels["mood"], dtype=torch.long, device=device)
    item_combo = torch.tensor(item_labels["combo"], dtype=torch.long, device=device)

    candidate_pools: Dict[int, torch.Tensor] = {}
    for key, values in checkpoint.get("user_seen_items", {}).items():
        model_user = int(key)
        clean = sorted({int(x) for x in values if int(x) > 0 and int(x) in model_to_raw_item})
        if clean:
            candidate_pools[model_user] = torch.tensor(clean, dtype=torch.long, device=device)

    dataset = RecallDataset(samples, int(train_cfg["max_seq_len"]))
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
    )

    score_item = float(train_cfg["score_item"])
    score_style = float(train_cfg["score_style"])
    score_mood = float(train_cfg["score_mood"])
    score_combo = float(train_cfg["score_combo"])

    output_buffer: List[dict] = []
    summary: List[dict] = []
    wrote_header = False

    model.eval()
    with torch.inference_mode():
        for batch in loader:
            indices = batch["index"].tolist()
            model_batch = move_batch(batch, device)
            amp_enabled = bool(use_amp and device.type == "cuda")
            with torch.autocast(device_type=device.type, enabled=amp_enabled):
                output = model(model_batch)
                item_lp = F.log_softmax(output["item_logits"], dim=-1)
                style_lp = F.log_softmax(output["style_logits"], dim=-1)
                mood_lp = F.log_softmax(output["mood_logits"], dim=-1)
                combo_lp = F.log_softmax(output["combo_logits"], dim=-1)

            for batch_pos, dataset_index in enumerate(indices):
                sample = samples[int(dataset_index)]
                candidates = candidate_pools.get(sample.model_user_id)
                candidate_rows: List[dict] = []
                if candidates is not None and len(candidates) > 0:
                    cand_style = item_style[candidates]
                    cand_mood = item_mood[candidates]
                    cand_combo = item_combo[candidates]
                    comp_item = item_lp[batch_pos, candidates]
                    comp_style = style_lp[batch_pos, cand_style]
                    comp_mood = mood_lp[batch_pos, cand_mood]
                    comp_combo = combo_lp[batch_pos, cand_combo]
                    scores = score_item * comp_item + score_style * comp_style + score_mood * comp_mood + score_combo * comp_combo
                    k = min(top_k, len(candidates))
                    top_local = torch.topk(scores, k=k, largest=True, sorted=True).indices

                    for rank, local_idx_t in enumerate(top_local, start=1):
                        local_idx = int(local_idx_t.item())
                        model_item = int(candidates[local_idx].item())
                        raw_item = int(model_to_raw_item[model_item])
                        style_id = int(cand_style[local_idx].item())
                        mood_id = int(cand_mood[local_idx].item())
                        style_tag = model_to_style.get(style_id, "")
                        mood_tag = model_to_mood.get(mood_id, "")
                        joint = int(style_tag == sample.true_style_tag and mood_tag == sample.true_mood_tag)
                        exact = int(raw_item == sample.true_item_id)
                        seen_before = int(first_positions.get(sample.raw_user_id, {}).get(raw_item, 10**12) < sample.target_position)
                        row = {
                            "sample_id": sample.sample_id,
                            "split": split,
                            "user_id": sample.raw_user_id,
                            "target_position": sample.target_position,
                            "target_history_id": sample.target_history_id,
                            "target_time": sample.target_time,
                            "rank": rank,
                            "item_id": raw_item,
                            "style_tag": style_tag,
                            "mood_tag": mood_tag,
                            "recall_source": "gru",
                            "gru_score": float(scores[local_idx].float().cpu()),
                            "gru_item_log_prob": float(comp_item[local_idx].float().cpu()),
                            "gru_style_log_prob": float(comp_style[local_idx].float().cpu()),
                            "gru_mood_log_prob": float(comp_mood[local_idx].float().cpu()),
                            "gru_combo_log_prob": float(comp_combo[local_idx].float().cpu()),
                            "context_event_count": len(sample.item_seq),
                            "candidate_pool_size": int(len(candidates)),
                            "seen_before_target": seen_before,
                            "true_item_id": sample.true_item_id,
                            "true_style_tag": sample.true_style_tag,
                            "true_mood_tag": sample.true_mood_tag,
                            "joint_label": joint,
                            "exact_item_label": exact,
                        }
                        output_buffer.append(row)
                        candidate_rows.append(row)

                summary.append(summarize_sample(candidate_rows, sample.true_style_tag, sample.true_mood_tag, sample.true_item_id))
                if len(output_buffer) >= flush_rows:
                    wrote_header = append_rows(output_path, output_buffer, wrote_header)

    wrote_header = append_rows(output_path, output_buffer, wrote_header)
    if not wrote_header:
        pd.DataFrame(columns=OUTPUT_COLUMNS).to_csv(output_path, index=False, encoding="utf-8-sig")
    return metrics_from_summary(summary, expected)


# ============================================================
# 5. 主程序
# ============================================================

def main() -> None:
    args = parse_args()
    splits = parse_splits(args.splits)
    if args.top_k <= 0 or args.batch_size <= 0:
        raise ValueError("top-k 和 batch-size 必须大于 0。")

    train_gru_path = locate_train_gru(args.train_gru)
    train_gru = load_train_gru_module(train_gru_path)
    ModelConfig = train_gru.ModelConfig
    GRUMusicRecommender = train_gru.GRUMusicRecommender

    device = choose_device(args.device)
    checkpoint_path = Path(args.checkpoint).expanduser().resolve()
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"模型文件不存在：{checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)

    model_cfg = ModelConfig(**checkpoint["model_config"])
    model = GRUMusicRecommender(model_cfg).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    mappings = checkpoint["mappings"]
    raw_user_to_model = {int(k): int(v) for k, v in mappings["raw_user_to_model"].items()}
    raw_item_to_model = {int(k): int(v) for k, v in mappings["raw_item_to_model"].items()}
    style_to_model = {str(k): int(v) for k, v in mappings["style_to_model"].items()}
    mood_to_model = {str(k): int(v) for k, v in mappings["mood_to_model"].items()}
    model_to_raw_item = {v: k for k, v in raw_item_to_model.items()}
    model_to_style = invert_mapping(style_to_model)
    model_to_mood = invert_mapping(mood_to_model)

    history_source = Path(args.history_data) if args.history_data else discover_history_source(DATA_DIR)
    history = load_history(history_source)
    history = filter_history(history, checkpoint["train_config"])
    train_ratio = float(checkpoint["train_config"].get("train_ratio", 0.70))
    val_ratio = float(checkpoint["train_config"].get("val_ratio", 0.15))
    max_seq_len = int(checkpoint["train_config"]["max_seq_len"])
    boundaries, split_summary = compute_boundaries(history, train_ratio, val_ratio)

    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    print("项目根目录：", PROJECT_ROOT)
    print("train_gru.py：", train_gru_path)
    print("历史数据：", history_source)
    print("模型文件：", checkpoint_path)
    print("输出目录：", output_dir)
    print("设备：", device)
    print("生成切分：", ", ".join(splits))
    print(f"有效记录：{len(history):,}；用户：{history['user_id'].nunique()}")

    metrics: Dict[str, dict] = {}
    output_files: Dict[str, str] = {}
    for split in splits:
        print(f"\n========== 生成 {split} ==========")
        samples, first_positions, expected = build_samples(
            history=history,
            boundaries=boundaries,
            split=split,
            raw_user_to_model=raw_user_to_model,
            raw_item_to_model=raw_item_to_model,
            style_to_model=style_to_model,
            mood_to_model=mood_to_model,
            max_seq_len=max_seq_len,
            max_samples=int(args.max_samples_per_split),
        )
        output_path = output_dir / f"gru_recall_{split}.csv"
        split_metrics = generate_split(
            split=split,
            samples=samples,
            first_positions=first_positions,
            expected=expected,
            model=model,
            checkpoint=checkpoint,
            model_to_raw_item=model_to_raw_item,
            model_to_style=model_to_style,
            model_to_mood=model_to_mood,
            device=device,
            batch_size=int(args.batch_size),
            num_workers=int(args.num_workers),
            top_k=int(args.top_k),
            use_amp=bool(args.amp),
            flush_rows=max(1, int(args.flush_rows)),
            output_path=output_path,
        )
        metrics[split] = split_metrics
        output_files[split] = str(output_path)
        print(json.dumps(split_metrics, ensure_ascii=False, indent=2))
        print("已写入：", output_path)

    payload = {
        "data_source": str(history_source),
        "checkpoint": str(checkpoint_path),
        "train_gru": str(train_gru_path),
        "device": str(device),
        "top_k": int(args.top_k),
        "batch_size": int(args.batch_size),
        "split_summary": split_summary,
        "metrics": metrics,
        "output_files": output_files,
    }
    metrics_path = output_dir / "gru_recall_metrics.json"
    metrics_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print("\n完成：", metrics_path)


if __name__ == "__main__":
    main()
