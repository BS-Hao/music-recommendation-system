#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
GRU sequential music recommender for IVI 14-user play histories.

Features
--------
1. Reads the extracted data directory, a ZIP archive, or a merged CSV directly.
2. Filters low-quality/skip records with configurable thresholds.
3. Splits every user chronologically into train/validation/test.
4. Re-indexes songs, users, styles, moods and style-mood combinations.
5. Builds sliding sequential samples without future-data leakage.
6. Trains a multi-task GRU with item/style/mood/combo prediction heads.
7. Evaluates only user-seen training songs for the primary metric.
8. Reports coverage, micro/macro metrics and per-user metrics.
9. Saves checkpoint, mappings, split summary, training history and embeddings.

Example
-------
python train_gru.py
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import shutil
import tempfile
import zipfile
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, MutableMapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pack_padded_sequence
from torch.utils.data import DataLoader, Dataset


# ============================================================
# 相对路径配置
#
# 项目目录可以放在任意盘符或任意电脑，只需保持：
# project_root/
# ├── data/   解压后的训练数据
# └── GRU/    本脚本及训练输出
#
# __file__ 是当前 train_gru.py 的位置，因此不依赖运行时工作目录。
# ============================================================
gru_dir = Path(__file__).resolve().parent
project_root = gru_dir.parent
input_dir = project_root / "data" / "IVI_data_music"
output_dir = project_root / "data" / "recall_and_candicate_pool" / "gru_recall"

# 直接传入同级 data 文件夹。程序会递归查找：
# 1. all_users_music_history.csv
# 2. all_users_history_labeled.csv
# 3. 其他 all_users*.csv
# 4. 若都没有，则自动合并 user_1.csv ~ user_14.csv
data_source = input_dir

# NVIDIA GPU 配置
cuda_visible_devices = "0"       # 单卡默认 0；多卡可改为 "1" 等
default_device = "cuda"          # 有 NVIDIA 显卡时使用 cuda
use_amp = True                    # 开启混合精度，通常可加速并降低显存占用


REQUIRED_COLUMNS = {
    "user_id",
    "history_id",
    "start_time",
    "item_id",
    "style_tag",
    "mood_tag",
    "played_seconds",
    "duration_seconds",
    "play_ratio",
}


@dataclass
class ModelConfig:
    num_items: int
    num_users: int
    num_styles: int
    num_moods: int
    num_combos: int
    item_dim: int = 64
    user_dim: int = 8
    style_dim: int = 8
    mood_dim: int = 8
    hour_dim: int = 4
    weekday_dim: int = 4
    play_dim: int = 4
    hidden_size: int = 128
    num_layers: int = 1
    dropout: float = 0.15


@dataclass
class TrainConfig:
    seed: int = 2026
    train_ratio: float = 0.70
    val_ratio: float = 0.15
    max_seq_len: int = 20
    batch_size: int = 256
    epochs: int = 30
    learning_rate: float = 1e-3
    weight_decay: float = 1e-5
    grad_clip: float = 5.0
    patience: int = 5
    min_delta: float = 1e-4
    min_played_seconds: float = 15.0
    min_play_ratio: float = 0.10
    min_user_events: int = 3
    num_workers: int = 0
    use_class_weights: bool = True
    loss_item: float = 0.10
    loss_style: float = 0.25
    loss_mood: float = 0.25
    loss_combo: float = 0.40
    score_item: float = 0.10
    score_style: float = 0.25
    score_mood: float = 0.25
    score_combo: float = 0.40
    top_k: int = 5
    early_stop_metric: str = "seen_joint_hit_at_1_micro"


class SequenceDataset(Dataset):
    """Fixed-length, right-padded sequential samples."""

    def __init__(self, samples: List[dict], max_seq_len: int) -> None:
        self.samples = samples
        self.max_seq_len = max_seq_len

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> dict:
        sample = self.samples[index]
        length = len(sample["item_seq"])
        if length < 1:
            raise ValueError("Every sample must have at least one historical event.")

        def pad(values: Sequence, value, dtype) -> torch.Tensor:
            output = np.full(self.max_seq_len, value, dtype=dtype)
            output[:length] = np.asarray(values, dtype=dtype)
            return torch.from_numpy(output)

        return {
            "item_seq": pad(sample["item_seq"], 0, np.int64),
            "style_seq": pad(sample["style_seq"], 0, np.int64),
            "mood_seq": pad(sample["mood_seq"], 0, np.int64),
            "hour_seq": pad(sample["hour_seq"], 0, np.int64),
            "weekday_seq": pad(sample["weekday_seq"], 0, np.int64),
            "play_ratio_seq": pad(sample["play_ratio_seq"], 0.0, np.float32),
            "length": torch.tensor(length, dtype=torch.long),
            "user_id": torch.tensor(sample["user_id"], dtype=torch.long),
            "target_item": torch.tensor(sample["target_item"], dtype=torch.long),
            "target_style": torch.tensor(sample["target_style"], dtype=torch.long),
            "target_mood": torch.tensor(sample["target_mood"], dtype=torch.long),
            "target_combo": torch.tensor(sample["target_combo"], dtype=torch.long),
            "seen_target": torch.tensor(sample["seen_target"], dtype=torch.bool),
            "timestamp_ns": torch.tensor(sample["timestamp_ns"], dtype=torch.long),
        }


class GRUMusicRecommender(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg

        self.item_embedding = nn.Embedding(cfg.num_items, cfg.item_dim, padding_idx=0)
        self.user_embedding = nn.Embedding(cfg.num_users, cfg.user_dim, padding_idx=0)
        self.style_embedding = nn.Embedding(cfg.num_styles, cfg.style_dim, padding_idx=0)
        self.mood_embedding = nn.Embedding(cfg.num_moods, cfg.mood_dim, padding_idx=0)
        self.hour_embedding = nn.Embedding(25, cfg.hour_dim, padding_idx=0)  # hour 1..24
        self.weekday_embedding = nn.Embedding(8, cfg.weekday_dim, padding_idx=0)  # weekday 1..7
        self.play_projection = nn.Sequential(
            nn.Linear(1, cfg.play_dim),
            nn.ReLU(),
        )

        step_dim = (
            cfg.item_dim
            + cfg.style_dim
            + cfg.mood_dim
            + cfg.hour_dim
            + cfg.weekday_dim
            + cfg.play_dim
        )
        gru_dropout = cfg.dropout if cfg.num_layers > 1 else 0.0
        self.gru = nn.GRU(
            input_size=step_dim,
            hidden_size=cfg.hidden_size,
            num_layers=cfg.num_layers,
            dropout=gru_dropout,
            batch_first=True,
        )

        representation_dim = cfg.hidden_size + cfg.user_dim
        self.representation = nn.Sequential(
            nn.LayerNorm(representation_dim),
            nn.Dropout(cfg.dropout),
        )
        self.item_query = nn.Linear(representation_dim, cfg.item_dim)
        self.item_bias = nn.Parameter(torch.zeros(cfg.num_items))
        self.style_head = nn.Linear(representation_dim, cfg.num_styles)
        self.mood_head = nn.Linear(representation_dim, cfg.num_moods)
        self.combo_head = nn.Linear(representation_dim, cfg.num_combos)

        self.reset_parameters()

    def reset_parameters(self) -> None:
        for embedding in (
            self.item_embedding,
            self.user_embedding,
            self.style_embedding,
            self.mood_embedding,
            self.hour_embedding,
            self.weekday_embedding,
        ):
            nn.init.normal_(embedding.weight, mean=0.0, std=0.02)
            if embedding.padding_idx is not None:
                with torch.no_grad():
                    embedding.weight[embedding.padding_idx].zero_()

        for name, parameter in self.gru.named_parameters():
            if "weight_ih" in name:
                nn.init.xavier_uniform_(parameter)
            elif "weight_hh" in name:
                nn.init.orthogonal_(parameter)
            elif "bias" in name:
                nn.init.zeros_(parameter)

    def forward(self, batch: Mapping[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        item_x = self.item_embedding(batch["item_seq"])
        style_x = self.style_embedding(batch["style_seq"])
        mood_x = self.mood_embedding(batch["mood_seq"])
        hour_x = self.hour_embedding(batch["hour_seq"])
        weekday_x = self.weekday_embedding(batch["weekday_seq"])
        play_x = self.play_projection(batch["play_ratio_seq"].unsqueeze(-1))

        x = torch.cat([item_x, style_x, mood_x, hour_x, weekday_x, play_x], dim=-1)
        packed = pack_padded_sequence(
            x,
            batch["length"].detach().cpu(),
            batch_first=True,
            enforce_sorted=False,
        )
        _, hidden = self.gru(packed)
        sequence_repr = hidden[-1]
        user_repr = self.user_embedding(batch["user_id"])
        representation = self.representation(torch.cat([sequence_repr, user_repr], dim=-1))

        query = self.item_query(representation)
        item_logits = query @ self.item_embedding.weight.transpose(0, 1) + self.item_bias

        return {
            "item_logits": item_logits,
            "style_logits": self.style_head(representation),
            "mood_logits": self.mood_head(representation),
            "combo_logits": self.combo_head(representation),
            "representation": representation,
        }


class MultiTaskLoss(nn.Module):
    def __init__(
        self,
        cfg: TrainConfig,
        style_weights: Optional[torch.Tensor] = None,
        mood_weights: Optional[torch.Tensor] = None,
        combo_weights: Optional[torch.Tensor] = None,
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.item_ce = nn.CrossEntropyLoss(ignore_index=0)
        self.style_ce = nn.CrossEntropyLoss(weight=style_weights, ignore_index=0)
        self.mood_ce = nn.CrossEntropyLoss(weight=mood_weights, ignore_index=0)
        self.combo_ce = nn.CrossEntropyLoss(weight=combo_weights, ignore_index=0)

    @staticmethod
    def _safe_cross_entropy(
        criterion: nn.CrossEntropyLoss,
        logits: torch.Tensor,
        targets: torch.Tensor,
    ) -> torch.Tensor:
        # PyTorch returns NaN when every target in a batch equals ignore_index.
        # Validation/test can legitimately contain only unseen labels in a batch,
        # so return a differentiable zero instead.
        valid = targets.ne(0)
        if not bool(valid.any().item()):
            return logits.sum() * 0.0
        return criterion(logits[valid], targets[valid])

    def forward(self, outputs: Mapping[str, torch.Tensor], batch: Mapping[str, torch.Tensor]) -> Tuple[torch.Tensor, dict]:
        item_loss = self._safe_cross_entropy(self.item_ce, outputs["item_logits"], batch["target_item"])
        style_loss = self._safe_cross_entropy(self.style_ce, outputs["style_logits"], batch["target_style"])
        mood_loss = self._safe_cross_entropy(self.mood_ce, outputs["mood_logits"], batch["target_mood"])
        combo_loss = self._safe_cross_entropy(self.combo_ce, outputs["combo_logits"], batch["target_combo"])

        total = (
            self.cfg.loss_item * item_loss
            + self.cfg.loss_style * style_loss
            + self.cfg.loss_mood * mood_loss
            + self.cfg.loss_combo * combo_loss
        )
        return total, {
            "loss": float(total.detach().cpu()),
            "item_loss": float(item_loss.detach().cpu()),
            "style_loss": float(style_loss.detach().cpu()),
            "mood_loss": float(mood_loss.detach().cpu()),
            "combo_loss": float(combo_loss.detach().cpu()),
        }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the IVI multi-task GRU music recommender.")
    parser.add_argument("--data", type=str, default=str(data_source), help="Path to the data directory, ZIP, or merged CSV. Default: input_dir configured at the top of this script.")
    parser.add_argument("--output", type=str, default=str(output_dir), help="Output directory. Default: output_dir configured at the top of this script.")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--train-ratio", type=float, default=0.70)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--max-seq-len", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--grad-clip", type=float, default=5.0)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--min-delta", type=float, default=1e-4)
    parser.add_argument("--min-played-seconds", type=float, default=15.0)
    parser.add_argument("--min-play-ratio", type=float, default=0.10)
    parser.add_argument("--min-user-events", type=int, default=3)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--no-class-weights", action="store_true")

    parser.add_argument("--item-dim", type=int, default=64)
    parser.add_argument("--user-dim", type=int, default=8)
    parser.add_argument("--style-dim", type=int, default=8)
    parser.add_argument("--mood-dim", type=int, default=8)
    parser.add_argument("--hour-dim", type=int, default=4)
    parser.add_argument("--weekday-dim", type=int, default=4)
    parser.add_argument("--play-dim", type=int, default=4)
    parser.add_argument("--hidden-size", type=int, default=128)
    parser.add_argument("--num-layers", type=int, default=1)
    parser.add_argument("--dropout", type=float, default=0.15)

    parser.add_argument("--loss-item", type=float, default=0.10)
    parser.add_argument("--loss-style", type=float, default=0.25)
    parser.add_argument("--loss-mood", type=float, default=0.25)
    parser.add_argument("--loss-combo", type=float, default=0.40)
    parser.add_argument("--score-item", type=float, default=0.10)
    parser.add_argument("--score-style", type=float, default=0.25)
    parser.add_argument("--score-mood", type=float, default=0.25)
    parser.add_argument("--score-combo", type=float, default=0.40)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument(
        "--early-stop-metric",
        type=str,
        default="seen_joint_hit_at_1_micro",
        choices=["seen_joint_hit_at_1_micro", "seen_joint_hit_at_1_macro"],
    )
    parser.add_argument("--device", type=str, default=default_device, choices=["auto", "cpu", "cuda", "mps"])
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=use_amp, help="Use mixed precision on CUDA. Use --no-amp to disable.")
    parser.add_argument("--debug-max-rows", type=int, default=0, help="Only for smoke tests; 0 uses all rows.")
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def choose_device(name: str) -> torch.device:
    if name == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable.")
    if name == "mps" and not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()):
        raise RuntimeError("MPS was requested but is unavailable.")
    return torch.device(name)


def locate_csv_in_zip(zip_path: Path) -> str:
    with zipfile.ZipFile(zip_path) as zf:
        names = [name for name in zf.namelist() if not name.endswith("/")]
        preferred = [name for name in names if name.endswith("all_users_music_history.csv")]
        if not preferred:
            preferred = [name for name in names if name.endswith("all_users_history_labeled.csv")]
        if not preferred:
            preferred = [name for name in names if name.lower().endswith(".csv") and "all_users" in name.lower()]
        if not preferred:
            raise FileNotFoundError("No merged all-users history CSV was found in the ZIP archive.")
        return preferred[0]


def _user_file_sort_key(path: Path) -> tuple[int, str]:
    import re
    match = re.search(r"user_(\d+)$", path.stem, flags=re.IGNORECASE)
    return (int(match.group(1)) if match else 10**9, str(path).lower())


def resolve_history_source(path: str | Path) -> tuple[str, Path | list[Path]]:
    """Resolve a directory, ZIP, or CSV into a readable history source.

    Returns
    -------
    (kind, source)
        kind is one of ``csv``, ``zip`` or ``user_csvs``.
    """
    source = Path(path).expanduser()
    if not source.exists():
        raise FileNotFoundError(f"Data path does not exist: {source}")

    if source.is_file():
        suffix = source.suffix.lower()
        if suffix == ".zip":
            return "zip", source
        if suffix == ".csv":
            return "csv", source
        raise ValueError(f"Unsupported data file: {source}")

    # The data may be extracted directly under input_dir or inside one nested folder.
    all_csvs = [p for p in source.rglob("*.csv") if p.is_file()]
    if not all_csvs:
        raise FileNotFoundError(f"No CSV files were found under: {source}")

    preferred_names = (
        "all_users_music_history.csv",
        "all_users_history_labeled.csv",
        "all_users_training_history.csv",
    )
    lower_name_map: dict[str, list[Path]] = defaultdict(list)
    for file_path in all_csvs:
        lower_name_map[file_path.name.lower()].append(file_path)

    for preferred in preferred_names:
        matches = sorted(lower_name_map.get(preferred, []), key=lambda p: (len(p.parts), str(p).lower()))
        if matches:
            return "csv", matches[0]

    all_users_matches = sorted(
        [p for p in all_csvs if p.name.lower().startswith("all_users")],
        key=lambda p: (len(p.parts), str(p).lower()),
    )
    if all_users_matches:
        return "csv", all_users_matches[0]

    user_files = sorted(
        [p for p in all_csvs if p.stem.lower().startswith("user_")],
        key=_user_file_sort_key,
    )
    if user_files:
        return "user_csvs", user_files

    raise FileNotFoundError(
        "No merged all-users CSV or user_*.csv files were found under "
        f"{source}. Please place the extracted training files in this directory."
    )


def load_history(path: str | Path, debug_max_rows: int = 0) -> pd.DataFrame:
    kind, resolved = resolve_history_source(path)
    nrows = debug_max_rows if debug_max_rows > 0 else None

    if kind == "zip":
        assert isinstance(resolved, Path)
        member = locate_csv_in_zip(resolved)
        print(f"Resolved training data: {resolved} -> {member}")
        with zipfile.ZipFile(resolved) as zf, zf.open(member) as fh:
            df = pd.read_csv(fh, nrows=nrows)
    elif kind == "csv":
        assert isinstance(resolved, Path)
        print(f"Resolved training data: {resolved}")
        df = pd.read_csv(resolved, nrows=nrows)
    else:
        assert isinstance(resolved, list)
        print(f"No merged CSV found; combining {len(resolved)} user CSV files.")
        frames: list[pd.DataFrame] = []
        remaining = nrows
        for file_path in resolved:
            file_nrows = remaining if remaining is not None else None
            frame = pd.read_csv(file_path, nrows=file_nrows)
            frames.append(frame)
            if remaining is not None:
                remaining -= len(frame)
                if remaining <= 0:
                    break
        if not frames:
            raise ValueError("No user CSV rows could be loaded.")
        df = pd.concat(frames, ignore_index=True)

    missing = REQUIRED_COLUMNS.difference(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    df = df.copy()
    df["start_time"] = pd.to_datetime(df["start_time"], errors="coerce")
    for col in ("user_id", "history_id", "item_id"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    for col in ("played_seconds", "duration_seconds", "play_ratio"):
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Recover play_ratio when possible, then clip noisy values to [0, 1].
    recover_mask = df["play_ratio"].isna() & df["duration_seconds"].gt(0)
    df.loc[recover_mask, "play_ratio"] = (
        df.loc[recover_mask, "played_seconds"] / df.loc[recover_mask, "duration_seconds"]
    )
    df["play_ratio"] = df["play_ratio"].fillna(0.0).clip(0.0, 1.0)
    df["played_seconds"] = df["played_seconds"].fillna(0.0).clip(lower=0.0)

    df = df.dropna(subset=["start_time", "user_id", "item_id", "style_tag", "mood_tag"])
    df["user_id"] = df["user_id"].astype(np.int64)
    df["history_id"] = df["history_id"].astype(np.int64)
    df["item_id"] = df["item_id"].astype(np.int64)
    df["style_tag"] = df["style_tag"].astype(str).str.strip()
    df["mood_tag"] = df["mood_tag"].astype(str).str.strip()
    df = df.sort_values(["user_id", "start_time", "history_id"], kind="stable").reset_index(drop=True)
    return df


def filter_history(df: pd.DataFrame, cfg: TrainConfig) -> pd.DataFrame:
    before = len(df)
    mask = (
        df["played_seconds"].ge(cfg.min_played_seconds)
        & df["play_ratio"].ge(cfg.min_play_ratio)
    )
    filtered = df.loc[mask].copy()

    counts = filtered.groupby("user_id").size()
    valid_users = counts[counts >= cfg.min_user_events].index
    filtered = filtered[filtered["user_id"].isin(valid_users)].copy()
    filtered = filtered.sort_values(["user_id", "start_time", "history_id"], kind="stable").reset_index(drop=True)

    print(
        f"Filtered histories: {before:,} -> {len(filtered):,} "
        f"(played_seconds >= {cfg.min_played_seconds}, play_ratio >= {cfg.min_play_ratio})"
    )
    print(f"Users retained: {filtered['user_id'].nunique()}")
    if filtered.empty:
        raise ValueError("No rows remain after filtering.")
    return filtered


def compute_split_boundaries(df: pd.DataFrame, cfg: TrainConfig) -> Tuple[dict, pd.DataFrame]:
    if cfg.train_ratio <= 0 or cfg.val_ratio <= 0 or cfg.train_ratio + cfg.val_ratio >= 1:
        raise ValueError("Require train_ratio > 0, val_ratio > 0 and train_ratio + val_ratio < 1.")

    boundaries: dict = {}
    rows = []
    for raw_user, group in df.groupby("user_id", sort=True):
        indices = group.index.to_numpy()
        n = len(indices)
        if n < 3:
            continue

        train_end = max(1, int(math.floor(n * cfg.train_ratio)))
        val_end = max(train_end + 1, int(math.floor(n * (cfg.train_ratio + cfg.val_ratio))))
        val_end = min(val_end, n - 1)
        boundaries[int(raw_user)] = {
            "indices": indices.tolist(),
            "train_end": train_end,
            "val_end": val_end,
        }
        rows.append(
            {
                "raw_user_id": int(raw_user),
                "total_events": n,
                "train_events": train_end,
                "val_events": val_end - train_end,
                "test_events": n - val_end,
                "train_end_time": group.iloc[train_end - 1]["start_time"],
                "val_end_time": group.iloc[val_end - 1]["start_time"],
            }
        )
    if not boundaries:
        raise ValueError("No user has enough events to create chronological splits.")
    return boundaries, pd.DataFrame(rows)


def create_mapping(values: Iterable) -> Dict:
    unique = sorted(set(values))
    return {value: index + 1 for index, value in enumerate(unique)}


def prepare_encoded_data(
    df: pd.DataFrame,
    boundaries: Mapping[int, dict],
) -> Tuple[pd.DataFrame, dict, dict, dict]:
    train_indices: List[int] = []
    for boundary in boundaries.values():
        train_indices.extend(boundary["indices"][: boundary["train_end"]])
    train_df = df.loc[train_indices].copy()

    raw_user_to_model = create_mapping(boundaries.keys())
    raw_item_to_model = create_mapping(train_df["item_id"].tolist())
    style_to_model = create_mapping(train_df["style_tag"].tolist())
    mood_to_model = create_mapping(train_df["mood_tag"].tolist())
    combos = list(zip(train_df["style_tag"], train_df["mood_tag"]))
    combo_to_model = create_mapping(combos)

    encoded = df.copy()
    encoded["model_user"] = encoded["user_id"].map(raw_user_to_model).fillna(0).astype(np.int64)
    encoded["model_item"] = encoded["item_id"].map(raw_item_to_model).fillna(0).astype(np.int64)
    encoded["model_style"] = encoded["style_tag"].map(style_to_model).fillna(0).astype(np.int64)
    encoded["model_mood"] = encoded["mood_tag"].map(mood_to_model).fillna(0).astype(np.int64)
    encoded["model_combo"] = [
        combo_to_model.get((style, mood), 0)
        for style, mood in zip(encoded["style_tag"], encoded["mood_tag"])
    ]
    # Padding index 0 is reserved, so categorical time IDs are shifted by one.
    encoded["hour_id"] = encoded["start_time"].dt.hour.astype(np.int64) + 1
    encoded["weekday_id"] = encoded["start_time"].dt.weekday.astype(np.int64) + 1

    mappings = {
        "raw_user_to_model": raw_user_to_model,
        "raw_item_to_model": raw_item_to_model,
        "style_to_model": style_to_model,
        "mood_to_model": mood_to_model,
        "combo_to_model": combo_to_model,
    }

    # One label per model item, inferred strictly from training rows.
    item_to_style = np.zeros(len(raw_item_to_model) + 1, dtype=np.int64)
    item_to_mood = np.zeros(len(raw_item_to_model) + 1, dtype=np.int64)
    item_to_combo = np.zeros(len(raw_item_to_model) + 1, dtype=np.int64)
    item_label_conflicts = []
    for raw_item, item_group in train_df.groupby("item_id"):
        model_item = raw_item_to_model[int(raw_item)]
        label_counts = Counter(zip(item_group["style_tag"], item_group["mood_tag"]))
        (style, mood), count = label_counts.most_common(1)[0]
        if len(label_counts) > 1:
            item_label_conflicts.append(
                {
                    "raw_item_id": int(raw_item),
                    "label_variants": len(label_counts),
                    "selected_style": style,
                    "selected_mood": mood,
                    "selected_count": count,
                }
            )
        item_to_style[model_item] = style_to_model[style]
        item_to_mood[model_item] = mood_to_model[mood]
        item_to_combo[model_item] = combo_to_model[(style, mood)]

    item_label_arrays = {
        "style": item_to_style,
        "mood": item_to_mood,
        "combo": item_to_combo,
    }
    return encoded, mappings, item_label_arrays, {
        "item_label_conflicts": item_label_conflicts,
        "train_df": train_df,
    }


def build_samples(
    encoded: pd.DataFrame,
    boundaries: Mapping[int, dict],
    cfg: TrainConfig,
) -> Tuple[dict, Dict[int, np.ndarray], pd.DataFrame]:
    split_samples: Dict[str, List[dict]] = {"train": [], "val": [], "test": []}
    user_seen_items: Dict[int, np.ndarray] = {}
    stats_rows: List[dict] = []

    for raw_user, boundary in boundaries.items():
        user_rows = encoded.loc[boundary["indices"]].copy().reset_index(drop=True)
        train_end = boundary["train_end"]
        val_end = boundary["val_end"]
        model_user = int(user_rows.iloc[0]["model_user"])

        train_seen = sorted(set(user_rows.iloc[:train_end]["model_item"].tolist()) - {0})
        if not train_seen:
            continue
        user_seen_items[model_user] = np.asarray(train_seen, dtype=np.int64)

        split_counter = Counter()
        seen_counter = Counter()
        for target_pos in range(1, len(user_rows)):
            if target_pos < train_end:
                split = "train"
            elif target_pos < val_end:
                split = "val"
            else:
                split = "test"

            start = max(0, target_pos - cfg.max_seq_len)
            context = user_rows.iloc[start:target_pos]
            target = user_rows.iloc[target_pos]
            target_item = int(target["model_item"])
            target_style = int(target["model_style"])
            target_mood = int(target["model_mood"])
            target_combo = int(target["model_combo"])
            seen_target = target_item != 0 and target_item in train_seen

            # Training targets are always known because the item vocabulary is built on train rows.
            # Validation/test targets may map to 0; they remain for coverage accounting but are not
            # used in the primary seen-item metric.
            sample = {
                "item_seq": context["model_item"].astype(np.int64).tolist(),
                "style_seq": context["model_style"].astype(np.int64).tolist(),
                "mood_seq": context["model_mood"].astype(np.int64).tolist(),
                "hour_seq": context["hour_id"].astype(np.int64).tolist(),
                "weekday_seq": context["weekday_id"].astype(np.int64).tolist(),
                "play_ratio_seq": context["play_ratio"].astype(np.float32).tolist(),
                "user_id": model_user,
                "target_item": target_item,
                "target_style": target_style,
                "target_mood": target_mood,
                "target_combo": target_combo,
                "seen_target": bool(seen_target),
                "timestamp_ns": int(target["start_time"].value),
            }
            split_samples[split].append(sample)
            split_counter[split] += 1
            if seen_target:
                seen_counter[split] += 1

        stats_rows.append(
            {
                "raw_user_id": int(raw_user),
                "model_user_id": model_user,
                "train_samples": split_counter["train"],
                "val_samples": split_counter["val"],
                "test_samples": split_counter["test"],
                "val_seen_targets": seen_counter["val"],
                "test_seen_targets": seen_counter["test"],
                "train_candidate_items": len(train_seen),
            }
        )

    if not split_samples["train"] or not split_samples["val"] or not split_samples["test"]:
        raise ValueError("At least one data split has no samples. Adjust split ratios or filtering thresholds.")
    return split_samples, user_seen_items, pd.DataFrame(stats_rows)


def inverse_sqrt_class_weights(samples: Sequence[dict], key: str, num_classes: int) -> torch.Tensor:
    counts = np.zeros(num_classes, dtype=np.float64)
    for sample in samples:
        value = int(sample[key])
        if value > 0:
            counts[value] += 1
    weights = np.zeros(num_classes, dtype=np.float32)
    positive = counts > 0
    weights[positive] = 1.0 / np.sqrt(counts[positive])
    if positive.any():
        weights[positive] /= weights[positive].mean()
    weights[0] = 0.0
    return torch.from_numpy(weights)


def move_batch(batch: Mapping[str, torch.Tensor], device: torch.device) -> Dict[str, torch.Tensor]:
    return {key: value.to(device, non_blocking=True) for key, value in batch.items()}


def train_one_epoch(
    model: GRUMusicRecommender,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: MultiTaskLoss,
    device: torch.device,
    grad_clip: float,
    amp_enabled: bool,
    scaler,
) -> dict:
    model.train()
    totals = defaultdict(float)
    count = 0

    for batch in loader:
        batch = move_batch(batch, device)
        optimizer.zero_grad(set_to_none=True)
        autocast_context = torch.autocast(device_type="cuda", dtype=torch.float16, enabled=amp_enabled)
        with autocast_context:
            outputs = model(batch)
            loss, details = criterion(outputs, batch)

        if amp_enabled:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()

        batch_size = batch["user_id"].size(0)
        count += batch_size
        for key, value in details.items():
            totals[key] += value * batch_size

    return {key: value / max(count, 1) for key, value in totals.items()}


def evaluate(
    model: GRUMusicRecommender,
    loader: DataLoader,
    criterion: MultiTaskLoss,
    device: torch.device,
    user_seen_items: Mapping[int, np.ndarray],
    item_labels: Mapping[str, np.ndarray],
    cfg: TrainConfig,
) -> Tuple[dict, pd.DataFrame]:
    model.eval()
    loss_totals = defaultdict(float)
    loss_count = 0
    total_samples = 0
    seen_samples = 0

    micro = Counter()
    per_user: MutableMapping[int, Counter] = defaultdict(Counter)

    item_to_style = torch.as_tensor(item_labels["style"], dtype=torch.long, device=device)
    item_to_mood = torch.as_tensor(item_labels["mood"], dtype=torch.long, device=device)
    item_to_combo = torch.as_tensor(item_labels["combo"], dtype=torch.long, device=device)

    with torch.no_grad():
        for batch in loader:
            batch = move_batch(batch, device)
            outputs = model(batch)
            loss, details = criterion(outputs, batch)
            batch_size = batch["user_id"].size(0)
            loss_count += batch_size
            for key, value in details.items():
                loss_totals[key] += value * batch_size

            item_logp = F.log_softmax(outputs["item_logits"], dim=-1)
            style_logp = F.log_softmax(outputs["style_logits"], dim=-1)
            mood_logp = F.log_softmax(outputs["mood_logits"], dim=-1)
            combo_logp = F.log_softmax(outputs["combo_logits"], dim=-1)

            total_samples += batch_size
            for row in range(batch_size):
                user = int(batch["user_id"][row].item())
                user_stats = per_user[user]
                user_stats["all_samples"] += 1

                if not bool(batch["seen_target"][row].item()):
                    continue
                seen_samples += 1
                user_stats["seen_samples"] += 1

                candidate_np = user_seen_items.get(user)
                if candidate_np is None or len(candidate_np) == 0:
                    continue
                candidates = torch.as_tensor(candidate_np, dtype=torch.long, device=device)

                candidate_styles = item_to_style[candidates]
                candidate_moods = item_to_mood[candidates]
                candidate_combos = item_to_combo[candidates]
                scores = (
                    cfg.score_item * item_logp[row, candidates]
                    + cfg.score_style * style_logp[row, candidate_styles]
                    + cfg.score_mood * mood_logp[row, candidate_moods]
                    + cfg.score_combo * combo_logp[row, candidate_combos]
                )
                k = min(cfg.top_k, candidates.numel())
                top_indices = torch.topk(scores, k=k, largest=True).indices
                top_items = candidates[top_indices]
                pred_item = int(top_items[0].item())

                target_item = int(batch["target_item"][row].item())
                target_style = int(batch["target_style"][row].item())
                target_mood = int(batch["target_mood"][row].item())

                pred_style = int(item_to_style[pred_item].item())
                pred_mood = int(item_to_mood[pred_item].item())

                item_hit_1 = int(pred_item == target_item)
                style_hit_1 = int(pred_style == target_style)
                mood_hit_1 = int(pred_mood == target_mood)
                joint_hit_1 = int(style_hit_1 and mood_hit_1)

                top_styles = item_to_style[top_items]
                top_moods = item_to_mood[top_items]
                item_hit_k = int(bool((top_items == target_item).any().item()))
                joint_hit_k = int(bool(((top_styles == target_style) & (top_moods == target_mood)).any().item()))

                metric_values = {
                    "item_hit_at_1": item_hit_1,
                    "style_hit_at_1": style_hit_1,
                    "mood_hit_at_1": mood_hit_1,
                    "joint_hit_at_1": joint_hit_1,
                    f"item_hit_at_{cfg.top_k}": item_hit_k,
                    f"joint_hit_at_{cfg.top_k}": joint_hit_k,
                }
                for key, value in metric_values.items():
                    micro[key] += value
                    user_stats[key] += value

    metrics = {key: value / max(loss_count, 1) for key, value in loss_totals.items()}
    metrics["all_samples"] = total_samples
    metrics["seen_samples"] = seen_samples
    metrics["seen_target_coverage"] = seen_samples / max(total_samples, 1)
    for key, value in micro.items():
        metrics[f"seen_{key}_micro"] = value / max(seen_samples, 1)

    per_user_rows = []
    macro_values = defaultdict(list)
    for user, counts in sorted(per_user.items()):
        seen = counts["seen_samples"]
        row = {
            "model_user_id": user,
            "all_samples": counts["all_samples"],
            "seen_samples": seen,
            "seen_target_coverage": seen / max(counts["all_samples"], 1),
        }
        for key in (
            "item_hit_at_1",
            "style_hit_at_1",
            "mood_hit_at_1",
            "joint_hit_at_1",
            f"item_hit_at_{cfg.top_k}",
            f"joint_hit_at_{cfg.top_k}",
        ):
            value = counts[key] / max(seen, 1) if seen > 0 else np.nan
            row[f"seen_{key}"] = value
            if seen > 0:
                macro_values[key].append(value)
        per_user_rows.append(row)

    for key, values in macro_values.items():
        metrics[f"seen_{key}_macro"] = float(np.mean(values)) if values else float("nan")

    # User-friendly aliases used for early stopping.
    metrics["seen_joint_hit_at_1_micro"] = metrics.get("seen_joint_hit_at_1_micro", 0.0)
    metrics["seen_joint_hit_at_1_macro"] = metrics.get("seen_joint_hit_at_1_macro", 0.0)
    return metrics, pd.DataFrame(per_user_rows)


def json_safe_mapping(mapping: Mapping) -> dict:
    result = {}
    for key, value in mapping.items():
        if isinstance(key, tuple):
            serialized = "|||".join(map(str, key))
        else:
            serialized = str(key)
        result[serialized] = int(value)
    return result


def save_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=2)


def save_checkpoint(
    path: Path,
    model: GRUMusicRecommender,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    metric: float,
    model_cfg: ModelConfig,
    train_cfg: TrainConfig,
    mappings: Mapping[str, Mapping],
    item_labels: Mapping[str, np.ndarray],
    user_seen_items: Mapping[int, np.ndarray],
) -> None:
    checkpoint = {
        "epoch": epoch,
        "metric": metric,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "model_config": asdict(model_cfg),
        "train_config": asdict(train_cfg),
        "mappings": {name: json_safe_mapping(mapping) for name, mapping in mappings.items()},
        "item_labels": {name: array.tolist() for name, array in item_labels.items()},
        # Strict closed-set candidate pool learned only from the training period.
        # Key: model_user_id; value: list of model_item_id values.
        "user_seen_items": {
            str(int(user_id)): np.asarray(items, dtype=np.int64).tolist()
            for user_id, items in user_seen_items.items()
        },
    }
    torch.save(checkpoint, path)


def export_embeddings(
    model: GRUMusicRecommender,
    mappings: Mapping[str, Mapping],
    output_dir: Path,
) -> None:
    embedding = model.item_embedding.weight.detach().cpu().numpy()
    np.save(output_dir / "item_embeddings.npy", embedding)

    inverse_item = {model_id: raw_id for raw_id, model_id in mappings["raw_item_to_model"].items()}
    pd.DataFrame(
        {
            "model_item_id": list(range(1, embedding.shape[0])),
            "raw_item_id": [inverse_item[i] for i in range(1, embedding.shape[0])],
        }
    ).to_csv(output_dir / "item_embedding_index.csv", index=False, encoding="utf-8-sig")


def format_metrics(prefix: str, metrics: Mapping[str, float], top_k: int) -> str:
    return (
        f"{prefix} loss={metrics.get('loss', float('nan')):.4f} | "
        f"coverage={metrics.get('seen_target_coverage', 0.0):.4f} | "
        f"joint@1 micro={metrics.get('seen_joint_hit_at_1_micro', 0.0):.4f} | "
        f"joint@1 macro={metrics.get('seen_joint_hit_at_1_macro', 0.0):.4f} | "
        f"item@1={metrics.get('seen_item_hit_at_1_micro', 0.0):.4f} | "
        f"joint@{top_k}={metrics.get(f'seen_joint_hit_at_{top_k}_micro', 0.0):.4f}"
    )


def main() -> None:
    args = parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = str(cuda_visible_devices)

    data_path = Path(args.data).expanduser()
    save_dir = Path(args.output).expanduser()
    save_dir.mkdir(parents=True, exist_ok=True)
    if not data_path.exists():
        raise FileNotFoundError(
            f"训练数据目录不存在：{data_path}\n"
            f"请确认 data 文件夹与代码文件夹处于同一级目录。\n"
            f"当前代码目录：{gru_dir}\n"
            f"默认数据目录：{input_dir}\n"
            "也可以运行时使用 --data 指定其他目录或文件。"
        )

    print(f"Project root: {project_root}")
    print(f"Input path  : {data_path}")
    print(f"GRU dir     : {gru_dir}")
    print(f"Output dir  : {save_dir}")

    train_cfg = TrainConfig(
        seed=args.seed,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        max_seq_len=args.max_seq_len,
        batch_size=args.batch_size,
        epochs=args.epochs,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        grad_clip=args.grad_clip,
        patience=args.patience,
        min_delta=args.min_delta,
        min_played_seconds=args.min_played_seconds,
        min_play_ratio=args.min_play_ratio,
        min_user_events=args.min_user_events,
        num_workers=args.num_workers,
        use_class_weights=not args.no_class_weights,
        loss_item=args.loss_item,
        loss_style=args.loss_style,
        loss_mood=args.loss_mood,
        loss_combo=args.loss_combo,
        score_item=args.score_item,
        score_style=args.score_style,
        score_mood=args.score_mood,
        score_combo=args.score_combo,
        top_k=args.top_k,
        early_stop_metric=args.early_stop_metric,
    )
    set_seed(train_cfg.seed)
    device = choose_device(args.device)
    amp_enabled = bool(args.amp and device.type == "cuda")
    print(f"Device: {device}; AMP: {amp_enabled}")

    raw_df = load_history(data_path, args.debug_max_rows)
    filtered_df = filter_history(raw_df, train_cfg)
    boundaries, split_summary = compute_split_boundaries(filtered_df, train_cfg)
    encoded_df, mappings, item_labels, auxiliary = prepare_encoded_data(filtered_df, boundaries)
    split_samples, user_seen_items, sample_summary = build_samples(encoded_df, boundaries, train_cfg)

    model_cfg = ModelConfig(
        num_items=len(mappings["raw_item_to_model"]) + 1,
        num_users=len(mappings["raw_user_to_model"]) + 1,
        num_styles=len(mappings["style_to_model"]) + 1,
        num_moods=len(mappings["mood_to_model"]) + 1,
        num_combos=len(mappings["combo_to_model"]) + 1,
        item_dim=args.item_dim,
        user_dim=args.user_dim,
        style_dim=args.style_dim,
        mood_dim=args.mood_dim,
        hour_dim=args.hour_dim,
        weekday_dim=args.weekday_dim,
        play_dim=args.play_dim,
        hidden_size=args.hidden_size,
        num_layers=args.num_layers,
        dropout=args.dropout,
    )

    print(
        f"Vocab: items={model_cfg.num_items - 1:,}, users={model_cfg.num_users - 1}, "
        f"styles={model_cfg.num_styles - 1}, moods={model_cfg.num_moods - 1}, "
        f"combos={model_cfg.num_combos - 1}"
    )
    print(
        f"Samples: train={len(split_samples['train']):,}, "
        f"val={len(split_samples['val']):,}, test={len(split_samples['test']):,}"
    )

    datasets = {
        split: SequenceDataset(samples, train_cfg.max_seq_len)
        for split, samples in split_samples.items()
    }
    pin_memory = device.type == "cuda"
    loaders = {
        "train": DataLoader(
            datasets["train"],
            batch_size=train_cfg.batch_size,
            shuffle=True,
            num_workers=train_cfg.num_workers,
            pin_memory=pin_memory,
        ),
        "val": DataLoader(
            datasets["val"],
            batch_size=train_cfg.batch_size,
            shuffle=False,
            num_workers=train_cfg.num_workers,
            pin_memory=pin_memory,
        ),
        "test": DataLoader(
            datasets["test"],
            batch_size=train_cfg.batch_size,
            shuffle=False,
            num_workers=train_cfg.num_workers,
            pin_memory=pin_memory,
        ),
    }

    style_weights = mood_weights = combo_weights = None
    if train_cfg.use_class_weights:
        style_weights = inverse_sqrt_class_weights(split_samples["train"], "target_style", model_cfg.num_styles).to(device)
        mood_weights = inverse_sqrt_class_weights(split_samples["train"], "target_mood", model_cfg.num_moods).to(device)
        combo_weights = inverse_sqrt_class_weights(split_samples["train"], "target_combo", model_cfg.num_combos).to(device)

    model = GRUMusicRecommender(model_cfg).to(device)
    criterion = MultiTaskLoss(train_cfg, style_weights, mood_weights, combo_weights)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=train_cfg.learning_rate,
        weight_decay=train_cfg.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=0.5,
        patience=max(1, train_cfg.patience // 2),
        min_lr=1e-5,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)

    # Save reproducibility artifacts before training.
    save_json(save_dir / "model_config.json", asdict(model_cfg))
    save_json(save_dir / "train_config.json", asdict(train_cfg))
    save_json(
        save_dir / "mappings.json",
        {name: json_safe_mapping(mapping) for name, mapping in mappings.items()},
    )
    split_summary.to_csv(save_dir / "split_summary.csv", index=False, encoding="utf-8-sig")
    sample_summary.to_csv(save_dir / "sample_summary.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(auxiliary["item_label_conflicts"]).to_csv(
        save_dir / "item_label_conflicts.csv", index=False, encoding="utf-8-sig"
    )

    history_rows = []
    best_metric = -float("inf")
    best_epoch = 0
    stale_epochs = 0
    checkpoint_path = save_dir / "best_model.pt"

    for epoch in range(1, train_cfg.epochs + 1):
        train_metrics = train_one_epoch(
            model,
            loaders["train"],
            optimizer,
            criterion,
            device,
            train_cfg.grad_clip,
            amp_enabled,
            scaler,
        )
        val_metrics, val_per_user = evaluate(
            model,
            loaders["val"],
            criterion,
            device,
            user_seen_items,
            item_labels,
            train_cfg,
        )
        monitored = float(val_metrics[train_cfg.early_stop_metric])
        scheduler.step(monitored)
        learning_rate = float(optimizer.param_groups[0]["lr"])

        row = {"epoch": epoch, "learning_rate": learning_rate}
        row.update({f"train_{k}": v for k, v in train_metrics.items()})
        row.update({f"val_{k}": v for k, v in val_metrics.items()})
        history_rows.append(row)
        pd.DataFrame(history_rows).to_csv(save_dir / "training_history.csv", index=False, encoding="utf-8-sig")

        print(f"Epoch {epoch:03d} | train loss={train_metrics['loss']:.4f}")
        print(format_metrics("Validation", val_metrics, train_cfg.top_k))

        if monitored > best_metric + train_cfg.min_delta:
            best_metric = monitored
            best_epoch = epoch
            stale_epochs = 0
            save_checkpoint(
                checkpoint_path,
                model,
                optimizer,
                epoch,
                monitored,
                model_cfg,
                train_cfg,
                mappings,
                item_labels,
                user_seen_items,
            )
            val_per_user.to_csv(save_dir / "best_val_metrics_by_user.csv", index=False, encoding="utf-8-sig")
            print(f"Saved new best checkpoint: {checkpoint_path}")
        else:
            stale_epochs += 1
            if stale_epochs >= train_cfg.patience:
                print(f"Early stopping at epoch {epoch}; best epoch was {best_epoch}.")
                break

    if not checkpoint_path.exists():
        raise RuntimeError("Training finished without creating a checkpoint.")

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    test_metrics, test_per_user = evaluate(
        model,
        loaders["test"],
        criterion,
        device,
        user_seen_items,
        item_labels,
        train_cfg,
    )
    test_per_user.to_csv(save_dir / "test_metrics_by_user.csv", index=False, encoding="utf-8-sig")
    save_json(save_dir / "test_metrics.json", test_metrics)
    export_embeddings(model, mappings, save_dir)

    print("\nBest epoch:", best_epoch)
    print(format_metrics("Test", test_metrics, train_cfg.top_k))
    print(f"Artifacts saved to: {save_dir.resolve()}")


if __name__ == "__main__":
    main()