#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
M3E Embedding 风格+情绪批量召回

功能：
1. 直接读取已经生成的 song_embedding_m3e_base.npy 和 song_embedding_index.csv。
2. 每个用户按时间切分为 70% train、15% val、15% test。
3. 对每个目标时刻，仅使用目标之前的播放记录构造用户兴趣向量。
4. 用用户兴趣向量与歌曲向量计算余弦相似度，召回 Top-K 歌曲。
5. 输出可直接用于多路召回合并和排序训练的 train/val/test 候选文件。
6. 只保存必要文件，不导出中间画像和临时统计表。

默认目录结构：

benteng-song/
├── data/
│   ├── IVI_data_music/all_users_music_history.csv   # 或其他可自动发现的历史 CSV/ZIP
│   ├── song_embedding_m3e_base.npy
│   ├── song_embedding_index.csv
│   └── recall_and_candicate_pool/
│       └── embedding_recall/
│           ├── embedding_recall_train.csv
│           ├── embedding_recall_val.csv
│           ├── embedding_recall_test.csv
│           └── embedding_metrics.json
└── GRU/ 或 embedding/
    └── embedding_style_mood_recall.py

运行：
    python embedding_style_mood_recall.py

只先跑验证和测试：
    python embedding_style_mood_recall.py --splits val,test

CPU 运行：
    python embedding_style_mood_recall.py --device cpu --query-batch-size 32
"""

from __future__ import annotations

import argparse
import json
import math
import zipfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

import numpy as np
import pandas as pd
import torch


# ============================================================
# 1. 相对路径配置
# ============================================================



SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
INPUT_DIR = PROJECT_ROOT / "data"

DATA_DIR = PROJECT_ROOT / "data"
DEFAULT_OUTPUT_DIR = DATA_DIR / "recall_and_candicate_pool" / "embedding_recall"


# ============================================================
# 2. 默认参数
# ============================================================

@dataclass(frozen=True)
class RecallConfig:
    train_ratio: float = 0.70
    val_ratio: float = 0.15

    min_played_seconds: float = 15.0
    min_play_ratio: float = 0.10
    min_user_events: int = 3
    min_context_events: int = 1

    recent_history_n: int = 50
    recent_decay: float = 0.93

    top_k: int = 50
    query_batch_size: int = 128

    # 0 表示不排除最近听过的歌曲。你的目标允许重复风格/情绪，默认不排除。
    filter_recent_items_n: int = 0

    # 默认同时生成排序模型需要的训练、验证和测试候选。
    splits: Tuple[str, ...] = ("train", "val", "test")

    # 仅用于快速调试；0 表示不限制。
    max_samples_per_split: int = 0


REQUIRED_HISTORY_COLUMNS = {
    "user_id",
    "history_id",
    "start_time",
    "item_id",
    "style_tag",
    "mood_tag",
    "played_seconds",
    "play_ratio",
}

REQUIRED_INDEX_COLUMNS = {
    "embedding_row_id",
    "item_id",
    "style_tag",
    "mood_tag",
}


# ============================================================
# 3. 参数解析
# ============================================================

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate M3E embedding recall candidates for train/val/test."
    )
    parser.add_argument(
        "--history-data",
        default="",
        help="播放历史 CSV、包含历史 CSV 的目录或 ZIP；为空时自动在 data 下查找。",
    )
    parser.add_argument(
        "--embedding-npy",
        default="",
        help="song_embedding_m3e_base.npy 路径；为空时自动在 data 下查找。",
    )
    parser.add_argument(
        "--embedding-index",
        default="",
        help="song_embedding_index.csv 路径；为空时自动在 data 下查找。",
    )
    parser.add_argument(
        "--output-dir",
        default=str(DEFAULT_OUTPUT_DIR),
        help="输出目录。",
    )

    parser.add_argument("--train-ratio", type=float, default=0.70)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--min-played-seconds", type=float, default=15.0)
    parser.add_argument("--min-play-ratio", type=float, default=0.10)
    parser.add_argument("--min-user-events", type=int, default=3)
    parser.add_argument("--min-context-events", type=int, default=1)

    parser.add_argument("--recent-history-n", type=int, default=50)
    parser.add_argument("--recent-decay", type=float, default=0.93)
    parser.add_argument("--top-k", type=int, default=50)
    parser.add_argument("--query-batch-size", type=int, default=128)
    parser.add_argument("--filter-recent-items-n", type=int, default=0)
    parser.add_argument(
        "--splits",
        default="train,val,test",
        help="需要生成的切分，使用逗号分隔，例如 train,val,test 或 val,test。",
    )
    parser.add_argument(
        "--max-samples-per-split",
        type=int,
        default=0,
        help="调试用；每个切分最多处理多少个样本，0 表示全部。",
    )
    parser.add_argument(
        "--device",
        default="auto",
        choices=["auto", "cpu", "cuda", "mps"],
    )
    return parser.parse_args()


def choose_device(name: str) -> torch.device:
    if name == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("请求使用 CUDA，但当前 PyTorch 无法访问 NVIDIA GPU。")
    if name == "mps" and not (
        hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
    ):
        raise RuntimeError("请求使用 MPS，但当前环境不可用。")
    return torch.device(name)


def parse_splits(text: str) -> Tuple[str, ...]:
    values = tuple(part.strip().lower() for part in text.split(",") if part.strip())
    allowed = {"train", "val", "test"}
    if not values:
        raise ValueError("--splits 不能为空。")
    unknown = sorted(set(values) - allowed)
    if unknown:
        raise ValueError(f"未知 split：{unknown}；仅支持 train、val、test。")
    # 保持用户输入顺序并去重。
    return tuple(dict.fromkeys(values))


# ============================================================
# 4. 文件发现与读取
# ============================================================

def first_existing(paths: Iterable[Path]) -> Optional[Path]:
    for path in paths:
        if path.exists():
            return path.resolve()
    return None


def discover_file(data_dir: Path, names: Sequence[str], suffix: str) -> Path:
    exact = first_existing(data_dir / name for name in names)
    if exact is not None:
        return exact

    lowered_names = {name.lower() for name in names}
    candidates = [
        path
        for path in data_dir.rglob(f"*{suffix}")
        if path.name.lower() in lowered_names
    ]
    if not candidates:
        # 第二层兜底：文件名可能带有 (1)、(2) 等后缀。
        if "index" in " ".join(names).lower():
            candidates = list(data_dir.rglob("*embedding*index*.csv"))
        elif suffix == ".npy":
            candidates = list(data_dir.rglob("*m3e*base*.npy"))

    if not candidates:
        raise FileNotFoundError(
            f"无法在 {data_dir} 下找到文件，候选名称：{list(names)}"
        )

    # 优先选择路径更短、名称更接近标准名的文件。
    candidates = sorted(candidates, key=lambda p: (len(p.parts), len(p.name), p.name))
    return candidates[0].resolve()


def discover_history_source(data_dir: Path) -> Path:
    preferred = [
        data_dir / "all_users_music_history.csv",
        data_dir / "IVI_data_music" / "all_users_music_history.csv",
        data_dir / "IVI_14Users_MusicOnly_LabeledHistory.zip",
    ]
    exact = first_existing(preferred)
    if exact is not None:
        return exact

    csv_candidates = sorted(
        data_dir.rglob("all_users_music_history.csv"),
        key=lambda p: (len(p.parts), len(str(p))),
    )
    if csv_candidates:
        return csv_candidates[0].resolve()

    zip_candidates = sorted(
        [path for path in data_dir.rglob("*.zip") if "history" in path.name.lower()],
        key=lambda p: (len(p.parts), len(str(p))),
    )
    if zip_candidates:
        return zip_candidates[0].resolve()

    # 最后尝试由 user_*.csv 合并。
    user_files = list(data_dir.rglob("user_*.csv"))
    if user_files:
        return data_dir.resolve()

    raise FileNotFoundError(
        f"无法在 {data_dir} 下找到 all_users_music_history.csv、历史 ZIP 或 user_*.csv。"
    )


def _read_history_csv(path_or_buffer) -> pd.DataFrame:
    df = pd.read_csv(path_or_buffer, encoding="utf-8-sig")
    missing = REQUIRED_HISTORY_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(f"历史数据缺少字段：{sorted(missing)}")
    return df


def load_history(source: Path) -> Tuple[pd.DataFrame, List[str]]:
    source = source.expanduser().resolve()
    source_files: List[str] = []

    if source.is_file() and source.suffix.lower() == ".csv":
        source_files.append(str(source))
        df = _read_history_csv(source)
    elif source.is_file() and source.suffix.lower() == ".zip":
        with zipfile.ZipFile(source) as zf:
            names = zf.namelist()
            merged_names = [
                name for name in names if name.lower().endswith("all_users_music_history.csv")
            ]
            if merged_names:
                name = sorted(merged_names, key=len)[0]
                source_files.append(f"{source}!/{name}")
                with zf.open(name) as fp:
                    df = _read_history_csv(fp)
            else:
                user_names = sorted(
                    [
                        name
                        for name in names
                        if Path(name).name.lower().startswith("user_")
                        and name.lower().endswith(".csv")
                    ]
                )
                if not user_names:
                    raise FileNotFoundError("ZIP 中没有找到历史 CSV。")
                parts = []
                for name in user_names:
                    source_files.append(f"{source}!/{name}")
                    with zf.open(name) as fp:
                        parts.append(_read_history_csv(fp))
                df = pd.concat(parts, ignore_index=True)
    elif source.is_dir():
        merged = sorted(source.rglob("all_users_music_history.csv"), key=lambda p: len(str(p)))
        if merged:
            source_files.append(str(merged[0]))
            df = _read_history_csv(merged[0])
        else:
            user_files = sorted(source.rglob("user_*.csv"))
            if not user_files:
                raise FileNotFoundError(f"目录中没有找到历史 CSV：{source}")
            parts = []
            for path in user_files:
                source_files.append(str(path))
                parts.append(_read_history_csv(path))
            df = pd.concat(parts, ignore_index=True)
    else:
        raise FileNotFoundError(f"历史数据路径不存在或格式不支持：{source}")

    df = df.copy()
    df["start_time"] = pd.to_datetime(df["start_time"], errors="coerce")
    for col in ["user_id", "history_id", "item_id"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    for col in ["played_seconds", "play_ratio"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(
        subset=[
            "user_id",
            "history_id",
            "start_time",
            "item_id",
            "style_tag",
            "mood_tag",
            "played_seconds",
            "play_ratio",
        ]
    ).copy()
    df["user_id"] = df["user_id"].astype(np.int64)
    df["history_id"] = df["history_id"].astype(np.int64)
    df["item_id"] = df["item_id"].astype(np.int64)
    df["style_tag"] = df["style_tag"].astype(str)
    df["mood_tag"] = df["mood_tag"].astype(str)
    df = df.sort_values(["user_id", "start_time", "history_id"], kind="stable")
    df = df.reset_index(drop=True)
    return df, source_files


def load_embedding_data(
    npy_path: Path,
    index_path: Path,
) -> Tuple[np.ndarray, pd.DataFrame, Dict[int, int]]:
    embeddings = np.load(npy_path)
    if embeddings.ndim != 2:
        raise ValueError(f"Embedding 必须是二维矩阵，当前形状：{embeddings.shape}")
    embeddings = np.asarray(embeddings, dtype=np.float32)

    index_df = pd.read_csv(index_path, encoding="utf-8-sig")
    missing = REQUIRED_INDEX_COLUMNS - set(index_df.columns)
    if missing:
        raise ValueError(f"Embedding 索引缺少字段：{sorted(missing)}")

    index_df = index_df.copy()
    index_df["embedding_row_id"] = pd.to_numeric(
        index_df["embedding_row_id"], errors="raise"
    ).astype(np.int64)
    index_df["item_id"] = pd.to_numeric(index_df["item_id"], errors="raise").astype(
        np.int64
    )
    index_df["style_tag"] = index_df["style_tag"].astype(str)
    index_df["mood_tag"] = index_df["mood_tag"].astype(str)
    if "song_artist" not in index_df.columns:
        index_df["song_artist"] = ""
    index_df["song_artist"] = index_df["song_artist"].fillna("").astype(str)

    index_df = index_df.sort_values("embedding_row_id", kind="stable").reset_index(drop=True)
    expected_ids = np.arange(len(index_df), dtype=np.int64)
    if not np.array_equal(index_df["embedding_row_id"].to_numpy(), expected_ids):
        raise ValueError("embedding_row_id 必须从 0 开始连续，并与 .npy 行顺序一致。")
    if len(index_df) != embeddings.shape[0]:
        raise ValueError(
            f"索引行数 {len(index_df)} 与向量行数 {embeddings.shape[0]} 不一致。"
        )
    if index_df["item_id"].duplicated().any():
        duplicated = index_df.loc[index_df["item_id"].duplicated(), "item_id"].head(10)
        raise ValueError(f"Embedding 索引存在重复 item_id，例如：{duplicated.tolist()}")
    if not np.isfinite(embeddings).all():
        raise ValueError("Embedding 中包含 NaN 或无穷值。")

    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    valid = norms[:, 0] > 0
    if not valid.all():
        bad = np.flatnonzero(~valid)[:10].tolist()
        raise ValueError(f"Embedding 中存在全零向量，行号示例：{bad}")
    embeddings = embeddings / norms

    item_to_row = {
        int(item_id): int(row_id)
        for item_id, row_id in zip(index_df["item_id"], index_df["embedding_row_id"])
    }
    return embeddings.astype(np.float32, copy=False), index_df, item_to_row


# ============================================================
# 5. 数据过滤与时间切分
# ============================================================

def filter_history(df: pd.DataFrame, cfg: RecallConfig) -> pd.DataFrame:
    filtered = df[
        df["played_seconds"].ge(cfg.min_played_seconds)
        & df["play_ratio"].ge(cfg.min_play_ratio)
    ].copy()
    counts = filtered.groupby("user_id")["item_id"].transform("size")
    filtered = filtered[counts.ge(cfg.min_user_events)].copy()
    filtered = filtered.sort_values(
        ["user_id", "start_time", "history_id"], kind="stable"
    ).reset_index(drop=True)
    if filtered.empty:
        raise ValueError("应用播放过滤条件后没有剩余记录。")
    return filtered


def split_name_for_position(target_pos: int, train_end: int, val_end: int) -> str:
    if target_pos < train_end:
        return "train"
    if target_pos < val_end:
        return "val"
    return "test"


def compute_boundaries(
    df: pd.DataFrame,
    cfg: RecallConfig,
) -> Tuple[Dict[int, Tuple[int, int]], pd.DataFrame]:
    if cfg.train_ratio <= 0 or cfg.val_ratio <= 0:
        raise ValueError("train_ratio 和 val_ratio 必须大于 0。")
    if cfg.train_ratio + cfg.val_ratio >= 1:
        raise ValueError("train_ratio + val_ratio 必须小于 1。")

    boundaries: Dict[int, Tuple[int, int]] = {}
    rows: List[dict] = []
    for user_id, group in df.groupby("user_id", sort=True):
        n = len(group)
        if n < cfg.min_user_events:
            continue
        train_end = max(1, int(math.floor(n * cfg.train_ratio)))
        val_end = max(
            train_end + 1,
            int(math.floor(n * (cfg.train_ratio + cfg.val_ratio))),
        )
        val_end = min(val_end, n - 1)
        boundaries[int(user_id)] = (train_end, val_end)
        rows.append(
            {
                "user_id": int(user_id),
                "total_events": n,
                "train_events": train_end,
                "val_events": val_end - train_end,
                "test_events": n - val_end,
            }
        )
    if not boundaries:
        raise ValueError("没有用户能够完成时间切分。")
    return boundaries, pd.DataFrame(rows)


# ============================================================
# 6. 构造滚动用户兴趣向量
# ============================================================

def build_query_vector(
    history_before_target: pd.DataFrame,
    embeddings: np.ndarray,
    item_to_row: Mapping[int, int],
    recent_history_n: int,
    recent_decay: float,
) -> Tuple[Optional[np.ndarray], int]:
    if history_before_target.empty:
        return None, 0

    recent = history_before_target.tail(recent_history_n)
    row_ids: List[int] = []
    play_weights: List[float] = []

    # 只保留有 M3E 向量的历史歌曲。
    for item_id, play_ratio in zip(recent["item_id"], recent["play_ratio"]):
        row_id = item_to_row.get(int(item_id))
        if row_id is None:
            continue
        row_ids.append(int(row_id))
        # 播放质量只作为轻量权重，避免完全播放和刚过阈值的播放等价。
        ratio = float(np.clip(play_ratio, 0.0, 1.0))
        play_weights.append(0.5 + 0.5 * ratio)

    n = len(row_ids)
    if n == 0:
        return None, 0

    ages = np.arange(n - 1, -1, -1, dtype=np.float32)
    recency_weights = np.power(np.float32(recent_decay), ages)
    weights = recency_weights * np.asarray(play_weights, dtype=np.float32)
    weight_sum = float(weights.sum())
    if weight_sum <= 0:
        return None, 0

    query = (embeddings[np.asarray(row_ids)] * weights[:, None]).sum(axis=0)
    query /= weight_sum
    norm = float(np.linalg.norm(query))
    if norm <= 0 or not np.isfinite(norm):
        return None, 0
    query = (query / norm).astype(np.float32, copy=False)
    return query, n


def build_queries(
    history: pd.DataFrame,
    boundaries: Mapping[int, Tuple[int, int]],
    embeddings: np.ndarray,
    item_to_row: Mapping[int, int],
    cfg: RecallConfig,
) -> Tuple[Dict[str, np.ndarray], Dict[str, List[dict]], Dict[str, int]]:
    query_vectors: Dict[str, List[np.ndarray]] = {split: [] for split in cfg.splits}
    query_meta: Dict[str, List[dict]] = {split: [] for split in cfg.splits}
    expected_counts: Dict[str, int] = {split: 0 for split in cfg.splits}

    per_split_limit = cfg.max_samples_per_split

    for user_id, user_df in history.groupby("user_id", sort=True):
        user_id_int = int(user_id)
        if user_id_int not in boundaries:
            continue
        train_end, val_end = boundaries[user_id_int]
        user_df = user_df.reset_index(drop=True)

        seen_before: Set[int] = set()
        for target_pos in range(len(user_df)):
            if target_pos > 0:
                # 在处理 target_pos 前，把 target_pos-1 加入“已经发生”的集合。
                seen_before.add(int(user_df.iloc[target_pos - 1]["item_id"]))

            split = split_name_for_position(target_pos, train_end, val_end)
            if split not in cfg.splits:
                continue
            if target_pos < cfg.min_context_events:
                continue

            expected_counts[split] += 1
            if per_split_limit > 0 and len(query_meta[split]) >= per_split_limit:
                continue

            history_before = user_df.iloc[:target_pos]
            query, known_context_count = build_query_vector(
                history_before_target=history_before,
                embeddings=embeddings,
                item_to_row=item_to_row,
                recent_history_n=cfg.recent_history_n,
                recent_decay=cfg.recent_decay,
            )
            if query is None:
                continue

            target = user_df.iloc[target_pos]
            recent_items: Set[int] = set()
            if cfg.filter_recent_items_n > 0:
                recent_items = set(
                    history_before["item_id"]
                    .tail(cfg.filter_recent_items_n)
                    .astype(np.int64)
                    .tolist()
                )

            query_vectors[split].append(query)
            query_meta[split].append(
                {
                    "sample_id": f"{split}_u{user_id_int}_p{target_pos}",
                    "split": split,
                    "user_id": user_id_int,
                    "target_position": int(target_pos),
                    "target_history_id": int(target["history_id"]),
                    "target_time": pd.Timestamp(target["start_time"]),
                    "true_item_id": int(target["item_id"]),
                    "true_style_tag": str(target["style_tag"]),
                    "true_mood_tag": str(target["mood_tag"]),
                    "known_context_count": int(known_context_count),
                    # 使用不可变集合，供候选特征 seen_before_target 使用。
                    "seen_before_target": frozenset(seen_before),
                    "recent_items": frozenset(recent_items),
                }
            )

    arrays: Dict[str, np.ndarray] = {}
    for split in cfg.splits:
        if query_vectors[split]:
            arrays[split] = np.stack(query_vectors[split]).astype(np.float32, copy=False)
        else:
            arrays[split] = np.empty((0, embeddings.shape[1]), dtype=np.float32)
    return arrays, query_meta, expected_counts


# ============================================================
# 7. 向量检索与结果输出
# ============================================================

def topk_embedding_search(
    queries: np.ndarray,
    catalog_embeddings: np.ndarray,
    query_meta: Sequence[dict],
    index_df: pd.DataFrame,
    cfg: RecallConfig,
    device: torch.device,
) -> pd.DataFrame:
    if len(queries) == 0:
        return pd.DataFrame()

    catalog_tensor = torch.from_numpy(catalog_embeddings).to(device)
    item_ids = index_df["item_id"].to_numpy(np.int64)
    song_artists = index_df["song_artist"].to_numpy(object)
    styles = index_df["style_tag"].to_numpy(object)
    moods = index_df["mood_tag"].to_numpy(object)

    k = min(max(1, cfg.top_k), len(index_df))
    rows: List[dict] = []

    for batch_start in range(0, len(queries), cfg.query_batch_size):
        batch_end = min(batch_start + cfg.query_batch_size, len(queries))
        query_tensor = torch.from_numpy(queries[batch_start:batch_end]).to(device)

        with torch.inference_mode():
            # 两边均已 L2 归一化，因此点积就是余弦相似度。
            scores = query_tensor @ catalog_tensor.T

            if cfg.filter_recent_items_n > 0:
                for local_i, meta in enumerate(query_meta[batch_start:batch_end]):
                    recent_items = meta["recent_items"]
                    if recent_items:
                        mask = np.isin(item_ids, list(recent_items))
                        if mask.any():
                            mask_t = torch.from_numpy(mask).to(device)
                            scores[local_i, mask_t] = -torch.inf

            top_scores, top_indices = torch.topk(scores, k=k, dim=1)

        top_scores_np = top_scores.detach().cpu().numpy()
        top_indices_np = top_indices.detach().cpu().numpy()

        for local_i, meta in enumerate(query_meta[batch_start:batch_end]):
            seen_before = meta["seen_before_target"]
            true_style = meta["true_style_tag"]
            true_mood = meta["true_mood_tag"]
            true_item = int(meta["true_item_id"])

            for rank, (score, row_id) in enumerate(
                zip(top_scores_np[local_i], top_indices_np[local_i]), start=1
            ):
                candidate_item = int(item_ids[row_id])
                candidate_style = str(styles[row_id])
                candidate_mood = str(moods[row_id])
                joint_label = int(
                    candidate_style == true_style and candidate_mood == true_mood
                )
                rows.append(
                    {
                        "sample_id": meta["sample_id"],
                        "split": meta["split"],
                        "user_id": meta["user_id"],
                        "target_position": meta["target_position"],
                        "target_history_id": meta["target_history_id"],
                        "target_time": meta["target_time"],
                        "rank": rank,
                        "item_id": candidate_item,
                        "song_artist": str(song_artists[row_id]),
                        "style_tag": candidate_style,
                        "mood_tag": candidate_mood,
                        "recall_source": "m3e_embedding",
                        "embedding_score": float(score),
                        "known_context_count": meta["known_context_count"],
                        "seen_before_target": int(candidate_item in seen_before),
                        "true_item_id": true_item,
                        "true_style_tag": true_style,
                        "true_mood_tag": true_mood,
                        "joint_label": joint_label,
                        "exact_item_label": int(candidate_item == true_item),
                    }
                )

        print(
            f"  已检索 {batch_end}/{len(queries)} 个样本",
            end="\r" if batch_end < len(queries) else "\n",
            flush=True,
        )

    return pd.DataFrame(rows)


# ============================================================
# 8. 指标计算
# ============================================================

def compute_metrics(
    recall_df: pd.DataFrame,
    expected_samples: int,
    top_k: int,
) -> dict:
    if recall_df.empty:
        return {
            "expected_samples": int(expected_samples),
            "scored_samples": 0,
            "query_coverage": 0.0,
        }

    recall_df = recall_df.sort_values(["sample_id", "rank"], kind="stable")
    grouped = recall_df.groupby("sample_id", sort=False)
    first = grouped.first()
    scored_samples = len(first)

    style_hit_1 = (first["style_tag"] == first["true_style_tag"]).mean()
    mood_hit_1 = (first["mood_tag"] == first["true_mood_tag"]).mean()
    joint_hit_1 = first["joint_label"].mean()
    exact_item_hit_1 = first["exact_item_label"].mean()

    metrics = {
        "expected_samples": int(expected_samples),
        "scored_samples": int(scored_samples),
        "query_coverage": float(scored_samples / expected_samples)
        if expected_samples > 0
        else 0.0,
        "style_hit_at_1": float(style_hit_1),
        "mood_hit_at_1": float(mood_hit_1),
        "joint_hit_at_1": float(joint_hit_1),
        "exact_item_hit_at_1": float(exact_item_hit_1),
        "mean_candidate_count": float(grouped.size().mean()),
    }

    for cutoff in sorted({10, 20, 50, int(top_k)}):
        if cutoff <= 0:
            continue
        subset = recall_df[recall_df["rank"].le(cutoff)]
        joint_any = subset.groupby("sample_id")["joint_label"].max()
        exact_any = subset.groupby("sample_id")["exact_item_label"].max()
        metrics[f"joint_recall_at_{cutoff}"] = float(joint_any.mean())
        metrics[f"exact_item_recall_at_{cutoff}"] = float(exact_any.mean())

    return metrics


def save_json(data: object, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fp:
        json.dump(data, fp, ensure_ascii=False, indent=2, default=str)


# ============================================================
# 9. 主流程
# ============================================================

def main() -> None:
    args = parse_args()
    splits = parse_splits(args.splits)
    cfg = RecallConfig(
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        min_played_seconds=args.min_played_seconds,
        min_play_ratio=args.min_play_ratio,
        min_user_events=args.min_user_events,
        min_context_events=args.min_context_events,
        recent_history_n=args.recent_history_n,
        recent_decay=args.recent_decay,
        top_k=args.top_k,
        query_batch_size=args.query_batch_size,
        filter_recent_items_n=args.filter_recent_items_n,
        splits=splits,
        max_samples_per_split=args.max_samples_per_split,
    )

    if cfg.recent_history_n <= 0:
        raise ValueError("recent_history_n 必须大于 0。")
    if not (0 < cfg.recent_decay <= 1):
        raise ValueError("recent_decay 必须位于 (0, 1]。")
    if cfg.top_k <= 0 or cfg.query_batch_size <= 0:
        raise ValueError("top_k 和 query_batch_size 必须大于 0。")

    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    history_source = (
        Path(args.history_data).expanduser().resolve()
        if args.history_data
        else discover_history_source(DATA_DIR)
    )
    embedding_npy = (
        Path(args.embedding_npy).expanduser().resolve()
        if args.embedding_npy
        else discover_file(
            DATA_DIR,
            names=["song_embedding_m3e_base.npy"],
            suffix=".npy",
        )
    )
    embedding_index = (
        Path(args.embedding_index).expanduser().resolve()
        if args.embedding_index
        else discover_file(
            DATA_DIR,
            names=[
                "song_embedding_index.csv",
                "song_embedding_index(1).csv",
                "song_embedding_index(2).csv",
            ],
            suffix=".csv",
        )
    )

    device = choose_device(args.device)

    print("项目根目录：", PROJECT_ROOT)
    print("数据目录：", DATA_DIR)
    print("历史数据：", history_source)
    print("向量文件：", embedding_npy)
    print("索引文件：", embedding_index)
    print("输出目录：", output_dir)
    print("计算设备：", device)
    print("生成切分：", ", ".join(cfg.splits))

    history, source_files = load_history(history_source)
    history = filter_history(history, cfg)
    embeddings, index_df, item_to_row = load_embedding_data(
        embedding_npy,
        embedding_index,
    )
    boundaries, split_summary = compute_boundaries(history, cfg)

    print(f"有效播放记录：{len(history)}")
    print(f"用户数量：{history['user_id'].nunique()}")
    print(f"歌曲向量数量：{len(index_df)}，维度：{embeddings.shape[1]}")
    history_embedding_coverage = history["item_id"].isin(item_to_row).mean()
    print(f"历史歌曲向量覆盖率：{history_embedding_coverage:.4%}")

    queries_by_split, meta_by_split, expected_counts = build_queries(
        history=history,
        boundaries=boundaries,
        embeddings=embeddings,
        item_to_row=item_to_row,
        cfg=cfg,
    )

    metrics_by_split: Dict[str, dict] = {}
    output_files: Dict[str, str] = {}

    for split in cfg.splits:
        queries = queries_by_split[split]
        meta = meta_by_split[split]
        print(
            f"\n正在生成 {split} Embedding 召回："
            f"可评分样本 {len(queries)} / 预期样本 {expected_counts[split]}"
        )
        recall_df = topk_embedding_search(
            queries=queries,
            catalog_embeddings=embeddings,
            query_meta=meta,
            index_df=index_df,
            cfg=cfg,
            device=device,
        )

        output_path = output_dir / f"embedding_recall_{split}.csv"
        recall_df.to_csv(output_path, index=False, encoding="utf-8-sig")
        output_files[split] = str(output_path)

        metrics = compute_metrics(
            recall_df=recall_df,
            expected_samples=expected_counts[split],
            top_k=cfg.top_k,
        )
        metrics_by_split[split] = metrics
        print(json.dumps(metrics, ensure_ascii=False, indent=2))

    run_metrics = {
        "data_source": str(history_source),
        "source_files": source_files,
        "embedding_npy": str(embedding_npy),
        "embedding_index": str(embedding_index),
        "embedding_shape": list(embeddings.shape),
        "history_embedding_coverage": float(history_embedding_coverage),
        "device": str(device),
        "config": asdict(cfg),
        "split_summary": split_summary.to_dict(orient="records"),
        "metrics": metrics_by_split,
        "output_files": output_files,
    }
    metrics_path = output_dir / "embedding_metrics.json"
    save_json(run_metrics, metrics_path)

    print("\n全部完成，仅生成以下必要文件：")
    for split in cfg.splits:
        print(output_dir / f"embedding_recall_{split}.csv")
    print(metrics_path)


if __name__ == "__main__":
    main()