#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
用户画像风格+情绪召回（统计版）

功能：
1. 每个用户按时间顺序切分为 70% train、15% val、15% test。
2. 对每个目标时刻，只使用该时刻之前已经发生的播放记录，避免未来信息泄漏。
3. 直接统计“风格+情绪组合”，融合长期画像、近期画像和训练集全局先验。
4. 用户记录较少时自动提高全局先验占比，作为稳定兜底。
5. 只从该用户目标时刻之前听过的歌曲中召回 Top-K，适合作为个性化历史偏好一路。
6. 输出可直接与 GRU、热门时间段、M3E Embedding 候选合并的 train/val/test 文件。
7. 只生成必要文件，不输出中间画像表。

默认目录结构：

benteng-song/
├── data/
│   ├── IVI_data_music/all_users_music_history.csv
│   │   （也支持 data 下其他同名 CSV、历史 ZIP 或 user_*.csv）
│   └── recall_and_candicate_pool/
│       └── user_profile_recall/
│           ├── user_profile_recall_train.csv
│           ├── user_profile_recall_val.csv
│           ├── user_profile_recall_test.csv
│           └── user_profile_metrics.json
└── GRU/、profile/ 或项目根目录/
    └── user_profile_style_mood_recall.py

直接运行：
    python user_profile_style_mood_recall.py

只生成验证集和测试集：
    python user_profile_style_mood_recall.py --splits val,test

快速检查：
    python user_profile_style_mood_recall.py --max-samples-per-split 100
"""

from __future__ import annotations

import argparse
import json
import math
import zipfile
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd


# ============================================================
# 1. 相对路径
# ============================================================

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
INPUT_DIR = PROJECT_ROOT / "data/IVI_data_music"

DATA_DIR = PROJECT_ROOT / "data"
DEFAULT_OUTPUT_DIR = DATA_DIR / "recall_and_candicate_pool" / "user_profile_recall"


# ============================================================
# 2. 配置
# ============================================================

@dataclass(frozen=True)
class RecallConfig:
    # 与当前 GRU / Embedding 实验保持一致。
    train_ratio: float = 0.70
    val_ratio: float = 0.15

    # 有效播放过滤。
    min_played_seconds: float = 15.0
    min_play_ratio: float = 0.10
    min_user_events: int = 3
    min_context_events: int = 1

    # 画像设置。
    recent_history_n: int = 50
    recent_decay: float = 0.93
    long_profile_weight: float = 0.35
    recent_profile_weight: float = 0.65

    # 用户数据量对应的个性化画像可信度。
    # 少于 small_history_threshold：个性化权重 low_personal_weight。
    # 少于 medium_history_threshold：个性化权重 medium_personal_weight。
    # 其余：个性化权重 high_personal_weight。
    small_history_threshold: int = 50
    medium_history_threshold: int = 200
    low_personal_weight: float = 0.20
    medium_personal_weight: float = 0.50
    high_personal_weight: float = 0.80

    # 歌曲排序分数。
    weight_combo_profile: float = 0.60
    weight_song_frequency: float = 0.25
    weight_song_recency: float = 0.15
    song_recency_decay: float = 0.97

    top_k: int = 50
    max_songs_per_combo: int = 20

    # 默认生成最终排序需要的三个切分。
    splits: Tuple[str, ...] = ("train", "val", "test")

    # 调试用；0 表示不限制。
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
    "profile_score",
    "profile_combo_score",
    "long_combo_score",
    "recent_combo_score",
    "global_combo_score",
    "personal_profile_weight",
    "user_song_frequency_score",
    "user_song_recency_score",
    "history_event_count",
    "seen_before_target",
    "true_item_id",
    "true_style_tag",
    "true_mood_tag",
    "joint_label",
    "exact_item_label",
]


# ============================================================
# 3. 参数解析
# ============================================================

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate user-profile style+mood recall candidates."
    )
    parser.add_argument(
        "--history-data",
        default="",
        help="历史 CSV、包含历史 CSV 的目录或 ZIP；为空时自动在 data 下查找。",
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
    parser.add_argument("--long-profile-weight", type=float, default=0.35)
    parser.add_argument("--recent-profile-weight", type=float, default=0.65)

    parser.add_argument("--small-history-threshold", type=int, default=50)
    parser.add_argument("--medium-history-threshold", type=int, default=200)
    parser.add_argument("--low-personal-weight", type=float, default=0.20)
    parser.add_argument("--medium-personal-weight", type=float, default=0.50)
    parser.add_argument("--high-personal-weight", type=float, default=0.80)

    parser.add_argument("--weight-combo-profile", type=float, default=0.60)
    parser.add_argument("--weight-song-frequency", type=float, default=0.25)
    parser.add_argument("--weight-song-recency", type=float, default=0.15)
    parser.add_argument("--song-recency-decay", type=float, default=0.97)

    parser.add_argument("--top-k", type=int, default=50)
    parser.add_argument("--max-songs-per-combo", type=int, default=20)
    parser.add_argument(
        "--splits",
        default="train,val,test",
        help="需要生成的切分，逗号分隔，例如 train,val,test 或 val,test。",
    )
    parser.add_argument(
        "--max-samples-per-split",
        type=int,
        default=0,
        help="调试用；每个切分最多处理多少个样本，0 表示全部。",
    )
    return parser.parse_args()


def parse_splits(text: str) -> Tuple[str, ...]:
    values = tuple(part.strip().lower() for part in text.split(",") if part.strip())
    allowed = {"train", "val", "test"}
    if not values:
        raise ValueError("--splits 不能为空。")
    unknown = sorted(set(values) - allowed)
    if unknown:
        raise ValueError(f"未知 split：{unknown}；仅支持 train、val、test。")
    return tuple(dict.fromkeys(values))


def validate_config(cfg: RecallConfig) -> None:
    if cfg.train_ratio <= 0 or cfg.val_ratio <= 0:
        raise ValueError("train_ratio 和 val_ratio 必须大于 0。")
    if cfg.train_ratio + cfg.val_ratio >= 1:
        raise ValueError("train_ratio + val_ratio 必须小于 1。")
    if cfg.recent_history_n <= 0:
        raise ValueError("recent_history_n 必须大于 0。")
    if not 0 < cfg.recent_decay <= 1:
        raise ValueError("recent_decay 必须在 (0, 1]。")
    if not 0 < cfg.song_recency_decay <= 1:
        raise ValueError("song_recency_decay 必须在 (0, 1]。")
    if cfg.top_k <= 0:
        raise ValueError("top_k 必须大于 0。")
    if cfg.small_history_threshold < 1:
        raise ValueError("small_history_threshold 必须大于 0。")
    if cfg.medium_history_threshold <= cfg.small_history_threshold:
        raise ValueError("medium_history_threshold 必须大于 small_history_threshold。")

    profile_sum = cfg.long_profile_weight + cfg.recent_profile_weight
    if not np.isclose(profile_sum, 1.0, atol=1e-6):
        raise ValueError(
            f"long_profile_weight + recent_profile_weight 应为 1，当前为 {profile_sum}。"
        )

    song_sum = (
        cfg.weight_combo_profile
        + cfg.weight_song_frequency
        + cfg.weight_song_recency
    )
    if not np.isclose(song_sum, 1.0, atol=1e-6):
        raise ValueError(f"三项歌曲排序权重应为 1，当前为 {song_sum}。")

    for name, value in [
        ("low_personal_weight", cfg.low_personal_weight),
        ("medium_personal_weight", cfg.medium_personal_weight),
        ("high_personal_weight", cfg.high_personal_weight),
    ]:
        if not 0 <= value <= 1:
            raise ValueError(f"{name} 必须在 [0, 1]。")


# ============================================================
# 4. 文件发现与历史读取
# ============================================================

def first_existing(paths: Iterable[Path]) -> Optional[Path]:
    for path in paths:
        if path.exists():
            return path.resolve()
    return None


def discover_history_source(data_dir: Path) -> Path:
    preferred = [
        data_dir / "all_users_music_history.csv",
        data_dir / "IVI_data_music" / "all_users_music_history.csv",
        data_dir / "IVI_14Users_MusicOnly_LabeledHistory.zip",
    ]
    exact = first_existing(preferred)
    if exact is not None:
        return exact

    merged = sorted(
        data_dir.rglob("all_users_music_history.csv"),
        key=lambda p: (len(p.parts), len(str(p))),
    )
    if merged:
        return merged[0].resolve()

    zips = sorted(
        [path for path in data_dir.rglob("*.zip") if "history" in path.name.lower()],
        key=lambda p: (len(p.parts), len(str(p))),
    )
    if zips:
        return zips[0].resolve()

    if list(data_dir.rglob("user_*.csv")):
        return data_dir.resolve()

    raise FileNotFoundError(
        f"无法在 {data_dir} 下找到 all_users_music_history.csv、历史 ZIP 或 user_*.csv。"
    )


def read_history_csv(path_or_buffer) -> pd.DataFrame:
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
        df = read_history_csv(source)

    elif source.is_file() and source.suffix.lower() == ".zip":
        with zipfile.ZipFile(source) as zf:
            names = zf.namelist()
            merged_names = [
                name
                for name in names
                if name.lower().endswith("all_users_music_history.csv")
            ]
            if merged_names:
                name = sorted(merged_names, key=len)[0]
                source_files.append(f"{source}!/{name}")
                with zf.open(name) as fp:
                    df = read_history_csv(fp)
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
                        parts.append(read_history_csv(fp))
                df = pd.concat(parts, ignore_index=True)

    elif source.is_dir():
        merged = sorted(
            source.rglob("all_users_music_history.csv"), key=lambda p: len(str(p))
        )
        if merged:
            source_files.append(str(merged[0]))
            df = read_history_csv(merged[0])
        else:
            user_files = sorted(source.rglob("user_*.csv"))
            if not user_files:
                raise FileNotFoundError(f"目录中没有找到历史 CSV：{source}")
            parts = []
            for path in user_files:
                source_files.append(str(path))
                parts.append(read_history_csv(path))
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
    df["play_ratio"] = df["play_ratio"].clip(lower=0.0, upper=1.0)

    # 与 Embedding 路线一致：有效播放越完整，画像权重略高。
    df["event_weight"] = 0.5 + 0.5 * df["play_ratio"]

    df = df.sort_values(["user_id", "start_time", "history_id"], kind="stable")
    return df.reset_index(drop=True), source_files


# ============================================================
# 5. 过滤、切分和全局先验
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
                "total_events": int(n),
                "train_events": int(train_end),
                "val_events": int(val_end - train_end),
                "test_events": int(n - val_end),
            }
        )

    if not boundaries:
        raise ValueError("没有用户能够完成时间切分。")
    return boundaries, pd.DataFrame(rows)


def build_global_combo_prior(
    history: pd.DataFrame,
    boundaries: Mapping[int, Tuple[int, int]],
) -> Dict[Tuple[str, str], float]:
    """只使用所有用户的训练区间构造全局组合先验。"""
    train_parts: List[pd.DataFrame] = []
    for user_id, group in history.groupby("user_id", sort=True):
        user_id_int = int(user_id)
        if user_id_int not in boundaries:
            continue
        train_end, _ = boundaries[user_id_int]
        train_parts.append(group.iloc[:train_end])

    if not train_parts:
        raise ValueError("无法构造训练集全局风格情绪先验。")

    train_df = pd.concat(train_parts, ignore_index=True)
    stat = (
        train_df.groupby(["style_tag", "mood_tag"], sort=False)["event_weight"]
        .sum()
        .astype(float)
    )
    total = float(stat.sum())
    if total <= 0:
        return {}
    return {
        (str(style), str(mood)): float(weight / total)
        for (style, mood), weight in stat.items()
    }


# ============================================================
# 6. 用户画像与候选排序
# ============================================================

def personal_weight_for_history(history_count: int, cfg: RecallConfig) -> float:
    if history_count < cfg.small_history_threshold:
        return float(cfg.low_personal_weight)
    if history_count < cfg.medium_history_threshold:
        return float(cfg.medium_personal_weight)
    return float(cfg.high_personal_weight)


def recent_combo_profile(
    user_df: pd.DataFrame,
    target_pos: int,
    cfg: RecallConfig,
) -> Dict[Tuple[str, str], float]:
    start = max(0, target_pos - cfg.recent_history_n)
    recent = user_df.iloc[start:target_pos]
    if recent.empty:
        return {}

    n = len(recent)
    ages = np.arange(n - 1, -1, -1, dtype=np.float64)
    weights = (
        recent["event_weight"].to_numpy(np.float64)
        * np.power(float(cfg.recent_decay), ages)
    )

    scores: Dict[Tuple[str, str], float] = defaultdict(float)
    for style, mood, weight in zip(
        recent["style_tag"].astype(str),
        recent["mood_tag"].astype(str),
        weights,
    ):
        scores[(style, mood)] += float(weight)

    total = float(sum(scores.values()))
    if total <= 0:
        return {}
    return {key: value / total for key, value in scores.items()}


def select_top_indices_with_combo_limit(
    scores: np.ndarray,
    combo_keys: Sequence[Tuple[str, str]],
    top_k: int,
    max_per_combo: int,
) -> np.ndarray:
    if len(scores) == 0:
        return np.empty(0, dtype=np.int64)

    order = np.argsort(-scores, kind="stable")
    if max_per_combo <= 0:
        return order[:top_k]

    selected: List[int] = []
    combo_counts: Dict[Tuple[str, str], int] = defaultdict(int)

    # 第一轮：限制同一风格情绪组合垄断候选。
    for idx in order:
        key = combo_keys[int(idx)]
        if combo_counts[key] >= max_per_combo:
            continue
        selected.append(int(idx))
        combo_counts[key] += 1
        if len(selected) >= top_k:
            break

    # 第二轮：若组合限制导致候选不足，按原始分数补齐。
    if len(selected) < min(top_k, len(order)):
        selected_set = set(selected)
        for idx in order:
            idx_int = int(idx)
            if idx_int in selected_set:
                continue
            selected.append(idx_int)
            selected_set.add(idx_int)
            if len(selected) >= min(top_k, len(order)):
                break

    return np.asarray(selected, dtype=np.int64)


def generate_user_candidates(
    *,
    user_id: int,
    user_df: pd.DataFrame,
    target_pos: int,
    split: str,
    long_combo_weight: Mapping[Tuple[str, str], float],
    long_total_weight: float,
    song_weight: Mapping[int, float],
    song_last_position: Mapping[int, int],
    song_style: Mapping[int, str],
    song_mood: Mapping[int, str],
    global_combo_prior: Mapping[Tuple[str, str], float],
    cfg: RecallConfig,
) -> List[dict]:
    target = user_df.iloc[target_pos]
    history_count = int(target_pos)
    if history_count < cfg.min_context_events or not song_weight:
        return []

    recent_profile = recent_combo_profile(user_df, target_pos, cfg)
    personal_weight = personal_weight_for_history(history_count, cfg)

    candidate_items = np.fromiter(song_weight.keys(), dtype=np.int64)
    candidate_styles = np.asarray(
        [str(song_style[int(item)]) for item in candidate_items], dtype=object
    )
    candidate_moods = np.asarray(
        [str(song_mood[int(item)]) for item in candidate_items], dtype=object
    )
    combo_keys = [
        (str(style), str(mood))
        for style, mood in zip(candidate_styles, candidate_moods)
    ]

    if long_total_weight > 0:
        long_scores = np.fromiter(
            (
                float(long_combo_weight.get(key, 0.0)) / float(long_total_weight)
                for key in combo_keys
            ),
            dtype=np.float64,
            count=len(combo_keys),
        )
    else:
        long_scores = np.zeros(len(combo_keys), dtype=np.float64)

    recent_scores = np.fromiter(
        (float(recent_profile.get(key, 0.0)) for key in combo_keys),
        dtype=np.float64,
        count=len(combo_keys),
    )
    global_scores = np.fromiter(
        (float(global_combo_prior.get(key, 0.0)) for key in combo_keys),
        dtype=np.float64,
        count=len(combo_keys),
    )

    personal_scores = (
        cfg.long_profile_weight * long_scores
        + cfg.recent_profile_weight * recent_scores
    )
    profile_combo_scores = (
        personal_weight * personal_scores
        + (1.0 - personal_weight) * global_scores
    )

    raw_song_weights = np.fromiter(
        (float(song_weight[int(item)]) for item in candidate_items),
        dtype=np.float64,
        count=len(candidate_items),
    )
    max_song_weight = float(raw_song_weights.max(initial=0.0))
    if max_song_weight > 0:
        frequency_scores = raw_song_weights / max_song_weight
    else:
        frequency_scores = np.zeros_like(raw_song_weights)

    ages = np.fromiter(
        (
            max(0, target_pos - 1 - int(song_last_position[int(item)]))
            for item in candidate_items
        ),
        dtype=np.int64,
        count=len(candidate_items),
    )
    recency_scores = np.power(float(cfg.song_recency_decay), ages.astype(np.float64))

    final_scores = (
        cfg.weight_combo_profile * profile_combo_scores
        + cfg.weight_song_frequency * frequency_scores
        + cfg.weight_song_recency * recency_scores
    )

    k = min(max(1, cfg.top_k), len(candidate_items))
    selected = select_top_indices_with_combo_limit(
        final_scores,
        combo_keys,
        top_k=k,
        max_per_combo=cfg.max_songs_per_combo,
    )

    true_item = int(target["item_id"])
    true_style = str(target["style_tag"])
    true_mood = str(target["mood_tag"])
    sample_id = f"{split}_u{user_id}_p{target_pos}"

    rows: List[dict] = []
    for rank, local_idx in enumerate(selected, start=1):
        idx = int(local_idx)
        candidate_item = int(candidate_items[idx])
        candidate_style = str(candidate_styles[idx])
        candidate_mood = str(candidate_moods[idx])

        rows.append(
            {
                "sample_id": sample_id,
                "split": split,
                "user_id": int(user_id),
                "target_position": int(target_pos),
                "target_history_id": int(target["history_id"]),
                "target_time": pd.Timestamp(target["start_time"]),
                "rank": int(rank),
                "item_id": candidate_item,
                "style_tag": candidate_style,
                "mood_tag": candidate_mood,
                "recall_source": "user_profile",
                "profile_score": float(final_scores[idx]),
                "profile_combo_score": float(profile_combo_scores[idx]),
                "long_combo_score": float(long_scores[idx]),
                "recent_combo_score": float(recent_scores[idx]),
                "global_combo_score": float(global_scores[idx]),
                "personal_profile_weight": float(personal_weight),
                "user_song_frequency_score": float(frequency_scores[idx]),
                "user_song_recency_score": float(recency_scores[idx]),
                "history_event_count": int(history_count),
                "seen_before_target": 1,
                "true_item_id": true_item,
                "true_style_tag": true_style,
                "true_mood_tag": true_mood,
                "joint_label": int(
                    candidate_style == true_style and candidate_mood == true_mood
                ),
                "exact_item_label": int(candidate_item == true_item),
            }
        )

    return rows


# ============================================================
# 7. 滚动生成 train / val / test 召回
# ============================================================

def generate_all_splits(
    history: pd.DataFrame,
    boundaries: Mapping[int, Tuple[int, int]],
    global_combo_prior: Mapping[Tuple[str, str], float],
    cfg: RecallConfig,
) -> Tuple[Dict[str, pd.DataFrame], Dict[str, int]]:
    rows_by_split: Dict[str, List[dict]] = {split: [] for split in cfg.splits}
    expected_counts: Dict[str, int] = {split: 0 for split in cfg.splits}
    processed_counts: Dict[str, int] = {split: 0 for split in cfg.splits}

    for user_id, user_df in history.groupby("user_id", sort=True):
        user_id_int = int(user_id)
        if user_id_int not in boundaries:
            continue

        train_end, val_end = boundaries[user_id_int]
        user_df = user_df.reset_index(drop=True)

        # 以下状态严格只包含当前目标位置之前已经发生的记录。
        long_combo_weight: Dict[Tuple[str, str], float] = defaultdict(float)
        long_total_weight = 0.0
        song_weight: Dict[int, float] = defaultdict(float)
        song_last_position: Dict[int, int] = {}
        song_style: Dict[int, str] = {}
        song_mood: Dict[int, str] = {}

        for target_pos in range(len(user_df)):
            # 在预测 target_pos 之前，把 target_pos - 1 加入画像。
            if target_pos > 0:
                previous = user_df.iloc[target_pos - 1]
                item = int(previous["item_id"])
                style = str(previous["style_tag"])
                mood = str(previous["mood_tag"])
                weight = float(previous["event_weight"])

                long_combo_weight[(style, mood)] += weight
                long_total_weight += weight
                song_weight[item] += weight
                song_last_position[item] = target_pos - 1
                # 若同一歌曲标签有冲突，使用目标时刻前最后一次观察到的标签。
                song_style[item] = style
                song_mood[item] = mood

            split = split_name_for_position(target_pos, train_end, val_end)
            if split not in cfg.splits or target_pos < cfg.min_context_events:
                continue

            expected_counts[split] += 1
            if (
                cfg.max_samples_per_split > 0
                and processed_counts[split] >= cfg.max_samples_per_split
            ):
                continue

            sample_rows = generate_user_candidates(
                user_id=user_id_int,
                user_df=user_df,
                target_pos=target_pos,
                split=split,
                long_combo_weight=long_combo_weight,
                long_total_weight=long_total_weight,
                song_weight=song_weight,
                song_last_position=song_last_position,
                song_style=song_style,
                song_mood=song_mood,
                global_combo_prior=global_combo_prior,
                cfg=cfg,
            )
            if sample_rows:
                rows_by_split[split].extend(sample_rows)
                processed_counts[split] += 1

        print(
            f"用户 {user_id_int} 完成；累计样本："
            + ", ".join(
                f"{split}={processed_counts[split]}" for split in cfg.splits
            )
        )

    result: Dict[str, pd.DataFrame] = {}
    for split in cfg.splits:
        if rows_by_split[split]:
            df = pd.DataFrame(rows_by_split[split], columns=OUTPUT_COLUMNS)
            df = df.sort_values(["sample_id", "rank"], kind="stable").reset_index(
                drop=True
            )
        else:
            df = pd.DataFrame(columns=OUTPUT_COLUMNS)
        result[split] = df

    return result, expected_counts


# ============================================================
# 8. 指标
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
            "mean_candidate_count": 0.0,
        }

    recall_df = recall_df.sort_values(["sample_id", "rank"], kind="stable")
    grouped = recall_df.groupby("sample_id", sort=False)
    first = grouped.first()
    scored_samples = len(first)

    metrics = {
        "expected_samples": int(expected_samples),
        "scored_samples": int(scored_samples),
        "query_coverage": float(scored_samples / expected_samples)
        if expected_samples > 0
        else 0.0,
        "style_hit_at_1": float(
            (first["style_tag"] == first["true_style_tag"]).mean()
        ),
        "mood_hit_at_1": float(
            (first["mood_tag"] == first["true_mood_tag"]).mean()
        ),
        "joint_hit_at_1": float(first["joint_label"].mean()),
        "exact_item_hit_at_1": float(first["exact_item_label"].mean()),
        "mean_candidate_count": float(grouped.size().mean()),
    }

    for cutoff in sorted({10, 20, 50, int(top_k)}):
        if cutoff <= 0:
            continue
        subset = recall_df[recall_df["rank"].le(cutoff)]
        joint_any = subset.groupby("sample_id")["joint_label"].max()
        exact_any = subset.groupby("sample_id")["exact_item_label"].max()
        metrics[f"joint_recall_at_{cutoff}"] = float(
            joint_any.reindex(first.index, fill_value=0).mean()
        )
        metrics[f"exact_item_recall_at_{cutoff}"] = float(
            exact_any.reindex(first.index, fill_value=0).mean()
        )

    return metrics


def save_json(data: Mapping[str, object], path: Path) -> None:
    path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )


# ============================================================
# 9. 主程序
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
        long_profile_weight=args.long_profile_weight,
        recent_profile_weight=args.recent_profile_weight,
        small_history_threshold=args.small_history_threshold,
        medium_history_threshold=args.medium_history_threshold,
        low_personal_weight=args.low_personal_weight,
        medium_personal_weight=args.medium_personal_weight,
        high_personal_weight=args.high_personal_weight,
        weight_combo_profile=args.weight_combo_profile,
        weight_song_frequency=args.weight_song_frequency,
        weight_song_recency=args.weight_song_recency,
        song_recency_decay=args.song_recency_decay,
        top_k=args.top_k,
        max_songs_per_combo=args.max_songs_per_combo,
        splits=splits,
        max_samples_per_split=args.max_samples_per_split,
    )
    validate_config(cfg)

    if args.history_data:
        history_source = Path(args.history_data)
    else:
        history_source = discover_history_source(DATA_DIR)

    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    print("项目根目录：", PROJECT_ROOT)
    print("历史数据：", history_source)
    print("输出目录：", output_dir)
    print("生成切分：", ", ".join(cfg.splits))

    history, source_files = load_history(history_source)
    history = filter_history(history, cfg)
    boundaries, split_summary = compute_boundaries(history, cfg)
    global_combo_prior = build_global_combo_prior(history, boundaries)

    print("有效播放记录：", len(history))
    print("用户数量：", history["user_id"].nunique())
    print("全局风格情绪组合数：", len(global_combo_prior))

    recall_by_split, expected_counts = generate_all_splits(
        history=history,
        boundaries=boundaries,
        global_combo_prior=global_combo_prior,
        cfg=cfg,
    )

    metrics_by_split: Dict[str, dict] = {}
    output_files: Dict[str, str] = {}

    for split in cfg.splits:
        recall_df = recall_by_split[split]
        output_path = output_dir / f"user_profile_recall_{split}.csv"
        recall_df.to_csv(output_path, index=False, encoding="utf-8-sig")
        output_files[split] = str(output_path)

        metrics = compute_metrics(
            recall_df=recall_df,
            expected_samples=expected_counts[split],
            top_k=cfg.top_k,
        )
        metrics_by_split[split] = metrics

        print(f"\n{split} 指标：")
        print(json.dumps(metrics, ensure_ascii=False, indent=2))

    metrics_payload = {
        "data_source": str(history_source),
        "source_files": source_files,
        "config": asdict(cfg),
        "split_summary": split_summary.to_dict(orient="records"),
        "metrics": metrics_by_split,
        "output_files": output_files,
    }
    metrics_path = output_dir / "user_profile_metrics.json"
    save_json(metrics_payload, metrics_path)

    print("\n全部完成，只生成以下必要文件：")
    for split in cfg.splits:
        print(output_dir / f"user_profile_recall_{split}.csv")
    print(metrics_path)


if __name__ == "__main__":
    main()