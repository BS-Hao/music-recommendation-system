#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
热门时间段风格+情绪召回（无未来数据泄漏版）

用途
----
1. 每个用户按时间顺序切分：前 70% 训练、中间 15% 验证、最后 15% 测试。
2. 只使用训练区间统计：
   - 各时间段热门风格+情绪组合；
   - 用户长期偏好；
   - 用户分时间段偏好；
   - 用户训练阶段已听歌曲池及歌曲热度。
3. 对验证/测试阶段的每个真实播放时刻做滚动预测：
   - 当前目标之前的历史可以作为上下文；
   - 当前目标及未来记录绝不参与预测特征；
   - 输出 Top-K 风格+情绪组合；
   - 从该用户训练阶段听过的歌曲中输出 Top-K 歌曲候选。
4. 主要评估指标：Style&Mood Joint Hit@1。

推荐目录结构
------------
benteng-song/
├── data/
│   ├── all_users_music_history.csv
│   └── 或 user_1.csv ... user_14.csv
└── GRU/
    ├── hot_time_style_mood_recall.py
    └── outputs/

脚本放在 GRU 目录后可直接运行：
    python hot_time_style_mood_recall.py

依赖：pandas、numpy
"""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Sequence, Tuple

import numpy as np
import pandas as pd


# ============================================================
# 1. 相对路径配置
# ============================================================

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
INPUT_DIR = PROJECT_ROOT / "data"
OUTPUT_DIR = PROJECT_ROOT / "data" / "recall_and_candicate_pool" / "hot_time_recall"


# ============================================================
# 2. 默认参数
# ============================================================

@dataclass(frozen=True)
class RecallConfig:
    # 与当前 GRU 实验保持一致
    train_ratio: float = 0.70
    val_ratio: float = 0.15

    # 与 GRU 训练保持一致的有效播放过滤
    min_played_seconds: float = 15.0
    min_play_ratio: float = 0.10
    min_user_events: int = 3

    # 组合召回与歌曲召回数量
    combo_top_k: int = 5
    song_top_k: int = 50

    # 滚动近期偏好
    recent_history_n: int = 50
    recent_decay: float = 0.93

    # 风格+情绪组合打分权重，总和建议为 1
    weight_time_hot: float = 0.45
    weight_global_hot: float = 0.10
    weight_user_time: float = 0.15
    weight_user_long: float = 0.10
    weight_recent: float = 0.20

    # 歌曲候选打分权重，总和建议为 1
    weight_combo_for_song: float = 0.65
    weight_user_song_hot: float = 0.25
    weight_time_song_hot: float = 0.10

    # 防止一个组合垄断 Top50；设为 0 表示不限制
    max_songs_per_combo: int = 20

    # 仅导出验证集和测试集
    eval_splits: Tuple[str, ...] = ("test",)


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

TIME_BUCKET_ORDER = ["凌晨", "早晨", "中午", "下午", "晚间", "深夜"]


# ============================================================
# 3. 参数解析
# ============================================================


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="热门时间段风格+情绪召回，并在最后15%真实记录上评估 Joint Hit@1。"
    )
    parser.add_argument(
        "--data",
        default=str(INPUT_DIR),
        help="解压后的 data 目录、all_users_music_history.csv，或数据 ZIP。",
    )
    parser.add_argument(
        "--output",
        default=str(OUTPUT_DIR),
        help="输出目录。",
    )
    parser.add_argument("--train-ratio", type=float, default=0.70)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--combo-top-k", type=int, default=5)
    parser.add_argument("--song-top-k", type=int, default=50)
    parser.add_argument("--recent-history-n", type=int, default=50)
    parser.add_argument("--recent-decay", type=float, default=0.93)
    parser.add_argument("--min-played-seconds", type=float, default=15.0)
    parser.add_argument("--min-play-ratio", type=float, default=0.10)
    parser.add_argument(
        "--max-songs-per-combo",
        type=int,
        default=20,
        help="Top-K 歌曲中每个风格情绪组合最多保留多少首，0表示不限制。",
    )
    return parser.parse_args()


# ============================================================
# 4. 数据读取与基础处理
# ============================================================


def make_time_bucket(hour: int) -> str:
    hour = int(hour)
    if 0 <= hour <= 5:
        return "凌晨"
    if 6 <= hour <= 10:
        return "早晨"
    if 11 <= hour <= 13:
        return "中午"
    if 14 <= hour <= 17:
        return "下午"
    if 18 <= hour <= 21:
        return "晚间"
    if 22 <= hour <= 23:
        return "深夜"
    return "未知"


def _read_csv(path: Path) -> pd.DataFrame:
    try:
        return pd.read_csv(path, encoding="utf-8-sig")
    except UnicodeDecodeError:
        return pd.read_csv(path, encoding="utf-8")


def discover_history_files(source: Path) -> List[Path]:
    """优先找合并文件；没有时再找 user_*.csv。"""
    if source.is_file() and source.suffix.lower() == ".csv":
        return [source]

    if source.is_file() and source.suffix.lower() == ".zip":
        # pandas 可以直接读 ZIP，但 ZIP 中包含多个 CSV 时不稳定，因此显式解压到临时同级目录。
        import zipfile

        extract_dir = source.parent / f"_{source.stem}_extracted_for_hot_time"
        extract_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(source, "r") as zf:
            zf.extractall(extract_dir)
        source = extract_dir

    if not source.exists():
        raise FileNotFoundError(
            f"找不到数据路径：{source}\n"
            f"默认要求 data 与脚本所在文件夹同级。默认数据目录：{INPUT_DIR}"
        )

    merged = sorted(source.rglob("all_users_music_history.csv"))
    if merged:
        return [merged[0]]

    user_files = sorted(
        source.rglob("user_*.csv"),
        key=lambda p: int(p.stem.split("_")[-1])
        if p.stem.split("_")[-1].isdigit()
        else 10**9,
    )
    if user_files:
        return user_files

    raise FileNotFoundError(
        f"在 {source} 下未找到 all_users_music_history.csv 或 user_*.csv。"
    )


def load_history(source: Path) -> Tuple[pd.DataFrame, List[Path]]:
    files = discover_history_files(source)
    frames = [_read_csv(path) for path in files]
    history = pd.concat(frames, ignore_index=True)

    missing = sorted(REQUIRED_COLUMNS - set(history.columns))
    if missing:
        raise ValueError(f"播放历史缺少字段：{missing}")

    history = history[list(REQUIRED_COLUMNS)].copy()
    history["start_time"] = pd.to_datetime(history["start_time"], errors="coerce")
    history["user_id"] = pd.to_numeric(history["user_id"], errors="coerce")
    history["history_id"] = pd.to_numeric(history["history_id"], errors="coerce")
    history["item_id"] = pd.to_numeric(history["item_id"], errors="coerce")
    history["played_seconds"] = pd.to_numeric(
        history["played_seconds"], errors="coerce"
    )
    history["play_ratio"] = pd.to_numeric(history["play_ratio"], errors="coerce")

    history = history.dropna(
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

    history["user_id"] = history["user_id"].astype(np.int64)
    history["history_id"] = history["history_id"].astype(np.int64)
    history["item_id"] = history["item_id"].astype(np.int64)
    history["style_tag"] = history["style_tag"].astype(str).str.strip()
    history["mood_tag"] = history["mood_tag"].astype(str).str.strip()

    history = history[
        history["style_tag"].ne("") & history["mood_tag"].ne("")
    ].copy()

    history = history.sort_values(
        ["user_id", "start_time", "history_id"], kind="stable"
    ).reset_index(drop=True)
    return history, files


def filter_valid_events(history: pd.DataFrame, cfg: RecallConfig) -> pd.DataFrame:
    filtered = history[
        history["played_seconds"].ge(cfg.min_played_seconds)
        & history["play_ratio"].ge(cfg.min_play_ratio)
    ].copy()

    # 保留至少有 min_user_events 条有效记录的用户。
    valid_users = (
        filtered.groupby("user_id").size().loc[lambda s: s >= cfg.min_user_events].index
    )
    filtered = filtered[filtered["user_id"].isin(valid_users)].copy()

    # 播放权重：完成比例为主，实际播放时长为辅。
    ratio_component = filtered["play_ratio"].clip(0.0, 1.0)
    duration_component = (filtered["played_seconds"] / 180.0).clip(0.0, 1.0)
    filtered["event_weight"] = 0.70 * ratio_component + 0.30 * duration_component

    filtered["hour"] = filtered["start_time"].dt.hour.astype(np.int64)
    filtered["time_bucket"] = filtered["hour"].map(make_time_bucket)
    filtered["combo_key"] = list(
        zip(filtered["style_tag"].astype(str), filtered["mood_tag"].astype(str))
    )

    filtered = filtered.sort_values(
        ["user_id", "start_time", "history_id"], kind="stable"
    ).reset_index(drop=True)

    if filtered.empty:
        raise ValueError("过滤后没有可用播放记录。")
    return filtered


# ============================================================
# 5. 时间切分
# ============================================================


def split_by_user_time(
    events: pd.DataFrame, cfg: RecallConfig
) -> Tuple[Dict[int, dict], pd.DataFrame, pd.DataFrame]:
    if cfg.train_ratio <= 0 or cfg.val_ratio <= 0:
        raise ValueError("train_ratio 和 val_ratio 必须大于0。")
    if cfg.train_ratio + cfg.val_ratio >= 1:
        raise ValueError("train_ratio + val_ratio 必须小于1。")

    boundaries: Dict[int, dict] = {}
    split_rows: List[dict] = []
    labeled_parts: List[pd.DataFrame] = []

    for user_id, group in events.groupby("user_id", sort=True):
        group = group.sort_values(["start_time", "history_id"], kind="stable").copy()
        group = group.reset_index(drop=False).rename(columns={"index": "source_index"})
        n = len(group)
        if n < 3:
            continue

        train_end = max(1, int(math.floor(n * cfg.train_ratio)))
        val_end = max(
            train_end + 1,
            int(math.floor(n * (cfg.train_ratio + cfg.val_ratio))),
        )
        val_end = min(val_end, n - 1)

        group["user_position"] = np.arange(n, dtype=np.int64)
        group["split"] = "test"
        group.loc[group["user_position"] < val_end, "split"] = "val"
        group.loc[group["user_position"] < train_end, "split"] = "train"

        boundaries[int(user_id)] = {
            "train_end": train_end,
            "val_end": val_end,
            "total": n,
        }
        labeled_parts.append(group)
        split_rows.append(
            {
                "user_id": int(user_id),
                "total_events": n,
                "train_events": train_end,
                "val_events": val_end - train_end,
                "test_events": n - val_end,
                "train_end_time": group.iloc[train_end - 1]["start_time"],
                "val_end_time": group.iloc[val_end - 1]["start_time"],
            }
        )

    if not labeled_parts:
        raise ValueError("没有用户可以完成时间切分。")

    labeled = pd.concat(labeled_parts, ignore_index=True)
    labeled = labeled.sort_values(
        ["user_id", "start_time", "history_id"], kind="stable"
    ).reset_index(drop=True)
    return boundaries, labeled, pd.DataFrame(split_rows)


# ============================================================
# 6. 统计模型（严格只用训练区间）
# ============================================================


def max_normalize(series: pd.Series) -> pd.Series:
    maximum = float(series.max()) if len(series) else 0.0
    if maximum <= 0:
        return pd.Series(np.zeros(len(series)), index=series.index, dtype=float)
    return series.astype(float) / maximum


def build_combo_profiles(train: pd.DataFrame) -> dict:
    # 全局组合热度
    global_combo = (
        train.groupby(["style_tag", "mood_tag"], as_index=False)
        .agg(
            play_count=("item_id", "size"),
            user_count=("user_id", "nunique"),
            weight_sum=("event_weight", "sum"),
        )
        .reset_index(drop=True)
    )
    global_combo["count_norm"] = max_normalize(global_combo["play_count"])
    global_combo["user_norm"] = max_normalize(global_combo["user_count"])
    global_combo["weight_norm"] = max_normalize(global_combo["weight_sum"])
    global_combo["global_hot_score"] = (
        0.45 * global_combo["weight_norm"]
        + 0.35 * global_combo["count_norm"]
        + 0.20 * global_combo["user_norm"]
    )

    # 分时间段组合热度
    time_combo = (
        train.groupby(["time_bucket", "style_tag", "mood_tag"], as_index=False)
        .agg(
            play_count=("item_id", "size"),
            user_count=("user_id", "nunique"),
            weight_sum=("event_weight", "sum"),
        )
        .reset_index(drop=True)
    )
    time_combo["count_norm"] = time_combo.groupby("time_bucket")[
        "play_count"
    ].transform(max_normalize)
    time_combo["user_norm"] = time_combo.groupby("time_bucket")[
        "user_count"
    ].transform(max_normalize)
    time_combo["weight_norm"] = time_combo.groupby("time_bucket")[
        "weight_sum"
    ].transform(max_normalize)
    time_combo["time_hot_score"] = (
        0.45 * time_combo["weight_norm"]
        + 0.35 * time_combo["count_norm"]
        + 0.20 * time_combo["user_norm"]
    )

    # 用户长期组合偏好
    user_long = (
        train.groupby(["user_id", "style_tag", "mood_tag"], as_index=False)[
            "event_weight"
        ]
        .sum()
        .rename(columns={"event_weight": "weight_sum"})
    )
    user_long["user_long_score"] = user_long["weight_sum"] / user_long.groupby(
        "user_id"
    )["weight_sum"].transform("sum")

    # 用户分时间段组合偏好
    user_time = (
        train.groupby(
            ["user_id", "time_bucket", "style_tag", "mood_tag"],
            as_index=False,
        )["event_weight"]
        .sum()
        .rename(columns={"event_weight": "weight_sum"})
    )
    user_time["user_time_score"] = user_time["weight_sum"] / user_time.groupby(
        ["user_id", "time_bucket"]
    )["weight_sum"].transform("sum")

    combo_universe = sorted(
        set(zip(global_combo["style_tag"], global_combo["mood_tag"])),
        key=lambda x: (str(x[0]), str(x[1])),
    )

    return {
        "combo_universe": combo_universe,
        "global_combo_df": global_combo,
        "time_combo_df": time_combo,
        "user_long_df": user_long,
        "user_time_df": user_time,
        "global_hot": {
            (str(r.style_tag), str(r.mood_tag)): float(r.global_hot_score)
            for r in global_combo.itertuples(index=False)
        },
        "time_hot": {
            (str(r.time_bucket), str(r.style_tag), str(r.mood_tag)): float(
                r.time_hot_score
            )
            for r in time_combo.itertuples(index=False)
        },
        "user_long": {
            (int(r.user_id), str(r.style_tag), str(r.mood_tag)): float(
                r.user_long_score
            )
            for r in user_long.itertuples(index=False)
        },
        "user_time": {
            (
                int(r.user_id),
                str(r.time_bucket),
                str(r.style_tag),
                str(r.mood_tag),
            ): float(r.user_time_score)
            for r in user_time.itertuples(index=False)
        },
    }


def build_song_profiles(train: pd.DataFrame) -> dict:
    # 用户训练阶段已听歌曲池及用户歌曲热度
    user_song = (
        train.groupby(
            ["user_id", "item_id", "style_tag", "mood_tag"], as_index=False
        )
        .agg(
            play_count=("item_id", "size"),
            weight_sum=("event_weight", "sum"),
            last_train_time=("start_time", "max"),
        )
        .reset_index(drop=True)
    )
    user_song["count_norm"] = user_song.groupby("user_id")["play_count"].transform(
        max_normalize
    )
    user_song["weight_norm"] = user_song.groupby("user_id")["weight_sum"].transform(
        max_normalize
    )
    user_song["user_song_hot_score"] = (
        0.40 * user_song["count_norm"] + 0.60 * user_song["weight_norm"]
    )

    # 训练区间分时间段歌曲热度
    time_song = (
        train.groupby(
            ["time_bucket", "item_id", "style_tag", "mood_tag"], as_index=False
        )
        .agg(
            play_count=("item_id", "size"),
            user_count=("user_id", "nunique"),
            weight_sum=("event_weight", "sum"),
        )
        .reset_index(drop=True)
    )
    time_song["count_norm"] = time_song.groupby("time_bucket")[
        "play_count"
    ].transform(max_normalize)
    time_song["user_norm"] = time_song.groupby("time_bucket")[
        "user_count"
    ].transform(max_normalize)
    time_song["weight_norm"] = time_song.groupby("time_bucket")[
        "weight_sum"
    ].transform(max_normalize)
    time_song["time_song_hot_score"] = (
        0.45 * time_song["weight_norm"]
        + 0.35 * time_song["count_norm"]
        + 0.20 * time_song["user_norm"]
    )

    # 推理阶段使用紧凑 numpy 数组，避免每个测试时刻复制并排序上千行 DataFrame。
    user_song_arrays: Dict[int, dict] = {}
    for user_id, part in user_song.groupby("user_id", sort=True):
        part = part.reset_index(drop=True)
        styles = part["style_tag"].astype(str).to_numpy(dtype=object)
        moods = part["mood_tag"].astype(str).to_numpy(dtype=object)
        user_song_arrays[int(user_id)] = {
            "item_id": part["item_id"].to_numpy(dtype=np.int64),
            "style_tag": styles,
            "mood_tag": moods,
            "combo_key": np.asarray(list(zip(styles, moods)), dtype=object),
            "user_song_hot_score": part["user_song_hot_score"].to_numpy(
                dtype=np.float64
            ),
        }

    time_song_score = {
        (str(r.time_bucket), int(r.item_id)): float(r.time_song_hot_score)
        for r in time_song.itertuples(index=False)
    }

    return {
        "user_song_df": user_song,
        "time_song_df": time_song,
        "user_song_arrays": user_song_arrays,
        "time_song_score": time_song_score,
    }


# ============================================================
# 7. 单个时刻召回
# ============================================================


def recent_combo_profile(
    history_before_target: pd.DataFrame,
    recent_n: int,
    decay: float,
) -> Dict[Tuple[str, str], float]:
    if history_before_target.empty or recent_n <= 0:
        return {}

    recent = history_before_target.tail(recent_n).copy().reset_index(drop=True)
    n = len(recent)
    # 最后一条权重最高，越久远指数衰减。
    ages = np.arange(n - 1, -1, -1, dtype=float)
    recency_weight = np.power(float(decay), ages)
    weights = recent["event_weight"].to_numpy(dtype=float) * recency_weight

    score_map: Dict[Tuple[str, str], float] = defaultdict(float)
    for style, mood, weight in zip(
        recent["style_tag"].astype(str),
        recent["mood_tag"].astype(str),
        weights,
    ):
        score_map[(style, mood)] += float(weight)

    total = sum(score_map.values())
    if total > 0:
        score_map = {key: value / total for key, value in score_map.items()}
    return dict(score_map)


def recall_combos(
    user_id: int,
    time_bucket: str,
    history_before_target: pd.DataFrame,
    profiles: Mapping[str, object],
    cfg: RecallConfig,
) -> List[dict]:
    recent_pref = recent_combo_profile(
        history_before_target,
        recent_n=cfg.recent_history_n,
        decay=cfg.recent_decay,
    )

    rows: List[dict] = []
    for style, mood in profiles["combo_universe"]:  # type: ignore[index]
        time_hot = profiles["time_hot"].get(  # type: ignore[union-attr]
            (time_bucket, style, mood), 0.0
        )
        global_hot = profiles["global_hot"].get((style, mood), 0.0)  # type: ignore[union-attr]
        user_time = profiles["user_time"].get(  # type: ignore[union-attr]
            (user_id, time_bucket, style, mood), 0.0
        )
        user_long = profiles["user_long"].get(  # type: ignore[union-attr]
            (user_id, style, mood), 0.0
        )
        recent_score = recent_pref.get((style, mood), 0.0)

        final_score = (
            cfg.weight_time_hot * time_hot
            + cfg.weight_global_hot * global_hot
            + cfg.weight_user_time * user_time
            + cfg.weight_user_long * user_long
            + cfg.weight_recent * recent_score
        )
        rows.append(
            {
                "style_tag": style,
                "mood_tag": mood,
                "time_hot_score": float(time_hot),
                "global_hot_score": float(global_hot),
                "user_time_score": float(user_time),
                "user_long_score": float(user_long),
                "recent_combo_score": float(recent_score),
                "hot_time_combo_score": float(final_score),
            }
        )

    rows.sort(
        key=lambda row: (
            row["hot_time_combo_score"],
            row["time_hot_score"],
            row["recent_combo_score"],
        ),
        reverse=True,
    )
    return rows[: max(1, cfg.combo_top_k)]


def _top_indices_with_combo_limit(
    scores: np.ndarray,
    combo_keys: Sequence[Tuple[str, str]],
    top_k: int,
    max_per_combo: int,
) -> np.ndarray:
    if len(scores) == 0 or top_k <= 0:
        return np.asarray([], dtype=np.int64)

    # 先用 argpartition 缩小排序范围，避免每个样本完整排序全部候选。
    candidate_n = min(len(scores), max(top_k * 6, top_k))
    if candidate_n < len(scores):
        rough = np.argpartition(-scores, candidate_n - 1)[:candidate_n]
        order = rough[np.argsort(-scores[rough], kind="stable")]
    else:
        order = np.argsort(-scores, kind="stable")

    if max_per_combo <= 0:
        return order[:top_k].astype(np.int64)

    selected: List[int] = []
    combo_counts: Dict[Tuple[str, str], int] = defaultdict(int)
    selected_set = set()
    for idx in order:
        key = combo_keys[int(idx)]
        if combo_counts[key] >= max_per_combo:
            continue
        selected.append(int(idx))
        selected_set.add(int(idx))
        combo_counts[key] += 1
        if len(selected) >= top_k:
            break

    # 若粗排范围受组合限制后不足，再遍历完整排序补齐。
    if len(selected) < top_k:
        full_order = np.argsort(-scores, kind="stable")
        for idx in full_order:
            idx = int(idx)
            if idx in selected_set:
                continue
            selected.append(idx)
            selected_set.add(idx)
            if len(selected) >= top_k:
                break

    return np.asarray(selected, dtype=np.int64)


def recall_songs(
    user_id: int,
    time_bucket: str,
    combo_rows: Sequence[dict],
    song_profiles: Mapping[str, object],
    cfg: RecallConfig,
) -> pd.DataFrame:
    user_song_arrays = song_profiles["user_song_arrays"]  # type: ignore[index]
    arrays = user_song_arrays.get(user_id)  # type: ignore[union-attr]
    if arrays is None or len(arrays["item_id"]) == 0:
        return pd.DataFrame()

    combo_score_map = {
        (str(row["style_tag"]), str(row["mood_tag"])): float(
            row["hot_time_combo_score"]
        )
        for row in combo_rows
    }
    combo_rank_map = {
        (str(row["style_tag"]), str(row["mood_tag"])): rank
        for rank, row in enumerate(combo_rows, start=1)
    }

    items = arrays["item_id"]
    styles = arrays["style_tag"]
    moods = arrays["mood_tag"]
    combo_keys = [
        (str(style), str(mood)) for style, mood in zip(styles, moods)
    ]
    combo_scores = np.fromiter(
        (combo_score_map.get(key, 0.0) for key in combo_keys),
        dtype=np.float64,
        count=len(combo_keys),
    )
    combo_ranks = np.fromiter(
        (combo_rank_map.get(key, 10**6) for key in combo_keys),
        dtype=np.int64,
        count=len(combo_keys),
    )

    # 正常只使用 Top-K 组合对应歌曲；若用户训练历史完全没有这些组合则回退全部已听歌曲。
    matched_mask = combo_ranks < 10**6
    if matched_mask.any():
        base_indices = np.flatnonzero(matched_mask)
    else:
        base_indices = np.arange(len(items), dtype=np.int64)

    time_song_score = song_profiles["time_song_score"]  # type: ignore[index]
    time_scores_all = np.fromiter(
        (
            float(time_song_score.get((time_bucket, int(item)), 0.0))  # type: ignore[union-attr]
            for item in items
        ),
        dtype=np.float64,
        count=len(items),
    )

    final_scores_all = (
        cfg.weight_combo_for_song * combo_scores
        + cfg.weight_user_song_hot * arrays["user_song_hot_score"]
        + cfg.weight_time_song_hot * time_scores_all
    )

    local_scores = final_scores_all[base_indices]
    local_combo_keys = [combo_keys[int(i)] for i in base_indices]
    local_selected = _top_indices_with_combo_limit(
        local_scores,
        local_combo_keys,
        top_k=min(max(1, cfg.song_top_k), len(base_indices)),
        max_per_combo=cfg.max_songs_per_combo,
    )
    selected = base_indices[local_selected]

    return pd.DataFrame(
        {
            "rank": np.arange(1, len(selected) + 1, dtype=np.int64),
            "item_id": items[selected].astype(np.int64),
            "style_tag": styles[selected],
            "mood_tag": moods[selected],
            "combo_rank": combo_ranks[selected].astype(np.int64),
            "combo_score": combo_scores[selected].astype(np.float64),
            "user_song_hot_score": arrays["user_song_hot_score"][selected].astype(
                np.float64
            ),
            "time_song_hot_score": time_scores_all[selected].astype(np.float64),
            "hot_time_song_score": final_scores_all[selected].astype(np.float64),
        }
    )


# ============================================================
# 8. 滚动验证与测试
# ============================================================


def evaluate_split(
    labeled_events: pd.DataFrame,
    split_name: str,
    combo_profiles: Mapping[str, object],
    song_profiles: Mapping[str, object],
    cfg: RecallConfig,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    combo_output_rows: List[dict] = []
    song_output_rows: List[dict] = []
    summary_rows: List[dict] = []

    combo_universe_set = set(combo_profiles["combo_universe"])  # type: ignore[arg-type,index]

    for user_id, user_rows in labeled_events.groupby("user_id", sort=True):
        user_rows = user_rows.sort_values(
            ["start_time", "history_id"], kind="stable"
        ).reset_index(drop=True)

        target_positions = user_rows.index[user_rows["split"].eq(split_name)].tolist()
        for target_pos in target_positions:
            target = user_rows.iloc[target_pos]
            history_before = user_rows.iloc[:target_pos]
            sample_id = f"{split_name}_u{int(user_id)}_p{int(target_pos)}"
            true_style = str(target["style_tag"])
            true_mood = str(target["mood_tag"])
            true_combo = (true_style, true_mood)
            time_bucket = str(target["time_bucket"])

            combo_rows = recall_combos(
                user_id=int(user_id),
                time_bucket=time_bucket,
                history_before_target=history_before,
                profiles=combo_profiles,
                cfg=cfg,
            )

            for rank, row in enumerate(combo_rows, start=1):
                combo_output_rows.append(
                    {
                        "sample_id": sample_id,
                        "split": split_name,
                        "user_id": int(user_id),
                        "target_position": int(target_pos),
                        "target_history_id": int(target["history_id"]),
                        "target_time": target["start_time"],
                        "time_bucket": time_bucket,
                        "rank": rank,
                        "pred_style_tag": row["style_tag"],
                        "pred_mood_tag": row["mood_tag"],
                        "hot_time_combo_score": row["hot_time_combo_score"],
                        "time_hot_score": row["time_hot_score"],
                        "global_hot_score": row["global_hot_score"],
                        "user_time_score": row["user_time_score"],
                        "user_long_score": row["user_long_score"],
                        "recent_combo_score": row["recent_combo_score"],
                        "true_item_id": int(target["item_id"]),
                        "true_style_tag": true_style,
                        "true_mood_tag": true_mood,
                        "joint_match": int(
                            row["style_tag"] == true_style
                            and row["mood_tag"] == true_mood
                        ),
                    }
                )

            song_candidates = recall_songs(
                user_id=int(user_id),
                time_bucket=time_bucket,
                combo_rows=combo_rows,
                song_profiles=song_profiles,
                cfg=cfg,
            )
            for row in song_candidates.itertuples(index=False):
                song_output_rows.append(
                    {
                        "sample_id": sample_id,
                        "split": split_name,
                        "user_id": int(user_id),
                        "target_position": int(target_pos),
                        "target_history_id": int(target["history_id"]),
                        "target_time": target["start_time"],
                        "time_bucket": time_bucket,
                        "rank": int(row.rank),
                        "item_id": int(row.item_id),
                        "style_tag": str(row.style_tag),
                        "mood_tag": str(row.mood_tag),
                        "recall_source": "hot_time",
                        "hot_time_song_score": float(row.hot_time_song_score),
                        "combo_rank": int(row.combo_rank)
                        if int(row.combo_rank) < 10**6
                        else 0,
                        "combo_score": float(row.combo_score),
                        "user_song_hot_score": float(row.user_song_hot_score),
                        "time_song_hot_score": float(row.time_song_hot_score),
                        "true_item_id": int(target["item_id"]),
                        "true_style_tag": true_style,
                        "true_mood_tag": true_mood,
                        # 最终排序训练标签：风格和情绪同时命中。
                        "joint_label": int(
                            str(row.style_tag) == true_style
                            and str(row.mood_tag) == true_mood
                        ),
                        "exact_item_label": int(int(row.item_id) == int(target["item_id"])),
                    }
                )

            pred_combos = [
                (str(row["style_tag"]), str(row["mood_tag"])) for row in combo_rows
            ]
            pred_top1 = pred_combos[0] if pred_combos else ("", "")
            song_joint_labels = (
                (
                    song_candidates["style_tag"].astype(str).eq(true_style)
                    & song_candidates["mood_tag"].astype(str).eq(true_mood)
                ).astype(int).tolist()
                if not song_candidates.empty
                else []
            )

            summary_rows.append(
                {
                    "sample_id": sample_id,
                    "split": split_name,
                    "user_id": int(user_id),
                    "target_position": int(target_pos),
                    "target_history_id": int(target["history_id"]),
                    "target_time": target["start_time"],
                    "time_bucket": time_bucket,
                    "context_events": int(target_pos),
                    "true_item_id": int(target["item_id"]),
                    "true_style_tag": true_style,
                    "true_mood_tag": true_mood,
                    "true_combo_known_in_train": int(true_combo in combo_universe_set),
                    "pred_style_top1": pred_top1[0],
                    "pred_mood_top1": pred_top1[1],
                    "style_hit_at_1": int(pred_top1[0] == true_style),
                    "mood_hit_at_1": int(pred_top1[1] == true_mood),
                    "joint_hit_at_1": int(pred_top1 == true_combo),
                    "joint_hit_at_3": int(true_combo in pred_combos[:3]),
                    "joint_hit_at_5": int(true_combo in pred_combos[:5]),
                    "song_joint_hit_at_1": int(song_joint_labels[0] == 1)
                    if song_joint_labels
                    else 0,
                    "song_joint_recall_at_10": int(any(song_joint_labels[:10])),
                    "song_joint_recall_at_20": int(any(song_joint_labels[:20])),
                    "song_joint_recall_at_50": int(any(song_joint_labels[:50])),
                    "song_candidate_count": int(len(song_candidates)),
                }
            )

    combo_df = pd.DataFrame(combo_output_rows)
    song_df = pd.DataFrame(song_output_rows)
    summary_df = pd.DataFrame(summary_rows)
    metrics = calculate_metrics(summary_df)
    return combo_df, song_df, summary_df, metrics


def safe_mean(series: pd.Series) -> float:
    if len(series) == 0:
        return float("nan")
    return float(series.astype(float).mean())


def calculate_metrics(summary: pd.DataFrame) -> dict:
    if summary.empty:
        return {"samples": 0}
    return {
        "samples": int(len(summary)),
        "known_combo_coverage": safe_mean(summary["true_combo_known_in_train"]),
        "style_hit_at_1": safe_mean(summary["style_hit_at_1"]),
        "mood_hit_at_1": safe_mean(summary["mood_hit_at_1"]),
        "joint_hit_at_1": safe_mean(summary["joint_hit_at_1"]),
        "joint_hit_at_3": safe_mean(summary["joint_hit_at_3"]),
        "joint_hit_at_5": safe_mean(summary["joint_hit_at_5"]),
        "song_joint_hit_at_1": safe_mean(summary["song_joint_hit_at_1"]),
        "song_joint_recall_at_10": safe_mean(summary["song_joint_recall_at_10"]),
        "song_joint_recall_at_20": safe_mean(summary["song_joint_recall_at_20"]),
        "song_joint_recall_at_50": safe_mean(summary["song_joint_recall_at_50"]),
        "mean_song_candidate_count": safe_mean(summary["song_candidate_count"]),
    }


def metrics_by_user(summary: pd.DataFrame) -> pd.DataFrame:
    if summary.empty:
        return pd.DataFrame()

    rows = []
    for user_id, part in summary.groupby("user_id", sort=True):
        row = {"user_id": int(user_id)}
        row.update(calculate_metrics(part))
        rows.append(row)
    return pd.DataFrame(rows)


# ============================================================
# 9. 保存与主程序
# ============================================================


def save_json(obj: object, path: Path) -> None:
    path.write_text(
        json.dumps(obj, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )


def validate_weights(cfg: RecallConfig) -> None:
    combo_total = (
        cfg.weight_time_hot
        + cfg.weight_global_hot
        + cfg.weight_user_time
        + cfg.weight_user_long
        + cfg.weight_recent
    )
    song_total = (
        cfg.weight_combo_for_song
        + cfg.weight_user_song_hot
        + cfg.weight_time_song_hot
    )
    if not np.isclose(combo_total, 1.0, atol=1e-6):
        raise ValueError(f"组合召回权重之和必须为1，当前为 {combo_total}")
    if not np.isclose(song_total, 1.0, atol=1e-6):
        raise ValueError(f"歌曲召回权重之和必须为1，当前为 {song_total}")


def main() -> None:
    args = parse_args()
    cfg = RecallConfig(
        train_ratio=float(args.train_ratio),
        val_ratio=float(args.val_ratio),
        min_played_seconds=float(args.min_played_seconds),
        min_play_ratio=float(args.min_play_ratio),
        combo_top_k=int(args.combo_top_k),
        song_top_k=int(args.song_top_k),
        recent_history_n=int(args.recent_history_n),
        recent_decay=float(args.recent_decay),
        max_songs_per_combo=int(args.max_songs_per_combo),
    )
    validate_weights(cfg)

    data_source = Path(args.data).expanduser().resolve()
    output_dir = Path(args.output).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 72)
    print("热门时间段风格+情绪召回")
    print("=" * 72)
    print(f"脚本目录：{SCRIPT_DIR}")
    print(f"数据路径：{data_source}")
    print(f"输出目录：{output_dir}")

    history, source_files = load_history(data_source)
    events = filter_valid_events(history, cfg)
    _, labeled, split_summary = split_by_user_time(events, cfg)
    train = labeled[labeled["split"].eq("train")].copy()

    print(f"原始记录数：{len(history):,}")
    print(f"有效记录数：{len(events):,}")
    print(f"用户数：{events['user_id'].nunique()}")
    print(f"训练记录数：{len(train):,}")
    print(f"风格数：{train['style_tag'].nunique()}")
    print(f"情绪数：{train['mood_tag'].nunique()}")
    print(
        "训练组合数：",
        train[["style_tag", "mood_tag"]].drop_duplicates().shape[0],
    )

    combo_profiles = build_combo_profiles(train)
    song_profiles = build_song_profiles(train)

    # 精简输出：不再保存训练画像、切分明细、逐用户指标和验证集文件。
    # 只保留多路召回合并真正需要的测试候选、组合结果和总体指标。
    all_metrics: Dict[str, dict] = {}
    for split_name in cfg.eval_splits:
        print(f"\n正在生成 {split_name} 滚动召回结果……")
        combo_df, song_df, summary_df, metrics = evaluate_split(
            labeled_events=labeled,
            split_name=split_name,
            combo_profiles=combo_profiles,
            song_profiles=song_profiles,
            cfg=cfg,
        )

        combo_df.to_csv(
            output_dir / f"hot_time_combo_recall_{split_name}.csv",
            index=False,
            encoding="utf-8-sig",
        )
        song_df.to_csv(
            output_dir / f"hot_time_song_recall_{split_name}.csv",
            index=False,
            encoding="utf-8-sig",
        )
        save_json(metrics, output_dir / f"hot_time_metrics_{split_name}.json")
        all_metrics[split_name] = metrics
        print(json.dumps(metrics, ensure_ascii=False, indent=2))


    print("\n全部完成，仅生成 3 个文件：")
    print(output_dir / "hot_time_combo_recall_test.csv")
    print(output_dir / "hot_time_song_recall_test.csv")
    print(output_dir / "hot_time_metrics_test.json")


if __name__ == "__main__":
    main()