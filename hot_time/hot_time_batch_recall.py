#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
热门时间段批量歌曲召回：一次生成 train / val / test 三份候选文件。

默认目录结构
------------
benteng-song/
├── data/
│   ├── IVI_data_music/all_users_music_history.csv
│   └── recall_and_candicate_pool/hot_time_recall/
└── GRU/、hot_time/ 或其他一级子目录/
    └── hot_time_batch_recall.py

直接运行
--------
python hot_time_batch_recall.py

输出
----
data/recall_and_candicate_pool/hot_time_recall/
├── hot_time_song_recall_train.csv
├── hot_time_song_recall_val.csv
├── hot_time_song_recall_test.csv
└── hot_time_metrics.json

说明
----
1. 每个用户按时间顺序切分为 70% train、15% val、15% test。
2. 每个目标时刻只使用目标之前的用户历史作为近期画像。
3. val/test 的长期画像、时间热门和候选歌曲池只由 train 区间建立。
4. train 候选使用滚动的用户前缀歌曲池，避免把目标后的用户行为放进候选池。
5. 输出 sample_id 与 Embedding、用户画像路线保持一致。
"""

from __future__ import annotations

import argparse
import json
import math
import zipfile
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, MutableMapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd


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
DEFAULT_OUTPUT_DIR = DATA_DIR / "recall_and_candicate_pool" / "hot_time_recall"


# ============================================================
# 2. 配置
# ============================================================

@dataclass(frozen=True)
class RecallConfig:
    train_ratio: float = 0.70
    val_ratio: float = 0.15

    min_played_seconds: float = 15.0
    min_play_ratio: float = 0.10
    min_user_events: int = 3

    combo_top_k: int = 5
    song_top_k: int = 50
    recent_history_n: int = 50
    recent_decay: float = 0.93

    weight_time_hot: float = 0.45
    weight_global_hot: float = 0.10
    weight_user_time: float = 0.15
    weight_user_long: float = 0.10
    weight_recent: float = 0.20

    weight_combo_for_song: float = 0.65
    weight_user_song_hot: float = 0.25
    weight_time_song_hot: float = 0.10

    max_songs_per_combo: int = 20
    splits: Tuple[str, ...] = ("train", "val", "test")
    max_samples_per_split: int = 0
    flush_rows: int = 100_000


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

OUTPUT_COLUMNS = [
    "sample_id",
    "split",
    "user_id",
    "target_position",
    "target_history_id",
    "target_time",
    "time_bucket",
    "rank",
    "item_id",
    "style_tag",
    "mood_tag",
    "recall_source",
    "hot_time_song_score",
    "combo_rank",
    "combo_score",
    "time_hot_score",
    "global_hot_score",
    "user_time_score",
    "user_long_score",
    "recent_combo_score",
    "user_song_hot_score",
    "time_song_hot_score",
    "seen_before_target",
    "true_item_id",
    "true_style_tag",
    "true_mood_tag",
    "joint_label",
    "exact_item_label",
]


# ============================================================
# 3. 参数
# ============================================================

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate batch hot-time recall candidates.")
    parser.add_argument(
        "--history-data",
        default="",
        help="历史 CSV、包含历史 CSV 的目录或 ZIP；为空时自动在 data 下查找。",
    )
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--train-ratio", type=float, default=0.70)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--min-played-seconds", type=float, default=15.0)
    parser.add_argument("--min-play-ratio", type=float, default=0.10)
    parser.add_argument("--min-user-events", type=int, default=3)
    parser.add_argument("--combo-top-k", type=int, default=5)
    parser.add_argument("--song-top-k", type=int, default=50)
    parser.add_argument("--recent-history-n", type=int, default=50)
    parser.add_argument("--recent-decay", type=float, default=0.93)
    parser.add_argument("--max-songs-per-combo", type=int, default=20)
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


def validate_config(cfg: RecallConfig) -> None:
    if cfg.train_ratio <= 0 or cfg.val_ratio <= 0 or cfg.train_ratio + cfg.val_ratio >= 1:
        raise ValueError("要求 train_ratio > 0、val_ratio > 0 且两者之和小于 1。")
    if cfg.song_top_k <= 0 or cfg.combo_top_k <= 0:
        raise ValueError("Top-K 必须大于 0。")
    if not 0 < cfg.recent_decay <= 1:
        raise ValueError("recent_decay 必须位于 (0, 1]。")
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
        raise ValueError(f"组合权重之和应为 1，当前为 {combo_total}")
    if not np.isclose(song_total, 1.0, atol=1e-6):
        raise ValueError(f"歌曲权重之和应为 1，当前为 {song_total}")


# ============================================================
# 4. 数据读取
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

    zips = sorted(
        [p for p in data_dir.rglob("*.zip") if "history" in p.name.lower()],
        key=lambda p: (len(p.parts), str(p)),
    )
    if zips:
        return zips[0].resolve()

    user_files = sorted(data_dir.rglob("user_*.csv"))
    if user_files:
        return data_dir.resolve()

    raise FileNotFoundError(f"在 {data_dir} 下没有找到播放历史 CSV 或 ZIP。")


def read_csv_robust(source) -> pd.DataFrame:
    try:
        return pd.read_csv(source, encoding="utf-8-sig")
    except UnicodeDecodeError:
        return pd.read_csv(source, encoding="utf-8")


def load_history(source: Path) -> Tuple[pd.DataFrame, List[str]]:
    source = source.expanduser().resolve()
    source_files: List[str] = []

    if source.is_file() and source.suffix.lower() == ".csv":
        source_files.append(str(source))
        df = read_csv_robust(source)
    elif source.is_file() and source.suffix.lower() == ".zip":
        with zipfile.ZipFile(source) as zf:
            names = [n for n in zf.namelist() if n.lower().endswith(".csv")]
            preferred = [n for n in names if n.lower().endswith("all_users_music_history.csv")]
            if not preferred:
                preferred = [n for n in names if "all_users" in n.lower()]
            if preferred:
                name = sorted(preferred, key=len)[0]
                source_files.append(f"{source}!/{name}")
                with zf.open(name) as fp:
                    df = read_csv_robust(fp)
            else:
                user_names = [n for n in names if Path(n).name.lower().startswith("user_")]
                if not user_names:
                    raise FileNotFoundError(f"ZIP 中未找到合并历史 CSV 或 user_*.csv：{source}")
                frames = []
                for name in sorted(user_names):
                    source_files.append(f"{source}!/{name}")
                    with zf.open(name) as fp:
                        frames.append(read_csv_robust(fp))
                df = pd.concat(frames, ignore_index=True)
    elif source.is_dir():
        merged = sorted(source.rglob("all_users_music_history.csv"))
        if merged:
            source_files.append(str(merged[0]))
            df = read_csv_robust(merged[0])
        else:
            user_files = sorted(source.rglob("user_*.csv"))
            if not user_files:
                raise FileNotFoundError(f"目录中未找到历史 CSV：{source}")
            source_files.extend(str(p) for p in user_files)
            df = pd.concat([read_csv_robust(p) for p in user_files], ignore_index=True)
    else:
        raise FileNotFoundError(f"历史数据不存在：{source}")

    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(f"历史数据缺少字段：{sorted(missing)}")

    df = df.copy()
    df["start_time"] = pd.to_datetime(df["start_time"], errors="coerce")
    for col in ("user_id", "history_id", "item_id", "played_seconds", "play_ratio"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(
        subset=[
            "user_id", "history_id", "start_time", "item_id", "style_tag",
            "mood_tag", "played_seconds", "play_ratio",
        ]
    ).copy()
    df["user_id"] = df["user_id"].astype(np.int64)
    df["history_id"] = df["history_id"].astype(np.int64)
    df["item_id"] = df["item_id"].astype(np.int64)
    df["style_tag"] = df["style_tag"].astype(str).str.strip()
    df["mood_tag"] = df["mood_tag"].astype(str).str.strip()
    df = df[df["style_tag"].ne("") & df["mood_tag"].ne("")].copy()
    return df, source_files


def filter_history(df: pd.DataFrame, cfg: RecallConfig) -> pd.DataFrame:
    filtered = df[
        df["played_seconds"].ge(cfg.min_played_seconds)
        & df["play_ratio"].ge(cfg.min_play_ratio)
    ].copy()
    counts = filtered.groupby("user_id").size()
    valid_users = counts[counts >= cfg.min_user_events].index
    filtered = filtered[filtered["user_id"].isin(valid_users)].copy()

    ratio_component = filtered["play_ratio"].clip(0.0, 1.0)
    duration_component = (filtered["played_seconds"] / 180.0).clip(0.0, 1.0)
    filtered["event_weight"] = 0.70 * ratio_component + 0.30 * duration_component
    filtered["hour"] = filtered["start_time"].dt.hour.astype(np.int64)
    filtered["time_bucket"] = filtered["hour"].map(make_time_bucket)
    filtered = filtered.sort_values(["user_id", "start_time", "history_id"], kind="stable").reset_index(drop=True)
    if filtered.empty:
        raise ValueError("过滤后没有可用记录。")
    return filtered


def compute_boundaries(df: pd.DataFrame, cfg: RecallConfig) -> Tuple[Dict[int, dict], List[dict]]:
    boundaries: Dict[int, dict] = {}
    summary: List[dict] = []
    for user_id, part in df.groupby("user_id", sort=True):
        part = part.sort_values(["start_time", "history_id"], kind="stable")
        indices = part.index.to_numpy()
        n = len(indices)
        if n < 3:
            continue
        train_end = max(1, int(math.floor(n * cfg.train_ratio)))
        val_end = max(train_end + 1, int(math.floor(n * (cfg.train_ratio + cfg.val_ratio))))
        val_end = min(val_end, n - 1)
        boundaries[int(user_id)] = {
            "indices": indices.tolist(),
            "train_end": train_end,
            "val_end": val_end,
        }
        summary.append(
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
    return boundaries, summary


# ============================================================
# 5. 训练阶段静态统计
# ============================================================

def max_normalize(series: pd.Series) -> pd.Series:
    maximum = float(series.max()) if len(series) else 0.0
    if maximum <= 0:
        return pd.Series(np.zeros(len(series)), index=series.index, dtype=float)
    return series.astype(float) / maximum


def build_static_profiles(train: pd.DataFrame) -> dict:
    global_combo = (
        train.groupby(["style_tag", "mood_tag"], as_index=False)
        .agg(play_count=("item_id", "size"), user_count=("user_id", "nunique"), weight_sum=("event_weight", "sum"))
    )
    global_combo["count_norm"] = max_normalize(global_combo["play_count"])
    global_combo["user_norm"] = max_normalize(global_combo["user_count"])
    global_combo["weight_norm"] = max_normalize(global_combo["weight_sum"])
    global_combo["score"] = 0.45 * global_combo["weight_norm"] + 0.35 * global_combo["count_norm"] + 0.20 * global_combo["user_norm"]

    time_combo = (
        train.groupby(["time_bucket", "style_tag", "mood_tag"], as_index=False)
        .agg(play_count=("item_id", "size"), user_count=("user_id", "nunique"), weight_sum=("event_weight", "sum"))
    )
    time_combo["count_norm"] = time_combo.groupby("time_bucket")["play_count"].transform(max_normalize)
    time_combo["user_norm"] = time_combo.groupby("time_bucket")["user_count"].transform(max_normalize)
    time_combo["weight_norm"] = time_combo.groupby("time_bucket")["weight_sum"].transform(max_normalize)
    time_combo["score"] = 0.45 * time_combo["weight_norm"] + 0.35 * time_combo["count_norm"] + 0.20 * time_combo["user_norm"]

    user_long = train.groupby(["user_id", "style_tag", "mood_tag"], as_index=False)["event_weight"].sum()
    user_long["score"] = user_long["event_weight"] / user_long.groupby("user_id")["event_weight"].transform("sum")

    user_time = train.groupby(["user_id", "time_bucket", "style_tag", "mood_tag"], as_index=False)["event_weight"].sum()
    user_time["score"] = user_time["event_weight"] / user_time.groupby(["user_id", "time_bucket"])["event_weight"].transform("sum")

    user_song = (
        train.groupby(["user_id", "item_id", "style_tag", "mood_tag"], as_index=False)
        .agg(play_count=("item_id", "size"), weight_sum=("event_weight", "sum"))
    )
    user_song["count_norm"] = user_song.groupby("user_id")["play_count"].transform(max_normalize)
    user_song["weight_norm"] = user_song.groupby("user_id")["weight_sum"].transform(max_normalize)
    user_song["score"] = 0.40 * user_song["count_norm"] + 0.60 * user_song["weight_norm"]

    time_song = (
        train.groupby(["time_bucket", "item_id"], as_index=False)
        .agg(play_count=("item_id", "size"), user_count=("user_id", "nunique"), weight_sum=("event_weight", "sum"))
    )
    time_song["count_norm"] = time_song.groupby("time_bucket")["play_count"].transform(max_normalize)
    time_song["user_norm"] = time_song.groupby("time_bucket")["user_count"].transform(max_normalize)
    time_song["weight_norm"] = time_song.groupby("time_bucket")["weight_sum"].transform(max_normalize)
    time_song["score"] = 0.45 * time_song["weight_norm"] + 0.35 * time_song["count_norm"] + 0.20 * time_song["user_norm"]

    user_song_arrays: Dict[int, dict] = {}
    for user_id, part in user_song.groupby("user_id", sort=True):
        part = part.reset_index(drop=True)
        user_song_arrays[int(user_id)] = {
            "item_id": part["item_id"].to_numpy(dtype=np.int64),
            "style_tag": part["style_tag"].astype(str).to_numpy(dtype=object),
            "mood_tag": part["mood_tag"].astype(str).to_numpy(dtype=object),
            "user_song_hot_score": part["score"].to_numpy(dtype=np.float64),
        }

    return {
        "combo_universe": sorted(
            {(str(r.style_tag), str(r.mood_tag)) for r in global_combo.itertuples(index=False)},
            key=lambda x: (x[0], x[1]),
        ),
        "global_hot": {(str(r.style_tag), str(r.mood_tag)): float(r.score) for r in global_combo.itertuples(index=False)},
        "time_hot": {(str(r.time_bucket), str(r.style_tag), str(r.mood_tag)): float(r.score) for r in time_combo.itertuples(index=False)},
        "user_long": {(int(r.user_id), str(r.style_tag), str(r.mood_tag)): float(r.score) for r in user_long.itertuples(index=False)},
        "user_time": {(int(r.user_id), str(r.time_bucket), str(r.style_tag), str(r.mood_tag)): float(r.score) for r in user_time.itertuples(index=False)},
        "user_song_arrays": user_song_arrays,
        "time_song": {(str(r.time_bucket), int(r.item_id)): float(r.score) for r in time_song.itertuples(index=False)},
    }


# ============================================================
# 6. 单样本召回
# ============================================================

def normalized_recent_profile(prefix: pd.DataFrame, n: int, decay: float) -> Dict[Tuple[str, str], float]:
    if prefix.empty:
        return {}
    recent = prefix.tail(n)
    ages = np.arange(len(recent) - 1, -1, -1, dtype=float)
    weights = recent["event_weight"].to_numpy(dtype=float) * np.power(decay, ages)
    result: Dict[Tuple[str, str], float] = defaultdict(float)
    for style, mood, weight in zip(recent["style_tag"].astype(str), recent["mood_tag"].astype(str), weights):
        result[(style, mood)] += float(weight)
    total = sum(result.values())
    return {k: v / total for k, v in result.items()} if total > 0 else {}


def dynamic_user_maps(prefix: pd.DataFrame, time_bucket: str) -> Tuple[dict, dict]:
    long_weight: Dict[Tuple[str, str], float] = defaultdict(float)
    time_weight: Dict[Tuple[str, str], float] = defaultdict(float)
    for row in prefix.itertuples(index=False):
        key = (str(row.style_tag), str(row.mood_tag))
        long_weight[key] += float(row.event_weight)
        if str(row.time_bucket) == time_bucket:
            time_weight[key] += float(row.event_weight)
    long_total = sum(long_weight.values())
    time_total = sum(time_weight.values())
    long_score = {k: v / long_total for k, v in long_weight.items()} if long_total > 0 else {}
    time_score = {k: v / time_total for k, v in time_weight.items()} if time_total > 0 else {}
    return long_score, time_score


def new_train_state() -> dict:
    return {
        "combo_weight": defaultdict(float),
        "combo_total": 0.0,
        "time_combo_weight": defaultdict(float),
        "time_total": defaultdict(float),
        "song_count": defaultdict(int),
        "song_weight": defaultdict(float),
        "song_meta": {},
    }


def update_train_state(state: MutableMapping[str, object], row) -> None:
    style = str(row.style_tag)
    mood = str(row.mood_tag)
    bucket = str(row.time_bucket)
    item = int(row.item_id)
    weight = float(row.event_weight)
    combo = (style, mood)

    state["combo_weight"][combo] += weight  # type: ignore[index]
    state["combo_total"] = float(state["combo_total"]) + weight
    state["time_combo_weight"][(bucket, style, mood)] += weight  # type: ignore[index]
    state["time_total"][bucket] += weight  # type: ignore[index]
    state["song_count"][item] += 1  # type: ignore[index]
    state["song_weight"][item] += weight  # type: ignore[index]
    state["song_meta"][item] = (style, mood)  # type: ignore[index]


def rank_combos(
    user_id: int,
    time_bucket: str,
    prefix: pd.DataFrame,
    split: str,
    profiles: Mapping[str, object],
    cfg: RecallConfig,
    train_state: Optional[Mapping[str, object]] = None,
) -> List[dict]:
    recent = normalized_recent_profile(prefix, cfg.recent_history_n, cfg.recent_decay)
    if split == "train" and train_state is not None:
        combo_total = float(train_state["combo_total"])
        combo_weight = train_state["combo_weight"]
        time_total = float(train_state["time_total"].get(time_bucket, 0.0))  # type: ignore[union-attr,index]
        time_weight = train_state["time_combo_weight"]
        user_long_map = {
            key: float(value) / combo_total
            for key, value in combo_weight.items()  # type: ignore[union-attr]
        } if combo_total > 0 else {}
        user_time_map = {
            (style, mood): float(value) / time_total
            for (bucket, style, mood), value in time_weight.items()  # type: ignore[union-attr]
            if str(bucket) == time_bucket
        } if time_total > 0 else {}
    elif split == "train":
        user_long_map, user_time_map = dynamic_user_maps(prefix, time_bucket)
    else:
        user_long_map = {
            (style, mood): float(score)
            for (uid, style, mood), score in profiles["user_long"].items()  # type: ignore[union-attr,index]
            if int(uid) == user_id
        }
        user_time_map = {
            (style, mood): float(score)
            for (uid, bucket, style, mood), score in profiles["user_time"].items()  # type: ignore[union-attr,index]
            if int(uid) == user_id and str(bucket) == time_bucket
        }

    rows: List[dict] = []
    for style, mood in profiles["combo_universe"]:  # type: ignore[index]
        time_hot = float(profiles["time_hot"].get((time_bucket, style, mood), 0.0))  # type: ignore[union-attr,index]
        global_hot = float(profiles["global_hot"].get((style, mood), 0.0))  # type: ignore[union-attr,index]
        user_time = float(user_time_map.get((style, mood), 0.0))
        user_long = float(user_long_map.get((style, mood), 0.0))
        recent_score = float(recent.get((style, mood), 0.0))
        total = (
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
                "time_hot_score": time_hot,
                "global_hot_score": global_hot,
                "user_time_score": user_time,
                "user_long_score": user_long,
                "recent_combo_score": recent_score,
                "combo_score": float(total),
            }
        )
    rows.sort(key=lambda r: (r["combo_score"], r["time_hot_score"], r["recent_combo_score"]), reverse=True)
    return rows[: cfg.combo_top_k]


def dynamic_song_arrays(prefix: pd.DataFrame) -> Optional[dict]:
    if prefix.empty:
        return None
    grouped = (
        prefix.groupby(["item_id", "style_tag", "mood_tag"], as_index=False)
        .agg(play_count=("item_id", "size"), weight_sum=("event_weight", "sum"))
    )
    if grouped.empty:
        return None
    max_count = max(float(grouped["play_count"].max()), 1.0)
    max_weight = max(float(grouped["weight_sum"].max()), 1e-12)
    grouped["score"] = 0.40 * grouped["play_count"] / max_count + 0.60 * grouped["weight_sum"] / max_weight
    return {
        "item_id": grouped["item_id"].to_numpy(dtype=np.int64),
        "style_tag": grouped["style_tag"].astype(str).to_numpy(dtype=object),
        "mood_tag": grouped["mood_tag"].astype(str).to_numpy(dtype=object),
        "user_song_hot_score": grouped["score"].to_numpy(dtype=np.float64),
    }


def dynamic_song_arrays_from_state(state: Mapping[str, object]) -> Optional[dict]:
    song_count = state["song_count"]
    song_weight = state["song_weight"]
    song_meta = state["song_meta"]
    if not song_count:
        return None
    items = np.asarray(sorted(int(item) for item in song_count.keys()), dtype=np.int64)  # type: ignore[union-attr]
    counts = np.asarray([float(song_count[int(item)]) for item in items], dtype=np.float64)  # type: ignore[index]
    weights = np.asarray([float(song_weight[int(item)]) for item in items], dtype=np.float64)  # type: ignore[index]
    max_count = max(float(counts.max()), 1.0)
    max_weight = max(float(weights.max()), 1e-12)
    scores = 0.40 * counts / max_count + 0.60 * weights / max_weight
    styles = np.asarray([str(song_meta[int(item)][0]) for item in items], dtype=object)  # type: ignore[index]
    moods = np.asarray([str(song_meta[int(item)][1]) for item in items], dtype=object)  # type: ignore[index]
    return {
        "item_id": items,
        "style_tag": styles,
        "mood_tag": moods,
        "user_song_hot_score": scores,
    }


def top_indices_with_combo_limit(scores: np.ndarray, combos: Sequence[Tuple[str, str]], top_k: int, max_per_combo: int) -> np.ndarray:
    if len(scores) == 0:
        return np.asarray([], dtype=np.int64)
    order = np.argsort(-scores, kind="stable")
    if max_per_combo <= 0:
        return order[:top_k].astype(np.int64)
    selected: List[int] = []
    counts: Dict[Tuple[str, str], int] = defaultdict(int)
    for idx in order:
        key = combos[int(idx)]
        if counts[key] >= max_per_combo:
            continue
        selected.append(int(idx))
        counts[key] += 1
        if len(selected) >= top_k:
            break
    if len(selected) < min(top_k, len(order)):
        selected_set = set(selected)
        for idx in order:
            idx = int(idx)
            if idx in selected_set:
                continue
            selected.append(idx)
            if len(selected) >= top_k:
                break
    return np.asarray(selected, dtype=np.int64)


def recall_song_rows(
    user_id: int,
    split: str,
    time_bucket: str,
    prefix: pd.DataFrame,
    combo_rows: Sequence[dict],
    profiles: Mapping[str, object],
    cfg: RecallConfig,
    train_state: Optional[Mapping[str, object]] = None,
) -> List[dict]:
    if split == "train" and train_state is not None:
        arrays = dynamic_song_arrays_from_state(train_state)
    elif split == "train":
        arrays = dynamic_song_arrays(prefix)
    else:
        arrays = profiles["user_song_arrays"].get(user_id)  # type: ignore[union-attr,index]
    if arrays is None or len(arrays["item_id"]) == 0:
        return []

    combo_score_map = {(str(r["style_tag"]), str(r["mood_tag"])): float(r["combo_score"]) for r in combo_rows}
    combo_rank_map = {(str(r["style_tag"]), str(r["mood_tag"])): i for i, r in enumerate(combo_rows, start=1)}

    items = arrays["item_id"]
    styles = arrays["style_tag"]
    moods = arrays["mood_tag"]
    combos = [(str(s), str(m)) for s, m in zip(styles, moods)]
    combo_scores = np.asarray([combo_score_map.get(k, 0.0) for k in combos], dtype=np.float64)
    combo_ranks = np.asarray([combo_rank_map.get(k, 10**6) for k in combos], dtype=np.int64)
    matched = combo_ranks < 10**6
    base = np.flatnonzero(matched) if matched.any() else np.arange(len(items), dtype=np.int64)

    time_scores = np.asarray(
        [float(profiles["time_song"].get((time_bucket, int(item)), 0.0)) for item in items],  # type: ignore[union-attr,index]
        dtype=np.float64,
    )
    final_scores = (
        cfg.weight_combo_for_song * combo_scores
        + cfg.weight_user_song_hot * arrays["user_song_hot_score"]
        + cfg.weight_time_song_hot * time_scores
    )
    local = top_indices_with_combo_limit(
        final_scores[base],
        [combos[int(i)] for i in base],
        min(cfg.song_top_k, len(base)),
        cfg.max_songs_per_combo,
    )
    selected = base[local]

    result: List[dict] = []
    for rank, idx in enumerate(selected, start=1):
        key = combos[int(idx)]
        combo_info = next((r for r in combo_rows if (str(r["style_tag"]), str(r["mood_tag"])) == key), None)
        result.append(
            {
                "rank": rank,
                "item_id": int(items[idx]),
                "style_tag": str(styles[idx]),
                "mood_tag": str(moods[idx]),
                "hot_time_song_score": float(final_scores[idx]),
                "combo_rank": int(combo_ranks[idx]) if int(combo_ranks[idx]) < 10**6 else 0,
                "combo_score": float(combo_scores[idx]),
                "time_hot_score": float(combo_info["time_hot_score"]) if combo_info else 0.0,
                "global_hot_score": float(combo_info["global_hot_score"]) if combo_info else 0.0,
                "user_time_score": float(combo_info["user_time_score"]) if combo_info else 0.0,
                "user_long_score": float(combo_info["user_long_score"]) if combo_info else 0.0,
                "recent_combo_score": float(combo_info["recent_combo_score"]) if combo_info else 0.0,
                "user_song_hot_score": float(arrays["user_song_hot_score"][idx]),
                "time_song_hot_score": float(time_scores[idx]),
            }
        )
    return result


# ============================================================
# 7. 输出和指标
# ============================================================

def append_rows(path: Path, rows: List[dict], write_header: bool) -> bool:
    if not rows:
        return write_header
    pd.DataFrame(rows, columns=OUTPUT_COLUMNS).to_csv(
        path,
        mode="a",
        header=not write_header,
        index=False,
        encoding="utf-8-sig",
    )
    rows.clear()
    return True


def split_positions(n: int, train_end: int, val_end: int, split: str) -> range:
    if split == "train":
        return range(1, train_end)
    if split == "val":
        return range(train_end, val_end)
    return range(val_end, n)


def metrics_from_summary(summary: List[dict]) -> dict:
    if not summary:
        return {"scored_samples": 0}
    df = pd.DataFrame(summary)
    return {
        "scored_samples": int(len(df)),
        "query_coverage": 1.0,
        "style_hit_at_1": float(df["style_hit_at_1"].mean()),
        "mood_hit_at_1": float(df["mood_hit_at_1"].mean()),
        "joint_hit_at_1": float(df["joint_hit_at_1"].mean()),
        "exact_item_hit_at_1": float(df["exact_item_hit_at_1"].mean()),
        "mean_candidate_count": float(df["candidate_count"].mean()),
        "joint_recall_at_10": float(df["joint_recall_at_10"].mean()),
        "exact_item_recall_at_10": float(df["exact_item_recall_at_10"].mean()),
        "joint_recall_at_20": float(df["joint_recall_at_20"].mean()),
        "exact_item_recall_at_20": float(df["exact_item_recall_at_20"].mean()),
        "joint_recall_at_50": float(df["joint_recall_at_50"].mean()),
        "exact_item_recall_at_50": float(df["exact_item_recall_at_50"].mean()),
    }


def generate_split(
    events: pd.DataFrame,
    boundaries: Mapping[int, dict],
    split: str,
    profiles: Mapping[str, object],
    cfg: RecallConfig,
    output_path: Path,
) -> Tuple[dict, int]:
    if output_path.exists():
        output_path.unlink()
    buffer: List[dict] = []
    summary: List[dict] = []
    wrote_header = False
    processed = 0
    expected = sum(
        len(list(split_positions(len(boundary["indices"]), boundary["train_end"], boundary["val_end"], split)))
        for boundary in boundaries.values()
    )

    for user_id, boundary in boundaries.items():
        rows = events.loc[boundary["indices"]].sort_values(["start_time", "history_id"], kind="stable").reset_index(drop=True)
        positions = list(split_positions(len(rows), boundary["train_end"], boundary["val_end"], split))
        train_state = new_train_state() if split == "train" else None
        last_added_pos = -1
        for target_pos in positions:
            if train_state is not None:
                while last_added_pos < target_pos - 1:
                    last_added_pos += 1
                    update_train_state(train_state, rows.iloc[last_added_pos])
            if cfg.max_samples_per_split > 0 and processed >= cfg.max_samples_per_split:
                break
            target = rows.iloc[target_pos]
            prefix = rows.iloc[:target_pos]
            true_item = int(target["item_id"])
            true_style = str(target["style_tag"])
            true_mood = str(target["mood_tag"])
            bucket = str(target["time_bucket"])
            sample_id = f"{split}_u{int(user_id)}_p{int(target_pos)}"

            combo_rows = rank_combos(int(user_id), bucket, prefix, split, profiles, cfg, train_state=train_state)
            candidates = recall_song_rows(int(user_id), split, bucket, prefix, combo_rows, profiles, cfg, train_state=train_state)
            prior_items = set(prefix["item_id"].astype(np.int64).tolist())

            joint_flags: List[int] = []
            exact_flags: List[int] = []
            for candidate in candidates:
                joint = int(candidate["style_tag"] == true_style and candidate["mood_tag"] == true_mood)
                exact = int(int(candidate["item_id"]) == true_item)
                joint_flags.append(joint)
                exact_flags.append(exact)
                buffer.append(
                    {
                        "sample_id": sample_id,
                        "split": split,
                        "user_id": int(user_id),
                        "target_position": int(target_pos),
                        "target_history_id": int(target["history_id"]),
                        "target_time": target["start_time"],
                        "time_bucket": bucket,
                        **candidate,
                        "recall_source": "hot_time",
                        "seen_before_target": int(int(candidate["item_id"]) in prior_items),
                        "true_item_id": true_item,
                        "true_style_tag": true_style,
                        "true_mood_tag": true_mood,
                        "joint_label": joint,
                        "exact_item_label": exact,
                    }
                )

            if candidates:
                top1 = candidates[0]
                summary.append(
                    {
                        "style_hit_at_1": int(top1["style_tag"] == true_style),
                        "mood_hit_at_1": int(top1["mood_tag"] == true_mood),
                        "joint_hit_at_1": int(joint_flags[0] == 1),
                        "exact_item_hit_at_1": int(exact_flags[0] == 1),
                        "candidate_count": len(candidates),
                        "joint_recall_at_10": int(any(joint_flags[:10])),
                        "exact_item_recall_at_10": int(any(exact_flags[:10])),
                        "joint_recall_at_20": int(any(joint_flags[:20])),
                        "exact_item_recall_at_20": int(any(exact_flags[:20])),
                        "joint_recall_at_50": int(any(joint_flags[:50])),
                        "exact_item_recall_at_50": int(any(exact_flags[:50])),
                    }
                )
            else:
                summary.append(
                    {
                        "style_hit_at_1": 0,
                        "mood_hit_at_1": 0,
                        "joint_hit_at_1": 0,
                        "exact_item_hit_at_1": 0,
                        "candidate_count": 0,
                        "joint_recall_at_10": 0,
                        "exact_item_recall_at_10": 0,
                        "joint_recall_at_20": 0,
                        "exact_item_recall_at_20": 0,
                        "joint_recall_at_50": 0,
                        "exact_item_recall_at_50": 0,
                    }
                )

            processed += 1
            if len(buffer) >= cfg.flush_rows:
                wrote_header = append_rows(output_path, buffer, wrote_header)
        if cfg.max_samples_per_split > 0 and processed >= cfg.max_samples_per_split:
            break

    wrote_header = append_rows(output_path, buffer, wrote_header)
    if not wrote_header:
        pd.DataFrame(columns=OUTPUT_COLUMNS).to_csv(output_path, index=False, encoding="utf-8-sig")

    metrics = metrics_from_summary(summary)
    metrics["expected_samples"] = int(expected)
    metrics["scored_samples"] = int(processed)
    metrics["query_coverage"] = float(processed / expected) if expected else 0.0
    return metrics, processed


# ============================================================
# 8. 主程序
# ============================================================

def main() -> None:
    args = parse_args()
    cfg = RecallConfig(
        train_ratio=float(args.train_ratio),
        val_ratio=float(args.val_ratio),
        min_played_seconds=float(args.min_played_seconds),
        min_play_ratio=float(args.min_play_ratio),
        min_user_events=int(args.min_user_events),
        combo_top_k=int(args.combo_top_k),
        song_top_k=int(args.song_top_k),
        recent_history_n=int(args.recent_history_n),
        recent_decay=float(args.recent_decay),
        max_songs_per_combo=int(args.max_songs_per_combo),
        splits=parse_splits(args.splits),
        max_samples_per_split=int(args.max_samples_per_split),
        flush_rows=max(1, int(args.flush_rows)),
    )
    validate_config(cfg)

    history_source = Path(args.history_data) if args.history_data else discover_history_source(DATA_DIR)
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    print("项目根目录：", PROJECT_ROOT)
    print("历史数据：", history_source)
    print("输出目录：", output_dir)
    print("生成切分：", ", ".join(cfg.splits))

    history, source_files = load_history(history_source)
    events = filter_history(history, cfg)
    boundaries, split_summary = compute_boundaries(events, cfg)

    train_indices: List[int] = []
    for boundary in boundaries.values():
        train_indices.extend(boundary["indices"][: boundary["train_end"]])
    train = events.loc[train_indices].copy()
    profiles = build_static_profiles(train)

    print(f"有效记录：{len(events):,}")
    print(f"用户数：{events['user_id'].nunique()}")
    print(f"训练记录：{len(train):,}")
    print(f"风格情绪组合：{len(profiles['combo_universe'])}")

    metrics: Dict[str, dict] = {}
    output_files: Dict[str, str] = {}
    for split in cfg.splits:
        print(f"\n========== 生成 {split} ==========")
        output_path = output_dir / f"hot_time_song_recall_{split}.csv"
        split_metrics, processed = generate_split(events, boundaries, split, profiles, cfg, output_path)
        metrics[split] = split_metrics
        output_files[split] = str(output_path)
        print(json.dumps(split_metrics, ensure_ascii=False, indent=2))
        print(f"已写入：{output_path}；样本数：{processed:,}")

    payload = {
        "data_source": str(history_source),
        "source_files": source_files,
        "config": asdict(cfg),
        "split_summary": split_summary,
        "metrics": metrics,
        "output_files": output_files,
    }
    metrics_path = output_dir / "hot_time_metrics.json"
    metrics_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print("\n完成：", metrics_path)


if __name__ == "__main__":
    main()
