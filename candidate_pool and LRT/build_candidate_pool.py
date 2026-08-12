#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
多路召回候选池合并脚本

目标：
1. 合并 GRU、热门时间段、M3E Embedding、用户画像四路候选。
2. 以 (sample_id, item_id) 为主键去重，同一歌曲只保留一行。
3. 保留每一路的召回标记、排名、原始分数、样本内归一化分数和辅助分数。
4. 重新计算风格+情绪联合标签 joint_label，作为最终排序主标签。
5. 分别生成 train / val / test 候选池，避免数据泄漏。
6. 使用分用户临时分区，降低大 CSV 合并时的内存压力。

推荐目录：

benteng-song/
├── data/
│   └── recall_and_candicate_pool/
│       ├── embedding_recall/
│       │   ├── embedding_recall_train.csv
│       │   ├── embedding_recall_val.csv
│       │   └── embedding_recall_test.csv
│       ├── user_profile_recall/
│       │   ├── user_profile_recall_train.csv
│       │   ├── user_profile_recall_val.csv
│       │   └── user_profile_recall_test.csv
│       ├── hot_time_recall/
│       │   ├── hot_time_song_recall_train.csv
│       │   ├── hot_time_song_recall_val.csv
│       │   └── hot_time_song_recall_test.csv
│       ├── gru_recall/
│       │   ├── gru_recall_train.csv
│       │   ├── gru_recall_val.csv
│       │   └── gru_recall_test.csv
│       └── candidate_pool/
│           ├── candidate_pool_train.csv
│           ├── candidate_pool_val.csv
│           ├── candidate_pool_test.csv
│           └── candidate_pool_summary.json
└── merge/、GRU/ 或项目根目录/
    └── build_candidate_pool.py

直接运行：
    python build_candidate_pool.py

只合并验证集和测试集：
    python build_candidate_pool.py --splits val,test

指定搜索目录：
    python build_candidate_pool.py --search-root D:\\benteng-song\\data\\recall_and_candicate_pool

默认 route-policy=intersection：
只有在所有所选 split 中都存在文件的路线才会被纳入，避免训练集没有某一路、
测试集却有该路特征。所有路线文件补齐后，会自动合并四路。
"""

from __future__ import annotations

import argparse
import json
import math
import re
import shutil
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd


# ============================================================
# 1. 相对路径
# ============================================================

SCRIPT_DIR = Path(__file__).resolve().parent

# 当前脚本在项目根目录
if (SCRIPT_DIR / "data").exists():
    PROJECT_ROOT = SCRIPT_DIR

# 当前脚本在项目根目录的一级子目录
# 例如：D:\benteng-song\candidate_pool and LRT
elif (SCRIPT_DIR.parent / "data").exists():
    PROJECT_ROOT = SCRIPT_DIR.parent

else:
    raise FileNotFoundError(
        "无法定位项目根目录。\n"
        f"当前脚本目录：{SCRIPT_DIR}\n"
        "请保证项目根目录下存在 data 文件夹。"
    )

DATA_DIR = PROJECT_ROOT / "data"

# 搜索各路召回结果的位置
DEFAULT_SEARCH_ROOT = DATA_DIR / "recall_and_candicate_pool"

# 统一候选池输出位置
DEFAULT_OUTPUT_DIR = DATA_DIR / "recall_and_candicate_pool" / "candidate_pool"

DEFAULT_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ============================================================
# 2. 配置
# ============================================================

ROUTE_NAMES = ("embedding", "profile", "hot_time", "gru")
SPLIT_NAMES = ("train", "val", "test")
KEY_COLUMNS = ["sample_id", "item_id"]

# 在路线间应该完全一致的字段。
STRICT_METADATA_COLUMNS = [
    "split",
    "user_id",
    "target_position",
    "target_history_id",
    "target_time",
    "true_item_id",
    "true_style_tag",
    "true_mood_tag",
]

# 候选歌曲标签可能因不同标签表版本而发生少量冲突。
# 合并时按 profile > hot_time > gru > embedding 的优先级选择，并记录冲突。
CANDIDATE_LABEL_COLUMNS = ["style_tag", "mood_tag"]

# 可以从任意一路补充的通用字段。
OPTIONAL_METADATA_COLUMNS = ["song_artist", "time_bucket"]

COMMON_INPUT_COLUMNS = set(
    KEY_COLUMNS
    + STRICT_METADATA_COLUMNS
    + CANDIDATE_LABEL_COLUMNS
    + OPTIONAL_METADATA_COLUMNS
    + ["rank", "recall_source", "joint_label", "exact_item_label", "seen_before_target"]
)

PRIMARY_SCORE_CANDIDATES: Dict[str, Tuple[str, ...]] = {
    "embedding": ("embedding_score", "score"),
    "profile": ("profile_score", "score"),
    "hot_time": ("hot_time_song_score", "hot_time_score", "score"),
    "gru": (
        "gru_score",
        "gru_song_score",
        "final_score",
        "score",
        "item_score",
    ),
}

ROUTE_PATTERNS: Dict[str, Tuple[str, ...]] = {
    "embedding": (
        "embedding_recall_{split}.csv",
        "embedding_recall_{split}*.csv",
    ),
    "profile": (
        "user_profile_recall_{split}.csv",
        "user_profile_recall_{split}*.csv",
        "profile_recall_{split}.csv",
    ),
    "hot_time": (
        "hot_time_song_recall_{split}.csv",
        "hot_time_recall_{split}.csv",
        "hot_time_song_recall_{split}*.csv",
    ),
    "gru": (
        "gru_recall_{split}.csv",
        "gru_song_recall_{split}.csv",
        "gru_batch_recall_{split}.csv",
        "gru_recall_{split}*.csv",
    ),
}

EXPECTED_ROUTE_DIRS: Dict[str, Tuple[str, ...]] = {
    "embedding": ("embedding_recall",),
    "profile": ("user_profile_recall", "profile_recall"),
    "hot_time": ("hot_time_recall", "hot_time_style_mood_recall"),
    "gru": ("gru_recall",),
}


@dataclass(frozen=True)
class MergeConfig:
    splits: Tuple[str, ...]
    routes: Tuple[str, ...]
    route_policy: str
    chunk_rows: int
    missing_rank_value: int
    keep_temp: bool
    users: Tuple[int, ...]
    strict_metadata: bool


# ============================================================
# 3. 参数解析
# ============================================================


def parse_csv_values(text: str) -> Tuple[str, ...]:
    return tuple(part.strip().lower() for part in text.split(",") if part.strip())


def parse_users(text: str) -> Tuple[int, ...]:
    if not text.strip():
        return tuple()
    values: List[int] = []
    for part in text.split(","):
        part = part.strip()
        if part:
            values.append(int(part))
    return tuple(dict.fromkeys(values))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Merge multi-route recall CSV files into candidate pools.")
    parser.add_argument(
        "--search-root",
        default=str(DEFAULT_SEARCH_ROOT),
        help="递归搜索各路召回文件的根目录，默认 data/recall_and_candicate_pool。",
    )
    parser.add_argument(
        "--output-dir",
        default=str(DEFAULT_OUTPUT_DIR),
        help="候选池输出目录。",
    )
    parser.add_argument(
        "--splits",
        default="train,val,test",
        help="要处理的切分，例如 train,val,test 或 val,test。",
    )
    parser.add_argument(
        "--routes",
        default="embedding,profile,hot_time,gru",
        help="请求合并的召回路线。",
    )
    parser.add_argument(
        "--route-policy",
        choices=["intersection", "available", "strict"],
        default="intersection",
        help=(
            "intersection=仅使用所有 split 都具备的路线；"
            "available=每个 split 使用可用路线；"
            "strict=任一路缺失即报错。"
        ),
    )
    parser.add_argument(
        "--chunk-rows",
        type=int,
        default=200_000,
        help="读取大 CSV 时每块行数。",
    )
    parser.add_argument(
        "--missing-rank-value",
        type=int,
        default=999,
        help="未被某一路召回时填充的排名。",
    )
    parser.add_argument(
        "--users",
        default="",
        help="只处理指定用户，逗号分隔；为空表示全部。主要用于调试。",
    )
    parser.add_argument(
        "--keep-temp",
        action="store_true",
        help="保留分用户临时文件。",
    )
    parser.add_argument(
        "--no-strict-metadata",
        action="store_true",
        help="路线间元数据不一致时仅警告，不终止。",
    )
    return parser.parse_args()


def validate_names(values: Sequence[str], allowed: Sequence[str], name: str) -> Tuple[str, ...]:
    unknown = sorted(set(values) - set(allowed))
    if unknown:
        raise ValueError(f"未知{name}：{unknown}；允许值：{list(allowed)}")
    if not values:
        raise ValueError(f"{name}不能为空。")
    return tuple(dict.fromkeys(values))


# ============================================================
# 4. 文件发现
# ============================================================


def candidate_priority(path: Path, route: str, split: str, search_root: Path) -> Tuple[int, int, int, str]:
    exact_names = [pattern.format(split=split) for pattern in ROUTE_PATTERNS[route] if "*" not in pattern]
    exact = int(path.name not in exact_names)
    expected_dir = int(not any(part in EXPECTED_ROUTE_DIRS[route] for part in path.parts))
    try:
        depth = len(path.relative_to(search_root).parts)
    except ValueError:
        depth = len(path.parts)
    return exact, expected_dir, depth, str(path)


def discover_route_file(search_root: Path, route: str, split: str) -> Optional[Path]:
    matches: List[Path] = []
    for pattern in ROUTE_PATTERNS[route]:
        resolved_pattern = pattern.format(split=split)
        matches.extend(path for path in search_root.rglob(resolved_pattern) if path.is_file())

    # 去重，并排除候选池自身和临时目录。
    unique: Dict[str, Path] = {}
    for path in matches:
        lowered_parts = {part.lower() for part in path.parts}
        if "candidate_pool" in lowered_parts or ".candidate_pool_tmp" in lowered_parts:
            continue
        unique[str(path.resolve())] = path.resolve()

    if not unique:
        return None

    candidates = sorted(
        unique.values(),
        key=lambda p: candidate_priority(p, route, split, search_root),
    )
    if len(candidates) > 1:
        print(f"警告：{route}/{split} 找到多个文件，使用：{candidates[0]}")
        for extra in candidates[1:4]:
            print(f"      其他候选：{extra}")
    return candidates[0]


def discover_all_files(
    search_root: Path,
    splits: Sequence[str],
    routes: Sequence[str],
) -> Dict[str, Dict[str, Optional[Path]]]:
    discovered: Dict[str, Dict[str, Optional[Path]]] = {}
    for split in splits:
        discovered[split] = {}
        for route in routes:
            discovered[split][route] = discover_route_file(search_root, route, split)
    return discovered


def choose_active_routes(
    discovered: Mapping[str, Mapping[str, Optional[Path]]],
    splits: Sequence[str],
    routes: Sequence[str],
    policy: str,
) -> Dict[str, Tuple[str, ...]]:
    missing = {
        (split, route)
        for split in splits
        for route in routes
        if discovered[split][route] is None
    }

    if policy == "strict" and missing:
        detail = ", ".join(f"{split}/{route}" for split, route in sorted(missing))
        raise FileNotFoundError(f"严格模式下缺少召回文件：{detail}")

    if policy == "intersection":
        common_routes = tuple(
            route
            for route in routes
            if all(discovered[split][route] is not None for split in splits)
        )
        if not common_routes:
            raise FileNotFoundError("没有任何召回路线同时具备所有所选 split 的文件。")
        return {split: common_routes for split in splits}

    return {
        split: tuple(route for route in routes if discovered[split][route] is not None)
        for split in splits
    }


# ============================================================
# 5. 路线数据标准化
# ============================================================


def read_header(path: Path) -> List[str]:
    return list(pd.read_csv(path, nrows=0).columns)


def choose_primary_score(route: str, columns: Sequence[str]) -> Optional[str]:
    for name in PRIMARY_SCORE_CANDIDATES[route]:
        if name in columns:
            return name
    return None


def route_feature_name(route: str, column: str, primary_score: Optional[str]) -> str:
    if column == "rank":
        return f"{route}_rank"
    if column == "seen_before_target":
        return f"{route}_seen_before_target"
    if primary_score is not None and column == primary_score:
        return f"{route}_score"
    if column.startswith(f"{route}_"):
        return column
    # profile 文件本身常以 profile_ 开头；hot_time、embedding、gru 同理。
    return f"{route}_{column}"


def required_usecols(path: Path, route: str) -> Tuple[List[str], Optional[str]]:
    columns = read_header(path)
    missing = [name for name in KEY_COLUMNS if name not in columns]
    if missing:
        raise ValueError(f"{path} 缺少主键字段：{missing}")

    primary_score = choose_primary_score(route, columns)
    selected: List[str] = []
    for col in columns:
        if col in COMMON_INPUT_COLUMNS:
            selected.append(col)
            continue
        # 除明显文本说明字段外，保留路线的辅助特征。
        if col.lower() in {"reason", "recommend_reason", "explanation"}:
            continue
        selected.append(col)
    return selected, primary_score


def coerce_common_types(df: pd.DataFrame) -> pd.DataFrame:
    for col in ["user_id", "target_position", "target_history_id", "item_id", "true_item_id"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").astype("Int64")
    if "sample_id" in df.columns:
        df["sample_id"] = df["sample_id"].astype(str)
    for col in ["split", "style_tag", "mood_tag", "true_style_tag", "true_mood_tag", "song_artist", "time_bucket"]:
        if col in df.columns:
            df[col] = df[col].astype("string")
    return df


def standardize_route_chunk(
    chunk: pd.DataFrame,
    route: str,
    split: str,
    primary_score: Optional[str],
) -> pd.DataFrame:
    chunk = chunk.copy()
    if "split" not in chunk.columns:
        chunk["split"] = split
    else:
        observed = set(chunk["split"].dropna().astype(str).str.lower().unique())
        if observed and observed != {split}:
            raise ValueError(f"{route}/{split} 文件内 split 值不一致：{observed}")

    rename_map: Dict[str, str] = {}
    for col in chunk.columns:
        if col in KEY_COLUMNS or col in STRICT_METADATA_COLUMNS or col in CANDIDATE_LABEL_COLUMNS or col in OPTIONAL_METADATA_COLUMNS:
            continue
        if col in {"recall_source", "joint_label", "exact_item_label"}:
            continue
        rename_map[col] = route_feature_name(route, col, primary_score)
    chunk = chunk.rename(columns=rename_map)

    # 删除输入标签，合并后统一重新计算，避免不同路线中的旧标签不一致。
    chunk = chunk.drop(columns=["recall_source", "joint_label", "exact_item_label"], errors="ignore")
    chunk[f"{route}_flag"] = np.uint8(1)

    if f"{route}_rank" not in chunk.columns:
        chunk[f"{route}_rank"] = 1
    chunk[f"{route}_rank"] = pd.to_numeric(chunk[f"{route}_rank"], errors="coerce")

    score_col = f"{route}_score"
    if score_col not in chunk.columns:
        rank_values = chunk[f"{route}_rank"].replace(0, np.nan)
        chunk[score_col] = 1.0 / rank_values
    chunk[score_col] = pd.to_numeric(chunk[score_col], errors="coerce")

    chunk = coerce_common_types(chunk)
    chunk = chunk.dropna(subset=["sample_id", "item_id", "user_id"])
    chunk["item_id"] = chunk["item_id"].astype(np.int64)
    chunk["user_id"] = chunk["user_id"].astype(np.int64)

    # 尽量压缩路线数值特征。
    protected = set(KEY_COLUMNS + STRICT_METADATA_COLUMNS + CANDIDATE_LABEL_COLUMNS + OPTIONAL_METADATA_COLUMNS)
    for col in chunk.columns:
        if col in protected:
            continue
        if col.endswith("_flag"):
            chunk[col] = pd.to_numeric(chunk[col], errors="coerce").fillna(0).astype(np.uint8)
        elif pd.api.types.is_numeric_dtype(chunk[col]):
            chunk[col] = pd.to_numeric(chunk[col], errors="coerce").astype(np.float32)

    return chunk


def safe_user_filename(user_id: object) -> str:
    text = str(user_id)
    return re.sub(r"[^0-9A-Za-z_.-]+", "_", text)


def partition_route_file(
    path: Path,
    route: str,
    split: str,
    temp_route_dir: Path,
    chunk_rows: int,
    selected_users: Sequence[int],
) -> Tuple[int, List[int]]:
    usecols, primary_score = required_usecols(path, route)
    temp_route_dir.mkdir(parents=True, exist_ok=True)
    total_rows = 0
    user_ids: set[int] = set()
    allowed_users = set(selected_users)

    for chunk in pd.read_csv(path, usecols=usecols, chunksize=chunk_rows, low_memory=False):
        chunk = standardize_route_chunk(chunk, route, split, primary_score)
        if allowed_users:
            chunk = chunk[chunk["user_id"].isin(allowed_users)].copy()
        if chunk.empty:
            continue

        total_rows += len(chunk)
        for user_id, user_chunk in chunk.groupby("user_id", sort=False):
            uid = int(user_id)
            user_ids.add(uid)
            target = temp_route_dir / f"user_{safe_user_filename(uid)}.csv"
            user_chunk.to_csv(
                target,
                mode="a",
                header=not target.exists(),
                index=False,
                encoding="utf-8-sig",
            )

    return total_rows, sorted(user_ids)


# ============================================================
# 6. 单用户路线归一化与合并
# ============================================================


def normalize_route_frame(df: pd.DataFrame, route: str) -> pd.DataFrame:
    if df.empty:
        return df

    rank_col = f"{route}_rank"
    score_col = f"{route}_score"

    df[rank_col] = pd.to_numeric(df[rank_col], errors="coerce")
    df[score_col] = pd.to_numeric(df[score_col], errors="coerce")

    # 同一路同一样本同一歌曲重复时，保留排名最好、分数最高的一条。
    df = df.sort_values(
        ["sample_id", "item_id", rank_col, score_col],
        ascending=[True, True, True, False],
        kind="stable",
    ).drop_duplicates(KEY_COLUMNS, keep="first")

    group = df.groupby("sample_id", sort=False)[score_col]
    score_min = group.transform("min")
    score_max = group.transform("max")
    score_mean = group.transform("mean")
    score_std = group.transform("std").fillna(0.0)
    denom = score_max - score_min

    df[f"{route}_score_norm"] = np.where(
        denom.abs() > 1e-12,
        (df[score_col] - score_min) / denom,
        1.0,
    ).astype(np.float32)
    df[f"{route}_score_z"] = np.where(
        score_std.abs() > 1e-12,
        (df[score_col] - score_mean) / score_std,
        0.0,
    ).astype(np.float32)

    valid_rank = df[rank_col].where(df[rank_col] > 0)
    df[f"{route}_reciprocal_rank"] = (1.0 / valid_rank).fillna(0.0).astype(np.float32)
    df[f"{route}_candidate_count"] = (
        df.groupby("sample_id", sort=False)["item_id"].transform("size").astype(np.int32)
    )
    df[f"{route}_flag"] = np.uint8(1)
    return df


def normalized_time_string(series: pd.Series) -> pd.Series:
    parsed = pd.to_datetime(series, errors="coerce")
    return parsed.dt.strftime("%Y-%m-%d %H:%M:%S").astype("string")


def series_conflict_mask(left: pd.Series, right: pd.Series, column: str) -> pd.Series:
    both = left.notna() & right.notna()
    if column == "target_time":
        left_cmp = normalized_time_string(left)
        right_cmp = normalized_time_string(right)
    elif column in {"user_id", "target_position", "target_history_id", "true_item_id"}:
        left_cmp = pd.to_numeric(left, errors="coerce")
        right_cmp = pd.to_numeric(right, errors="coerce")
    else:
        left_cmp = left.astype("string")
        right_cmp = right.astype("string")
    return both & (left_cmp != right_cmp)


def merge_two_frames(
    left: pd.DataFrame,
    right: pd.DataFrame,
    strict_metadata: bool,
    conflict_counter: Counter,
) -> pd.DataFrame:
    overlap_common = [
        col
        for col in STRICT_METADATA_COLUMNS + CANDIDATE_LABEL_COLUMNS + OPTIONAL_METADATA_COLUMNS
        if col in left.columns and col in right.columns
    ]
    merged = left.merge(right, on=KEY_COLUMNS, how="outer", suffixes=("", "__new"), sort=False)

    for col in overlap_common:
        new_col = f"{col}__new"
        if new_col not in merged.columns:
            continue
        mask = series_conflict_mask(merged[col], merged[new_col], col)
        count = int(mask.sum())
        if count:
            conflict_counter[col] += count
            message = f"路线间字段 {col} 存在 {count} 行冲突。"
            if strict_metadata and col in STRICT_METADATA_COLUMNS:
                examples = merged.loc[mask, KEY_COLUMNS + [col, new_col]].head(5)
                raise ValueError(message + "\n" + examples.to_string(index=False))
            print("警告：" + message)
        merged[col] = merged[col].combine_first(merged[new_col])
        merged = merged.drop(columns=[new_col])

    # 右侧独有的通用字段在 merge 后没有后缀，不需要处理。
    return merged


def make_time_bucket(hour: object) -> str:
    try:
        value = int(hour)
    except (TypeError, ValueError):
        return "未知"
    if 0 <= value <= 5:
        return "凌晨"
    if 6 <= value <= 10:
        return "早晨"
    if 11 <= value <= 13:
        return "中午"
    if 14 <= value <= 17:
        return "下午"
    if 18 <= value <= 21:
        return "晚间"
    if 22 <= value <= 23:
        return "深夜"
    return "未知"


def finalize_candidate_frame(
    merged: pd.DataFrame,
    requested_routes: Sequence[str],
    missing_rank_value: int,
) -> pd.DataFrame:
    # 确保所有基础字段存在。
    for col in STRICT_METADATA_COLUMNS + CANDIDATE_LABEL_COLUMNS + OPTIONAL_METADATA_COLUMNS:
        if col not in merged.columns:
            merged[col] = pd.NA

    target_dt = pd.to_datetime(merged["target_time"], errors="coerce")
    merged["target_time"] = target_dt.dt.strftime("%Y-%m-%d %H:%M:%S")
    merged["target_hour"] = target_dt.dt.hour.fillna(-1).astype(np.int16)
    merged["target_weekday"] = target_dt.dt.weekday.fillna(-1).astype(np.int16)
    merged["target_is_weekend"] = target_dt.dt.weekday.isin([5, 6]).astype(np.uint8)

    derived_bucket = merged["target_hour"].map(make_time_bucket).astype("string")
    merged["time_bucket"] = merged["time_bucket"].astype("string").replace({"<NA>": pd.NA})
    merged["time_bucket"] = merged["time_bucket"].fillna(derived_bucket)

    merged["style_tag"] = merged["style_tag"].astype("string")
    merged["mood_tag"] = merged["mood_tag"].astype("string")
    merged["true_style_tag"] = merged["true_style_tag"].astype("string")
    merged["true_mood_tag"] = merged["true_mood_tag"].astype("string")
    merged["style_mood_combo"] = merged["style_tag"].fillna("") + "__" + merged["mood_tag"].fillna("")
    merged["true_style_mood_combo"] = (
        merged["true_style_tag"].fillna("") + "__" + merged["true_mood_tag"].fillna("")
    )

    merged["joint_label"] = (
        merged["style_tag"].eq(merged["true_style_tag"])
        & merged["mood_tag"].eq(merged["true_mood_tag"])
    ).astype(np.uint8)
    merged["exact_item_label"] = (
        pd.to_numeric(merged["item_id"], errors="coerce")
        == pd.to_numeric(merged["true_item_id"], errors="coerce")
    ).astype(np.uint8)

    route_flag_cols: List[str] = []
    route_norm_cols: List[str] = []
    route_rr_cols: List[str] = []
    route_rank_cols: List[str] = []
    route_seen_cols: List[str] = []

    for route in requested_routes:
        flag_col = f"{route}_flag"
        rank_col = f"{route}_rank"
        score_col = f"{route}_score"
        norm_col = f"{route}_score_norm"
        z_col = f"{route}_score_z"
        rr_col = f"{route}_reciprocal_rank"
        count_col = f"{route}_candidate_count"
        seen_col = f"{route}_seen_before_target"

        if flag_col not in merged.columns:
            merged[flag_col] = 0
        merged[flag_col] = pd.to_numeric(merged[flag_col], errors="coerce").fillna(0).astype(np.uint8)

        if rank_col not in merged.columns:
            merged[rank_col] = missing_rank_value
        merged[rank_col] = (
            pd.to_numeric(merged[rank_col], errors="coerce")
            .fillna(missing_rank_value)
            .clip(lower=1, upper=max(missing_rank_value, 32767))
            .astype(np.int32)
        )

        # 原始分数保留 NaN；对于 GRU 的负对数分数，不能用 0 表示缺失。
        if score_col not in merged.columns:
            merged[score_col] = np.nan
        merged[score_col] = pd.to_numeric(merged[score_col], errors="coerce").astype(np.float32)

        for col in [norm_col, z_col, rr_col]:
            if col not in merged.columns:
                merged[col] = 0.0
            merged[col] = pd.to_numeric(merged[col], errors="coerce").fillna(0.0).astype(np.float32)

        if count_col not in merged.columns:
            merged[count_col] = 0
        merged[count_col] = pd.to_numeric(merged[count_col], errors="coerce").fillna(0).astype(np.int32)

        if seen_col in merged.columns:
            merged[seen_col] = pd.to_numeric(merged[seen_col], errors="coerce").fillna(0).astype(np.uint8)
            route_seen_cols.append(seen_col)

        route_flag_cols.append(flag_col)
        route_norm_cols.append(norm_col)
        route_rr_cols.append(rr_col)
        route_rank_cols.append(rank_col)

    merged["route_count"] = merged[route_flag_cols].sum(axis=1).astype(np.uint8)
    merged["score_norm_sum"] = merged[route_norm_cols].sum(axis=1).astype(np.float32)
    merged["score_norm_max"] = merged[route_norm_cols].max(axis=1).astype(np.float32)
    merged["reciprocal_rank_sum"] = merged[route_rr_cols].sum(axis=1).astype(np.float32)

    rank_matrix = merged[route_rank_cols].to_numpy(dtype=np.int32, copy=False)
    present_matrix = merged[route_flag_cols].to_numpy(dtype=np.uint8, copy=False) > 0
    masked_rank = np.where(present_matrix, rank_matrix, missing_rank_value)
    merged["best_route_rank"] = masked_rank.min(axis=1).astype(np.int32)

    if route_seen_cols:
        merged["seen_before_target"] = merged[route_seen_cols].max(axis=1).astype(np.uint8)
    else:
        merged["seen_before_target"] = np.uint8(0)

    merged["candidate_pool_size"] = (
        merged.groupby("sample_id", sort=False)["item_id"].transform("size").astype(np.int32)
    )

    # 通用字段在前，路线特征随后，便于查看和后续训练。
    front = [
        "sample_id",
        "split",
        "user_id",
        "target_position",
        "target_history_id",
        "target_time",
        "target_hour",
        "target_weekday",
        "target_is_weekend",
        "time_bucket",
        "item_id",
        "song_artist",
        "style_tag",
        "mood_tag",
        "style_mood_combo",
        "seen_before_target",
        "true_item_id",
        "true_style_tag",
        "true_mood_tag",
        "true_style_mood_combo",
        "joint_label",
        "exact_item_label",
        "route_count",
        "candidate_pool_size",
        "best_route_rank",
        "score_norm_sum",
        "score_norm_max",
        "reciprocal_rank_sum",
    ]
    front = [col for col in front if col in merged.columns]
    remaining = [col for col in merged.columns if col not in front]
    remaining.sort(key=lambda col: (next((i for i, r in enumerate(requested_routes) if col.startswith(r + "_")), 999), col))
    merged = merged[front + remaining]

    merged = merged.sort_values(
        ["sample_id", "route_count", "score_norm_sum", "best_route_rank", "item_id"],
        ascending=[True, False, False, True, True],
        kind="stable",
    ).reset_index(drop=True)
    return merged


# ============================================================
# 7. Split 合并
# ============================================================


def list_partition_users(temp_split_dir: Path, routes: Sequence[str]) -> List[int]:
    users: set[int] = set()
    for route in routes:
        route_dir = temp_split_dir / route
        if not route_dir.exists():
            continue
        for path in route_dir.glob("user_*.csv"):
            match = re.fullmatch(r"user_(-?\d+)\.csv", path.name)
            if match:
                users.add(int(match.group(1)))
    return sorted(users)


def route_partition_path(temp_split_dir: Path, route: str, user_id: int) -> Path:
    return temp_split_dir / route / f"user_{safe_user_filename(user_id)}.csv"


def split_summary_from_frames(sample_stats_frames: Sequence[pd.DataFrame]) -> dict:
    if not sample_stats_frames:
        return {
            "samples": 0,
            "candidate_rows": 0,
            "mean_candidates": 0.0,
            "median_candidates": 0.0,
            "p95_candidates": 0.0,
            "max_candidates": 0,
            "joint_candidate_coverage": 0.0,
            "exact_item_candidate_coverage": 0.0,
        }
    stats = pd.concat(sample_stats_frames, ignore_index=True)
    return {
        "samples": int(len(stats)),
        "candidate_rows": int(stats["candidate_count"].sum()),
        "mean_candidates": float(stats["candidate_count"].mean()),
        "median_candidates": float(stats["candidate_count"].median()),
        "p95_candidates": float(stats["candidate_count"].quantile(0.95)),
        "max_candidates": int(stats["candidate_count"].max()),
        "joint_candidate_coverage": float(stats["joint_covered"].mean()),
        "exact_item_candidate_coverage": float(stats["exact_covered"].mean()),
    }


def merge_split(
    split: str,
    active_routes: Sequence[str],
    requested_routes: Sequence[str],
    discovered_files: Mapping[str, Optional[Path]],
    output_dir: Path,
    temp_root: Path,
    cfg: MergeConfig,
) -> dict:
    print(f"\n========== 处理 {split} ==========")
    temp_split_dir = temp_root / split
    temp_split_dir.mkdir(parents=True, exist_ok=True)

    route_input_rows: Dict[str, int] = {}
    route_user_ids: Dict[str, List[int]] = {}

    for route in active_routes:
        path = discovered_files[route]
        if path is None:
            continue
        print(f"分区 {route}: {path}")
        rows, users = partition_route_file(
            path=path,
            route=route,
            split=split,
            temp_route_dir=temp_split_dir / route,
            chunk_rows=cfg.chunk_rows,
            selected_users=cfg.users,
        )
        route_input_rows[route] = rows
        route_user_ids[route] = users
        print(f"  行数：{rows:,}；用户数：{len(users)}")

    users = list_partition_users(temp_split_dir, active_routes)
    if cfg.users:
        users = [uid for uid in users if uid in set(cfg.users)]
    if not users:
        raise ValueError(f"{split} 没有可合并的用户数据。")

    output_path = output_dir / f"candidate_pool_{split}.csv"
    if output_path.exists():
        output_path.unlink()

    wrote_header = False
    conflict_counter: Counter = Counter()
    sample_stats_frames: List[pd.DataFrame] = []
    route_overlap_counter: Counter = Counter()
    total_output_rows = 0

    for index, user_id in enumerate(users, start=1):
        route_frames: List[Tuple[str, pd.DataFrame]] = []
        for route in active_routes:
            part_path = route_partition_path(temp_split_dir, route, user_id)
            if not part_path.exists():
                continue
            frame = pd.read_csv(part_path, low_memory=False)
            frame = coerce_common_types(frame)
            frame = normalize_route_frame(frame, route)
            route_frames.append((route, frame))

        if not route_frames:
            continue

        metadata_priority = {"profile": 0, "hot_time": 1, "gru": 2, "embedding": 3}
        route_frames.sort(key=lambda pair: metadata_priority.get(pair[0], 99))

        merged = route_frames[0][1]
        for _, frame in route_frames[1:]:
            merged = merge_two_frames(
                merged,
                frame,
                strict_metadata=cfg.strict_metadata,
                conflict_counter=conflict_counter,
            )

        merged = finalize_candidate_frame(
            merged=merged,
            requested_routes=requested_routes,
            missing_rank_value=cfg.missing_rank_value,
        )

        sample_stats = (
            merged.groupby("sample_id", sort=False)
            .agg(
                candidate_count=("item_id", "size"),
                joint_covered=("joint_label", "max"),
                exact_covered=("exact_item_label", "max"),
            )
            .reset_index()
        )
        sample_stats_frames.append(sample_stats)
        route_overlap_counter.update(merged["route_count"].value_counts().to_dict())

        merged.to_csv(
            output_path,
            mode="a",
            header=not wrote_header,
            index=False,
            encoding="utf-8-sig",
        )
        wrote_header = True
        total_output_rows += len(merged)
        print(
            f"  [{index:02d}/{len(users):02d}] 用户 {user_id}: "
            f"{sample_stats.shape[0]:,} 样本，{len(merged):,} 候选"
        )

    summary = split_summary_from_frames(sample_stats_frames)
    summary.update(
        {
            "output_file": str(output_path),
            "active_routes": list(active_routes),
            "input_rows_by_route": route_input_rows,
            "output_rows": int(total_output_rows),
            "route_count_distribution": {
                str(int(key)): int(value) for key, value in sorted(route_overlap_counter.items())
            },
            "metadata_conflicts": dict(conflict_counter),
        }
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return summary


# ============================================================
# 8. 主程序
# ============================================================


def jsonable_discovered(
    discovered: Mapping[str, Mapping[str, Optional[Path]]]
) -> Dict[str, Dict[str, Optional[str]]]:
    return {
        split: {
            route: (str(path) if path is not None else None)
            for route, path in route_map.items()
        }
        for split, route_map in discovered.items()
    }


def main() -> None:
    args = parse_args()
    splits = validate_names(parse_csv_values(args.splits), SPLIT_NAMES, "split")
    routes = validate_names(parse_csv_values(args.routes), ROUTE_NAMES, "route")
    users = parse_users(args.users)

    if args.chunk_rows <= 0:
        raise ValueError("--chunk-rows 必须大于 0。")
    if args.missing_rank_value <= 1:
        raise ValueError("--missing-rank-value 应大于正常 Top-K 排名。")

    cfg = MergeConfig(
        splits=splits,
        routes=routes,
        route_policy=args.route_policy,
        chunk_rows=args.chunk_rows,
        missing_rank_value=args.missing_rank_value,
        keep_temp=bool(args.keep_temp),
        users=users,
        strict_metadata=not bool(args.no_strict_metadata),
    )

    search_root = Path(args.search_root).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    if not search_root.exists():
        raise FileNotFoundError(f"搜索目录不存在：{search_root}")
    output_dir.mkdir(parents=True, exist_ok=True)

    print("项目根目录：", PROJECT_ROOT)
    print("搜索目录：", search_root)
    print("输出目录：", output_dir)
    print("处理 split：", ", ".join(splits))
    print("请求路线：", ", ".join(routes))
    print("路线策略：", cfg.route_policy)
    if users:
        print("仅处理用户：", users)

    discovered = discover_all_files(search_root, splits, routes)
    print("\n文件发现结果：")
    for split in splits:
        print(f"  {split}:")
        for route in routes:
            print(f"    {route:10s}: {discovered[split][route]}")

    active_by_split = choose_active_routes(
        discovered=discovered,
        splits=splits,
        routes=routes,
        policy=cfg.route_policy,
    )

    if cfg.route_policy == "intersection":
        included = active_by_split[splits[0]]
        excluded = [route for route in routes if route not in included]
        print("\n所有 split 统一使用路线：", ", ".join(included))
        if excluded:
            print("暂时跳过路线：", ", ".join(excluded))
            print("原因：这些路线没有同时具备所选 train/val/test 文件。补齐后重新运行即可自动加入。")

    temp_root = output_dir / ".candidate_pool_tmp"
    if temp_root.exists():
        shutil.rmtree(temp_root)
    temp_root.mkdir(parents=True, exist_ok=True)

    split_summaries: Dict[str, dict] = {}
    try:
        for split in splits:
            active_routes = active_by_split[split]
            if not active_routes:
                print(f"警告：{split} 没有可用路线，跳过。")
                continue
            split_summaries[split] = merge_split(
                split=split,
                active_routes=active_routes,
                requested_routes=routes,
                discovered_files=discovered[split],
                output_dir=output_dir,
                temp_root=temp_root,
                cfg=cfg,
            )
    finally:
        if not cfg.keep_temp and temp_root.exists():
            shutil.rmtree(temp_root)

    summary = {
        "search_root": str(search_root),
        "output_dir": str(output_dir),
        "config": {
            "splits": list(cfg.splits),
            "routes": list(cfg.routes),
            "route_policy": cfg.route_policy,
            "chunk_rows": cfg.chunk_rows,
            "missing_rank_value": cfg.missing_rank_value,
            "users": list(cfg.users),
            "strict_metadata": cfg.strict_metadata,
        },
        "discovered_files": jsonable_discovered(discovered),
        "active_routes_by_split": {
            split: list(value) for split, value in active_by_split.items()
        },
        "split_summaries": split_summaries,
    }
    summary_path = output_dir / "candidate_pool_summary.json"
    with summary_path.open("w", encoding="utf-8") as fp:
        json.dump(summary, fp, ensure_ascii=False, indent=2)

    print("\n全部完成。输出文件：")
    for split in splits:
        path = output_dir / f"candidate_pool_{split}.csv"
        if path.exists():
            print(" ", path)
    print(" ", summary_path)


if __name__ == "__main__":
    main()