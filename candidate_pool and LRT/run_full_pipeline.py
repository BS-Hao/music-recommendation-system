#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
V12全用户自动算法筛选流程（候选池 + 完整播放历史）。

外部输入仅为三份候选池和完整播放历史。程序会自行生成候选方法预测、
验证集时间折指标、用户级方法选择表、模型、中间文件和最终预测。

方法选择只读取训练集与验证集结果；测试真实标签只在最终统计阶段使用。
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import sys
import time
import warnings
import zipfile
from collections import Counter, defaultdict, deque
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, LGBMRanker

warnings.filterwarnings("ignore")

TARGET_USERS = [1, 2, 4, 5, 6, 8, 12]
K_MAX = 12
PERSONALIZED_BLEND_CONFIGS = {
    2: {
        "blend_name": "rank_context_blend_a",
        "weights": {
            "rank15": 0.16006219387054443,
            "rank31": 0.05654776468873024,
            "es": 0.10969899594783783,
            "sum": 0.11365964263677597,
            "gru": 0.05131332203745842,
            "hc5": 0.10891211777925491,
            "it": 0.25923988223075867,
            "c4t": 0.041459884494543076,
            "c4last": 0.05923641845583916,
        },
    },
    12: {
        "blend_name": "rank_context_blend_b",
        "weights": {
            "rank7": 0.12395365536212921,
            "rank31": 0.22178548574447632,
            "lm": 0.02839326672255993,
            "gru": 0.2324015498161316,
            "it": 0.3830662667751312,
        },
    },
}
PERSONALIZED_USERS = sorted(PERSONALIZED_BLEND_CONFIGS)
SEQUENCE_METHODS = ["candidate_score", "item_transition", "item_recent", "context4_recent"]
CORE_METHODS = set(SEQUENCE_METHODS)
METHOD_COMPLEXITY = {
    "candidate_score": 0,
    "item_transition": 1,
    "item_recent": 1,
    "context4_recent": 2,
    "item_ngram": 3,
    "personalized_ltr": 4,
    "personalized_ltr_ngram": 5,
    "online_ltr_gated": 6,
}


AGG_MAX = [
    "seen_before_target", "route_count", "score_norm_sum", "score_norm_max",
    "reciprocal_rank_sum", "embedding_flag", "embedding_score",
    "embedding_score_norm", "embedding_score_z", "embedding_reciprocal_rank",
    "embedding_seen_before_target", "profile_flag", "profile_combo_score",
    "profile_global_combo_score", "profile_long_combo_score",
    "profile_recent_combo_score", "profile_reciprocal_rank", "profile_score",
    "profile_score_norm", "profile_score_z", "profile_seen_before_target",
    "profile_user_song_frequency_score", "profile_user_song_recency_score",
    "hot_time_flag", "hot_time_combo_score", "hot_time_global_hot_score",
    "hot_time_recent_combo_score", "hot_time_reciprocal_rank", "hot_time_score",
    "hot_time_score_norm", "hot_time_score_z", "hot_time_seen_before_target",
    "hot_time_time_hot_score", "hot_time_time_song_hot_score",
    "hot_time_user_long_score", "hot_time_user_song_hot_score",
    "hot_time_user_time_score", "gru_flag", "gru_combo_log_prob",
    "gru_item_log_prob", "gru_mood_log_prob", "gru_reciprocal_rank",
    "gru_score", "gru_score_norm", "gru_score_z", "gru_seen_before_target",
    "gru_style_log_prob",
]
AGG_MIN = ["best_route_rank", "embedding_rank", "profile_rank", "hot_time_rank", "gru_rank"]
AGG_MEAN = [
    "seen_before_target", "score_norm_sum", "score_norm_max",
    "embedding_score_norm", "profile_score_norm", "hot_time_score_norm",
    "gru_score_norm", "profile_user_song_frequency_score",
    "profile_user_song_recency_score",
]
GROUP_COLS = [
    "sample_id", "split", "user_id", "target_position", "target_history_id",
    "target_time", "target_hour", "target_weekday", "target_is_weekend",
    "style_tag", "mood_tag", "true_item_id", "true_style_tag", "true_mood_tag",
]
V10_EXCLUDE = {
    "sample_id", "split", "user_id", "target_history_id", "target_time",
    "true_item_id", "true_style_tag", "true_mood_tag", "joint_label",
    "style_label", "mood_label", "true_seen", "style_tag", "mood_tag",
    "candidate_combo",
}


def now() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


def log(message: str) -> None:
    print(f"[{now()}] {message}", flush=True)


def save_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=json_default), encoding="utf-8")


def json_default(value: Any) -> Any:
    if isinstance(value, (np.integer,)): return int(value)
    if isinstance(value, (np.floating,)): return float(value)
    if isinstance(value, (np.bool_,)): return bool(value)
    if isinstance(value, Path): return str(value)
    raise TypeError(type(value).__name__)


def find_project_root(script: Path) -> Path:
    """定位项目根目录，避免误把 `candidate_pool and LRT` 当成项目根目录。"""
    # 标准结构：D:/benteng-song/candidate_pool and LRT/run_full_pipeline.py
    standard_root = script.parent.parent
    if (standard_root / "data").is_dir():
        return standard_root.resolve()

    # 非标准放置时，优先寻找同时具有主要数据子目录的祖先。
    candidates: list[tuple[int, Path]] = []
    seen: set[Path] = set()
    for parent in [script.parent, *script.parents]:
        parent = parent.resolve()
        if parent in seen:
            continue
        seen.add(parent)
        data = parent / "data"
        if not data.is_dir():
            continue
        score = 0
        if (data / "IVI_data_music").is_dir():
            score += 4
        if (data / "rank").is_dir():
            score += 2
        if (data / "recall_and_candidate_pool").is_dir():
            score += 4
        if (data / "recall_and_candicate_pool").is_dir():
            score += 4
        candidates.append((score, parent))

    if candidates:
        candidates.sort(key=lambda item: (item[0], -len(item[1].parts)), reverse=True)
        return candidates[0][1]

    raise FileNotFoundError(
        "未能定位项目根目录。请使用 --project-root 明确指定，例如："
        r" --project-root D:\benteng-song"
    )


def first_existing(paths: Iterable[Path], label: str) -> Path:
    checked = []
    for path in paths:
        checked.append(str(path))
        if path.is_file():
            return path.resolve()
    raise FileNotFoundError(f"未找到{label}。已检查：\n" + "\n".join(checked))


def extract_single_csv(zip_path: Path, destination: Path) -> Path:
    destination.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as archive:
        members = [m for m in archive.namelist() if m.lower().endswith(".csv") and not m.endswith("/")]
        if len(members) != 1:
            raise ValueError(f"{zip_path}应只包含一个CSV，实际发现{len(members)}个。")
        member = members[0]
        target = destination / Path(member).name
        with archive.open(member) as src, target.open("wb") as dst:
            shutil.copyfileobj(src, dst)
    return target


def resolve_inputs(args: argparse.Namespace, root: Path, output: Path) -> dict[str, Path]:
    data = root / "data"
    candidate_dirs = [
        data / "recall_and_candicate_pool" / "candidate_pool",
        data / "recall_and_candidate_pool" / "candidate_pool",
        data / "recall_and_candicate_pool" / "candidate_pool",
        data / "recall_and_candidate_pool",
        data / "recall_and_candicate_pool",
    ]
    def explicit_or_find(value: Optional[str], names: list[str], label: str) -> Path:
        if value:
            p = Path(value).expanduser()
            if not p.is_absolute(): p = (root / p)
            if not p.is_file(): raise FileNotFoundError(f"{label}不存在：{p}")
            return p.resolve()
        return first_existing([d / n for d in candidate_dirs for n in names], label)

    train = explicit_or_find(args.train_pool, ["candidate_pool_train.csv", "candidate_pool_train.zip"], "训练候选池")
    val = explicit_or_find(args.val_pool, ["candidate_pool_val.csv", "candidate_pool_val(2).csv"], "验证候选池")
    test = explicit_or_find(args.test_pool, ["candidate_pool_test.csv", "candidate_pool_test(2).csv"], "测试候选池")
    if train.suffix.lower() == ".zip":
        train = extract_single_csv(train, output / "_extracted_inputs")
    if args.history:
        history = Path(args.history).expanduser()
        if not history.is_absolute(): history = root / history
        if not history.is_file(): raise FileNotFoundError(f"完整播放历史不存在：{history}")
        history = history.resolve()
    else:
        history = first_existing([
            data / "IVI_data_music" / "all_users_music_history.csv",
            data / "all_users_music_history.csv",
        ], "完整播放历史")
    return {"train": train, "val": val, "test": test, "history": history}


def read_history(path: Path) -> pd.DataFrame:
    required = [
        "user_id", "history_id", "start_time", "item_id", "style_tag", "mood_tag",
        "played_seconds", "play_ratio",
    ]
    frame = pd.read_csv(path, encoding="utf-8-sig", low_memory=False)
    missing = sorted(set(required) - set(frame.columns))
    if missing: raise ValueError(f"完整播放历史缺少字段：{missing}")
    frame["start_time"] = pd.to_datetime(frame["start_time"], errors="coerce")
    for col in ["user_id", "history_id", "item_id", "played_seconds", "play_ratio"]:
        frame[col] = pd.to_numeric(frame[col], errors="coerce")
    if frame[["user_id", "history_id", "start_time", "item_id", "style_tag", "mood_tag"]].isna().any().any():
        raise ValueError("播放历史的身份、时间、歌曲或标签字段存在空值。")
    effective = frame[(frame["played_seconds"] >= 15) & (frame["play_ratio"] >= 0.10)].copy()
    effective["user_id"] = effective["user_id"].astype(int)
    effective["history_id"] = effective["history_id"].astype(int)
    effective["item_id"] = effective["item_id"].astype(int)
    effective = effective.sort_values(["user_id", "start_time", "history_id"], kind="stable").reset_index(drop=True)
    log(f"完整历史：原始{len(frame):,}条，有效{len(effective):,}条，用户{effective.user_id.nunique()}个。")
    return effective


def scan_candidate_pool(
    source: Path,
    target: Path,
    users: set[int],
    chunksize: int,
) -> int:
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists(): target.unlink()
    first = True
    count = 0
    for index, chunk in enumerate(pd.read_csv(source, encoding="utf-8-sig", low_memory=False, chunksize=chunksize)):
        part = chunk[chunk["user_id"].isin(users)]
        if not part.empty:
            part.to_csv(target, index=False, header=first, mode="a", encoding="utf-8-sig" if first else "utf-8")
            first = False
            count += len(part)
        if index % 5 == 0:
            log(f"扫描{source.name}：chunk={index}，已保留{count:,}行。")
    if first: raise ValueError(f"{source}中没有目标用户{sorted(users)}。")
    log(f"完成候选池提取：{target.name}，{count:,}行。")
    return count


def qnorm(frame: pd.DataFrame, column: str) -> np.ndarray:
    series = pd.to_numeric(frame[column], errors="coerce").fillna(0.0)
    minimum = series.groupby(frame["sample_id"]).transform("min")
    maximum = series.groupby(frame["sample_id"]).transform("max")
    return ((series - minimum) / (maximum - minimum + 1e-9)).fillna(0).to_numpy(dtype=np.float32)


def aggregate_v10(source: Path, split: str, target: Path) -> pd.DataFrame:
    usecols = list(dict.fromkeys(GROUP_COLS + ["item_id", "joint_label"] + AGG_MAX + AGG_MIN + AGG_MEAN))
    frame = pd.read_csv(source, usecols=usecols, encoding="utf-8-sig", low_memory=False)
    for col in list(dict.fromkeys(AGG_MAX + AGG_MIN + AGG_MEAN)):
        frame[col] = pd.to_numeric(frame[col], errors="coerce")
    named: dict[str, tuple[str, str]] = {
        "joint_label": ("joint_label", "max"),
        "combo_song_count": ("item_id", "size"),
        "combo_unique_item_count": ("item_id", "nunique"),
    }
    for col in AGG_MAX: named[col + "_max"] = (col, "max")
    for col in AGG_MIN: named[col + "_min"] = (col, "min")
    for col in AGG_MEAN: named[col + "_mean"] = (col, "mean")
    result = frame.groupby(GROUP_COLS, sort=False, dropna=False).agg(**named).reset_index()
    result["style_label"] = result["style_tag"].astype(str).eq(result["true_style_tag"].astype(str)).astype(np.int8)
    result["mood_label"] = result["mood_tag"].astype(str).eq(result["true_mood_tag"].astype(str)).astype(np.int8)
    result["target_time"] = pd.to_datetime(result["target_time"], errors="coerce")
    for col in [c for c in result.columns if c.endswith("_max") and any(x in c for x in ["score", "reciprocal", "frequency", "recency", "route_count"])]:
        result[col + "_q"] = qnorm(result, col)
    for col in [c for c in result.columns if c.endswith("_rank_min")]:
        result[col + "_rr"] = 1.0 / (pd.to_numeric(result[col], errors="coerce").fillna(999) + 1.0)
        result[col + "_rr_q"] = qnorm(result, col + "_rr")
    for col in result.select_dtypes("float64").columns:
        result[col] = result[col].astype(np.float32)
    result.to_pickle(target)
    log(f"V10组合聚合{split}：{result.shape} -> {target.name}")
    return result


def build_v10_query_history(aggregates: list[pd.DataFrame], target: Path) -> pd.DataFrame:
    pieces = []
    for frame in aggregates:
        q = frame[[
            "sample_id", "user_id", "target_position", "target_history_id", "target_time",
            "true_item_id", "true_style_tag", "true_mood_tag",
        ]].drop_duplicates("sample_id")
        pieces.append(q)
    query = pd.concat(pieces, ignore_index=True).sort_values(["user_id", "target_position"], kind="stable")
    history = query.rename(columns={
        "target_history_id": "history_id", "target_time": "start_time",
        "true_item_id": "item_id", "true_style_tag": "style_tag", "true_mood_tag": "mood_tag",
    }).copy()
    history["played_seconds"] = 120.0
    history["play_ratio"] = 1.0
    history[["history_id", "user_id", "item_id", "start_time", "played_seconds", "play_ratio", "style_tag", "mood_tag"]].to_csv(target, index=False, encoding="utf-8-sig")
    return history


def add_v10_history_features(aggregates: list[pd.DataFrame], history: pd.DataFrame, uid: int, target: Path) -> pd.DataFrame:
    data = pd.concat([x[x["user_id"].eq(uid)].copy() for x in aggregates], ignore_index=True)
    data = data.sort_values(["target_position", "sample_id", "style_tag", "mood_tag"], kind="stable").reset_index(drop=True)
    h = history[history["user_id"].eq(uid)].copy()
    h["start_time"] = pd.to_datetime(h["start_time"], errors="coerce")
    h = h.sort_values(["start_time", "history_id"], kind="stable").reset_index(drop=True)
    h["style_tag"] = h["style_tag"].astype(str); h["mood_tag"] = h["mood_tag"].astype(str)
    h["combo"] = h["style_tag"] + "__" + h["mood_tag"]
    items = h["item_id"].astype(int).tolist(); styles = h["style_tag"].tolist(); moods = h["mood_tag"].tolist(); combos = h["combo"].tolist(); times = h["start_time"].tolist(); n = len(h)
    first: dict[int, int] = {}
    for position, item in enumerate(items): first.setdefault(item, position)
    qmeta = data[["sample_id", "target_position", "true_item_id"]].drop_duplicates()
    seen = {str(r.sample_id): int(first.get(int(r.true_item_id), 10**9) < int(r.target_position)) for r in qmeta.itertuples(index=False)}
    data["true_seen"] = data["sample_id"].astype(str).map(seen).astype(np.int8)
    data["candidate_combo"] = data["style_tag"].astype(str) + "__" + data["mood_tag"].astype(str)

    long_s: Counter = Counter(); long_m: Counter = Counter(); long_c: Counter = Counter()
    hour_c: defaultdict[int, Counter] = defaultdict(Counter); weekday_c: defaultdict[int, Counter] = defaultdict(Counter); bucket_c: defaultdict[int, Counter] = defaultdict(Counter)
    item_succ: defaultdict[int, Counter] = defaultdict(Counter); combo_succ = {k: defaultdict(Counter) for k in [1,2,3,4,5]}
    item_last: dict[int, str] = {}; combo_last = {k: {} for k in [1,2,3,4,5]}
    recent = {w: deque(maxlen=w) for w in [3,5,10,20,50,100,200]}
    last_s: dict[str, int] = {}; last_m: dict[str, int] = {}; last_c: dict[str, int] = {}; inserted = 0
    cols: defaultdict[str, np.ndarray] = defaultdict(lambda: np.zeros(len(data), dtype=np.float32))
    groups = {str(sid): group.index.to_numpy() for sid, group in data.groupby("sample_id", sort=False)}
    meta = data[["sample_id", "target_position", "target_hour", "target_weekday"]].drop_duplicates().sort_values("target_position")

    def update(i: int) -> None:
        s, m, c, item = styles[i], moods[i], combos[i], items[i]
        long_s[s] += 1; long_m[m] += 1; long_c[c] += 1
        ts = pd.Timestamp(times[i]); hour_c[ts.hour][c] += 1; weekday_c[ts.weekday()][c] += 1; bucket_c[ts.hour // 4][c] += 1
        for q in recent.values(): q.append(c)
        if i >= 1: item_succ[items[i-1]][c] += 1; item_last[items[i-1]] = c
        for k in [1,2,3,4,5]:
            if i >= k:
                ctx = tuple(combos[i-k:i]); combo_succ[k][ctx][c] += 1; combo_last[k][ctx] = c
        last_s[s] = i; last_m[m] = i; last_c[c] = i

    def probs(counter: Counter, candidates: list[str]) -> tuple[np.ndarray, int, float]:
        total = sum(counter.values())
        return np.array([counter.get(x, 0) / total if total else 0.0 for x in candidates], np.float32), total, (max(counter.values()) / total if total else 0.0)

    for row in meta.itertuples(index=False):
        position = int(row.target_position)
        while inserted < position and inserted < n:
            update(inserted); inserted += 1
        idx = groups[str(row.sample_id)]
        cand_c = data.loc[idx, "candidate_combo"].tolist(); cand_s = data.loc[idx, "style_tag"].astype(str).tolist(); cand_m = data.loc[idx, "mood_tag"].astype(str).tolist(); denom = max(1, position)
        cols["hist_style_long"][idx] = [long_s[x] / denom for x in cand_s]
        cols["hist_mood_long"][idx] = [long_m[x] / denom for x in cand_m]
        cols["hist_combo_long"][idx] = [long_c[x] / denom for x in cand_c]
        for window, q in recent.items():
            cc = Counter(q); cs = Counter(x.split("__",1)[0] for x in q); cm = Counter(x.split("__",1)[1] for x in q); size = max(1, len(q))
            cols[f"hist_style_recent{window}"][idx] = [cs[x] / size for x in cand_s]
            cols[f"hist_mood_recent{window}"][idx] = [cm[x] / size for x in cand_m]
            cols[f"hist_combo_recent{window}"][idx] = [cc[x] / size for x in cand_c]
        for name, counter in [("hour", hour_c[int(row.target_hour)]), ("weekday", weekday_c[int(row.target_weekday)]), ("bucket4h", bucket_c[int(row.target_hour)//4])]:
            pr, support, confidence = probs(counter, cand_c); cols[f"hist_combo_{name}"][idx] = pr; cols[f"hist_combo_{name}_support"][idx] = support; cols[f"hist_combo_{name}_conf"][idx] = confidence
        prev_item = items[position-1] if 0 < position <= len(items) else -1
        pr, support, confidence = probs(item_succ[prev_item], cand_c); cols["online_item_trans"][idx] = pr; cols["online_item_last"][idx] = [x == item_last.get(prev_item, "__MISS__") for x in cand_c]; cols["online_item_support"][idx] = support; cols["online_item_conf"][idx] = confidence
        for k in [1,2,3,4,5]:
            ctx = tuple(combos[position-k:position]) if position >= k else tuple([""]*k)
            pr, support, confidence = probs(combo_succ[k][ctx], cand_c); cols[f"online_combo{k}_trans"][idx] = pr; cols[f"online_combo{k}_last"][idx] = [x == combo_last[k].get(ctx, "__MISS__") for x in cand_c]; cols[f"online_combo{k}_support"][idx] = support; cols[f"online_combo{k}_conf"][idx] = confidence
        previous_s = styles[position-1] if 0 < position <= len(styles) else ""; previous_m = moods[position-1] if 0 < position <= len(moods) else ""; previous_c = combos[position-1] if 0 < position <= len(combos) else ""
        cols["last_style_match"][idx] = [x == previous_s for x in cand_s]; cols["last_mood_match"][idx] = [x == previous_m for x in cand_m]; cols["last_combo_match"][idx] = [x == previous_c for x in cand_c]
        cols["style_recency"][idx] = [1/(1+position-1-last_s.get(x,-100000)) for x in cand_s]
        cols["mood_recency"][idx] = [1/(1+position-1-last_m.get(x,-100000)) for x in cand_m]
        cols["combo_recency"][idx] = [1/(1+position-1-last_c.get(x,-100000)) for x in cand_c]

    for col, values in cols.items(): data[col] = values
    for col in list(cols):
        if not col.endswith(("_support", "_conf")): data[col + "_q"] = qnorm(data, col)
    style_values = sorted(set(styles) | set(data["style_tag"].astype(str))); mood_values = sorted(set(moods) | set(data["mood_tag"].astype(str))); combo_values = sorted(set(combos) | set(data["candidate_combo"]))
    data["style_code"] = data["style_tag"].astype(str).map({x:i for i,x in enumerate(style_values)}).fillna(-1).astype(np.int16)
    data["mood_code"] = data["mood_tag"].astype(str).map({x:i for i,x in enumerate(mood_values)}).fillna(-1).astype(np.int16)
    data["combo_code"] = data["candidate_combo"].map({x:i for i,x in enumerate(combo_values)}).fillna(-1).astype(np.int16)
    data["position_frac"] = (data["target_position"] / max(1, n-1)).astype(np.float32)
    for col in data.select_dtypes("float64").columns: data[col] = data[col].astype(np.float32)
    data.to_pickle(target)
    summary = data[["sample_id", "split", "true_seen"]].drop_duplicates().groupby("split").agg(queries=("sample_id","size"), official=("true_seen","sum"))
    log(f"V10历史特征用户{uid}：{data.shape}，{summary.to_dict('index')}")
    return data


def v10_feature_columns(frame: pd.DataFrame) -> list[str]:
    return [c for c in frame.columns if c not in V10_EXCLUDE and pd.api.types.is_numeric_dtype(frame[c])]


def group_sorted(frame: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
    sorted_frame = frame.sort_values(["sample_id", "style_code", "mood_code"], kind="stable").reset_index(drop=True)
    return sorted_frame, sorted_frame.groupby("sample_id", sort=False).size().to_numpy()


def array_qnorm(frame: pd.DataFrame, values: np.ndarray) -> np.ndarray:
    series = pd.Series(np.asarray(values, dtype=float), index=frame.index)
    minimum = series.groupby(frame["sample_id"]).transform("min"); maximum = series.groupby(frame["sample_id"]).transform("max")
    return ((series-minimum)/(maximum-minimum+1e-9)).fillna(0).to_numpy(dtype=np.float32)


def classifier_weights(frame: pd.DataFrame, label: str) -> np.ndarray:
    sizes = frame.groupby("sample_id")[label].transform("size").astype(float)
    positives = frame.groupby("sample_id")[label].transform("sum").clip(lower=1)
    return np.asarray(np.where(frame[label].to_numpy() == 1, (sizes-positives).clip(lower=1)/positives, 1.0) / sizes, dtype=float)


def raw_v10_components(frame: pd.DataFrame) -> dict[str, np.ndarray]:
    mapping = {
        "sum": "score_norm_sum_max_q", "prof": "profile_score_norm_max_q",
        "hot": "hot_time_score_norm_max_q", "gru": "gru_score_norm_max_q",
        "emb": "embedding_score_norm_max_q", "hs5": "hist_style_recent5_q",
        "hs20": "hist_style_recent20_q", "hs50": "hist_style_recent50_q",
        "hsl": "hist_style_long_q", "hm5": "hist_mood_recent5_q",
        "hm20": "hist_mood_recent20_q", "hm50": "hist_mood_recent50_q",
        "hml": "hist_mood_long_q", "hc3": "hist_combo_recent3_q",
        "hc5": "hist_combo_recent5_q", "hc10": "hist_combo_recent10_q",
        "hc20": "hist_combo_recent20_q", "hc50": "hist_combo_recent50_q",
        "hc100": "hist_combo_recent100_q", "hcl": "hist_combo_long_q",
        "hour": "hist_combo_hour_q", "weekday": "hist_combo_weekday_q",
        "bucket": "hist_combo_bucket4h_q", "it": "online_item_trans_q",
        "ilast": "online_item_last_q",
    }
    for k in range(1,6): mapping[f"c{k}t"] = f"online_combo{k}_trans_q"; mapping[f"c{k}last"] = f"online_combo{k}_last_q"
    return {name: (pd.to_numeric(frame[col], errors="coerce").fillna(0).to_numpy(dtype=np.float32) if col in frame else np.zeros(len(frame),np.float32)) for name,col in mapping.items()}


def train_v10_components(train: pd.DataFrame, predict: pd.DataFrame, features: list[str], uid: int, needed: set[str], validation_mode: bool, n_jobs: int) -> tuple[dict[str,np.ndarray], dict[str,Any]]:
    scores: dict[str,np.ndarray] = {}; models: dict[str,Any] = {}
    sorted_train, groups = group_sorted(train)
    rank_cfg = {"rank7":(7,30,.03,260), "rank15":(15,20,.025,320), "rank31":(31,30,.02,360), "rank15reg":(15,50,.035,240)}
    for name in sorted(needed & set(rank_cfg)):
        leaves,minchild,lr,trees = rank_cfg[name]
        model = LGBMRanker(objective="lambdarank", metric="ndcg", ndcg_at=[1], n_estimators=trees, learning_rate=lr, num_leaves=leaves, max_depth=-1, min_child_samples=minchild, reg_lambda=12, reg_alpha=1.5, subsample=.85, colsample_bytree=.75, random_state=uid*100+leaves, verbosity=-1, n_jobs=n_jobs)
        model.fit(sorted_train[features], sorted_train["joint_label"], group=groups)
        scores[name] = array_qnorm(predict, model.predict(predict[features])); models[name] = model
    model_map = {"lj":("joint_label","l"),"ls":("style_label","l"),"lm":("mood_label","l"),"ej":("joint_label","e"),"es":("style_label","e"),"em":("mood_label","e")}
    # 只有当前已验证权重需要LGBM分类器；保留与原实验一致的随机种子。
    for name in sorted(needed & set(model_map)):
        label, family = model_map[name]
        if family == "e":
            from sklearn.ensemble import ExtraTreesClassifier
            random_state = uid*1000 + (6 if validation_mode and name == "es" else len(models))
            model = ExtraTreesClassifier(n_estimators=300,max_depth=18,min_samples_leaf=3,max_features=.5,class_weight="balanced",random_state=random_state,n_jobs=n_jobs)
            model.fit(train[features], train[label]); probability = model.predict_proba(predict[features])[:,1]
        else:
            if validation_mode:
                seed_by_name = {"lj":uid*10+4,"ls":uid*10+6,"lm":uid*10+8}
                random_state = seed_by_name[name]
            else:
                random_state = uid*10 + len(models)
            model = LGBMClassifier(objective="binary",n_estimators=300,learning_rate=.025,num_leaves=15,max_depth=6,min_child_samples=25,reg_lambda=12,reg_alpha=1.5,subsample=.85,colsample_bytree=.75,random_state=random_state,verbosity=-1,n_jobs=n_jobs)
            model.fit(train[features], train[label], sample_weight=classifier_weights(train,label)); probability = model.predict_proba(predict[features])[:,1]
        scores[name] = array_qnorm(predict, probability); models[name] = model
    return scores, models


def v10_winners(frame: pd.DataFrame, score: np.ndarray) -> pd.DataFrame:
    series = pd.Series(score, index=frame.index)
    indices = series.groupby(frame["sample_id"]).idxmax()
    result = frame.loc[indices, ["sample_id","user_id","target_position","style_tag","mood_tag","joint_label","style_label","mood_label"]].copy()
    result["v10_score"] = series.loc[indices].to_numpy()
    return result


def train_v10(
    features_by_user: dict[int, pd.DataFrame],
    work: Path,
    n_jobs: int,
) -> tuple[pd.DataFrame, dict[int, pd.DataFrame]]:
    test_parts: list[pd.DataFrame] = []
    validation_parts: dict[int, pd.DataFrame] = {}
    model_dir = work / "models_personalized_ltr"
    model_dir.mkdir(parents=True, exist_ok=True)

    for uid in PERSONALIZED_USERS:
        data = features_by_user[uid]
        config = PERSONALIZED_BLEND_CONFIGS[uid]
        weights = config["weights"]
        needed = set(weights)
        feature_columns = v10_feature_columns(data[data.split.eq("train")])

        train_only = data[data.split.eq("train") & data.true_seen.eq(1)].copy()
        validation = data[data.split.eq("val") & data.true_seen.eq(1)].copy()
        validation_model_scores, _ = train_v10_components(
            train_only, validation, feature_columns, uid, needed, True, n_jobs
        )
        validation_components = raw_v10_components(validation)
        validation_components.update(validation_model_scores)
        validation_score = np.zeros(len(validation), np.float32)
        for name, weight in weights.items():
            validation_score += float(weight) * validation_components[name]
        validation_prediction = v10_winners(validation, validation_score)
        validation_prediction["blend_name"] = config["blend_name"]
        validation_parts[uid] = validation_prediction

        train_plus_validation = data[
            data.split.isin(["train", "val"]) & data.true_seen.eq(1)
        ].copy()
        test = data[data.split.eq("test") & data.true_seen.eq(1)].copy()
        test_model_scores, models = train_v10_components(
            train_plus_validation, test, feature_columns, uid, needed, False, n_jobs
        )
        test_components = raw_v10_components(test)
        test_components.update(test_model_scores)
        test_score = np.zeros(len(test), np.float32)
        for name, weight in weights.items():
            test_score += float(weight) * test_components[name]
        test_prediction = v10_winners(test, test_score)
        test_prediction["blend_name"] = config["blend_name"]
        test_parts.append(test_prediction)

        joblib.dump(
            {
                "models": models,
                "features": feature_columns,
                "weights": weights,
                "blend_name": config["blend_name"],
            },
            model_dir / f"user_{uid}_personalized_ltr.joblib",
        )
        save_json(work / f"user_{uid}_blend_config.json", config)
        log(
            f"个性化排序用户{uid}：验证{int(validation_prediction.joint_label.sum())}/"
            f"{len(validation_prediction)}，测试诊断{int(test_prediction.joint_label.sum())}/"
            f"{len(test_prediction)}。"
        )

    test_predictions = pd.concat(test_parts, ignore_index=True)
    test_predictions.to_csv(
        work / "target_user_personalized_ltr_predictions.csv",
        index=False,
        encoding="utf-8-sig",
    )
    for uid, frame in validation_parts.items():
        frame.to_csv(
            work / f"validation_personalized_ltr_user_{uid}.csv",
            index=False,
            encoding="utf-8-sig",
        )
    return test_predictions, validation_parts

def load_selected_candidates(path: Path) -> pd.DataFrame:
    frame=pd.read_csv(path,encoding="utf-8-sig",low_memory=False)
    frame["sample_id"]=frame["sample_id"].astype(str)
    return frame


def query_metadata(candidate: pd.DataFrame) -> pd.DataFrame:
    columns=["sample_id","user_id","split","target_position","target_history_id","target_time","target_hour","target_weekday","true_item_id","true_style_tag","true_mood_tag"]
    return candidate[[c for c in columns if c in candidate]].drop_duplicates("sample_id").copy()


def official_mask(meta: pd.DataFrame, history: pd.DataFrame, uid: int) -> pd.Series:
    h=history[history.user_id.eq(uid)].sort_values(["start_time","history_id"],kind="stable").reset_index(drop=True)
    first:dict[int,int]={}
    for i,item in enumerate(h.item_id.astype(int)): first.setdefault(int(item),i)
    return pd.Series([first.get(int(item),10**12)<int(pos) for item,pos in zip(meta.true_item_id,meta.target_position)],index=meta.index)


def representative_from_combo(group: pd.DataFrame, combo: str) -> pd.Series:
    local=group[(group.style_tag.astype(str)+"__"+group.mood_tag.astype(str)).eq(str(combo))].copy()
    if local.empty: local=group.copy()
    for col,fill in [("score_norm_sum",-1e9),("route_count",0),("best_route_rank",999)]: local[col]=pd.to_numeric(local[col],errors="coerce").fillna(fill)
    return local.sort_values(["score_norm_sum","route_count","best_route_rank"],ascending=[False,False,True],kind="stable").iloc[0]


def sequence_combo_predictions(
    candidate: pd.DataFrame,
    history: pd.DataFrame,
    uid: int,
    method: str,
    official_only: bool = False,
) -> pd.DataFrame:
    if method not in SEQUENCE_METHODS:
        raise ValueError(f"不支持的方法：{method}")

    part = candidate[candidate.user_id.eq(uid)].copy()
    part["combo"] = part.style_tag.astype(str) + "__" + part.mood_tag.astype(str)
    meta = query_metadata(part).sort_values("target_position", kind="stable")
    meta["official_evaluation_sample"] = official_mask(meta, history, uid).astype(np.int8)
    if official_only:
        meta = meta[meta.official_evaluation_sample.eq(1)].copy()

    groups = {str(sample): group for sample, group in part.groupby("sample_id", sort=False)}
    user_history = history[history.user_id.eq(uid)].sort_values(
        ["start_time", "history_id"], kind="stable"
    ).reset_index(drop=True)
    items = user_history.item_id.astype(int).tolist()
    combos = (
        user_history.style_tag.astype(str) + "__" + user_history.mood_tag.astype(str)
    ).tolist()

    transition_counts: defaultdict[int, Counter] = defaultdict(Counter)
    recent_by_item: dict[int, str] = {}
    recent_by_context4: dict[tuple[str, ...], str] = {}
    inserted = 0
    rows: list[dict[str, Any]] = []

    for row in meta.itertuples(index=False):
        position = int(row.target_position)
        while inserted < position and inserted < len(items):
            index = inserted
            if index >= 1:
                transition_counts[items[index - 1]][combos[index]] += 1
                recent_by_item[items[index - 1]] = combos[index]
            if index >= 4:
                recent_by_context4[tuple(combos[index - 4:index])] = combos[index]
            inserted += 1

        group = groups[str(row.sample_id)]
        allowed_combos = set(group["combo"].astype(str))
        base = representative_from_combo(group, "__NO_MATCH__")
        prediction_combo = str(base.style_tag) + "__" + str(base.mood_tag)
        method_available = 1 if method == "candidate_score" else 0

        if method == "item_transition":
            previous_item = items[position - 1] if 0 < position <= len(items) else -1
            options = [
                (count, combo)
                for combo, count in transition_counts[previous_item].items()
                if combo in allowed_combos
            ]
            if options:
                prediction_combo = max(options)[1]
                method_available = 1
        elif method == "item_recent":
            previous_item = items[position - 1] if 0 < position <= len(items) else -1
            value = recent_by_item.get(previous_item)
            if value in allowed_combos:
                prediction_combo = str(value)
                method_available = 1
        elif method == "context4_recent":
            context = tuple(combos[position - 4:position]) if position >= 4 else ()
            value = recent_by_context4.get(context)
            if value in allowed_combos:
                prediction_combo = str(value)
                method_available = 1

        chosen = representative_from_combo(group, prediction_combo)
        rows.append(
            {
                "sample_id": str(row.sample_id),
                "user_id": uid,
                "target_position": position,
                "true_item_id": int(row.true_item_id),
                "true_style_tag": str(row.true_style_tag),
                "true_mood_tag": str(row.true_mood_tag),
                "pred_item_id": int(chosen.item_id),
                "pred_song_artist": chosen.get("song_artist", np.nan),
                "pred_style_tag": str(chosen.style_tag),
                "pred_mood_tag": str(chosen.mood_tag),
                "method": method,
                "method_available": int(method_available),
                "official_evaluation_sample": int(row.official_evaluation_sample),
            }
        )
    return pd.DataFrame(rows)

def item_ngram_predictions(candidate: pd.DataFrame, history: pd.DataFrame, uid: int) -> pd.DataFrame:
    part=candidate[candidate.user_id.eq(uid)].copy();meta=query_metadata(part).sort_values("target_position",kind="stable");meta["official_evaluation_sample"]=official_mask(meta,history,uid).astype(np.int8);meta=meta[meta.official_evaluation_sample.eq(1)].copy()
    groups={str(s):g for s,g in part.groupby("sample_id",sort=False)}
    h=history[history.user_id.eq(uid)].sort_values(["start_time","history_id"],kind="stable").reset_index(drop=True);items=h.item_id.astype(int).tolist()
    maps={k:defaultdict(Counter) for k in range(1,K_MAX+1)};inserted=0;rows=[]
    for row in meta.itertuples(index=False):
        position=int(row.target_position)
        while inserted<position:
            i=inserted
            for k in range(1,K_MAX+1):
                if i>=k: maps[k][tuple(items[i-k:i])][items[i]]+=1
            inserted+=1
        group=groups[str(row.sample_id)];allowed=set(group.item_id.astype(int));item=None;used_k=support=0;confidence=0.0
        for k in range(K_MAX,0,-1):
            if position<k:continue
            counts=maps[k].get(tuple(items[position-k:position]));
            if not counts:continue
            options=[(n,x) for x,n in counts.items() if x in allowed]
            if options:
                count,item=max(options);used_k=k;support=int(sum(counts.values()));confidence=float(count/support);break
        if item is None:
            rows.append({"sample_id":str(row.sample_id),"user_id":uid,"target_position":position,"ngram_available":0,"ngram_item":np.nan,"ngram_k":0,"ngram_support":0,"ngram_confidence":0.0,"ngram_style":"","ngram_mood":""})
        else:
            chosen=group[group.item_id.astype(int).eq(int(item))].copy()
            for col,fill in [("score_norm_sum",-1e9),("route_count",0),("best_route_rank",999)]:chosen[col]=pd.to_numeric(chosen[col],errors="coerce").fillna(fill)
            chosen=chosen.sort_values(["score_norm_sum","route_count","best_route_rank"],ascending=[False,False,True],kind="stable").iloc[0]
            rows.append({"sample_id":str(row.sample_id),"user_id":uid,"target_position":position,"ngram_available":1,"ngram_item":int(item),"ngram_k":used_k,"ngram_support":support,"ngram_confidence":confidence,"ngram_style":str(chosen.style_tag),"ngram_mood":str(chosen.mood_tag)})
    return pd.DataFrame(rows)


def add_hits(frame: pd.DataFrame) -> pd.DataFrame:
    result=frame.copy();result["pred_style_mood_combo"]=result.pred_style_tag.astype(str)+"__"+result.pred_mood_tag.astype(str);result["style_hit_at_1"]=result.pred_style_tag.astype(str).eq(result.true_style_tag.astype(str)).astype(np.int8);result["mood_hit_at_1"]=result.pred_mood_tag.astype(str).eq(result.true_mood_tag.astype(str)).astype(np.int8);result["joint_hit_at_1"]=(result.style_hit_at_1.eq(1)&result.mood_hit_at_1.eq(1)).astype(np.int8);return result


def v10_to_prediction(
    v10: pd.DataFrame,
    candidate: pd.DataFrame,
    uid: int,
    history: pd.DataFrame,
) -> pd.DataFrame:
    prediction = v10[v10.user_id.eq(uid)].copy()
    meta = query_metadata(candidate[candidate.user_id.eq(uid)])
    meta["official_evaluation_sample"] = official_mask(meta, history, uid).astype(np.int8)
    prediction = prediction.merge(
        meta[[
            "sample_id", "true_item_id", "true_style_tag", "true_mood_tag",
            "official_evaluation_sample",
        ]],
        on="sample_id",
        how="left",
        suffixes=("", "_meta"),
        validate="one_to_one",
    )
    groups = {
        str(sample): group
        for sample, group in candidate[candidate.user_id.eq(uid)].groupby(
            "sample_id", sort=False
        )
    }
    items: list[int] = []
    artists: list[Any] = []
    for row in prediction.itertuples(index=False):
        chosen = representative_from_combo(
            groups[str(row.sample_id)], str(row.style_tag) + "__" + str(row.mood_tag)
        )
        items.append(int(chosen.item_id))
        artists.append(chosen.get("song_artist", np.nan))

    true_item = (
        prediction.true_item_id_meta
        if "true_item_id_meta" in prediction
        else prediction.true_item_id
    )
    true_style = (
        prediction.true_style_tag_meta
        if "true_style_tag_meta" in prediction
        else prediction.true_style_tag
    )
    true_mood = (
        prediction.true_mood_tag_meta
        if "true_mood_tag_meta" in prediction
        else prediction.true_mood_tag
    )
    result = pd.DataFrame(
        {
            "sample_id": prediction.sample_id.astype(str),
            "user_id": uid,
            "target_position": prediction.target_position,
            "true_item_id": true_item,
            "true_style_tag": true_style,
            "true_mood_tag": true_mood,
            "pred_item_id": items,
            "pred_song_artist": artists,
            "pred_style_tag": prediction.style_tag.astype(str),
            "pred_mood_tag": prediction.mood_tag.astype(str),
            "official_evaluation_sample": prediction.official_evaluation_sample.astype(int),
            "method": "personalized_ltr",
            "method_available": 1,
        }
    )
    return add_hits(result)


def apply_ngram_overlay(
    base: pd.DataFrame,
    candidate: pd.DataFrame,
    history: pd.DataFrame,
    uid: int,
    method_name: str,
    min_support: int = 12,
    min_confidence: float = 0.25,
) -> pd.DataFrame:
    result = base.copy()
    ngram = item_ngram_predictions(candidate, history, uid)
    result = result.merge(
        ngram,
        on=["sample_id", "user_id", "target_position"],
        how="left",
        validate="one_to_one",
    )
    use = (
        result.ngram_available.fillna(0).eq(1)
        & result.ngram_k.fillna(0).ge(1)
        & result.ngram_support.fillna(0).ge(min_support)
        & result.ngram_confidence.fillna(0).ge(min_confidence)
    )
    result.loc[use, "pred_style_tag"] = result.loc[use, "ngram_style"]
    result.loc[use, "pred_mood_tag"] = result.loc[use, "ngram_mood"]
    result.loc[use, "pred_item_id"] = result.loc[use, "ngram_item"]
    result["method"] = method_name
    result["method_available"] = use.astype(np.int8)
    drop_columns = [
        "ngram_available", "ngram_item", "ngram_k", "ngram_support",
        "ngram_confidence", "ngram_style", "ngram_mood",
        "pred_style_mood_combo", "style_hit_at_1", "mood_hit_at_1",
        "joint_hit_at_1",
    ]
    result = result.drop(columns=[c for c in drop_columns if c in result.columns])
    return add_hits(result)


def build_sequence_and_ngram_candidates(
    validation_candidate: pd.DataFrame,
    test_candidate: pd.DataFrame,
    history: pd.DataFrame,
) -> tuple[dict[int, dict[str, pd.DataFrame]], dict[int, dict[str, pd.DataFrame]]]:
    validation_methods: dict[int, dict[str, pd.DataFrame]] = defaultdict(dict)
    test_methods: dict[int, dict[str, pd.DataFrame]] = defaultdict(dict)

    for uid in TARGET_USERS:
        for method in SEQUENCE_METHODS:
            validation_methods[uid][method] = add_hits(
                sequence_combo_predictions(validation_candidate, history, uid, method)
            )
            test_methods[uid][method] = add_hits(
                sequence_combo_predictions(test_candidate, history, uid, method)
            )

        validation_methods[uid]["item_ngram"] = apply_ngram_overlay(
            validation_methods[uid]["candidate_score"],
            validation_candidate,
            history,
            uid,
            "item_ngram",
        )
        test_methods[uid]["item_ngram"] = apply_ngram_overlay(
            test_methods[uid]["candidate_score"],
            test_candidate,
            history,
            uid,
            "item_ngram",
        )

    return validation_methods, test_methods

def prepare_online_frame(combo: pd.DataFrame, base: pd.DataFrame) -> pd.DataFrame:
    data = combo.copy()
    data.sample_id = data.sample_id.astype(str)
    base_prediction = add_hits(base.copy())
    base_prediction.sample_id = base_prediction.sample_id.astype(str)
    base_prediction = base_prediction.rename(
        columns={
            "pred_style_tag": "base_style",
            "pred_mood_tag": "base_mood",
            "joint_hit_at_1": "base_joint",
            "style_hit_at_1": "base_style_hit",
            "mood_hit_at_1": "base_mood_hit",
        }
    )
    data = data[data.sample_id.isin(set(base_prediction.sample_id))].merge(
        base_prediction[[
            "sample_id", "base_style", "base_mood", "base_joint",
            "base_style_hit", "base_mood_hit",
        ]],
        on="sample_id",
        how="left",
        validate="many_to_one",
    )
    data["base_choice"] = (
        data.style_tag.astype(str).eq(data.base_style.astype(str))
        & data.mood_tag.astype(str).eq(data.base_mood.astype(str))
    ).astype(np.int8)
    return data

def online_query_table(frame: pd.DataFrame) -> pd.DataFrame:
    return frame[["sample_id","target_position"]].drop_duplicates().sort_values("target_position").reset_index(drop=True)


def run_online_u12(frame: pd.DataFrame, queries: pd.DataFrame, observed: list[str], all_rows: pd.DataFrame, features: list[str], n_jobs: int) -> pd.DataFrame:
    rows=[]
    for start in range(0,len(queries),10):
        train_ids=observed[-100:];batch_ids=queries.iloc[start:start+10].sample_id.tolist();train=all_rows[all_rows.sample_id.isin(set(train_ids))].sort_values(["sample_id","style_tag_code4","mood_tag_code4"],kind="stable").reset_index(drop=True);batch=frame[frame.sample_id.isin(set(batch_ids))];groups=train.groupby("sample_id",sort=False).size().to_numpy()
        model=LGBMRanker(objective="lambdarank",metric="ndcg",ndcg_at=[1],n_estimators=100,learning_rate=.035,num_leaves=7,min_child_samples=50,reg_lambda=20,reg_alpha=3,subsample=.85,colsample_bytree=.7,random_state=12+start,verbosity=-1,n_jobs=n_jobs);model.fit(train[features],train.joint_label,group=groups);model_score=array_qnorm(batch,model.predict(batch[features]));final_score=.85*model_score+.15*batch.base_choice.to_numpy();temp=batch[["sample_id","target_position","style_tag","mood_tag","joint_label","style_label","mood_label","base_joint","base_style_hit","base_mood_hit","base_choice"]].copy();temp["model_score"]=model_score;temp["final_score"]=final_score
        for sample_id,group in temp.groupby("sample_id",sort=False):
            ranked=group.sort_values("final_score",ascending=False,kind="stable");winner=ranked.iloc[0];current=group[group.base_choice.eq(1)];current=current.iloc[0] if not current.empty else winner;second=float(ranked.iloc[1].final_score) if len(ranked)>1 else 0.0
            rows.append({"sample_id":sample_id,"target_position":int(winner.target_position),"online_style":str(winner.style_tag),"online_mood":str(winner.mood_tag),"online_joint":int(winner.joint_label),"online_style_hit":int(winner.style_label),"online_mood_hit":int(winner.mood_label),"base_joint":int(winner.base_joint),"base_style_hit":int(winner.base_style_hit),"base_mood_hit":int(winner.base_mood_hit),"same_choice":int(winner.base_choice),"top_model_score":float(winner.model_score),"top_final_score":float(winner.final_score),"second_final_score":second,"margin":float(winner.final_score-second),"current_model_score":float(current.model_score),"delta_current_model":float(winner.model_score-current.model_score),"delta_current_final":float(winner.final_score-current.final_score)})
        observed.extend(batch_ids)
    return pd.DataFrame(rows)


def online_rows_to_prediction(
    base: pd.DataFrame,
    online_rows: pd.DataFrame,
    candidate: pd.DataFrame,
    method_name: str,
) -> pd.DataFrame:
    result = base.copy()
    result.sample_id = result.sample_id.astype(str)
    online = online_rows.copy()
    online.sample_id = online.sample_id.astype(str)
    result = result.merge(
        online[[
            "sample_id", "online_style", "online_mood", "gate_use_online",
        ]],
        on="sample_id",
        how="left",
        validate="one_to_one",
    )
    use = result.gate_use_online.fillna(0).eq(1)
    result.loc[use, "pred_style_tag"] = result.loc[use, "online_style"]
    result.loc[use, "pred_mood_tag"] = result.loc[use, "online_mood"]

    groups = {
        str(sample): group
        for sample, group in candidate[candidate.user_id.eq(12)].groupby(
            "sample_id", sort=False
        )
    }
    for index in result.index[use]:
        sample_id = str(result.at[index, "sample_id"])
        combo = str(result.at[index, "pred_style_tag"]) + "__" + str(
            result.at[index, "pred_mood_tag"]
        )
        chosen = representative_from_combo(groups[sample_id], combo)
        result.at[index, "pred_item_id"] = int(chosen.item_id)
        result.at[index, "pred_song_artist"] = chosen.get("song_artist", np.nan)

    result["method"] = method_name
    result["method_available"] = use.astype(np.int8)
    result = result.drop(
        columns=[
            c
            for c in [
                "online_style", "online_mood", "gate_use_online",
                "pred_style_mood_combo", "style_hit_at_1", "mood_hit_at_1",
                "joint_hit_at_1",
            ]
            if c in result.columns
        ]
    )
    return add_hits(result)


def generate_u12_online(
    features_u12: pd.DataFrame,
    validation_base: pd.DataFrame,
    test_base: pd.DataFrame,
    validation_candidate: pd.DataFrame,
    test_candidate: pd.DataFrame,
    work: Path,
    n_jobs: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    validation_combo = features_u12[
        features_u12.split.eq("val") & features_u12.true_seen.eq(1)
    ].copy()
    test_combo = features_u12[
        features_u12.split.eq("test") & features_u12.true_seen.eq(1)
    ].copy()
    validation = prepare_online_frame(validation_combo, validation_base)
    test = prepare_online_frame(test_combo, test_base)

    for column in ["style_tag", "mood_tag"]:
        values = sorted(
            set(validation[column].astype(str)) | set(test[column].astype(str))
        )
        mapping = {value: index for index, value in enumerate(values)}
        validation[column + "_code4"] = validation[column].astype(str).map(mapping).astype(np.int16)
        test[column + "_code4"] = test[column].astype(str).map(mapping).astype(np.int16)

    excluded = {
        "sample_id", "user_id", "target_time", "true_item_id",
        "true_style_tag", "true_mood_tag", "joint_label", "exact_item_label",
        "style_label", "mood_label", "style_tag", "mood_tag", "base_style",
        "base_mood", "base_joint", "base_style_hit", "base_mood_hit",
        "target_position",
    }
    feature_columns = [
        column
        for column in validation.columns
        if column not in excluded
        and pd.api.types.is_numeric_dtype(validation[column])
        and validation[column].nunique(dropna=False) > 1
    ]
    for frame in [validation, test]:
        frame[feature_columns] = frame[feature_columns].replace(
            [np.inf, -np.inf], np.nan
        ).fillna(0)

    validation.to_pickle(work / "combo_online_val_u12.pkl")
    test.to_pickle(work / "combo_online_test_u12.pkl")

    validation_queries = online_query_table(validation)
    cut = max(1, int(len(validation_queries) * 0.4))
    validation_oof = run_online_u12(
        validation,
        validation_queries.iloc[cut:].reset_index(drop=True),
        validation_queries.iloc[:cut].sample_id.tolist(),
        validation,
        feature_columns,
        n_jobs,
    )
    test_queries = online_query_table(test)
    test_online = run_online_u12(
        test,
        test_queries,
        validation_queries.sample_id.tolist(),
        pd.concat([validation, test], ignore_index=True),
        feature_columns,
        n_jobs,
    )

    board: list[dict[str, Any]] = []
    for field in ["margin", "delta_current_model", "delta_current_final", "top_model_score"]:
        thresholds = np.unique(
            np.quantile(
                validation_oof[field],
                [0, .05, .1, .2, .3, .4, .5, .6, .7, .8, .9, .95, 1],
            )
        )
        for threshold in thresholds:
            for direction in ["ge", "le"]:
                use = (
                    validation_oof[field].ge(threshold)
                    if direction == "ge"
                    else validation_oof[field].le(threshold)
                )
                joint = np.where(
                    use, validation_oof.online_joint, validation_oof.base_joint
                )
                board.append(
                    {
                        "field": field,
                        "threshold": float(threshold),
                        "direction": direction,
                        "use_ratio": float(use.mean()),
                        "hits": int(joint.sum()),
                        "joint": float(joint.mean()),
                    }
                )

    board_frame = pd.DataFrame(board).sort_values(
        ["joint", "use_ratio"],
        ascending=[False, False],
        kind="stable",
    ).reset_index(drop=True)
    choice = board_frame.iloc[0]

    for frame in [validation_oof, test_online]:
        use = (
            frame[choice.field].ge(choice.threshold)
            if choice.direction == "ge"
            else frame[choice.field].le(choice.threshold)
        )
        frame["gate_use_online"] = use.astype(np.int8)
        frame["gate_joint"] = np.where(use, frame.online_joint, frame.base_joint)

    validation_full_online = validation_base.copy()
    validation_full_online["gate_use_online"] = 0
    validation_full_online = validation_full_online.drop(columns=[
        c for c in ["online_style", "online_mood"] if c in validation_full_online.columns
    ])
    validation_full_online = validation_full_online.merge(
        validation_oof[["sample_id", "online_style", "online_mood", "gate_use_online"]],
        on="sample_id",
        how="left",
        suffixes=("", "_oof"),
    )
    if "gate_use_online_oof" in validation_full_online:
        validation_full_online["gate_use_online"] = (
            validation_full_online["gate_use_online_oof"].fillna(0).astype(np.int8)
        )
        validation_full_online = validation_full_online.drop(columns=["gate_use_online_oof"])
    validation_online_rows = validation_full_online[[
        "sample_id", "online_style", "online_mood", "gate_use_online"
    ]].copy()

    validation_prediction = online_rows_to_prediction(
        validation_base,
        validation_online_rows,
        validation_candidate,
        "online_ltr_gated",
    )
    test_prediction = online_rows_to_prediction(
        test_base,
        test_online,
        test_candidate,
        "online_ltr_gated",
    )

    validation_oof.to_csv(
        work / "user_12_validation_oof.csv", index=False, encoding="utf-8-sig"
    )
    board_frame.to_csv(
        work / "gate_validation_board.csv", index=False, encoding="utf-8-sig"
    )
    test_online.to_csv(
        work / "user_12_online_test_gated.csv", index=False, encoding="utf-8-sig"
    )
    save_json(
        work / "user_12_online_summary.json",
        {
            "validation_choice": choice.to_dict(),
            "feature_count": len(feature_columns),
            "validation_oof_queries": int(len(validation_oof)),
            "test_use_ratio": float(test_online.gate_use_online.mean()),
        },
    )
    log(
        f"用户12在线门控：验证选择{choice.field} {choice.direction} "
        f"{choice.threshold:.8g}。"
    )
    return validation_prediction, test_prediction


def time_fold_metrics(frame: pd.DataFrame, folds: int = 3) -> tuple[list[float], int]:
    ordered = frame.sort_values(["target_position", "sample_id"], kind="stable")
    if ordered.empty:
        return [], 0
    split_count = min(folds, len(ordered))
    indices = np.array_split(np.arange(len(ordered)), split_count)
    values = [float(ordered.iloc[index].joint_hit_at_1.mean()) for index in indices if len(index)]
    return values, split_count


def build_validation_board(
    validation_methods: dict[int, dict[str, pd.DataFrame]],
    work: Path,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows: list[dict[str, Any]] = []
    fold_rows: list[dict[str, Any]] = []
    for uid in TARGET_USERS:
        for method, raw in validation_methods[uid].items():
            frame = add_hits(raw)
            frame = frame[frame.official_evaluation_sample.eq(1)].copy()
            fold_values, fold_count = time_fold_metrics(frame)
            overall = float(frame.joint_hit_at_1.mean()) if len(frame) else 0.0
            recent = fold_values[-1] if fold_values else 0.0
            minimum = min(fold_values) if fold_values else 0.0
            deviation = float(np.std(fold_values)) if fold_values else 0.0
            coverage = (
                float(pd.to_numeric(frame.method_available, errors="coerce").fillna(0).mean())
                if "method_available" in frame
                else 1.0
            )
            if len(frame) < 30:
                stability_score = (
                    0.20 * overall + 0.25 * recent + 0.45 * minimum - 0.10 * deviation
                )
            else:
                stability_score = (
                    0.45 * overall + 0.40 * recent + 0.10 * minimum - 0.05 * deviation
                )
            rows.append(
                {
                    "user_id": uid,
                    "method": method,
                    "val_queries": int(len(frame)),
                    "joint_hits": int(frame.joint_hit_at_1.sum()),
                    "val_joint_hit_at_1": overall,
                    "recent_fold_joint": recent,
                    "min_fold_joint": minimum,
                    "fold_std": deviation,
                    "method_coverage": coverage,
                    "fold_count": fold_count,
                    "stability_score": float(stability_score),
                    "complexity": int(METHOD_COMPLEXITY.get(method, 99)),
                }
            )
            for fold_index, value in enumerate(fold_values, start=1):
                fold_rows.append(
                    {
                        "user_id": uid,
                        "method": method,
                        "fold_index": fold_index,
                        "fold_joint_hit_at_1": value,
                    }
                )

    board = pd.DataFrame(rows).sort_values(
        ["user_id", "stability_score", "val_joint_hit_at_1", "complexity"],
        ascending=[True, False, False, True],
        kind="stable",
    )
    folds = pd.DataFrame(fold_rows)
    board.to_csv(
        work / "all_user_method_validation_board.csv",
        index=False,
        encoding="utf-8-sig",
    )
    folds.to_csv(
        work / "user_method_fold_metrics.csv",
        index=False,
        encoding="utf-8-sig",
    )
    return board, folds


def choose_user_methods(
    board: pd.DataFrame,
    work: Path,
    min_advanced_gain: float,
    max_recent_drop: float,
    max_min_fold_drop: float,
    min_advanced_coverage: float,
) -> pd.DataFrame:
    selections: list[dict[str, Any]] = []
    for uid, user_board in board.groupby("user_id", sort=True):
        core = user_board[user_board.method.isin(CORE_METHODS)].copy()
        if core.empty:
            raise ValueError(f"用户{uid}缺少基础候选方法")
        core = core.sort_values(
            ["stability_score", "val_joint_hit_at_1", "recent_fold_joint", "complexity"],
            ascending=[False, False, False, True],
            kind="stable",
        )
        anchor = core.iloc[0]
        selected = anchor
        reason = "best_stable_core_method"

        advanced = user_board[~user_board.method.isin(CORE_METHODS)].copy()
        if int(anchor.val_queries) >= 30 and not advanced.empty:
            advanced = advanced[
                advanced.val_joint_hit_at_1.ge(anchor.val_joint_hit_at_1 + min_advanced_gain)
                & advanced.recent_fold_joint.ge(anchor.recent_fold_joint - max_recent_drop)
                & advanced.min_fold_joint.ge(anchor.min_fold_joint - max_min_fold_drop)
                & advanced.method_coverage.ge(min_advanced_coverage)
            ]
            if not advanced.empty:
                advanced = advanced.sort_values(
                    [
                        "stability_score", "val_joint_hit_at_1", "recent_fold_joint",
                        "min_fold_joint", "complexity",
                    ],
                    ascending=[False, False, False, False, True],
                    kind="stable",
                )
                candidate = advanced.iloc[0]
                if candidate.stability_score >= anchor.stability_score - 0.005:
                    selected = candidate
                    reason = "advanced_method_passed_stability_checks"

        selections.append(
            {
                "user_id": int(uid),
                "selected_method": str(selected.method),
                "selection_reason": reason,
                "val_queries": int(selected.val_queries),
                "selected_joint_hits": int(selected.joint_hits),
                "selected_joint_hit_at_1": float(selected.val_joint_hit_at_1),
                "recent_fold_joint": float(selected.recent_fold_joint),
                "min_fold_joint": float(selected.min_fold_joint),
                "fold_std": float(selected.fold_std),
                "method_coverage": float(selected.method_coverage),
                "stability_score": float(selected.stability_score),
                "core_method": str(anchor.method),
                "core_joint_hit_at_1": float(anchor.val_joint_hit_at_1),
            }
        )

    result = pd.DataFrame(selections).sort_values("user_id").reset_index(drop=True)
    result.to_csv(
        work / "selected_user_methods.csv", index=False, encoding="utf-8-sig"
    )
    save_json(
        work / "method_selection_summary.json",
        {
            "selection_uses_test_labels": False,
            "users": int(len(result)),
            "selected_method_counts": result.selected_method.value_counts().to_dict(),
            "parameters": {
                "min_advanced_gain": min_advanced_gain,
                "max_recent_drop": max_recent_drop,
                "max_min_fold_drop": max_min_fold_drop,
                "min_advanced_coverage": min_advanced_coverage,
            },
        },
    )
    return result


def save_method_predictions(
    methods: dict[int, dict[str, pd.DataFrame]],
    path: Path,
) -> None:
    parts: list[pd.DataFrame] = []
    for uid in TARGET_USERS:
        for method, frame in methods[uid].items():
            part = add_hits(frame.copy())
            part["method"] = method
            parts.append(part)
    pd.concat(parts, ignore_index=True).to_csv(path, index=False, encoding="utf-8-sig")


def assemble_final(
    test_methods: dict[int, dict[str, pd.DataFrame]],
    selections: pd.DataFrame,
    work: Path,
    expected_min_hits: int,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    parts: list[pd.DataFrame] = []
    for row in selections.itertuples(index=False):
        uid = int(row.user_id)
        method = str(row.selected_method)
        if method not in test_methods[uid]:
            raise KeyError(f"用户{uid}缺少测试方法：{method}")
        part = add_hits(test_methods[uid][method].copy())
        part["selected_system"] = method
        parts.append(part)

    result = pd.concat(parts, ignore_index=True).sort_values(
        ["user_id", "target_position"], kind="stable"
    )
    result = add_hits(result)
    official = result[
        result.official_evaluation_sample.eq(1) & result.user_id.isin(TARGET_USERS)
    ].copy()
    metrics = official.groupby("user_id", as_index=False).agg(
        official_queries=("sample_id", "size"),
        joint_hits=("joint_hit_at_1", "sum"),
        style_hits=("style_hit_at_1", "sum"),
        mood_hits=("mood_hit_at_1", "sum"),
    )
    metrics["joint_hit_at_1"] = metrics.joint_hits / metrics.official_queries
    metrics["style_hit_at_1"] = metrics.style_hits / metrics.official_queries
    metrics["mood_hit_at_1"] = metrics.mood_hits / metrics.official_queries

    summary = {
        "evaluation_scope": "historical-seen official test samples",
        "included_users": TARGET_USERS,
        "queries": int(len(official)),
        "joint_hits": int(official.joint_hit_at_1.sum()),
        "joint_hit_at_1": float(official.joint_hit_at_1.mean()),
        "style_hit_at_1": float(official.style_hit_at_1.mean()),
        "mood_hit_at_1": float(official.mood_hit_at_1.mean()),
        "expected_min_hits": expected_min_hits,
        "passed_minimum": bool(int(official.joint_hit_at_1.sum()) >= expected_min_hits),
        "selection_uses_test_labels": False,
        "runtime_prediction_uses_test_labels": False,
    }

    result.to_csv(work / "v12_final_predictions.csv", index=False, encoding="utf-8-sig")
    result.to_csv(work / "v12.csv", index=False, encoding="utf-8-sig")
    result.to_csv(work / "v11_targeted_predictions.csv", index=False, encoding="utf-8-sig")
    metrics.to_csv(work / "v12_metrics_by_user.csv", index=False, encoding="utf-8-sig")
    save_json(work / "v12_run_summary.json", summary)

    for uid, filename in [(1, "user_1_test_predictions.csv"), (5, "user_5_test_predictions.csv")]:
        result[result.user_id.eq(uid)].to_csv(
            work / filename, index=False, encoding="utf-8-sig"
        )

    if not summary["passed_minimum"]:
        raise RuntimeError(
            f"最终Joint命中{summary['joint_hits']}，未达到最低要求{expected_min_hits}。"
        )
    return result, metrics, summary

def prepare_all(inputs: dict[str,Path], full_history: pd.DataFrame, work: Path, chunksize: int) -> tuple[dict[int,pd.DataFrame],pd.DataFrame,pd.DataFrame]:
    extracted=work/"extracted_candidates";extracted.mkdir(parents=True,exist_ok=True)
    train_selected=extracted/"candidate_train_u2_u12.csv";val_selected=extracted/"candidate_val_selected_users.csv";test_selected=extracted/"candidate_test_selected_users.csv"
    scan_candidate_pool(inputs["train"],train_selected,set(PERSONALIZED_USERS),chunksize);scan_candidate_pool(inputs["val"],val_selected,set(TARGET_USERS),chunksize);scan_candidate_pool(inputs["test"],test_selected,set(TARGET_USERS),chunksize)
    # V10只使用用户2、12的候选行。
    v10_val=extracted/"candidate_val_u2_u12.csv";v10_test=extracted/"candidate_test_u2_u12.csv"
    for src,dst in [(val_selected,v10_val),(test_selected,v10_test)]:
        frame=pd.read_csv(src,encoding="utf-8-sig",low_memory=False);frame=frame[frame.user_id.isin(PERSONALIZED_USERS)];frame.to_csv(dst,index=False,encoding="utf-8-sig")
    aggregates=[]
    for split,source in [("train",train_selected),("val",v10_val),("test",v10_test)]:aggregates.append(aggregate_v10(source,split,work/f"combo_agg_{split}_u2_u12.pkl"))
    full_history.to_csv(work/"v10_effective_history.csv",index=False,encoding="utf-8-sig")
    features={uid:add_v10_history_features(aggregates,full_history,uid,work/f"combo_features_u{uid}.pkl") for uid in PERSONALIZED_USERS}
    return features,load_selected_candidates(val_selected),load_selected_candidates(test_selected)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="V12全用户稳健自动算法筛选流程")
    parser.add_argument("--project-root", help=r"项目根目录，例如 D:\benteng-song")
    parser.add_argument("--train-pool")
    parser.add_argument("--val-pool")
    parser.add_argument("--test-pool")
    parser.add_argument("--history")
    parser.add_argument("--output-dir")
    parser.add_argument("--chunksize", type=int, default=200_000)
    parser.add_argument(
        "--n-jobs", type=int, default=max(1, min(5, os.cpu_count() or 1))
    )
    parser.add_argument("--force-clean", action="store_true")
    parser.add_argument("--expected-min-hits", type=int, default=1370)
    parser.add_argument("--min-advanced-gain", type=float, default=0.005)
    parser.add_argument("--max-recent-drop", type=float, default=0.03)
    parser.add_argument("--max-min-fold-drop", type=float, default=0.05)
    parser.add_argument("--min-advanced-coverage", type=float, default=0.05)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    script = Path(__file__).resolve()
    root = (
        Path(args.project_root).expanduser().resolve()
        if args.project_root
        else find_project_root(script)
    )
    output = (
        Path(args.output_dir).expanduser().resolve()
        if args.output_dir
        else (root / "data" / "rank" / "v12_robust_auto").resolve()
    )
    if args.force_clean and output.exists():
        shutil.rmtree(output)
    output.mkdir(parents=True, exist_ok=True)

    inputs = resolve_inputs(args, root, output)
    save_json(output / "input_manifest.json", {k: str(v) for k, v in inputs.items()})
    log(f"项目根目录：{root}")
    log(f"输出目录：{output}")
    log("方法选择仅使用训练集与验证集；测试标签只用于最终统计。")

    started = time.time()
    history = read_history(inputs["history"])
    features, validation_candidate, test_candidate = prepare_all(
        inputs, history, output, args.chunksize
    )
    personalized_test_raw, personalized_validation_raw = train_v10(
        features, output, args.n_jobs
    )

    validation_methods, test_methods = build_sequence_and_ngram_candidates(
        validation_candidate, test_candidate, history
    )

    for uid in PERSONALIZED_USERS:
        validation_personalized = v10_to_prediction(
            personalized_validation_raw[uid], validation_candidate, uid, history
        )
        test_personalized = v10_to_prediction(
            personalized_test_raw, test_candidate, uid, history
        )
        validation_methods[uid]["personalized_ltr"] = validation_personalized
        test_methods[uid]["personalized_ltr"] = test_personalized

        validation_methods[uid]["personalized_ltr_ngram"] = apply_ngram_overlay(
            validation_personalized,
            validation_candidate,
            history,
            uid,
            "personalized_ltr_ngram",
        )
        test_methods[uid]["personalized_ltr_ngram"] = apply_ngram_overlay(
            test_personalized,
            test_candidate,
            history,
            uid,
            "personalized_ltr_ngram",
        )

    validation_online, test_online = generate_u12_online(
        features[12],
        validation_methods[12]["personalized_ltr_ngram"],
        test_methods[12]["personalized_ltr_ngram"],
        validation_candidate,
        test_candidate,
        output,
        args.n_jobs,
    )
    validation_methods[12]["online_ltr_gated"] = validation_online
    test_methods[12]["online_ltr_gated"] = test_online

    save_method_predictions(
        validation_methods, output / "validation_method_predictions.csv"
    )
    save_method_predictions(test_methods, output / "test_method_predictions.csv")

    board, _ = build_validation_board(validation_methods, output)
    selections = choose_user_methods(
        board,
        output,
        args.min_advanced_gain,
        args.max_recent_drop,
        args.max_min_fold_drop,
        args.min_advanced_coverage,
    )
    _, metrics, summary = assemble_final(
        test_methods, selections, output, args.expected_min_hits
    )
    summary["total_seconds"] = float(time.time() - started)
    summary["selected_methods"] = {
        str(row.user_id): row.selected_method
        for row in selections.itertuples(index=False)
    }
    save_json(output / "v12_run_summary.json", summary)

    print("\n" + "=" * 88)
    print("全用户稳健自动算法筛选流程运行完成")
    print("=" * 88)
    print(selections[["user_id", "selected_method", "selected_joint_hit_at_1"]].to_string(index=False))
    print("\n" + metrics.to_string(index=False))
    print(
        f"\nJoint Hit@1：{summary['joint_hits']} / {summary['queries']} "
        f"= {summary['joint_hit_at_1'] * 100:.6f}%"
    )
    print(f"输出目录：{output}")


if __name__ == "__main__":
    main()
