#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Load a trained checkpoint and recommend the next song for one known user."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from train_gru import GRUMusicRecommender, ModelConfig, load_history



# ============================================================
# 相对路径配置
# ============================================================

gru_dir = Path(__file__).resolve().parent
project_root = gru_dir.parent

# 项目数据目录：D:\benteng-song\data
input_dir = project_root / "data"

# GRU统一输出目录：
# D:\benteng-song\data\out\gru_recall
output_dir = input_dir / "recall_and_candicate_pool" / "gru_recall"

# 自动创建输出目录
output_dir.mkdir(parents=True, exist_ok=True)

history_data_source = input_dir
checkpoint_file = output_dir / "best_model.pt"
prediction_output_file = output_dir / "predictions_user_1.csv"

# 默认预测配置
default_user_id = 1
default_top_k = 10
cuda_visible_devices = "0"
default_device = "cuda"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Predict the next song with a trained GRU checkpoint.")
    parser.add_argument("--checkpoint", default=str(checkpoint_file), help="Path to best_model.pt")
    parser.add_argument("--history-data", default=str(history_data_source), help="Path to the extracted data directory, ZIP, or merged CSV.")
    parser.add_argument("--raw-user-id", type=int, default=default_user_id, help="User ID in the input history, for example 1.")
    parser.add_argument("--top-k", type=int, default=default_top_k)
    parser.add_argument("--device", default=default_device, choices=["auto", "cpu", "cuda", "mps"])
    parser.add_argument("--output-csv", default=str(prediction_output_file), help="CSV output path.")
    return parser.parse_args()


def choose_device(name: str) -> torch.device:
    if name == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but PyTorch cannot access an NVIDIA GPU.")
    return torch.device(name)


def invert_string_mapping(mapping: Dict[str, int]) -> Dict[int, str]:
    return {int(value): str(key) for key, value in mapping.items()}


def main() -> None:
    args = parse_args()
    import os
    os.environ["CUDA_VISIBLE_DEVICES"] = str(cuda_visible_devices)
    device = choose_device(args.device)
    checkpoint_path = Path(args.checkpoint).expanduser().resolve()
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint does not exist: {checkpoint_path}")

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model_cfg = ModelConfig(**checkpoint["model_config"])
    model = GRUMusicRecommender(model_cfg).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    mappings = checkpoint["mappings"]
    raw_item_to_model = {int(k): int(v) for k, v in mappings["raw_item_to_model"].items()}
    raw_user_to_model = {int(k): int(v) for k, v in mappings["raw_user_to_model"].items()}
    style_to_model = {str(k): int(v) for k, v in mappings["style_to_model"].items()}
    mood_to_model = {str(k): int(v) for k, v in mappings["mood_to_model"].items()}
    model_to_raw_item = {value: key for key, value in raw_item_to_model.items()}
    model_to_style = invert_string_mapping(style_to_model)
    model_to_mood = invert_string_mapping(mood_to_model)

    model_user = raw_user_to_model.get(int(args.raw_user_id))
    if model_user is None:
        raise ValueError(f"User {args.raw_user_id} does not exist in the checkpoint training vocabulary.")

    history_path = Path(args.history_data).expanduser()
    if not history_path.exists():
        raise FileNotFoundError(
            f"播放历史数据不存在：{history_path}\n"
            f"请确认 data 文件夹与 GRU 文件夹处于同一级目录。\n"
            f"当前默认数据目录：{input_dir}"
        )
    history = load_history(history_path)
    history = history[history["user_id"].eq(int(args.raw_user_id))].copy()
    train_cfg = checkpoint["train_config"]
    history = history[
        history["played_seconds"].ge(float(train_cfg["min_played_seconds"]))
        & history["play_ratio"].ge(float(train_cfg["min_play_ratio"]))
    ].copy()
    history = history.sort_values(["start_time", "history_id"], kind="stable").reset_index(drop=True)
    max_len = int(train_cfg["max_seq_len"])
    history = history.tail(max_len)
    if history.empty:
        raise ValueError("No usable history remains for this user after applying the training filters.")

    length = len(history)

    def padded(values: np.ndarray, dtype) -> torch.Tensor:
        out = np.zeros(max_len, dtype=dtype)
        out[:length] = values
        return torch.from_numpy(out).unsqueeze(0).to(device)

    item_seq = np.asarray([raw_item_to_model.get(int(x), 0) for x in history["item_id"]], dtype=np.int64)
    style_seq = np.asarray([style_to_model.get(str(x), 0) for x in history["style_tag"]], dtype=np.int64)
    mood_seq = np.asarray([mood_to_model.get(str(x), 0) for x in history["mood_tag"]], dtype=np.int64)
    hour_seq = history["start_time"].dt.hour.to_numpy(np.int64) + 1
    weekday_seq = history["start_time"].dt.weekday.to_numpy(np.int64) + 1
    play_seq = history["play_ratio"].fillna(0.0).clip(0.0, 1.0).to_numpy(np.float32)

    batch = {
        "item_seq": padded(item_seq, np.int64),
        "style_seq": padded(style_seq, np.int64),
        "mood_seq": padded(mood_seq, np.int64),
        "hour_seq": padded(hour_seq, np.int64),
        "weekday_seq": padded(weekday_seq, np.int64),
        "play_ratio_seq": padded(play_seq, np.float32),
        "length": torch.tensor([length], dtype=torch.long, device=device),
        "user_id": torch.tensor([model_user], dtype=torch.long, device=device),
    }

    saved_seen = checkpoint.get("user_seen_items", {})
    candidates = saved_seen.get(str(model_user))
    if candidates is None:
        # Backward-compatible fallback for old checkpoints.
        candidates = sorted(set(item_seq.tolist()) - {0})
        print("Warning: checkpoint has no saved training candidate pool; using supplied history as candidates.")
    candidates = sorted({int(x) for x in candidates if int(x) > 0})
    if not candidates:
        raise ValueError("No closed-set candidate songs are available for this user.")

    candidates_t = torch.tensor(candidates, dtype=torch.long, device=device)
    item_style = torch.tensor(checkpoint["item_labels"]["style"], dtype=torch.long, device=device)
    item_mood = torch.tensor(checkpoint["item_labels"]["mood"], dtype=torch.long, device=device)
    item_combo = torch.tensor(checkpoint["item_labels"]["combo"], dtype=torch.long, device=device)

    with torch.no_grad():
        output = model(batch)
        item_lp = F.log_softmax(output["item_logits"], dim=-1)[0]
        style_lp = F.log_softmax(output["style_logits"], dim=-1)[0]
        mood_lp = F.log_softmax(output["mood_logits"], dim=-1)[0]
        combo_lp = F.log_softmax(output["combo_logits"], dim=-1)[0]
        scores = (
            float(train_cfg["score_item"]) * item_lp[candidates_t]
            + float(train_cfg["score_style"]) * style_lp[item_style[candidates_t]]
            + float(train_cfg["score_mood"]) * mood_lp[item_mood[candidates_t]]
            + float(train_cfg["score_combo"]) * combo_lp[item_combo[candidates_t]]
        )
        k = min(int(args.top_k), len(candidates))
        top_positions = torch.topk(scores, k=k).indices.tolist()

    rows = []
    for rank, position in enumerate(top_positions, start=1):
        model_item = candidates[position]
        style_id = int(item_style[model_item].item())
        mood_id = int(item_mood[model_item].item())
        rows.append(
            {
                "rank": rank,
                "user_id": int(args.raw_user_id),
                "item_id": int(model_to_raw_item[model_item]),
                "style_tag": model_to_style.get(style_id, ""),
                "mood_tag": model_to_mood.get(mood_id, ""),
                "score": float(scores[position].detach().cpu()),
            }
        )

    result = pd.DataFrame(rows)
    print(f"Device: {device}")
    print(f"User: {args.raw_user_id}; context events: {length}; candidates: {len(candidates)}")
    print(result.to_string(index=False))

    if args.output_csv:
        output_path = Path(args.output_csv).expanduser().resolve()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        result.to_csv(output_path, index=False, encoding="utf-8-sig")
        print(f"Predictions saved to: {output_path}")


if __name__ == "__main__":
    main()