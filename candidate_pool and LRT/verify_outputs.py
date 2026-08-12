#!/usr/bin/env python3
# -*- coding: utf-8 -*-
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

TARGET_USERS = [1, 2, 4, 5, 6, 8, 12]
REQUIRED = [
    "validation_method_predictions.csv",
    "test_method_predictions.csv",
    "all_user_method_validation_board.csv",
    "user_method_fold_metrics.csv",
    "selected_user_methods.csv",
    "method_selection_summary.json",
    "user_12_online_test_gated.csv",
    "v12_final_predictions.csv",
    "v12_metrics_by_user.csv",
    "v12_run_summary.json",
    "combo_online_val_u12.pkl",
    "combo_online_test_u12.pkl",
]


def find_project_root(script: Path) -> Path:
    standard_root = script.parent.parent
    if (standard_root / "data").is_dir():
        return standard_root.resolve()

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


def main() -> None:
    parser = argparse.ArgumentParser(description="复核V12全用户稳健自动筛选结果")
    parser.add_argument(
        "output_dir",
        nargs="?",
        help="默认自动定位到 data/rank/v12_robust_auto",
    )
    parser.add_argument("--project-root", help=r"项目根目录，例如 D:\benteng-song")
    parser.add_argument("--min-hits", type=int, default=1370)
    args = parser.parse_args()

    script = Path(__file__).resolve()
    project_root = (
        Path(args.project_root).expanduser().resolve()
        if args.project_root
        else find_project_root(script)
    )
    root = (
        Path(args.output_dir).expanduser().resolve()
        if args.output_dir
        else (project_root / "data" / "rank" / "v12_robust_auto").resolve()
    )

    missing = [name for name in REQUIRED if not (root / name).is_file()]
    if missing:
        raise FileNotFoundError("缺少输出文件：" + ", ".join(missing))

    summary = json.loads((root / "v12_run_summary.json").read_text(encoding="utf-8"))
    selection_summary = json.loads(
        (root / "method_selection_summary.json").read_text(encoding="utf-8")
    )
    metrics = pd.read_csv(root / "v12_metrics_by_user.csv", encoding="utf-8-sig")
    selections = pd.read_csv(root / "selected_user_methods.csv", encoding="utf-8-sig")
    predictions = pd.read_csv(root / "v12_final_predictions.csv", encoding="utf-8-sig")

    hits = int(summary["joint_hits"])
    queries = int(summary["queries"])
    rate = float(summary["joint_hit_at_1"])

    if hits < args.min_hits:
        raise RuntimeError(f"命中{hits}，低于最低要求{args.min_hits}")
    if bool(summary.get("selection_uses_test_labels", True)):
        raise RuntimeError("结果摘要显示方法选择使用了测试标签")
    if bool(selection_summary.get("selection_uses_test_labels", True)):
        raise RuntimeError("方法选择摘要显示使用了测试标签")

    selected_users = sorted(pd.to_numeric(selections["user_id"], errors="raise").astype(int).unique())
    if selected_users != TARGET_USERS:
        raise RuntimeError(f"方法选择用户不完整：{selected_users}")

    official = predictions[
        predictions["official_evaluation_sample"].eq(1)
        & predictions["user_id"].isin(TARGET_USERS)
    ].copy()
    if len(official) != queries:
        raise RuntimeError(f"最终预测样本数{len(official)}与摘要{queries}不一致")
    if official["sample_id"].astype(str).duplicated().any():
        raise RuntimeError("最终官方样本存在重复sample_id")

    print("自动选择结果：")
    print(
        selections[
            ["user_id", "selected_method", "selected_joint_hit_at_1", "selection_reason"]
        ].to_string(index=False)
    )
    print("\n测试集指标：")
    print(metrics.to_string(index=False))
    print(f"\n验证通过：{hits}/{queries} = {rate * 100:.6f}%")
    print(f"输出目录：{root}")


if __name__ == "__main__":
    main()
