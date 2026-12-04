#!/usr/bin/env python3
"""物化 SpreadsheetBench 数据为 SkillOpt 可跑的 split 目录。

用法（在 small-model/skillopt/ 下执行，或用绝对路径传参）：
    python materialize_spreadsheetbench.py \
        [--repo_root /path/to/skillopt] [--force]

前置条件（见 ../README.md「数据准备」与 skillopt/data/README.md）：
  1. <repo_root>/data/spreadsheetbench_verified_400/ 已存在
     （KAKA22/SpreadsheetBench 的 spreadsheetbench_verified_400.tar.gz 解压产物，
     含 dataset.json 与 spreadsheet/<id>/）。
  2. <repo_root>/data/spreadsheetbench_id_split/ 是仓库自带的 ID 清单
     （train 80 / val 40 / test 280，论文官方划分）。

产物：<repo_root>/data/spreadsheetbench_split/{train,val,test}/items.json，
每条 item 携带完整字段（id / instruction / spreadsheet_path /
instruction_type / answer_position / answer_sheet / data_position …），
spreadsheet_path 相对 <repo_root>/data/spreadsheetbench_verified_400 解析。

不改动上游 skillopt 仓库的任何文件，只往 data/ 里新增目录。

已知上游打包笔误（默认自动修复，--no_fix_golden_typo 可关闭以保持字节原样）：
  spreadsheet/42930/ 内 golden 文件名是 1_43930_golden.xlsx（应为 1_42930_）。
  依据：它与 1_42930_init.xlsx 结构完全一致（同为 Sheet1、A1:F22），且唯一
  差异恰好是 dataset.json 里 42930 记录的 answer_position C2:C22。不修复则
  rollout 的 _find_test_cases 配不上对，该测试项永远记为 no-test-cases 失败。
"""
from __future__ import annotations

import argparse
import json
import os
import sys

SPLITS = ("train", "val", "test")

# 上游 tar 包里的 golden 文件名笔误：任务 id → (错误文件名, 正确文件名)
GOLDEN_TYPO_FIXES = {
    "42930": ("1_43930_golden.xlsx", "1_42930_golden.xlsx"),
}


def fix_golden_typos(data_root: str) -> list[str]:
    """重命名上游笔误的 golden 文件（幂等），返回已修复的任务 id 列表。"""
    fixed = []
    for task_id, (wrong, right) in GOLDEN_TYPO_FIXES.items():
        wrong_path = os.path.join(data_root, "spreadsheet", task_id, wrong)
        right_path = os.path.join(data_root, "spreadsheet", task_id, right)
        if os.path.exists(right_path):
            continue  # 已修复
        if os.path.exists(wrong_path):
            os.rename(wrong_path, right_path)
            fixed.append(task_id)
            print(f"  修复上游笔误: {task_id}/{wrong} → {right}")
    return fixed


def write_smoke_split(data_dir: str, out_dir: str, n_smoke: int = 8) -> str:
    """从已物化全量 split 生成 8 条训练集的冒烟 split（val/test 原样复制）。"""
    smoke_dir = os.path.join(data_dir, "spreadsheetbench_split_smoke8")
    os.makedirs(os.path.join(smoke_dir, "train"), exist_ok=True)
    with open(os.path.join(out_dir, "train", "items.json"), encoding="utf-8") as f:
        train_full = json.load(f)
    smoke_train = train_full[:n_smoke]
    if len(smoke_train) < n_smoke:
        raise ValueError(f"train split 不足 {n_smoke} 条，无法生成冒烟 split")
    with open(os.path.join(smoke_dir, "train", "items.json"), "w", encoding="utf-8") as f:
        json.dump(smoke_train, f, ensure_ascii=False, indent=2)
    counts = {"train": len(smoke_train)}
    for split in ("val", "test"):
        os.makedirs(os.path.join(smoke_dir, split), exist_ok=True)
        src = os.path.join(out_dir, split, "items.json")
        with open(src, encoding="utf-8") as f:
            data = f.read()
        counts[split] = len(json.loads(data))
        with open(os.path.join(smoke_dir, split, "items.json"), "w", encoding="utf-8") as f:
            f.write(data)
    with open(os.path.join(smoke_dir, "split_manifest.json"), "w", encoding="utf-8") as f:
        json.dump({"benchmark": "SpreadsheetBench", "variant": "smoke_8", "counts": counts,
                   "note": "train = paper split 前 8 条；val/test 复制全量（sel/test_env_num=0 时不使用）"},
                  f, ensure_ascii=False, indent=2)
    return smoke_dir


def parse_args() -> argparse.Namespace:
    here = os.path.dirname(os.path.abspath(__file__))
    default_repo_root = os.path.normpath(os.path.join(here, "..", "..", "skillopt"))
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument(
        "--repo_root",
        default=default_repo_root,
        help="skillopt 仓库根目录（默认：../../skillopt 相对本脚本）",
    )
    ap.add_argument("--force", action="store_true", help="覆盖已存在的输出目录")
    ap.add_argument(
        "--no_fix_golden_typo",
        action="store_true",
        help="不重命名上游笔误的 golden 文件（保持解压原样）",
    )
    ap.add_argument(
        "--smoke_8",
        action="store_true",
        help="额外生成 spreadsheetbench_split_smoke8：train 取清单前 8 条，"
             "val/test 原样复制（供 --smoke 冒烟用；trainer 要求 train_size 与"
             "训练集大小严格相等，只传 --train_size 8 跑不了全量 split）",
    )
    return ap.parse_args()


def main() -> int:
    args = parse_args()
    data_dir = os.path.join(os.path.abspath(args.repo_root), "data")

    dataset_path = os.path.join(data_dir, "spreadsheetbench_verified_400", "dataset.json")
    manifest_dir = os.path.join(data_dir, "spreadsheetbench_id_split")
    out_dir = os.path.join(data_dir, "spreadsheetbench_split")

    if not os.path.isfile(dataset_path):
        print(f"错误：缺少 {dataset_path}", file=sys.stderr)
        print("先下载 KAKA22/SpreadsheetBench 的 spreadsheetbench_verified_400.tar.gz "
              "并解压到该位置。", file=sys.stderr)
        return 1
    if not os.path.isdir(manifest_dir):
        print(f"错误：缺少 {manifest_dir}", file=sys.stderr)
        return 1

    fixed_typos: list[str] = []
    if not args.no_fix_golden_typo:
        fixed_typos = fix_golden_typos(os.path.join(data_dir, "spreadsheetbench_verified_400"))

    # --smoke_8 只依赖已物化 split 的 train/items.json，放在全量 split 的
    # "已存在则跳过"检查之前，保证已物化场景下也能单独生成。
    if args.smoke_8 and os.path.isdir(out_dir):
        written = write_smoke_split(data_dir, out_dir)
        print(f"完成：{written}")
        return 0
    if args.smoke_8:
        print(f"提示：{out_dir} 尚未物化，本次将同时生成全量 split。")

    if os.path.isdir(out_dir) and not args.force:
        print(f"跳过：{out_dir} 已存在（--force 可覆盖）")
        return 0

    with open(dataset_path, encoding="utf-8") as f:
        dataset = json.load(f)
    by_id = {str(row["id"]): row for row in dataset}

    problems: list[str] = []
    for split in SPLITS:
        manifest_path = os.path.join(manifest_dir, split, "items.json")
        with open(manifest_path, encoding="utf-8") as f:
            manifest_items = json.load(f)

        full_items = []
        for entry in manifest_items:
            key = str(entry["id"])
            row = by_id.get(key)
            if row is None:
                problems.append(f"{split}: 清单 id {key!r} 在 dataset.json 中找不到")
                continue
            item = dict(row)
            item["id"] = key  # 统一用字符串 id（与清单一致，rollout 侧也是 str()）
            # 清单里的 spreadsheet_path 即上游相对路径，保留 row 原值即可。
            full_items.append(item)

        split_out = os.path.join(out_dir, split)
        os.makedirs(split_out, exist_ok=True)
        out_path = os.path.join(split_out, "items.json")
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(full_items, f, ensure_ascii=False, indent=2)
        print(f"  {split}: {len(full_items)} 条 → {out_path}")

    summary = {
        "benchmark": "SpreadsheetBench",
        "materialized_from": {
            "dataset_json": "data/spreadsheetbench_verified_400/dataset.json",
            "id_manifest": "data/spreadsheetbench_id_split",
            "source": "KAKA22/SpreadsheetBench (spreadsheetbench_verified_400.tar.gz)",
            "source_revision": "ab0b742b0fc95b946f212d80ac7771b5531272e4",
        },
        "counts": {
            split: len(json.load(open(os.path.join(out_dir, split, "items.json"), encoding="utf-8")))
            for split in SPLITS
        },
        "data_root": "data/spreadsheetbench_verified_400",
        "golden_typo_fixes": fixed_typos,
    }
    with open(os.path.join(out_dir, "split_manifest.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    if problems:
        print("以下问题需要人工确认：", file=sys.stderr)
        for p in problems:
            print(f"  - {p}", file=sys.stderr)
        return 2

    if args.smoke_8:
        print(f"完成：{write_smoke_split(data_dir, out_dir)}")

    print(f"完成：{out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
