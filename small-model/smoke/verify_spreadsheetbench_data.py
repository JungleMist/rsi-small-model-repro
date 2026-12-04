#!/usr/bin/env python3
"""SpreadsheetBench 数据物化后的链路验证（不调模型，只验证数据侧）。

覆盖四层：
  1. SplitDataLoader 按运行配置加载 train/val/test；
  2. rollout 的 _find_test_cases 能为每个任务找到 init/golden 用例；
  3. evaluator 的 compare_workbooks 能真实比对工作簿（golden vs golden 应通过，
     init vs golden 允许不通过——只验证不抛异常、返回结构正确）；
  4. run_skillopt_local.sh 的目录检查条件（SPLIT_DIR / DATA_ROOT 存在）。

用法：
    PYTHONPATH=../skillopt .venv-skillopt/bin/python smoke/verify_spreadsheetbench_data.py
"""
from __future__ import annotations

import json
import os
import sys

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "skillopt"))
sys.path.insert(0, REPO_ROOT)

from skillopt.datasets.base import SPLIT_NAMES  # noqa: E402
from skillopt.envs.spreadsheetbench.adapter import SpreadsheetBenchAdapter  # noqa: E402
from skillopt.envs.spreadsheetbench.evaluator import compare_workbooks  # noqa: E402
from skillopt.envs.spreadsheetbench.rollout import _find_test_cases  # noqa: E402

SPLIT_DIR = os.path.join(REPO_ROOT, "data", "spreadsheetbench_split")
DATA_ROOT = os.path.join(REPO_ROOT, "data", "spreadsheetbench_verified_400")

failures: list[str] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f" — {detail}" if detail else ""))
    if not ok:
        failures.append(name)


print(f"repo: {REPO_ROOT}")

# 1) dataloader：与 configs/spreadsheetbench/default.yaml 相同的参数
print("\n[1] SpreadsheetBenchDataLoader（split_mode=split_dir）")
adapter = SpreadsheetBenchAdapter(
    split_dir=SPLIT_DIR,
    split_mode="split_dir",
    data_root=DATA_ROOT,
    mode="multi",
)
cfg = {"out_root": os.getcwd()}
adapter.dataloader.setup(cfg)
loader = adapter.dataloader
sizes = {name: len(loader.get_split_items(name)) for name in SPLIT_NAMES}
check("split sizes 80/40/280",
      sizes == {"train": 80, "val": 40, "test": 280}, str(sizes))

items = loader.get_split_items("train") + loader.get_split_items("val") + loader.get_split_items("test")
check("total items = 400", len(items) == 400, str(len(items)))
required_fields = ("id", "instruction")
missing = [it["id"] for it in items if any(not str(it.get(f, "")).strip() for f in required_fields)]
check("每条 item 都有 id/instruction", not missing, f"缺字段: {missing[:5]}")

# 2) 每个任务都能找到测试用例
print("\n[2] _find_test_cases（init/golden 配对）")
no_case = []
for it in items:
    sp = it.get("spreadsheet_path", f"spreadsheet/{it['id']}")
    task_dir = sp if os.path.isabs(sp) else os.path.join(DATA_ROOT, sp)
    if not _find_test_cases(task_dir):
        no_case.append(str(it["id"]))
check("400/400 任务有测试用例", not no_case, f"无用例: {no_case}")

# 3) evaluator 真实比对两个工作簿
print("\n[3] compare_workbooks（openpyxl 比对）")
sample = items[0]
sp = sample.get("spreadsheet_path", f"spreadsheet/{sample['id']}")
task_dir = os.path.join(DATA_ROOT, sp)
cases = _find_test_cases(task_dir)
no, ip, ap = cases[0]
pos = sample.get("answer_position", "")
ok_gold, msg_gold = compare_workbooks(ap, ap, pos)
check("golden vs golden 应完全一致", ok_gold, f"{no} {pos} {msg_gold}")
ok_init, msg_init = compare_workbooks(ip, ap, pos)
print(f"    init vs golden（参考）: ok={ok_init} {msg_init[:80]}")

# 抽 8 个任务把 golden 复制成预测再比对，验证评测链路稳定
import shutil  # noqa: E402
import tempfile  # noqa: E402

with tempfile.TemporaryDirectory() as tmp:
    sampled = items[::50][:8]
    all_pass = True
    for it in sampled:
        sp = it.get("spreadsheet_path", f"spreadsheet/{it['id']}")
        cases = _find_test_cases(os.path.join(DATA_ROOT, sp))
        if not cases:
            all_pass = False
            continue
        _, ip, ap = cases[0]
        pred = os.path.join(tmp, f"pred_{it['id']}.xlsx")
        shutil.copyfile(ap, pred)
        ok, msg = compare_workbooks(ap, pred, it.get("answer_position", ""))
        if not ok:
            all_pass = False
            print(f"    意外不一致: {it['id']} {msg[:80]}")
    check("抽样 8 任务 golden 复制后自比对全通过", all_pass)

# 4) 启动脚本的目录检查
print("\n[4] run_skillopt_local.sh 数据目录检查")
check("split_dir 存在", os.path.isdir(SPLIT_DIR), SPLIT_DIR)
check("data_root 存在", os.path.isdir(DATA_ROOT), DATA_ROOT)
check("data_root/spreadsheet/ 存在", os.path.isdir(os.path.join(DATA_ROOT, "spreadsheet")))

print("\n==== 总结 ====")
if failures:
    print(f"未通过 {len(failures)} 项: {failures}")
    sys.exit(1)
print("全部通过：SpreadsheetBench 数据已按运行要求就绪。")
