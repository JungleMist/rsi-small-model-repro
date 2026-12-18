#!/usr/bin/env bash
# SkillOpt 无技能基线（blank initial skill）复现启动器
#
# 背景：上游论文的无技能基线从空技能开始优化；本项目此前的复现从
# skillopt/envs/spreadsheetbench/skills/initial.md（1,594 字节的初始技能）
# 开始。本脚本只做两件事，不改上游一行代码：
#   1. 把 env.skill_init 指向本目录下的空文件 no_skill.md（0 字节）；
#   2. 用显式 --out_root 给每次运行一个带 target 名称和 noskill 标记的产物目录。
# 其余（80 train / 4 epochs / val 40 / test 280 / seed 42 / minibatch 8 /
# slow update / workers 24）与既有 DeepSeek 优化器复现完全一致。
#
# 优化器默认仍是 Featherless 的 DeepSeek-V4.1-Flash（与 2026-12-04/12-11
# 两组 DeepSeek 复现相同），target 由 TARGET_MODEL/TARGET_BASE_URL 指定。
#
# 密钥约定：本脚本不读取 small-model/.env，只认已经 export 的
# FEATHERLESS_API_KEY；再通过环境变量传给后端（不放到命令行，避免 ps 泄漏）。
#
# 用法：
#   export FEATHERLESS_API_KEY='...'
#   TARGET_MODEL=qwen3.5-9b TARGET_BASE_URL=http://127.0.0.1:8001/v1 \
#     RUN_TAG=qwen3.5-9b_deepseek PYTHON=$PWD/.venv-skillopt/bin/python \
#     bash run_skillopt_noskill.sh
#
# 冒烟（8 条训练 + 1 epoch，建议再限 val/test）：
#   ... bash run_skillopt_noskill.sh --smoke --sel_env_num 2 --test_env_num 2
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
UPSTREAM="$(cd "${SCRIPT_DIR}/../../skillopt" && pwd)"

if [[ -z "${FEATHERLESS_API_KEY:-}" ]]; then
  echo "错误：请先 export FEATHERLESS_API_KEY（真实 key 在 small-model/.env，本脚本不读取该文件）。" >&2
  exit 1
fi

OPTIMIZER_MODEL="${OPTIMIZER_MODEL:-deepseek-ai/DeepSeek-V4.1-Flash-1017}"
OPTIMIZER_BASE_URL="${OPTIMIZER_BASE_URL:-https://api.featherless.ai/v1}"
TARGET_MODEL="${TARGET_MODEL:?请设置 TARGET_MODEL（qwen3.5-4b 或 qwen3.5-9b）}"
TARGET_BASE_URL="${TARGET_BASE_URL:?请设置 TARGET_BASE_URL}"
RUN_TAG="${RUN_TAG:-${TARGET_MODEL}}"
EMPTY_SKILL="${SCRIPT_DIR}/no_skill.md"

if [[ ! -f "${EMPTY_SKILL}" ]]; then
  echo "错误：缺空技能文件 ${EMPTY_SKILL}" >&2
  exit 1
fi
if [[ -s "${EMPTY_SKILL}" ]]; then
  echo "错误：${EMPTY_SKILL} 非空（无技能基线要求 0 字节）" >&2
  exit 1
fi

TS="${RUN_TS:-$(date +%Y%m%d_%H%M%S)}"
OUT_ROOT="${OUT_ROOT:-${UPSTREAM}/outputs/skillopt_spreadsheetbench_${RUN_TAG}_noskill_${TS}}"

# 密钥只经环境变量进入后端；run_skillopt_local.sh 在 LOCAL_API_KEY 为空时
# 不会把 key 拼进 train.py 命令行。
export OPTIMIZER_QWEN_CHAT_API_KEY="${FEATHERLESS_API_KEY}"
export TARGET_QWEN_CHAT_API_KEY="${FEATHERLESS_API_KEY}"
export OPTIMIZER_MODEL OPTIMIZER_BASE_URL TARGET_MODEL TARGET_BASE_URL

echo "SkillOpt 无技能基线复现"
echo "  optimizer: ${OPTIMIZER_MODEL} @ ${OPTIMIZER_BASE_URL}"
echo "  target:    ${TARGET_MODEL} @ ${TARGET_BASE_URL}"
echo "  skill_init: ${EMPTY_SKILL} (0 bytes / blank)"
echo "  out_root:  ${OUT_ROOT}"

exec bash "${SCRIPT_DIR}/run_skillopt_local.sh" \
  "$@" \
  --skill_init "${EMPTY_SKILL}" \
  --out_root "${OUT_ROOT}"
