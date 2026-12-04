#!/usr/bin/env bash
# SkillOpt 小模型复现启动器（Featherless OpenAI 兼容 API）
#
# 不改上游仓库一行代码：只通过 CLI 参数 + 环境变量把 optimizer/target
# 后端切到内置的 qwen_chat，并指向 Featherless。
#
# 为什么是 qwen_chat 而不是 openai_compatible：2026-11-21 冒烟实测——
# Qwen3 的 chat template 默认开 thinking，openai_compatible 后端不发
# chat_template_kwargs，4B 的回复会先吐一段 "Thinking Process..." 再答题，
# 烧输出预算、还会污染解析；qwen_chat 后端支持 THINKING_MODE=disabled，
# 会发 chat_template_kwargs: {"enable_thinking": false}，且同样是 OpenAI
# 兼容协议、同样可配任意 base_url。
#
# 用法：
#   export FEATHERLESS_API_KEY='你的 key'   # 从 small-model/.env 复制后 export（脚本不读 .env）
#   bash run_skillopt_featherless.sh --smoke   # 冒烟：train_size 8，1 epoch
#   bash run_skillopt_featherless.sh           # 正式：configs/spreadsheetbench/default.yaml 默认配置
#
# 可覆盖：OPTIMIZER_MODEL / TARGET_MODEL / TRAIN_SIZE / NUM_EPOCHS / CONFIG
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../skillopt" && pwd)"

if [[ -z "${FEATHERLESS_API_KEY:-}" ]]; then
  echo "错误：请先 export FEATHERLESS_API_KEY（真实 key 在 small-model/.env，脚本不读取该文件）。" >&2
  exit 1
fi

# --- 模型（默认 4B 做目标、9B 做优化；27B 默认开 thinking，见 README） ---
OPTIMIZER_MODEL="${OPTIMIZER_MODEL:-Qwen/Qwen3.5-9B}"
TARGET_MODEL="${TARGET_MODEL:-Qwen/Qwen3.5-4B}"
BASE_URL="${FEATHERLESS_BASE_URL:-https://api.featherless.ai/v1}"
CONFIG="${CONFIG:-configs/spreadsheetbench/default.yaml}"

# --- 后端配置：CLI 参数 + 环境变量双保险（后端在 import 时读一次环境变量） ---
export OPTIMIZER_BACKEND=qwen_chat
export TARGET_BACKEND=qwen_chat
export QWEN_CHAT_BASE_URL="${BASE_URL}"
export QWEN_CHAT_API_KEY="${FEATHERLESS_API_KEY}"
export QWEN_CHAT_MODEL="${TARGET_MODEL}"
export QWEN_CHAT_THINKING_MODE=disabled
export QWEN_CHAT_TEMPERATURE=0
export OPTIMIZER_QWEN_CHAT_BASE_URL="${BASE_URL}"
export OPTIMIZER_QWEN_CHAT_API_KEY="${FEATHERLESS_API_KEY}"
export OPTIMIZER_QWEN_CHAT_MODEL="${OPTIMIZER_MODEL}"
export OPTIMIZER_QWEN_CHAT_THINKING_MODE=disabled
export OPTIMIZER_QWEN_CHAT_TEMPERATURE=0
export TARGET_QWEN_CHAT_BASE_URL="${BASE_URL}"
export TARGET_QWEN_CHAT_API_KEY="${FEATHERLESS_API_KEY}"
export TARGET_QWEN_CHAT_MODEL="${TARGET_MODEL}"
export TARGET_QWEN_CHAT_THINKING_MODE=disabled
export TARGET_QWEN_CHAT_TEMPERATURE=0
export PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}"

# --- 数据检查：仓库只带 ID 清单，SpreadsheetBench 需先按 data/README.md 物化 ---
SPLIT_DIR="${SPLIT_DIR:-${REPO_ROOT}/data/spreadsheetbench_split}"
DATA_ROOT="${DATA_ROOT:-${REPO_ROOT}/data/spreadsheetbench_verified_400}"
if [[ ! -d "${SPLIT_DIR}" || ! -d "${DATA_ROOT}" ]]; then
  echo "错误：SpreadsheetBench 数据未就绪。" >&2
  echo "  缺：${SPLIT_DIR} 或 ${DATA_ROOT}" >&2
  echo "  做法：下载 KAKA22/SpreadsheetBench 的 spreadsheetbench_verified_400.tar.gz，" >&2
  echo "  解到 ${DATA_ROOT}，再按 ${REPO_ROOT}/data/README.md 物化到 ${SPLIT_DIR}。" >&2
  echo "  或改用 SearchQA：python scripts/materialize_searchqa.py 后把 CONFIG 换成 configs/searchqa/default.yaml。" >&2
  exit 1
fi

# --- 规模：--smoke 用小预算先跑通 ---
EXTRA_ARGS=()
if [[ "${1:-}" == "--smoke" ]]; then
  EXTRA_ARGS+=(--train_size 8 --num_epochs 1)
  shift
fi
TRAIN_SIZE="${TRAIN_SIZE:-}"
NUM_EPOCHS="${NUM_EPOCHS:-}"
[[ -n "${TRAIN_SIZE}" ]] && EXTRA_ARGS+=(--train_size "${TRAIN_SIZE}")
[[ -n "${NUM_EPOCHS}" ]] && EXTRA_ARGS+=(--num_epochs "${NUM_EPOCHS}")

echo "SkillOpt 小模型复现"
echo "  optimizer: ${OPTIMIZER_MODEL}  target: ${TARGET_MODEL}  base_url: ${BASE_URL}"
echo "  config: ${CONFIG}"

cd "${REPO_ROOT}"
python scripts/train.py \
  --config "${CONFIG}" \
  --optimizer_backend qwen_chat \
  --target_backend qwen_chat \
  --optimizer_model "${OPTIMIZER_MODEL}" \
  --target_model "${TARGET_MODEL}" \
  --optimizer_qwen_chat_base_url "${BASE_URL}" \
  --optimizer_qwen_chat_api_key "${FEATHERLESS_API_KEY}" \
  # 模型名不传 CLI（train.py 无 *_qwen_chat_model 参数），走 export 的环境变量。
  --optimizer_qwen_chat_thinking_mode disabled \
  --optimizer_qwen_chat_temperature 0 \
  --target_qwen_chat_base_url "${BASE_URL}" \
  --target_qwen_chat_api_key "${FEATHERLESS_API_KEY}" \
  --target_qwen_chat_thinking_mode disabled \
  --target_qwen_chat_temperature 0 \
  --split_dir "${SPLIT_DIR}" \
  --data_root "${DATA_ROOT}" \
  "${EXTRA_ARGS[@]}" "$@"
