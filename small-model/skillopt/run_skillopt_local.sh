#!/usr/bin/env bash
# SkillOpt 本地 vLLM 启动器（OpenAI 兼容，默认无 API key）
#
# 与 run_skillopt_featherless.sh 相同：不改上游仓库一行代码，只通过 CLI
# 参数 + 环境变量使用内置 qwen_chat 后端。区别是 optimizer 和 target 可以
# 指向两个不同的本地端点，模型名使用 vLLM 的 --served-model-name。
#
# 默认分工（可按需覆盖）：
#   optimizer : qwen3.5-9b  @ http://127.0.0.1:8001/v1
#   target    : qwen3.5-4b  @ http://127.0.0.1:8002/v1
#
# 只接 9B（两个角色都用 8001）：
#   TARGET_MODEL=qwen3.5-9b TARGET_BASE_URL=http://127.0.0.1:8001/v1 \
#     bash run_skillopt_local.sh --smoke
#
# 为什么是 qwen_chat 而不是 openai_compatible：见 run_skillopt_featherless.sh
# 与 README——qwen_chat 会发 chat_template_kwargs 关掉 Qwen3 的 thinking，
# 同样是 OpenAI 兼容协议，可配任意 base_url。
#
# 用法：
#   bash run_skillopt_local.sh --smoke   # train_size 8，1 epoch
#   bash run_skillopt_local.sh           # configs/spreadsheetbench/default.yaml
#
# 可覆盖：OPTIMIZER_MODEL / OPTIMIZER_BASE_URL / TARGET_MODEL /
#         TARGET_BASE_URL / LOCAL_API_KEY / TRAIN_SIZE / NUM_EPOCHS /
#         CONFIG / PYTHON
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../../skillopt" && pwd)"

# --- 本地端点与模型（必须是 vLLM --served-model-name，不是 HuggingFace id） ---
OPTIMIZER_MODEL="${OPTIMIZER_MODEL:-qwen3.5-9b}"
OPTIMIZER_BASE_URL="${OPTIMIZER_BASE_URL:-http://127.0.0.1:8001/v1}"
TARGET_MODEL="${TARGET_MODEL:-qwen3.5-4b}"
TARGET_BASE_URL="${TARGET_BASE_URL:-http://127.0.0.1:8002/v1}"
LOCAL_API_KEY="${LOCAL_API_KEY:-}"
CONFIG="${CONFIG:-configs/spreadsheetbench/default.yaml}"
PYTHON="${PYTHON:-python}"

# --- 后端配置：CLI 参数 + 环境变量双保险（后端在 import 时读一次环境变量） ---
export OPTIMIZER_BACKEND=qwen_chat
export TARGET_BACKEND=qwen_chat
export QWEN_CHAT_THINKING_MODE=disabled
export QWEN_CHAT_TEMPERATURE=0
export OPTIMIZER_QWEN_CHAT_BASE_URL="${OPTIMIZER_BASE_URL}"
export OPTIMIZER_QWEN_CHAT_MODEL="${OPTIMIZER_MODEL}"
export OPTIMIZER_QWEN_CHAT_THINKING_MODE=disabled
export OPTIMIZER_QWEN_CHAT_TEMPERATURE=0
export TARGET_QWEN_CHAT_BASE_URL="${TARGET_BASE_URL}"
export TARGET_QWEN_CHAT_MODEL="${TARGET_MODEL}"
export TARGET_QWEN_CHAT_THINKING_MODE=disabled
export TARGET_QWEN_CHAT_TEMPERATURE=0
export PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}"

# 本地 vLLM 默认没有 --api-key；只有显式设置 LOCAL_API_KEY 时才发送
# Authorization，避免把空 key 写进请求。
if [[ -n "${LOCAL_API_KEY}" ]]; then
  export QWEN_CHAT_API_KEY="${LOCAL_API_KEY}"
  export OPTIMIZER_QWEN_CHAT_API_KEY="${LOCAL_API_KEY}"
  export TARGET_QWEN_CHAT_API_KEY="${LOCAL_API_KEY}"
fi

# 避免系统代理把 127.0.0.1 的请求带走（只改本进程环境变量）。
NO_PROXY="${NO_PROXY:-},127.0.0.1,localhost"
export NO_PROXY="${NO_PROXY#,}"
export no_proxy="${NO_PROXY}"

# --- 数据检查：仓库只带 ID 清单，SpreadsheetBench 需先按 data/README.md 物化 ---
# --smoke 时 trainer 要求 train_size 与训练集严格相等，全量 split(80 条)配
# --train_size 8 会直接报错；默认改用 materialize_spreadsheetbench.py --smoke_8
# 生成的 8 条训练集专用 split（显式设置 SPLIT_DIR 仍可覆盖）。
if [[ "${1:-}" == "--smoke" && -z "${SPLIT_DIR:-}" ]]; then
  SPLIT_DIR="${REPO_ROOT}/data/spreadsheetbench_split_smoke8"
fi
SPLIT_DIR="${SPLIT_DIR:-${REPO_ROOT}/data/spreadsheetbench_split}"
DATA_ROOT="${DATA_ROOT:-${REPO_ROOT}/data/spreadsheetbench_verified_400}"
if [[ "${1:-}" == "--smoke" && ! -d "${SPLIT_DIR}/train" ]]; then
  echo "提示：${SPLIT_DIR} 不存在，先运行 materialize_spreadsheetbench.py --smoke_8 生成。" >&2
fi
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

ARGS=(
  --config "${CONFIG}"
  --optimizer_backend qwen_chat
  --target_backend qwen_chat
  --optimizer_model "${OPTIMIZER_MODEL}"
  --target_model "${TARGET_MODEL}"
  --optimizer_qwen_chat_base_url "${OPTIMIZER_BASE_URL}"
  # 模型名不传 CLI（train.py 无 *_qwen_chat_model 参数），走上面 export 的
  # OPTIMIZER_QWEN_CHAT_MODEL / TARGET_QWEN_CHAT_MODEL 环境变量。
  --optimizer_qwen_chat_thinking_mode disabled
  --optimizer_qwen_chat_temperature 0
  --target_qwen_chat_base_url "${TARGET_BASE_URL}"
  --target_qwen_chat_thinking_mode disabled
  --target_qwen_chat_temperature 0
  --split_dir "${SPLIT_DIR}"
  --data_root "${DATA_ROOT}"
)
if [[ -n "${LOCAL_API_KEY}" ]]; then
  ARGS+=(--optimizer_qwen_chat_api_key "${LOCAL_API_KEY}"
         --target_qwen_chat_api_key "${LOCAL_API_KEY}")
fi

echo "SkillOpt 本地 vLLM 复现"
echo "  optimizer: ${OPTIMIZER_MODEL} @ ${OPTIMIZER_BASE_URL}"
echo "  target:    ${TARGET_MODEL} @ ${TARGET_BASE_URL}"
echo "  config: ${CONFIG}"

cd "${REPO_ROOT}"
"${PYTHON}" scripts/train.py "${ARGS[@]}" "${EXTRA_ARGS[@]}" "$@"
