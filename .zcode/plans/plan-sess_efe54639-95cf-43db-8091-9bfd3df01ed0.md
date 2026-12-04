## Context

本机 vLLM 已运行两个 OpenAI 兼容端点（无 API key）：

| 角色 | served model 名 | Base URL | 规格 |
|---|---|---|---|
| optimizer / reflection | `qwen3.5-9b` | `http://127.0.0.1:8001/v1` | TP=4，max-model-len 256000 |
| target / task | `qwen3.5-4b` | `http://127.0.0.1:8002/v1` | TP=2，max-model-len 256000 |

现有 `small-model/` 复现入口全部指向 Featherless（`https://api.featherless.ai/v1`），模型名是 HuggingFace id（`Qwen/Qwen3.5-9B`）。目标：**不改上游 `skillopt/`、`gepa/` 一行代码**，新增本地运行入口，默认按 README 分工（4B target + 9B optimizer/reflection），同时允许用环境变量把两个角色都指向 9B。Featherless 原有入口保持不动。

## Changes

1. **新增 `small-model/skillopt/run_skillopt_local.sh`**
   - 默认 `OPTIMIZER_MODEL=qwen3.5-9b` + `OPTIMIZER_BASE_URL=http://127.0.0.1:8001/v1`，`TARGET_MODEL=qwen3.5-4b` + `TARGET_BASE_URL=http://127.0.0.1:8002/v1`；全部可用环境变量覆盖。
   - 复用现有 Featherless 启动器的结构：`qwen_chat` 后端、thinking disabled、temperature 0、`--smoke`（train_size 8 / 1 epoch）、SpreadsheetBench 数据预检。
   - 本地服务未设 `--api-key`，默认不传 key；如需要可设 `LOCAL_API_KEY`。
   - 传独立的 `--optimizer_qwen_chat_base_url` / `--target_qwen_chat_base_url`，解决两个端点不是同一个 URL 的问题。

2. **新增 `small-model/gepa/run_gepa_aime_local.py`**
   - 默认 `task=qwen3.5-4b@8002`、`reflection=qwen3.5-9b@8001`；新增 `--task-base-url`、`--reflection-base-url`、`--run-dir` 等参数。
   - 保留现有驱动的关键处理：清 `NO_PROXY` 里的 IPv6 项，并额外确保 `127.0.0.1,localhost` 直连；`extra_body={"chat_template_kwargs":{"enable_thinking":False}}`；LiteLLM 用占位 key `EMPTY`（vLLM 不校验）。
   - `run_dir` 默认 `runs/gepa_aime_local`；自动把 `../gepa/src` 加入 `sys.path`，同时仍支持已安装的 `gepa`。

3. **新增两个冒烟脚本**
   - `small-model/smoke/local_endpoint_smoke.py`：纯标准库，对 8001/8002 逐个检查 `/v1/models` 并发送一次 `chat/completions`（thinking 关闭），要求返回 `OK`。
   - `small-model/smoke/skillopt_local_backend_smoke.py`：直接调用 SkillOpt 的 `qwen_chat` 后端验证 target 与 optimizer 两个角色；用本机 `/home/sujunhang/envs/vllm/bin/python` 运行（该环境已有 `openai` 依赖）。

4. **文档**
   - `small-model/README.md`：新增“本地 vLLM”一节（端点表、模型名必须是 served-model-name、无 key、只接 9B 的覆盖写法、三个运行命令）；更新“共同约定”和“已验证/未验证”状态。
   - 新增 `small-model/.env.local.example`，列出可覆盖的本地端点/模型变量。
   - 不修改 `skillopt/`、`gepa/` 上游仓库。

## Verification

- `curl` 检查两个端点的 `/v1/models`，并用 `curl` 发一次 `chat/completions`，确认 `qwen3.5-4b` / `qwen3.5-9b` 在关闭 thinking 后干净返回 `OK`。
- `python3 small-model/smoke/local_endpoint_smoke.py` → 两个端点均通过。
- `/home/sujunhang/envs/vllm/bin/python small-model/smoke/skillopt_local_backend_smoke.py` → `qwen_chat` 后端两个角色均通过。
- `bash -n run_skillopt_local.sh`、`python3 -m py_compile` 两个新 Python 文件、`python3 run_gepa_aime_local.py --help` 做静态/参数校验。
- 说明验证边界：SkillOpt 完整训练仍缺 `spreadsheetbench_verified_400` 物化数据；GEPA 完整小预算运行需要重建 `.venv-gepa`（当前仓库不含 venv，本次不额外安装）；这两项会在 README 中如实标注，不声称已跑通。