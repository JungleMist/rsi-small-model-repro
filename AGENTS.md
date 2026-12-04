# AGENTS.md — rsi-small-model-repro 工作区

小模型 RSI 复现工作区:用本地 vLLM 上的 Qwen3.5-4B/9B 通过 OpenAI 兼容协议复现两个
上游 RSI 项目(SkillOpt、GEPA)。打包说明见 `MANIFEST.txt`,操作手册见
`small-model/README.md`(含已验证/未验证记录,动任何东西前先读)。

## 目录与铁律

```
skillopt/   microsoft/SkillOpt 上游子模块
gepa/       gepa-ai/gepa 上游子模块(自带上游 AGENTS.md/CLAUDE.md)
small-model/ 复现配置:启动脚本、物化脚本、冒烟脚本、.venv-skillopt(唯一应改动的地方)
runs/       GEPA 冒烟运行记录
```

**上游仓库 `skillopt/`、`gepa/` 保持零改动**——所有复现代码、配置、修复都放在
`small-model/`,通过 CLI 参数 + 环境变量使用上游。`skillopt/data/` 下物化的数据
目录和 `skillopt/outputs/` 运行产物例外(是新增,不是改上游文件)。

## Python 与网络

- 系统 python(conda base,3.14)缺依赖;SkillOpt 用
  `small-model/.venv-skillopt/bin/python`,GEPA 用
  `small-model/.venv-gepa/bin/python`(3.12;litellm+datasets,2026-11-23 建)。
  `/home/sujunhang/envs/vllm/bin/python` 只用于需要 openai 客户端的 vLLM 冒烟。
- huggingface.co 直连被重置,下载用 hf-mirror.com(例:
  `https://hf-mirror.com/datasets/<repo>/resolve/<rev>/<file>`);PyPI 可直连。
- 本地 vLLM:9B `http://127.0.0.1:8001/v1`、4B `http://127.0.0.1:8002/v1`,
  均无 api-key;模型名是 served-model-name(`qwen3.5-9b`/`qwen3.5-4b`),
  不是 HuggingFace id。8002 有时没起,用 9B 双角色兜底。

## SpreadsheetBench 数据(已物化,勿重复下载)

- `skillopt/data/spreadsheetbench_verified_400/`:HF `KAKA22/SpreadsheetBench` 的
  verified_400 tar 包解压物(SHA256 已校验;tar 包留在 `data/_download_scratch/`)。
- `skillopt/data/spreadsheetbench_split/`:论文 80/40/280 split(全字段 item);
  `..._split_smoke8/`:冒烟用 8 条训练集 split。
- 重建/变更:`small-model/skillopt/materialize_spreadsheetbench.py`
  (`--smoke_8` 生成冒烟 split;含上游 golden 文件名笔误 42930 的显式修复)。
- 验证:`PYTHONPATH=../skillopt .venv-skillopt/bin/python smoke/verify_spreadsheetbench_data.py`。

## 常用命令(在 small-model/ 下)

```bash
# SkillOpt 冒烟(两个角色都走 9B,8002 不可用时的兜底形态)
PYTHON=$PWD/.venv-skillopt/bin/python TARGET_MODEL=qwen3.5-9b \
  TARGET_BASE_URL=http://127.0.0.1:8001/v1 bash skillopt/run_skillopt_local.sh --smoke

# 正式训练(默认 4B target @8002 + 9B optimizer @8001, train_size 80)
PYTHON=$PWD/.venv-skillopt/bin/python bash skillopt/run_skillopt_local.sh

# GEPA 冒烟(4B task @8002 + 9B reflection @8001;GEPA 本体走 ../gepa/src)
.venv-gepa/bin/python gepa/run_gepa_aime_local.py --max-metric-calls 30

# GEPA 完整复现(双 9B、AIME 全量 45/45、150 calls;约 27 min)
.venv-gepa/bin/python gepa/run_gepa_aime_local.py \
  --task-model qwen3.5-9b --task-base-url http://127.0.0.1:8001/v1 \
  --train-size 45 --val-size 45 --max-metric-calls 150 \
  --run-dir "$PWD/../runs/gepa_aime_local_dual9b_full"

# GEPA 完整复现(4B task + 9B reflection、45/45、150 calls;约 50 min)
.venv-gepa/bin/python gepa/run_gepa_aime_local.py \
  --task-model qwen3.5-4b --task-base-url http://127.0.0.1:8002/v1 \
  --train-size 45 --val-size 45 --max-metric-calls 150 \
  --run-dir "$PWD/../runs/gepa_aime_local_4b9b_full"
```

## 已知坑(都是实测踩过的)

- `PYTHON` 环境变量必须指向 venv,启动脚本默认用 `python`(系统 python,缺依赖)。
- 模型名不能走 `train.py` CLI(没有 `--*_qwen_chat_model` 参数),只能走
  `{OPTIMIZER,TARGET}_QWEN_CHAT_MODEL` 环境变量;qwen_chat 后端必须
  `THINKING_MODE=disabled`,否则 Qwen3 先吐思考文本。
- trainer 硬约束 `train_size` == 训练集大小;`--limit` 对 spreadsheetbench 适配器
  无效。冒烟 = `--smoke`(自动用 smoke8 split)。
- 配置里 `sel_env_num/test_env_num: 0` 语义是"全量评测"不是"跳过";想快评测要
  显式传 `--sel_env_num N --test_env_num N`。
- GEPA 驱动默认 `HF_ENDPOINT=hf-mirror.com` 拉 AIME 数据集(首次约 50s,之后走
  `~/.cache/huggingface/datasets`);`run_dir` 锚定工作区 `runs/gepa_aime_local`;
  启动先预检两个端点,8002 没起或模型名写错会立即退出。
- GEPA 任务模型输出上限默认 8192。旧默认 2048 会把 AIME 解法截断
  (`finish_reason='length'`),此时分数不可信;4B 偶尔会写满上限,单次任务可能 1-4 min。
- GEPA 驱动不能把 `LM` 实例直接当 `task_lm` 传:上游 `DefaultAdapter` 只对
  字符串 model 走 `batch_complete`,否则逐条串行(10 条验证集一次只跑 1 个请求)。
  驱动已用 `_ParallelDefaultAdapter` + `adapter=` 并发,`--max-workers` 默认 8。
- GEPA 全量已跑通两组(45 题 held-out、150 calls):双 9B baseline 0.3111 → 0.4444
  (+13.3pp,27 min);4B task + 9B reflection 0.3333 → 0.5111(+17.8pp,50 min)。
  9B task 格式更稳、截断更少;4B 组提升更大,但主要是 9B 反思把输出格式
  (`### <answer>`、补零示例)补进了 prompt——评测器对格式极敏感。
  9B 反思仍会把某道训练题的细节和答案写进新 prompt,属于过拟合。
- 密钥只存 `small-model/.env`(唯一位置,权限 600);运行/调试脚本一律禁止读取或
  自动加载 `.env`,只认已 export 的 `FEATHERLESS_API_KEY`;agent 也不得 cat/grep/
  打印 `.env` 内容。
- `.zcode/plans/` 有本工作区的历史规划文档,可作上下文。

## Git 同步

用 `git submodule update --init --recursive` 恢复父仓库记录的上游版本。用 `git submodule foreach 'git fetch origin'` 刷新上游引用。升级复现基线后，在父仓库提交新的子模块指针。
