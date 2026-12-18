# 小模型复现：SkillOpt + GEPA（OpenAI 兼容 API）

2026-11-21 从 12 个开源 RSI 项目里核实筛选出的两个复现目标。结论先行：**两个项目都不需要改一行上游代码**——SkillOpt 内置 `qwen_chat` 后端（OpenAI 兼容协议、可配任意 base_url，还能关 thinking），GEPA 走 LiteLLM、模型就是字符串。所谓"最小改动"在这里等于"只改配置"。

## 两个项目是什么

| 项目 | 仓库（已克隆到 `../`） | 许可 | RSI 范式 | 论文已验证的小模型 |
|---|---|---|---|---|
| **SkillOpt** | `../skillopt`（microsoft/SkillOpt，NeurIPS 2026 Spotlight） | MIT | 冻结模型 + 严格留出集门，优化技能文件 `best_skill.md` | Qwen3.5-4B（7 个目标模型之一）；本机冒烟已通 4B+9B |
| **GEPA** | `../gepa`（gepa-ai/gepa，ICLR 2026 Oral） | MIT | 反思式文本进化 + Pareto 前沿，可进化任意文本产物 | 官方 FAQ：Qwen3-4B 可做 reflection_lm |

选这两个的理由：代表性（SkillOpt 是非训练 RSI 最干净的范式、直接覆盖 SpreadsheetBench/OfficeQA；GEPA 是通用性最强的文本进化库）× 换模型成本（都是纯配置）。DGM 代表性更强但仓库是 5 次提交的静态发布、跑起来要 Docker + 全套数据集；FunSearch 仓库里根本没有 LLM；Red Queen、POLARIS 没有官方开源代码。

## 共同约定

- 端点：原有 Featherless 路径为 `https://api.featherless.ai/v1`（OpenAI 兼容）；本机另有两个 vLLM 本地端点，见下一节。
- 密钥：真实 Featherless key 只存放在 `small-model/.env`（唯一位置，权限 600）；运行/调试脚本禁止读取或自动加载 `.env`，只认 shell 中已导出的 `FEATHERLESS_API_KEY`。运行前由操作者手动 export（可从 `.env` 复制）。本地 vLLM 默认无 key。
- 默认模型：Featherless 路径的目标/任务模型 **Qwen3.5-4B**、优化/反思模型 **Qwen3.5-9B**；本地路径默认同样的 4B/9B 分工。27B 可选，但注意下面的思考模式问题。
- 上游仓库保持原样（`../skillopt`、`../gepa` 零改动），所有复现配置都在本目录。

## 本地 vLLM（qwen3.5-9b / qwen3.5-4b）

本机已用 vLLM 起两个 OpenAI 兼容端点（未设 `--api-key`）：

| 角色 | served model 名 | Base URL | 规格 |
|---|---|---|---|
| target / task | `qwen3.5-4b` | `http://127.0.0.1:8002/v1` | TP=2，max-model-len 256000 |
| optimizer / reflection | `qwen3.5-9b` | `http://127.0.0.1:8001/v1` | TP=4，max-model-len 256000 |

入口（都不改上游 `../skillopt`、`../gepa`）：

```bash
# 只验端点：GET /v1/models + 一次 chat（thinking 关闭）
python3 smoke/local_endpoint_smoke.py

# 直接验证 SkillOpt 的 qwen_chat 后端（用带 openai 依赖的 vLLM 环境）
/home/sujunhang/envs/vllm/bin/python smoke/skillopt_local_backend_smoke.py

# SkillOpt 本地训练入口（仍需先物化 SpreadsheetBench 数据）
bash skillopt/run_skillopt_local.sh --smoke
bash skillopt/run_skillopt_local.sh

# GEPA 本地驱动（先用 uv 建 .venv-gepa，见第 2 节；GEPA 本体走 ../gepa/src）
.venv-gepa/bin/python gepa/run_gepa_aime_local.py --max-metric-calls 30
```

要点：

- **模型名用 served-model-name**（`qwen3.5-4b` / `qwen3.5-9b`），不是 HuggingFace 的 `Qwen/Qwen3.5-*`，否则 vLLM 返回 404。
- 本地服务没有 `--api-key`，SkillOpt 后端默认不发 `Authorization`；GEPA/LiteLLM 要求非空 key，驱动用占位符 `EMPTY`。
- 两个角色共用 9B（只接 8001）：`TARGET_MODEL=qwen3.5-9b TARGET_BASE_URL=http://127.0.0.1:8001/v1 bash skillopt/run_skillopt_local.sh --smoke`；GEPA 传 `--task-model qwen3.5-9b --task-base-url http://127.0.0.1:8001/v1`。
- 端点/模型都可用环境变量覆盖，完整列表见 `.env.local.example`。
- 本地 `max-model-len` 是 256000，Featherless 的 32k 截断问题不存在；但 vLLM 是 `--max-num-seqs 8`，SkillOpt 默认 `workers: 24` 会排队，首跑仍建议 `--smoke`。
- Featherless 原有入口 `skillopt/run_skillopt_featherless.sh`、`gepa/run_gepa_aime_featherless.py` 保持不动。

## 1. SkillOpt

入口（Featherless）：`skillopt/run_skillopt_featherless.sh`，环境变量模板见 `skillopt/.env.example`。

入口（本地 vLLM）：`skillopt/run_skillopt_local.sh`，默认 4B target + 9B optimizer，见上文“本地 vLLM”。

```bash
export FEATHERLESS_API_KEY='你的 key'   # 从 small-model/.env 复制后 export；脚本不读 .env
# 冒烟：8 条训练、1 个 epoch
bash skillopt/run_skillopt_featherless.sh --smoke
# 正式：默认配置（train_size 80，见 configs/spreadsheetbench/default.yaml）
bash skillopt/run_skillopt_featherless.sh
```

它实际做的是（不改代码，只传参）：

```bash
python scripts/train.py --config configs/spreadsheetbench/default.yaml \
  --optimizer_backend qwen_chat --target_backend qwen_chat \
  --optimizer_model Qwen/Qwen3.5-9B --target_model Qwen/Qwen3.5-4B \
  --optimizer_qwen_chat_base_url https://api.featherless.ai/v1 \
  --optimizer_qwen_chat_api_key "$FEATHERLESS_API_KEY" \
  --optimizer_qwen_chat_thinking_mode disabled --optimizer_qwen_chat_temperature 0 \
  --target_qwen_chat_base_url https://api.featherless.ai/v1 \
  --target_qwen_chat_api_key "$FEATHERLESS_API_KEY" \
  --target_qwen_chat_thinking_mode disabled --target_qwen_chat_temperature 0
```

并同时设置同名环境变量（`OPTIMIZER_QWEN_CHAT_MODEL` 等）做双保险，因为后端配置在 import 时就从环境变量读了一次。

**为什么是 qwen_chat 而不是 openai_compatible**（2026-11-21 冒烟实测）：Qwen3 的 chat template 默认开 thinking，`openai_compatible` 后端不发 `chat_template_kwargs`，4B 的回复先吐了一段 "Thinking Process..." 再答题（32 个输出 token 全被思考烧掉）；`qwen_chat` 后端支持 `THINKING_MODE=disabled`，会发 `chat_template_kwargs: {"enable_thinking": false}`，之后 4B/9B 都干净返回 `OK`。两个后端都是 OpenAI 兼容协议、都可配任意 base_url，换后端名就是全部改动。

**数据准备（必须先做，仓库不带数据）**：仓库 `data/` 里只有 ID 清单，不是可跑的数据。SpreadsheetBench 需下载 `KAKA22/SpreadsheetBench` 的 `spreadsheetbench_verified_400.tar.gz`，解到 `../skillopt/data/spreadsheetbench_verified_400`，再按 `../skillopt/data/README.md` 物化到 `data/spreadsheetbench_split`，脚本会先检查这两个目录，缺了就报错退出。**2026-11-23 已完成**：tar 包经 hf-mirror 下载并过 SHA256 校验，物化用 `skillopt/materialize_spreadsheetbench.py`（含上游 golden 文件名笔误 42930 的显式修复），链路验证见 `smoke/verify_spreadsheetbench_data.py` 全通过。想先跑通流程不想等表格数据的话，SearchQA 有现成物化脚本（`python scripts/materialize_searchqa.py`，需 `pip install 'skillopt[searchqa]'`），改 `--config configs/searchqa/default.yaml` 即可。

## 2. GEPA

入口（Featherless）：`gepa/run_gepa_aime_featherless.py`（AIME 数学题 system prompt 优化，README 的官方示例改成小模型版）。

入口（本地 vLLM）：`gepa/run_gepa_aime_local.py`，默认 task=4B@8002、reflection=9B@8001。

```bash
export FEATHERLESS_API_KEY='你的 key'   # 从 small-model/.env 复制后 export；脚本不读 .env
# .venv-gepa 与本地路径共用（见下）；GEPA 本体同样走 ../gepa/src
.venv-gepa/bin/python gepa/run_gepa_aime_featherless.py --max-metric-calls 30   # 冒烟，默认 30
```

本地 vLLM 对应命令（无需 API key）——先建 `.venv-gepa`（2026-11-23 实测，
Python 3.12；GEPA 本体不装包，驱动会自己把 `../gepa/src` 插到 `sys.path` 前面，
保证跑的就是克隆的上游 0.1.4 代码）：

```bash
cd small-model
uv venv --python 3.12 .venv-gepa
uv pip install --python .venv-gepa/bin/python \
  "litellm>=1.83.0,!=1.92.0,!=1.92.1,!=1.93.0,!=1.93.1,!=1.94.0,!=1.94.1,!=1.95.0" \
  "tenacity>=8.0.0" "tqdm>=4.66" "cloudpickle>=3.0.0" "datasets>=2.14.6"

# 冒烟（默认 30 次 metric call、train 20 / val 10、4B task + 9B reflection）
.venv-gepa/bin/python gepa/run_gepa_aime_local.py --max-metric-calls 30

# 完整复现（双 9B、AIME 全量 train 45 / val 45、官方 quick-start 的 150 次预算）
.venv-gepa/bin/python gepa/run_gepa_aime_local.py \
  --task-model qwen3.5-9b --task-base-url http://127.0.0.1:8001/v1 \
  --reflection-model qwen3.5-9b --reflection-base-url http://127.0.0.1:8001/v1 \
  --train-size 45 --val-size 45 --max-metric-calls 150 \
  --run-dir "$PWD/../runs/gepa_aime_local_dual9b_full"

# 完整复现（4B task + 9B reflection、AIME 全量 45/45、150 calls；约 50 min）
.venv-gepa/bin/python gepa/run_gepa_aime_local.py \
  --task-model qwen3.5-4b --task-base-url http://127.0.0.1:8002/v1 \
  --train-size 45 --val-size 45 --max-metric-calls 150 \
  --run-dir "$PWD/../runs/gepa_aime_local_4b9b_full"
```

本地驱动额外做了这些事（都是 2026-11-23 冒烟时补的环境适配）：

- **HF 镜像**：`gepa.examples.aime.init_dataset()` 用 `datasets` 拉
  `AI-MO/aimo-validation-aime` 与 `MathArena/aime_2025`，而本机 huggingface.co
  直连被重置；驱动默认 `HF_ENDPOINT=https://hf-mirror.com`（`--hf-endpoint`
  可覆盖），首次下载后缓存在 `~/.cache/huggingface/datasets`。
- **run_dir 锚定工作区**：默认 `<工作区>/runs/gepa_aime_local`（绝对路径），
  不随当前目录变化；此前是相对路径，从 `small-model/` 启动会把产物落到
  `small-model/runs/`。
- **启动预检**：先 `GET /models` 核对 served-model-name，再各发一次 16-token
  chat（关 thinking）。8002 没起或模型名写错会立刻报错退出，不再等 LiteLLM
  重试 3 次后抛不透明异常。
- **放宽输出上限**：`--task-max-tokens` / `--reflection-max-tokens` 默认都是
  8192。2026-11-21 的 Featherless 冒烟用 2048，stderr 里每条任务都是
  `finish_reason='length'`——AIME 解法在 2048 处被截断，分数已不可信。本地
  vLLM 上下文 256k，放宽没有费用代价。
- **task 侧保持 thinking 关闭**：2026-11-23 实测，4B 开 thinking 时单题烧满
  8192 token 后 `finish_reason='length'`，且最终 content 为空（全在思考通道）；
  关 thinking 后至少能输出正文。注意 4B 仍会在部分 AIME 难题上写满 8192 被截断，
  这是小模型本身的极限，不是驱动问题。
- **并发评测（性能坑，已修）**：上游 `DefaultAdapter` 只有在 `task_lm` 是
  **字符串**时才走 `LM.batch_complete`；传显式 `LM` 实例（为了 base_url /
  extra_body 关 thinking 只能这么传）会退化成 `[model_fn(messages) ...]` 的
  逐条串行调用——10 条验证集会一次只有 1 个请求在跑。驱动现在用一个三行子类
  补上 `self._lm` 并传 `adapter=`，`--max-workers` 默认 8（对齐 vLLM 的
  `--max-num-seqs`）。改完后同样 3 条验证集在 vLLM 侧是 3 个并发请求。
- **Featherless 驱动同步修了三处**（2026-11-23；本机没有 key，未重新实跑）：
  `run_dir` 锚定工作区 `runs/gepa_aime_featherless`；task/reflection 输出上限
  从 2048/4096 提到 8192（`--task-max-tokens`/`--reflection-max-tokens` 可调）；
  同样改用 `adapter=` 避免逐条串行评测。

它实际做的是：建两个显式 `LM` 实例——`LM("openai/Qwen/Qwen3.5-4B", api_base=..., api_key=..., extra_body={"chat_template_kwargs": {"enable_thinking": False}})`，`api_base`/`api_key` 直传给 `litellm.completion`，`extra_body` 关 thinking；同时也设 `OPENAI_API_BASE`/`OPENAI_API_KEY` 环境变量做双保险。`reflection_lm` 直接传给 `gepa.optimize`；task 侧则包成 `_ParallelDefaultAdapter`（`LM.batch_complete` 并发）并以 `adapter=` 传入——直接传 `task_lm=LM(...)` 会让上游退化成逐条串行评测。

## 注意事项（先读再跑）

- **思考模式（已实测，不只是推测）**：Qwen3 的 chat template 默认开 thinking——冒烟时 4B 在没关 thinking 的情况下先吐 "Thinking Process..." 再答题。SkillOpt 侧已解决：`qwen_chat` 后端 + `THINKING_MODE=disabled` 会发 `chat_template_kwargs: {"enable_thinking": false}`，4B/9B 均干净返回。GEPA 侧注意：LiteLLM 调用默认不传这个字段，27B 做 reflection 时可能带思考过程；首跑建议用 4B/9B，需要 27B 时先小预算验证。脚本默认就是 4B + 9B。
- **上下文（Featherless 32k / 本地 256k）**：Featherless 的 Qwen3.5 上下文上限是 32,768 tokens。SkillOpt 的 SpreadsheetBench 提示很长（`max_completion_tokens: 16384`），注意截断；后端 `max_tokens` 默认 8000，可用 `QWEN_CHAT_MAX_TOKENS` 或按角色的 `OPTIMIZER_QWEN_CHAT_MAX_TOKENS` / `TARGET_QWEN_CHAT_MAX_TOKENS` 调。本地 vLLM 的 `max-model-len` 是 256000，不存在这个截断问题。
- **费用**：Featherless 2026-11-12 价目，4B $0.10/$0.20、9B $0.17/$0.25、27B $0.30/$2.40 每百万 tokens（输入/输出）。SkillOpt 默认 `workers: 24` 并发不小，首跑务必用 `--smoke`。
- **密钥**：Featherless 密钥统一存放在 `small-model/.env`（唯一位置，权限 600）。运行/调试脚本禁止读取或自动加载 `.env`，只认 shell 中已导出的 `FEATHERLESS_API_KEY`；运行前请手动 export（可从 `.env` 复制）。

## 已验证 / 未验证（诚实说明）

- ✅ 已验证（2026-11-22，本机）：本地 vLLM 端点 `qwen3.5-9b`（8001）与 `qwen3.5-4b`（8002）在关闭 thinking 后均返回 `OK`；`smoke/local_endpoint_smoke.py` 2/2 通过；`smoke/skillopt_local_backend_smoke.py` 用 SkillOpt 的 `qwen_chat` 后端直连 target/optimizer 两个角色均通过（各 28 输入 / 2 输出 token）。
- ✅ 已跑通（2026-11-23，本地 vLLM）：**GEPA AIME 冒烟**——`.venv-gepa/bin/python gepa/run_gepa_aime_local.py --max-metric-calls 30`，4B task @8002 + 9B reflection @8001，train 20 / val 10。退出码 0，wall ≈ 20 min；30 次 metric call，task 14.5k 输入 / 202.5k 输出 token，reflection 103.1k 输入 / 3.3k 输出。基线 val **0.20**（10 题对 2 题）；4 轮反思各提出一个候选（都是把某道具体题的解法细节追加到种子 prompt 后面），minibatch 得分 0.0 / 2.0 / 0.0 / 0.0 对父代 0.0 / 2.0 / 1.0 / 0.0，均无严格提升被拒，最终 best 仍是种子 prompt（0.20）。产物在 `runs/gepa_aime_local/`（`run_log.txt`、`run_log.json`、`candidates.json`、`gepa_state.bin`、`generated_best_outputs_valset/`），过程日志 `runs/gepa_aime_local_smoke_20261123_224927.log`。结论：数据加载、并发评测、反思、Pareto/接受逻辑、落盘全部走通；9B 在单题反馈上过拟合、4B 输出质量有限，小预算下没找到更优 prompt，与 2026-11-21 Featherless 冒烟一致。
- ✅ 已跑通（2026-11-24，本地 vLLM，双 9B）：**GEPA AIME 完整复现**——task 与 reflection 都用 `qwen3.5-9b` @8001，AIME 全量（train 45 / val 45），`--max-metric-calls 150`。退出码 0，wall ≈ 27 min；基线 val **0.3111**（14/45）→ 候选 1（约 3.0k 字符的通用数学策略）val 0.3556（16/45）→ 候选 2（约 5.4k 字符）val **0.4444**（20/45，较基线 **+13.3pp**）；第 3 轮候选 minibatch 0.0 < 1.0 被拒，预算用尽结束。task 144.4k 输入 / 777.8k 输出 token，reflection 52.1k 输入 / 4.0k 输出。产物 `runs/gepa_aime_local_dual9b_full/`，过程日志 `runs/gepa_aime_local_dual9b_full_20261124_081251.log`。注意候选 2 的 prompt 里混入了某道训练题（正十二边形矩形）的完整推导和答案——9B 反思在单题反馈上仍有过拟合；但 val 是训练集之外的 45 题，0.4444 是真实的 held-out 提升。
- ✅ 已跑通（2026-11-24，本地 vLLM，4B task + 9B reflection）：**GEPA AIME 完整复现（默认分工）**——`qwen3.5-4b` @8002 task + `qwen3.5-9b` @8001 reflection，AIME 全量 45/45，`--max-metric-calls 150`。退出码 0，wall ≈ 50 min；基线 val **0.3333**（15/45）→ 候选 1 val 0.4889（22/45）→ 候选 2 val **0.5111**（23/45，较基线 **+17.8pp**）；7 轮中 2 个候选被接受。task 157.3k 输入 / 945.2k 输出 token，reflection 136.1k 输入 / 6.7k 输出；4B 全程 69 次 `finish_reason=length`。产物 `runs/gepa_aime_local_4b9b_full/`，过程日志 `runs/gepa_aime_local_4b9b_full_20261124_171250.log`。观察：9B 反思主要补的是**输出格式**（"final line exactly `### <answer>`"、单数字补零示例），4B 的数学推理没变——提升主要来自评测器终于认得出 `### N`，说明默认 `ContainsAnswerEvaluator` 对格式非常敏感。
- 📊 GEPA 三组对照（AIME val 45 题 held-out，除烟测外均 150 calls）：双 9B 0.3111→0.4444（+13.3pp，27 min）；4B task + 9B reflection 0.3333→0.5111（+17.8pp，50 min）；4B 烟测（20/10、30 calls）0.20→0.20。逐题拆解：val 有 10/45 题 gold 带三位前导零（`### 004`），两个种子都 0/10；4B 组 +17.8pp 里约 +13–16pp 是补零格式修复，非补零题只净增 +2；9B 组 +13.3pp 全部来自非补零题（14/35→20/35）。详细归因、逐题翻盘和优化方向见 [`gepa/GEPA_analysis_dual9b_vs_4b9b_20261124.md`](gepa/GEPA_analysis_dual9b_vs_4b9b_20261124.md)。
- ⚠️ 已知局限（GEPA 本地路径）：① 4B 在部分 AIME 题上会写满 8192 token 被截断（本次 10 条 val 里 4 条），截断的题必然记 0；② 上游默认 `ContainsAnswerEvaluator` 只检查 `### <N>` 子串，答对但格式不符同样记 0——所以 0.20 是"答对且格式对"的下界，不是真实正确率。想更接近真实正确率可以给 `gepa.optimize` 传自定义 `evaluator=`（例如抽取最后一个数字比对），但那会偏离官方 quick-start 的默认评测，README 不擅自改。
- ⚠️ 未复验（Featherless 路径）：`run_gepa_aime_featherless.py` 在 2026-11-23 同步修了 `run_dir` 锚定、8192 输出上限和 `adapter=` 并发，但本机没有 Featherless key，没有重新实跑；2026-11-21 的 30-call 结果来自旧代码（2048 截断 + 串行评测），分数不可信。
- ✅ 已验证（2026-11-21，打包前实跑）：SkillOpt 依赖装好（`.venv-skillopt`，`skillopt[searchqa]`），`train.py --help` 正常；`smoke/skillopt_backend_smoke.py` 跑通——`qwen_chat` 后端直连 Featherless，目标 4B 与优化 9B 各一次，均干净返回 `OK`（各 21 输入 / 1 输出 token）。GEPA 依赖装好（`.venv-gepa`，`gepa[full]`），`run_gepa_aime_featherless.py` 小预算（30 次调用、训练 20 / 验证 10）**完整跑通**：3 轮迭代，最优验证分 0.1（10 题对 1 题），优化后 prompt 与种子相同——小预算 + 4B 做 AIME 没找到更优 prompt 是正常结果，重点是全流程（数据集加载、任务模型、反思模型、Pareto 前沿、落盘 `runs/gepa_aime_featherless/`）都通了。**注：这是旧驱动（2048 截断 + 串行评测）的成绩，0.1 不可作为基线；2026-11-23 已修驱动，但本机无 key 未复跑。**
- ⚠️ 冒烟时发现的两个历史环境问题：① 本机 NO_PROXY 含 IPv6 项（`[::1]`、`[fd8b:...]`），LiteLLM/httpx 解析报 `Invalid port`，当时通过调整代理环境变量解决；② Qwen3 默认开 thinking，GEPA 侧用显式 `LM(..., extra_body={"chat_template_kwargs": {"enable_thinking": False}})` 关掉。旧驱动 2048 的 `max_tokens` 会把 AIME 解法截断（2026-11-21 的分数因此不可信），2026-11-23 已把默认调到 8192；4B 在部分难题上仍会写满截断，见上面的已知局限。
- ✅ 已完成（2026-11-23）：SpreadsheetBench 数据物化——`../skillopt/data/spreadsheetbench_verified_400`（tar 包 SHA256 与 HF LFS 指针一致）与 `../skillopt/data/spreadsheetbench_split`（80/40/280，论文 ID 清单 join dataset.json）就绪；`.venv-skillopt` 已按 README 重建（核心依赖）；`smoke/verify_spreadsheetbench_data.py` 用 SkillOpt 自身的 dataloader/_find_test_cases/compare_workbooks 验证全部通过。
- ✅ 已跑通（2026-11-23，本地 vLLM）：**SkillOpt 完整训练循环冒烟**——两个角色都走 9B@8001（`TARGET_MODEL=qwen3.5-9b TARGET_BASE_URL=http://127.0.0.1:8001/v1 bash skillopt/run_skillopt_local.sh --smoke`），退出码 0，wall ≈ 85 min、1368 次调用、6.18M tokens。全流程：40 条 val 基线（初始技能 hard 0.20）→ 8 条 train rollout（hard 0.25）→ 9B 反思产出 2 个补丁（合并单元格写入、删行倒序遍历，全应用）→ 候选技能 val 0.30 过门（accept 1/reject 0）→ 280 条 test 全量评测（init 0.2821 vs best 0.2714，1 步 8 条训练量下属噪声级波动）→ `best_skill.md` 等产物落盘 `../skillopt/outputs/skillopt_spreadsheetbench_qwen3.5-9b_20261123_115944/`。注意：`sel/test_env_num: 0` 语义是"全量"，冒烟也会跑完整 40+280 评测；想更快可追加 `--sel_env_num 8 --test_env_num 8`。
- ⚠️ 修了两个驱动 bug（2026-11-23 冒烟时发现）：① 两个 run 脚本传了 `train.py` 不存在的 `--*_qwen_chat_model` 参数（模型名只从 `{ROLE}_QWEN_CHAT_MODEL` 环境变量读），已删；② `--smoke` 的 `--train_size 8` 与 trainer「train_size 必须等于训练集大小」约束冲突且 `--limit` 对 spreadsheetbench 适配器无效，物化脚本新增 `--smoke_8`（生成 `spreadsheetbench_split_smoke8`，train 取论文 split 前 8 条），驱动在 `--smoke` 时自动使用。
- ✅ 已跑通（2026-11-23 → 11-24，本地 vLLM）：**SkillOpt 完整复现（9B 双角色、默认论文配置）**——`TARGET_MODEL=qwen3.5-9b TARGET_BASE_URL=…8001/v1 bash skillopt/run_skillopt_local.sh`（无 `--smoke`：80 条训练集、4 epochs、8 步），`nohup + setsid` 脱离会话运行，退出码 0，wall=19906s（≈5.5h）、4701 次调用、35.66M tokens。**结果（280 条 test，hard）：初始技能 0.2571 → best-on-val(step 1) 0.2750 → final skill 0.3107（+5.4pt，+21% 相对提升）**；分类别 cell_level 0.2604 / sheet_level 0.4302。门轨迹：val 基线 0.225，8 步中 2 步接受（step1 候选 0.35、step5 候选 0.30）、6 步被拒（拒绝步技能回滚已验证：v0002==v0003、v0006==v0007）；最终技能源自 `slow_update_epoch_04` 累积（合并单元格写入、删行倒序遍历、"用 Python 算值、别写公式字符串"等具体经验，技能 1598 → 13088 字节）。产物：`../skillopt/outputs/skillopt_spreadsheetbench_qwen3.5-9b_20261123_221451/`（skills/ v0000–v0008、best_skill.md、每步轨迹与补丁、3 份 280 条 test 评测）；训练日志 `../runs/skillopt_local_9b_full_20261123_221450.log`。
- ✅ 已跑通（2026-11-24，本地 vLLM）：**SkillOpt 完整复现（4B target + 9B optimizer，论文小模型分工）**——`PYTHON=…/.venv-skillopt/bin/python bash skillopt/run_skillopt_local.sh`（驱动默认值零覆盖；8002 已恢复并做推理健康检查）。退出码 0，wall=32013s（≈8.9h）、5255 次调用、39.79M tokens。**结果（280 条 test，hard）：初始技能 0.1679 → best-on-val 0.1643 → final 0.1571，test 净变化为负（噪声级）**；val 门：基线 0.175 → step1 候选 0.25（接受，最佳），2/8 步接受。逐任务配对：fail→pass 24、pass→fail 27（净 -3）、无 pass→timeout；task-timeout 17→35 全来自原本就失败的任务（24 workers 打 vLLM 8 并发的排队 + `exec_timeout: 600s`，非能力信号）；只看 eval-mismatch（能力信号）212→196 变好但被超时吃掉。**与 9B 双角色（+5.4pt、超时 1-2 条持平）对照：论文「4B 受益」在本地预算（8 步、9B 优化器、单 seed 单次）下未复现出 test 提升，如实记录差距**——可能需更强优化器（论文用 GPT-5.5 级）、更多步数或多 seed。产物：`../skillopt/outputs/skillopt_spreadsheetbench_qwen3.5-9b_20261124_080411/`（目录名跟 optimizer 模型命名，实际 target 是 4B，见 config.json）；日志 `../runs/skillopt_local_4b9b_full_20261124_080411.log`。
- ✅ 已跑通（2026-12-11，本地 vLLM + Featherless）：**GEPA AIME 完整复现（9B task + DeepSeek reflection）**——`qwen3.5-9b` @8001 做 task、`deepseek-ai/DeepSeek-V4.1-Flash-1017` @Featherless 做 reflection，AIME 全量 45/45、150 calls，退出码 0，wall ≈ 35 min；基线 val **0.3111（14/45）→ 候选1 0.3778 → 候选2 0.4222（19/45，+11.1pp）**；补零 0/10 全程未修，+5 题全部来自非补零（14→19/35）；reflection 50.6k/2.5k token（≈$0.013），task 89.5k/840k。产物 `../runs/gepa_aime_local_9b_deepseek_full/`，日志 `../runs/gepa_aime_local_9b_deepseek_full_20261211.log`。
- ✅ 已跑通（2026-12-11 → 12-12，本地 vLLM + Featherless）：**SkillOpt 完整复现（9B target + DeepSeek optimizer，全量论文配置）**——80 train、4 epochs/8 steps、val 40 + test 280 全量，退出码 0，wall=13838s（≈3.84h）、4355 次调用、45.8M tokens。**结果（280 条 test，hard）：初始 0.2821（79/280）→ best/final 0.3750（105/280，+9.3pp，+46/−20，McNemar p=0.0019）**；cell 41/193→59/193（+18），sheet 38/87→46/87（+8）；val 0.225→0.400（step1 0.325、slow e3 0.375、slow e4 最终复核 0.400 提升为 best），accept 2/8；final 技能 20,422 B；optimizer 4.57M/110k token（≈$1.13）；全程零 timeout。产物 `../skillopt/outputs/skillopt_spreadsheetbench_deepseek-ai-DeepSeek-V4.1-Flash-1017_20261211_215712/`，日志 `../runs/skillopt_9b_deepseek_full_20261211.log`。
- ✅ 已跑通（2026-12-13，本地 vLLM + Featherless）：**SkillOpt 无技能基线复现（4B/9B target + DeepSeek optimizer）**——初始技能改为 0 字节 `small-model/skillopt/no_skill.md`（baseline 的 `target_system_prompt` 568 B、无 `## Skill` 段），80 train / 4 epochs / 40 val / 280 test 不变。两个 run 同时跑；为并发把 target 侧改为 workers=8、max_turns=12、exec_timeout=2400s、4B/9B 均 TP=4（优化器调用、训练/评测规模不变，`config.json` 与历史 DeepSeek 臂零非目标差异）。结果（280 test，hard）：4B baseline 59/280=0.2107 → best 70/280=0.2500（+3.9pp，McNemar p=0.169；last skill 73/280=0.2607，p=0.087）；9B baseline 97/280=0.3464 → best 95/280=0.3393（−0.7pp，p=0.899；last 98/280=0.3500）。无技能 baseline 反而高于历史初始技能臂（4B 59 vs 49、9B 97 vs 79；后者 4B 有 16 个 timeout），但从空技能优化的 test 提升远小于初始技能臂（+7.1/+9.3pp，均显著）；9B 的 val 0.40→0.475 没有转化为 test 提升，40 题 val 明显过拟合。产物：`skillopt/outputs/skillopt_spreadsheetbench_qwen3.5-4b_deepseek_noskill_w8_t2400_mt12_tp4_20261213_112532/`、`skillopt/outputs/skillopt_spreadsheetbench_qwen3.5-9b_deepseek_noskill_w8_t2400_mt12_tp4_20261213_112534/`；日志 `runs/skillopt_{4b,9b}_deepseek_noskill_w8_t2400_mt12_tp4_20261213_*.log`；报告与逐题指标 `reports/skillopt_noskill_4b_vs_9b_deepseek_20261213.md`、`reports/skillopt_noskill_metrics_20261213.json`。
- 📊 新增对照分析（固定 DeepSeek 优化器，4B vs 9B）：`reports/deepseek_fixed_optimizer_4b_vs_9b_20261212.md`——SkillOpt 两边 cell 都 +18，sheet 9B +8 vs 4B +2；GEPA 两边净 +5 题、翻转都是 +9/−4，但 4B 的 +5 全来自补零（0→6/10，非补零 16→15/35），9B 的 +5 全来自非补零（补零 0/10，14→19/35）；9B+9B → 9B+DeepSeek 的 test 提升从 +5.4pp（p=0.086）到 +9.3pp（p=0.002）。
- ⚠️ 未验证：SearchQA 物化脚本还没跑；8002 的 4B 端点在 2026-11-21 当日无响应（2026-11-23 已恢复，本次 GEPA 冒烟全程用它做 task 模型）。遇到报错把日志贴给我，我再改。

## 附：调研时发现的知识库勘误

MCE 的仓库地址变了：知识库记的 `github.com/henry-yeh/mce` 已 404，论文 arXiv 版给出的正确地址是 `github.com/metaevo-ai/meta-context-engineering`。已在知识库 `papers.yaml` 更正。
