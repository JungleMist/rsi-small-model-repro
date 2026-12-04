# 大模型 optimizer 对小模型进化的收益：4B task + DeepSeek-V4.1-Flash optimizer

> 注：本报告是 2026-12-04 的独立结果摘要。DeepSeek 臂的逐题轨迹、候选/技能内容与
> task vs optimizer 机制分析，已分别整合进
> `GEPA_analysis_dual9b_vs_4b9b_20261124.md` 与 `skillopt_dual9b_vs_4b9b_analysis.md`；
> 本文保留为跨 benchmark 的速览。

日期：2026-12-04
实验：本地 `qwen3.5-4b` 作 task/target，Featherless `deepseek-ai/DeepSeek-V4.1-Flash-1017`
（763B 级，$0.225/$0.90 每百万输入/输出 token）作 optimizer/reflection，
分别复现 GEPA（AIME prompt 进化）与 SkillOpt（SpreadsheetBench 技能文档进化）。

## 1. 结论先行

- **SkillOpt：大 optimizer 收益明确。** 4B target 的 test hard 从 **0.1750 → 0.2464
  （+7.14pp，49/280 → 69/280）**，38 题 fail→pass、18 题 pass→fail（净 +20 题）。
  同一配置下 4B 自优化与 9B optimizer 都是负收益（-1.1pp），这是本地 4B 目标首次
  在 SkillOpt 上取得显著正收益。
- **GEPA：大 optimizer 优于 4B 自反思，但不优于本地 9B。** AIME val 从
  **0.3556 → 0.4667（+11.1pp）**；4B+4B 为 +6.7pp，4B+9B 为 +17.8pp。
  DeepSeek 与 9B 的最终分只差 2 题（21/45 vs 23/45），单 seed 下不足以判定优劣。
- **任务依赖明显。** SkillOpt 的优化器需要从 40 条 rollout 中提炼可执行的
  openpyxl/表格操作知识，强模型优势被放大；GEPA 的反思主要补输出格式与通用
  解题套路，本地 9B 已足够强，大模型没有稳定增益。
- **成本可忽略。** DeepSeek optimizer 两次实验合计约 **$0.83**
  （GEPA $0.02 + SkillOpt $0.81），远低于 4B 本地推理的 GPU 时间。

## 2. 实验设置

| 项目 | GEPA | SkillOpt |
|---|---|---|
| 任务/目标模型 | `qwen3.5-4b` @ `127.0.0.1:8002/v1`（vLLM，无鉴权） | 同左 |
| optimizer/reflection | `deepseek-ai/DeepSeek-V4.1-Flash-1017` @ Featherless | 同左 |
| 数据/规模 | AIME，train 45 / val 45，150 metric calls | SpreadsheetBench，train 80，4 epochs / 8 steps，val 40 + test 280 全量 |
| 关键配置 | temperature 0，thinking 关闭，task/reflection max_tokens 8192 | temperature 0，thinking 关闭，workers 24，`sel/test_env_num=0`（全量） |
| 产物 | `runs/gepa_aime_local_4b_deepseek_full/` | `skillopt/outputs/skillopt_spreadsheetbench_deepseek-ai-DeepSeek-V4.1-Flash-1017_20261204_114758/` |
| 日志 | `runs/gepa_aime_local_4b_deepseek_full_20261204_110025.log` | `runs/skillopt_4b_deepseek_full_20261204_114757.log` |

密钥按仓库约定只从环境变量读取（`.env` 仅作存放，脚本不读取），运行日志与
`config.json` 中未出现密钥。

## 3. GEPA 结果（AIME，45 题 held-out）

| task | reflection | 基线 val | 最佳 val | Δ | reflection tokens (in/out) | wall |
|---|---|---|---|---|---:|---:|
| 4B | 4B 本地 | 0.3778 (17/45) | 0.4444 (20/45) | +6.7pp | 81.3k / 3.8k | — |
| 4B | **9B 本地** | 0.3333 (15/45) | **0.5111 (23/45)** | **+17.8pp** | 136.1k / 6.7k | 50 min |
| 4B | **DeepSeek-V4.1-Flash** | **0.3556 (16/45)** | **0.4667 (21/45)** | **+11.1pp** | 84.5k / 3.0k | 45 min |
| 9B | 9B 本地 | 0.3111 (14/45) | 0.4444 (20/45) | +13.3pp | 52.1k / 4.0k | 27 min |

DeepSeek 这次产生了 3 个候选：

1. seed（0.3556）：原始通用提示。
2. 候选 1（0.4000，+4.4pp）：明确“数学竞赛、逐步推理、最终行必须是
   `### <answer>`”，并补齐 AIME 三位前导零示例（`### 073` 等）。
3. 候选 2（0.4667，+5.6pp）：在候选 1 基础上追加领域策略——棱锥外接球、
   菱形面平行六面体体积、共线点矩形/共圆四边形等几何套路，以及
   “先验证数据一致性再作答”的要求。

观察：

- DeepSeek 用**更少的 reflection token**（84.5k vs 9B 的 136.1k）拿到 +11.1pp，
  单位 token 效率更高；它写的 prompt 更短、更针对失败题的具体知识点。
- 但最终分仍低于 9B 的 0.5111。差异只有 2 题，而同一 4B task 在不同 run 的
  基线本身就在 0.3333–0.3778 间波动（±2 题），因此不能把“9B 优于 DeepSeek”
  当作稳健结论。
- 9B 的增益此前已归因于**格式修复（补零 + `### <answer>`）**；DeepSeek 也修了
  格式，但额外写入了具体几何策略，结果略低于 9B，说明在 AIME 这类题上
  “更强模型写更长的领域提示”不一定更好，可能对训练题过拟合。

## 4. SkillOpt 结果（SpreadsheetBench，280 题 held-out）

| target | optimizer | 基线 val | 最佳/最终 val | 基线 test | 最佳-on-val test | 最终 test | Δ(final) | accepts | wall | 最终技能大小 |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 4B | 4B 本地 | 0.175 | 0.175 (step 0) | 0.1964 | 0.1714 | 0.1857 | -1.1pp | 0/8 | 8.3h | 1.6 KB |
| 4B | 9B 本地 | 0.175 | 0.250 (step 1) | 0.1679 | 0.1643 | 0.1571 | -1.1pp | 2/8 | 8.9h | 6.8 KB |
| 4B | **DeepSeek-V4.1-Flash** | **0.125** | **0.275 (step 8)** | **0.1750** | **0.2464** | **0.2464** | **+7.1pp** | 2/8 | **7.2h** | **20.8 KB** |
| 9B | 9B 本地（参考） | 0.225 | 0.350 (step 1) | 0.2571 | 0.2750 | 0.3107 | +5.4pp | 2/8 | 5.5h | — |

DeepSeek 逐题拆解（test 280，按 `results.jsonl`）：

- 总体：49/280 → 69/280，**净 +20 题**；fail→pass 38 题，pass→fail 18 题。
- 分类：cell_level 20 → 36（+16），sheet_level 29 → 30（+1），other 0 → 3。
- 失败原因：eval-mismatch 210 → 187（-23）；timeout 16 → 19（+3，噪声级）。
- 训练轨迹：8 步 rollout hard 0.300/0.300/0.375/0.275/0.350/0.375/0.250/0.400；
  step 2、3 连续接受（val 0.15、0.175），step 6 候选 0.25 与当前分持平被拒，
  epoch 4 的 slow_update 最终把 val 推到 0.275，并在收尾复核时提升为 best。
- optimizer 调用：47 次 analyst + 24 次 merge + 8 次 ranking = 79 次；
  3.21M 输入 / 94k 输出 token，约 **$0.81**；reflect 每步仅 ~18s。
- 技能文档：1,598 B → **20,778 B（13×）**；新增内容以 openpyxl API 陷阱、
  “写计算值而不是公式字符串”、清除 fill、列定位、日期解析、逐行约束等
  **可执行规则**为主，并带 12 条“战略规则”（部分标注了训练任务 ID）。

对比 4B/9B optimizer 的技能产出：4B 自优化 8 步 0 接受，技能停在 1.6 KB；
9B optimizer 只把技能扩到 6.8 KB，test 反而 -1.1pp；DeepSeek 扩到 20.8 KB，
test +7.1pp。说明 SkillOpt 的瓶颈不在“能否生成补丁”，而在**补丁是否包含
足够具体、可执行、可泛化的领域知识**——这正是大模型 optimizer 的增益来源。

## 5. 成本

| 项目 | DeepSeek token (in/out) | 费用 | 本地 4B |
|---|---:|---:|---:|
| GEPA（150 calls） | 84.5k / 3.0k | ~$0.02 | 86.9k / 928.4k token，45 min |
| SkillOpt（8 steps + 全量评测） | 3.21M / 94k | ~$0.81 | 36.9M token，7.2h |
| 合计 | 3.30M / 97k | **~$0.83** | — |

按 Featherless 2026-12 价目（DeepSeek-V4.1-Flash：$0.225/$0.90 每百万 token）。
相对本地 GPU 时间与人工成本，optimizer 的 API 费用可以忽略。

## 6. 机制解释

1. **GEPA 的反思任务对“模型规模”不敏感。** AIME 的改进主要来自输出格式
   （三位补零、`### <answer>`）和通用解题框架；9B 已能写出这类 prompt。
   DeepSeek 写出了更细的几何策略，但 held-out 只多对 5 题（相对 9B 少 2 题），
   且单 seed 波动 ~±2 题，收益不稳健。
2. **SkillOpt 的反思任务是知识密集型的。** 优化器要从 40 条失败/成功轨迹中
   提炼 openpyxl 的真实 API 行为（公式不求值、`PatternFill(fill_type=None)`、
   `delete_rows` 倒序遍历、`ws['A1']` 返回 Cell 等）。4B/9B 倾向写通用建议，
   DeepSeek 能写出可直接执行的“坑位清单”，把 eval-mismatch 降了 23 题。
3. **优化器的价值取决于“知识缺口”是否在模型能力范围内。** 当小模型自己
   不知道库的细节时，大 optimizer 的增益最大；当任务只需格式修正时，本地
   9B 已接近饱和。

## 7. 局限

- 每个 arm 单 seed；GEPA 基线在 0.3333–0.3778 间波动，SkillOpt val 基线
  0.125 vs 0.175，跨 run 比较只能看方向，不能看小数点后两位。
- GEPA 的评测器对输出格式极敏感；val 45 题，2 题差异即 4.4pp。
- SkillOpt 的 val gate 只有 40 题，step 6 候选 0.25 与当前分持平被拒；
  最终收益主要来自 slow_update 累积 + 收尾复核提升，单步接受信号噪声较大。
- DeepSeek 产出的技能文档标注了训练任务 ID（轻度记忆），但 test 是
  held-out 的 280 题且仍有 +7.1pp，说明主要增益来自通用规则而非背题。
- 未验证多 epoch/更多步数、更大 train split、以及 GPT-5.5 级更强 optimizer；
  SkillOpt 的 +7.1pp 是否还能随优化器继续提升，需要后续实验。

## 8. 建议

- **SkillOpt 类（知识密集、工具 API 复杂）**：优先用大模型 optimizer；
  本次 $0.81 换 +7.1pp test，性价比高。可继续增加步数/epochs 观察是否仍有增益。
- **GEPA 类（短 prompt、格式敏感）**：本地 9B 已够用；大 optimizer 不是必需，
  应先修评测格式与数据切分，再考虑升级 optimizer。
- **下一步**：GEPA 多 seed（至少 3 个）确认 DeepSeek vs 9B 的差异是否显著；
  SkillOpt 用 DeepSeek 跑更长训练（如 16 steps）并做 test 上的逐类归因；
  若追求上限，可用 DeepSeek 生成候选、9B 做低成本筛选的混合方案。

## 9. 产物索引

- GEPA：`runs/gepa_aime_local_4b_deepseek_full/`（`run_log.txt`、`candidates.json`、
  `generated_best_outputs_valset/`、`gepa_state.bin`）
- SkillOpt：`skillopt/outputs/skillopt_spreadsheetbench_deepseek-ai-DeepSeek-V4.1-Flash-1017_20261204_114758/`
  （`summary.json`、`history.json`、`best_skill.md`、`test_eval_baseline/`、`test_eval/`）
- 对照 run：`runs/gepa_aime_local_4b9b_full/`、`runs/gepa_aime_local_dual4b_full/`、
  `runs/gepa_aime_local_dual9b_full/`、
  `skillopt/outputs/skillopt_spreadsheetbench_qwen3.5-9b_20261124_080411/`、
  `skillopt/outputs/skillopt_spreadsheetbench_qwen3.5-4b_20261203_210555/`
