# SkillOpt 无技能基线复现：4B / 9B + DeepSeek optimizer

日期：2026-12-13（两个 run 11:25 同时启动，4B 约 18:10、9B 约 18:40 完成）
对照：2026-12-04（4B+DS）与 2026-12-11（9B+DS）的**初始技能**复现
数据：SpreadsheetBench，80 train / 40 val / 280 test，seed 42；硬准确率（逐单元格/逐 sheet 全对）

---

## 0. 结论先行

1. **无技能基线的 test 分数高于历史初始技能基线**：
   - 4B：**59/280 = 0.2107**（初始技能臂 49/280 = 0.1750）
   - 9B：**97/280 = 0.3464**（初始技能臂 79/280 = 0.2821）
   这并不表示“无技能更好”；历史初始技能臂用 `workers=24`、600s 超时，4B 有 16 个 test timeout，baseline 被基础设施压低。无技能 run 在更干净的 8 并发 / 2400s 下评测，起点因此更高。

2. **从空技能开始优化，test 提升远小于初始技能臂**：
   - 4B：best-on-val 70/280 = **0.2500**，较 baseline **+3.9pp**（+32/−21，McNemar p=0.169，不显著）；last skill 73/280 = 0.2607（+5.0pp，p=0.087，边缘）。
   - 9B：best-on-val 95/280 = **0.3393**，较 baseline **−0.7pp**（+30/−32，p=0.899）；last skill 98/280 = 0.3500（+0.4pp，p=1.0）。
   - 对照初始技能臂：4B +7.1pp（p=0.0105）、9B +9.3pp（p=0.0019）。**同样的 DeepSeek、同样的 8 步/80 train，空技能起点的 test 收益几乎消失。**

3. **val 提升不转化为 test 提升，两个模型都明显过拟合 40 题 val**：
   - 4B val 0.250→0.325（+7.5pp），test 只 +3.9pp 且不显著。
   - 9B val 0.400→0.475（+7.5pp），test 反而 −0.7pp。
   - 训练 rollout 分数则一路涨：4B 0.275→0.575，9B 0.525→0.675；best 都在 step 3，之后 step 4–8 与 slow update 只增大技能、不再提升 val。

4. **空技能学出的技能文本与初始技能臂几乎无关**：
   - 4B best skill 8,617 B（初始技能臂 20,778 B）；9B 13,230 B（初始技能臂 20,494 B）。
   - 5-gram Jaccard：4B 0.005、9B 0.006；两边都与 seed（1,598 B）≈ 0。
   - 即 DeepSeek 从零写出了一套**更短、不同**的技能，而不是重写 seed。

5. **4B 的主要机制是“让代码跑起来”，不是“让答案对”**：
   - test baseline → best：`exec-error` 26→1，但 `eval-mismatch` 192→206；净 +11 题。
   - 9B 的失败构成几乎不变：`eval-mismatch` 180→182，test −2 题。
   - 技能内容（4B）：写计算值不写公式串、先探索再写码、单元格访问/迭代、保证输出文件存在、删行/重排、保留未触碰单元格、openpyxl API 陷阱、只写目标单元格。

---

## 1. 实验设置

### 1.1 无技能基线如何构造

| 证据 | 值 |
|---|---|
| 初始技能文件 `small-model/skillopt/no_skill.md` | **0 字节** |
| run 内 `skills/skill_v0000.md` | **0 字节** |
| baseline `target_system_prompt.txt` | **568 字节，无 `## Skill` 段** |
| 初始技能版会追加的 seed | 1,594 字符（1,598 B） |

上游文档明确支持“指向空 Markdown 文件从零开始”；`_build_system()` 只在 `skill_content.strip()` 非空时插入 `## Skill`，因此 0 字节文件 = 真正的无技能 prompt。

### 1.2 与历史 DeepSeek 复现的一致性

`config.json` 逐项对比（忽略 `skill_init` / `out_root` / target endpoint）：

- 4B：与 `..._20261204_114758` **0 处非目标差异**
- 9B：与 `..._20261211_215712` **0 处非目标差异**

共同配置：optimizer `deepseek-ai/DeepSeek-V4.1-Flash-1017` @ Featherless；80 train、4 epochs / 8 steps、batch 40、minibatch 8、val 40、test 280、seed 42、temperature 0、thinking disabled、slow update/meta skill 开。

### 1.3 为“同时跑两个模型”做的 target 侧适配（优化器不变）

| 项 | 历史 DeepSeek 臂 | 本次 | 原因 |
|---|---:|---:|---|
| workers | 24 | **8** | 两个 run 同时打本地端点时，24 并发出现大量 `turns=0` 的 600s 排队超时（实测 9B/4B 各 12/40） |
| max_turns | 30 | **12** | 空技能模型常用满 30 轮；单题 2100–2300s，8 步预计 >20h。12 轮把单题压到 ~5–15 分钟 |
| exec_timeout | 600s | **2400s** | 给无技能的 verbose 输出留余量；1200s 仍会切断长任务（实测 9B 3–4/40） |
| target 服务 | 4B TP1 / 9B TP4 | **both TP=4** | 4B DP4 的单请求延迟过高；TP4 把空技能单题从 ~1800s 降到 ~500s |

这些改动只在 target 侧（并发/轮数/超时/张量并行），**DeepSeek 优化器的模型、temperature、调用预算与训练/评测规模均未变**。跨 run 比较因此有混杂，主证据用同一 run 内 baseline→best 的配对翻转。

### 1.4 成本

| 臂 | optimizer tokens (in/out) | 估算费用 | total tokens / calls | wall |
|---|---:|---:|---:|---:|
| 4B+DS noskill | 5.92M / 113k | **$1.43** | 64.9M / 6405 | 6.7h |
| 9B+DS noskill | 6.20M / 117k | **$1.50** | 57.9M / 4806 | 7.2h |

按 Featherless DeepSeek-V4.1-Flash $0.225 / $0.90 每百万 input/output token 估算。wall 列是进程墙钟（11:25 启动到最终 test 落盘）；`summary.json` 的 `total_wall_time_s` 为 22,391s / 24,839s（不含最后评测收尾）。

---

## 2. 结果

### 2.1 总表

| 臂 | val base→best→final | test baseline | test best（Δ，翻转，p） | test last（Δ，p） | cell base→best→last | sheet base→best→last | accepts | best skill / last skill | wall |
|---|---:|---:|---|---:|---|---:|---:|---:|---:|
| **4B+DS noskill** | 0.250→0.325→0.250 | **0.2107**（59/280） | **0.2500**（70/280，+3.9pp，+32/−21，p=0.169） | 0.2607（73/280，+5.0pp，p=0.087） | 30→37→40 /193 | 29→33→33 /87 | 2/8 | 8,617 B / 27,348 B | 6.7h |
| **9B+DS noskill** | 0.400→0.475→0.375 | **0.3464**（97/280） | **0.3393**（95/280，−0.7pp，+30/−32，p=0.899） | 0.3500（98/280，+0.4pp，p=1.0） | 59→60→59 /193 | 38→35→39 /87 | 2/8 | 13,230 B / 31,842 B | 7.2h |

> test best = `best_skill.md`（step 3，val 最优）；test last = slow-update 后的 `skills/skill_v0008.md`。两列都是 280 题 held-out。

### 2.2 训练门轨迹

| step | 4B rollout | 4B cand val | 4B action | 4B skill B | 9B rollout | 9B cand val | 9B action | 9B skill B |
|---:|---:|---:|---|---:|---:|---:|---|---:|
| 1 | 0.275 | 0.175 | reject | 5,180 | 0.525 | 0.400 | reject | 3,382 |
| 2 | 0.300 | 0.275 | **accept** | 3,666 | 0.525 | 0.450 | **accept** | 5,818 |
| 3 | 0.375 | 0.325 | **accept (best)** | 8,601 | 0.600 | 0.475 | **accept (best)** | 13,202 |
| 4 | 0.425 | 0.300 | reject | 12,953 | 0.500 | 0.450 | reject | 18,903 |
| 5 | 0.475 | 0.250 | reject | 19,163 | 0.550 | 0.325 | reject | 23,173 |
| 6 | 0.475 | 0.250 | reject | 18,810 | 0.675 | 0.300 | reject | 24,082 |
| 7 | 0.425 | 0.300 | reject | 21,149 | 0.550 | 0.350 | reject | 37,208 |
| 8 | 0.575 | 0.300 | reject | 21,149 | 0.675 | 0.350 | reject | 36,722 |

- 两边都是 **step 3 达到 val 峰值**，随后 5 步全部 reject；slow update 只在 epoch 末累积正文，未再提升 val。
- rollout 分数与 val 脱节：4B +30pp、9B +15pp 的 rollout 提升，只换来 4B +7.5pp / 9B +7.5pp val，test 更小。训练 batch（40 条）被逐步拟合。

### 2.3 与初始技能臂对照

| target | 臂 | baseline test | best test | Δ | McNemar p | baseline val | best val |
|---|---|---:|---:|---:|---:|---:|---:|
| 4B | 初始技能 + DS | 0.1750（49） | 0.2464（69） | **+7.1pp** | **0.0105** | 0.125 | 0.275 |
| 4B | **无技能 + DS** | **0.2107（59）** | **0.2500（70）** | **+3.9pp** | 0.169 | 0.250 | 0.325 |
| 9B | 初始技能 + DS | 0.2821（79） | 0.3750（105） | **+9.3pp** | **0.0019** | 0.225 | 0.400 |
| 9B | **无技能 + DS** | **0.3464（97）** | **0.3393（95）** | **−0.7pp** | 0.899 | 0.400 | 0.475 |

**基线悖论**：无技能 baseline 反而更高（4B +10 题、9B +18 题）。原因至少有三层：

1. 历史初始技能臂的 target 并发是 24、超时 600s；4B 有 16 个 test timeout，9B 虽无 timeout 但端点/批处理不同。
2. 初始技能 seed 是 1,594 字符（1,598 B）的固定流程；它可能把模型推向某一种写法，在部分题上不如模型自己的策略。
3. 同一初始技能在 12-11 与 11-24 两次 9B run 的 test baseline 就有 72 vs 79 的 7 题噪声；跨 run 的 baseline 差值不能全部归因于技能。

**最终分**：4B 两边几乎打平（70 vs 69），9B 初始技能臂高 10 题（105 vs 95）。但初始技能臂的 +9.3pp 是在更低的 79 起点上取得的；无技能臂从 97 起步，几乎没有可提升空间，且 val 选择明显过拟合。

### 2.4 逐题重叠与技能文本

| 指标 | 4B | 9B |
|---|---:|---:|
| baseline pass：noskill / initial / 交集 | 59 / 49 / 30 | 97 / 79 / 61 |
| best pass：noskill / initial / 交集 | 70 / 69 / 42 | 95 / 105 / 69 |
| best skill 大小：noskill / initial | 8,617 B / 20,778 B | 13,230 B / 20,494 B |
| 5-gram Jaccard：noskill vs initial skill | **0.005** | **0.006** |
| Jaccard：initial skill vs seed | 0.060 | 0.058 |

- 两套技能几乎不共享 5-gram；DeepSeek 从零写的是另一套内容，而不是 seed 的扩写。
- best 阶段两边各有一批“只有自己能解”的题（4B 28 vs 27，9B 26 vs 36），说明 test 分数接近时解集仍不同。

### 2.5 失败类型

| 臂 / 阶段 | pass | eval-mismatch | exec-error | unexpected | timeout |
|---|---:|---:|---:|---:|---:|
| 4B noskill baseline | 59 | 192 | 26 | 3 | 0 |
| 4B noskill best | 70 | 206 | **1** | 3 | 0 |
| 9B noskill baseline | 97 | 180 | 0 | 3 | 0 |
| 9B noskill best | 95 | 182 | 0 | 3 | 0 |
| 4B initial baseline | 49 | 210 | 2 | 3 | **16** |
| 4B initial best | 69 | 187 | 2 | 3 | **19** |
| 9B initial baseline | 79 | 198 | 0 | 3 | 0 |
| 9B initial best | 105 | 172 | 0 | 3 | 0 |

- 4B 空技能臂把 `exec-error` 从 26 压到 1：代码能跑起来了，但 `eval-mismatch` 从 192 升到 206——更多题进入“跑通但答案错”的状态，净收益只有 +11。
- 9B 空技能没有改变失败构成（180→182），test 也基本不动；它的 val 提升来自 40 题 val 的局部拟合。
- 初始技能臂的 4B/9B 增益主要来自 `eval-mismatch` 下降（4B 210→187，9B 198→172），且 4B 的 16/19 个 timeout 是基础设施噪声。

---

## 3. 机制与解释

1. **seed 是“脚手架”，不是“起跑线”**。初始技能只有 1,594 字符（1,598 B），但它给出了固定的 workflow（先探索、写 solution.py、用 openpyxl/pandas、保证输出文件）。无技能模型要从失败里重新发明这些；8 步 DeepSeek 优化确实写出了一套 8.6–13.2KB 的技能，但内容与 seed 几乎无关，test 收益也更小。初始技能臂的 +7.1/+9.3pp 更像是“在脚手架上做局部改进”，而不是“技能本身值 7–9pp”。

2. **val 太小，best-on-val 不可靠**。40 题 val 的 1 题 = 2.5pp；step 3 的 0.475 vs step 4 的 0.45 只差 1 题。9B 的 val +7.5pp 在 test 上是 −0.7pp；4B 的 +7.5pp 在 test 上是 +3.9pp（p=0.169）。两个模型都在 5 步内把训练 rollout 从 0.275/0.525 推到 0.575/0.675，说明优化器在拟合 40 条 train batch，而不是学通用规则。

3. **“能跑”与“算对”是两件事**。4B 空技能臂最明显的效果是消掉 `exec-error`（26→1），但这批题大多转入 `eval-mismatch`；test 净增只有 11 题。9B 的 `exec-error` 本来就是 0，技能没有可修的“跑不起来”空间，val 提升主要来自对具体题型的模仿。

4. **无技能基线更高，但优化空间更小**。9B 空技能 baseline 97/280，已经接近历史初始技能臂的 final 105/280；在 40 题 val 上再提升 3 题（0.40→0.475）很容易是噪声，test 无法兑现。4B 的 baseline 59/280 低于 9B，尚有 +11 题的空间，但 p=0.169 仍不显著。

5. **技能文本的“大”不等于“好”**。last skill 在两边都膨胀到 27–32KB（best 的 3 倍），但 last test 只比 best 多 +3 题（4B）/ +3 题（9B），且 val 已回落到 0.25/0.375；slow update 主要在累积训练题细节。

---

## 4. 局限

- 单 seed；test 280 题 1 题 = 0.36pp，val 40 题 1 题 = 2.5pp；p 值与小数第二位不稳健。
- **跨 run 比较有混杂**：无技能臂用 workers=8 / max_turns=12 / timeout=2400 / TP4；历史初始技能臂用 workers=24 / max_turns=30 / timeout=600 / 4B TP1、9B TP4。初始技能臂的 4B baseline 被 16 个 timeout 压低，不能把 baseline 差值全部归因于技能。
- 无技能臂的 max_turns=12 会截断少数需要 >12 轮的任务；last skill 更大，可能包含训练题 ID/细节（未逐条审计）。
- 两个 run 同时跑，target 侧仍共享 8 张 3090；单题耗时的尾部（~1000–2400s）会受排队影响。
- DeepSeek 费用按历史价目估算，未计缓存折扣。
- 2026-12-12 晚的 `workers=24/600s` 与 `30 turns` 尝试因 `turns=0` 级联超时被中止；其 partial 产物不作为结果使用。

---

## 5. 产物索引

- **4B+DS 无技能**：`skillopt/outputs/skillopt_spreadsheetbench_qwen3.5-4b_deepseek_noskill_w8_t2400_mt12_tp4_20261213_112532/`
  - `summary.json`、`history.json`、`best_skill.md`（8,617 B）、`skills/skill_v0008.md`（27,348 B）
  - `test_eval_baseline/`（59/280）、`test_eval/`（70/280）、`test_eval_final/`（73/280）
  - 日志：`runs/skillopt_4b_deepseek_noskill_w8_t2400_mt12_tp4_20261213_112532.log`
- **9B+DS 无技能**：`skillopt/outputs/skillopt_spreadsheetbench_qwen3.5-9b_deepseek_noskill_w8_t2400_mt12_tp4_20261213_112534/`
  - `summary.json`、`history.json`、`best_skill.md`（13,230 B）、`skills/skill_v0008.md`（31,842 B）
  - `test_eval_baseline/`（97/280）、`test_eval/`（95/280）、`test_eval_final/`（98/280）
  - 日志：`runs/skillopt_9b_deepseek_noskill_w8_t2400_mt12_tp4_20261213_112534.log`
- 启动器：`small-model/skillopt/run_skillopt_noskill.sh`；空技能：`small-model/skillopt/no_skill.md`
- 逐题指标 JSON：`small-model/reports/skillopt_noskill_metrics_20261213.json`
- 分析脚本：`small-model/reports/analyze_skillopt_runs.py`、`compare_skillopt_runs.py`
- 对照：`skillopt/outputs/skillopt_spreadsheetbench_deepseek-ai-DeepSeek-V4.1-Flash-1017_20261204_114758/`（4B 初始技能）、`..._20261211_215712/`（9B 初始技能）
