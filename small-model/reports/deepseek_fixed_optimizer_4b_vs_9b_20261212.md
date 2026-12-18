# 固定大模型优化器下的 4B vs 9B：SkillOpt / GEPA 复现与优化空间对比

日期：2026-12-11 晚 ~ 2026-12-12 凌晨（新增两组）；对照臂来自 2026-11-24 / 12-03 / 12-04
数据来源：

- 新增 GEPA（9B task + DeepSeek reflection）：`runs/gepa_aime_local_9b_deepseek_full/`，过程日志 `runs/gepa_aime_local_9b_deepseek_full_20261211.log`
- 新增 SkillOpt（9B target + DeepSeek optimizer）：`skillopt/outputs/skillopt_spreadsheetbench_deepseek-ai-DeepSeek-V4.1-Flash-1017_20261211_215712/`，过程日志 `runs/skillopt_9b_deepseek_full_20261211.log`
- 既有 GEPA 臂：`runs/gepa_aime_local_{dual9b_full,4b9b_full,dual4b_full,4b_deepseek_full}/`
- 既有 SkillOpt 臂：`skillopt/outputs/` 下 20261123_221451（9B+9B）、20261124_080411（4B+9B）、20261203_210555（4B+4B）、20261204_114758（4B+DeepSeek）
- 分析沿用 `GEPA_analysis_dual9b_vs_4b9b_20261124.md` 与 `skillopt_dual9b_vs_4b9b_analysis.md` 的逐题数据与口径

---

## 0. 结论先行

1. **SkillOpt：同一 DeepSeek 优化器给 4B 和 9B 各补上 18 个 cell-level 任务**。4B test 0.1750→0.2464（+7.1pp，+38/−18，p=0.0105）；9B test 0.2821→0.3750（+9.3pp，+46/−20，p=0.0019）。两边 cell-level 都恰好 +18（10.4%→19.7% vs 21.2%→30.6%，均 +9.3pp），但 sheet-level 是 9B +8（43.7%→52.9%）对 4B +2（33.3%→35.6%）。
2. **GEPA：同一 DeepSeek 优化器给两个 target 的净增益相同（+5 题、+11.1pp），翻转数也完全相同（+9/−4）**，但构成相反：4B 的 5 题全部来自补零格式修复（补零 0→6/10，非补零 16→15/35）；9B 的 5 题全部来自非补零推理（补零始终 0/10，非补零 14→19/35）。
3. **“优化空间”不是一个只由模型大小决定的量**。SkillOpt 上两个 target 共享一个约 18 题的 cell 级程序知识池；sheet 级/结构收益受 target 容量门控。GEPA 上 4B 的可见空间主要是 22.2pp 的补零格式税，9B 的可见空间是推理题；9B 的格式税因为优化器没在反馈里看到而原封不动——实现出来的空间取决于“target 能力 × 优化器看到的失败 × minibatch 路径”。
4. **“受优化策略影响”确有差异，但不是简单的“小模型更敏感”**。GEPA 中两个 target 的 churn 相同（13/45），只是翻的题不同；本地 9B 反思更“外科手术”（9B+9B +7/−1，保留 93% baseline 正确题），DeepSeek 更“大改”（9B+DS +9/−4，保留 71%）。SkillOpt 中 4B 对技能重写更脆（保留 63% baseline pass），9B 保留 75%；且 4B 的第一步 DeepSeek 补丁被门控拒绝（0.125），9B 同族补丁直接接受（0.325）。
5. **强优化器对 9B 本身也有效**：9B+9B test +5.4pp（p=0.086）→ 9B+DeepSeek +9.3pp（p=0.002）；val 0.225→0.400。DeepSeek 不是只对 4B 有用的“补课老师”。
6. **成本可忽略**：新增两组 optimizer 合计约 **$1.15**（SkillOpt 4.57M input / 110k output ≈ $1.13；GEPA 50.6k / 2.5k ≈ $0.013），9B+DeepSeek SkillOpt wall 3.84h、GEPA wall 35min。

---

## 1. 实验设置

### 1.1 新增两组（2026-12-11）

| 项 | GEPA（新增） | SkillOpt（新增） |
|---|---|---|
| task / target | `qwen3.5-9b` @ `127.0.0.1:8001/v1`（TP=4） | 同左 |
| optimizer / reflection | `deepseek-ai/DeepSeek-V4.1-Flash-1017` @ Featherless | 同左 |
| 数据 / 规模 | AIME train 45 / val 45，150 metric calls | SpreadsheetBench train 80，4 epochs × 2 步 = 8 步；val 40 + test 280 全量 |
| 关键配置 | temperature 0，thinking 关闭，task max_tokens 8192，minibatch 3，strict improvement | temperature 0，thinking 关闭，workers 24，`sel/test_env_num=0`（全量） |
| 评测器 | 上游默认 `ContainsAnswerEvaluator`（子串匹配 `### <answer>`） | hard accuracy（逐单元格/逐 sheet 全对） |
| 密钥 | 仅从 shell 环境注入（`.env` 不参与运行逻辑，日志与 config 不含密钥） | 同左 |
| 产物 | `runs/gepa_aime_local_9b_deepseek_full/` | `skillopt/outputs/skillopt_spreadsheetbench_deepseek-ai-DeepSeek-V4.1-Flash-1017_20261211_215712/` |

### 1.2 对照臂与可比性

GEPA 五臂（数据、预算、评测器、seed 完全一致）：

| 臂 | task | reflection |
|---|---|---|
| 9B+9B | `qwen3.5-9b` @8001 | `qwen3.5-9b` @8001 |
| **9B+DS（新增）** | `qwen3.5-9b` @8001 | **DeepSeek-V4.1-Flash @Featherless** |
| 4B+9B | `qwen3.5-4b` @8002 | `qwen3.5-9b` @8001 |
| 4B+DS | `qwen3.5-4b` @8002 | DeepSeek-V4.1-Flash @Featherless |
| 4B+4B | `qwen3.5-4b` @8002 | `qwen3.5-4b` @8002 |

SkillOpt 五臂（80 train、8 步、40 val、280 test、seed 42）：

| 臂 | target | optimizer |
|---|---|---|
| 9B+9B | `qwen3.5-9b` @8001（TP=4） | `qwen3.5-9b` @8001 |
| **9B+DS（新增）** | `qwen3.5-9b` @8001（TP=4） | **DeepSeek-V4.1-Flash @Featherless** |
| 4B+9B | `qwen3.5-4b` @8002（TP=1） | `qwen3.5-9b` @8001 |
| 4B+DS | `qwen3.5-4b` @8002（TP=1） | DeepSeek-V4.1-Flash @Featherless |
| 4B+4B | `qwen3.5-4b` @8002（TP=1） | `qwen3.5-4b` @8002 |

**噪声与不对称（先读）**：

- 9B+9B（11-24）与 9B+DS（12-11）使用**同一份初始技能**、同一 8001 端点、temperature 0，但 test 基线分别是 **72/280 与 79/280**——同一技能重测差 **7 题（2.5pp）**，与历史报告中 C 组“同技能重测 ±7 题”的噪声地板一致。因此跨 run 比较只看方向，主证据用**同一 run 内的配对翻转**。
- 9B 用 TP=4、4B 用 TP=1；4B 测试仍有 19 个 timeout，9B 为 0。超时是 4B 的硬上限之一，不能全部归因于“能力”。
- GEPA val 只有 45 题，1 题 = 2.2pp；SkillOpt val 只有 40 题，1 题 = 2.5pp。

---

## 2. GEPA 结果（AIME，45 题 held-out）

### 2.1 五臂总览

| 臂 | baseline val | best val | Δ 题数 | 翻转 (+/−) | McNemar p | 补零 best | 非补零 best | best prompt 长度 | reflection tokens (in/out) | `finish_reason=length` | wall |
|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 9B+9B | 0.3111（14） | 0.4444（20） | +6 | +7/−1 | 0.070 | 0/10 | 20/35 | 5,368 | 52.1k / 4.0k | 48 | 27 min |
| **9B+DS** | **0.3111（14）** | **0.4222（19）** | **+5** | **+9/−4** | **0.267** | **0/10** | **19/35** | **4,124** | **50.6k / 2.5k** | **60** | **35 min** |
| 4B+9B | 0.3333（15） | 0.5111（23） | +8 | +10/−2 | 0.039 | 6/10 | 17/35 | 4,322 | 136.1k / 6.7k | 69 | 50 min |
| 4B+DS | 0.3556（16） | 0.4667（21） | +5 | +9/−4 | 0.267 | 6/10 | 15/35 | 3,585 | 84.5k / 3.0k | 74 | 45 min |
| 4B+4B | 0.3778（17） | 0.4444（20） | +3 | +8/−5 | 0.581 | 5/10 | 15/35 | 3,345 | 81.3k / 3.8k | 72 | 45 min |

9B+DS 的三个候选：

- seed（0.3111）：通用提示。
- 候选 1（0.3778，2,331 字符）：数学竞赛流程 + 根单位乘积、正十二边形矩形计数、等腰梯形角平分线等“domain-specific guidance”。
- 候选 2（0.4222，4,124 字符）：追加约束优化（两变量相等 + 边界分支）、网格染色/极大性、多重集概率等策略，并加了一条 “Do not truncate the response before reaching the final line”。

### 2.2 逐题与格式拆解

| 候选 | 补零 10 题 | 非补零 35 题 | 合计 |
|---|---|---|---|
| seed | 0/10 | 14/35 | 14 |
| 候选 1（2,331 字符） | 0/10 | 17/35 | 17 |
| 候选 2（4,124 字符） | 0/10 | 19/35 | 19 |

- 净 +5 题**全部来自非补零题**：翻盘 `[2,3,6,10,29,32,33,34,44]`，丢掉 `[18,22,27,31]`。补零 10 题从头到尾 0/10。
- 与 4B+DS 恰好互补：4B 的净 +5 全部来自补零（0→6/10），非补零反而 16→15/35；9B 的净 +5 全部来自非补零（14→19/35），补零 0/10。**同样 +5 题，一个买的是格式，一个买的是推理。**
- 9B+DS 的 p=0.267（不显著），且 60 次截断（高于 9B+9B 的 48）——DeepSeek 的 4.1KB 指令让 9B 写得更长、更容易顶到 8192。

### 2.3 路径依赖：为什么 9B 没学到补零

这是本次最关键的机制证据。GEPA 的 minibatch 由 sampler seed=0 决定，但**哪些题算失败**由 task 模型决定，反馈内容因此不同。

- train split 的补零题是 `[7,8,13,17,20,21,25,32,41,43]`（与 val 的 `[1,7,8,9,13,17,21,24,25,41]` 不是同一批题）。
- 9B+DS 的 i=2 minibatch `[14,12,7]` 中，**9B 本来就把 train 第 7 题做对了**（old scores `[1,0,0]`），没有产生“漏补零”的失败反馈；4B 在同一 minibatch 上是 `[0,0,0] → [1,0,1]`，第 7 题由错转对，DeepSeek 因此学到了补零并写进候选 1。
- 4B+DS 后续还在 i=5 `[11,20,15]` 看到补零题 20 由 0→1，候选 2 进一步把补零示例加到 3 个；9B+DS 在两次接受后预算用尽（3 次全量 val = 135 calls），**根本没走到会暴露补零失败的 minibatch**。

所以“9B 没学会补零”不是 9B 学不会，而是**优化器没有看到这个失败**。同一 DeepSeek、同一预算，仅因 task 的正确/错误模式不同，反思方向就分叉了：4B 得到格式老师，9B 得到数学策略老师。

### 2.4 五臂互补性（best 正确题集）

| 指标 | 9B+9B | 9B+DS | 4B+9B | 4B+DS | 4B+4B |
|---|---:|---:|---:|---:|---:|
| seed 正确 | 14 | 14 | 15 | 16 | 17 |
| best 正确 | 20 | 19 | 23 | 21 | 20 |
| 补零 best | 0/10 | 0/10 | 6/10 | 6/10 | 5/10 |
| 非补零 best | 20/35 | 19/35 | 17/35 | 15/35 | 15/35 |

- 五臂 best 并集 = **30/45**；9B+DS 只新增一个全臂独有题 `id 2`，9B+9B 独有 `id 36`。
- 9B+DS 与 4B+DS 的交集 13、并集 27（4B+9B 与 4B+DS 并集也是 27）。**固定同一个大优化器不会把 4B/9B 解集“同质化”**：两个 target 仍然各自解出对方解不出的题，task 容量决定可达集合。
- 9B+DS 与 9B+9B 的交集 16、并集 23：同一 target 换 reflection，best 集合只重叠 16/23，说明 prompt 策略显著改变“解哪些题”，尽管总分接近。

---

## 3. SkillOpt 结果（SpreadsheetBench，280 题 held-out）

### 3.1 五臂总览

| 臂 | val baseline → best | test baseline | test final | Δ pp | 翻转 (+/−) | McNemar p | cell | sheet | accepts | wall | 最终技能 | optimizer tokens (in/out) |
|---|---:|---:|---:|---:|---|---:|---|---:|---:|---:|---:|---:|
| 9B+9B | 0.225 → 0.350 | 0.2571（72） | 0.3107（87） | +5.4 | +41/−26 | 0.086 | 42→50/192 | 30→37/87 | 2/8 | 5.5h | 13,084 B | 本地 9B |
| **9B+DS** | **0.225 → 0.400** | **0.2821（79）** | **0.3750（105）** | **+9.3** | **+46/−20** | **0.0019** | **41→59/193** | **38→46/87** | **2/8** | **3.84h** | **20,422 B** | **4.57M / 110k（≈$1.13）** |
| 4B+9B | 0.175 → 0.250 | 0.1679（47） | 0.1571（44） | −1.1 | +24/−27 | 0.780 | 28→22/193 | 19→22/87 | 2/8 | 8.9h | 11,447 B | 本地 9B |
| 4B+DS | 0.125 → 0.275 | 0.1750（49） | 0.2464（69） | +7.1 | +38/−18 | 0.0105 | 20→38/193 | 29→31/87 | 2/8 | 7.2h | 20,778 B | 3.99M / 107k（≈$0.99） |
| 4B+4B | 0.175 → 0.175 | 0.1964（55） | 0.1857（52） | −1.1 | +24/−27 | 0.780 | 26→27/186 | 29→24/80 | 0/8 | 8.3h | 5,136 B | 本地 4B |

> 4B 两行的 cell/sheet 采用既有报告按 193/87 真分母重分类后的数字；`summary.json` 因 timeout 任务的 `task_type` 缺失会给出 183/81 等分母。9B+DS 的 280 条全部有 task_type（193/87）。

### 3.2 9B+DS 的训练门轨迹

| 步 | rollout | 候选 val | 动作 | 候选技能长度 |
|---|---:|---:|---|---:|
| baseline | — | 0.225 | — | 1,594 |
| 1 | 0.500 | **0.325** | **accept_new_best** | 7,001 |
| 2 | 0.525 | 0.300 | reject | 7,001 |
| 3 | 0.575 | 0.275 | reject | 7,054 |
| 4 | 0.450 | 0.275 | reject | — |
| slow e2 | — | 0.275 | force_accept | 13,345（慢更新正文 5,668 字符） |
| 5 | 0.550 | **0.325** | **accept**（current 0.275） | 13,345 |
| 6 | 0.575 | 0.325 | reject（与 current 打平） | — |
| slow e3 | — | **0.375** | force_accept | 16,644（慢更新正文 8,967 字符） |
| 7 | 0.475 | 0.375 | reject（打平） | — |
| 8 | 0.550 | 0.375 | reject（打平） | — |
| slow e4 | — | 0.250 | force_accept | 20,422（慢更新正文 12,745 字符） |
| 最终复核 | — | **0.400** | 提升为 best | 20,422 |

- step 1 的 7KB 补丁就值 +10pp val（0.225→0.325）；这与 4B 形成鲜明对照：**同族的 6.97KB step1 补丁在 4B 上 val 只有 0.125，被拒**，4B 要到 step2/3 才把 current 推到 0.15/0.175。
- best 最终不是任何单步补丁，而是 **slow e4 注入后的最终复核（0.4）**；step 级门控只有 2/8 接受，且 step 6/7/8 都是“与 current 打平”被严格 `>` 拒掉。
- 9B+DS 全程 **零 timeout**；4B+DS final 有 19 个 timeout。

### 3.3 技能演化与内容

| 臂 | 最终技能 | 结构 | 关键内容 |
|---|---:|---|---|
| 9B+9B | 13,084 B | 单步补丁 + slow | 合并单元格、删行倒序、写计算值；策略型 |
| **9B+DS** | **20,422 B** | step1/5 + slow e2/e3/e4 | 计算值 vs 公式串、merged cells、openpyxl API 陷阱、行插入/删除偏移、日期类型、精确目标范围、lookup 表读取、验证后保存 |
| 4B+DS | 20,778 B | step2/3 + slow e2/e3/e4 | 同一诊断框架，但更强调 “inspect before write”、公式串毒性与 12 条战略规则 |

- 同一 DeepSeek、同一初始技能，两个最终技能大小几乎相同（20.4KB vs 20.8KB），但文本相似度只有 **0.116**——DeepSeek 不是复制同一份技能，而是按 target 的失败轨迹重写内容。
- 两个技能都带训练任务 ID（9B 23 处、4B 19 处），属于轻度记忆；test 是 held-out，仍有显著提升，说明主要增益来自通用规则。
- 9B+DS 的 slow 更新逐轮加长（5.7k → 9.0k → 12.7k 字符），内容是“先 dump 全表 → 按 instruction 定位 → 读 lookup 表 → 计算值 → 验证”的可执行流程；最终复核把它推到 val 0.4。

### 3.4 保留率、翻转与失败类型

| 臂 | baseline pass | 稳定 pass | fail→pass | pass→fail | 保留率 | 翻转率 |
|---|---:|---:|---:|---:|---:|---:|
| 9B+9B | 72 | 46 | 41 | 26 | 63.9% | 23.9% |
| **9B+DS** | **79** | **59** | **46** | **20** | **74.7%** | **23.6%** |
| 4B+9B | 47 | 20 | 24 | 27 | 42.6% | 18.2% |
| 4B+DS | 49 | 31 | 38 | 18 | 63.3% | 20.0% |
| 4B+4B | 55 | 28 | 24 | 27 | 50.9% | 18.2% |

失败类型（280 条）：

| 臂 | baseline | final |
|---|---|---|
| 9B+DS | eval-mismatch 198，pass 79，unexpected 3，timeout 0 | eval-mismatch 172，pass 105，unexpected 3，timeout 0 |
| 4B+DS | eval-mismatch 210，pass 49，timeout 16，exec 2 | eval-mismatch 187，pass 69，timeout 19，exec 2 |

- 9B+DS 的增益全部来自 eval-mismatch（198→172），没有超时噪声；4B+DS 的 69 个 pass 里仍夹着 19 个 timeout，**4B 的“可测空间”被基础设施上限压住**。
- 9B+DS 的保留率 75% 是五臂中最高的（与 9B+9B 的 64% 相比，DeepSeek 技能对 9B 已学会的题破坏更小），同时净增 +26 题——**“改得多”与“破坏多”不是一回事**。

### 3.5 成本

| 项目 | tokens (in/out) | 费用 |
|---|---:|---:|
| 9B+DS SkillOpt（8 步 + 3 次 280 题评测） | optimizer 4.57M / 110k；总 45.8M（local） | ≈ **$1.13** |
| 9B+DS GEPA（150 calls） | reflection 50.6k / 2.5k；task 89.5k / 840k（local） | ≈ **$0.013** |
| 合计 | — | **≈ $1.15** |

按 Featherless 2026-12 价目（DeepSeek-V4.1-Flash：$0.225/$0.90 每百万 input/output token）。

---

## 4. 固定 DeepSeek 优化器：4B vs 9B 的差异

### 4.1 优化空间：共享的 cell 池 + 容量门控的 sheet/推理池 + 格式税轴

**SkillOpt（程序性知识）**：

| 指标 | 4B + DS | 9B + DS | 解释 |
|---|---:|---:|---|
| baseline test | 49/280（17.5%） | 79/280（28.2%） | 9B 起点高 30 题 |
| final test | 69/280（24.6%） | 105/280（37.5%） | 9B 终点高 36 题 |
| 绝对增益 | +20 题（+7.1pp） | +26 题（+9.3pp） | 9B 略大 |
| 相对增益 | +40.8% | +32.9% | 4B 的相对空间更大 |
| cell | 20→38（+18） | 41→59（+18） | **完全相同** |
| sheet | 29→31（+2） | 38→46（+8） | 9B 多 +6 |

- **共同池**：DeepSeek 的“写计算值、openpyxl 陷阱、精确范围、日期类型、lookup 表”知识在两个 target 上都兑现为 **+18 个 cell-level 任务、+9.3pp**。这说明 4B 并不缺“可优化的 cell 级空间”；在程序性知识这一层，小模型和大模型的可回收空间一样大。
- **容量门控**：sheet-level 需要跨行/跨表的结构规划，4B 只能 +2，9B 能 +8。优化器可以补知识，但不能替 target 做结构推理——与既有报告 H2 一致。
- **格式税轴（GEPA）**：4B 的补零空间是 22.2pp，DeepSeek 修了 6/10；9B 的补零空间同样是 22.2pp，但因为优化器没看到失败，修了 0/10。**优化空间是否被实现，取决于优化器看到的失败分布**，而不是 target 单独决定。

### 4.2 策略敏感性：churn、保留率、吸收速度

| 维度 | 4B + DS | 9B + DS | 对照 |
|---|---|---|---|
| GEPA 翻转数 | +9/−4（13/45） | +9/−4（13/45） | 完全相同 |
| GEPA baseline 正确题保留 | 12/16 = 75% | 10/14 = 71% | DeepSeek 对两者都“大改” |
| GEPA 增益构成 | 补零 +6，非补零 −1 | 补零 0，非补零 +5 | 一个格式，一个推理 |
| SkillOpt 保留率 | 31/49 = 63% | 59/79 = 75% | 4B 更脆 |
| SkillOpt 第一步补丁 | 0.125，拒绝 | 0.325，接受 | 9B 立即吸收 |
| SkillOpt 达到 best 的路径 | step2/3 + slow e2/e4 | step1 + slow e3/e4 | 4B 更依赖累积 |
| GEPA 截断 | 74 | 60 | 4B 更易被长 prompt 拖入截断 |
| SkillOpt 超时 | 19/280 | 0/280 | 4B 有硬上限 |

结论：**“小模型受优化策略影响更大”只在部分指标成立**。

- 在“行为重排”上，两个 target 对 DeepSeek 的敏感度几乎一样（GEPA 都是 13 次翻转；SkillOpt 翻转率 20% vs 24%）。
- 在“破坏性”上，4B 更敏感：SkillOpt 只保留 63% 的 baseline pass（9B 75%），GEPA 的长 prompt 也让 4B 产生最多截断（74 次）。
- 在“吸收速度”上，9B 更快：同一家族的 step1 补丁在 9B 上直接 +10pp val，在 4B 上被门控拒绝，需要 step2/3 与 slow update 逐步累积。
- 在“收益类型”上，4B 的收益更依赖**显式示例**（补零示例从 1 个加到 3 个，执行率才从 2/10 到 6/10），9B 能执行**通用策略清单**（根单位、约束优化、染色计数），不需要逐题示例。

### 4.3 同一优化器产出的内容差异

- GEPA：4B 的候选 1（1,552 字符）是“补零 + 格式”短提示，候选 2（3,585 字符）才加几何套路；9B 的候选 1（2,331 字符）直接是数学竞赛策略，候选 2（4,124 字符）继续加领域策略，**完全没有补零指令**。同一优化器在两次运行里扮演了不同的“老师角色”。
- SkillOpt：9B 的 step1 补丁额外包含 “Merged cells”“Row insert / delete operations”“Robustness” 三节，4B 的 step1 只有 “Formulas vs. computed values”“Inspect before you write”“openpyxl API pitfalls”——DeepSeek 根据各自的失败轨迹选择了不同章节；最终技能 20.4KB vs 20.8KB，文本相似度 0.116。

### 4.4 与 optimizer=9B 的对照：优化器升级对 9B 也有效

| 对照 | baseline → final test | Δ | p | 说明 |
|---|---|---:|---:|---|
| 9B+9B（本地 9B 优化器） | 0.2571 → 0.3107 | +5.4pp | 0.086 | 方向性有效，不显著 |
| **9B+DS（DeepSeek）** | **0.2821 → 0.3750** | **+9.3pp** | **0.0019** | 显著，且 val 0.225→0.400 |
| 4B+9B（本地 9B 优化器） | 0.1679 → 0.1571 | −1.1pp | 0.78 | 无提升 |
| 4B+DS（DeepSeek） | 0.1750 → 0.2464 | +7.1pp | 0.0105 | 显著 |

- 9B 的 baseline 比 4B 高，但**优化器升级带来的增量并不小**：+5.4pp → +9.3pp（p 从 0.086 到 0.002）。所以“大 optimizer 只对弱 target 有用”不成立。
- 更准确的表述是：**优化器的边际价值 ≈ 它能识别的知识缺口大小 × target 能执行的比例**。9B 在两个 benchmark 上都能执行更多策略，因此 DeepSeek 的增益更大（SkillOpt +26 题）或至少持平（GEPA +5 题）；4B 的 cell 级缺口同样能被补上，但 sheet/推理/格式执行会打折。

---

## 5. 机制与假说

| 假说 | 内容 | 证据 |
|---|---|---|
| H1 共享程序池 | 强 optimizer 提供的 cell 级/API 知识对 4B 与 9B 的增益近似固定 | 两边 cell 都 +18（+9.3pp） |
| H2 容量门控 | sheet/结构、非补零推理的收益受 target 容量限制 | 4B sheet +2 vs 9B +8；GEPA 非补零 15 vs 19/35 |
| H3 格式税独立 | GEPA 总分被输出格式主导，可制造“小模型反而更高分” | 4B+9B 0.5111 > 9B+9B 0.4444，但非补零 17 < 20/35 |
| H4 反馈路径依赖 | 同一 optimizer 的策略由“task 哪些题错”决定；小模型暴露的失败类型不同，得到的补丁不同 | 9B 的 train 第 7 题已对 → 没看到补零失败；4B 同一 minibatch 失败 → 学会补零 |
| H5 吸收 vs 破坏 | 4B 需要显式示例、吸收慢、保留率低；9B 执行通用清单、吸收快、但宽 prompt 增加 churn/截断 | SkillOpt step1 接受/拒绝；保留率 75% vs 63%；GEPA 翻转相同但截断 60 vs 74 |

一句话：**固定大模型优化器时，4B 与 9B 的“可补知识”相近（cell +18），差别在“可转化能力”——9B 能把知识转化为 sheet/推理收益，4B 更容易被格式、超时和指令长度卡住；而两者最终得到什么补丁，又反过来由各自暴露的失败决定。**

---

## 6. 局限

- 每个 arm 单 seed；GEPA 45 题、SkillOpt 40 题 val，1 题分别 2.2pp / 2.5pp，p 值与小数点后两位都不稳健。
- 9B 同一初始技能的 test 重测在两次 run 间差 7 题（72 vs 79），跨 run 的 final 差值（105 vs 87）需先扣掉这部分噪声；本报告以同 run 配对翻转为主证据。
- 4B 与 9B 的 TP 不同（1 vs 4），4B final 仍有 19 个 timeout；4B 的“优化空间”有一部分被基础设施压住，不能全归因于模型能力。
- SkillOpt 的 val gate 是 40 题严格 `>`，step 6/7/8 多次“打平被拒”；best 主要来自 slow update + 最终复核，单步接受的统计功效很低。
- GEPA 的 `ContainsAnswerEvaluator` 对格式极敏感；补零税使“总分”不能直接当作数学能力。
- DeepSeek 的补丁/技能含训练任务 ID（9B 23 处、4B 19 处），属轻度记忆；test/val 是 held-out，提升仍算真实，但存在分布相似性风险。
- 未做多 seed、未做“同一失败集喂给两个 target”的受控实验；H4 的因果强度是观察性的。

---

## 7. 产物索引

- GEPA 9B+DeepSeek：`runs/gepa_aime_local_9b_deepseek_full/`（`gepa_state.bin`、`run_log.txt`、`candidates.json`、`generated_best_outputs_valset/`）；日志 `runs/gepa_aime_local_9b_deepseek_full_20261211.log`
- SkillOpt 9B+DeepSeek：`skillopt/outputs/skillopt_spreadsheetbench_deepseek-ai-DeepSeek-V4.1-Flash-1017_20261211_215712/`（`summary.json`、`history.json`、`best_skill.md`、`test_eval_baseline/`、`test_eval/`、`slow_update/`）；日志 `runs/skillopt_9b_deepseek_full_20261211.log`
- 既有对照：`runs/gepa_aime_local_{dual9b_full,4b9b_full,dual4b_full,4b_deepseek_full}/`；`skillopt/outputs/skillopt_spreadsheetbench_{qwen3.5-9b_20261123_221451,qwen3.5-9b_20261124_080411,qwen3.5-4b_20261203_210555,deepseek-ai-DeepSeek-V4.1-Flash-1017_20261204_114758}/`
- 相关分析：`reports/GEPA_analysis_dual9b_vs_4b9b_20261124.md`、`reports/skillopt_dual9b_vs_4b9b_analysis.md`、`reports/deepseek_optimizer_benefit_20261204.md`
