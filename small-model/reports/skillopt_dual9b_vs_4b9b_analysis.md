# SkillOpt 小模型复现：双 9B vs 4B+9B vs 双 4B vs 4B+DeepSeek 对比分析报告

- 数据集：SpreadsheetBench Verified 400（论文联 80/40/280 split，`verified_400` 原始表）
- 优化器：A/B 组相同（`qwen3.5-9b` @8001）；C 组为 `qwen3.5-4b` @8002（2026-12-03 新增）；D 组为 `deepseek-ai/DeepSeek-V4.1-Flash-1017` @Featherless（2026-12-04 新增，远端 API）
- 目标模型：A 组 `qwen3.5-9b` @8001（双 9B）；B 组 `qwen3.5-4b` @8002（4B target）；C 组 `qwen3.5-4b` @8002（双 4B）；D 组 `qwen3.5-4b` @8002（4B target）
- 任务提示协议：codegen agent，`mode=multi`，`max_turns=30`，`exec_timeout=600s`，`workers=24`，temperature=0，thinking disabled
- 运行目录：
  - A：`skillopt/outputs/skillopt_spreadsheetbench_qwen3.5-9b_20261123_221451/`
  - B：`skillopt/outputs/skillopt_spreadsheetbench_qwen3.5-9b_20261124_080411/`
  - C：`skillopt/outputs/skillopt_spreadsheetbench_qwen3.5-4b_20261203_210555/`
  - D：`skillopt/outputs/skillopt_spreadsheetbench_deepseek-ai-DeepSeek-V4.1-Flash-1017_20261204_114758/`
- 日志：`runs/skillopt_local_9b_full_20261123_221450.log`、`runs/skillopt_local_4b9b_full_20261124_080411.log`、`runs/skillopt_local_dual4b_full_20261203.log`、`runs/skillopt_4b_deepseek_full_20261204_114757.log`

> 本报告的所有数字都可从上述运行目录的 `history.json`、`steps/step_*/step_record.json`、`steps/step_*/rollout/results.jsonl`、`test_eval*/results.jsonl`、`slow_update/`、`meta_skill/` 直接复算。两个额外审计（超时任务真实正确率、答案区公式串）用仓库自带 `compare_workbooks` / `openpyxl` 离线完成。

---

## 0. 摘要（先给结论）

| 组 | 初始技能 test | best-on-val test | final/last test | 净变化 | 配对 McNemar |
|---|---:|---:|---:|---:|---:|
| A 双 9B | **0.2571** (72/280) | 0.2750 (77/280) | **0.3107** (87/280) | **+5.4 pt（+15 任务）** | +41/−26，p=0.086 |
| B 4B+9B | **0.1679** (47/280) | 0.1643 (46/280) | **0.1571** (44/280) | **−1.1 pt（−3 任务）** | +24/−27，p=0.780 |
| C 双 4B | **0.1964** (55/280) | 0.1714 (48/280) | **0.1857** (52/280) | **−1.1 pt（−3 任务）** | +24/−27，p=0.780 |
| D 4B+DeepSeek（新增） | **0.1750** (49/280) | **0.2464** (69/280) | **0.2464** (69/280) | **+7.1 pt（+20 任务）** | +38/−18，**p=0.010** |

五句话：

1. **A 组方向性有效但不显著**：final 技能在 280 条 held-out test 上净 +15 任务，p≈0.086；中间步（best 相对 baseline）p=0.62，完全在噪声内。
2. **B 组没有提升**：final 技能反而略降，p=0.78，属于纯噪声。
3. **C 组（双 4B）同样没有提升，而且 8 个训练步全部被门控拒绝**：final test 0.1964→0.1857（−1.1pt，+24/−27，p=0.78），与 B 组幅度相同。C 组的 best-on-val 技能与 baseline 技能**逐字节相同**（md5=`81ed52fa…`），但两次 test 评测相差 7 题（0.1964 vs 0.1714）——这直接把“同技能重测噪声”量化为 ±7 任务（±2.5pt）。
4. **D 组（4B target + DeepSeek optimizer）是唯一统计显著的提升**：test 0.1750→0.2464（+20 任务，p=0.010），cell-level 20/193→38/193（+18），sheet-level 29/87→31/87（+2）。它说明“优化器容量决定上限”在 4B target 上也成立：4B/9B 优化器都产不出正确方向的持久补丁，DeepSeek 可以。
5. **四组配置的共性是“优化器容量决定上限”**：A 组 9B 优化器能产出被接受的策略型补丁（+15 任务）；B 组 9B 优化器被 4B 的语法/数据错误带偏（−3）；C 组 4B 优化器连一个超过 baseline 的候选都产不出来（8/8 reject）；D 组把 optimizer 换成 DeepSeek 后从 −1.1pt 翻到 +7.1pt。**SkillOpt 的四组结论与 GEPA 的双 4B/DeepSeek 结论共同指出：流程可复现，但优化器是收益的主瓶颈；差异在于 GEPA 的瓶颈偏推理，SkillOpt 的瓶颈偏程序性知识。**

---

## 1. 实验设置与可比性

### 1.1 四组的配置

| 项 | A 组 | B 组 | C 组 | D 组（新增） |
|---|---|---|---|---|
| target | `qwen3.5-9b` @8001（TP=4，4 卡） | `qwen3.5-4b` @8002（**TP=1，1 卡**） | `qwen3.5-4b` @8002（TP=1，1 卡） | `qwen3.5-4b` @8002（TP=1，1 卡） |
| optimizer | `qwen3.5-9b` @8001 | `qwen3.5-9b` @8001（相同） | **`qwen3.5-4b` @8002** | **`deepseek-ai/DeepSeek-V4.1-Flash-1017` @Featherless** |
| 训练集 / 步数 | 80 条，4 epoch × 2 步 = 8 步 | 相同 | 相同 | 相同 |
| batch / minibatch | 40 / 8 | 相同 | 相同 | 相同 |
| 选择集 val | 40 条（`sel_env_num=0` → 全量） | 相同 | 相同 | 相同 |
| test | 280 条 | 相同 | 相同 | 相同 |
| wall / 调用 / tokens | 19,906 s / 4,701 / 35.66 M | 32,013 s / 5,255 / 39.79 M | 29,811 s / 5,721 / 34.97 M | 25,790 s / 4,310 / 36.93 M |
| 训练 rollout 协议 | `use_eval_feedback=True`（带金标自校验，最多 30 轮，600 s） | 相同 | 相同 | 相同 |
| 评测协议 | 单次执行（无金标反馈） | 相同 | 相同 | 相同 |

单变量对照：**A → B** 只改变 target 模型（9B→4B，optimizer 固定 9B）；**B → C** 只改变 optimizer 模型（9B→4B，target 固定 4B）；**B → D** 与 **C → D** 只改变 optimizer（本地 9B/4B → Featherless DeepSeek，target 固定 4B）。A/C、A/D 同时包含 target 与 optimizer 两个变量，只作整体参考。

仍有两处不对称：(1) 4B 服务用 `--tensor-parallel-size 1`（1 张卡），9B 用 `-tp 4`（4 张卡），两者 `--max-num-seqs 8`；(2) D 的 optimizer 走 Featherless 远端，不占 8002 的并发，而 C 的 4B optimizer 与 target 共用 8002。这会影响吞吐与超时率，必须在归因时扣除（见 3.2）。

### 1.2 门控与训练循环的结构

- 每步：40 条 train rollout → optimizer（A/B 为 9B，C 为 4B，D 为 DeepSeek）反思产出 patch → 应用到候选技能 → 候选在 40 条 val 上评测 → 门控。
- 门控规则（`skillopt/evaluation/gate.py:200-201`）：`cand > current` 则 accept；`cand > best` 则 accept_new_best；否则 reject。**没有最小改进阈值、没有多 seed 平均、没有置信区间**。注意比较对象是 `current`，不是 `best`；D 的 step 6 候选 0.25 与 current 0.25 打平，因此被拒。
- 每 epoch 结束有 slow update：跨 epoch 纵向对比生成一段"慢记忆"，在 `slow_update_gate_with_selection=false`（默认）下**强制注入 current 技能**，然后重新在 val 上测一次（`trainer.py:2061`、`:2087`）。best 技能不被注入。
- 每 epoch 还有 meta skill：optimizer 总结"如何写补丁"的元指导，注入下一轮反思提示。

---

## 2. 结果

### 2.1 test 总分、置信区间与显著性

| 组 | 技能 | hard | 95% CI（Wilson） |
|---|---|---:|---|
| A | 初始 S₀ | 0.2571 | 0.209–0.311 |
| A | best-on-val（step1） | 0.2750 | 0.225–0.331 |
| A | **final/last（v0008）** | **0.3107** | 0.259–0.367 |
| B | 初始 S₀ | 0.1679 | 0.129–0.216 |
| B | best-on-val（step1） | 0.1643 | 0.126–0.212 |
| B | **final/last（v0008）** | **0.1571** | 0.119–0.204 |
| C | 初始 S₀ | **0.1964** | 0.154–0.247 |
| C | best-on-val（step 0，与 S₀ 同文本） | 0.1714 | 0.132–0.220 |
| C | **final/last（v0008，slow e2 注入）** | **0.1857** | 0.145–0.235 |
| D | 初始 S₀ | 0.1750 | 0.135–0.224 |
| D | best-on-val（step 8，final 提升为 best） | 0.2464 | 0.200–0.300 |
| D | **final/last（v0008 + slow e4）** | **0.2464** | 0.200–0.300 |

配对（同一 280 条，McNemar 精确检验）：

| 对比 | A 组 | B 组 | C 组 | D 组 |
|---|---|---|---|---|
| baseline → final | +41 / −26，p=0.086 | +24 / −27，p=0.780 | +24 / −27，p=0.780 | **+38 / −18，p=0.010** |
| baseline → best | +35 / −30，p=0.620 | +24 / −25，p=1.000 | +23 / −30，p=0.410 | **+38 / −18，p=0.010** |
| best → final | +38 / −28，p=0.268 | +20 / −22，p=0.878 | +26 / −22，p=0.666 | 0 / 0（same skill） |

**解读**：A 组的提升集中在"慢更新累积后的 final 技能"，而不是单步补丁；单步 best 相对 baseline 的提升（+5 任务）与噪声不可区分。B、C 组三个比较全部落在噪声内。A 组即使最终 +15 任务，也只有 p≈0.09——单 seed、单次运行的证据强度有限。**D 组是四组里唯一 p<0.05 的：baseline 0.1750 → final 0.2464（+20 任务，p=0.010），且 best 与 final 同一技能（step 8 复核提升），没有"best 好、final 差"的漂移。**

**C 组的关键异常**：C 的 best-on-val 技能就是初始技能（`best_step=0`，`best_skill.md` 与 `initial.md` 的 md5 同为 `81ed52fa…`）。因此 `baseline→best` 的 +23/−30 不是技能变化，而是**同一文本的两次独立评测**，翻转 53/280（19%），净值 −7 任务（−2.5pt）。这给出本报告最直接的噪声地板：**同技能重测可差 7 题**。C 的 final 技能则来自 epoch 2 slow update 的强制注入（5,136 B），与 baseline 不同，但净值仍是 −3 任务。

### 2.2 逐任务翻转：四组都在"大洗牌"

| 组 | 稳定 pass | pass→fail | fail→pass | 稳定 fail | 翻转总数 |
|---|---:|---:|---:|---:|---:|
| A | 46 | 26 | 41 | 167 | 67 / 280（24%） |
| B | 20 | 27 | **24** | 209 | **51 / 280（18%）** |
| C | 28 | 27 | 24 | 201 | 51 / 280（18%） |
| D | 31 | 18 | **38** | 193 | 56 / 280（20%） |

B 组 baseline 只有 47 个 pass，其中 **27 个（57%）换技能后翻车**；新技能又救回 24 个，净 −3。C 组 baseline 55 个 pass，同样丢 27、救回 24，净 −3。A 组 pass 集合 72 个，丢 26（36%），救回 41。D 组 baseline 49 个 pass，丢 18（37%），救回 38，净 **+20**。这说明：**技能文本对 4B 的行为扰动是"重排级"的**——4B 对指令高度敏感；A/B/C 的重排没有带来净收益，C 组连"best 技能与 baseline 同文本"都能重排出 +23/−30；**D 组仍然是重排（18 个 pass 翻车），但净增益首次显著为正。**

三技能各自的通过集合并集（oracle 上界）：

| 组 | baseline | best | final | 三者并集 | 三者交集 |
|---|---:|---:|---:|---:|---:|
| A | 72 | 77 | 87 | **130** | 31 |
| B | 47 | 46 | 44 | **84** | 13 |
| C | 55 | 48 | 52 | **91** | 15 |
| D | 49 | 69 | 69 | **87** | 31 |

A 组存在 43 个"至少某个技能能解"的互补任务；B 组只有 84−47=37 个新解出但总体被等量丢失抵消；C 组并集 91 vs baseline 55，差 36，但交集只有 15，说明 4B 的三种技能几乎在解不同的题。D 组并集 87 vs baseline 49，差 38（等于 fail→pass 数），交集 31（等于稳定 pass 数）——**D 是四组里唯一"并集增量基本转化为净增量"的配置**（净 +20）。

### 2.3 分类别（真分母 193 cell / 87 sheet，不受超时剔除影响）

| 组 | cell baseline→final | sheet baseline→final |
|---|---|---|
| A | 42/193=0.218 → **50/193=0.259（+8）** | 30/87=0.345 → **37/87=0.425（+7）** |
| B | 28/193=0.145 → **22/193=0.114（−6）** | 19/87=0.218 → **22/87=0.253（+3）** |
| C | 26/193=0.135 → **27/193=0.140（+1）** | 29/87=0.333 → **25/87=0.287（−4）** |
| D | 20/193=0.104 → **38/193=0.197（+18）** | 29/87=0.333 → **31/87=0.356（+2）** |

A 组两类都涨；B 组 cell-level 掉了 6 个，只有 sheet-level 略涨；C 组 cell-level 几乎持平（+1），sheet-level 掉了 4 个；D 组 cell-level 大涨 +18，sheet-level 只 +2。B 组技能主要想解决 cell-level（多数失败是缺值/错值），结果适得其反；C 组的 slow-update 技能是一份通用 openpyxl/pandas 手册，对 sheet-level 的结构性操作反而更弱。**D 的增益高度集中在 cell-level，说明 DeepSeek 补上的是"单元格级语义/API 知识"；sheet-level 需要跨行/跨表的结构规划，4B target 的容量与 D 技能都没有把它补起来——这是后文 task vs optimizer 分工的直接证据。**

### 2.4 训练门轨迹（40 条 val，1 条 = 2.5 pt）

| 步 | A 候选 val | A 动作 | B 候选 val | B 动作 | C 候选 val | C 动作 | D 候选 val | D 动作 |
|---|---:|---|---:|---|---:|---|---:|---|
| baseline | 0.225 | — | 0.175 | — | 0.175 | — | 0.125 | — |
| 1 | **0.350** | accept_new_best | **0.250** | accept_new_best | 0.150 | reject | 0.125 | reject |
| 2 | 0.275 | reject | 0.175 | reject | 0.125 | reject | **0.150** | accept_new_best |
| 3 | 0.275 | reject | 0.200 | reject | 0.175 | reject | **0.175** | accept_new_best |
| 4 | 0.250 | reject | 0.225 | reject | 0.150 | reject | 0.175 | reject |
| 5 | 0.300 | accept | 0.100 | reject | 0.100 | reject | 0.150 | reject（current=0.25） |
| 6 | 0.300 | reject | 0.125 | reject | 0.150 | reject | 0.250 | reject（与 current 0.25 打平） |
| 7 | 0.250 | reject | 0.175 | accept（slow update 把 current 拉到 0.15 后） | 0.175 | reject | 0.125 | reject |
| 8 | 0.275 | reject | 0.150 | reject | 0.150 | reject | 0.125 | reject |
| slow e2 | 0.225（0.35→0.225） | force | 0.250（0.25→0.25） | force | **0.200（0.175→0.20）** | force | **0.250（0.20→0.25）** | force |
| slow e3 | 0.300（0.30→0.30） | force | **0.150（0.25→0.15）** | force | no_content | — | 0.300（0.20→0.30），重测 0.125 | force |
| slow e4 | 0.350（0.30→0.35） | force | 0.175（0.175→0.175） | force | no_content | — | 0.300（0.40→0.30），重测 0.25 | force |

A 的 final 技能包含 epoch4 的慢更新，val 从 0.30 回到 0.35；B 的慢更新在 epoch3 把 current 从 0.25 打到 0.15，final 只有 0.175。**B 的最终技能不是它见过的最好技能**（best=0.25 在 step1）。C 更极端：**8 个 step 候选全部低于 baseline（0.10–0.175 vs 0.175），没有一次 accept**；current 仅靠 epoch2 的 slow update 强制注入升到 0.20，epoch3/4 的 slow update 均为 `no_content`。C 的 final 技能虽在注入时 val 0.20，训练结束时重测只有 0.15——同一文本，5pt 摆动。

D 的轨迹与 B/C 不同：step 2/3 连续两次 accept，把 current/best 从 0.125 推到 0.175；step 5 时 current 已被 slow e2 强制注入到 0.25，因此 0.15 被拒；step 6 候选 0.25 与 current 0.25 打平（门控是严格 `>`），再次被拒；之后 step 7/8 与 slow e3 的重测都在 0.125–0.30 间摆动。**D 的最终 best（0.275）不是任何 step 补丁，而是 epoch4 slow update 注入后、在最终复核时被提升的**——与 A 类似，真正的增益来自"accepted steps + slow update + 最终复核"的组合，而不是单步补丁。

### 2.5 技能演化

| 组 | 版本数 | 字符增长 | 最终 system prompt | 最终技能的关键新增 |
|---|---:|---|---:|---|
| A | v0000–v0008 | 1,594 → 13,084 B | 13,662 chars（≈3.9k tok） | 合并单元格、删行倒序、**"在 Python 里算值，绝不写公式串"** |
| B | v0000–v0008 | 1,594 → 11,447 B | 12,025 chars（≈3.4k tok） | API 速查表、Common Pitfalls、**"Formula Construction"（教写公式串）**、日期转换（含 off-by-one） |
| C | v0000–v0008 | 1,594 → 5,136 B（唯一一次大改来自 slow e2） | 5,136 chars（≈1.3k tok） | openpyxl/pandas 工作流模板、Common Pitfalls、**"Formula Construction"（教写公式串）**；无日期 off-by-one |
| D | v0000–v0008 | 1,594 → **20,778 B（13×）** | 22,950 chars（≈5.7k tok） | 公式 vs 计算值、openpyxl API 陷阱、清除 fill、inspect-before-write、12 条战略规则；19 处训练任务 ID |

C 的技能最短（5.1 KB），因为 8 个 step 补丁全部被拒，只有 epoch2 的 slow update 注入了一次通用手册（`SLOW_UPDATE_START/END` 段），之后 v0005–v0008 逐字节相同。**它没有机会像 B 那样在 8 步里累积 11 KB 的补丁，也没有出现 B 的日期 off-by-one**；但“Formula Construction”这一毒性条目仍在（5.1 节里它与评测器 `data_only=True` 冲突），这可能是 C 的 sheet-level 掉 4 题的部分原因。

D 的技能最长（20.8 KB，约为 C 的 4 倍、A 的 1.6 倍），但它是四组里唯一 test 显著提升的——**“技能越长越干扰 4B”不是普遍规律，内容极性比长度更关键**。D 的 22,950 字符 system prompt 让每次 rollout 平均 prompt tokens 升到约 6.8k（A 5.0k、B 5.2k、C 4.0k），4B 仍能执行；代价是更高的上下文成本与 74 次截断（见 GEPA 报告的同类现象）。但 D 也混入了 19 处训练任务 ID（如 "regression: Tasks 50916, 31011"），属于轻度记忆；test 是 held-out，仍能 +7.1pp，说明主要增益来自通用规则而非背题。

---

## 3. 归因分析（代码结构 + 设计）

### 3.1 训练与评测协议不一致：训练在教"修复"，评测量"一次通过"

**代码事实**：训练 rollout 调用时显式传 `use_eval_feedback=True`（`skillopt/engine/trainer.py:1268`）；该参数把金标路径交给 agent（`codegen_agent.py:737` 一带），于是 `run_multi` 的循环变成（`codegen_agent.py:703-776`）：

1. LLM 出代码 → 执行；
2. 若执行成功且**评测通过** → 停止（`break`）；
3. 若执行成功但**评测不通过** → 回传"哪些单元格错"（不含期望值）→ 再来一轮；
4. 最多 `max_turns=30`，总 deadline 600 s。

而 selection/test 评测不传该参数，执行成功即 `break`——**单次通过**。

**数据**：

| 指标 | A 组 | B 组 | C 组 |
|---|---:|---:|---:|
| 训练成功轨迹中需要 >1 轮的比例 | 95/156 = **61%** | 59/82 = **72%** | 73/100 = **73%** |
| 训练成功轨迹平均轮数 | 2.63 | 3.00 | 3.43 |
| 非超时失败轨迹平均轮数 | 11.2 | 10.5 | 11.4 |
| 训练超时轨迹（对话可见）平均轮数 | 8.2 | 6.4 | —（超时结果未记 turns） |
| 训练 rollout hard（含超时） | 0.35–0.60 | 0.18–0.40 | 0.20–0.375 |
| 单次评测 test hard | 0.257 | 0.168 | 0.196（baseline）/ 0.186（final） |

**含义**：训练阶段的 hard 分数是"最多 30 轮修复后是否通过"，比评测的"一次通过"容易得多；反思补丁学习的是"如何从错误反馈里爬出来"，而 test 度量的是"第一次就做对"。B 组 72%、C 组 73% 的成功都靠修复循环，因此它们学到的技能对单次评测的迁移更差。这不是 4B 独有，但 4B 的依赖程度更高；C 组甚至因为 4B 优化器产不出可接受补丁，连“学习修复”的机会都没有转化为技能更新。

### 3.2 超时、线程泄漏与算力不对称：B/C/D 组的训练信号更少、更偏、更慢

**代码事实**：批量 rollout 用 `ThreadPoolExecutor(max_workers=24)`（`rollout.py:983`），每个任务的启动时间记在 `started_at`（`:932`），主循环每 5 s 检查一次，超时就把 future 从 `pending_futs` 摘掉（`:1003-1013`）：

```python
for fut in timed_out:
    pending_futs.remove(fut)
    fut.cancel()          # 运行中的线程无法取消
    _record(_timeout_result(futs[fut]), finished)
finally:
    ex.shutdown(wait=False, cancel_futures=True)  # 不等待，线程继续跑
```

`fut.cancel()` 对**已开始执行**的任务返回 False，线程继续调用 vLLM；`shutdown(wait=False)` 直接返回。所以**每个超时任务都会把一条仍在运行的修复循环泄漏到后续阶段**，与下一批 rollout / 反思 / 评测抢 `max-num-seqs=8` 的并发额度。

**数据**：

| 指标 | A 组 | B 组 | C 组 | D 组 |
|---|---:|---:|---:|---:|
| 训练 rollout 超时 / 总 | **125/320 = 39.1%** | **200/320 = 62.5%** | **180/320 = 56.3%** | **184/320 = 57.5%** |
| 已完成任务中的 pass 率 | 156/195 = **80.0%** | 82/120 = **68.3%** | 100/140 = **71.4%** | 105/136 = **77.2%** |
| 每步 selection 评测耗时（均值） | ~296 s | ~580 s（≈2×） | ~556 s（≈1.9×） | ~599 s（≈2×） |
| 每步超时趋势 | 21→16→17→19→15→14→13→**10**（下降） | 23→22→22→27→**30**→27→24→25（不降） | 24→21→23→23→22→20→24→23（不降） | 23→22→19→24→22→24→28→22（不降） |
| 超时任务最终产物实际正确率（离线复核） | 1/124 = 0.8% | 3/171 = 1.8% | —（本次未复核） | —（本次未复核） |
| 服务配置 | 9B TP=4，max-num-seqs=8 | 4B **TP=1**，max-num-seqs=8 | 4B **TP=1**，max-num-seqs=8 | 4B **TP=1**，max-num-seqs=8；optimizer 远端 |

**含义**：

- 超时任务绝大多数是**真失败**（修复 6–8 轮仍不对），不是"慢但正确"，所以没有把正确答案误判为失败；但它们的**评分被记为 0**，且占用了 600 s 的 worker 时间。
- 4B 修得更多、修得更久、服务只有 1 张卡 → B/C/D 超时率 62.5%/56.3%/57.5%，且泄漏线程把后续评测也拖慢（约 2×）。A 组的超时随技能变好而下降到 10，说明它确实在"学会少犯错"；B/C/D 组都停在 19–28，说明技能没有减少修复需求。
- 这构成了**信号量差异**：B 组每步只有约 15–18 条已完成轨迹进入反思（40 条里 62.5% 超时），C 组约 17–19 条（56.3% 超时），D 组约 17 条（57.5% 超时），且都偏向容易题。
- **D 的 +20 任务不能归因于"更多/更干净的训练信号"**：它的超时率与 C 几乎相同（57.5% vs 56.3%），只比 B 少 5pp；每步进入反思的轨迹数量也与 B/C 同量级。D 是在同样脏的信号上产出更好的补丁——差异在 optimizer 的归纳/诊断能力，而不是算力或数据量。

### 3.3 失败类型不同 → 优化器给出不同方向的补丁

反思阶段把失败/成功分别按 8 条一组切 minibatch（`gradient/reflect.py:592-597`），对每组跑一次 analyst。analyst 自己的 `failure_summary` 归类统计（**注意：这是 optimizer 自己的分类，标签本身就反映它的诊断框架**）：

| failure_type | A 组（9B opt） | B 组（9B opt） | C 组（4B opt） | D 组（DeepSeek opt） |
|---|---:|---:|---:|---:|
| `rule_ignored`（规则被忽略/执行不到位） | 272 | 226 | 317 | 77 |
| `rule_wrong`（用错规则） | 6 | **19** | **35** | **0** |
| `data_exploration`（没读够数据） | 4 | **29** | 16 | **100** |
| `code_error`（代码语法/API 错误） | **2** | **20** | **90** | **86** |
| `rule_missing`（技能没覆盖） | — | — | 62 | **110** |

**含义**：A 组的失败几乎全是"知道该做什么但没做到"（语义/执行层）；B 组有 10× 的 `code_error` 和 7× 的 `rule_wrong`；C 组的 `code_error` 进一步升到 90（A 的 45×、B 的 4.5×），`rule_wrong` 也升到 35。D 组则把绝大多数失败归为 `rule_missing`（110）与 `data_exploration`（100），`rule_wrong` 为 0——**DeepSeek 的诊断框架是"技能缺了哪条规则/数据没读够"，而不是"API 写错了"**。这直接决定了补丁形态：

- A 组（9B target + 9B optimizer）→ **策略型**：合并单元格处理、删行倒序、动态遍历、**"在 Python 里算值，绝不写公式串"**；
- B 组（4B target + 9B optimizer）→ **手册型**：`Correct openpyxl API Usage`、`Common Pitfalls`、`Formula Construction`（教怎么拼公式字符串）、日期转换代码；
- C 组（4B target + 4B optimizer）→ **更浅的手册型 + 更差的候选**：4B 优化器同样把失败总结成 API 手册（final 技能里的 `Formula Construction`），但它写出的补丁在 40 条 val 上全部低于 baseline（0.10–0.175 vs 0.175），8/8 被拒；唯一进入 final 的大段文本来自 slow update 的整体重写，而不是 step 补丁。
- D 组（4B target + DeepSeek optimizer）→ **决策规则型**：`Formulas vs. computed values`（默认写计算值）、`openpyxl API pitfalls`、`Inspect before you write`、12 条战略规则；**没有 `Formula Construction`，没有日期 off-by-one**，并把公式串失败从 53 降到 26（见 3.4）。

这组数据把“优化器容量”从推测变成了直接证据：**同样的 4B target 失败分布，9B 优化器至少能产出一个被接受、且在 test 上不亏的候选（B 组 step1 0.25/0.164），4B 优化器则一个都产不出来（C 组 8/8 reject），DeepSeek 优化器能把 test 从 0.1750 推到 0.2464（+20 任务）。**

### 3.4 补丁极性：A/D 组学到"算值"，B/C 组学到"写公式串"

**代码事实**：评测器用 `openpyxl.load_workbook(..., data_only=True)` 读单元格（`evaluator.py:121-122`），只比较 `answer_position` 范围内的**值**。openpyxl 不计算公式，因此**把公式字符串写进答案区，读出来一定是 `None`**，必然失败。

**四组技能的原文对照**：

- A 组 `skill_v0008.md`（`## CRITICAL GUIDANCE FOR FORMULA HANDLING AND DATA PROCESSING`）：
  > CORE PRINCIPLE: CALCULATE IN PYTHON, NEVER WRITE FORMULA STRINGS (UNLESS EXPLICITLY REQUESTED)
  > WRONG: `ws.cell(...).value = '=SUMIF(A:A, dept, C:C)'`
  > RIGHT: `ws.cell(...).value = sum_if_result`

- B 组 `skill_v0008.md:229-230`：
  > 3. **Formula Construction**: When building Excel formulas as strings:
  >    - Use f-strings carefully: `f'=SUMIF({col1}, {col2}, {col3})'`

- C 组 `skill_v0008.md`（slow e2 注入段）：
  > 5. **Formula Construction**: When writing formulas:
  >    - Use proper Excel syntax: `=SUMIFS(C:C,E:E,A1,F:F,B1)`
  >    - Use absolute references with `$`: `=$A$1`, `=$B$1`
  >    - Don't use Python-style syntax in formulas

- D 组 `best_skill.md`（`### Formulas vs. computed values`）：
  > openpyxl does **not** evaluate formulas... compute it in Python and write the **literal value**, not a formula string.
  > **Default to literal values.** Unless the instruction explicitly says "write a formula" / "insert a formula", the grader almost always compares the *computed value*.

C 与 B 一样被“写公式串”污染；D 恰好相反，明确把“默认写计算值”作为第一条决策规则。B 的日期 off-by-one 在 D 技能中 0 次出现（`grep 1899` = 0），`Formula Construction` 也是 0 次。

**离线审计**（统一脚本：对每个非超时失败任务的预测文件，检查 `answer_position` 区域是否含 `=` 开头的字符串；四组同一口径）：

| 组 | baseline 失败数 | 有公式串 | 占比 | final 失败数 | 有公式串 | 占比 | 变化 |
|---|---:|---:|---:|---:|---:|---:|---:|
| A | 207 | 60 | **29.0%** | 191 | 40 | **20.9%** | −20 |
| B | 216 | 49 | 22.7% | 201 | 54 | 26.9% | +5 |
| C | 211 | 55 | 26.1% | 209 | 71 | 34.0% | **+16** |
| D | 215 | 53 | 24.7% | 192 | 26 | **13.5%** | **−27** |

A 组把"公式串失败"砍掉三分之一（−20 个），这是它净 +15 的主要来源；B 组反而增加 5 个；C 组增加 16 个，与其技能里的 `Formula Construction` 完全一致（这解释了 C 的 sheet-level 掉 4 题）；**D 组砍掉 27 个（−51%），公式串占比从 24.7% 降到 13.5%，是四组里最大的单项机制性改善**。D 的 final test 净 +20 题；公式串减少 27 个，部分被 18 个 pass→fail 抵消。

（审计口径说明：失败数已排除 timeout；`answer_position` 无法解析/预测文件缺失的任务计入 skip，约占 2–4%；因此与上一版按 207/190、214/203 的旧表有 ±1–2 的差异，但 A/B 的方向与旧表一致。）

**另一个具体毒性补丁**：B 组 step1 的 `minibatch_fail_001.json` 引入、并一路保留到 v8 的日期转换：

```python
date_val = datetime(1899, 12, 30) + timedelta(days=int(val) - 1)
```

Excel 序列日期的标准换算是 `datetime(1899,12,30) + timedelta(days=serial)`，这里多减了 1 天，**整段日期全部偏一天**。A 组技能从未出现这段（`grep 1899` 在 A 组 8 个版本里为 0 次）。这体现了补丁合并阶段**没有正确性校验**——只检查"能否 apply"，不检查"内容是否正确"。

### 3.5 技能膨胀 vs 模型容量

| 组 | 初始技能 | 最终技能 | system prompt 增长 | 每次 rollout 平均 prompt tokens |
|---|---:|---:|---:|---:|
| A | 1,594 B | 13,084 B | 2,172 → 13,662 chars（**6.3×**，≈620→3,903 tok） | 5,019 |
| B | 1,594 B | 11,447 B | 2,172 → 12,025 chars（**5.5×**，≈620→3,435 tok） | 5,172 |
| C | 1,594 B | 5,136 B | 2,172 → 5,714 chars（**2.6×**，≈620→1,429 tok） | ≈3,980 |
| D | 1,594 B | **20,778 B** | 2,172 → 22,950 chars（**10.6×**，≈620→6,560 tok） | **6,785** |

技能通过 `_build_system` 直接拼在系统提示末尾（`codegen_agent.py:139-143`）。补丁操作以 `insert_after` 为主（A 组 62/74，B 组 41/55，D 组 55/64），几乎没有删除（B 组仅 1 次 `delete`，D 组 2 次 `replace`），所以技能**单调膨胀**。

对 9B，3.9k token 的系统提示仍可消化；对 4B，3.4k token 的"规则清单"更像干扰项：B 组训练里 `code_error` 与"规则被忽略"同时高企，且技能越长、cell-level 越差。C 组只膨胀到 1.4k token（比 B 短一半），test 仍然 −3 任务，说明**问题不只是长度，而是内容方向（手册型/公式串）与优化器容量**。

D 组给出了反例：**技能最长（20.8 KB，≈6.8k prompt tokens）却是唯一 test 显著提升的组**。所以“长技能干扰 4B”不是普遍规律；当新增内容是“公式 vs 计算值”“openpyxl API 陷阱”“先读后写”这类高精度、可执行的决策规则时，4B 能从中受益，长度成本被收益覆盖。但 D 已接近 4B 的舒适区边界：prompt tokens 比 A/B 高 30–35%，且 GEPA 同类实验里 DeepSeek 候选最长、截断最多（74 次）。**更准确的表述是“长度 × 精度 × target 容量”的交互，而不是单一的长度诅咒。**

### 3.6 门控统计功效不足 + 评测本身不确定

**代码事实**：门控只比较点估计（`gate.py:200`），val 只有 40 条 → **1 条 = 2.5 pt**，二项标准差在 p≈0.25 时约 0.069（≈2.8 条）。没有 margin、没有多种子、没有置信区间。

**同技能重测实验**（本次最硬的证据）：A 组的 final 技能 v0008 被评测了两次——一次是 slow update epoch4 注入后（`slow_update/epoch_04/selection_eval_injected/`），一次是训练结束时（`final_selection_eval/`）。两次的 **system prompt 与 user prompt md5 完全一致**（`3693297c…`、`b305df63…`），temperature=0、thinking disabled，仍是同一 40 条：

| 组 | 第一次 | 第二次 | 翻转 | 明细 |
|---|---:|---:|---:|---|
| A | 14/40 = 0.350 | 11/40 = 0.275 | **11 条（27.5%）** | 7 个 pass→fail，4 个 fail→pass |
| B | 7/40 = 0.175 | 8/40 = 0.200 | 5 条（12.5%） | 2 个 pass→fail，3 个 fail→pass |
| C | 8/40 = 0.200 | 6/40 = 0.150 | **6 条（15.0%）** | 2 个 pass→fail，4 个 fail→pass |

C 组这次重测的是 slow update epoch2 注入的同一文本（`slow_update/epoch_02/candidate_skill.md` 与 `skills/skill_v0008.md` md5 相同）；在 40 条 val 上从 0.200 掉到 0.150，纯判定翻转。更极端的是 C 的 test 层：`best_skill.md` 与 `initial.md` 逐字节相同，但两次 280 条 test 评测分别是 0.1964 与 0.1714（差 7 题，+23/−30）。

D 组没有直接的“同技能两次评测”，但有同类证据：slow e3 注入时记录前值 0.20→候选 0.30，重测 selection 只有 0.125；slow e4 记录 0.40→0.30，重测 0.25；最终 step 8 复核 0.275。**同一段 slow content 的 val 可在 0.125–0.30 间摆动**，说明 D 的最终 0.275 也带有 ±2.5–7.5pt 的不确定性；但 D 的 test 是 280 条、McNemar p=0.010，证据强度高于 val 门控。

**含义**：即使 temperature=0，在这套 vLLM 服务（continuous batching + 高并发）下，**同一输入的逐任务判定仍有 12–28% 的翻转率**，val 分数抖动 ±1–3 条（±2.5–7.5 pt），test 分数可抖动 ±7 条（±2.5 pt）。而门控接受的增益是：

- A step1：+5 条（勉强超出噪声）；
- A step5：+3 条（等于噪声）；
- B step1：+3 条（等于噪声）；
- B step7：+1 条（纯噪声）；
- C：0 次接受（8 个候选全部低于 baseline，最大 0.175 也只是打平）。
- D step2：+1 条（0.125→0.15）；step3：+1 条（0.15→0.175）；最终 slow e4 + 复核把 best 从 0.175 推到 0.275（+4 条），但同一 slow 文本的重测在 0.125–0.30 间摆动。

**结论**：门控在 40 条 val 上基本是在噪声里做决策。A 组能涨，主要靠"多次尝试里恰好有一次好补丁 + 慢更新累积"；B 组则是"在噪声里选了一个更差的技能"；C 组连候选都进不了门，只能靠 slow update 的强制注入改变技能。**D 组的单步接受同样很小（+1、+1），但它靠 2 个 accepted steps + 3 次 slow update + 最终复核累积出 +20 任务；这说明在噪声门控下，强 optimizer 的价值不在于"一次大胜"，而在于每次小胜的方向更正确、累积不跑偏。**

### 3.7 slow update 的强制注入：A 是增益，B 是伤害，C 是唯一通道，D 是主要载体

`slow_update_gate_with_selection: false`（默认）下，epoch 级"慢记忆"**不经门控**直接替换 current 技能中的一个字段（`trainer.py:2061`），然后重新测 val（`:2087`）。

| 组 | epoch2 | epoch3 | epoch4 | 净效果 |
|---|---:|---:|---:|---|
| A | 0.35 → 0.225（−） | 0.30 → 0.30（=） | 0.30 → **0.35（+）** | 最终回到峰值，final test 0.311（> best 0.275） |
| B | 0.25 → 0.25（=） | 0.25 → **0.15（−）** | 0.175 → 0.175（=） | 最终低于 step1 的 0.25，final test 0.157（< best 0.164） |
| C | 0.175 → **0.20（+）** | no_content（=） | no_content（=） | 唯一一次正增益来自 slow e2；final test 0.186（< baseline 0.196） |
| D | 0.20 → **0.25（+，selection 0.25）** | 0.20 → 0.30（+，重测 0.125） | 0.40 → 0.30（−，重测 0.25） | final best 0.275；slow 是主要知识载体，但重测噪声大 |

B 组的慢记忆一次性把 val 从 0.25 打到 0.15（4 个任务），且之后没有恢复；final 技能因此比 best 差。C 组相反：slow e2 把 current 从 0.175 拉到 0.20，但同文本在训练结束时重测只有 0.15（见 3.6），test 也只有 0.186。**这个机制在弱模型上既是唯一能改变技能的通道，也是噪声最大的通道**；A 组的正增益（epoch4 0.30→0.35）则发生在 9B 上，幅度更可靠。

D 组把 slow update 从“噪声通道”变成了“主要载体”：slow e2（4,950 字符）明确写出公式-string vs 计算值的决策规则，slow e3（8,233 字符）复盘“上一条规则有效，但过度计算导致 3 个回归”，slow e4（8,871 字符）继续补充占位符/大小写/引用单元格的边界。**D 的 final 20.8 KB 技能 = step2/3 的 accepted patches + slow e2/e3/e4 的纵向记忆 + 最终复核**；其中 slow 内容贡献了后半段的大部分知识。对比 B 的 slow e3 把 current 打到 0.15、C 的 slow e2 是唯一一次更新，D 的 slow update 是“越写越准”的，这取决于 optimizer 能否从纵向对比里提取正确的因果。**

### 3.8 meta skill 的路径依赖：从“修语法”到“改策略”

每 epoch 的 meta skill 会总结"如何写补丁"，注入下一轮反思：

- A 组 epoch4 meta：
  > PRIORITY: SIMPLICITY OVER ROBUSTNESS. Always prefer the simplest, most direct code...
  > DIRECT CELL ACCESS... Avoid over-engineering...
- B 组 epoch4 meta：
  > Edit Strategy: Prioritize minimal, targeted edits. **Preserve existing working sections (Lookup Optimization Pattern, Correct openpyxl API Usage)** as they are highly effective.
  > Patch Merging: ... ensure that critical sections ... are not overwritten.
- C 组 epoch4 meta（4B 优化器）：
  > **Hex Color Validation**: The most frequent failure mode ... was `ValueError: Colors must be aRGB hex values`. ... openpyxl requires 8-character hex strings (RRGGBBAA)...
  > **Attribute Access**: Multiple failures occurred due to missing attributes like `max_col`...
- D 组 epoch3 meta（DeepSeek）：
  > The previous meta skill's core principles (literal values over formulas, data-model-first structural edits, verification-before-save) held up: the formula-vs-value rule drove most of the 5 improvements (Tasks 379-36, 262-17, 10452, 108-24, 31915 all flipped to PASS by computing in Python).
- D 组 epoch4 meta（DeepSeek）：
  > The longitudinal comparison shows the skill is saturated on API pitfalls and general workflow, but still loses tasks to (a) agents writing formula strings when the grader reads computed values, (b) agents inventing/deriving values instead of reading the named reference cell, (c) agents writing placeholder/debug text into cells, (d) agents producing syntactically broken scripts from over-ambitious one-shot code...
  > The API-pitfall list is saturated and should not grow.

A 组的元指导在教"简化"；B 组的元指导在教"保住已有小节"——把早期（可能错误的）API 手册结构锁定下来，形成 path dependence；C 组的元指导退到更细的 API 语法层（hex 颜色格式、`max_col` 属性），与 C 组 `code_error=90`、8/8 候选被拒一致。**D 组的元指导在更高的抽象层做“因果复盘”**：哪条规则真的翻盘了（formula-vs-value 驱动 5 个改进）、哪些回归是过度计算造成的、哪类补丁已经饱和（API pitfalls 不再增长）、下一轮应该补哪类决策规则（占位符、大小写、named cell）。这是 D 能把 8 步训练变成“知识累积”而不是“随机游走”的核心机制。**

**优化器越弱，元技能越偏向“修语法”；优化器越强，元技能越偏向“改策略/定决策规则”。**

### 3.9 C 组（双 4B）专项：8 步零接受，技能只靠 slow update 改变

C 组把 optimizer 也换成 `qwen3.5-4b`（与 target 同端点 @8002），其余配置与 B 完全相同。结果是四组里最“安静”的一次：

| 观察 | 数值 |
|---|---|
| 8 个 step 候选 val | 0.150 / 0.125 / 0.175 / 0.150 / 0.100 / 0.150 / 0.175 / 0.150（baseline 0.175） |
| 门控 | **0 accept / 8 reject**，没有一个候选严格超过 baseline |
| best-on-val | 0.175（step 0，即初始技能；`best_skill.md` 与 `initial.md` md5 相同） |
| current 唯一一次变化 | slow e2 强制注入，val 0.175→0.200；同文本训练结束时重测 0.150 |
| final test | 0.1964 → 0.1857（−1.1pt，+24/−27，p=0.78） |
| cell / sheet（193/87 分母） | 26/193→27/193（+1）；29/87→25/87（−4） |
| 训练 rollout 超时 | 180/320 = 56.3%；已完成 100/140 = 71.4% pass |
| 每步 selection 评测 | 均值 556 s（A 的 1.9×） |
| 最终技能 | 5,136 B（A 13,084 / B 11,447），含 `Formula Construction`，无日期 off-by-one |

三个要点：

1. **4B 优化器产不出可接受候选**：8 个补丁在 40 条 val 上的得分全部 ≤ baseline，最好的一次只是打平（0.175）。对比 B 组（同 target、9B optimizer）：step1 就产出 0.25 并被接受，step7 又接受一次。**差异只在 optimizer，不在 target。**
2. **唯一技能更新通道是 slow update，而它噪声极大**：slow e2 的 5.1 KB 通用手册在注入时 val 0.20，训练结束重测 0.15；两者 md5 相同。也就是说，C 的“current 从 0.175 升到 0.20”在重测下并不成立。
3. **C 的最终 test 与 B 几乎同幅（−1.1pt），但基线更高**：C baseline 0.1964（55/280）> B 0.1679（47/280），final 0.1857（52/280）> B 0.1571（44/280）。两者净变化都是 −3 任务，均落在噪声内。**C 的绝对分数更高不能解读为“双 4B 更好”**——它只是同一 4B target 在不同运行里的基线波动（同技能 test 重测可差 7 题）。

### 3.10 D 组（4B target + DeepSeek optimizer）专项：大 optimizer 的增益从哪里来

D 组把 optimizer 换成 Featherless 的 `deepseek-ai/DeepSeek-V4.1-Flash-1017`（763B 级，$0.225/$0.90 每百万输入/输出 token），其余与 B/C 相同（4B target TP=1、80 train、8 steps、40 val、280 test）。

**结果**：

- val baseline 0.125 → final/best 0.275（+15pp）；test 0.1750 → 0.2464（+7.1pp，+38/−18，p=0.010）。
- cell 20/193→38/193（+18），sheet 29/87→31/87（+2）；formula-string 失败 53→26。
- 训练超时 57.5%、每步 selection ~599 s，与 B/C 同量级；**增益不是算力/数据红利**。

**轨迹（8 steps + 4 slow updates）**：

- step 1 0.125 reject；step 2 0.15 accept；step 3 0.175 accept；step 4 0.175 reject；step 5 0.15 reject（current 被 slow e2 拉到 0.25）；step 6 0.25 reject（与 current 打平）；step 7/8 0.125 reject。
- slow e1 placeholder；slow e2 4,950 字符、0.20→0.25；slow e3 8,233 字符、0.20→0.30（重测 0.125）；slow e4 8,871 字符、0.40→0.30（重测 0.25）；最终复核 0.275，提升为 best（step 8）。
- 最终技能 20,778 B = step2/3 accepted patches + slow e2/e3/e4 + 最终复核。

**实际优化内容**（技能 diff 的关键新增）：

- `### Formulas vs. computed values`：明确 openpyxl 不计算公式，默认写**字面值**，只有 instruction 明确要求公式时才写 `=...`。
- `### openpyxl API pitfalls`：`ws.max_row/max_column`、`delete_rows` 倒序、`ws['A1']` 返回 Cell、`iter_rows(values_only=True)` 返回 tuple、无 `cell.error` 等。
- `### Clearing cell fills safely`、`### Inspect before you write`、`### Robustness rules`、12 条 `Strategic guidance`（规则 1–12）。
- 没有 `Formula Construction` 毒性段，没有 1899 日期 off-by-one；含 19 处训练任务 ID（轻度记忆，但 test 是 held-out 仍有 +7.1pp）。

**机制**：

1. **诊断框架**：failure_summary 以 `rule_missing`（110）/`data_exploration`（100）为主、`rule_wrong`=0；DeepSeek 把失败看成“技能缺口/没读数据”，而不是“API 语法错”。
2. **补丁极性**：默认写计算值，直接命中评测器 `data_only=True`；公式串失败减半（53→26），是 +20 任务的最大单项来源。
3. **纵向复盘**：meta/slow update 会判断“上一条规则是否真的翻盘”（如 formula-vs-value 驱动 5 个改进）、“哪些回归来自过度计算”、“API pitfalls 已饱和，不要再加”，把 8 步训练变成知识累积。
4. **成本**：optimizer 79 次调用、3.21M/94k token，约 $0.81；wall 7.2 h（与 B/C 同量级）。**每 +1pp test 约 $0.11，性价比远高于本地 GPU 时间。**

**task vs optimizer 的分离**：

- 与 B/C 比（同 4B target）：optimizer 4B/9B→DeepSeek，test −1.1/−1.1 → +7.1；说明 optimizer 是 B/C 的瓶颈，且强 optimizer 能把“负收益”翻正。
- 与 A 比（9B target + 9B opt）：D 的 target 更弱，但 test 净增更大（+7.1 vs +5.4）；说明在**程序性知识缺口**上，optimizer 可以部分替代 target 容量。
- 但 D 的 sheet-level 只 +2（A +7），说明**结构规划类任务仍受 target 容量限制**；optimizer 补的是“单元格级语义知识”，不是“结构性推理”。

---

## 4. 结论：为什么 A/D 涨、B/C 不涨——task 与 optimizer 的分工

**A 组的有效链条**（证据强度：中）

失败以"规则被忽略"为主 → 反思产出策略型补丁 → 其中一条"用 Python 算值、不写公式串"精确命中评测器 `data_only=True` 的语义 → 答案区公式串失败 29.0%→20.9%（−20 个）→ 加上慢更新把 val 从 0.30 抬到 0.35 → test 净 +15（cell +8 / sheet +7）。但单步增益多在噪声内，整条链只有 p≈0.09 的统计支持。

**D 组的有效链条**（证据强度：中高；p=0.010）

4B target 的失败以 cell-level 公式/API 为主 → DeepSeek 诊断出 `rule_missing`/`data_exploration`（而不是 `rule_wrong`）→ 写出“默认写计算值 + openpyxl API pitfalls + inspect-before-write”的决策规则 → 公式串失败 24.7%→13.5%（53→26）→ cell test 20/193→38/193（+18），总 test +20（+7.1pp）。单步接受只有 step2/3 各 +1 条，但 slow e2/e3/e4 的纵向复盘把方向保持住；final 0.275 在 step 8 被提升为 best。**D 的增益不是“某一步的大胜”，而是“每一步都往正确方向小胜 + 纵向复盘不跑偏”。**

**B 组失效的四层叠加**（按贡献排序）

1. **补丁方向错**（最大可测项）：4B 的失败里 `code_error`/`rule_wrong` 高 10×/3×，9B 优化器把它们总结成 API 手册与"Formula Construction"；后者直接教模型往单元格写公式串，而评测器读值 → 公式串失败 22.7%→26.9%（+5），漏写 56→61。值错误虽降 23 个，仍被抵消。
2. **训练协议错位**：72% 的成功靠多轮修复，技能学到的是"修复能力"；评测是一次通过，迁移打折。
3. **门控在噪声上决策**：40 条 val，同技能重测就能翻 5–11 条；B 组两次接受分别只值 3 条与 1 条。slow update 又不设门（0.25→0.15），最终技能比 step1 更差。
4. **基础设施不对称与超时泄漏**：4B TP=1、24 workers / 8 seqs、超时线程继续跑 → 62.5% 训练超时、每步评测慢 2×、信号更少更偏；技能没有降低修复需求（超时率 23→25 不降），形成负循环。

**C 组失效的三层叠加**

1. **优化器容量不足**（决定性）：4B 优化器产出的 8 个候选全部 ≤ baseline（0.10–0.175），没有一次 accepted。同样看 4B 的失败，9B 优化器至少能在 step1 写出一个 0.25 的候选；4B 优化器写不出。
2. **失败分布更偏语法层**：`code_error` 90（A 的 45×、B 的 4.5×）、`rule_wrong` 35；4B 优化器把它们总结成更浅的 API 手册，而不是可迁移策略。公式串失败 26.1%→34.0%（+16），是四组里唯一显著恶化的。
3. **唯一技能更新通道是 slow update，且无法验真**：slow e2 的强制注入是 C 唯一一次 val 上升（0.175→0.20），但同一文本重测只有 0.15；test 最终 −3 任务。没有 accepted patch 意味着 C 连“在噪声里选一个候选”的机会都没有。

**四组对照的一句话**：A（9B target + 9B optimizer）与 D（4B target + DeepSeek optimizer）test 正向；B（4B + 9B optimizer）与 C（4B + 4B optimizer）负向。决定符号的不是 target 单独，也不是 optimizer 单独，而是 **optimizer 能否产出与评测器语义一致的补丁极性**：A/D 学到“写计算值”，B/C 学到“写公式串”。在本地预算（8 步、单 seed）下，论文“4B 也能受益”的结论在 4B+9B/4B+4B 上没有复现，但在 4B+DeepSeek 上复现了（+7.1pp，p=0.010）。

**task 与 optimizer 的分工（机制）**：

| 角色 | 决定什么 | 证据 |
|---|---|---|
| target | baseline、失败分布、结构规划上限 | A（9B）sheet +7；D（4B）sheet 只 +2；B/C 的 `code_error`/超时更高 |
| optimizer | 补丁极性、诊断框架、纵向复盘质量 | 同 4B target：4B/9B opt 学“公式串”，DeepSeek opt 学“写计算值”；公式串 55→71 vs 53→26 |
| 交互 | 强 optimizer 可补程序性知识，但不能补结构规划 | D cell +18 / sheet +2；A cell +8 / sheet +7 |

**假说（SkillOpt）**：

- **H1（补丁极性）**：optimizer 容量决定补丁极性；弱 optimizer 模仿表面症状（公式串/API 语法），强 optimizer 识别评测器语义（写值）。
- **H2（缺口匹配）**：optimizer 增益 ∝ target 的程序性知识缺口；结构/规划缺口不受益（D sheet 持平）。
- **H3（纵向复盘）**：slow/meta 的价值取决于 optimizer 能否做因果归因；强 optimizer 的 slow update 是知识累积，弱 optimizer 是噪声/伤害。
- **H4（长度×精度）**：技能长度不是主因；高精度决策规则可以抵消长度成本（D 20.8 KB 仍 +7.1pp，B 11.4 KB 却 −1.1pp）。

与 GEPA 报告的 H1/H2 对应：两个 benchmark 都支持“optimizer 补知识、target 定推理/结构上限”的框架；区别是 GEPA 的缺口偏推理，SkillOpt 偏程序性知识。

---

## 5. 探索与优化方向

### 5.1 立刻可做、成本最低、信息量最大

1. **技能迁移实验（最便宜的关键对照）**：直接把 A 组和 D 组的 `best_skill.md` 分别喂给 4B，在 280 条 test 上各评一次（单次 ≈20–30 min，无需训练）。这能一刀切开两个假设：
   - 若 4B + A/D 技能 ≈ 0.25–0.31（接近 9B 水平）→ 问题在**优化信号/补丁质量**；
   - 若 4B + A/D 技能仍 ≈ 0.16 → 问题在**4B 的容量/指令遵循**，与优化器无关。
   D 技能（20.8 KB）尤其值得测：它能区分“4B 只是不能自己写出好技能”还是“4B 连好技能也执行不了”。

2. **修超时泄漏（工程）**：把 rollout 的执行体换成**可杀死的进程池**（`multiprocessing` / `concurrent.futures.ProcessPoolExecutor` + terminate），或至少把 `workers` 降到 8 与 `max-num-seqs` 对齐；`exec_timeout` 从 600 提到 900–1200，或单独给训练 rollout 更长的 deadline。目标：把 4B 的 62.5% 超时压到 10% 以内，让每步 40 条里 35+ 条可用。

3. **门控加噪（统计）**：`sel_env_num` 40→80/120（val 只有 40 条可用，可从 train 池借或做多次重测取均值）；接受阈值改为"改进 ≥ 3–5 条（≈ 1 sd）"；或对候选做 2 次评测取较小值。当前 1 条差异就接受是纯噪声。D 的 step 6 候选 0.25 与 current 打平被拒，说明严格 `>` 也会把“可能变好”的候选挡在门外；可改为“≥ + margin”。

4. **关掉或门控 slow update**：`slow_update_gate_with_selection: true`，或直接 `use_slow_update: false` 做一次对照。B 组的 0.25→0.15 是单点最大负向事件；D 的 slow e2/e3/e4 是主要载体，说明 slow update 本身不是坏事，关键是谁来写。

5. **技能长度预算**：给 patch 加"合并时去重 + 超过 N KB 触发 consolidate/prune"；但 D 的结果说明不能简单压到 4–5 KB——D 的 20.8 KB 仍 +7.1pp。更合理的目标是**去掉饱和的 API pitfalls、保留决策规则**，把长度预算从“KB 上限”改成“规则条数/去重率”。

6. **训练协议对齐（关键实验）**：跑一组 `use_eval_feedback=False`（单次训练 rollout）的 4B 实验，与本次对比。如果提升出现，说明主因是"修复循环 vs 一次通过"的错位；这需要改一行驱动（在 adapter 暴露开关），不改上游逻辑。

### 5.2 中期（需要小改动或更多算力）

7. **多 seed 复跑**：3 个 seed，报告均值 ± std。以 A 组 +15 任务、翻转 67 的规模，单 seed 的 p≈0.09 不足以定论；3 seed 能把标准误压到可判断区间。
8. **失败类型感知的补丁预算**：`code_error` 多时给"API 速查 + 最小可运行模板"，`rule_ignored` 多时给"策略/检查清单"；避免把语法问题写成散文规则。
9. **成功侧反思加权**：A 组的关键"算值"规则来自 **success minibatch**（`minibatch_succ_000/002`），不是失败侧。B 组 success 侧产出较弱（success patches 少）。可以提高成功侧 minibatch 的采样/预算，或在失败侧补丁里加"只允许来自成功轨迹的模式"约束。
10. **技能形式改造**：把散文技能改成"可执行检查清单 + 代码模板"（更短、更可执行），对 4B 尤其重要。可测试 4B 在 1 KB / 2 KB / 4 KB 技能下的 test 分数曲线。

### 5.3 长期 / 论文对齐

11. **换强优化器（已于 2026-12-04 完成）**：论文用 GPT-5.5 级 optimizer。本次用 Featherless 的 DeepSeek-V4.1-Flash-1017 做 optimizer、4B target，得到 test +7.1pp（p=0.010）——**“4B 是否能受益”确实依赖优化器质量**。下一步：(a) 9B target + DeepSeek optimizer，看是否还能叠加；(b) 多 seed 复验 D 的 +20 任务；(c) 更长训练（16 steps）看是否继续增益；(d) 用 D 的 20.8 KB 技能做 4B 迁移实验。
12. **真正的 held-out 统计**：test 280 条足够，但 val 40 条是瓶颈；建议把 val 扩到 100+，或改用 k-fold 交叉验证选技能。
13. **确定性推理环境**：vLLM 加 `--enforce-eager`、固定 batch 或 `--max-num-seqs 1` 做小规模复测，量化"服务层随机性"对分数的贡献；在门控里显式建模这部分方差。
14. **优化器剂量-响应**：现在已有 `4B target` 下的 4B/9B/DeepSeek 三档（−1.1 / −1.1 / +7.1pp）和 9B target + 9B optimizer（+5.4pp）。剂量-响应不是单调的：9B 本地 optimizer 在 4B target 上没有收益，DeepSeek 有。下一步可加一组 `9B target + DeepSeek optimizer` 和 `4B target + 27B/GPT-5.5 级`，看是否存在“优化器容量阈值”；同时用 C 的 8 个被拒补丁做离线回放，判断是“候选确实更差”还是“40 条 val 噪声把好候选埋了”。

---

## 6. 复现资产索引

| 内容 | 路径 |
|---|---|
| A 组运行 | `skillopt/outputs/skillopt_spreadsheetbench_qwen3.5-9b_20261123_221451/` |
| B 组运行 | `skillopt/outputs/skillopt_spreadsheetbench_qwen3.5-9b_20261124_080411/` |
| C 组运行 | `skillopt/outputs/skillopt_spreadsheetbench_qwen3.5-4b_20261203_210555/` |
| D 组运行 | `skillopt/outputs/skillopt_spreadsheetbench_deepseek-ai-DeepSeek-V4.1-Flash-1017_20261204_114758/` |
| A 组最终技能 | 上者 `skills/skill_v0008.md`（= `best_skill.md` 之外的 final） |
| B 组最终技能 | 上者 `skills/skill_v0008.md` |
| C 组最终技能 | 上者 `skills/skill_v0008.md`（slow e2 注入，5,136 B） |
| D 组最终技能 | 上者 `best_skill.md`（20,778 B，含 slow e4；`skills/skill_v0008.md` 同文本） |
| D 组 optimizer 用量 | 上者 `history.json`（analyst/merge/ranking：3.21M 输入 / 94k 输出，79 次调用，约 $0.81） |
| 每步补丁 | `steps/step_000N/patches/minibatch_{fail,succ}_NNN.json` |
| 门控/慢更新记录 | `history.json`、`steps/step_000N/step_record.json`、`slow_update/epoch_0N/` |
| meta skill | `meta_skill/epoch_0N/meta_skill_result.json` |
| 数据 | `skillopt/data/spreadsheetbench_split/`、`skillopt/data/spreadsheetbench_verified_400/` |
| 日志 | `runs/skillopt_local_9b_full_20261123_221450.log`、`runs/skillopt_local_4b9b_full_20261124_080411.log`、`runs/skillopt_local_dual4b_full_20261203.log`、`runs/skillopt_4b_deepseek_full_20261204_114757.log` |

---

## 7. 局限与诚实说明

- **单 seed、单次运行**：A 组 +5.4 pt 的 p≈0.086；D 组 +7.1 pt 的 p=0.010，是四组里唯一显著的，但仍只是单 seed、单次运行；B/C 的差异完全在噪声内。任何“SkillOpt 在 4B 上有效”的强结论都需要多 seed。
- **D 组换了服务栈**：D 的 optimizer 走 Featherless 远端（DeepSeek-V4.1-Flash-1017），A/B/C 走本地 vLLM；远端与本地在并发、批处理、精度上都可能不同。D 的 target 仍是同一个 4B 端点（TP=1），训练超时率与 B/C 同量级（57.5%），所以 target 侧可比；但 optimizer 侧的“模型容量”与“服务差异”无法完全分离。
- **D 的最终 best 是 step 8 复核提升的**：step 3 的 best（val 0.175）没有独立 test；我们只能报告 final 0.2464。最终技能 = step2/3 accepted patches + slow e2/e3/e4，无法把 test 增益精确分摊到“step patch”与“slow update”两个来源。
- **D 技能含训练任务 ID**：`best_skill.md` 有 19 处 `Task(s) ...` 引用（如 `regression: Tasks 50916, 31011`），属于轻度记忆。test 是 held-out 280 条且仍 +7.1pp，说明主要增益来自通用规则；但这会抬高“技能看起来更具体”的分数，需要在更长训练中监控。
- **同技能重测翻转 11/40（A）、5/40（B）、6/40（C）**：这套服务的逐任务判定不是确定性的；本报告把它当作"运行噪声的地板"使用，而不是精确测量值。不同负载下这个数字会变。C 组还给出了 test 层的同技能重测：同一 `best_skill.md`（= `initial.md`）两次 280 条 test 为 0.1964 vs 0.1714（差 7 题）。D 的 slow e3/e4 重测（0.30→0.125、0.30→0.25）是同一现象。
- **基础设施不对称**：4B 服务 TP=1、9B TP=4，且 24 workers 打 8 seqs。B/C 组的超时率与慢速有一部分是工程原因，不能全部归给模型。5.1 的迁移实验可以部分剥离这一点。C 组的超时任务未做离线正确率复核（B 组复核为 1.8%，可作参考）。
- **C 组“双 4B”的 optimizer 与 target 共用 8002 端点**：两者共享 8 个 seq 的并发额度，rollout 与反思阶段会互相排队；B 组 optimizer 在 8001（9B TP=4）不共享；D 组 optimizer 在远端。因此 B→C、B→D 的对照除“optimizer 模型”外还混入了“optimizer 端点/算力变化”，这是本次实验设计的一个混杂因素。
- **C 组进程退出时的沙箱清理报错**：训练器打印完 Final Summary（`Output saved to ...`、`Final test: 0.1714`）后，包装层记录了若干 `process crashed; code=9`——这是之前已知的“超时线程泄漏”在进程退出时被沙箱 SIGKILL 的清理日志，不是训练失败。判断依据：`summary.json`、三份 `test_eval*/results.jsonl`、`final_selection_eval/results.jsonl` 均完整，且 Final Summary 已正常输出。
- **两个"测试"数字的口径**：SkillOpt 会报 `best-on-val` 与 `final/last` 两个 test 分数；本报告把两者都列出。训练器最后打印的 `Final test: 0.2750`（A）取的是 best，不是 final——不要混用。
- **超时任务的"最终产物"是泄漏线程事后写的**，其对话可能晚于 `results.jsonl` 落盘；离线复核显示它们 98%+ 确实是错的，所以未把"误标失败"当作主要问题。
