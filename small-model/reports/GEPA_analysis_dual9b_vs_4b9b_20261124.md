# GEPA 小模型复现分析：双 9B vs 4B+9B vs 双 4B vs 4B+DeepSeek

日期：2026-11-24（原始两组）；2026-12-03 增补双 4B；2026-12-04 增补 4B + DeepSeek-V4.1-Flash
数据来源：

- 双 9B：`runs/gepa_aime_local_dual9b_full/`（`gepa_state.bin`、`run_log.txt`、`candidates.json`、过程日志 `runs/gepa_aime_local_dual9b_full_20261124_081251.log`）
- 4B+9B：`runs/gepa_aime_local_4b9b_full/`（同上，过程日志 `runs/gepa_aime_local_4b9b_full_20261124_171250.log`）
- 双 4B：`runs/gepa_aime_local_dual4b_full/`（同上，过程日志 `runs/gepa_aime_local_dual4b_full_20261203.log`）
- 4B + DeepSeek：`runs/gepa_aime_local_4b_deepseek_full/`（同上，过程日志 `runs/gepa_aime_local_4b_deepseek_full_20261204_110025.log`）
- 上游代码：`gepa/src/gepa/`（0.1.4）；驱动：`small-model/gepa/run_gepa_aime_local.py`
- 数据集：`gepa/examples/aime.py` → `AI-MO/aimo-validation-aime`（90 题，shuffle 后前 45 = train、后 45 = val）

---

## 1. 实验设置

| 项 | 双 9B | 4B + 9B | 双 4B | 4B + DeepSeek（新增） |
|---|---|---|---|---|
| task 模型 | `qwen3.5-9b` @8001 | `qwen3.5-4b` @8002 | `qwen3.5-4b` @8002 | `qwen3.5-4b` @8002 |
| reflection 模型 | `qwen3.5-9b` @8001 | `qwen3.5-9b` @8001 | `qwen3.5-4b` @8002 | `deepseek-ai/DeepSeek-V4.1-Flash-1017` @Featherless |
| 数据 | AIME train 45 / val 45（全量） | 同左 | 同左 | 同左 |
| 预算 | `max_metric_calls=150` | 同左 | 同左 | 同左 |
| 反思维度 | `minibatch_size=3`，`pareto` 选择，strict improvement | 同左 | 同左 | 同左 |
| 输出上限 | 8192 tokens，thinking 关闭 | 同左 | 同左 | 同左 |
| 评测 | 上游默认 `ContainsAnswerEvaluator` | 同左 | 同左 | 同左 |
| seed | 0 | 0 | 0 | 0 |

四组在数据、预算、评测器、seed 上完全一致，构成三条单变量对照：**双 9B → 4B+9B** 只改变 task 模型，**4B+9B → 双 4B** 只改变 reflection 模型（本地 9B→4B），**4B+9B → 4B+DeepSeek** 改变 reflection 模型（本地 9B→Featherless DeepSeek，同时换了服务栈）。

---

## 2. 结果总览

| 指标 | 双 9B | 4B + 9B | 双 4B | 4B + DeepSeek |
|---|---|---|---|---|
| 基线 val | 0.3111（14/45） | 0.3333（15/45） | **0.3778（17/45）** | 0.3556（16/45） |
| 候选 1 val | 0.3556（16/45） | 0.4889（22/45） | **0.4444（20/45）** | 0.4000（18/45） |
| 候选 2 val | **0.4444（20/45）** | **0.5111（23/45）** | 0.3778（17/45） | **0.4667（21/45）** |
| 最终提升 | **+13.3pp** | **+17.8pp** | **+6.7pp** | **+11.1pp** |
| 候选数 / 其中改进 best | 3 / 2 | 3 / 2 | 3 / 1 | 3 / 2 |
| wall | ≈27 min | ≈50 min | ≈45 min | ≈45 min |
| task tokens in/out | 144,420 / 777,848 | 157,304 / 945,167 | 118,543 / 900,230 | 86,866 / 928,430 |
| reflection tokens in/out | 52,080 / 4,027 | 136,077 / 6,669 | 81,337 / 3,783 | 84,511 / 3,013 |
| `finish_reason=length` 次数 | 48 | 69 | 72 | **74** |
| 候选 prompt 长度 | 100 / 3,030 / 5,368 字符 | 100 / 3,579 / 4,322 字符 | 100 / 3,265 / 3,345 字符 | 100 / 1,552 / 3,585 字符 |

结论先行：四组都跑出了完整的 GEPA 闭环，且都在 held-out val 上有正向变化，但增益结构完全不同。**按总分排序是 4B+9B（+17.8pp）> 双 9B（+13.3pp）> 4B+DeepSeek（+11.1pp）> 双 4B（+6.7pp），可是按“非补零数学题净增”排序是 双 9B（+6 题）> 4B+9B（+2 题）> 4B+DeepSeek（−1 题）= 双 4B（−2 题）。** DeepSeek 的 +11.1pp 几乎全部来自补零格式（+6 题），非补零题反而净 −1；它没有贡献任何其他组解不出的独有正确题。下面用逐题数据拆解。

---

## 3. 关键发现

### 3.1 评测器与“三位补零格式税”

上游 AIME 数据集把答案存成三位字符串（AIME 官方格式），`gepa/examples/aime.py:11` 直接拼成：

```python
{"answer": "### " + str(x["answer"])}   # 例如 "### 073"、"### 004"、"### 055"
```

默认评测器 `ContainsAnswerEvaluator`（`gepa/src/gepa/adapters/default_adapter/default_adapter.py:69-84`）只做子串检查：

```python
is_correct = data["answer"] in response
```

这带来两个直接后果：

1. **补零题是天然陷阱**：模型答 `### 4`，gold 是 `### 004`，子串不匹配 → 0 分。
2. **反馈会明确告诉 reflection 正确字符串**：`"The correct answer is '### 004'. Ensure that the correct answer is included in the response exactly as it is."`（同文件 77-80 行）。

本 val 集 45 题中有 **10 题是补零答案**（id 1,7,8,9,13,17,21,24,25,41）。四组实验的种子 prompt 在这 10 题上都是 **0/10**——两个模型默认都不会补零。也就是说，评测器里存在一个最高 **22.2pp** 的“格式税”。

### 3.2 4B 组的提升拆解：主要是格式，不是数学

按“补零题 / 非补零题”拆分：

| 候选 | 补零 10 题 | 非补零 35 题 | 合计 |
|---|---|---|---|
| seed | 0/10 | 15/35 | 15 |
| 候选 1 | **7/10** | 15/35 | 22 |
| 候选 2 | 6/10 | 17/35 | 23 |

- 候选 1 相对 seed：**+7 补零题，非补零题净变化 0**（+2/−2）。
- 候选 2 相对候选 1：补零 −1、非补零 +2。
- 最终相对 seed：**+6 补零题 + 2 非补零题**（净 +8）。

候选 1 的 prompt 明确写了：

```
**Critical Formatting Requirement:**
The final line of your response must be exactly `### <answer>` ...
- If the answer is a single digit (0-9), you must pad it with a leading zero (e.g., `### 073`, `### 005`).
- If the answer is two or more digits, do not add extra leading zeros ...
```

（“single digit”和 `### 073` 的说法自相矛盾，但示例符合数据集的补零约定。）这份 prompt 的 9 个 `###` 出现位置、`leading zero`、`formatting` 关键词，全部是 reflection 从 4B 的错误反馈里学来的。

**这一轮为什么会被触发？** 4B 组第 3 轮（trace i=2）的 minibatch 是 train id `[14, 12, 7]`，其中 **train id 7 的 gold 是 `### 073`**。4B 在 seed 下这题答 0 分，reflection 看到 `### 073` 与 4B 的 `### 73` 的差异，直接写出了补零规则；候选在该 minibatch 上从 0,0,0 提到 1,0,1，被接受。

所以，4B 组标题上的 **+17.8pp 中约 +13–16pp 是格式补零**（6/45 = 13.3pp 的最终净增，候选 1 阶段一度 +15.6pp），真正的非补零数学提升只有 **+2 题（+4.4pp）**，而且过程中还有 −2 题的损失。

### 3.2b 双 4B 组的提升拆解：4B 反思也能学会补零，但保持不住

| 候选 | 补零 10 题 | 非补零 35 题 | 合计 |
|---|---|---|---|
| seed | 0/10 | 17/35 | 17 |
| 候选 1 | **5/10** | 15/35 | **20** |
| 候选 2 | 2/10 | 15/35 | 17 |

- 候选 1 相对 seed：**+5 补零题、非补零题净 −2**（+3/−5），合计 +3 题（+6.7pp）。逐题看：翻盘 8 题 `[1,7,8,10,17,21,26,44]`，其中 5 题是补零（1/7/8/17/21）、3 题是非补零（10/26/44）；同时丢掉 5 题 `[22,23,29,38,43]`，全部是非补零题。
- 候选 2 继续在候选 1 上写入了某道具体题的解法（`x_76 - x_16` 优化问题），补零题从 5/10 掉到 2/10（只剩 7、8），非补零题仍是 15/35。**候选 2 与候选 1 含完全相同的补零指令，但 4B 只执行了 2/10**——这是 4B 对长 prompt 规则遵循不稳定的直接证据。
- 结论与 4B+9B 组相同：**双 4B 的 +6.7pp 也主要是格式补零**（5 题补零 = 11.1pp，被非补零 −2 题抵消后净 +3 题）；两个候选的非补零正确数都是 15/35，低于 seed 的 17/35，非补零净变化为 −2。

### 3.2c 4B + DeepSeek 组：补零修到 6/10，非补零题净 −1

| 候选 | 补零 10 题 | 非补零 35 题 | 合计 |
|---|---|---|---|
| seed | 0/10 | 16/35 | 16 |
| 候选 1（1,552 字符） | **2/10** | 16/35 | 18 |
| 候选 2（3,585 字符） | **6/10** | 15/35 | 21 |

- **净 +5 题全部来自补零**：补零 +6（0→6/10），非补零 −1（16→15/35）。逐题看最终是 +9 / −4：翻盘 `[1,7,8,13,21,22,24,38,40]`，丢掉 `[18,34,43,44]`。
- 补零题没修满的 4 题是 `[9,17,25,41]`。其中 id 25 的输出结尾是 `### 23`（gold `### 023`），属于“知道要写 `###` 但没有补零”；id 9 / 41 的输出末尾是 `$Q` / `$CD=4`，id 17 的末尾是 `So the`——这三题不是格式问题，而是没做完/被截断。DeepSeek 臂的 74 次 `finish_reason=length` 是四组最多，说明它的候选让 4B 写得更长、更容易截断。
- **候选 1 只修了 2/10 补零**。它只有 1,552 字符，虽然明确写了 “include leading zeros when needed” 并给了一个 `### 073` 示例，但 4B 没有稳定执行；候选 2 把提示扩到 3,585 字符、给出 3 个补零示例（`### 073/021/104`）后，补零执行才升到 6/10。对比 9B 组的候选 1：3,579 字符、9 处 `###` 提及、补零执行 7/10。**这说明“反思模型写出了规则”与“task 模型会执行规则”是两件事，显式示例的密度/位置比模型大小更直接影响 4B 的格式遵循。**
- 非补零题没有任何净增益：候选 2 追加了棱锥外接球、菱形面平行六面体、共线点矩形、共圆四边形等具体几何套路，但这些策略没有转化为 held-out 正确题，反而丢掉了 18/34/43/44。与 4B+9B 相比，DeepSeek 的补零数相同（都是 6/10），但非补零少 2 题（15 vs 17）——这 2 题正好是 23/45 与 21/45 的全部差距。
- 成本：reflection 84.5k / 3.0k token（约 $0.02），比 9B 的 136.1k / 6.7k 少 38% 输入；task 86.9k / 928.4k。**DeepSeek 更“省 token”，但在 AIME 上没有换来更高的数学正确率。**

### 3.3 9B 组的提升拆解：非补零题的真实提升

| 候选 | 补零 10 题 | 非补零 35 题 | 合计 |
|---|---|---|---|
| seed | 0/10 | 14/35 | 14 |
| 候选 1 | 0/10 | 16/35 | 16 |
| 候选 2 | 0/10 | 20/35 | 20 |

- 9B 组**从头到尾没有学会补零**（0/10），所有提升都发生在非补零题上：14/35 → 20/35（+6 题，+17.1pp within subset）。
- 逐题翻盘（seed → best）：+7 题 `[4, 6, 10, 33, 34, 36, 38]`（116/245/191/192/480/113/363），−1 题 `[29]`（468）。
- best 候选的输出结尾都是标准的 `### N`（例如 `"### 116"`、`"### 245"`），说明 9B 在非补零题上既算对也写对了格式。

9B 组候选 1 的 prompt 是约 3.0k 字符的**通用数学策略**（进制表示/回文、对称多项式/Vieta、计数/容斥）；候选 2 追加了某道正十二边形矩形题的完整推导。9B 的 +13.3pp 是真实 held-out 提升，但它的提升来自 reason­ing/format，而不是补零约定。

### 3.4 路径依赖：3 条 minibatch + `skip_perfect_score`

四组使用完全相同的 sampler seed=0，但轨迹从第一轮就分叉：

| run | i=0 `[1,27,35]` | i=1 `[0,23,37]` | i=2 `[14,12,7]` | 后续 |
|---|---|---|---|---|
| 双 9B | scores 1,1,0 → 1,1,1，**接受候选 1** | 1,1,0 → 1,1,1，**接受候选 2** | 1,0,0 → 0,0,0，拒绝 | 预算用尽 |
| 4B+9B | **无分数/无候选**（`run_log.txt`: "Iteration 1: All subsample scores perfect for parent 0. Skipping."，`skip_perfect_score` 分支） | 1,1,0 → 1,1,0，拒绝 | 0,0,0 → 1,0,1，**接受候选 1** | i=3–5 拒绝；i=6 `[10,43,29]` 接受候选 2 |
| 双 4B | 同 4B+9B：3/3，跳过反思 | 2.0 → 2.0，拒绝 | 0.0 → 2.0，**接受候选 1**（val 0.4444） | i=3 `[44,42,34]` 1.0 vs 2.0 拒绝；i=4 `[21,5,6]` 0.0 → 1.0 接受候选 2（val 0.3778，未取代 best） |
| 4B+DeepSeek | 同 4B 组：3/3，跳过反思 | 2.0 → 2.0，拒绝 | 0.0 → 2.0，**接受候选 1**（val 0.4000） | i=3 `[44,42,34]` 2.0→0.0 拒绝；i=4 `[21,5,6]` 1.0→1.0 拒绝；i=5 `[11,20,15]` 1.0→3.0 接受候选 2（val 0.4667） |

4B+9B、双 4B、4B+DeepSeek 三组的 task 模型和 sampler 完全相同，前 3 轮（i=0–2）的 minibatch、skip 和接受/拒绝模式完全一致，i=2 都接受了候选 1；分叉出现在**候选 1 的内容质量**上：同样从 `[14,12,7]`（含补零题 id 7）学到补零，9B 候选 1 直接到 0.4889，4B 到 0.4444，DeepSeek 只到 0.4000。i=3 之后三组的 task 输出开始不同，轨迹彻底分叉。这说明**轨迹前半段由 task 模型决定，后半段由 reflection 质量决定**；同时也说明“反思模型更大”不等于“候选更好”——DeepSeek 的候选 1 在同一个 fork 上反而低于 4B/9B。

对应代码：

- `EpochShuffledBatchSampler`（`gepa/src/gepa/strategies/batch_sampler.py:26+`）默认 `minibatch_size=3`，按 epoch 洗牌、低频补齐。
- `skip_perfect_score=True`（`gepa/src/gepa/api.py:66,165`）：当前候选在 minibatch 上全对时跳过反思。4B 的 i=0 已由 run_log 确认走的就是这一分支（"Iteration 1: All subsample scores perfect for parent 0. Skipping."）——它第一组三条全对，反而“错过”了一次反思机会。
- 接受标准默认 `strict_improvement`（`gepa/src/gepa/api.py:104-105`）：3 条样例上必须严格变好。

这带来两个后果：

1. **接受决策方差极大**：3 条样例上 1 题的翻转（33pp）就能决定候选去留；`[14,12,7]` 里恰好有一道补零题，直接把 4B 组推向“格式修复”方向。
2. **轨迹不可复用**：4B 和 9B 的第一次 minibatch 结果不同（4B 3/3，9B 2/3），导致后续 sampler 消耗和反思机会完全不同；这不是“模型能力”单一变量，而是“模型 × 采样 × 接受”的联合路径依赖。

### 3.5 反思 prompt 结构导致具体题过拟合

`InstructionProposalSignature` 的默认模板（`gepa/src/gepa/strategies/instruction_proposal.py:160-166`）明确要求：

> "Identify all niche and domain specific factual information about the task and include it in the instruction, as a lot of it may not be available to the assistant in the future."

这直接解释了为什么四组的最佳候选都混入了具体题：

- 双 9B best：包含“正十二边形 12 条边的矩形计数”完整推导，甚至写出“51、54、315”等具体数字。
- 4B+9B best：包含“两圆公共切线与梯形面积”“有理数分数求和（k=55）”等具体题型；候选 1 还包含“cube/plane/heights”“frustum 体积”“居民物品集合计数”等从 minibatch 反馈里提取的题面细节。

这些具体内容对 val（与 train 不重叠）没有直接帮助，但也没有完全破坏提升——因为通用策略（格式要求、坐标法、Vieta、容斥）确实迁移了。代价是 prompt 变长（3–5k 字符）、上下文成本上升、以及潜在的“答案泄漏”风险（如果某道训练题的答案恰好被写进 prompt，而评测集里出现同题，就会虚高）。DeepSeek 组也复现了同一模板行为：候选 2 写入了棱锥外接球、平行六面体、共线矩形、共圆四边形等从失败题提炼的“niche facts”，但这次它们没有迁移到 held-out（非补零 16→15），说明**模板鼓励的 domain facts 并不自动等于可迁移策略**。

### 3.6 四种配置的互补性与 oracle 上界

best 候选的正确题集（val 45）：

| 指标 | 双 9B | 4B+9B | 双 4B | 4B+DeepSeek |
|---|---|---|---|---|
| seed 正确数 | 14 | 15 | 17 | 16 |
| best 正确数 | 20 | 23 | 20 | 21 |
| best 相对 seed 净变化 | +6 | +8 | +3 | +5 |
| 补零题（10）best | 0/10 | 6/10 | 5/10 | 6/10 |
| 非补零题（35）best | 20/35 | 17/35 | 15/35 | 15/35 |
| 相对其他三组的独有正确题 | {36} | 无 | 无 | 无 |

两两 best 交集 / 并集：

| 组合 | 交集 | 并集 |
|---|---:|---:|
| 双 9B & 4B+9B | 16 | 27 |
| 双 9B & 双 4B | 14 | 26 |
| 双 9B & 4B+DeepSeek | 13 | 28 |
| 4B+9B & 双 4B | 16 | 27 |
| 4B+9B & 4B+DeepSeek | 17 | 27 |
| 双 4B & 4B+DeepSeek | 16 | 25 |

- 四组 best 并集 = 29/45（64.4%），交集 = 10/45。
- **DeepSeek 没有贡献任何独有正确题**：它的 21 题全部被其他三组至少一组覆盖；唯一“只有某一组解出”的题是 id 36，属于双 9B。DeepSeek 与 4B+9B 的交集最高（17/21），并集仍是 27——把 DeepSeek 加进来不扩大 oracle 上界。
- 这说明大 reflection 模型在 AIME 上主要是**重做已有格式题**：它把 4B 的补零从 0/10 修到 6/10，但没有带来新的非补零覆盖。互补性仍主要来自 task 模型异构（9B task 的非补零 20/35 vs 4B 组的 15–17/35），而不是 reflection 模型异构。

### 3.7 四配置联合对照：reflection 影响格式，task 影响推理

| 对照 | 固定项 | 变化项 | baseline → best | 提升 | 补零/非补零净变化 | reflection tokens in/out |
|---|---|---|---:|---:|---|---:|
| task 模型效应 | reflection=9B | task 9B→4B | 14→20（双 9B） vs 15→23（4B+9B） | +13.3 → +17.8 | (0,+6) vs (+6,+2) | 52.1k/4.0k → 136.1k/6.7k |
| reflection 效应 | task=4B | 9B→4B | 15→23 vs 17→20 | +17.8 → +6.7 | (+6,+2) vs (+5,−2) | 136.1k/6.7k → 81.3k/3.8k |
| reflection 效应 | task=4B | 9B→DeepSeek | 15→23 vs 16→21 | +17.8 → +11.1 | (+6,+2) vs (+6,−1) | 136.1k/6.7k → 84.5k/3.0k |

四点结论：

1. **task 模型换成 4B 不会让 GEPA 失效**：4B+9B 总分最高（+17.8pp），因为 4B 有补零税可修；但非补零数学题 4B 最高只有 17/35，9B task 能到 20/35。task 容量决定推理上限。
2. **reflection 9B→4B：总分 −11.1pp**。补零从 6/10 掉到 5/10，非补零 +2→−2；4B 反思能抄格式，但保持不住。
3. **reflection 9B→DeepSeek：总分 −6.7pp**。补零相同（6/10），非补零 +2→−1；DeepSeek 是“会修格式、但不会教数学”的反思器，且它的候选 1 在同一 fork 上只有 0.4000（低于 4B 的 0.4444）。
4. **成本不构成优势**：DeepSeek 84.5k/3.0k 比 9B 136.1k/6.7k 少 38% 输入，wall 相近（45 vs 50 min），但收益更低；4B 反思的 token 最少（81.3k/3.8k），收益也最低。**reflection token 效率与正确题数不相关。**

**机制解释**：GEPA 的 reflection 只改 system prompt，task 模型必须在一次生成里执行它。补零是**单点、可从反馈直接抄写**的规则，任何 ≥4B 的反思器都能写；但 4B 是否能执行取决于示例密度（DeepSeek 候选 1 只 2/10，候选 2 加示例后 6/10；9B 候选 1 有 9 处 `###`，执行 7/10）。非补零数学题需要 task 模型自己会算；reflection 写得再详细也不能替它算——9B task 的非补零 20/35 说明推理增益主要来自 task 容量。DeepSeek 的几何套路没有迁移，同时伴随 74 次截断（四组最多），也可能是“候选更长 → 4B 更易截断/跑偏”的副作用。

---

## 4. 代码结构归因（逐条对应）

| 现象 | 代码位置 | 机制 |
|---|---|---|
| 补零题全灭 | `gepa/examples/aime.py:11` + `default_adapter.py:69-84` | gold 是三位字符串，评测器只做 `answer in response` 子串匹配 |
| 4B 组学到补零 | `default_adapter.py:77-80` + `instruction_proposal.py:160-166` | 反馈里带 `"### 004"` 原文，反思模板要求把“niche facts”写进新 prompt |
| 双 4B 补零保持不住 | 同上 + `lm.py` 采样 + 长 prompt 规则遵循 | 4B 反思能抄出补零文本（候选 1 5/10），但候选 2 含相同指令仅执行 2/10，非补零题也无净增 |
| DeepSeek 候选 1 只修 2/10、候选 2 才 6/10 | 同上 + 4B 指令遵循 + `lm.py` 截断 | 候选 1（1,552 字符）只有 1 个补零示例，4B 只执行 2/10；候选 2 给 3 个示例后到 6/10。**规则可写 ≠ 可执行** |
| 9B 组没学到补零 | 同上 + `batch_sampler.py` + `api.py:66,165` | 9B 的 minibatch 没有触发补零反馈（i=0/1 的 3 条里无补零题），i=2 `[14,12,7]` 的候选被拒后预算用尽 |
| 4B 首轮“错过”反思 | `api.py:66,165` `skip_perfect_score=True` | 4B 在 `[1,27,35]` 上三条全对，直接跳过反思 |
| 接受决策噪声大 | `batch_sampler.py:26+`（3 条）+ `api.py:104-105`（strict improvement） | 3 条样例上的 1 题翻转 = 33pp，候选被接受/拒绝高度随机 |
| 预算被 val 吃掉 | `eval_policy.py:34-41` `FullEvaluationPolicy` + `api.py:287-289` `MaxMetricCallsStopper` | 每次接受候选都要全量 45 题 val；150 预算里 3 次全量 val = 135 次，最多 2 次接受 |
| 4B 更慢/更爱截断 | `gepa/src/gepa/lm.py`（max_tokens=8192，`finish_reason=length` 警告）+ 驱动 `--task-max-tokens 8192` | 4B 输出更长：DeepSeek 74 次、双 4B 72 次、4B+9B 69 次；双 9B 48 次 |
| 候选 prompt 越来越长 | `instruction_proposal.py:160-166` | 模板鼓励把 domain facts 全塞进 instruction，没有长度/泛化约束 |
| 并发只影响吞吐 | `small-model/gepa/run_gepa_aime_local.py` `_ParallelDefaultAdapter` | 修的是 `LM.batch_complete` 串行 bug，不改变任何分数 |

一个容易被忽略的细节：`DefaultAdapter.evaluate` 用 `system_content = next(iter(candidate.values()))`，即候选字典的**第一个值**作为 system prompt。本实验只有 `system_prompt` 一个组件，这是安全的；如果以后加多组件（比如同时优化 user 模板），需要确认它取到的是预期组件。

---

## 5. 局限与不确定性

1. **单 seed、单次运行**：每个配置只有 1 条轨迹。45 题上 1–2 题的差异约为 2.2–4.4pp，接近二项分布噪声（p=0.4 时 SE≈7.3pp）。4B baseline 15 vs 9B 14 的差异不显著；“4B 更强”不能下结论。**双 4B 与 4B+9B 的 task 模型完全相同，baseline 却是 17 vs 15（差 2 题）**——这是同一模型、同一数据、temperature=0 下的服务级非确定性，说明 ±2 题（±4.4pp）以内的组间差异都不可靠。
2. **分数是“格式正确率”的下界**：`ContainsAnswerEvaluator` 把格式错误和算错都记为 0；本报告虽然拆出了补零/非补零，但仍无法区分“算错”和“截断”。
3. **val 同时用于搜索和报告**：best 是按 val 聚合分选的，报告值略偏乐观；缺一个独立 test。
4. **prompt 含具体题**：最佳 prompt 里混入训练题推导/答案，虽然 val 不重叠，但存在分布相似性带来的隐性泄漏风险。
5. **截断未逐条记录**：当前只有 `LM` 的 stderr 警告，没有把 `finish_reason`/token 数写进每题的产物，截断对分数的影响只能粗估。
6. **DeepSeek 臂是单 seed、且换了服务栈**：DeepSeek 走 Featherless 远端，9B/4B 走本地 vLLM；两者的并发、批处理、量化/精度都可能不同。DeepSeek 与 9B 的 2 题差异（21 vs 23）落在 ±2 题噪声内，不能据此判定模型优劣；本报告只把“补零 6/10、非补零 −1”作为方向性证据。

---

## 6. 探索与优化方向

### P0：先拆掉评测器的格式混淆

1. **双指标评测**：保留官方 `ContainsAnswerEvaluator` 作为“严格分”，另加一个 numeric evaluator（从 `###\s*0*(\d+)` 或最后一个整数抽答案，数值比较），同时报告：
   - `strict`：`### N` 子串命中率（官方口径）；
   - `numeric`：数值正确率（数学能力）；
   - `format`：命中 `### N` 的比例（格式合规）。
   这样 4B/9B 的差距才能归因到“算”还是“写”。
2. **避免子串假阳性**：官方评测器对 `### 4` 会命中 `### 40` 之类；numeric evaluator 用“最后一行/最后一个整数”更稳。
3. **报告补零分层**：按 gold 是否带前导零分层统计，直接暴露 22.2pp 的格式税。

### P0：用独立 test 检验迁移

`gepa.examples.aime.init_dataset()` 还返回 150 题的 `MathArena/aime_2025` testset（目前被驱动丢弃）。给驱动加 `--test-size/--eval-test`，用 best candidate 在 test 上评一次：
- 如果 test 也有提升 → 策略真的迁移；
- 如果 test 掉分 → prompt 在 val 上过拟合/泄漏，需要收紧 reflection。

### P1：把格式从“搜索空间”里拿掉（如果研究目标是数学能力）

- vLLM 支持 guided decoding；通过 litellm `extra_body` 传 `guided_regex`（如 `.*### \d{1,3}`）或 `guided_choice`，强制输出 `### N`，再跑 GEPA。这样搜索只优化推理策略，不被格式税干扰。
- 或者固定一个“格式前缀”（不参与优化），只让 GEPA 优化解题策略部分。
- 注意：这会改变任务定义，适合“测数学能力”，不适合“复现官方 AIME prompt 优化”的原始口径；建议两种都跑、分别报告。

### P1：反思路径与稳定性

1. **禁止具体题**：用 `gepa.optimize(reflection_prompt_template=...)` 覆盖默认模板，明确要求“只写可迁移的通用策略，不得包含具体题目、答案或数字”。
2. **加大 minibatch**：`reflection_minibatch_size` 从 3 提到 5–8，降低 3 条样例的接受噪声；代价是每次反思的 prompt 更长。
3. **多反思采样**：reflection LM 设 `temperature>0`，一次生成多个候选，用 minibatch 选优；或连续聚合 2–3 个 minibatch 的反馈再提一次。
4. **prompt 压缩**：对候选 prompt 做长度上限/去重（例如保留通用策略、丢弃具体题号），防止 3k→5k 字符的膨胀。

### P1：预算与搜索策略

- **两阶段 val**：搜索阶段用 15–20 题小 val，最终用 45 题（或 test 150 题）确认。当前 `FullEvaluationPolicy` 每次接受都全量 45 题，150 预算只够 2 次接受。
- **提高预算**：300–500 calls，允许 4–6 次接受；或降低 val 成本（小 val + 独立 test）。
- **多 seed**：每个配置跑 3–5 个 seed，报告 mean±std；单次 +17.8pp vs +13.3pp 的差距很可能被 seed 方差吞掉。

### P2：利用 4B/9B 的互补性

- **模型组合**：两两 best 并集 25–28/45（55.6–62.2%），四组并集 29/45（64.4%），显著高于单模型。可以做一个 per-instance router（例如按题型/长度/是否补零路由到 4B、9B 或 DeepSeek 候选），或让多个模型各自跑 GEPA 后按 val 集成。
- **策略蒸馏**：4B 组已经证明“格式类策略”能从 9B 反思迁移到 4B；可以把 9B 的通用策略（Vieta、容斥、坐标法）显式写进 4B 的 seed prompt，减少搜索步数。
- **reflection 容量对照**：本次四配置已给出直接证据——task 固定 4B 时，9B 反思比 4B 反思多 +11pp，比 DeepSeek 多 +6.7pp，但三者的非补零净增分别是 +2/−2/−1，说明容量主要买的是格式执行而不是数学推理。若算力允许，再补一组“4B task + 27B reflection”，可以画出 reflection 容量的剂量-响应曲线；注意 27B 默认 thinking 需要单独处理。

### P2：工程与可观测性

- 在 `DefaultAdapter` 的产物里记录每题的 `finish_reason`、prompt/completion tokens、是否截断；当前只有全局 stderr 警告。
- 保存**所有候选**的 val 输出（现在是 `track_best_outputs`，只存每个 val id 的最优输出），便于逐题归因。
- 给驱动加 `--evaluator {strict,numeric}` 和 `--eval-test`，把上面的对比做成一条命令。
- 修复 `ContainsAnswerEvaluator` 的边界（可选）：`### 4` vs `### 40` 的子串假阳性，严格实现应为“最后一行完全匹配”。

---

## 7. 结论

1. **四组都复现出了 GEPA 的完整闭环**：种子验证 → 3 条 minibatch → 反思 → 候选接受/拒绝 → 全量 val → Pareto 更新，最终 best 都保留在 val 上。双 4B 与 4B+DeepSeek 证明流程本身不依赖 9B 反思。
2. **双 9B 的 +13.3pp 是真实提升**：全部来自非补零题（14/35 → 20/35），best 输出既算对也写对。
3. **4B+9B 的 +17.8pp 主要是格式收益**：10 道补零题从 0/10 修到 6–7/10，贡献约 +13–16pp；非补零题只净增 +2 题。它不是“4B 数学变强了”，而是“4B 学会了 AIME 的三位补零约定”。
4. **双 4B 的 +6.7pp 也主要是格式收益，而且更不稳定**：候选 1 把补零从 0/10 修到 5/10，但非补零题净 −2；候选 2 含相同补零指令却只执行 2/10，val 回落到 baseline。4B 反思能抄格式规则，但保持不住。
5. **reflection 决定格式回收率，task 决定推理上限**：task 固定 4B 时，9B 反思 +17.8pp（补零 +6、非补零 +2），DeepSeek +11.1pp（+6、−1），4B +6.7pp（+5、−2）；9B task 是唯一非补零净增 +6 的组。DeepSeek 没有独有正确题，说明 AIME 上大 reflection 的增益是冗余格式修复。
6. **路径依赖很强**：3 条 minibatch + strict improvement + `skip_perfect_score` 让“哪 3 道题被抽到”直接决定反思方向；4B 组恰好抽到一道补零题，才学会了补零。4B+9B、双 4B、4B+DeepSeek 的前 3 轮轨迹完全一致，分叉发生在候选 1 的 prompt 质量上。
7. **反思模板鼓励过拟合**：默认模板要求把“niche and domain specific facts”写进 prompt，四组 best 都混入了具体题的推导/答案；val 不重叠所以提升仍算 held-out，但存在分布相似性风险。
8. **下一步最高杠杆**：先做 numeric evaluator + test set，把“格式/数学/迁移”三件事拆开；再用更大 minibatch、禁止具体题的 reflection prompt、多 seed 复验；如果目标是数学能力，直接上 guided decoding 把格式从搜索空间里移除。双 4B 与 4B+DeepSeek 组还应优先尝试“固定格式前缀 + 只优化推理策略”的设置，否则观测到的提升几乎全部来自补零。
9. **DeepSeek 臂的 +11.1pp 是“格式老师”而非“数学老师”**：补零 6/10，非补零 15/35（低于 seed 的 16/35）；候选 1 只有 1,552 字符、补零只执行 2/10，候选 2 加 3 个示例后才到 6/10。**写规则与执行规则是两件事**。
10. **四臂 correct set 并集 29/45，DeepSeek 零独有贡献**：唯一独有题 id 36 属于双 9B；task 异构（4B vs 9B）才是互补来源，reflection 异构不扩大 oracle 上界。
11. **假说 H1（格式-推理分离）**：GEPA 类 prompt 进化的 optimizer 增益主要是 instruction compliance/格式税回收；真实推理增益受 task 模型容量限制，强 reflection 不能替代。
12. **假说 H2（增益-缺口匹配）**：optimizer 的价值取决于 task 缺的是“可执行知识”还是“推理能力”。AIME 缺后者 → 大 optimizer 收益有限；SpreadsheetBench 缺前者 → 4B + DeepSeek 获得 +7.1pp（见 SkillOpt 报告）。

---

## 8. 四臂合看：task 与 optimizer 的角色分离（2026-12-04 增补）

把四组按“task/reflection 容量”排开（Δ 为正确题数，pp = Δ/45）：

| arm | task | reflection | baseline | best | Δ 总分 | Δ 补零 | Δ 非补零 | 独有正确题 |
|---|---|---|---|---:|---:|---:|---:|---:|
| 双 9B | 9B | 9B 本地 | 14 | 20 | +6 | 0 | +6 | 1（id 36） |
| 4B+9B | 4B | 9B 本地 | 15 | 23 | +8 | +6 | +2 | 0 |
| 4B+DeepSeek | 4B | DeepSeek 远端 | 16 | 21 | +5 | +6 | −1 | 0 |
| 双 4B | 4B | 4B 本地 | 17 | 20 | +3 | +5 | −2 | 0 |

### 8.1 task 模型的作用：baseline、失败分布与推理上限

- task 决定 baseline（14–17/45）和“哪些题一开始就会”。
- 更重要的是，task 决定非补零题的推理上限：9B task 可以到 20/35；4B task 无论 reflection 是 4B/9B/DeepSeek 都停在 15–17/35。reflection 可以把补零从 0/10 拉到 5–6/10，但从未把 4B 的非补零题拉过 17/35。
- 这说明 AIME 的瓶颈有一块是**不可由 prompt 替代的推理容量**；task 模型是这块的上限。optimizer 只能在“模型会算但没写对/没写完”的题上做功。

### 8.2 optimizer/reflection 的作用：格式合规、候选可执行性与路径

- reflection 的直接产出是 system prompt，不是答案。它的第一个杠杆是**让 task 模型按评测器要求输出**（补零、`### <answer>`、最后一行干净）。9B 候选 1 一次就把补零从 0 拉到 7/10；DeepSeek 候选 1 只有 2/10，候选 2 加示例后 6/10；4B 候选 1 5/10，候选 2 又掉到 2/10。
- 第二个杠杆是**候选的可执行性**：同样的补零指令，示例密度/位置不同，4B 的执行率差 3 倍（2/10 vs 6/10）。所以“optimizer 更强”不等于“候选更容易被执行”，后者取决于候选的写法与 task 模型的指令遵循。
- 第三个杠杆是**路径**：i=0–2 的 minibatch 由 task 模型决定（三组 4B 完全相同），候选 1 的内容决定 i=3 之后的全部轨迹。DeepSeek 的候选 1 在这个 fork 上只有 0.4000，低于 4B 的 0.4444 和 9B 的 0.4889——一旦第一步落后，后面的 Pareto/预算路径就不同。

### 8.3 优化器规模不是单调剂量

- 在 AIME 上：9B（+8 题）> DeepSeek（+5 题）> 4B（+3 题），但增益结构不同：9B 有非补零 +2，DeepSeek −1，4B −2。DeepSeek 是“更强的格式修复 + 更弱的数学迁移”。
- 结合 SkillOpt 的 4B target 结果（4B optimizer −3 题、9B optimizer −3 题、DeepSeek optimizer **+20 题**），可以得到一个交叉结论：**优化器容量的价值取决于任务缺口的类型**。AIME 缺的是推理能力，强 optimizer 无法替代；SpreadsheetBench 缺的是 openpyxl/评测器语义知识，强 optimizer 可以直接补上。
- 因此“大模型 optimizer 对小模型进化是否有收益”没有单一答案；更准确的表述是：**在知识/程序性缺口上收益大，在推理缺口上收益有限**。

### 8.4 可检验假说

- **H1（格式-推理分离）**：GEPA 的 optimizer 增益主要落在 instruction compliance/格式税；用 numeric evaluator 或 guided decoding 去掉格式税后，reflection 模型间的差异会显著缩小。
- **H2（缺口匹配）**：optimizer 增益 ∝ task 模型缺失的“可执行知识”量。操作化：在同一 benchmark 上构造 knowledge-gap 大/小两个版本（如是否提供 openpyxl API 文档），预测大 optimizer 只在大缺口版本上显著。
- **H3（候选可执行性）**：候选 prompt 的增益不只取决于内容正确性，还取决于示例数量/位置与 task 模型的指令遵循。操作化：固定候选语义，只改变示例数量（0/1/3/5），预测 4B 的执行率单调上升，9B 更早饱和。
- **H4（task 上限）**：task 模型的推理上限不可由 reflection 突破；操作化：在 AIME 上按“是否需要多步推理”分层，预测大 reflection 只在格式层有效，分层后的数学正确率与 reflection 容量无关。

这些假说与 SkillOpt 报告的 H1–H4 对应：同一个“task 容量 vs optimizer 知识”的框架，在两个 benchmark 上表现为不同的收益结构。

---

## 附录 A：逐题翻盘（seed → best）

### 双 9B（+7 / −1）

| val id | gold | seed | best | 备注 |
|---|---|---|---|---|
| 4 | ### 116 | 0 | 1 | 非补零 |
| 6 | ### 245 | 0 | 1 | 非补零 |
| 10 | ### 191 | 0 | 1 | 非补零 |
| 33 | ### 192 | 0 | 1 | 非补零 |
| 34 | ### 480 | 0 | 1 | 非补零 |
| 36 | ### 113 | 0 | 1 | 非补零 |
| 38 | ### 363 | 0 | 1 | 非补零 |
| 29 | ### 468 | 1 | 0 | 被候选 2 弄丢 |

### 4B + 9B（+10 / −2）

| val id | gold | seed | best | 备注 |
|---|---|---|---|---|
| 7 | ### 004 | 0 | 1 | 补零 |
| 8 | ### 055 | 0 | 1 | 补零 |
| 13 | ### 024 | 0 | 1 | 补零 |
| 17 | ### 023 | 0 | 1 | 补零 |
| 21 | ### 049 | 0 | 1 | 补零 |
| 24 | ### 012 | 0 | 1 | 补零 |
| 27 | ### 235 | 0 | 1 | 非补零 |
| 32 | ### 110 | 0 | 1 | 非补零 |
| 40 | ### 104 | 0 | 1 | 非补零 |
| 44 | ### 167 | 0 | 1 | 非补零 |
| 6 | ### 245 | 1 | 0 | 被候选 2 弄丢 |
| 31 | ### 180 | 1 | 0 | 被候选 2 弄丢 |

### 双 4B（+8 / −5）

| val id | gold | seed | best | 备注 |
|---|---|---|---|---|
| 1 | ### 072 | 0 | 1 | 补零 |
| 7 | ### 004 | 0 | 1 | 补零 |
| 8 | ### 055 | 0 | 1 | 补零 |
| 17 | ### 023 | 0 | 1 | 补零 |
| 21 | ### 049 | 0 | 1 | 补零 |
| 10 | ### 191 | 0 | 1 | 非补零 |
| 26 | ### 809 | 0 | 1 | 非补零 |
| 44 | ### 167 | 0 | 1 | 非补零 |
| 22 | ### 834 | 1 | 0 | 被候选 1 弄丢 |
| 23 | ### 197 | 1 | 0 | 被候选 1 弄丢 |
| 29 | ### 468 | 1 | 0 | 被候选 1 弄丢 |
| 38 | ### 363 | 1 | 0 | 被候选 1 弄丢 |
| 43 | ### 250 | 1 | 0 | 被候选 1 弄丢 |

### 4B + DeepSeek（+9 / −4）

| val id | gold | seed | best | 备注 |
|---|---|---|---|---|
| 1 | ### 072 | 0 | 1 | 补零 |
| 7 | ### 004 | 0 | 1 | 补零 |
| 8 | ### 055 | 0 | 1 | 补零 |
| 13 | ### 024 | 0 | 1 | 补零 |
| 21 | ### 049 | 0 | 1 | 补零 |
| 24 | ### 012 | 0 | 1 | 补零 |
| 22 | ### 834 | 0 | 1 | 非补零 |
| 38 | ### 363 | 0 | 1 | 非补零 |
| 40 | ### 104 | 0 | 1 | 非补零 |
| 18 | ### 211 | 1 | 0 | 被候选 2 弄丢 |
| 34 | ### 480 | 1 | 0 | 被候选 2 弄丢 |
| 43 | ### 250 | 1 | 0 | 被候选 2 弄丢 |
| 44 | ### 167 | 1 | 0 | 被候选 2 弄丢 |

补零 6 题（1/7/8/13/21/24）全部来自候选 2 的示例增强；非补零 +3/−4，净 −1。未修好的补零题 `[9,17,25,41]` 中，25 输出 `### 23`（缺补零），9/41 没写 `###`，17 被截断。

## 附录 B：候选 prompt 摘要

| run | 候选 | 长度 | 关键内容 | `###` 提及 | 补零 |
|---|---|---|---|---|---|
| 双 9B | 0 | 100 | 上游 seed | 1 | 否 |
| 双 9B | 1 | 3,030 | 进制/回文、对称多项式/Vieta、计数/容斥 | 1 | 否 |
| 双 9B | 2 | 5,368 | 候选 1 + 正十二边形矩形题完整推导（51/54/315） | 2 | 否 |
| 4B+9B | 0 | 100 | 上游 seed | 1 | 否 |
| 4B+9B | 1 | 3,579 | Critical Formatting + 补零示例 + cube/frustum/集合计数 | 9 | 是 |
| 4B+9B | 2 | 4,322 | 候选 1 + 两圆公共切线、有理数分数求和（k=55） | 9 | 是 |
| 双 4B | 0 | 100 | 上游 seed | 1 | 否 |
| 双 4B | 1 | 3,265 | Critical Formatting + 补零示例 + 几何/集合/代数策略 | 6 | 是 |
| 双 4B | 2 | 3,345 | 候选 1 + 优化约束题（x76−x16）完整解法 | 6 | 是 |
| 4B+DeepSeek | 0 | 100 | 上游 seed | 1 | 否 |
| 4B+DeepSeek | 1 | 1,552 | leading zeros + `### 073` 示例 + 通用步骤/几何/计数策略 | 5 | 是 |
| 4B+DeepSeek | 2 | 3,585 | 候选 1 + 棱锥外接球、平行六面体、共线矩形、共圆四边形 | 9 | 是 |

## 附录 C：数据/复现命令

```bash
cd small-model

# 双 9B 完整复现
.venv-gepa/bin/python gepa/run_gepa_aime_local.py \
  --task-model qwen3.5-9b --task-base-url http://127.0.0.1:8001/v1 \
  --reflection-model qwen3.5-9b --reflection-base-url http://127.0.0.1:8001/v1 \
  --train-size 45 --val-size 45 --max-metric-calls 150 \
  --run-dir "$PWD/../runs/gepa_aime_local_dual9b_full"

# 4B task + 9B reflection 完整复现
.venv-gepa/bin/python gepa/run_gepa_aime_local.py \
  --task-model qwen3.5-4b --task-base-url http://127.0.0.1:8002/v1 \
  --train-size 45 --val-size 45 --max-metric-calls 150 \
  --run-dir "$PWD/../runs/gepa_aime_local_4b9b_full"

# 双 4B（task/reflection 都是 4B）完整复现
.venv-gepa/bin/python gepa/run_gepa_aime_local.py \
  --task-model qwen3.5-4b --task-base-url http://127.0.0.1:8002/v1 \
  --reflection-model qwen3.5-4b --reflection-base-url http://127.0.0.1:8002/v1 \
  --train-size 45 --val-size 45 --max-metric-calls 150 \
  --run-dir "$PWD/../runs/gepa_aime_local_dual4b_full"

# 4B task + DeepSeek reflection（Featherless；真实 key 在 small-model/.env，脚本不读取）
LOCAL_API_KEY="$FEATHERLESS_API_KEY" .venv-gepa/bin/python gepa/run_gepa_aime_local.py \
  --task-model qwen3.5-4b --task-base-url http://127.0.0.1:8002/v1 \
  --reflection-model deepseek-ai/DeepSeek-V4.1-Flash-1017 \
  --reflection-base-url https://api.featherless.ai/v1 \
  --train-size 45 --val-size 45 --max-metric-calls 150 \
  --run-dir "$PWD/../runs/gepa_aime_local_4b_deepseek_full"
```

逐题分数来自 `runs/gepa_aime_local_*_full/gepa_state.bin` 的 `prog_candidate_val_subscores`；gold 来自 `gepa.examples.aime.init_dataset()` 的 val split（shuffle seed 0）。
