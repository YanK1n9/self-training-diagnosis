# self-training-diagnosis：大模型自训练为什么变好，又为什么变差

让 Qwen3 用自己生成的答案反复训练自己，比较不同的答案筛选方式，再用对照实验查明模型为什么变差。先在可精确判分的合成任务上做，再到 GSM8K 和 MATH 上检验。

规模：48 条训练链、488 轮迭代、267 组干预评测；Qwen3-0.6B 和 1.7B，LoRA SFT + vLLM。

## 结论

除注明外，每种条件 2 个 seed，两个数为 seed 0 / 1。

**GSM8K / MATH**（第 6–8 轮平均正确率减起点，百分点）

1. **只用正确答案训练，0.6B 的 MATH 也会下降；原因是学习率偏高与递归训练叠加。** 学习率 1e-4 时 MATH 变化为 −4.1 / −6.5。把学习率降到 3e-5（+3.2 / +2.5），或者始终由起点模型生成训练样本（+1.4 / +0.4），下降都会消失。改变采样温度只能部分缓解，去掉筛选则更差。
2. **低学习率下，只用 10% 标注题就接近全标注的效果（0.6B，初步结果）。** GSM8K 与 MATH 合计，10% 标注为 +3.4 / +1.7，全标注为 +3.7 / +2.4，无标注的多数投票为 +1.9 / −0.5。

![公开基准上的对照实验](docs/5_benchmarks.png)

**合成任务**（多步算术、代码执行预测）

3. **有验证器时，自训练持续有效。** 单次采样正确率 0.6B 从 27.7% 升到 64.5%（20 轮，2 个 seed 平均），1.7B 从 44.6% 升到 70.7%（12 轮，1 个 seed）。
4. **一致不等于正确。** 多数投票训练 12 轮后，0.6B 在 16 次采样中全部一致的答案，正确率从 100% 降到 40% / 45%；学习率降到 3e-5 后仍降到 57% / 55%。1.7B 只降到 91%（1 个 seed），GSM8K / MATH 上第 8 轮仍在 95% 以上，所以这种失准取决于模型和任务。
5. **学习率 1e-4 下，只靠多数投票会让正确率下降；降低学习率后是否仍会下降，还没有定论。** 1e-4 时第 12 轮 0.6B 降到 22.2% / 23.4%（起点 27.7%），1.7B 降到 41.9%（起点 44.6%，1 个 seed）。3e-5 时 0.6B 第 10–12 轮平均变化为 +1.8 / −1.2，两个 seed 方向不同，按事先写定的标准不下结论。
6. **1e-4 下 0.6B 的退化主要来自数据，不是模型学不动。** 退化后的模型换成可信的 8B 数据仍能大幅提升，它自己选出的数据在后期则价值为负。seed 0 的证据更强。

![多数投票与学习率](docs/6_vote_learning_rate.png)

**没有成立的想法**

7. **预测平台期**：我事先登记了用外部数据增益预测平台期的方法，结果被证伪。增益归零后，模型仍靠自己的数据继续提升。
8. **自适应闸门**：用 10% 标注校准投票门槛，在合成任务上达到全部写定的标准，但在 GSM8K / MATH 上没有稳定胜过“只用标注题”，按写定的停止规则放弃。

<details>
<summary>合成任务主实验的图（学习率 1e-4）</summary>

![正确率轨迹](docs/1_trajectories.png)
![退化归因](docs/2_diagnosis.png)
![全票一致答案的正确率](docs/3_unanimous_votes.png)
![外部剂量与自训练](docs/4_external_dose.png)

每条线是一个 seed。图 4 的绿线是在当轮检查点上再用可信 8B 数据训练后的水平：不管从哪一轮出发，都落在差不多的高度，说明它主要反映这份数据的水平，而不是模型的上限。

</details>

## GSM8K / MATH 详细结果

第 6–8 轮平均正确率减第 0 轮，百分点：

| 模型 | 条件 | 学习率 | 合计 | GSM8K | MATH |
|---|---|---|---|---|---|
| 0.6B | 验证器筛选（基准） | 1e-4 | −1.4 / −2.7 | +1.2 / +1.0 | −4.1 / −6.5 |
| 0.6B | 训练样本改用 T=1.0 采样 | 1e-4 | +0.2 / +0.5 | +3.6 / +3.8 | −3.2 / −2.8 |
| 0.6B | 不筛选，对错都学 | 1e-4 | −7.7 / −5.7 | −6.3 / −3.0 | −9.2 / −8.5 |
| 0.6B | 始终由起点模型生成样本 | 1e-4 | +2.6 / +1.6 | +3.8 / +2.8 | +1.4 / +0.4 |
| 0.6B | 验证器筛选 | 3e-5 | +3.7 / +2.4 | +4.2 / +2.3 | +3.2 / +2.5 |
| 0.6B | 只用 10% 标注题 | 3e-5 | +3.4 / +1.7 | +4.7 / +4.0 | +2.1 / −0.6 |
| 0.6B | 10% 标注 + 闸门 | 3e-5 | +2.8 / +2.7 | +3.8 / +3.7 | +1.8 / +1.7 |
| 0.6B | 多数投票 | 3e-5 | +1.9 / −0.5 | +0.9 / +0.0 | +2.9 / −1.1 |
| 0.6B | 只用 10% 标注题 | 1e-4 | −5.8 / −8.3 | −2.5 / −7.1 | −9.2 / −9.6 |
| 0.6B | 10% 标注 + 闸门 | 1e-4 | −5.9 / −7.7 | −2.0 / −5.3 | −9.9 / −10.2 |
| 0.6B | 多数投票 | 1e-4 | −3.2 / −1.3 | −0.9 / +1.4 | −5.5 / −4.0 |
| 1.7B | 验证器筛选 | 1e-4 | +1.2 / +0.3 | +3.4 / +3.2 | −1.0 / −2.6 |
| 1.7B | 多数投票 | 1e-4 | −0.9 / −2.0 | +0.9 / +0.9 | −2.7 / −4.8 |

- **能力受损，不只是采样变差**：贪心解码的 MATH 正确率也从 54.3% 降到 49.3% / 46.1%，升高采样温度不能恢复（[解码对照](results/math_decode_probe.json)）。
- **3e-5 的低标注和多数投票实验是事后补充的**：1e-4 的结果出来后才决定重跑，原来的“不达标”判定保留在[设计文档](designs/benchmarks.md)里。
- 起点正确率：0.6B 约 54%，1.7B 约 75%。

## 方法

每一轮：生成新题 → 当前模型每题采样 16 次 → 筛选 → LoRA 续训固定 64 步 → 在固定的 608 题上评测（GSM8K / MATH 实验为各 304 题）。学习率除注明外为 1e-4。

| 条件 | 筛选方式 |
|---|---|
| STaR，新鲜题源 | 精确验证器，每轮换新题 |
| STaR，固定题池 | 精确验证器，反复用同一批题 |
| 多数投票 | 前 8 次采样的相对多数答案（至少 2 票），不看标准答案 |
| 只用标注题 | 每轮只标注约 10% 的题，只用这些题的正确解答 |
| 闸门 | 用标注题估计票数对应的正确率，只收预计正确率 ≥ 90% 的伪标签，再加标注题的正确解答 |

两种干预各固定一个因素：

| 干预 | 固定什么 | 测什么 |
|---|---|---|
| 数据互换 | 模型固定为基础模型，换上第 t 轮的数据 | 这轮数据的价值 |
| 外部剂量 | 数据固定为可信的 8B 解答，换上第 t 轮的模型 | 模型还能不能从可信数据中学到东西 |

- **合成任务**：多步算术和代码执行预测，各 8 个难度，由程序生成并精确判分。训练题与评测题按内容去重。
- **公开基准**：GSM8K，以及 MATH 中答案为整数的子集；训练题来自 train，评测题来自 test，已去掉文本重复的题。
- **能力指标 x**：每题正确率的平滑 logit 再取平均。它受采样次数影响，所以所有比较都统一只取前 32 个样本。

## 预注册结果

[preregistration.md](preregistration.md) 写于看到任何 1.7B 结果之前，正文保持原样。逐条结果见 [prereg_results](results/prereg_results_2026-12-19.md)。

| 预测 | 判定 |
|---|---|
| P1 多数投票链的涨跌由数据价值的正负决定（1.7B） | 未被证伪，但变化太小，方向检验没有信息 |
| P2 增益模型用前 3 轮预测后期，优于曲线外推 | **被证伪**（误差 0.88，基线 0.84） |
| P3 0.6B 在外部剂量增益归零处停下 | **被证伪**（预测 x ≤ 0.34，实际平均 0.99） |
| P4 原始的“再生数”指标预测不了平台期 | 成立 |
| P5 两个规模的减速程度接近 | 达到登记标准，但 1.7B 只有 1 个 seed |

预注册原先提交在本地仓库，没有第三方时间戳；`preregistration.sha256` 只能证明内容未改，不能证明写作时间。文中提到的 PROJECT_PLAN 是内部规划文档，未公开。

## 实验设计文档

每组实验启动前先写好条件和判定标准，结果追加在后面，不改原标准：[低标注](designs/low_label.md)、[公开基准](designs/benchmarks.md)、[MATH 下降诊断](designs/math_drop.md)、[合成任务学习率对照](designs/synth_lr.md)。公开时只删去了内部协作用语并改了文件名；这些文档没有第三方时间戳。

## 局限

- **seed 少**：多数条件只有 2 个 seed，合成任务上的 1.7B 每种条件只有 1 个，都不足以声称统计显著。
- **规模小**：只有 0.6B 和 1.7B，且都用 LoRA。学习率只试了 1e-4 和 3e-5 两档，低学习率实验只有 0.6B。
- **归因结论只对 0.6B 比较清楚**：1.7B 多数投票链的数据价值在 0 附近波动（平均 +0.03），不能说数据有害。
- **公开基准的绝对分数不能与完整 MATH 比较**：这里只保留答案为整数的题；基础模型也可能在预训练中见过这些题。
- **噪声**：合成任务单轮增益的测量噪声约 0.13（x 的单位），和后期每轮的真实增益相当，单轮的涨跌不宜解读。
- 登记的平台期判据会误报：有的链触发后又继续增长。

正在进行：合成任务上 3e-5 的验证器参照链。下一步：在 1.7B 上检验“10% 标注接近全标注”，并用 GRPO 比较真实奖励与多数投票奖励。

## 复现

图表和 README 中的主要数字只依赖 `results/`，不需要 GPU：

```bash
pip install numpy matplotlib
python -m analysis.make_figures          # 重画 docs/ 并打印各链数字
python -m analysis.gain_model            # P2 所用的增益模型
python -m unittest discover -s tests
```

完整训练需要一张约 48 GB 显存的 GPU，模型放在 `~/checkpoints/hf/`：

```bash
pip install -r requirements.txt
python -m loop.run_chain --model Qwen3-0.6B --loop star --cond fresh --seed 0
python -m loop.run_chain --model Qwen3-0.6B --loop mv   --cond fresh --seed 0
python -m loop.interventions --run-id Qwen3-0.6B-mv-fresh-s0 --kind swap --rounds 1-12
python -m loop.interventions --run-id Qwen3-0.6B-mv-fresh-s0 --kind ext --ext-model Qwen3-8B --ext-hard --rounds 0-12
python -m analysis.matched_x --run-id Qwen3-0.6B-mv-fresh-s0
```

GSM8K / MATH 实验先把两个数据集的 parquet 文件放到 `~/datasets/rsi-measurement/bench/raw/`（来源和版本见脚本开头，另需 pandas 和 pyarrow），然后：

```bash
python scripts/prepare_bench.py
B="--model Qwen3-0.6B --cond fresh --seed 0 --families gsm8k,math --rounds 8 --key-rounds 0"
python -m loop.run_chain $B --loop star --tag bench                      # 基准，学习率 1e-4
python -m loop.run_chain $B --loop star --tag bench-lr3 --lr 3e-5        # 低学习率
python -m loop.run_chain $B --loop star --tag bench-base --sampler base  # 始终由起点模型生成样本
python -m loop.run_chain $B --loop lab  --tag bench-lr3 --lr 3e-5        # 只用 10% 标注题
python -m analysis.bench_verdict 0.6B-star-fresh-s0-bench 0.6B-star-fresh-s0-bench-lr3
```

中断后重跑同一条命令，会跳过已完成的步骤。0.6B 每轮约 1 小时，1.7B 约 2.3 小时。

| 目录 | 内容 |
|---|---|
| `tasks/` | 出题、公开基准读取与精确判分 |
| `loop/` | 采样、筛选、训练、整条链、两种干预、新意对照实验 |
| `analysis/` | 统一采样数重算、增益模型、公开基准判定、解码对照、画图 |
| `designs/` | 各组实验启动前写定的设计和判定 |
| `scripts/` | 公开基准的数据准备 |
| `eval/` | 任务难度标定 |
| `results/` | 汇总数字（不含模型原始输出和权重） |

## 参考

- Zelikman et al., 2022. *STaR: Bootstrapping Reasoning With Reasoning.*
- Wang et al., 2022. *Self-Consistency Improves Chain of Thought Reasoning in Language Models.*
- Cobbe et al., 2021. *Training Verifiers to Solve Math Word Problems*（GSM8K）.
- Hendrycks et al., 2021. *Measuring Mathematical Problem Solving With the MATH Dataset.*
