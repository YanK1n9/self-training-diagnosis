# self-training-diagnosis：大模型自训练为什么变好，又为什么变差

让 Qwen3 用自己生成的答案反复训练自己，比较“有验证器”和“只靠多数投票”两种筛选方式，并用干预实验区分两种失败原因：**训练数据变差**，还是**模型学不动了**。

规模：10 条训练链、136 轮迭代、267 组干预评测；Qwen3-0.6B 和 1.7B，LoRA SFT + vLLM。

## 结论

1. **有验证器时，自训练持续有效。** 0.6B 单次采样正确率 27.7% → 64.5%（20 轮，2 个 seed 平均），1.7B 44.6% → 70.7%（12 轮，1 个 seed）。
2. **只靠多数投票时，正确率不升反降。** 12 轮后 0.6B 为 22.2% 和 23.4%（起点 27.7%），1.7B 为 41.9%（起点 44.6%）。训练数据的正确比例同时下降：0.6B 从约 56% 降到 22–27%，1.7B 从 71% 降到 52%。
3. **0.6B 的退化主要来自数据，不是模型学不动。** 同一批退化的检查点，换成可信的 8B 数据仍能大幅提升，幅度没有衰减；而它们自己选出的数据用来训练基础模型，后期价值为负。
4. **一致不等于正确。** 0.6B 第 1 轮 16 次采样全部一致的答案 100% 正确，第 12 轮只有 40–45%。同期 1.7B 仍有 91%，所以这种失准的程度与模型有关。
5. **外部数据的增益归零，不代表自训练到顶。** 我事先登记了用这一增益预测平台期的方法，结果被证伪：增益归零后，模型仍靠自己的数据继续提升。

![正确率轨迹](docs/1_trajectories.png)
![退化归因](docs/2_diagnosis.png)
![全票一致答案的正确率](docs/3_unanimous_votes.png)
![外部剂量与自训练](docs/4_external_dose.png)

图中每条线是一个 seed。图 4 的绿线是在当轮检查点上再用可信 8B 数据训练后的水平：不管从哪一轮出发，都落在差不多的高度，说明它主要反映这份数据的水平，而不是模型的上限。

## 方法

每一轮：生成新题 → 当前模型每题采样 16 次 → 筛选 → LoRA 续训固定 64 步 → 在固定的 608 题上评测。

| 条件 | 筛选方式 |
|---|---|
| STaR，新鲜题源 | 精确验证器，每轮换新题 |
| STaR，固定题池 | 精确验证器，反复用同一批题 |
| 多数投票 | 前 8 次采样的相对多数答案（至少 2 票），不看标准答案 |

两种干预各固定一个因素：

| 干预 | 固定什么 | 测什么 |
|---|---|---|
| 数据互换 | 模型固定为基础模型，换上第 t 轮的数据 | 这轮数据的价值 |
| 外部剂量 | 数据固定为可信的 8B 解答，换上第 t 轮的模型 | 模型还能不能从可信数据中学到东西 |

- **任务**：多步算术和代码执行预测，各 8 个难度，由程序生成并精确判分。训练题与评测题按内容去重。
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

## 局限

- 1.7B 每种条件只有 1 个 seed；0.6B 多数投票只有 2 个。
- 归因结论只对 0.6B 比较清楚。1.7B 多数投票链的数据价值在 0 附近波动（平均 +0.03），不能说数据有害。
- 只有合成任务，没有在 GSM8K、MATH 等公开基准上验证。
- 单轮增益的测量噪声约 0.13（x 的单位），和后期每轮的真实增益相当，单轮的涨跌不宜解读。
- 登记的平台期判据会误报：有的链触发后又继续增长。

下一步：研究用少量标注及时发现投票失准，并迁移到公开基准。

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

中断后重跑同一条命令，会跳过已完成的步骤。0.6B 每轮约 1 小时，1.7B 约 2.3 小时。

| 目录 | 内容 |
|---|---|
| `tasks/` | 出题与精确判分 |
| `loop/` | 采样、筛选、训练、整条链、两种干预、新意对照实验 |
| `analysis/` | 统一采样数重算、增益模型、画图 |
| `eval/` | 任务难度标定 |
| `results/` | 汇总数字（不含模型原始输出和权重） |

## 参考

- Zelikman et al., 2022. *STaR: Bootstrapping Reasoning With Reasoning.*
- Wang et al., 2022. *Self-Consistency Improves Chain of Thought Reasoning in Language Models.*
