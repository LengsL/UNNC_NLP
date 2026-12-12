# RNML v2 运行验收与实验记录

日期 **2026-12-07**。14/15 的 18 项新增正式实验和两套统计均已执行并保存，账本总计 72,000 条 Validation 预测。Final Test 未运行。

## 正式实验结果与最终数字验收

两本均由实际保存的逐样本预测复算。BANKING77 首项 Task Margin Only Seed 42 使用学生保存的正式结果，其余 17 项按冻结计划依次运行，每项保存后核验磁盘账本。所有拟合沿用 Pool 与 TrainingArguments，指标仅来自 Validation。Final Test 保持关闭。

CLINC150 的 TF-IDF + Prototype Seed 42 首次训练后遇到 Windows 文件替换拒绝，首次预测未落盘。随后按同一配置重跑该键并保存。后续遇到的短暂写入拒绝经原子写入重试后成功提交。

最终复验在独立的 NLP_CW1 IPython 会话中执行。两本从磁盘各恢复 3 折 OOF、9 个历史键和 9 个新增正式键，`goal` 均直接进入 analysis，识别到 0 个待运行键。两本的 nbformat、逐单元语法及实际统计输出通过检查，默认设为 `preflight`。22 个受保护历史文件的 SHA256 在正式续跑前后一致。

| 数据集 | 新增正式键 | 历史对照键 | OOF 折 | Validation 总记录 | 新增 Validation 记录 |
| --- | --- | --- | --- | --- | --- |
| BANKING77 | 9 | 9 | 3 | 18,000 | 9,000 |
| CLINC150 | 9 | 9 | 3 | 54,000 | 27,000 |

### BANKING77 六方法比较

每格三个独立训练结果按 Seed 42、123、456 排列。汇总为均值 ± 样本标准差，指标以百分数表示。

| 方法 | Accuracy 三 Seed | Accuracy 汇总 | Macro-F1 三 Seed | Macro-F1 汇总 |
| --- | --- | --- | --- | --- |
| Standard LoRA | 88.80 / 88.80 / 88.70 | 88.77 ± 0.06 | 88.49 / 88.25 / 88.45 | 88.40 ± 0.13 |
| RNML v1 | 88.60 / 88.70 / 88.40 | 88.57 ± 0.15 | 88.28 / 88.22 / 88.06 | 88.19 ± 0.11 |
| RNML-Random | 88.20 / 88.50 / 88.90 | 88.53 ± 0.35 | 87.81 / 87.98 / 88.57 | 88.12 ± 0.40 |
| Task Margin Only | 88.50 / 88.30 / 88.40 | 88.40 ± 0.10 | 88.19 / 87.66 / 88.09 | 87.98 ± 0.28 |
| TF-IDF + Prototype | 88.70 / 88.70 / 88.40 | 88.60 ± 0.17 | 88.43 / 88.22 / 88.09 | 88.25 ± 0.17 |
| RNML v2 | 88.40 / 88.30 / 88.50 | 88.40 ± 0.10 | 88.13 / 87.66 / 88.22 | 88.00 ± 0.30 |

#### BANKING77 固定评价图上的错误

每种方法对同一 Validation 集预测三次。下表是三个 Seed 的错误事件之和，同一个样本可在多个 Seed 重复。定向近邻和非近邻都使用固定评价图。

| 方法 | 全部错误 | TF-IDF 近邻 | TF-IDF 非近邻 | 任务图近邻 | 任务图非近邻 |
| --- | --- | --- | --- | --- | --- |
| Standard LoRA | 337 | 227 | 110 | 256 | 81 |
| RNML v1 | 343 | 232 | 111 | 262 | 81 |
| RNML-Random | 344 | 233 | 111 | 262 | 82 |
| Task Margin Only | 348 | 235 | 113 | 263 | 85 |
| TF-IDF + Prototype | 342 | 230 | 112 | 259 | 83 |
| RNML v2 | 348 | 234 | 114 | 263 | 85 |

#### BANKING77 同 Seed 配对统计

方向为候选减参考。变化及 95% 区间以百分点表示。每个比较使用同一 Source ID 重采样 2,000 次。精确 McNemar 的 p 值在各数据集预设 18 项族内用 Holm 调整。

| 参考 → 候选 | Seed | 纠正 / 回退 | Δ Accuracy [95% CI] | Δ Macro-F1 [95% CI] | McNemar p | Holm p |
| --- | --- | --- | --- | --- | --- | --- |
| RNML v1 → Task Margin Only | 42 | 6 / 7 | -0.10 [-0.80, +0.60] | -0.09 [-0.82, +0.64] | 1 | 1 |
| RNML v1 → TF-IDF + Prototype | 42 | 2 / 1 | +0.10 [-0.20, +0.40] | +0.15 [-0.17, +0.55] | 1 | 1 |
| Task Margin Only → RNML v2 | 42 | 3 / 4 | -0.10 [-0.60, +0.40] | -0.06 [-0.64, +0.50] | 1 | 1 |
| TF-IDF + Prototype → RNML v2 | 42 | 4 / 7 | -0.30 [-1.00, +0.30] | -0.30 [-0.98, +0.33] | 0.5488 | 1 |
| Standard LoRA → RNML v2 | 42 | 2 / 6 | -0.40 [-1.00, +0.10] | -0.36 [-0.98, +0.19] | 0.2891 | 1 |
| RNML v1 → RNML v2 | 42 | 4 / 6 | -0.20 [-0.80, +0.40] | -0.15 [-0.86, +0.51] | 0.7539 | 1 |
| RNML v1 → Task Margin Only | 123 | 1 / 5 | -0.40 [-0.90, +0.10] | -0.56 [-1.20, -0.09] | 0.2188 | 1 |
| RNML v1 → TF-IDF + Prototype | 123 | 1 / 1 | +0.00 [-0.30, +0.30] | +0.00 [-0.33, +0.31] | 1 | 1 |
| Task Margin Only → RNML v2 | 123 | 0 / 0 | +0.00 [+0.00, +0.00] | +0.00 [-0.02, +0.04] | 1 | 1 |
| TF-IDF + Prototype → RNML v2 | 123 | 1 / 5 | -0.40 [-0.90, +0.10] | -0.56 [-1.20, -0.07] | 0.2188 | 1 |
| Standard LoRA → RNML v2 | 123 | 2 / 7 | -0.50 [-1.10, +0.10] | -0.59 [-1.33, +0.02] | 0.1797 | 1 |
| RNML v1 → RNML v2 | 123 | 1 / 5 | -0.40 [-0.90, +0.10] | -0.56 [-1.19, -0.09] | 0.2188 | 1 |
| RNML v1 → Task Margin Only | 456 | 5 / 5 | +0.00 [-0.60, +0.60] | +0.03 [-0.70, +0.86] | 1 | 1 |
| RNML v1 → TF-IDF + Prototype | 456 | 1 / 1 | +0.00 [-0.30, +0.30] | +0.04 [-0.18, +0.32] | 1 | 1 |
| Task Margin Only → RNML v2 | 456 | 1 / 0 | +0.10 [+0.00, +0.30] | +0.13 [+0.00, +0.46] | 1 | 1 |
| TF-IDF + Prototype → RNML v2 | 456 | 5 / 4 | +0.10 [-0.50, +0.70] | +0.12 [-0.53, +0.95] | 1 | 1 |
| Standard LoRA → RNML v2 | 456 | 4 / 6 | -0.20 [-0.80, +0.40] | -0.23 [-0.96, +0.45] | 0.7539 | 1 |
| RNML v1 → RNML v2 | 456 | 5 / 4 | +0.10 [-0.50, +0.70] | +0.16 [-0.50, +0.97] | 1 | 1 |

#### BANKING77 2×2 消融与交互

交互为两项同时启用 − 仅任务图 − 仅 Prototype + RNML v1。每个区间基于同一批 Validation 样本配对重采样，条件为给定已训练 Seed。

| Seed | RNML v1（Acc/F1%） | Task Margin Only（Acc/F1%） | TF-IDF + Prototype（Acc/F1%） | RNML v2（Acc/F1%） |
| --- | --- | --- | --- | --- |
| 42 | 88.60 / 88.28 | 88.50 / 88.19 | 88.70 / 88.43 | 88.40 / 88.13 |
| 123 | 88.70 / 88.22 | 88.30 / 87.66 | 88.70 / 88.22 | 88.30 / 87.66 |
| 456 | 88.40 / 88.06 | 88.40 / 88.09 | 88.40 / 88.09 | 88.50 / 88.22 |

| Seed | 指标 | 交互百分点 | 95% CI |
| --- | --- | --- | --- |
| 42 | accuracy | -0.20 | [-0.90, +0.50] |
| 42 | macro_f1 | -0.21 | [-0.94, +0.49] |
| 123 | accuracy | +0.00 | [-0.30, +0.30] |
| 123 | macro_f1 | +0.00 | [-0.31, +0.34] |
| 456 | accuracy | +0.10 | [-0.20, +0.40] |
| 456 | macro_f1 | +0.09 | [-0.26, +0.48] |

#### BANKING77 Prototype 与 GPU 记录

下表的资格率分母为训练时出现的样本。中心可用与激活两栏给出直接记录的分子和分母。距离采用已初始化的合格样本。

| 方法 | Seed | 合格样本 % | 中心可用 | 激活 | Prototype 损失 | 类内距离 | Warm-up 步 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| TF-IDF + Prototype | 42 | 35.08 | 8,963/9,468 | 8,963/8,963 | 0.17152 | 0.17152 | 563 |
| TF-IDF + Prototype | 123 | 35.80 | 9,143/9,663 | 9,143/9,143 | 0.17258 | 0.17258 | 563 |
| TF-IDF + Prototype | 456 | 35.39 | 9,089/9,551 | 9,089/9,089 | 0.17078 | 0.17078 | 563 |
| RNML v2 | 42 | 35.10 | 8,964/9,473 | 8,964/8,964 | 0.17333 | 0.17333 | 563 |
| RNML v2 | 123 | 35.69 | 9,114/9,632 | 9,114/9,114 | 0.17259 | 0.17259 | 563 |
| RNML v2 | 456 | 35.42 | 9,093/9,560 | 9,093/9,093 | 0.17021 | 0.17021 | 563 |

| 方法 | Seed | 优化步 | 训练秒 | 预测秒 | 训练峰值分配 MiB |
| --- | --- | --- | --- | --- | --- |
| rnml_v2 | 42 | 1689 | 225.08 | 3.47 | 1,818.91 |
| rnml_v2 | 123 | 1689 | 228.20 | 3.49 | 1,818.91 |
| rnml_v2 | 456 | 1689 | 228.92 | 3.48 | 1,818.91 |
| task_margin_only | 42 | 1689 | 218.81 | 3.49 | 1,759.19 |
| task_margin_only | 123 | 1689 | 214.12 | 3.48 | 1,759.69 |
| task_margin_only | 456 | 1689 | 215.28 | 3.47 | 1,759.69 |
| tfidf_prototype | 42 | 1689 | 230.16 | 3.48 | 1,818.54 |
| tfidf_prototype | 123 | 1689 | 227.15 | 3.49 | 1,818.91 |
| tfidf_prototype | 456 | 1689 | 229.45 | 3.49 | 1,818.91 |

九项新增正式训练合计 2,017.18 秒，Validation 预测 31.33 秒。已复用的三折 OOF 额外训练合计 603.12 秒，预测 48.08 秒。

任务图 SHA256 为 f859df4819cfbdf6bd787070491692b8225eaa10be09f074ddf3267baec3e635。Notebook SHA256 为 6a748b387832826b5df3410c515be3ec9cbecd5021becdf1c25d4b173f67a160。[已执行 Notebook](../notebooks/14_Proposed_v2_banking77.ipynb)

### CLINC150 六方法比较

每格三个独立训练结果按 Seed 42、123、456 排列。汇总为均值 ± 样本标准差，指标以百分数表示。

| 方法 | Accuracy 三 Seed | Accuracy 汇总 | Macro-F1 三 Seed | Macro-F1 汇总 |
| --- | --- | --- | --- | --- |
| Standard LoRA | 95.73 / 95.83 / 95.57 | 95.71 ± 0.13 | 95.70 / 95.79 / 95.54 | 95.68 ± 0.13 |
| RNML v1 | 95.77 / 95.67 / 95.70 | 95.71 ± 0.05 | 95.74 / 95.62 / 95.67 | 95.68 ± 0.06 |
| RNML-Random | 95.77 / 95.73 / 95.63 | 95.71 ± 0.07 | 95.73 / 95.70 / 95.60 | 95.68 ± 0.07 |
| Task Margin Only | 95.80 / 95.73 / 95.73 | 95.76 ± 0.04 | 95.77 / 95.69 / 95.69 | 95.72 ± 0.05 |
| TF-IDF + Prototype | 95.77 / 95.67 / 95.73 | 95.72 ± 0.05 | 95.74 / 95.62 / 95.71 | 95.69 ± 0.06 |
| RNML v2 | 95.80 / 95.73 / 95.73 | 95.76 ± 0.04 | 95.77 / 95.69 / 95.69 | 95.72 ± 0.05 |

#### CLINC150 固定评价图上的错误

每种方法对同一 Validation 集预测三次。下表是三个 Seed 的错误事件之和，同一个样本可在多个 Seed 重复。定向近邻和非近邻都使用固定评价图。

| 方法 | 全部错误 | TF-IDF 近邻 | TF-IDF 非近邻 | 任务图近邻 | 任务图非近邻 |
| --- | --- | --- | --- | --- | --- |
| Standard LoRA | 386 | 175 | 211 | 165 | 221 |
| RNML v1 | 386 | 177 | 209 | 163 | 223 |
| RNML-Random | 386 | 177 | 209 | 162 | 224 |
| Task Margin Only | 382 | 180 | 202 | 161 | 221 |
| TF-IDF + Prototype | 385 | 176 | 209 | 163 | 222 |
| RNML v2 | 382 | 180 | 202 | 161 | 221 |

#### CLINC150 同 Seed 配对统计

方向为候选减参考。变化及 95% 区间以百分点表示。每个比较使用同一 Source ID 重采样 2,000 次。精确 McNemar 的 p 值在各数据集预设 18 项族内用 Holm 调整。

| 参考 → 候选 | Seed | 纠正 / 回退 | Δ Accuracy [95% CI] | Δ Macro-F1 [95% CI] | McNemar p | Holm p |
| --- | --- | --- | --- | --- | --- | --- |
| RNML v1 → Task Margin Only | 42 | 3 / 2 | +0.03 [-0.10, +0.20] | +0.03 [-0.13, +0.20] | 1 | 1 |
| RNML v1 → TF-IDF + Prototype | 42 | 0 / 0 | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] | 1 | 1 |
| Task Margin Only → RNML v2 | 42 | 0 / 0 | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] | 1 | 1 |
| TF-IDF + Prototype → RNML v2 | 42 | 3 / 2 | +0.03 [-0.10, +0.20] | +0.03 [-0.13, +0.20] | 1 | 1 |
| Standard LoRA → RNML v2 | 42 | 5 / 3 | +0.07 [-0.13, +0.23] | +0.07 [-0.13, +0.29] | 0.7266 | 1 |
| RNML v1 → RNML v2 | 42 | 3 / 2 | +0.03 [-0.10, +0.20] | +0.03 [-0.13, +0.20] | 1 | 1 |
| RNML v1 → Task Margin Only | 123 | 4 / 2 | +0.07 [-0.10, +0.23] | +0.07 [-0.09, +0.26] | 0.6875 | 1 |
| RNML v1 → TF-IDF + Prototype | 123 | 0 / 0 | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] | 1 | 1 |
| Task Margin Only → RNML v2 | 123 | 0 / 0 | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] | 1 | 1 |
| TF-IDF + Prototype → RNML v2 | 123 | 4 / 2 | +0.07 [-0.10, +0.23] | +0.07 [-0.09, +0.26] | 0.6875 | 1 |
| Standard LoRA → RNML v2 | 123 | 4 / 7 | -0.10 [-0.33, +0.10] | -0.10 [-0.34, +0.14] | 0.5488 | 1 |
| RNML v1 → RNML v2 | 123 | 4 / 2 | +0.07 [-0.10, +0.23] | +0.07 [-0.09, +0.26] | 0.6875 | 1 |
| RNML v1 → Task Margin Only | 456 | 5 / 4 | +0.03 [-0.17, +0.23] | +0.02 [-0.19, +0.23] | 1 | 1 |
| RNML v1 → TF-IDF + Prototype | 456 | 1 / 0 | +0.03 [+0.00, +0.10] | +0.04 [+0.00, +0.13] | 1 | 1 |
| Task Margin Only → RNML v2 | 456 | 0 / 0 | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] | 1 | 1 |
| TF-IDF + Prototype → RNML v2 | 456 | 5 / 5 | +0.00 [-0.20, +0.20] | -0.01 [-0.24, +0.20] | 1 | 1 |
| Standard LoRA → RNML v2 | 456 | 9 / 4 | +0.17 [-0.07, +0.40] | +0.16 [-0.08, +0.41] | 0.2668 | 1 |
| RNML v1 → RNML v2 | 456 | 5 / 4 | +0.03 [-0.17, +0.23] | +0.02 [-0.19, +0.23] | 1 | 1 |

#### CLINC150 2×2 消融与交互

交互为两项同时启用 − 仅任务图 − 仅 Prototype + RNML v1。每个区间基于同一批 Validation 样本配对重采样，条件为给定已训练 Seed。

| Seed | RNML v1（Acc/F1%） | Task Margin Only（Acc/F1%） | TF-IDF + Prototype（Acc/F1%） | RNML v2（Acc/F1%） |
| --- | --- | --- | --- | --- |
| 42 | 95.77 / 95.74 | 95.80 / 95.77 | 95.77 / 95.74 | 95.80 / 95.77 |
| 123 | 95.67 / 95.62 | 95.73 / 95.69 | 95.67 / 95.62 | 95.73 / 95.69 |
| 456 | 95.70 / 95.67 | 95.73 / 95.69 | 95.73 / 95.71 | 95.73 / 95.69 |

| Seed | 指标 | 交互百分点 | 95% CI |
| --- | --- | --- | --- |
| 42 | accuracy | +0.00 | [+0.00, +0.00] |
| 42 | macro_f1 | +0.00 | [+0.00, +0.00] |
| 123 | accuracy | +0.00 | [+0.00, +0.00] |
| 123 | macro_f1 | +0.00 | [+0.00, +0.00] |
| 456 | accuracy | -0.03 | [-0.10, +0.00] |
| 456 | macro_f1 | -0.04 | [-0.13, +0.00] |

#### CLINC150 Prototype 与 GPU 记录

下表的资格率分母为训练时出现的样本。中心可用与激活两栏给出直接记录的分子和分母。距离采用已初始化的合格样本。

| 方法 | Seed | 合格样本 % | 中心可用 | 激活 | Prototype 损失 | 类内距离 | Warm-up 步 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| TF-IDF + Prototype | 42 | 60.05 | 24,239/27,013 | 24,239/24,239 | 0.15486 | 0.15486 | 938 |
| TF-IDF + Prototype | 123 | 58.66 | 23,851/26,388 | 23,851/23,851 | 0.15335 | 0.15335 | 938 |
| TF-IDF + Prototype | 456 | 58.90 | 23,841/26,496 | 23,841/23,841 | 0.15404 | 0.15404 | 938 |
| RNML v2 | 42 | 59.86 | 24,210/26,927 | 24,210/24,210 | 0.15542 | 0.15542 | 938 |
| RNML v2 | 123 | 58.71 | 23,862/26,411 | 23,862/23,862 | 0.15370 | 0.15370 | 938 |
| RNML v2 | 456 | 58.78 | 23,793/26,441 | 23,793/23,793 | 0.15448 | 0.15448 | 938 |

| 方法 | Seed | 优化步 | 训练秒 | 预测秒 | 训练峰值分配 MiB |
| --- | --- | --- | --- | --- | --- |
| rnml_v2 | 42 | 2814 | 380.32 | 10.40 | 1,819.99 |
| rnml_v2 | 123 | 2814 | 386.39 | 10.43 | 1,819.99 |
| rnml_v2 | 456 | 2814 | 388.07 | 10.63 | 1,819.99 |
| task_margin_only | 42 | 2814 | 354.19 | 10.37 | 1,760.55 |
| task_margin_only | 123 | 2814 | 359.09 | 10.48 | 1,760.55 |
| task_margin_only | 456 | 2814 | 359.02 | 10.47 | 1,760.55 |
| tfidf_prototype | 42 | 2814 | 387.03 | 10.42 | 1,819.61 |
| tfidf_prototype | 123 | 2814 | 384.49 | 10.53 | 1,819.99 |
| tfidf_prototype | 456 | 2814 | 385.24 | 10.44 | 1,819.99 |

九项新增正式训练合计 3,383.83 秒，Validation 预测 94.18 秒。已复用的三折 OOF 额外训练合计 943.69 秒，预测 77.14 秒。

任务图 SHA256 为 03638987901b285c3d01fbedbbee4e6dbc6a00e95f168381917d22c5db4a5490。Notebook SHA256 为 c5110b555988f4039b0a0ae2ad7588d19ae0f93d91e2a227e99925af430ce192。[已执行 Notebook](../notebooks/15_Proposed_v2_clinc150.ipynb)

## 早期验收快照

下文保留最终矩阵完成前各阶段的实测结果、运行状态和文件哈希。

## Seed 42 的 CUDA 接口验收

在 NLP_CW1（PyTorch 2.11.0+cu128、CUDA 12.8、RTX 5060 Laptop GPU）使用本机缓存的 RoBERTa-base 权重、Notebook 的 LoRA 配置与冻结任务图。每个变体用一组形状为 16×128 的合成输入，调用正式 Trainer 的损失接口做前向和反向。六个组合的 LoRA 与分类头梯度均有限且非零，各自可训练参数数目与冻结预算相符。

| 数据集 | 可训练参数 | Task Margin Only 峰值分配 | TF-IDF + Prototype 峰值分配 | RNML v2 峰值分配 |
|---|---:|---:|---:|---:|
| BANKING77 | 944,717 | 1,745.18 MiB | 1,814.30 MiB | 1,814.30 MiB |
| CLINC150 | 1,000,854 | 1,754.13 MiB | 1,815.54 MiB | 1,816.79 MiB |

四个 Prototype 组合另在 CUDA 上用合成向量核对 warm-up 边界、正拉近损失、独立 hidden-state 梯度与 EMA。全部通过。表中显存来自接口验收。未建立优化器，模型参数逐张量核对一致，未运行正式训练、Validation 或 Final Test。24 个 Notebook 与分析代码文件的 SHA256 保持一致。两本仍以 `preflight` 保存，干净会话确认 `goal` 下一项为 `task_margin_only`、Seed 42。

## 学生 Core 整合与真实验收

两份输入 Notebook 的 `student-core` 源码一致。将该源码合入主项目的 14/15，保留主项目的冻结协议、历史账本和 OOF 归档。两份输入附件保持原样。

- 在 NLP_CW1 的独立 IPython 中复现原稿的问题后修正。三种新变体均走既有排名 Margin，TF-IDF Prototype 通过对应固定图执行。标为无效的竞争者和全空行的辅助项为零，包含真实类 logit 为负的例子。Prototype 的 pull 和 EMA 均显式受 warm-up 控制。Objective 配置修订号为 `student-core-v1-interface-fix1`。建图规则及任务图哈希保持不变。
- **PASS**。两本 `student-acceptance` 各四项通过。另用四组独立夹具检查全空邻居的损失及梯度、TF-IDF Margin 与 v1 的数值和梯度一致、两种 Prototype 变体在 warm-up 边界的目标项、旧中心快照、EMA、padding 梯度及不合格样本行为。
- **PASS**。从实际 OOF 逐类重算每一行的邻居，核对定向排序、空位填充和哈希。两本均保存完整任务图、覆盖率表和组件验收输出。干净会话检查下一阶段为 Seed 42 smoke。
- **PASS**。6 折 OOF 和 18 个历史 Validation 键从磁盘复验到原值。先前统计继续保留，22 个保护文件的哈希一致。新增正式训练及 Final Test 均为 NOT RUN。

| 数据集 | 任务图边数 | TF-IDF 边数 | 共有边 | Jaccard | 无任务邻居的类 | 任务图覆盖的历史稳定方向 | TF-IDF 覆盖的历史稳定方向 |
|---|---:|---:|---:|---:|---:|---:|---:|
| BANKING77 | 329 | 385 | 173 | 31.98% | 1 | 47/60（78.33%） | 41/60（68.33%） |
| CLINC150 | 390 | 750 | 165 | 16.92% | 16 | 30/64（46.88%） | 28/64（43.75%） |

任务图只使用训练 Pool 的 OOF，历史 Validation 覆盖率在冻结任务图之后计算。这些数字衡量定向混淆覆盖。新增正式模型尚无 Validation 分数。任务图的可变邻居数也改变了每类有效竞争者数量。

| 数据集 | 任务图 SHA256 | 当前 Notebook SHA256 |
|---|---|---|
| [BANKING77](../notebooks/14_Proposed_v2_banking77.ipynb) | `f859df4819cfbdf6bd787070491692b8225eaa10be09f074ddf3267baec3e635` | `9e8dc196cd6d37b595a205afbe86cf1a39c2fa822f079e2ef2128fcb62a7a2fe` |
| [CLINC150](../notebooks/15_Proposed_v2_clinc150.ipynb) | `03638987901b285c3d01fbedbbee4e6dbc6a00e95f168381917d22c5db4a5490` | `5208898889b1a2e934e93747a03cfa060b5d2723de87b2d0c33739a2d8d9e542` |

两本合入后的 Core 源码 SHA256 均为 `cf48c76d6efe1320e7237847923abe54e92c16bcd81b8eacf98c94d2e991805d`。Prototype warm-up 为 BANKING77 563、CLINC150 938 个优化步，分别对应各自完整 Pool 的一轮训练。

## 历史覆盖率的独立复算

14/15 的分析优先使用本内保存且通过逐样本核验的三个 Standard LoRA 历史对照 Seed。若账本缺历史 Seed，可从原对照 Notebook 读取全套三个 Seed。以 NLP_CW1 分别执行原路径、只用本内账本的路径和缺项回退路径，保存账本完整时隐藏原对照文件路径，覆盖率表完全一致。两处均缺记录时，程序列出缺少的 Seed。

| 数据集 | TF-IDF 覆盖的方向数 | 三 Seed 均出现的混淆方向数 | 定向覆盖率 |
|---|---:|---:|---:|
| BANKING77 | 41 | 60 | 68.33% |
| CLINC150 | 28 | 64 | 43.75% |

这次覆盖率复算属于 Core 合入前的历史 Validation 只读分析。训练输入、OOF 归档和已有真实输出保持原样，22 个受保护历史文件的哈希一致。

- 本内覆盖率路径更新后的 SHA256 为 `f074f5d422ac57ca349492f440fb357853219cb226062742e94291ce68dc37d5`。[14 BANKING77](../notebooks/14_Proposed_v2_banking77.ipynb)
- 同次更新后的 SHA256 为 `16f747d95efce5414bc8291795724dc0660e0efdb35ce54faad2e0c58800ecf0`。[15 CLINC150](../notebooks/15_Proposed_v2_clinc150.ipynb)

## Core 合入前的 CLINC150 OOF 核验

15 新保存的 OOF 由学生运行。使用 NLP_CW1 的独立 IPython 从磁盘恢复，逐折核对冻结 Pool 的 Source ID、标签和文本哈希，复算逐折及合并指标。本次核验没有重训任何 OOF 折。

| 数据集 | OOF 折 | Pool 预测 | 正确 | 合并 Accuracy % | 合并 Macro-F1 % | 已保存历史 Validation 键 | 新增正式键 |
|---|---:|---:|---:|---:|---:|---:|---:|
| BANKING77 | 3/3 | 8,996 | 7,849 | 87.25 | 87.26 | 9 | 0/9 |
| CLINC150 | 3/3 | 14,995 | 14,273 | 95.19 | 95.17 | 9 | 0/9 |
| 合计 | 6/6 | 23,991 | 22,122 | — | — | 18 | 0/18 |

15 将用户训练单元的 95 个原始输出纳入 Notebook 内已校验的 OOF 归档，原可见输出保留。将临时验证副本的所有可见 OOF MIME 移除后，已有恢复代码仍读取三折。回放实测重现原单元的四次 OOF MIME 发布，其中一次为同一 Fold 的重复发布。归档内容 SHA256 为 `6465120e48f189aafa96b370ffe3f28c0d005ef9f69c939a4bf3a94ad2180c54`。15 顶部恢复为默认 `preflight`，其余训练设置沿用现有值。

15 的末尾新增保存从真实记录重算的 150×150 OOF 混淆矩阵、历史对照统计和资源输出。矩阵计数合计 14,995。学生验收单元保存四项 BLOCKED 的实际运行结果。15 旧恢复单元中保存的 2/3 是上一轮完成最后一折前的运行快照。干净 Kernel 磁盘恢复为 3/3。下列 SHA256 对应当时的归档与统计存档版本。

- `61012f1142ba96d0f2dad5782f4e62acfcb71290b3761bd6410d5c59453a2307`。[14 BANKING77](../notebooks/14_Proposed_v2_banking77.ipynb)
- `751239ecffa48d93920c94ba383018faffea9bc459d6a0f347db433db789251a`。[15 CLINC150](../notebooks/15_Proposed_v2_clinc150.ipynb)

- **PASS**。两套共 23,991 条唯一 Pool Source ID 每条获一次 OOF 预测。每折拟合和留出文本哈希互斥。历史 18 个键、36,000 条 Validation 预测均可恢复，冲突键 0。22 个原历史 Notebook 或分析脚本的哈希一致。
- **PASS**。独立运行交接指南中的四个 NumPy/PyTorch 片段，覆盖计数、平局排序、安全索引、空行、padding、旧中心快照、单次向量混合及独立特征梯度。
- **BLOCKED**。两本学生回调仍未登记，真实 Task Graph、Masked Margin、Prototype 和联合目标无实现可验。固定比较、2×2、新模型 Validation 均缺新实验记录。Final Test 未运行。

在两本 `student-core` 登记学生实现与配置，分别选择 `student-acceptance`，四行均通过后由学生用 `goal` 推进 Seed 42 及剩余种子。每项结束后等 Saved ledger 并保存，从新 Kernel 重启进入下一项。[Student Core Implementation Guide](RNML_v2_Student_Core_Implementation_Guide.md)

## 历史对照初次落盘与复验 · 2026-12-07

在 NLP_CW1 中实际执行 `controls`，从 12.c 和 13.c 各读取三种方法、三个 Seed 的历史记录。通过配置、Source ID、标签、文本哈希、固定评价图及逐样本指标复核后，使用现有 Saved ledger 在 14/15 发布完整 JSON MIME。以 `require_saved_results()` 从磁盘逐条复验，18 个唯一键合计 36,000 条真实 Validation 预测，冲突键 0。

- 14 含 9 个历史对照键、9,000 条 Validation 预测。14 的 OOF 归档及 9 次 OOF MIME 发布完整保留。来源 [12.c](../notebooks/12.c_Proposed_banking77_Supplement.ipynb) 的 SHA256 为 `49874799ec5eac4f724f46e8978b5d16e650b262ce84fd377fba6c67958b5923`。
- 15 含 9 个历史对照键、27,000 条 Validation 预测。来源 [13.c](../notebooks/13.c_Proposed_clinc150_Supplement.ipynb) 的 SHA256 为 `d0a4a7bf10eeb3c6f91b2a59e11a3379cd93a9c64e2f6f928304e783432047cd`。
- 导入记录保留 `historical_reference`、来源文件及其 SHA256。对照记录的 Task Graph 哈希为空，反映原训练协议。待真实 Task Graph 冻结后，可用现有历史预测计算探索性覆盖率。
- 保留原 36 次正式实验。22 个受保护历史 Notebook 或分析脚本的 SHA256 前后一致。本轮所有拟合入口均被拦截，Final Test 保持关闭。

两本从已保存记录实际执行 `analysis`，末尾保存逐 Seed 指标、均值和标准差、两类错误与运行时统计。固定配对检验族每套可执行 0/18，2×2 与 Prototype 诊断保持 NOT RUN。

- 历史对照初次落盘后的 [14 BANKING77](../notebooks/14_Proposed_v2_banking77.ipynb) SHA256 为 `61012f1142ba96d0f2dad5782f4e62acfcb71290b3761bd6410d5c59453a2307`。
- 历史对照初次落盘后的 [15 CLINC150](../notebooks/15_Proposed_v2_clinc150.ipynb) SHA256 为 `065138eabb62bcdb2bf32a03f6ced6fe6ea7b087a8dc3d48b5135f20894cd1c6`。

以下资源范围来自已导入记录的历史运行日志。时间为单次运行的最小至最大值，显存为各历史运行的最高峰值分配。OOF 资源见下文。

| 数据集 | 历史运行数 | 训练秒/次 | Validation 推理秒/次 | 训练峰值分配 MiB |
|---|---:|---:|---:|---:|
| BANKING77 | 9 | 206.79–214.49 | 3.46–3.50 | 1,761.19 |
| CLINC150 | 9 | 349.21–962.48 | 10.42–33.86 | 1,762.05 |

## 跨 Run All 的 OOF 保存与续跑 · 2026-12-07

14 在可见代码输出之外保留一份 Notebook 内部的原始 OOF 归档，包含 153 条流与展示输出。原始可见输出保留。归档 SHA256 为 a28c6a1e6388d0216f98d54a7dc3d70c79bfdbe29f8bd4898f6180fa04cdaf5f。NLP_CW1 干净 IPython 实测由清空了可见输出的临时副本恢复 3 折、8,996 条真实预测，回放并核对归档的 6 次 MIME 发布。代码拒绝校验和不一致的归档。

两本的训练入口在取得共享 GPU 锁后重新校验磁盘。合成测试覆盖获得锁时账本变化并在模型准备前退出的路径。22 个受保护历史文件的 SHA256 一致。学生 Core、15 的 OOF 与正式实验数量以本报告下表为准。

- OOF 归档更新时，14 的 Notebook SHA256 为 0811a229f91d39257244e38137b133fb5afa7455232c814f0bee09ba130c53f0。[Notebook](../notebooks/14_Proposed_v2_banking77.ipynb)
- 同一次更新时，15 的 Notebook SHA256 为 37b7da550e9e46785c7a6598e2bc346574037de2898c5164b8a63db08d436667。[Notebook](../notebooks/15_Proposed_v2_clinc150.ipynb)

## 正式实验开始前的验收快照 · 2026-12-07

**整体 PARTIAL**。正式训练依赖学生启动的 GPU 阶段。两套 OOF、Core 与现有账本均通过验收。

| 数据集 | OOF 折 | 已验证的 Pool 预测 | 新增正式键 | 可复用的历史对照预测 | 本 Notebook 已保存的 Validation |
|---|---:|---:|---:|---:|---:|
| BANKING77 | 3/3 | 8,996 | 0/9 | 9,000 | 9,000/18,000 |
| CLINC150 | 3/3 | 14,995 | 0/9 | 27,000 | 27,000/54,000 |
| 合计 | 6/6 | 23,991/23,991 | 0/18 | 36,000 | 36,000/72,000 |

BANKING77 三折共答对 7,849 条，OOF Accuracy 87.25%，Macro-F1 87.26%。三个唯一 Fold 的九次 MIME 发布内容保留。三折训练合计 603.12 秒，推理 48.08 秒，单折最高峰值分配显存 1,761.2 MiB。下文保留各折明细和历史对照逐 Seed 实测数据。

### Definition of Done

| 项目 | 状态 | 实际验收 |
|---|---|---|
| A 文件格式、语法、公共逻辑、复现入口 | PASS（开发验收） | 两本通过 nbformat 和逐单元编译。Core、验收、恢复共享代码一致。目录从工作目录或 RNML_PROJECT 解析。NLP_CW1 独立会话执行预检。 |
| A 完整研究 Core | PASS | 两本均已登记同一来源的建图器和目标工厂，正式配置通过验证。 |
| B Pool、Validation、标签映射与折隔离 | PASS | BANKING77 Pool/Validation 为 8,996/1,000，CLINC150 为 14,995/3,000。分折及文本哈希隔离通过。任务图仅消费经核验的 Pool OOF。CPU 验收确认推理时状态保持，正式训练边界待实际运行复验。 |
| B Final Test | NOT RUN | 通过默认配置与预检确认 FINAL_TEST=False。 |
| C 真实 Task Graph、Masked Margin 数值/梯度、Prototype 选择/EMA、联合 Objective | PASS | 两本各四项 student-acceptance 与四项独立边界测试通过，包含 Tiny RoBERTa CPU forward/backward。 |
| D BANKING77 OOF | PASS | 已恢复 3/3 折。运行入口跳过三折。 |
| D CLINC150 OOF | PASS | 已恢复 3/3 折、14,995 条。真实输出、逐样本记录和归档均保留。 |
| D 两套 Task Graph 配置及 SHA256 | PASS | 核对全部类的 OOF 排序、有效边和 SHA256，两本均保存结果。 |
| E 历史对照与原实验保护 | PASS | 当前 Notebook 已保存并逐记录复验 18 个历史键，BANKING77 9,000 条、CLINC150 27,000 条。22 个受保护历史文件 SHA256 保持一致。 |
| E 新增正式实验和完整矩阵 | NOT RUN | 两套各 0/9。磁盘有 18 个历史键，缺 18 个新增键，冲突记录 0。 |
| F 主结果、2×2、图与 Prototype、配对统计 | PARTIAL | 历史对照、OOF 混淆矩阵及真实任务图汇总已保存。新指标、实际训练原型统计、配对与交互分析等待正式记录。 |
| G 结果恢复和续跑 | PASS（已测路径） | 从磁盘验证两本真实 OOF 与历史对照。用合成调度验证一次只选一个缺失折或正式键、跳过 Smoke 键、磁盘与内存不一致时拦截、对照独立训练入口。默认 preflight 安全。 |
| G 干净 Kernel 全流程及提交版 | NOT RUN | 已验收干净会话恢复与格式。正式从零训练和新结果复算待运行。14/15 作为 v2 开发实验 Notebook 保留。提交候选由学生按照 Issue Sheet 的单方法单数据集、独立复现及保留执行结果要求选择。 |

### 六方法与核心 2×2 状态

| 方法 | BANKING77 Seed 42/123/456 | CLINC150 Seed 42/123/456 |
|---|---|---|
| Standard LoRA | 历史参考 3/3 | 历史参考 3/3 |
| RNML v1 | 历史参考 3/3 | 历史参考 3/3 |
| RNML-Random | 历史参考 3/3 | 历史参考 3/3 |
| Task Margin Only | NOT RUN 三 Seed | NOT RUN 三 Seed |
| TF-IDF + Prototype | NOT RUN 三 Seed | NOT RUN 三 Seed |
| RNML v2 | NOT RUN 三 Seed | NOT RUN 三 Seed |

| 2×2 条件 | Prototype 关闭 | Prototype 启用 |
|---|---|---|
| TF-IDF 图 | RNML v1，历史 3 Seed | TF-IDF + Prototype，NOT RUN |
| Task 图 | Task Margin Only，NOT RUN | RNML v2，NOT RUN |

两个数据集的交互与配对检验均为 NOT RUN。缺失单元没有填入模拟指标。

### 运行与保存

1. 两本已保存真实 Core 的四项验收。使用主项目中的 14 或 15，选择 NLP_CW1 Kernel 与 `RUN_MODE="goal"`。
2. 每本已保存三个 OOF 折，运行会恢复它们。首批为 Seed 42 smoke，随后按保存记录补齐 Full，最终核验磁盘矩阵。
3. 同时只启动一个 Notebook。每次拟合结束后确认 Saved ledger 并保存，再以相同模式重启执行下一项。
4. 若要独立生成全部对照，在从零复现的 Notebook 中设 REUSE_HISTORICAL_CONTROLS=False，并使用 controls；已有兼容键仍会跳过。训练只保留 Notebook 输出中的逐样本记录。

### Goal 入口更新时的文件 SHA256

- BANKING77 [14_Proposed_v2_banking77.ipynb](../notebooks/14_Proposed_v2_banking77.ipynb) 的 SHA256 为 abe143c7d20102f86406f209f8c99dfd019e52d63c609f261b3b1e026ef2fa23。
- CLINC150 [15_Proposed_v2_clinc150.ipynb](../notebooks/15_Proposed_v2_clinc150.ipynb) 的 SHA256 为 0df43004b472789e3225341ec7eb660f143a2dfe04107b638ee76e81ff9ed7ad。

本轮执行环境为 NLP_CW1，运行命令使用 conda run --no-capture-output -n NLP_CW1 python。新训练、完整新模型 Validation 和 Final Test 保持 NOT RUN。

## CLINC150 OOF 完成前的 Core Acceptance 快照 · 2026-12-07

整体状态 **PARTIAL**。本次只修改 14/15 的核心验收入口和正式计划。下文 OOF 与历史 Validation 表沿用已核验结果。

| 核心验收 | 状态 | 本轮证据 |
|---|---|---|
| 14 OOF 保留与恢复 | PASS | 3 个唯一 Fold、9 次 MIME 发布的完整内容哈希前后一致。实际恢复 8,996 个 Source ID 和 8,992 个文本哈希，OOF 入口跳过全部三折。 |
| 15 OOF 入口 | PASS | 4,999、4,998、4,998 个留出样本，合计 14,995。验证已保存第 0 折时只剩第 1、2 折。真实 OOF 为 0/3，由学生启动。 |
| 逐组件验收入口 | PASS | 两套实际进入 student-acceptance 模式。BANKING77 的 Graph 验收可在目标工厂未注册时独立执行，合成调度结果未保存为真实实验。 |
| 学生 Task Graph、Masked Margin、Prototype 及联合目标 | BLOCKED | 真实建图器和目标工厂仍未登记。原 RNML 损失/梯度、合成 mask、状态缓冲区和旧值快照通过。真实学生机制专属测试等待实现。 |
| Smoke / Full 计划及恢复 | PASS | Smoke 仅三个 Seed 42 新键，Full 仅九个新键；匹配历史对照按 Seed 单独选择。缺回调时正式入口拦截。 |
| 默认安全模式、历史保护 | PASS | 在 NLP_CW1 干净会话逐单元运行，22 个受保护历史文件 SHA256 保持一致。 |
| 正式训练、完整新模型 Validation、Final Test | NOT RUN | 18 次新增正式训练尚无保存结果，FINAL_TEST=False。 |

在 student-core 注册 student_graph_builder、student_objective_factory 并填写 STUDENT_CONFIG。示例位于 graph-and-mask-api 与 prototype-api。先用 14 的 student-acceptance 独立检查真实图，15 的 oof 由学生执行并保存。随后以 smoke 和 full 推进新增实验。

## 历史对照落盘前的运行快照

| Notebook | 数据集 | 默认预检 | 真实 OOF 折 | OOF 样本 | 已核验历史对照 | 本 Notebook 已保存 Validation 键 | 学生回调验收 |
|---|---|---|---|---|---|---|---|
| 14 | BANKING77 | PASS | 3/3 | 8,996 | 9 | 0 | BLOCKED |
| 15 | CLINC150 | PASS | 0/3 | 0 | 9 | 0 | BLOCKED |

预检实际逐单元运行，随后执行 controls 和 analysis 的只读路径。历史对照按 Source ID、标签、文本 SHA256、划分、训练配置和固定评价图逐项校验，并从预测重算 Accuracy 和 Macro-F1。原 36 次正式历史结果仍保存在 12/13，本轮复核六方法矩阵所用的 18 个历史对照实验键，合计 36,000 条 Validation 预测。

## Pool-only Standard LoRA OOF

### 14 · BANKING77

| Fold | 训练数 | 留出数 | 正确 | Accuracy % | Macro-F1 % | 步数 | 训练秒 | 推理秒 | 峰值分配显存 MiB |
|---|---|---|---|---|---|---|---|---|---|
| 0 | 5,997 | 2,999 | 2,605 | 86.86 | 87.03 | 1,125 | 192.90 | 15.50 | 1759.2 |
| 1 | 5,999 | 2,997 | 2,606 | 86.95 | 86.94 | 1,125 | 195.18 | 16.95 | 1761.2 |
| 2 | 5,996 | 3,000 | 2,638 | 87.93 | 87.57 | 1,125 | 215.04 | 15.64 | 1761.2 |

合并三折共 **8,996 条唯一 Source ID** 和 8,992 个归一化文本哈希。正确 7,849 条，Accuracy **87.25%**，Macro-F1 **87.26%**。重算的混淆矩阵为 77×77，单元合计 8,996。训练与推理时间合计分别为 603.12 和 48.08 秒。

同一文本哈希未跨同一折的拟合侧与留出侧。合并 Macro-F1 由合并后的逐样本预测直接计算。OOF 使用折内训练模型，评价样本来自 Pool。

### 15 · CLINC150

| Fold | 训练数 | 留出数 | 正确 | Accuracy % | Macro-F1 % | 步数 | 训练秒 | 推理秒 | 峰值分配显存 MiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 9,996 | 4,999 | 4,743 | 94.88 | 94.87 | 1,875 | 317.68 | 25.76 | 1,760.04 |
| 1 | 9,997 | 4,998 | 4,763 | 95.30 | 95.29 | 1,875 | 312.64 | 25.67 | 1,762.04 |
| 2 | 9,997 | 4,998 | 4,767 | 95.38 | 95.37 | 1,875 | 313.37 | 25.71 | 1,762.04 |

三折合计 14,995 个唯一 Source ID、14,995 个文本哈希。训练与推理总计分别为 943.69 和 77.14 秒。合并指标用全部逐样本 OOF 预测直接计算。原 36 次实验的 Validation 数据与本 OOF 的分区及训练预算各自保留。

## 已核验的历史 Validation 对照

以下数据来自 12.c/13.c 已保存的 Validation 预测。种子配对属于历史参考，OOF 和 Validation 的样本与训练预算不同。

### BANKING77

| 方法 | Seed | n | Accuracy % | Macro-F1 % | 总错误数 | TF-IDF Top-5 错误数 |
|---|---|---|---|---|---|---|
| Standard LoRA | 42 | 1,000 | 88.80 | 88.49 | 112 | 76 |
| Standard LoRA | 123 | 1,000 | 88.80 | 88.25 | 112 | 75 |
| Standard LoRA | 456 | 1,000 | 88.70 | 88.45 | 113 | 76 |
| RNML v1 | 42 | 1,000 | 88.60 | 88.28 | 114 | 77 |
| RNML v1 | 123 | 1,000 | 88.70 | 88.22 | 113 | 78 |
| RNML v1 | 456 | 1,000 | 88.40 | 88.06 | 116 | 77 |
| RNML-Random | 42 | 1,000 | 88.20 | 87.81 | 118 | 80 |
| RNML-Random | 123 | 1,000 | 88.50 | 87.98 | 115 | 78 |
| RNML-Random | 456 | 1,000 | 88.90 | 88.57 | 111 | 75 |

| 方法 | Seed 数 | Accuracy %，均值 ± 样本 SD | Macro-F1 %，均值 ± 样本 SD |
|---|---|---|---|
| Standard LoRA | 3 | 88.77 ± 0.06 | 88.40 ± 0.13 |
| RNML v1 | 3 | 88.57 ± 0.15 | 88.19 ± 0.11 |
| RNML-Random | 3 | 88.53 ± 0.35 | 88.12 ± 0.40 |

同 Seed 与历史 Standard LoRA 对齐后的错误变化。各 Seed 的同一文本可能重复出现。

| 方法 | Seed | 纠正 | 回退 | 净变化 |
|---|---|---|---|---|
| RNML v1 | 42 | 3 | 5 | -2 |
| RNML v1 | 123 | 4 | 5 | -1 |
| RNML v1 | 456 | 4 | 7 | -3 |
| RNML-Random | 42 | 1 | 7 | -6 |
| RNML-Random | 123 | 2 | 5 | -3 |
| RNML-Random | 456 | 4 | 2 | 2 |

### CLINC150

| 方法 | Seed | n | Accuracy % | Macro-F1 % | 总错误数 | TF-IDF Top-5 错误数 |
|---|---|---|---|---|---|---|
| Standard LoRA | 42 | 3,000 | 95.73 | 95.70 | 128 | 58 |
| Standard LoRA | 123 | 3,000 | 95.83 | 95.79 | 125 | 54 |
| Standard LoRA | 456 | 3,000 | 95.57 | 95.54 | 133 | 63 |
| RNML v1 | 42 | 3,000 | 95.77 | 95.74 | 127 | 57 |
| RNML v1 | 123 | 3,000 | 95.67 | 95.62 | 130 | 59 |
| RNML v1 | 456 | 3,000 | 95.70 | 95.67 | 129 | 61 |
| RNML-Random | 42 | 3,000 | 95.77 | 95.73 | 127 | 57 |
| RNML-Random | 123 | 3,000 | 95.73 | 95.70 | 128 | 59 |
| RNML-Random | 456 | 3,000 | 95.63 | 95.60 | 131 | 61 |

| 方法 | Seed 数 | Accuracy %，均值 ± 样本 SD | Macro-F1 %，均值 ± 样本 SD |
|---|---|---|---|
| Standard LoRA | 3 | 95.71 ± 0.13 | 95.68 ± 0.13 |
| RNML v1 | 3 | 95.71 ± 0.05 | 95.68 ± 0.06 |
| RNML-Random | 3 | 95.71 ± 0.07 | 95.68 ± 0.07 |

同 Seed 与历史 Standard LoRA 对齐后的错误变化。各 Seed 的同一文本可能重复出现。

| 方法 | Seed | 纠正 | 回退 | 净变化 |
|---|---|---|---|---|
| RNML v1 | 42 | 5 | 4 | 1 |
| RNML v1 | 123 | 2 | 7 | -5 |
| RNML v1 | 456 | 9 | 5 | 4 |
| RNML-Random | 42 | 3 | 2 | 1 |
| RNML-Random | 123 | 3 | 6 | -3 |
| RNML-Random | 456 | 4 | 2 | 2 |

## 验收与阻塞

| 项 | 状态 | 证据 |
|---|---|---|
| 默认预检及格式 | PASS | 两本 Python 语法、冻结协议和可执行接口测试按实际顺序通过 |
| 历史对照与 OOF 恢复 | PASS | 逐行与冻结划分核对。每本已恢复 3 折和 9 个历史 Validation 键。 |
| 新 Task Graph / Prototype / 联合目标 | PASS（Core 验收） | 两本各四项实际验收通过，完整 GPU 阶段待学生执行 |
| 新变体完整 Validation 和机制分析 | NOT RUN | Task Margin Only、TF-IDF + Prototype、RNML v2 合计 18 个计划键暂无结果。固定的配对检验族、Task Graph 跨图覆盖和 2×2 交互均无真实输入 |
| Final Test | NOT RUN | 冻结开关保持 False，只沿用既有协议的完整性及去重检查 |

早期只读验收前后，24 个 Notebook 或历史分析脚本的 SHA256 一致。历史对照落盘更新仅改动 14/15 及记录文档。

## 上一轮只读复核路径

运行环境为 NLP_CW1，Python 3.10.22，采用两份 Notebook 原有的 preflight、controls、analysis 入口。实际用 conda run --no-capture-output -n NLP_CW1 python 在独立 IPython 环境执行其代码与统计入口。正式训练开关保持关闭。

- BANKING77 保存的 Notebook SHA256 为 d596592dd80ec818b83efe41c1c86b69ecb57441a25b95a972622494f2b27a9b。固定 TF-IDF 评价图 SHA256 为 b90966314bfbba9029055dfd00d1019011084497177ba39982252ba88aee688c。本轮执行 19 个代码单元。 [Notebook](../notebooks/14_Proposed_v2_banking77.ipynb)
- CLINC150 保存的 Notebook SHA256 为 cae2792a4c9a0e36a909026dfa8acd1489d1af0f719226c98ea4a1c29e6c0b49。固定 TF-IDF 评价图 SHA256 为 2a196e56d72c9c11a64ef8050de5eb64d68a7e9b1eec201e220077f60da8d57d。本轮执行 19 个代码单元。 [Notebook](../notebooks/15_Proposed_v2_clinc150.ipynb)

后续获得学生实现后，先运行 student-acceptance。用 smoke 验证 Seed 42 后，full 恢复并补齐三个 Seed，再更新报告的正式结果。



