# RNML v2 Student Core Implementation Guide

本指南对应 14 BANKING77 和 15 CLINC150 的现有接口。根据 Issue Sheet 第 1 页 Amber，编程支持以 API、语法、调试和验收为限。以下代码块是相互独立的 API 练习。学生在两本的 Core 单元中实现和登记研究机制。正式 GPU 由学生在 Notebook 中启动。 [Issue Sheet](../../requirement/COMP4153-Coursework1%20Issue%20Sheet.pdf)

## 1. 一次填写与同步

在 [14 BANKING77](../notebooks/14_Proposed_v2_banking77.ipynb) 搜索 **Student implementation required**，编辑紧随其后的代码单元，单元 ID 为 **student-core**。[15 CLINC150](../notebooks/15_Proposed_v2_clinc150.ipynb) 有同名 ID。两个 Notebook 均使用各自的冻结数据和相同 Core 源码。

1. 在 14 的 student-core 内写下建图器、目标工厂和目标函数。可在同一单元定义学生自己的诊断对象和内部函数。
2. 按下表改现有 STUDENT_CONFIG 的三个条目。在单元底部把两个登记变量赋值为学生函数对象。StudentObjective 在下一个代码单元定义，因此工厂函数在被调用时才创建 StudentObjective。
3. 将 14 的 student-core **源码**复制到 15 现有 student-core 单元。保留每本的环境、标签映射和 Saved ledger。用可从当前 Notebook 的冻结常量计算的 warm-up 步数，或只分别填两本的步数值。保存两个文件后从新 Kernel 运行。
4. 在两本各运行一次 student-acceptance。登记函数和配置改为正式版本后保存源码。所选规则、实际常数和配置记录应一致。

登记位于 student-core 最后两行。完整签名见下面两节。

    STUDENT_GRAPH_BUILDER = student_graph_builder
    STUDENT_OBJECTIVE_FACTORY = student_objective_factory

| 要填写或确认的键 | 哪些方法 | 一次决定的内容 |
|---|---|---|
| revision | 三个新方法 | 非空字符串，记录学生 Core 版本。真实算法改变时更新版本，已有运行会做兼容性检查。 |
| graph_scoring_rule | 两个任务图方法 | 确认计数与分母、最低支持数、排序、平局处理和可变邻居数。字符串须与建图返回的 configuration["scoring_rule"] 完全相同。 |
| neighbor_mask_policy | 两个任务图方法 | 确认最多 5 个有效竞争者、空行规则及 -1 padding。 |
| prototype_pooling | 两个 Prototype 方法 | 确认首 token 或 attention-mask-aware mean。若选择 mean，注明特殊 token 是否包含。当前回调只收到 attention_mask，可利用 RoBERTa 的固定首尾 token 位置实现所选择的规则。 |
| prototype_initialization | 两个 Prototype 方法 | 确认首个符合条件的类内表征怎样建立中心，以及该批是否只初始化。 |
| prototype_weight、prototype_momentum、confidence_threshold | 两个 Prototype 方法 | 学生参考起点为 0.01、0.95、0.80。确认后填数字并用于实际计算。 |
| prototype_warmup_steps | 两个 Prototype 方法 | 非负整数。参考 1 epoch 对应 BANKING77 563、CLINC150 938 个 optimizer steps。确认 warm-up 禁用 pull 时是否仍收集或初始化中心。 |
| distance_tolerance | 两个 Prototype 方法 | 学生确认 None 或 [0, 2) 内的余弦距离阈值。现有数学验收要求有可激活区间，所以阈值达到 2 会在验收时失败。 |
| prototype_reduction | 两个 Prototype 方法 | 确认损失分母，例如全部 batch 样本、已具备中心的 eligible 样本或 active 样本。记清空分母行为。 |
| prototype_update_timing | 两个 Prototype 方法 | 确认更新时点及先后。当前回调在训练 forward 内收到更新前的 global_step。若决定 optimizer.step 完成后才更新，现有回调时点无法提供此语义，先让 Sol 接入合适的 Trainer hook。 |

保留 margin_vector、margin_weight、graph_source、prototype_enabled 的原值。TF-IDF 条目的固定 graph_scoring_rule 和 neighbor_mask_policy 保持原值。task_margin_only 的 Prototype 专用配置保持 None。两套任务图方法使用同一图规则。两个 Prototype 方法在消融中使用相同的机制设置。

## 2. Task-driven Confusion Graph

    def student_graph_builder(
        *, oof_records, label_map, expected_classes, max_neighbors, graph_seed
    ) -> dict:

oof_records 是只读映射组成的 tuple，按冻结 Pool 行序排列，每条唯一 Source ID 一条。可用键是 source_id、text_sha256、true_class_id、predicted_class_id、fold。label_map 是只读 int → intent 映射。expected_classes 为 77 或 150，max_neighbors 为 5，graph_seed 为 42。回调输入只包含经核验的 Pool OOF。保持此入口的数据边界。

设 C[a,b] 为真实类 a、OOF 预测为 b 的计数。n[a] 为 a 的全部 OOF 条数，含正确预测。定向错误率 q[a,b] = C[a,b] / n[a]，若 n[a] 为零按已确认的空行规则处理。考虑 b ≠ a 的错误方向。学生实现支持数筛选、排序和平局规则，决定有效邻居不足时保留多少以及如何记录支持规则。

返回 dict 需要三个键。

| 返回键 | 内容 |
|---|---|
| neighbor_indices | NumPy 整数矩阵，BANKING77 [77,5]，CLINC150 [150,5]。同一行有效 ID 唯一、在范围内、排除自身。无效处为 -1。 |
| neighbor_mask | NumPy bool 矩阵，形状相同。有效位置从第一列连续排列。允许全 False。 |
| configuration | JSON 可序列化 dict，至少有非空 revision 和 scoring_rule，并记录实际筛选与平局规则。时间等非确定量不进入该字典。 |

### API 练习 1，计数与排序

将本块粘贴到空的 Python 单元即可运行。第一个数组用于观察打平和重塑，第二个数组独立演示次排序键。

~~~python
import numpy as np

truth = np.array([0, 0, 1, 2])
prediction = np.array([0, 1, 1, 0])
counts = np.bincount(truth * 3 + prediction, minlength=9).reshape(3, 3)
assert counts.tolist() == [[1, 1, 0], [0, 1, 0], [1, 0, 0]]
print(counts.tolist())

ids = np.array([5, 2, 7])
scores = np.array([0.4, 0.4, 0.8])
assert ids[np.lexsort((ids, -scores))].tolist() == [7, 2, 5]
print(ids[np.lexsort((ids, -scores))].tolist())
~~~

预期两行分别为 [[1, 1, 0], [0, 1, 0], [1, 0, 0]] 和 [7, 2, 5]。按类归一化可查看 NumPy divide 的 where 与 out 参数。Notebook 内对应的参考单元 ID 为 graph-and-mask-api。

## 3. Masked Ranked Margin 和目标工厂

    def student_objective_factory(
        *, variant, train_seed, classes, hidden_size, device
    ) -> StudentObjective:

    def loss_callable(
        *, outputs, labels, class_neighbors, neighbor_mask,
        attention_mask, prototype_state, diagnostics, global_step
    ) -> torch.Tensor:

StudentObjective 的字段是 loss、prototype_state、diagnostics。loss 是上述关键字调用的函数或闭包。工厂会以真实的变体和 Seed 创建新实例。Tiny RoBERTa 验收会传 hidden_size=32 和 CPU。正式 RoBERTa-base 使用 hidden_size=768。状态分配以入参为准。

| 回调实参 | 形状和类型 |
|---|---|
| outputs.logits | 浮点 [B,C]，C 为类数。 |
| outputs.hidden_states | 仅 Prototype 变体使用。取最后一层，浮点 [B,L,H]。L 为 token 数，正式 max_length=128，H 为 hidden_size。 |
| labels | torch.long [B]。 |
| class_neighbors、neighbor_mask | torch.long [C,5] 和 torch.bool [C,5]，同运行设备。按真实类别取行。 |
| attention_mask | [B,L]，1 对应非 padding。现有 Trainer 从 batch 传入该字段。 |
| prototype_state | 关闭时为 None，开启时是本次工厂新建的无参数 torch.nn.Module。 |
| diagnostics | 传入本次运行的统计对象。若提供对象，必须有 summary()。 |
| global_step | Trainer 的已完成 optimizer steps，初始为 0。 |

对于样本 i，真实标签 y_i，真实类 logit 为 z_i[y_i]。令 M_i 为全部有效 rank，g_{i,r} = z_i[neighbor(y_i,r)] + m_r。对非空 M_i，hinge_i = max(0, max_{r∈M_i} g_{i,r} − z_i[y_i])。空行 hinge_i = 0。L_rank = sum(hinge_i) / B，保留空行作为零贡献的 batch 元素。m = [1.0, 0.85, 0.70, 0.55, 0.40]，λ_m = 0.1。

学生独立实现按 labels 取图、padding 防护、先加 rank margin 再取最大值、空行梯度及联合项。API 为 Tensor.gather、Tensor.masked_fill、Tensor.any、torch.where、torch.relu。将 mask 外的 -1 在 gather 之前替换成合法 index，再用原 mask 排除该位置。有效竞争者的 rank 使用对齐后的原列顺序。维持 logits 的 dtype 和 device。

### API 练习 2，安全索引与空行

~~~python
import torch

scores = torch.tensor([[8.0, 7.0, 2.0], [3.0, 1.0, 5.0]])
indices = torch.tensor([[2, -1], [-1, -1]])
valid = indices.ne(-1)
safe_indices = indices.masked_fill(~valid, 0)
selected = scores.gather(1, safe_indices).masked_fill(~valid, -torch.inf)
finite_row_max = torch.where(valid.any(1), selected.max(1).values, 0.0)
torch.testing.assert_close(finite_row_max, torch.tensor([2.0, 0.0]))
print(finite_row_max.tolist())
~~~

预期 [2.0, 0.0]。现有验收夹具中真实类 logit 为 3.0，合法 rank 1 的竞争 logit 为 2.5，单邻居时加权辅助项为 0.05，空行加权辅助项为 0。

## 4. Selective Prototype Attraction 和 Joint Loss

| 变体 | 图 | 启用 Prototype | 需要 hidden_states |
|---|---|---|---|
| task_margin_only | 冻结 Pool 任务图 | 否 | 否 |
| tfidf_prototype | 冻结 Pool TF-IDF Top-5，mask 全真 | 是 | 是 |
| rnml_v2 | 冻结 Pool 任务图 | 是 | 是 |

设 h_i = pool(H_i, attention_mask_i)，p_i = softmax(z_i)。学生参考筛选条件是 argmax(p_i) = y_i 且 p_i[y_i] ≥ τ。pull 还需要旧类中心 μ_old[y_i] 已初始化及 warm-up 条件满足。可用距离 d_i = 1 − cosine(h_i, μ_old[y_i])。若选择容忍区间 δ，可用损失 max(0, d_i − δ)。学生确认计入损失的样本和分母。无可用样本时 Prototype 项为零，且该项无额外的梯度。表示 h_i 保留梯度，中心读出使用旧值快照。

对于有入选样本的类 c，参考更新 μ_new[c] = normalize(β μ_old[c] + (1 − β) mean(h_i.detach() for accepted i of c))。未初始化、没有合格样本及 warm-up 的状态行为由学生填写。可用 nn.Module.register_buffer 保存 [C,H]、[C] 的中心及状态标记。对同一个 buffer 的 detach() 仍共享存储，若 forward 内更新中心并让 backward 用旧中心，读取时需要 detach().clone()，更新放在 torch.no_grad() 内。预测走原模型 logits argmax 路径，StudentObjectiveTrainer 只从训练且允许梯度的路径调用 loss。

最终返回同设备、有限、连在计算图上的浮点零维张量。L_total = CE(z,y) + 0.1 × L_rank + λ_p × L_proto。task_margin_only 省略 Prototype 项。TF-IDF 全有效邻居时排名项应与原 RNML 一致。用独立的图类和表示类测试两个分支，避免 CE 的梯度掩盖 Prototype 的零梯度。

每次工厂调用新建 diagnostics。summary() 返回 JSON 可序列化的标量及分母，保存到 run_stats.student_diagnostics。为后续分析记录总训练样本数、eligible 数、已有中心可用数、active pull 数、Prototype loss 和类内距离的累计量与各自分母、warm-up 配置和状态。用有实际对应分母的计数计算比率。累计时使用 detached 数据。现有 Trainer 接受 diagnostics=None，以交付 Prototype 统计为目标时需要提供真实统计。

### API 练习 3，padding 与中心快照

~~~python
import torch
from torch.nn import functional as F

hidden = torch.tensor([[[2.0, 0.0], [0.0, 2.0], [99.0, 99.0]]])
mask = torch.tensor([[1, 1, 0]])
weights = mask.unsqueeze(-1).to(hidden.dtype)
mean = (hidden * weights).sum(1) / weights.sum(1).clamp_min(1)
torch.testing.assert_close(mean, torch.tensor([[1.0, 1.0]]))
torch.testing.assert_close(F.normalize(mean, dim=-1).norm(dim=-1), torch.ones(1))
print(mean.tolist())

bank = torch.nn.Module()
bank.register_buffer("centers", torch.tensor([[2.0, 3.0]]))
bank.register_buffer("initialized", torch.ones(1, dtype=torch.bool))
features = torch.ones((1, 2), requires_grad=True)
old = bank.centers.detach().clone()
scalar = (features * old).sum()
with torch.no_grad():
    bank.centers.add_(1.0)  # Generic storage update for this toy test.
scalar.backward()
torch.testing.assert_close(features.grad, torch.tensor([[2.0, 3.0]]))
assert not tuple(bank.parameters())
print(features.grad.tolist(), bank.centers.tolist())

old_unit = torch.tensor([0.0, 1.0])
toy_mean = torch.tensor([1.0, 1.0])
one_blend = F.normalize(0.95 * old_unit + 0.05 * toy_mean, dim=0)
torch.testing.assert_close(one_blend, torch.tensor([0.0499376, 0.9987524]))
print([round(x, 6) for x in one_blend.tolist()])
~~~

预期第一行为 [[1.0, 1.0]]，第二行依次为 [[2.0, 3.0]] 和 [[3.0, 4.0]]，第三行为 [0.049938, 0.998752]。均值练习包含 attention_mask=1 的全部 token，正式 pooling 由学生确认。单次向量混合用于核对 API，中心的更新对象及时间由学生实现。

### API 练习 4，辨别辅助梯度

~~~python
import torch
from torch.nn import functional as F

classification_logits = torch.tensor([[4.0, 0.0]], requires_grad=True)
toy_feature = torch.tensor([[0.0, 1.0]], requires_grad=True)
fixed_vector = torch.tensor([[1.0, 0.0]])
labels = torch.tensor([0])
ce = F.cross_entropy(classification_logits, labels)
true_probability = classification_logits.detach().softmax(-1).gather(1, labels[:, None])
torch.testing.assert_close(true_probability, torch.tensor([[0.9820138]]))
auxiliary = (1 - F.cosine_similarity(toy_feature, fixed_vector)).mean()
ce_feature_grad, = torch.autograd.grad(ce, toy_feature, allow_unused=True)
assert ce_feature_grad is None
weighted_feature_grad, = torch.autograd.grad(ce + 0.01 * auxiliary, toy_feature)
torch.testing.assert_close(weighted_feature_grad, torch.tensor([[-0.01, 0.0]]))
print(round(auxiliary.item(), 2), weighted_feature_grad.tolist())
~~~

预期独立距离为 1.0，特征梯度约为 [[-0.01, 0.0]]。这里的固定向量只演示如何分辨梯度，原型、筛选和更新由学生在 Core 单元实现。

## 5. 验收与排错

选择 NLP_CW1 Kernel，在每本顶部 **Runtime configuration** 设 RUN_MODE="student-acceptance"，保留 RUN_INTERFACE_PROBE=True 和 FINAL_TEST=False，从新 Kernel 执行 Run All。只读验收可先执行一个回调。不要将单个组件通过作为 Core 通过。每套都要看到四行 PASS。

| 单元与 PASS 证据 | 常见失败与检查位置 |
|---|---|
| student-acceptance 的 Task Graph，形状分别为 (77,5)、(150,5)，输出经验证的 Pool 来源和 graph SHA256 | 配置字符串不一致时比对两个 task 变体与 builder 的 scoring_rule。形状或 padding 错误时检查 bool dtype、有效位连续、-1 和自身邻居。哈希变化时检查同分规则、集合迭代顺序及配置中的非确定量。 |
| Masked Ranked Margin，5、1、0 三个有效邻居夹具通过，5 个时与 v1 值和梯度一致 | 先加 margin 再 max。仅 1 个邻居时检查加权差 0.05 和 logits 的增量梯度。空行检查辅助项和辅助梯度均为零。 |
| tfidf_prototype 和 rnml_v2，Tiny RoBERTa 各有非零有限 LoRA / classifier 梯度，独立 h 梯度通过，推理不更新 buffer | 不合格样本有 pull 时检查正确预测、置信度及可用中心筛选。合格样本零梯度时检查 warm-up、是否用 detached h 计算损失、是否首批建立了中心。in-place/version counter 报错时检查旧中心是否 clone。第二次工厂调用必须是独立状态。 |

验收内置的 Prototype 辅助夹具会在 warm-up 后先提供可初始化的样本，再分别尝试错误预测与正确预测。首次验收若学生的初始化方案需要更多历史或延后更新，带上方案及实际失败行做有限调试。Synthetic/Tiny 模型只验证数学和接口。真实图行必须来自两本实际 OOF。

在学生 Core 上另外复核所选研究规则的边界。用相同 batch 分别给 global_step=s−1、s 与 s+1 核对 warm-up，s 是确认的步数。用单类已知旧中心和两条符合条件的表示，手算一次更新并比对新中心，同时核对本批损失所读的旧中心。用全不合格 batch 验证中心保持原值且额外损失为零。用两个工厂实例核对无共享状态。固定这几组小测试，记录实际通过的行为。

## 6. 启动、保存和继续

两本的历史对照已保存并会跳过兼容键。先在 14、15 各确认恢复提示为 3/3 OOF 和 9/18 Validation。若你正在恢复一个尚有缺折的副本，可在 student-core 开发期间单独设 RUN_MODE="oof"，每次只补一折。待所有折存在，oof 会显示 All requested records are already present in the saved ledger. 继续使用带真实 OOF 的版本。

1. 两本 student-acceptance 四行通过后，切换其中一本至 RUN_MODE="goal"。选好 NLP_CW1 Kernel，执行 **Restart Kernel / Run All**。公式和超参数在训练前冻结。
2. 先补三个 Seed 42 键，按 task_margin_only、tfidf_prototype、rnml_v2 执行。goal 输出 Goal stage smoke，并打印本次 Starting (...)。完成一项应打印 Verified current Validation，且 Saved ledger 显示完整 JSON MIME。让 Saved ledger 单元完成，按 Ctrl+S 或 Notebook 的 File → Save。要核对持久化，可在保存后同一 Kernel 执行 require_saved_results()。若仍报磁盘与内存有差异，检查保存的文件路径与 Saved ledger 是否已完成。
3. 在相同 RUN_MODE 下 **Restart Kernel / Run All**。读取前一次保存的结果后才会选下一项。通过核验的 Seed 42 键不会重跑。三个 Seed 42 齐全后 goal 自动切到 full，再按 123、456 的固定计划补齐。每次只运行一个 Notebook 的训练任务，单次真实训练完成并保存后再开始下一轮。
4. 遇 CUDA Kernel 错误时选择 NLP_CW1 并核对设备输出。遇共享 GPU 锁时报错，等待正在运行的 Notebook 完成并保存。遇配置冲突时比对 graph hash、revision 和配置，保留磁盘原记录用于核对。中断时保留最近一项已核验的保存结果，重启后从缺失键续跑。
5. 每本九个新增键保存后，再运行一次 goal。BANKING77 应打印磁盘验收 18 键、18,000 条、9,000 条新增。CLINC150 对应 18 键、54,000 条、27,000 条新增。最后一格保存六方法、2×2、配对检验及资源统计。可另用 RUN_MODE="analysis" 只复算统计。最终检查两本合计 72,000 条，共 36,000 条新增。

当前 Jupyter 文件以 Saved ledger 和实际保存为持久化边界。goal 每轮最多拟合一项，避免未保存的 Kernel 结果掩盖磁盘缺项。完成后将默认 RUN_MODE 恢复为 preflight，FINAL_TEST 保持 False。
