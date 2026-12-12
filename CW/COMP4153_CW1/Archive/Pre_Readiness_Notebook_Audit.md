
# COMP4153 CW1 最终 Notebook 内部验收

2026-12-09。主项目位于 `COMP4153_CW1`。本报告用于交付验收，提交 ZIP 只包含 12 份正式候选 Notebook。

## 交付与证据数量

| 数据集 | v1 原始键 | v2 新增键 | 去重后键 | Validation 预测 | Pool OOF |
|---|---:|---:|---:|---:|---:|
| BANKING77 | 18 | 9 | 27 | 27,000 | 3 折，8,996 行 |
| CLINC150 | 18 | 9 | 27 | 81,000 | 3 折，14,995 行 |
| 合计 | 36 | 18 | 54 | 108,000 | 6 折，23,991 行 |

v1 使用 Supplement 的完整账本，并逐键对照 One-Seed、Multi-Seed 及原 13 中可用的重复证据。v2 使用 14/15 的正式输出及 OOF 归档。14/15 复发的 18 个历史对照用原身份、逐行预测、预算、图哈希、诊断与运行记录验证后去重。历史冲突 0。每本保存 30 个唯一历史预测载荷。原始配置及预测行保持原样，MIME 输出外层添加 `rnml_origin`、`rnml_source` 和 `rnml_identity`。`student_proposed` 在显示和调度层映射至 `rnml_v1`，原始键继续保存在载荷中。

## 逐项验收

| 验收项 | 状态 | 实际证据或范围 |
|---|---|---|
| 两份最终文件、格式和语法 | **PASS** | `notebooks/12_Proposed_banking77.ipynb` 和 `notebooks/13_Proposed_clinc150.ipynb`。`nbformat.validate`、逐单元编译及 Ruff F 检查。两本执行输出随文件保存。 |
| v1、v2、控制与消融 | **PASS** | 九条件乘三个训练 Seed。比较旧实现和最终代码的 Python AST。核心损失、图、掩码与模型训练参数一致，重命名后的 Core 单独对照。 |
| 数学与梯度 | **PASS** | 独立的 NLP_CW1 IPython 会话执行 Ranked Margin 的偏移后取最大、铰链边界、零权重与梯度方向，全类 margin、完整／部分／空邻居、Prototype 独立梯度、Tiny RoBERTa 的 LoRA 和分类头梯度及缓冲区隔离。 |
| 正式实验、预测数量与冲突 | **PASS** | 对所有已保存载荷进行原文件／备份／单次 MIME 发布比对。54 个唯一 Validation 键、108,000 条 Validation、23,991 条 OOF，冲突 0。 |
| Accuracy、Macro-F1 与数据协议 | **PASS** | 在独立 IPython 会话按固定完整类别集复算 54/54；另用独立整数计数复核。回读按 Source ID、行序、真标签、预测标签名称、文本哈希和报告指标对齐。 |
| 数据隔离 | **PASS** | BANKING77 8,996/1,000/3,080，CLINC150 14,995/3,000/4,500。CLINC 原 JSON SHA-256 检查生效。三折训练、留出索引及文本哈希不相交，留出覆盖整个 Training Pool。Task Graph 从真实 OOF 重建并匹配历史边、掩码、排序及哈希。 |
| Seed 元数据 | **PASS** | Protocol、graph、OOF 模型与正式 Train Seed 显式区分。Validation 顶层 `metadata.seed` 保留为协议 Seed 42。`configuration.train_seed` 为 42、123、456，OOF 记录的训练 Seed 固定为 42。 |
| Markdown 与代码清理 | **PASS** | 两本结构一致。移除开发入口、教学 API、已失效的学生回调配置和跨 notebook 回退。保留训练路径、数学与梯度检查、数据协议、恢复和必要统计代码。技术说明与保存的真实 Core 一致。 |
| 输出与日志 | **PASS** | 默认执行只发布一份历史实验账本与一组最终分析。完整源文件与可取得的真实训练流输出已归档。最终 notebook 的历史证据区还保留归档流记录，可按原文件和单元读取。缺失的原始进度日志根据已有记录披露，保存的实测耗时和资源字段继续可用。 |
| 统计分析 | **PASS** | 各执行 15 个 v1 core、6 个 v1 auxiliary、18 个 v2 配对比较。与原 v1 审计本和 14/15 已保存的表格对照，78 项比较的纠正、回退、p 值和区间在原表显示精度内一致。每个族各自做 Holm，v1 10,000、v2 2,000 次配对行重采样。两本均输出 9 条件 × 3 Seed 结果、图覆盖、训练诊断、误差样例、资源表与 2×2 交互区间。 |
| 独立运行与恢复 | **PASS** | 分别在只含本 Notebook 的隔离目录启动独立的 NLP_CW1 IPython 进程。使用真实原始数据或已有数据缓存。空可见输出以本内嵌入账本恢复。验证了部分 OOF 恢复、冲突拒绝以及完整 30 项重现调度的模拟边界。 |
| 从零完整 CUDA 重跑 | **NOT RUN** | 根据本轮范围未重新拟合 54 次正式模型或 6 折 OOF。复现入口和恢复已验收，独立重跑后的逐样本等同性尚未实测。 |
| 历史保护与基线 | **PASS** | 归档 15 份历史或开发 notebook，逐份 SHA-256 核对。02–11 的 SHA-256 一致，并检查到各自已有完整 Validation 输出。 |
| Final Test | **NOT RUN** | 两本 `FINAL_TEST=False`，评价入口只接受 Validation 和 Pool OOF。保留原协议的 Test 去重及完整性检查。 |
| 课程 Notebook 技术要求 | **PASS** | Issue Sheet 第 1 页的独立运行、依赖版本及安装入口、实验代码和保存结果已按本轮范围核查。第 3–4 页和 Marking Rubric 第 1–2 页要求个人贡献、结果追溯和复现性。论文、最终方法选定、语义判读、AI 声明和正式提交仍由学生完成。 |

## 使用与限制

- 默认 `verify` 会运行冻结协议、CPU 检查和基于历史账本的最终统计。`analysis` 复算历史统计。明确设为 `reproduce` 才会从一个独立的输出账本启动正式拟合。需要逐项保存时将 `REPRODUCTION_BATCH_LIMIT` 设为 1。
- 完整的研究文件保存在 `Archive/notebooks/` 与 `Archive/workspace-drafts/`。原训练进度日志的保存粒度不齐。例如 BANKING77 Supplement 的八个追加 v1 控制保有预测、诊断和实测时间，但该 Supplement 当前源文件只保留账本与进度结束提示。CLINC150 最早两个 OOF 折保存了完整账本及资源记录，当前版本没有可逐折回放的完整原训练流。
- 原始记录和已观察的 Validation 用于统计与示例。最终主 Proposed Method、新证据的研究解读、论文和附录由学生独立完成。提交前按 Issue Sheet 的示例命名模式为 ZIP 内候选文件命名，并在论文中附真实 AI 使用声明。

## 验收命令与 SHA-256

使用临时验收程序。实际通过 `conda run --no-capture-output -n NLP_CW1 python -u run_ipython.py banking77` 和对应的 `clinc150` 参数从空会话逐单元执行，并在临时副本验证折恢复、完整 30 项调度和训练／推理边界。调度夹具中的模型拟合及推理由模拟接口提供，夹具日志未写入最终输出。另用相同命令加 `--kernel` 启动全新 `IPythonKernel`，以进程内消息套接字从清空可见输出的副本重新执行两本并恢复预测和图表。受限 Windows 环境中常规 Jupyter 客户端的本地 socketpair 初始化超时，测试使用进程内消息套接字。`release_check.py --publish` 使用 `nbformat` 与独立指标复算校验落盘文件。`ruff check --select F --no-cache` 核查合并后的代码单元。课程文件核对了 Issue Sheet 第 1、3–5 页及 Rubric 第 1–2 页。

| 文件 | SHA-256 |
|---|---|
| `notebooks/12_Proposed_banking77.ipynb` | `f410082489f7ce51719066b11227a5788f8882ae9cb239bb35f488b9b3a35c2f` |
| `notebooks/13_Proposed_clinc150.ipynb` | `7413a4029abb84dd4363fc1e27da2dbf7c489ad38c29ce4e1bdefd10772b267a` |
| `Archive/notebooks/01_dataset_exploration.ipynb` | `3f60b6be62fcf691845159200b32d33778fc67242eb48ed6e73cf7a2d232ed86` |
| `Archive/notebooks/12.a_Proposed_banking77_One-Seed.ipynb` | `8f3f8fd374443a220a9750156dc685718408c3898a826138546a44ca12fee058` |
| `Archive/notebooks/12.b_Proposed_banking77_Multi-Seed.ipynb` | `0f1193cb5cb069a1f05ad15152d3f3b47eedb1d6e021ca65850c3dcd5e182eb3` |
| `Archive/notebooks/12.c_Proposed_banking77_Supplement.ipynb` | `49874799ec5eac4f724f46e8978b5d16e650b262ce84fd377fba6c67958b5923` |
| `Archive/notebooks/13.a_Proposed_clinc150_One-Seed.ipynb` | `c962701a859a8076714ea196f36f4296f6ed04546e09c87e2422eb7e178b8e63` |
| `Archive/notebooks/13.b_Proposed_clinc150_Multi-Seed.ipynb` | `90d0153b98de340039dc46f88a6989a180faa8515cb80838e8545f238c1018b7` |
| `Archive/notebooks/13.c_Proposed_clinc150_Supplement.ipynb` | `d0a4a7bf10eeb3c6f91b2a59e11a3379cd93a9c64e2f6f928304e783432047cd` |
| `Archive/notebooks/13_Proposed_clinc150.ipynb` | `90d0153b98de340039dc46f88a6989a180faa8515cb80838e8545f238c1018b7` |
| `Archive/notebooks/14_Proposed_v2_banking77.ipynb` | `6a748b387832826b5df3410c515be3ec9cbecd5021becdf1c25d4b173f67a160` |
| `Archive/notebooks/15_Proposed_v2_clinc150.ipynb` | `c5110b555988f4039b0a0ae2ad7588d19ae0f93d91e2a227e99925af430ce192` |
| `Archive/notebooks/Baseline_Error_Analysis.ipynb` | `f37d7a2536fd3b6e877b95b689fea2c22828ec021691e1583196cf3a92bb7fe5` |
| `Archive/workspace-drafts/proposed_research/12_Proposed_banking77.ipynb` | `d1886206e5a37322f5f6f256951b66d0114ab7701a9d7137f56d37e88bab71c6` |
| `Archive/workspace-drafts/proposed_research/13_Proposed_clinc150.ipynb` | `2f4f8b77f51df1d0ffca80a9059053661164a4512c9a8b9ec561f8d921f2678d` |
| `Archive/workspace-drafts/proposed_research/rnml_rollback/12_Proposed_banking77.ipynb` | `bbac36d88bc732cf9be483c8a06990b20f5127e5ca388472ad72daa0d7a9eca3` |
| `Archive/workspace-drafts/proposed_research/rnml_rollback/13_Proposed_clinc150.ipynb` | `c732a77aea4588e4a29e189ee73adbeb6cd614d77470b00179ad32d00e3ef119` |

课程文件见 [Issue Sheet](../requirement/COMP4153-Coursework1%20Issue%20Sheet.pdf) 和 [Marking Rubric](../requirement/Marking%20Rubric.pdf)。
