# COMP4153 CW1 提交前最终 Notebook 验收

2026-12-09。**COMPLETE**。Notebook 开发结束，进入论文准备阶段。

| 验收项 | 状态 | 实际证据 |
|---|---|---|
| 格式、语法和输出 | **PASS 12/12** | 逐本通过 nbformat 和 Python 编译，均保留真实执行输出。无保存异常和过时 BLOCKED 输出。 |
| 依赖检查 | **PASS 8/8** | 原 04–11（现 03–10）仅改 setup。FastFit 使用独立 Python 3.11.17 环境，其余六本用 NLP_CW1 Python 3.10.22。实测版本写入 setup。默认关闭安装。缺包和显式安装路径用模拟接口复验，环境没有安装或升级。 |
| 预测、配置与指标 | **PASS** | 128,000 条 Validation（基线 20,000，RNML 108,000）及 23,991 条 Pool OOF 完整 MIME payload 原样保留。64 份 Validation 载荷的 Accuracy、Macro-F1 复算一致。 |
| RNML 独立运行及分析 | **PASS 2/2** | 在仅含 12 份候选的隔离目录中，清空两本 RNML 副本的可见输出，以全新 NLP_CW1 内核执行 `verify` 和 `analysis`。冻结协议、核心数学和梯度检查通过。每套恢复 27 个实验键和 3 折 OOF，重建 Task Graph 并生成图表。原统计表逐表一致。 |
| 命名、自定位和来源 | **PASS** | 从 01 连续编号到 12。两份 SetFit 只重命名、内容逐字节相同。RNML 新文件名及后缀回退实测通过。历史文件名、实验键、配置和 AI 使用说明原样保留。 |
| 历史保护 | **PASS** | 原 12 份候选完整保存在 [Archive/pre-readiness-notebooks](Archive/pre-readiness-notebooks)，逐份 SHA-256 匹配。此前 15 份 Archive Notebook 的 SHA-256 仍与上轮清单一致。 |
| 正式拟合与 Final Test | **NOT RUN** | 验收只执行 CPU 核查和统计。12 本的 `FINAL_TEST=False`。保留原有 Test 去重和完整性检查。从零 CUDA 重跑及基线正式训练均未执行。 |

## Standard LoRA 三 Seed 的 Validation 错误覆盖

| 数据集 | TF-IDF | Task Graph |
|---|---:|---:|
| BANKING77 | 227/337（67.36%） | 256/337（75.96%） |
| CLINC150 | 175/386（45.34%） | 165/386（42.75%） |

Validation 错误事件以 `(train_seed, source_id)` 为单位。Stable pair coverage 的分母为三个 Standard LoRA Seed 均观察到的不同定向 Validation 错误对。Positive OOF pair coverage 的分母为 Pool OOF 中计数为正的不同定向错误对。OOF error coverage 的分母为误判的 Pool OOF 行总数。覆盖数字从真实预测逐行重算。

## 最终命名

| 方法 | 原编号 | 新编号（BANKING77 / CLINC150） |
|---|---|---|
| SetFit | 02/03 | 01/02 |
| FastFit | 04/05 | 03/04 |
| LoRA | 06/07 | 05/06 |
| PiSSA | 08/09 | 07/08 |
| CEBC | 10/11 | 09/10 |
| RNML | 12/13 | 11/12 |

文件采用 `编号_方法_数据集.ipynb`，数据集后缀为 `banking77` 与 `clinc150`。

## 验收范围

临时验收命令为 `conda run --no-capture-output -n NLP_CW1 python -u run_rnml.py <dataset> <mode>`、两套环境的 setup 测试和 `release.py --publish`。使用进程内套接字启动内核，屏蔽 CUDA、正式拟合和预训练权重加载。BANKING77 读取已有数据缓存。CLINC150 的下载入口在离线验收中读取经过原协议 SHA-256 核对的真实原始 JSON。隔离目录未放入数据、Archive、Analysis 或其他 Notebook。

课程技术项按 Issue Sheet 第 1 页核查。由学生接续准备论文、附录和 AI 使用声明。上一轮证据见 [归档报告](Archive/Pre_Readiness_Notebook_Audit.md)。[Issue Sheet](../requirement/COMP4153-Coursework1%20Issue%20Sheet.pdf)
