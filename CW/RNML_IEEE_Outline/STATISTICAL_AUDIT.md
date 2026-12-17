# RNML 统计检验体系与直接机制配对审计报告（STATISTICAL_AUDIT）

- **审计日期**：2026-12-16
- **核查脚本与数据来源**：
  - `CW/COMP4153_CW1/Analysis/phase2_experiments/recompute_rigorous_stats.py`
  - `CW/COMP4153_CW1/Analysis/phase2_experiments/holm_corrected_tests.csv`（152 行）
  - `CW/COMP4153_CW1/Analysis/phase2_experiments/paired_cluster_bootstrap.csv`
  - `CW/COMP4153_CW1/Analysis/phase2_experiments/seed_direction_consistency.csv`
  - `CW/COMP4153_CW1/notebooks/11_RNML_banking77.ipynb` & `12_RNML_clinc150.ipynb`（Official Test 逐样本预测载荷，只读提取）

---

## 1. 当前 Holm--Bonferroni 检验族完整核查（脚本 vs. `main.tex`）

`recompute_rigorous_stats.py`（L422–530）实际定义了 **7 个** 独立 Holm 校正族（共 182 次逐 seed 精确二项 McNemar 检验；主表 6 族 152 项 + 探索性机制对比 Family E 30 项），正文中已同步完整定义：

| 检验族 ID（`holm_corrected_tests.csv`） | 检验数 | 对比范围与参考基准 | 正文 L148 是否说明 | 审计状态与问题 |
|---|---:|---|---|---|
| `Family_A_Submitted_Baselines_s42` | 8 | Seed-42 提交基线 `{CEBC, SetFit, FastFit, PiSSA}` vs. Seed-42 `LoRA`（2 数据集 × 1 seed） | **是** | `CONFIRMED`（B77 FastFit `p_Holm=0.0828`，其余 7 项中除 B77 PiSSA `0.1456` 外均 `<= 0.0086`；注：C150 PiSSA s42 `raw=0.0365, Holm=0.0731`） |
| `Family_B1_FullPool_Primary_3seed` | 24 | Full-pool FP32 主变体 `{Std. Margin, RNML-T, RNML-L, RNML}` vs. 3-seed FP32 `LoRA`（2 数据集 × 3 seeds） | **是** | `CONFIRMED`（24 项中仅 B77 RNML-T s123 `p_raw=0.0192`、C150 RNML-L s42 `p_raw=0.0386` 未校正 `<0.05`；Holm 最小 `0.4598`，全员 `>= 0.4598`） |
| `Family_B2_FullPool_Ablations_3seed` | 24 | Full-pool FP32 其余 4 个机制消融 `{RNML-L+P, Fixed-1.0, Fixed-0.7, Random}` vs. 3-seed FP32 `LoRA` | **是** | **`CONFIRMED`**：最低 `holm_adjusted_p = 0.9258`（`CLINC150 RNML-L+P` Seed 42, `p_raw = 0.0386`），其余 23 项均为 `1.0000` |
| `Family_B3_FullPool_FP16_Refs_3seed` | 12 | Full-pool FP16 参考 `{PiSSA (FP16), Full-FT (FP16)}` vs. 3-seed FP32 `LoRA` | **是** | **`CONFIRMED`**：Full-FT 6/6 项 Holm 显著（`p_Holm < 0.025`，最大值为 B77 Seed 42 `0.024306`）；PiSSA (FP16) 全部非显著（`p_Holm >= 0.253`） |
| `Family_C_FewShot_Val_3seed` | 60 | 5/10-shot FP32 Validation `{FastFit, SetFit, PiSSA, RNML-L, RNML}` vs. 匹配 `LoRA`（2 数据集 × 3 seeds） | **是** | `CONFIRMED`（仅 Dev Validation，无 Test 与 `Std. Margin` 对照） |
| `Family_D_BERT_OfficialTest_3seed` | 24 | `bert-base-uncased` FP16 3-Ep 与 6-Ep+Pooler `{RNML-L, RNML}` vs. 匹配 BERT `LoRA` | **是** | **`UNRESOLVED`**（正文 L242 对 Seed 42 `p_raw=0.0440` 的显著性表述未报告 `p_Holm=0.7486`） |

### 1.1 `Family_B3_FullPool_FP16_Refs_3seed` 完整核查明细（12 项）

| 数据集 | 候选方法（vs. 3-seed FP32 LoRA） | Seed | $\Delta$ Acc (pp) | `exact_mcnemar_p` | `holm_adjusted_p` |
|---|---|---:|---:|---:|---:|
| BANKING77 | `PiSSA (FP16)` | 42 | -0.2597 | 0.434042 | 1.000000 |
| BANKING77 | `PiSSA (FP16)` | 123 | -0.6494 | 0.042211 | 0.253264 |
| BANKING77 | `PiSSA (FP16)` | 456 | +0.0649 | 0.904975 | 1.000000 |
| BANKING77 | `Full-FT (FP16)` | 42 | +1.2013 | 0.003472 | **0.024306** |
| BANKING77 | `Full-FT (FP16)` | 123 | +1.6883 | 0.000015 | **0.000137** |
| BANKING77 | `Full-FT (FP16)` | 456 | +1.8506 | 0.000004 | **0.000044** |
| CLINC150 | `PiSSA (FP16)` | 42 | -0.3333 | 0.091186 | 0.455932 |
| CLINC150 | `PiSSA (FP16)` | 123 | -0.2667 | 0.200678 | 0.802713 |
| CLINC150 | `PiSSA (FP16)` | 456 | +0.0889 | 0.727547 | 1.000000 |
| CLINC150 | `Full-FT (FP16)` | 42 | +0.8222 | 0.001694 | **0.013555** |
| CLINC150 | `Full-FT (FP16)` | 123 | +1.1778 | 0.000008 | **0.000081** |
| CLINC150 | `Full-FT (FP16)` | 456 | +1.2667 | 0.0000005 | **0.000007** |

---

## 2. BERT Seed 42 `raw p` vs `Holm p` 错误核验（`Family_D`）

- **问题定位**：`main.tex` L242 原文：`\textbf{Seed 42 reverses significantly ($-1.66$~pp, $p_{\text{raw}}=0.0440$)}`。
- **真实数据（`holm_corrected_tests.csv` 第 128–139 行，BERT 3-Ep 部分）**：

| 数据集 | 配方 | 变体 | Seed | $\Delta$ Acc (pp) | `exact_mcnemar_p` | `holm_adjusted_p` | 校正后判断 |
|---|---|---|---:|---:|---:|---:|---|
| B77 | 3-Ep (LR 2e-4, Frozen Pooler) | `RNML-L` | 42 | -2.1753 | 0.001305 | **0.028702** | Holm 显著负向 |
| B77 | 3-Ep (LR 2e-4, Frozen Pooler) | `RNML-L` | 123 | -1.9156 | 0.012086 | 0.229628 | 非 Holm 显著 |
| B77 | 3-Ep (LR 2e-4, Frozen Pooler) | `RNML-L` | 456 | +2.0779 | 0.008151 | 0.163018 | 非 Holm 显著 |
| B77 | 3-Ep (LR 2e-4, Frozen Pooler) | `RNML` | **42** | **-1.6558** | **0.044035** | **0.748599** | **非 Holm 显著** |
| B77 | 3-Ep (LR 2e-4, Frozen Pooler) | `RNML` | 123 | +4.9351 | 1.63e-08 | **3.90e-07** | Holm 显著正向 |
| B77 | 3-Ep (LR 2e-4, Frozen Pooler) | `RNML` | 456 | +3.1169 | 0.000371 | **0.008525** | Holm 显著正向 |
| C150 | 3-Ep (LR 2e-4, Frozen Pooler) | `RNML` | 42 | +0.6889 | 0.181826 | 1.000000 | 非显著 |
| C150 | 3-Ep (LR 2e-4, Frozen Pooler) | `RNML` | 123 | +0.8222 | 0.130497 | 1.000000 | 非显著 |
| C150 | 3-Ep (LR 2e-4, Frozen Pooler) | `RNML` | 456 | +1.6889 | 0.002485 | 0.052182 | 边缘（`>0.05`） |

- **修正要求**：必须明确区分 `p_raw=0.0440` 与 `p_Holm=0.7486`，不得将 B77 3-Ep RNML Seed 42 称为 Holm 显著或笼统称为 `reverses significantly`。

---

## 3. 方法引用与条件推断边界核查

1. **错误引用（`main.tex` L148）**：
   - 现状：`per-seed exact two-sided McNemar binomial tests~\cite{holm1979}`。
   - 修正：McNemar 检验应引用 McNemar (1947)（`mcnemar1947`）；配对自助法应引用 Efron & Tibshirani (1993)（`efron1993bootstrap`）；Holm--Bonferroni 校正引用 Holm (1979)（`holm1979`）。
2. **Item-Cluster Bootstrap 推断目标**：
   - `recompute_rigorous_stats.py`（L177–208）在固定训练种子 `{42, 123, 456}` 下计算逐样本平均差 $d_i$，按 `text_sha256` 分簇（B77 Test `3,079` 簇 / `3,080` 条；C150 Test `4,500` 簇 / `4,500` 条）进行 10,000 次重抽样。
   - 论文必须明确：该 95% CI 刻画的是**条件于当前已训练的 3 个种子的测试样本抽样不确定性**，并不包含跨新训练随机种子的外推方差。
3. **Pooled McNemar 禁令核查**：已确认全脚本与全稿均**未重新启用**将 3 个 seed 合并为 $3N$ 独立记录的 Pooled McNemar。

---

## 4. 新增：探索性直接机制配对比较（Exploratory Family E，30 项检验）

- **检验族设定与多重校正方案（计算前预先固定）**：
  - **分析定位**：事后补充的**探索性机制对比族（Exploratory Family E）**，独立于既定主表族 A–D，不改写主实验确认结论。
  - **比较范围**：针对 5 对直接分离单一机制变量的 Full-Pool FP32 官方测试对比（2 数据集 × 3 seeds = **30 项逐 seed 精确 McNemar 双侧检验**），族内统一采用 Holm--Bonferroni 校正，同时报告 **3-seed 平均 Accuracy 差（pp）**、**10,000 次 `text_sha256` 配对簇自助法 95% CI**、**逐 seed 不一致计数 $(c, r)$**、**raw p / Holm p** 与 **Seed 方向一致性（$k/3$）**。
  - **数据源**：直接只读提取自冻结的 `11_RNML_banking77.ipynb` 与 `12_RNML_clinc150.ipynb` Official Test `records`（未重新训练模型）。

### 4.1 BANKING77 Official Test（$n=3,080$；$3,079$ 个 `text_sha256` 簇）

| 机制配对（候选 vs. 参考） | 分离目标 | 3-Seed 均值差 $\Delta$ [95% CI] (pp) | 方向一致性 | Seed 42: $\Delta$ ($c/r$, $p_{\text{raw}}$, $p_{\text{Holm}}$) | Seed 123: $\Delta$ ($c/r$, $p_{\text{raw}}$, $p_{\text{Holm}}$) | Seed 456: $\Delta$ ($c/r$, $p_{\text{raw}}$, $p_{\text{Holm}}$) |
|---|---|---:|:---:|---|---|---|
| `RNML-T` vs. `Std. Margin` | Task Graph vs. 通用 top-1 | $-0.04$ [$-0.26,+0.17$] | 1+ / 2- / 0= | $-0.06$ (10/12, .8318, 1.00) | $+0.10$ (17/14, .7201, 1.00) | $-0.16$ (23/28, .5758, 1.00) |
| `RNML` vs. `RNML-T` | EMA Prototype 附加作用 | $-0.03$ [$-0.12,+0.05$] | 1+ / 1- / 1= | $+0.03$ (4/3, 1.000, 1.00) | $-0.13$ (3/7, .3438, 1.00) | $+0.00$ (1/1, 1.000, 1.00) |
| `RNML-T` vs. `RNML-L` | Task Graph vs. Lexical Graph | $+0.05$ [$-0.14,+0.26$] | 2+ / 1- / 0= | $+0.10$ (12/9, .6636, 1.00) | $+0.16$ (14/9, .4049, 1.00) | $-0.10$ (21/24, .7660, 1.00) |
| `RNML` vs. `RNML-L+P` | 控制 Prototype 后的图效应 | $+0.13$ [$-0.06,+0.32$] | 2+ / 1- / 0= | $+0.26$ (14/6, .1153, 1.00) | $+0.29$ (14/5, .0636, 1.00) | $-0.16$ (21/26, .5601, 1.00) |
| `RNML-L` vs. `Fixed-0.7` | Ranked vs. 均值匹配固定间隔 | $+0.06$ [$-0.12,+0.26$] | 2+ / 0- / 1= | $+0.00$ (7/7, 1.000, 1.00) | $+0.10$ (15/12, .7011, 1.00) | $+0.10$ (24/21, .7660, 1.00) |

### 4.2 CLINC150 Official Test（$n=4,500$；$4,500$ 个 `text_sha256` 簇）

| 机制配对（候选 vs. 参考） | 分离目标 | 3-Seed 均值差 $\Delta$ [95% CI] (pp) | 方向一致性 | Seed 42: $\Delta$ ($c/r$, $p_{\text{raw}}$, $p_{\text{Holm}}$) | Seed 123: $\Delta$ ($c/r$, $p_{\text{raw}}$, $p_{\text{Holm}}$) | Seed 456: $\Delta$ ($c/r$, $p_{\text{raw}}$, $p_{\text{Holm}}$) |
|---|---|---:|:---:|---|---|---|
| `RNML-T` vs. `Std. Margin` | Task Graph vs. 通用 top-1 | $-0.07$ [$-0.21,+0.06$] | 1+ / 2- / 0= | $-0.09$ (9/13, .5235, 1.00) | $-0.18$ (13/21, .2295, 1.00) | $+0.04$ (10/8, .8145, 1.00) |
| `RNML` vs. `RNML-T` | EMA Prototype 附加作用 | $+0.00$ [$-0.02,+0.02$] | 1+ / 1- / 1= | $+0.02$ (1/0, 1.000, 1.00) | $+0.00$ (0/0, 1.000, 1.00) | $-0.02$ (0/1, 1.000, 1.00) |
| `RNML-T` vs. `RNML-L` | Task Graph vs. Lexical Graph | $-0.04$ [$-0.15,+0.05$] | 1+ / 2- / 0= | $-0.09$ (4/8, .3877, 1.00) | $-0.09$ (10/14, .5413, 1.00) | $+0.04$ (6/4, .7539, 1.00) |
| `RNML` vs. `RNML-L+P` | 控制 Prototype 后的图效应 | $-0.05$ [$-0.16,+0.04$] | 1+ / 2- / 0= | $-0.07$ (5/8, .5811, 1.00) | $-0.11$ (10/15, .4244, 1.00) | $+0.02$ (5/4, 1.000, 1.00) |
| `RNML-L` vs. `Fixed-0.7` | Ranked vs. 均值匹配固定间隔 | $-0.01$ [$-0.10,+0.07$] | 1+ / 2- / 0= | $+0.04$ (6/4, .7539, 1.00) | $-0.07$ (8/11, .6476, 1.00) | $-0.02$ (2/3, 1.000, 1.00) |

### 4.3 探索性机制配对结论（严禁越界解释）

1. 在全部 10 个“方法对 × 数据集”组合中，**3-seed 条件 item-cluster 95% CI 全部跨越 0**，且全部 30 个逐 seed 精确 McNemar 检验均未达到未校正 `p < 0.05`（最小 `p_raw = 0.0636` 于 B77 `RNML vs. RNML-L+P` s123；全族 `p_Holm = 1.0000`）。
2. 这提供了比“各自对比 LoRA”更直接的组件消融证据：在 full-pool 监督下，既未发现 Task Graph 相对 `Std. Margin` 或 `RNML-L` 的可靠统计增量，也未发现 EMA Prototype（`RNML vs. RNML-T`）或 Ranked Margin（`RNML-L vs. Fixed-0.7`）的稳定独立增益；同时**不能将此未检出差异解读为组件在一般条件下等效**。
