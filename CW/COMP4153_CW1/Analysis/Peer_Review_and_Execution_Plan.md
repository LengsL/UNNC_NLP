# UNNC COMP4153 CW1 跨设备交接文档：同行评审报告与分阶段执行计划

> **用途**：台式机 → 笔记本跨设备 Git 无损交接文档。请在新设备上打开本仓库并直接阅读本文档，即可接续执行 Phase 1–Phase 4，无需依赖台式机本地会话记忆。  
> **生成日期**：2026-12-12  
> **状态**：仅基于只读同行评审与一手源码/Notebook 核验生成；尚未修改任何既有项目代码、Notebook 或论文文件。

---

## 1. 笔记本新会话启动说明（Laptop Quick-Start）

1. **拉取最新代码**：在笔记本执行 `git pull origin main`。
2. **新会话开局指令**：在笔记本启动新的 Antigravity 会话后，直接发送以下指令：
   > 请完整阅读 `CW/COMP4153_CW1/Analysis/Peer_Review_and_Execution_Plan.md`，按照其中的 **Phase 1** 开始执行，并严格遵守每阶段的验收标准和串行 GPU 规范。
3. **硬件与 GPU 串行红线**：
   - 目标执行卡为 **NVIDIA GeForce RTX 5060 Laptop GPU（8 GB VRAM）**。
   - `03_FastFit_banking77.ipynb` 峰值显存已达 **6,499.89 MiB**；所有 GPU 训练/推理任务必须**严格单任务串行独占执行**，禁止并行启动多个训练 Notebook。
4. **交付隔离红线**：
   - `CW/COMP4153_CW1/Analysis/`（含本交接文档）仅用于研发与撰写交接。
   - 最终提交 Moodle 的 `Name_ID_source.zip` **只能包含 12 个重命名后的 `.ipynb` 文件**（`Name_ID_MethodName_DatasetName.ipynb`），严禁夹带本文件、数据集、权重、缓存、`.py`、`README.md`、`requirements.txt` 或 `environment.yml`。

---

## 2. 用户已确认的核心决策（2026-12-12 冻结）

| 决策项 | 用户确认结论 | 执行约束与合规护栏 |
|---|---|---|
| **AI 使用政策** | 用户确认已改为 **Green**（最大程度由 AI 协助并指导） | ① 删除 `main.tex` L107 过时的 `Amber rules` 措辞；<br>② 论文仍须保留透明的 `AI Usage Declaration`（**计入 8.00 页正文限额**），与 `11/12_RNML` Cell 0 的 Codex 披露保持一致，注明依据更新后的课程 Green 政策，且学生对研究设计、错误判读与结果准确性负全责；<br>③ **学生须离线妥善留存课程组发布改 Green 的官方书面通知/邮件截图备查**（因工作区原 `COMP4153-Coursework1 Issue Sheet.pdf` p.1 印刷仍为 Amber）；<br>④ 重跑 `03/04_FastFit` 时迁至不含 `ChatGPT` 字样的常规 venv 路径，避免输出暴露敏感路径。 |
| **实验目标与定位** | **追求发表级实验**，补充缺失实验与官方 Held-out Test | 先补齐 **Tier 0 必做测试** 与 **Tier 1 高性价比核心实验**，再依据冻结后的 Official Test 实证结果定稿叙事（“情境边界改进型”或“高水准可控机制诊断型”），严禁任何无统计依据的 *outperforms* 夸大宣称。 |
| **附录结构** | 选择 **12 页附录**（与 12 本提交 Notebook 严格 1-to-1 对应） | 将 `main.tex` L123–136 原 14 页脚手架精简为 **Appendices A–L（精确 12 页）** 并升级为跨栏可读版面；Appendix K/L 浓缩呈现 `11_RNML_banking77` 与 `12_RNML_clinc150` 的 v1+v2 核心矩阵；严守红线——所有计分必需的讨论、错误分析与消融分析必须留在 8 页正文内，严禁移入附录。 |
| **作者信息** | **姓名与学号由用户本人最终填写** | 保持 `main.tex` L9 占位提示直至最终交付前由用户填入，并确保 `main.tex`、`Name_ID.pdf`、`Name_ID_source.zip` 及 12 本 `Name_ID_*.ipynb` 四处命名完全一致。 |
| **写作规范** | 与用户中文沟通；论文采用**英国研究生学术英语（UK English）** | 正文/图表标题/伪代码统一英式拼写（*neighbour, regularisation, initialisation, tokenisation, normalisation, optimiser, analyse, summarise, generalisation*）；仅 `\texttt{...}` 逐字代码符号（如 `neighbor_margin_loss`）与引用文献原标题保留原拼写。 |

---

## 3. 已核验的一手实验事实与源码快照（Single Source of Truth）

> 全部数字均直接抽取并复核自 `CW/COMP4153_CW1/notebooks/01–12`、`Final_Notebook_Audit.md`、`Analysis/RNML_v2_Experiment_Report.md` 与 `Analysis/RNML_Representation_Diagnostic.ipynb`。**撰写论文时禁止参考过时的 `README.md` L8（错写 SetFit 03 为 `batch_size=64`）。**

### 3.1 冻结数据协议（Protocol v2.0）
- **BANKING77**（`PolyAI/banking77`）：77 个意图；Pool = **8,996**（去掉 7 条跨划分冲突训练样本，类分布不均衡 **32–168 条/类**，中位词长 **10.0**）；Validation = **1,000**（3–19 条/类，中位词长 10.0）；Official Test = **3,080**（每类 40 条，中位词长 9.0）。
- **CLINC150**（`DeepPavlov/clinc150` / `data_full.json` SHA-256 `36923c3705a59e08fe9c3883d8bc2dd966ef93e22cb78ac41171782a698d56e0`）：排除 1,000+ OOS 后保留 **150 个域内意图**；Pool = **14,995**（去掉 5 条冲突样本，**99–100 条/类**，中位词长 **8.0**）；Validation = **3,000**（20 条/类）；Official Test = **4,500**（30 条/类）。
- **当前 Test 阻塞状态**：全部 12 本 `FINAL_TEST=False`；`05–08` 已内置 `if FINAL_TEST:` 分支，而 **`09_CEBC`、`10_CEBC`（Cell 7:L8–9）与 `11_RNML`、`12_RNML`（Cell 2:L146, Cell 8:L267）硬编码抛异常阻断 `FINAL_TEST=True`**；全目录无保存的模型权重（checkpoints 禁用）。

### 3.2 五大既有基线实测结果（Validation Split, Seed = 42, Full Pool）

| 方法 | 对应 Notebook | 骨干与参数 | 训练设置与运行环境 | B77 Val Acc / F1 | B77 训练时间 / 推理时间 / 峰值显存 | C150 Val Acc / F1 | C150 训练时间 / 推理时间 / 峰值显存 |
|---|---|---|---|---:|---:|---:|---:|
| **SetFit** | `01` / `02` | `all-MiniLM-L6-v2`（全参 ~22.7M） | 1 ep, 5 iter, bs=16, body lr=2e-5 (`transformers 5.20.2`, `setfit 1.2.0`) | `86.50%` / `85.62%` (135 err) | `484.41s` / `0.41s` / `708.5 MiB` | `92.87%` / `92.81%` (214 err) | `1,067.44s` / `1.28s` / `452.7 MiB` |
| **FastFit** | `03` / `04` | `roberta-base`（全参 ~125M） | 1 ep, `num_repeats=4`, bs=16, max_len=128 (Py 3.11.17, `fast-fit 1.2.1`, `torch 2.14.1+cu132`) | `87.20%` / `86.66%` (128 err) | `3,903.49s` / `8.19s` / `6,499.9 MiB` | `94.37%` / `94.28%` (169 err) | `838.99s` / `27.63s` / `2,778.3 MiB` |
| **LoRA** | `05` / `06` | `roberta-base` PEFT (`r=8, α=16, q/v`, 944,717 / 1,000,854 可训参数) | 3 ep, bs=16, lr=2e-4, warmup=0.06, max_len=128 (`NLP_CW1`, `transformers 4.44.2`, `peft 0.13.2`) | **`88.80%`** / **`88.49%`** (112 err) | `212.70s` / `3.51s` / `1,760.8 MiB` | **`95.73%`** / **`95.70%`** (128 err) | `347.38s` / `10.45s` / `1,761.7 MiB` |
| **PiSSA** | `07` / `08` | `roberta-base` PEFT (`init_lora_weights="pissa"`, 同 LoRA 参数量) | 同 LoRA (`NLP_CW1`) | `88.20%` / `87.81%` (118 err) | `209.92s` / `3.49s` / `1,760.8 MiB` | `95.43%` / `95.40%` (137 err) | `346.85s` / `10.47s` / `1,761.7 MiB` |
| **CEBC** | `09` / `10` | `bert-base-uncased`（全参 `109,777,921` 参数） | 1 ep × 3,000 episodes (5-way 2-shot 2-query), `max_len=64`, lr=5e-5, bs=16, support=2/类 (`NLP_CW1`) | `83.80%` / `82.91%` (162 err) | `33,530.65s` / `226.47s` / `2,358.0 MiB` | `91.23%` / `90.71%` (263 err) | `17,165.80s` / `763.06s` / `2,358.0 MiB` |

### 3.3 RNML 9 条件 × 3 Seed（42 / 123 / 456）实测与诊断快照（`11_RNML` & `12_RNML`）
- **BANKING77 Validation 3-Seed Mean ± SD（Acc% / Macro-F1% / 总错误事件）**：
  - `LoRA`：`88.77 ± 0.06` / `88.40 ± 0.13` / 337
  - `Standard Margin`：`88.57 ± 0.21` / `88.26 ± 0.27` / 343
  - `RNML v1` (TF-IDF Top-5 Ranked Margin)：`88.57 ± 0.15` / `88.19 ± 0.11` / 343
  - `RNML Fixed 1.0`：`88.70 ± 0.36` / `88.28 ± 0.41` / 339
  - `RNML Fixed 0.7`：`88.60 ± 0.20` / `88.16 ± 0.15` / 342
  - `RNML-Random`：`88.53 ± 0.35` / `88.12 ± 0.40` / 344
  - `Task Margin Only`：`88.40 ± 0.10` / `87.98 ± 0.28` / 348
  - `TF-IDF + Prototype`：`88.60 ± 0.17` / `88.25 ± 0.17` / 342
  - `RNML v2` (Task Graph + Masked Margin + Prototype)：`88.40 ± 0.10` / `88.00 ± 0.30` / 348
- **CLINC150 Validation 3-Seed Mean ± SD（Acc% / Macro-F1% / 总错误事件）**：
  - `LoRA`：`95.71 ± 0.13` / `95.68 ± 0.13` / 386
  - `Standard Margin`：`95.77 ± 0.00` / `95.73 ± 0.01` / 381
  - `RNML v1`：`95.71 ± 0.05` / `95.68 ± 0.06` / 386
  - `RNML Fixed 1.0`：`95.78 ± 0.05` / `95.75 ± 0.06` / 380
  - `RNML Fixed 0.7`：`95.76 ± 0.07` / `95.72 ± 0.07` / 382
  - `RNML-Random`：`95.71 ± 0.07` / `95.68 ± 0.07` / 386
  - `Task Margin Only`：`95.76 ± 0.04` / `95.72 ± 0.05` / 382
  - `TF-IDF + Prototype`：`95.72 ± 0.05` / `95.69 ± 0.06` / 385
  - `RNML v2`：`95.76 ± 0.04` / `95.72 ± 0.05` / 382（**注：三 Seed 上与 `Task Margin Only` 逐样本预测 100% 一致，纠正/回退 = 0/0**）
- **关键统计与诊断事实**：
  - 78 组配对精确 McNemar 检验经 Holm 校正后最小 $p_{\text{Holm}} = 0.87598$（出现在 CLINC150 v1 辅助族 `standard_lora→standard_margin_control` Seed 456，未校正 $p = 0.14600$）；其余 77/78 项（含全部 v2 核心对比与全部 BANKING77 对比）均为 $p_{\text{Holm}} = 1.0$。
  - **图覆盖对比**：BANKING77 Task Graph（329 边，1 类空行）覆盖 LoRA 验证错 `256/337`（`75.96%`）与稳定混淆对 `47/60`（`78.33%`），分别高于 TF-IDF（`67.36%` / `68.33%`）；CLINC150 Task Graph（390 边，16 类空行）覆盖 `165/386`（`42.75%`）与 `30/64`（`46.88%`），TF-IDF 为 `175/386`（`45.34%`）与 `28/64`（`43.75%`）。
  - **OOF 资源**：B77 3 折合计训练 `603.12s` / 推理 `48.08s`（OOF Acc `87.25%`）；C150 3 折合计训练 `943.69s` / 推理 `77.14s`（OOF Acc `95.19%`）。
  - **冻结 RoBERTa 诊断（`RNML_Representation_Diagnostic.ipynb`）**：P2 mean LR 在 Pool 80/20 留出集已达 `88.38%` (B77) / `96.23%` (C150)；各向异性极高（centroid cosine `0.993–0.999`）；Top-20 混淆对上局部线性探针领先质心读出 `+21.14 pp` (B77) / `+6.38 pp` (C150)；trained-state 诊断标为 `NOT RUN`。

---

## 4. 五角色交叉核验结论与冲突裁决

### 4.1 一手复核纠偏备忘（写作/改代码时严禁沿用旧错口径）
1. **阻断 `FINAL_TEST=True` 的范围**：仅 `09_CEBC`、`10_CEBC` 与 `11_RNML`、`12_RNML` 硬阻断；`05–08` 已内置 `if FINAL_TEST:` 逻辑。
2. **Holm $p$ 值表述**：v2 核心及 RNML 对比均写 $p_{\text{Holm}} = 1.0$；全 78 项总括须严谨写 $p_{\text{Holm}} \ge 0.876$（77/78 为 `1.0`）。
3. **Cell 0 缺失 `**References.**` 行**：`01_SetFit`、`02_SetFit` 与 `08_PiSSA_clinc150` 均缺失，须一并补齐。
4. **`main.tex` `\todo` 计数**：共 26 处占位符 + L6 的 1 处 `\newcommand{\todo}` 定义。
5. **总体积**：12 本 `.ipynb` 未压缩共 `70.82 MB`（`11_RNML` 18.77 MB、`12_RNML` 43.59 MB）。

### 4.2 重构后的 8.00 页正文篇幅配额（弃用 `main.tex` L18 原配额）
- **Title + Abstract + Section I (Introduction)**: `0.95p`
- **Section II (Related Work and Research Gap)**: `1.00p`
- **Section III (Proposed Method)**: `1.80p`
- **Section IV (Datasets and Experimental Setup)**: `1.25p`
- **Section V (Results, Error Analysis and Discussion)**: `2.40p`
- **Section VI (Conclusion)**: `0.40p`
- **AI Usage Declaration (unnumbered)**: `0.20p`
- **合计**：精确 `8.00p`（不含 References 与 12 页 Appendices A–L；严禁修改 `IEEEtran` conference A4 默认字体/页边距/行距）。

---

## 5. 合并去重分级问题矩阵（17 项：6 P0 / 7 P1 / 4 P2）

### 【P0 — 必须修复 / 阻塞提交与发表成立】

1. **P0-1 官方 Held-out Test 缺失、`09–12` 硬阻断 Test，与 `main.tex` Table II 标题冲突**  
   - 位置：`Final_Notebook_Audit.md` L13；`09/10_CEBC` C7:L8–9；`11/12_RNML` C2:L146, C8:L267；`main.tex` L72。  
   - 动作：解锁 `09–12` 受 `FINAL_TEST=True` 保护的只读 Test 分支，冻结超参后严格一次性跑完 12 本 Official Test，严格区分 Validation（开发/消融）与 Official Test（Table II 主表）。
2. **P0-2 论文正文、数值表与矢量图处于 0% 骨架状态**  
   - 位置：`main.tex` L5–136（26 处 `\todo{}`、Table I `TBD`、Table II `--`）；`figures/` 仅含 `FIGURE_PLAN.txt`。  
   - 动作：按 8.00 页配额完成全文，生成矢量 `fig01`–`fig03` + 12 页附录证据，清零所有占位宏与标记。
3. **P0-3 Task 3（30%）核心贡献与全量池零/微负结果的叙事断裂**  
   - 位置：`RNML_v2_Experiment_Report.md` L22–29, L121–128（全 78 项 $p_{\text{Holm}}\ge 0.876$）。  
   - 动作：先在 Phase 1 跑 Tier 1-1 Few-Shot 与 Tier 1-2 RNML v2 机制修复消融，再依据 Official Test 冻结结果定调主线（“情境边界改进型”或“受控机制诊断型”）。
4. **P0-4 `references.bib` 严重缺失 3/5 基线原论文及全部骨干/软件/代码/数据引用**  
   - 位置：`references.bib` L1–39。  
   - 动作：补全 SetFit (Tunstall et al., 2022)、FastFit (Yehudai & Bandel, NAACL 2024)、CEBC (Mesgar et al., EACL 2023)、RoBERTa、BERT、SBERT/MiniLM、Transformers、PEFT、scikit-learn、PyTorch/Datasets 及全部代码/数据集源；修正 `larson2019`（`1311--1316`）与 `meng2024`。
5. **P0-5 附录脚手架（14 页 + 旧编号 `14/15`）与 12 页 1-to-1 方案冲突，及 ZIP 命名/体积（70.82 MB）未对齐**  
   - 位置：`main.tex` L46, L123–136；`FIGURE_PLAN.txt` L7–8；`notebooks/*.ipynb`。  
   - 动作：改为 Appendices A–L（12 页跨栏版面）；ZIP 打包纯 12 本 `Name_ID_MethodName_DatasetName.ipynb`（0 禁止文件），验证 `locate_notebook()` 与 Moodle 体积上限，顶栏注明 `reproduce`/`INSTALL_MISSING=True` 用法。
6. **P0-6 AI 政策文本冲突（PDF Amber vs Green）+ 3 套环境漂移风险**  
   - 位置：`Issue Sheet` p.1；`main.tex` L107；`03/04_FastFit` C2 输出 `Documents\ChatGPT\...`；`01/02_SetFit` (`transformers 5.20.2`) vs `NLP_CW1` (`4.44.2`)。  
   - 动作：留存课程组改 Green 凭证、重写透明 `AI Usage Declaration`、迁移 FastFit venv 路径、SetFit 锁定环境回归核验后在 Section IV-C 透明披露三套环境。

### 【P1 — 高影响力 / 冲击 >80 分与发表级杠杆】

- **P1-1 跨基线六大混杂因素、单 Seed 不对称与缺 `roberta-base` Full-FT 上界**：PiSSA 补 2 seed（~19m）+ 新增 Full-FT RoBERTa 3-seed（~35–40m），CEBC 透明声明 14.1h 单 Seed 约束。
- **P1-2 全量池饱和掩盖差异，缺 Few-Shot 与第二骨干泛化**：补 5/10-shot 多方法 3-seed（30–60m）+ 第二骨干 `bert-base-uncased` 或 `deberta-v3-base` 3-seed（45–60m）。
- **P1-3 RNML v2 内部失效机理修复与超参聚焦消融**：扫描 $\lambda_p \in \{0.01,0.1,0.5\}$、`<s>` vs `mean` 对齐 + 类间近邻原型推远、OOF 边频次过滤（$\ge 2/3$）、$\lambda_m \in \{0.05,0.1,0.25\}$。
- **P1-4 86 条五方法共错 + RNML 翻转样本人工四分类审核**：完成 `research.txt` L51–53 与 `RNML_Representation_Diagnostic` C7 的四分类人工编码，正文附代表例表并披露选择偏差。
- **P1-5 Section III 数学公式、4 处源码边界与原创归属表**：逐行对齐源码（含 `1/B` 空行分母、OOF 升序 ID 破平局、`hidden_states[-1]` masked mean、未乘 `0.01` 的报表 `prototype_loss`），配 Adopted vs. Original 对照表、`fig01` 与 `Algorithm 1`。
- **P1-6 8 页篇幅重构与 Section II 批判性综述框架**：Section V 扩至 `2.40p`；Section II 按三大方法张力横向综合，限定 `malpani2026` 为多 Seed PEFT 评测方法论参考。
- **P1-7 Notebook 内核标注与过时 `README.md` 清理**：校正 `01–04` C0 内核说明；禁止误抄 `README.md` L8 的 `batch_size=64`。

### 【P2 — 写作规范、统计细节与呈现抛光】

- **P2-1** 全文统一 UK English 拼写；清理 `03/04_FastFit` C0 中文字符及 `01/02/08` C0 缺失的 `References` 行。
- **P2-2** `11/12_RNML` C20 统一为 `10,000` 次 bootstrap（解决 v1 10,000 vs v2 2,000 不一致），附注全 39 项联合 Holm 稳健性结果。
- **P2-3** 统一 `.bib` 格式（`casanueva2020` `Tem\v{c}inas`、`hu2022`、`sun2026`、`grote2026`）；为 `01–04` 补记参数量；效率表结合 optimizer steps、VRAM 与墙钟时间并注明热降频（349–962s）；矢量图缩至单/双栏后字号 $\ge 8\text{ pt}$。
- **P2-4** 提交前确认姓名/学号四处一致、ZIP 纯 12 本 `.ipynb`、全文检出 `TODO`/`TBD`/`--`/`pending` = 0。

---

## 6. 发表级实验补充路线图（RTX 5060 Laptop 8 GB 实测算力预估）

> 所有实验在本地 RTX 5060 Laptop GPU **严格单任务串行**执行；因禁用 checkpoint，Official Test 需原位重训并在内存中一次完成 Val + Test 推理。

| 级别 | 编号与实验内容 | 科学目的 | 预计 GPU 耗时 | 峰值 VRAM |
|---|---|---|---:|---:|
| **Tier 0 (必做)** | **T0-1** 12 本全覆盖冻结 Official Test（分三批：`05–08`+`11–12` ~1.7h → `01–04` ~1.8h → 隔夜 `09–10` CEBC ~14.6h） | 消除 Validation 复用偏倚，支撑 Table II | **~18.1 h**（非 CEBC ~3.5h） | ≤ 6.50 GiB |
| **Tier 0 (必做)** | **T0-2** PiSSA 补 2 seed（~19m）+ `roberta-base` Full-FT CE 3-seed（~35–40m） | 消除同骨干单 seed 偶然性并给全参上界 | **~1.0 h** | ≤ 3.5 GiB |
| **Tier 0 (必做)** | **T0-3** 86 条五方法共错 + ≥20 条 RNML 翻转样本人工四分类审核 | 支撑 Section V-C 定性案例与歧义界定 | **0 GPU**（人工 2–4h） | — |
| **Tier 1 (强烈推荐)** | **T1-1** 5-shot & 10-shot 低资源受控实验（B77 & C150, 3 seeds, 对比 6 方法） | 检验全量饱和假说与低资源有效边界 | **~30–60 min** | ≤ 3.5 GiB |
| **Tier 1 (强烈推荐)** | **T1-2** RNML v2 机理修复与敏感性消融（$\lambda_p$, `<s>` vs `mean`, 原型推远, OOF 频次过滤, $\lambda_m$） | 区分思想问题 vs 超参/实现瓶颈 | **~20–45 min** | ≤ 2.0 GiB |
| **Tier 1 (强烈推荐)** | **T1-3** 第二骨干泛化验证（`bert-base-uncased` 或 `deberta-v3-base`, LoRA vs v1 vs v2, 3 seeds） | 解除对单一 `roberta-base` 的结论绑定 | **~45–60 min** | ≤ 2.5 GiB |
| **Tier 2 (可选加分)** | **T2-1** 概率校准（ECE/NLL）与 CLINC150 `oos_test` 1,000 条拒识 AUROC/FPR95 | 检验置信度校准与开集拒识边界 | **< 30 s**（复用 T0-1 内存） | — |
| **Tier 2 (可选加分)** | **T2-2** 训练后表征几何诊断复验（补齐 `NOT RUN` trained-state 探针） | 验证训练后各向异性与局部线/质心间隔 | **< 2 min**（复用 T0-1 内存） | — |
| **Tier 2 (可选加分)** | **T2-3** SetFit / FastFit 补 3-seed 与 LoRA Rank 敏感性（$r\in\{8,16,32\}$） | 完善全表方差与 rank 瓶颈验证 | **0.5–3.5 h**（按需） | ≤ 6.5 GiB |

---

## 7. 分阶段实施与客观验收计划（Phase 1 → Phase 4）

### Phase 1：代码解锁、机制/Few-Shot 聚焦消融与研究主线冻结（预计 1–2 天）
- **任务**：
  1. 修改 `09/10_CEBC` 与 `11/12_RNML`，增加受 `FINAL_TEST=True` 保护的只读 Test 评估分支（默认保持 `False`）；修复 `01–04/08` C0 内核说明/引用/中文标点；`01–04` 补打印参数量；`11/12` C20 统一 `10,000` bootstrap draws。
  2. 在锁定环境下完成 `01/02_SetFit` Seed 42 Validation 回归核验。
  3. 仅在 Pool/Validation 上运行 **T1-1（5/10-shot）** 与 **T1-2（RNML v2 机理修复消融）**（严禁触碰 Official Test）。
  4. 完成 **T0-3（86 条共错 + ≥20 条 RNML 翻转样本人工四分类审核）**。
  5. **阶段闸门**：冻结最终 RNML 配置与论文核心叙事（诊断型 vs 情境改进型）。
- **验收标准**：
  - [ ] `09–12` 通过 `FINAL_TEST=True` CPU/合成路径单测，无 `ValueError` 阻断且不破坏 Pool-only 隔离断言。
  - [ ] 人工审核表覆盖全部 86 条共错 + ≥20 条 RNML 翻转例，四分类编码完整，无越界断言。
  - [ ] 核心 RQ、最终方法配置与超参书面冻结。

### Phase 2：冻结配置下一次性 Official Test 与补充基线执行（预计 2 天，含 1 次隔夜 CEBC）
- **任务**：
  1. 严格串行独占 GPU 执行 **T0-1**（全部 12 本一次性 Official Test：`05–08` & `11–12` → `01–04` → 隔夜 `09–10` CEBC；`03/04_FastFit` 迁至无 `ChatGPT` 字样的常规 venv 路径）。
  2. 执行 **T0-2**（PiSSA 补 2 seed + `roberta-base` Full-FT 3-seed）与 **T1-3**（第二骨干 3-seed），并在 Test 推理内存期顺带采集 **T2-1（ECE/OOS logits）与 T2-2（训练后几何特征）**。
  3. 用独立复算脚本校验全部 Official Test 与 Validation 指标（误差 `0.0e+00`），冻结“唯一真相源数字表”。
- **验收标准**：
  - [ ] 12 本提交 Notebook 均保留完整顶到底执行输出（Val + Official Test、资源日志、参数量、环境版本），无 `Documents\ChatGPT` 敏感路径。
  - [ ] 复算脚本确认全部 Accuracy、Macro-F1、Bootstrap CI（10,000 次）及 Holm 校正 $p$ 值误差为 `0.0e+00`。
  - [ ] Official Test 严格仅运行一次，无基于 Test 结果的反向调参。

### Phase 3：IEEE 8.00 页论文撰写、参考文献补全、矢量图与 12 页附录生成（预计 3–4 天）
- **任务**：
  1. 补齐并规范 `references.bib`（SetFit, FastFit, CEBC, RoBERTa, BERT, SBERT/MiniLM, Transformers, PEFT, scikit-learn, PyTorch/Datasets 及全部代码/数据集源；修正 `larson2019`/`meng2024`/`sun2026`/`hu2022`/`casanueva2020`/`grote2026`）。
  2. 按第 4.2 节 `8.00p` 配额用 UK Postgraduate Academic English 撰写 Sections I–VI + `AI Usage Declaration`（按更新后 Green 政策撰写，删除 `Amber rules`）。Section III 逐行对齐源码并含归属对照表、`fig01_rnml_pipeline.pdf` 与 `Algorithm 1`；Section V 完整保留 Official Test 主表、消融与 `fig02_ablation.pdf`、人工错例表与 `fig03_confusion.pdf`、效率权衡与机制讨论。
  3. 将 `main.tex` 附录精简重构为 **Appendices A–L（精确 12 页，跨栏可读）**，1-to-1 对应 12 本 Notebook。
- **验收标准**：
  - [ ] 官方 `IEEEtran` conference A4 默认参数编译（0 篡改）：**正文含 AI Usage Declaration 精确 $\le 8.00$ 页**，References 紧随其后，Appendices A–L 精确 **12 页**，`0` LaTeX 错误、`0` 未定义引用 `[?]`。
  - [ ] 全文检索 `\todo`、`TODO`、`TBD`、`--`、`pending`、`notebooks 14/15`、`Amber rules` 返回 **0 处**。
  - [ ] 全文/图表/伪代码严格符合 UK English；`fig01`–`fig03` 及附录图字号 $\ge 8\text{ pt}$、清晰无遮挡、零编造数值。

### Phase 4：最终一致性审计与 Moodle 交付打包（预计 0.5 天）
- **任务**：
  1. 由用户填入 `main.tex` L9 姓名与学号，编译导出 `Name_ID.pdf`。
  2. 将 12 本最终已执行 Notebook 重命名为 `Name_ID_MethodName_DatasetName.ipynb`，隔离目录验证 `locate_notebook()`，仅打包此 12 个 `.ipynb` 至 `Name_ID_source.zip`（0 禁止文件）。
  3. 检查 ZIP 压缩体积远低于 Moodle 上限，并在 JupyterLab 实测最重文件（`RNML_clinc150`）可正常打开（必要时精简冗余流日志但保留全部可复算核心输出）。
- **验收标准**：
  - [ ] 论文每个数值均可 100% 溯源至对应 `Name_ID_*.ipynb` 真实输出及对应 Appendix 页面。
  - [ ] `Name_ID.pdf` 与 `Name_ID_source.zip` 命名一致，ZIP 解压根目录恰有 12 个 `.ipynb` 文件、0 个禁止文件，全部通过 `nbformat` 校验且顶栏明确标明一键复现开关。
