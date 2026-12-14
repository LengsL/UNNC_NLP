# UNNC COMP4153 CW1 — Phase 5 高精度审稿人意见修订与跨设备交接计划

> **用途**：台式机 → 笔记本跨设备 Git 无损交接文档（接续已完成并冻结的 Phase 1–4 成果）。请在新设备上拉取最新代码并直接阅读本文档，即可在**零 GPU 重训**前提下完成全部审稿人意见修订、图表重绘、PDF 视觉终检与最终提交打包。  
> **生成日期**：2026-12-14  
> **提交截止**：2026-12-18 15:00（Moodle）  
> **当前状态**：Phase 1–4 核心实验、12 本 Official Test Notebook、20 页初版 `main.pdf` 均已跑通并推送至 Git；**本阶段（Phase 5）无需重跑任何 GPU 训练**，全部修订均为纯 CPU 核验、脚本修正、矢量图重绘、论文深度改写与合规打包。

---

## 1. 笔记本新会话启动说明（Laptop Quick-Start）

1. **拉取最新代码**：
   ```powershell
   git pull origin main
   ```
2. **新会话开局指令**（复制到笔记本新 Antigravity 会话）：
   > 请完整阅读 `CW/COMP4153_CW1/Analysis/Phase5_Reviewer_Revision_Plan.md`，严格按 **Phase 5（Step 5.1 → Step 5.6）** 逐条完成全部 P0/P1/P2 审稿人修订与可视化自检。所有实验数据已冻结在仓库中，禁止擅自重跑 Official Test。完成后将编译出的 `main.pdf` 关键页转为 PNG 做视觉检查，确认零文字重叠后再汇报结果。
3. **跨设备体积说明**：
   - 为满足 GitHub 单文件 `< 100 MB` 上限，推送前已对 `11_RNML_banking77.ipynb`（`62.28 → 45.18 MiB`）与 `12_RNML_clinc150.ipynb`（`118.58 → 84.68 MiB`）执行了 **100% 无损紧凑 JSON 序列化**（未删除任何 cell 或 output，已通过 `nbformat.validate` 与 `verify_phase2_truth.py` `0.000e+00` 复验）。
4. **交付隔离红线（继续严格执行）**：
   - `CW/COMP4153_CW1/Analysis/` 仅作研发与交接留档，**严禁打入最终 Moodle 提交的 `Name_ID_source.zip`**。
   - `Name_ID_source.zip` 根目录**只能包含 12 个重命名后的 `.ipynb` 文件**（`Name_ID_MethodName_DatasetName.ipynb`），0 个禁止文件（无 `.py`、数据集、模型权重、缓存、`README.md`、`requirements.txt`、`environment.yml`）。

---

## 2. 当前项目基线快照（Phase 1–4 已完成事实）

- **硬件与环境**：RTX 4070 12 GB 单卡串行完成全部 Phase 1–2 实验（3 套隔离环境：`NLP_CW1`、`cw1_setfit`、`cw1_fastfit`）。
- **核心真相源资产地图**：
  - 12 本已执行 Official Test Notebook：`CW/COMP4153_CW1/notebooks/01–12_*.ipynb`
  - Phase 1 总结与数据：`CW/COMP4153_CW1/Analysis/phase1_experiments/`（`Phase1_Summary_Report.md`, `t1_1_results.json`, `t1_2_results.json`, `manual_error_audit.json`, `setfit_regression.json`）
  - Phase 2 总结与数据：`CW/COMP4153_CW1/Analysis/phase2_experiments/`（`Phase2_Single_Source_of_Truth.json/.md`, `t0_2_t2_results.json`, `t1_3_bert_results.json`, `t1_3_bert_converged_results.json`, `t0_1_execution_log.json`, `verify_phase2_truth.py`, `generate_paper_figures.py`, `final_audit_phase4.py`）
  - 论文与图表：`CW/RNML_IEEE_Outline/RNML_IEEE_Outline/`（`main.tex`, `references.bib`, `main.pdf`, `figures/fig01–03.pdf`, `figures/app01–12.pdf`）
- **当前版面余量**：初版 `main.pdf` 共 20 页——正文含 `AI Usage Declaration` 结束于第 7 页右栏顶部（约 **6.55 页 ≤ 8.00 页上限**），References 占第 7–8 页，Appendices A–L 精确占第 9–20 页（12 页）。**正文尚有约 1.45 页可用空间**，足以容纳本计划全部 P0/P1 深度修订而不超 8 页。

---

## 3. 高精度审稿人意见修订矩阵（共 12 项：5 P0 / 3 P1 / 4 P2）

> 以下全部缺陷均由人工逐页肉眼检查 `main.pdf` 全部 20 页截图 + 逐行核对 `verify_phase2_truth.py`、`generate_paper_figures.py`、`notebook_resource_table.json` 与 `notebooks/01–12` 原始输出一手定位，**现有 `final_audit_phase4.py` 未能捕获这些问题**。

---

### 【P0 — 致命硬伤：事实错误、算术矛盾、视觉遮挡（必须 100% 修复）】

#### R-P0-1：修复 `verify_phase2_truth.py` 中 PiSSA Seed 42 被 FP16 脚本静默覆盖的数据源冲突
- **精确定位**：`CW/COMP4153_CW1/Analysis/phase2_experiments/verify_phase2_truth.py` L207–226。
- **根因证据**：
  - 提交的 Notebook `07_PiSSA_banking77.ipynb`（FP32）实测 Test Acc = **`89.64%`**（Macro-F1 `89.65%`, `319` errors），`08_PiSSA_clinc150.ipynb`（FP32）实测 Test Acc = **`94.71%`**（Macro-F1 `94.66%`, `238` errors）。
  - 但 `run_t0_2_and_t2.py` 以 **FP16** 跑了 PiSSA 3 seeds（B77 s42=`89.87%`/312 err, s123=`89.29%`, s456=`89.77%`；C150 s42=`94.82%`/233 err, s123=`94.67%`, s456=`95.04%`）。
  - `verify_phase2_truth.py` L213 直接执行 `official_test[ds].setdefault(m, {})[s] = ...`，**静默覆盖了 Notebook 的 FP32 Seed 42**，导致 `Phase2_Single_Source_of_Truth.json` 的 Seed-42 配对差值（`-0.26` / `-0.33`）与提交的 `07/08_PiSSA` Notebook（`-0.49` / `-0.44`）不一致。
- **精确修改指令**：
  1. 在 `verify_phase2_truth.py` 中将提交 Notebook 的 FP32 结果与 `t0_2_t2_results.json` 的 FP16 补充实验**分离命名**（如 `pissa` 保留自 `07/08_PiSSA` FP32 s42；`pissa_3seed_fp16` 保留自 `t0_2_t2_results.json` FP16 3-seed，绝不互相覆盖）。
  2. 重新运行 `verify_phase2_truth.py`，生成修订版 `Phase2_Single_Source_of_Truth.json` 与 `.md`，保证 `07/08_PiSSA` Notebook 逐样本复算差值严格为 `0.000e+00`。
  3. 在论文 Table III 与 Appendix G/H 透明标注：`07/08_PiSSA` 单 seed 为 FP32（`89.64%` / `94.71%`），T0-2 3-seed 补充稳健性检验为统一 FP16（`89.64 ± 0.31%` / `94.84 ± 0.19%`），严禁混拼 FP32 s42 与 FP16 s123/456。
- **验收标准**：`Phase2_Single_Source_of_Truth.json` 中 `pissa` s42 与 `07/08_PiSSA` 输出完全一致（`319` / `238` errors），且 `pissa_3seed_fp16` 独立存储、无静默覆盖。

---

#### R-P0-2：消除 Table III 与正文 Section V-A 的“表面算术矛盾”，统一显著性与加粗规范
- **精确定位**：`CW/RNML_IEEE_Outline/RNML_IEEE_Outline/main.tex` L152–179（Table III 与 Section V-A 第 1 段）。
- **根因证据**：
  - Table III 中 `Standard LoRA` 行展示的是 3-seed 均值（`89.92%` / `95.01%`），但单 seed 基线（CEBC/SetFit/FastFit）的 $\Delta_{\text{LoRA}}$ 是拿 **Seed 42 LoRA（`90.13%` / `95.16%`）** 做差得到的，导致审稿人心算 `89.12 - 89.92 = -0.80 ≠ -1.01`、`94.09 - 95.01 = -0.92 ≠ -1.07`。
  - L177 正文直接写出算术错误句：*"Standard LoRA (89.92% BANKING77 / 95.01% CLINC150) exceeds FastFit by +1.01 / +1.07 pp, SetFit by +2.34 / +1.69 pp..."*。
  - Table III L169 给 `RNML v2` 同时加粗两列（但 CLINC150 上 `RNML v1` `95.08%` > `RNML v2` `95.04%`），且 B77 `RNML v2` 格内破例写 `$p_{\text{raw}}=0.0095$` 而把 `$p_{\text{Holm}}=0.0573$` 藏入脚注，而其余行全部列 `$p_{\text{Holm}}$`。
- **精确修改指令**：
  1. 将 Table III 清晰分为两个块（用 `\midrule` 分隔）：
     - **Block A — Single-Seed Baselines (Seed 42, vs. Matched `05/06_LoRA` s42 Ref)**：列出 `CEBC`, `SetFit`, `FastFit`, `PiSSA (NB s42, FP32)`, `Standard LoRA (NB s42 ref: 90.13% / 95.16%)`，全部 $\Delta_{\text{LoRA}}$ [95% CI] 严格等于该行 Acc 减去 `90.13%` / `95.16%`。
     - **Block B — 3-Seed Controlled PEFT & Full-FT (Seeds 42/123/456, vs. 3-Seed `standard_lora` Ref)**：列出 `PiSSA (T0-2 FP16)`, `Standard LoRA (ref: 89.92±0.21% / 95.01±0.12%)`, `Standard Margin (ctrl: 90.25±0.18% / 95.11±0.19%)`, `RNML v1`, `RNML v2`, 以及分隔行 `Full-FT CE (3-ep FP16 ref: 91.50±0.15% / 96.10±0.12%)`。
  2. 统一显著性展示：Block B 全部 $\Delta_{\text{LoRA}}$ 格内均主显 $p_{\text{Holm}}$；BANKING77 `RNML v2` 诚实写 `$+0.25$ ($p_{\text{Holm}}{=}0.057$, $p_{\text{raw}}{=}0.0095$)`。
  3. 统一加粗规则：仅加粗每个数据集块内**真实最高分**（不再错误加粗低于 `RNML v1` 与 `Standard Margin` 的 CLINC150 `RNML v2`）。
  4. 同步修改 Section V-A 第 1 段正文，确保正文每个差值与 Table III 逐位闭合。
- **验收标准**：表内任意非参照行 `Acc - Ref_Acc` 与 $\Delta_{\text{LoRA}}$ 误差 $\le 0.01\text{ pp}$；正文无混用 3-seed 均值与 s42 差值的句子。

---

#### R-P0-3：修复 Appendix A/B/C/F/G 全部事实错误，彻底重构 `extract_notebook_resources()`
- **精确定位**：
  - `CW/COMP4153_CW1/Analysis/phase2_experiments/generate_paper_figures.py` L55–171
  - `CW/RNML_IEEE_Outline/RNML_IEEE_Outline/main.tex` L316–339
- **根因证据**：`generate_paper_figures.py` 的 `parse_html_kv_or_wide()` 把同一 Notebook 内多张不同排序的 DataFrame 的首行键值覆写到同一个扁平 `scalars` 字典中，导致文字直接错配：
  - **Appendix A (`01_SetFit_banking77`)**：错写 `card_arrival vs. card_delivery_estimate` → 真实 Top-3 为 `virtual_card_not_working -> get_disposable_virtual_card` (16)、`virtual_card_not_working -> getting_virtual_card` (14)、`unable_to_verify_identity -> why_verify_identity` (13)。
  - **Appendix B (`02_SetFit_clinc150`)**：错写 `translate/change_language` → 真实 Top-3 为 `calendar -> calendar_update` (8)、`change_ai_name -> change_user_name` (8)、`transactions -> spending_history` (7)。
  - **Appendix C (`03_FastFit_banking77`)**：**严重事实错误**——错写 *"card-arrival pairs account for 26 errors on Test"* → 真实 **26 errors 是 `verify_my_identity -> why_verify_identity`**，`virtual_card_not_working -> get_disposable_virtual_card` 为 13 errors，而 `card_delivery_estimate <-> card_arrival` 双向合计为 `6 + 5 = 11` errors！
  - **Appendix F (`06_LoRA_clinc150`)**：错写 `pto_balance/pto_used` → 真实 Top-3 为 `calendar -> calendar_update` (10)、`redeem_rewards -> rewards_balance` (7)、`apr -> interest_rate` (5)。
  - **Appendix G (`07_PiSSA_banking77`)**：错写 `Validation Macro-F1 87.58%` → Notebook 真实值为 **`87.29%`**（`0.872941`）。
- **精确修改指令**：
  1. 重写 `extract_notebook_resources()`：从每本 Notebook 的 `val_payloads` 与 `test_payloads` 逐样本记录中**程序化精确计算** `val_acc`, `val_f1`, `val_errors`, `test_acc`, `test_f1`, `test_errors`, `top_confusions`（完整类名称 + 计数）, `lowest_f1_classes`, 以及抽取 `2–3` 条真实代表性 Test 错例（`source_id`, `text`, `true_intent`, `predicted_intent`），输出到结构化 JSON（例如 `appendix_verified_facts.json`）。
  2. **所有 12 页 Appendix A–L 的定量数字与 Top 混淆对描述必须 100% 对照 `appendix_verified_facts.json` 生成/校验**，彻底消灭手写或错抓偏差。
- **验收标准**：全部 12 页 Appendix 的 Val/Test Acc、Macro-F1、error count 与文字提及的 Top 混淆对均与各 Notebook 真实 `records` 100% 匹配（由升级版审计脚本自动校验）。

---

#### R-P0-4：重绘 4 组存在视觉遮挡/截断的矢量图（`fig01`, `fig02`, `app01–12`）
- **精确定位**：`CW/COMP4153_CW1/Analysis/phase2_experiments/generate_paper_figures.py` L174–320, L413–498。
- **肉眼排查出的具体视觉缺陷与修改指令**：
  1. **`fig01_rnml_pipeline.pdf`（第 3 页）**：
     - 缺陷：`Pool texts`、`logits z`、`L = CE + 0.1 L_mar` 多处穿框压线；使用未渲染的原始 ASCII 符号（`m_{y,k}`, `d_k`, `h[-1]`, `L_mar`, `L_proto`）；且 `m_{y,k} = max_k(...)` 记号下标有误（`k` 已被 `max_k` 绑定）。
     - 修复：适度拉宽画布至 `figsize=(7.4, 2.55)`，增大各模块横向间距使箭头标签完全处于空白区不碰任何边框；框内公式全部使用 matplotlib mathtext（`$\delta_k$`, `$\lambda_m=0.10$`, `$\lambda_p=0.01$`, `$\mathbf{h}_{-1}$`, `$\mathcal{L}_{\mathrm{CE}} + 0.10\,\mathcal{L}_{\mathrm{mar}} + 0.01\,\mathcal{L}_{\mathrm{proto}}$`）；修正 margin 表达式为 `$m_i = \max(0, \max_k(z_{i,G_{y_i,k}}+\delta_k)-z_{i,y_i})$`。
  2. **`fig02_ablation.pdf`（第 5 页）**：
     - 缺陷：(a) `+0.96**`、`+0.63**` 标签直接撞入绿色 FastFit 柱子；(b) B77 的 LoRA/PiSSA/RNML v1/v2 散点挤在一起且文字重叠，图例只列 `C150:` 未说明空心/实心对应 B77/C150。
     - 修复：(a) 改用 `ax1.annotate(..., xytext=(...), arrowprops=...)` 或微调偏移/缩小标签水平占位并提高纵轴上限，确保所有数字标签 100% 位于白色空白处；(b) 在图例中明确标注 `Hollow = BANKING77, Filled = CLINC150`，并为右上/右下 PEFT 聚集区添加清晰的引导标注或局部放大子框（inset axes），确保无任何点标与文字互相遮盖。
  3. **`app11.pdf` & `app12.pdf`（第 19–20 页，最严重视觉 Bug）**：
     - 缺陷：左图 `generate_paper_figures.py` L457 写 `ax1.text(m + 0.05, yp, ...)`，导致 9 行百分比文字全部压在 `±sd` 误差棒上，无法辨认。
     - 修复：改为 `ax1.text(m + sd + 0.04, yp, f"{m:.2f}%", ...)`（把标签放到误差棒右端点之外！），并把 `xmax` 设为 `max(m + sd for m, sd in zip(means, sds)) + 0.45`，同时微调 `xmin` 让柱体比例舒展清晰。
  4. **`app01.pdf`–`app12.pdf` 统一可读性升级**：
     - 缺陷：当前直接 `[:22]` / `[:17]` 硬截断产生 `virtual_card_not_worki`、`unable_to_verify_ident`、`beneficiary_not_allowe` 等难看残词。
     - 修复：写一个语义友好的智能缩写函数（例如超长标签保留前段 + `…` 或清晰缩短固定高频词 `payment→pmt`, `transfer→xfer`, `delivery→deliv`, `virtual→virt`, `disposable→disp`），且适当加宽 `figsize=(7.4, 2.85)` 保证在单栏附录页中字号 $\ge 8\text{ pt}$、清晰锐利。
- **验收标准**：重新生成全部 15 张 PDF 图，重新编译 `main.pdf` 后，将第 3、5、6、9、11、19、20 页导出为 PNG 肉眼确认**零文字压线、零碰撞、零误差棒遮挡**。

---

#### R-P0-5：修复 Table II 去重计数、Table IV 表题与缺行、`references.bib` 作者拼写错误
- **精确定位**：
  - `main.tex` L125, L135（Table II）
  - `main.tex` L183, L197–202（Table IV）
  - `references.bib` L1–3, L30
- **精确修改指令**：
  1. **Table II 算术闭合**：先从 `05_LoRA_banking77.ipynb` 和 `06_LoRA_clinc150.ipynb` 的协议审计输出确认原始 train 精确行数与全部被剔除行分类（BANKING77：原始 10,003 − 7 跨划分重叠 = 9,996 → 8,996 Pool + 1,000 Val；CLINC150：原始 15,000 − 5 剔除行 = 14,995 Pool，其中 3 条跨划分精确匹配 + 2 条冲突/重复行——务必先跑一行 Python 从 `06_LoRA_clinc150.ipynb` 核实这 5 条的准确定义再写进表注与正文 L125！）。
  2. **Table IV 修正**：
     - 表题改为：*`Controlled Regime-Boundary Studies: Few-Shot Validation (5/10-Shot, 3 Seeds), Full-Pool Mechanism Sweep (Validation), and Second Backbone Official Test (\texttt{bert-base-uncased}).`*
     - 在 `10-Shot Validation` 块补回已跑完的 **`RNML v1`** 行（来源：`t1_1_results.json` / `Phase1_Summary_Report.md` L98, L110：BANKING77 `78.47 ± 1.75%`, `-0.03`；CLINC150 `88.19 ± 1.04%`, `+0.42†` [Holm $p=0.0052$]）。
  3. **`references.bib` 修正**：
     - L30 `author={Casanueva, I\~nigo ...}` → 改为 `author={Casanueva, I{\~n}igo ...}`（确保 IEEEtran 渲染为 `I. Casanueva` 而非 `I. n. Casanueva`）。
     - 删除 L1–3 遗留的 `% Starter bibliography... % Verify metadata...` 模板注释。
     - 顺手检查 [CW/reference/](file:///D:/study/UNNC/PHD/Grade1/NLP/UNNC_NLP/CW/reference/) 中对应 PDF 的元数据与 `references.bib` 是否逐项一致。

---

### 【P1 — 顶会级审稿人核心学术质疑（冲 >80 分与发表级的关键杠杆）】

#### R-P1-1：正面拆解 `standard_margin_control` 消融反噬，加固“Regime-Boundary”核心立论
- **审稿人质疑焦点**：在 `Phase2_Single_Source_of_Truth.md` 9 条件 Official Test 矩阵中，不建任何邻居图、不跑 OOF、不加原型的通用 `standard_margin_control` 取得 **`90.25 ± 0.18%`**（B77）和 **`95.11 ± 0.19%`**（C150），在双数据集上都微幅高于 `task_margin_only`（`90.21% / 95.04%`）、`rnml_v2`（`90.17% / 95.04%`）和 `rnml_v1`（`90.15% / 95.08%`）。当前正文仅在 L179 一笔带过，没有给出科学解释。
- **精确修改指令**（利用正文剩余 ~1.45 页余量）：
  1. 在 Table III（Block B）或 Section V-A 中显式纳入 `standard_margin_control`（以及 `task_margin_only`、`random_control` 的关键对照数字），不藏数据。
  2. 在 Section V-A / V-B 增加一段精炼而深刻的机制分析：
     - **Full-Pool 结论诚实归因**：在 BANKING77 Official Test 上，所有带合理 margin 的变体（`90.09%–90.25%`）均一致优于 `standard_lora`（`89.92%`）和 `random_control`（`89.99%`），但 `standard_margin_control`（`90.25%`）已能捕获绝大部分边界收益，且加 EMA prototype 后反而略降 `0.04 pp`（`task_margin_only 90.21% → rnml_v2 90.17%`），说明**在样本充足的 full-pool 条件下，分类头本身已能通过动态 top-1 hard-negative logit 定位最危险竞争类，静态 OOF 图和原型约束的边际信息增益趋近于零**。
     - **与 Low-Resource / Under-Converged 的结构互补**：反之，在 5/10-shot CLINC150（每类仅 5–10 样本）或欠收敛的 3-ep BERT-base 上，分类头尚未学稳类间边界，此时 Pool-only OOF Task Graph 与原型先验才体现出不可替代的显著统计优势（CLINC150 5/10-shot `+0.96/+0.63 pp`, Holm $p<10^{-4}$；3-ep BERT-base `+2.13/+1.07 pp`, Holm $p\le 0.0010$，均显著优于词法图 `rnml_v1`）。
  3. 同步检查 Abstract、Introduction 与 Conclusion 的措辞，确保全文口径 100% 一致、绝不过度宣称。

---

#### R-P1-2：厘清 BERT-base Converged（`91.81% / 96.28%`）超过 RoBERTa Full-FT（`91.50% / 96.10%`）的预算与精度混杂因素
- **审稿人质疑焦点**：Table IV 中 6-epoch + `lr=3e-4` + 解冻 `pooler` 的 `bert-base-uncased` LoRA（`91.81%` B77 / `96.28%` C150）竟高于 Table III 被称为 “Full-FT Upper Bound” 的 `roberta-base` Full-FT（`91.50%` / `96.10%`）；且 3-epoch Full-FT 呈现严重欠自信（B77 ECE `0.158`，均值置信度 `0.755` 远低于 `91.33%` 准确率）。
- **精确修改指令**：
  1. 在 Table III 及正文各处，将 `Full-FT CE (Upper Bd.)` 改为更严谨的 **`Full-FT CE (3-Ep Budget Ref.)`**，避免被审稿人抓“你的 Upper Bound 被你自己的 BERT LoRA 打败了”的硬伤。
  2. 在 Section V-B(c) 与 Section V-D 显式点出这一高价值发现：
     - 3-epoch `lr=2e-5` 的 RoBERTa Full-FT 与 3-epoch RoBERTa LoRA 均受限于固定 3-epoch 对比预算（`Full-FT` 的严重欠自信 `ECE=0.158` 同样佐证其处于早期收敛阶段）；延长至 6 epochs + 解冻 `pooler` 使 BERT-base LoRA 超越 3-epoch RoBERTa Full-FT，但**一旦进入充分收敛区间，RNML v1/v2 在 BERT-base 上与 RoBERTa-base 一样回落至近零差异（`+0.05 / -0.04 pp`, Holm $p=1.0$）**——从而反证近零边际效应源自收敛饱和本身，而非特定骨干缺陷。
  3. 在 Section IV-B 与 Section VI（Limitations）明确披露 **FP32（主表 12 本 Notebook）vs. FP16（补充实验 T0-2 / T1-3）** 的数值精度差异。

---

#### R-P1-3：补齐 Table VI（效率/校准/OOS/几何）缺行并统一耗时口径
- **精确定位**：`main.tex` L264–291（Table VI 与 Section V-D 第 1 段）。
- **精确修改指令**：
  1. 为 CLINC150 补回缺失的 **`CEBC`**（train `998.8 s`, VRAM `2353 MiB`）和 **`SetFit`**（train `1169.7 s`, VRAM `452 MiB`）两行，使两数据集方法行完全对称。
  2. 统一 `LoRA` 耗时说明：在表注中明确标明 `LoRA` 与 `RNML v2` 训练时间为 `11/12_RNML` 的 3-seed 均值（`167.4 s / 234.3 s`），并说明单 seed `05/06_LoRA` 实测为 `176.1 s / 285.7 s`（或改为直接填 `05/06_LoRA` 实测值与 Appendices E/F 一致，二者择一并清晰注明）。
  3. 修正 L290 缺乏表内数据支撑的 *"(and 1.6×–10× longer on mobile GPUs subject to thermal throttling)"*，改为基于本表实测 RTX 4070 推理耗时比（CEBC Test 推理 `350.9 s / 635.7 s` 约为 LoRA/RNML `7.9 s / 11.5 s` 的 **44×–55×**），数据 100% 可溯源！

---

### 【P2 — 附录质量提升、Notebook 瘦身、AI 声明与最终打包】

#### R-P2-1：充实 Appendices A–L（解决 >60% 留白 + 满足 Issue Sheet 定性输出要求）
- **定位**：`main.tex` L307–339。
- **要求对照**：`COMP4153-Coursework1 Issue Sheet.pdf` p.1 规定每页附录须展示 *"quantitative results and, where appropriate, representative qualitative outputs"*，且严格 1 页/Notebook（精确 12 页）。
- **精确修改指令**：
  - 升级 `\evidencepage` 宏：在顶部元数据摘要 + 中部双栏矢量图（`app01–12.pdf`，适度增高至 `height=0.40\textheight`）下方，增加一个紧凑的 **`Representative Official Test Error Examples`** 表格（3 行真实错例：`ID`, `Utterance` [截断至 ~85 字符], `True Intent`, `Predicted Intent`，全部由脚本自动从各 Notebook `test_payloads` 提取并转义 LaTeX 特殊字符 `_`, `&`, `%`, `$`, `#`）。
  - 严格编译校验：每页附录**绝不溢出成 2 页**（Appendices A–L 仍必须精确占据连续 12 页，总页数 `20` 页）。

#### R-P2-2：`11_RNML` & `12_RNML` 提交版瘦身可行性处理与 JupyterLab 打开实测
- **现状**：无损紧凑化后 `11_RNML` = `45.18 MiB`、`12_RNML` = `84.68 MiB`（ZIP 约 `38.3 MB`），之所以仍偏大是因为 Cell 16 保留了 `27.3 MB` 的旧历史 Validation/OOF JSON，与 Cell 18 新复现的 `57.7 MB` 重复。
- **精确修改指令**：
  1. 先在笔记本本地用 JupyterLab/VS Code 实测打开 `12_RNML_clinc150.ipynb`（84.68 MiB）的响应速度；同时检查 Moodle 课程提交页的 ZIP 体积上限（通常 50–100 MB）。
  2. 如果 84.68 MiB 打开卡顿或需要进一步压低体积：
     - **安全瘦身方案**：写脚本将 Cell 16 中已被 Cell 18 完整复现的旧历史 `rnml_origin="historical"` 大 JSON 输出精简（同时检查 Cell 16 代码中的 `read_historical_evidence`，确保在 `RUN_MODE="verify"` 下无报错，或将其改为直接验证 Cell 18 已复现的 3 OOF + 27 Val + 27 Test 记录），可将 `12_RNML` 压至 `~55 MiB`、`11_RNML` 压至 `~32 MiB`、ZIP 压至 `~26 MB`。
     - **底线红线**：任何瘦身操作后，必须重新跑通 `nbformat.validate`、`verify_phase2_truth.py`（`max_diff == 0.000e+00`）与独立目录重命名复测，绝不删减任何官方 Test / 复现 Val 核心输出。

#### R-P2-3：完善 `AI Usage Declaration` 工具点名 + 保留 Green 政策凭证
- **定位**：`main.tex` L297–298。
- **修改指令**：Issue Sheet 明确要求 *"identifying the AI tool(s) used and briefly explaining how they were used"*。在 `AI Usage Declaration` 中明确具名列出实际使用的 AI 工具（**请向用户确认具体工具名清单**，例如 Antigravity / Gemini、OpenAI Codex 等），说明依据更新后的课程 Green AI 政策使用，且学生对研究设计、实验复核与学术结论负全责。提醒用户离线留存课程组发布改 Green 政策的书面通知/邮件截图备查。

#### R-P2-4：最终交付打包与全自动+视觉双重终检（`final_audit_phase5.py`）
- **升级审计脚本**：在 `CW/COMP4153_CW1/Analysis/phase2_experiments/` 新建 `final_audit_phase5.py`，除保留 Phase 4 全部校验外，强制新增：
  1. **BibTeX 渲染检测**：解析 `main.bbl` / PDF 抽取文本，断言不存在 `I. n. Casanueva`、不存在 `?` 未知引用、0 `Overfull \hbox`。
  2. **Table III 算术闭合检测**：解析 Table III 数值，验证每一行 `Acc - Ref_Acc` 与所报 $\Delta_{\text{LoRA}}$ 误差 $\le 0.015\text{ pp}$。
  3. **Appendix 事实一致性检测**：校验 Appendices A–L 文本中的 Val/Test Acc、Macro-F1、error count 以及提及的混淆类名全部存在于 `appendix_verified_facts.json` 的真实统计中。
  4. **页数红线检测**：正文含 `AI Usage Declaration` $\le 8.00$ 页（实际建议排版饱满至 `7.3–7.9` 页），Appendices A–L 精确 12 页且页码连续无溢出。
  5. **PDF 视觉快照导出**：自动用 `pypdfium2` / `pdf2image` / `pdftoppm` 将 `main.pdf` 的关键页（第 1–8 页 + 附录抽样页 A/C/G/K/L）渲染为 PNG 存入 `Analysis/phase2_experiments/_pdf_preview/`（不入 ZIP），**逐页用视觉读图确认零重叠、零截断、零异常空白**。
- **最终提交前用户操作**：
  1. 用户提供或自行在 `main.tex` L7 填入真实 `Student Name -- Student ID`，重新编译导出 `Name_ID.pdf`。
  2. 执行打包脚本将 12 本最终 Notebook 重命名为 `Name_ID_MethodName_DatasetName.ipynb`，打包至 `Name_ID_source.zip`（校验根目录恰好 12 个 `.ipynb`、0 禁止文件、全过 `nbformat.validate`）。

---

## 4. Phase 5 推荐执行顺序（预计耗时 2–3 小时，0 GPU）

| 步骤 | 执行内容 | 对应编号 | 核心产出 |
|---|---|---|---|
| **Step 5.1** | 修复 `verify_phase2_truth.py`（分离 FP32 PiSSA NB vs FP16 T0-2 PiSSA），核实 CLINC150 剔除 5 行明细，生成 `appendix_verified_facts.json` | R-P0-1, R-P0-3, R-P0-5 | 修订版 `Phase2_Single_Source_of_Truth.json/.md`、`appendix_verified_facts.json` |
| **Step 5.2** | 重构 `generate_paper_figures.py`，重绘零碰撞 `fig01`, `fig02`, `fig03`, `app01–12` | R-P0-4 | 15 张高质量矢量 PDF |
| **Step 5.3** | 修订 `references.bib`（修复 `I{\~n}igo` 等）与 `main.tex`（Table II/III/IV/VI、正面讨论 `standard_margin_control` 与 BERT-base 6-ep 收敛边界、修复并充实 Appendices A–L、补齐 AI 工具名） | R-P0-2/3/5, R-P1-1/2/3, R-P2-1/3 | 修订版 `main.tex`, `references.bib`, `main.pdf` |
| **Step 5.4** | 运行 `final_audit_phase5.py` + 导出关键页 PNG 肉眼视觉验收（重点查 Fig. 1–3、Table III/IV/VI、App A/C/G/K/L） | R-P2-4 | 0 报错、0 撞框、0 事实偏差 |
| **Step 5.5** | 实测 JupyterLab 打开 `12_RNML_clinc150.ipynb`（按需执行安全瘦身并复验 `0.000e+00`） | R-P2-2 | 轻量可秒开的 12 本提交 Notebook |
| **Step 5.6** | 用户填入姓名/学号 → 编译导出 `Name_ID.pdf` + 打包 `Name_ID_source.zip` → 终检交付 | R-P2-4 | Moodle 最终双交付件 |
