# ResearchPilot 研究报告

> **数据来源声明**：论文元数据与摘要来自 **arXiv API**，部分 PDF 已解析为带页码的文本段落。全文解析未覆盖图表、公式和排版，证据核验也不等于人工复现，请以原文为准。

- **请求 ID**：`34eacd43f795`
- **生成时间**：2026-10-17T20:16:32+08:00
- **工作流状态**：`report_ready_with_issues`
- **证据返工次数**：1

## 1. 研究问题概述

**研究问题**：What input information does the model use?

**主题**：Model input information　**年份范围**：2021–2026

**研究目标**

- Identify the types of input information the model consumes
- Determine the data sources and features used as model inputs
- Clarify any preprocessing or representation of input information
- Assess how input information is described and documented in the literature

**约束**

- 无

## 2. 检索范围与数据来源

- **数据来源**：论文元数据与摘要来自 arXiv API（export.arxiv.org）；全文是否下载和解析以本次 fulltext_status 与证据核验范围为准。
- **候选论文数**：1
- **检索状态**：`ok`（候选池 1 条，最终返回 1 条）
- **检索查询**：model input information；input features used by model；model input data sources；input representation model
- **证据范围**：全文段落 + 标题摘要
- **证据分层**：全文段落、摘要、外部来源（仅链接，未读取）与模型推断分别标记；推断不能当作原文事实。
- **全文获取**：1/1 篇已解析（10 页 / 164 段）；失败或不可用 0 篇

## 3. 候选论文列表

| # | 标题 | 年份 | 来源 | 论文 ID | 摘要页 | PDF |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | STCNet: Spatio-Temporal Cross Network for Industrial Smoke Detection | 2020 | arxiv | `2011.04863` | [摘要页](https://arxiv.org/abs/2011.04863v1) | [PDF](https://arxiv.org/pdf/2011.04863v1) |

## 4. 论文方法与贡献对比

### STCNet: Spatio-Temporal Cross Network for Industrial Smoke Detection

- **作者**：Yichao Cao、Qingfei Tang、Xiaobo Lu 等 5 人
- **来源**：`arxiv`（真实元数据）
- **发布时间**：2020-11-10
- **arXiv ID**：`2011.04863`
- **分类**：cs.CV
- **摘要页**：https://arxiv.org/abs/2011.04863v1
- **PDF**：https://arxiv.org/pdf/2011.04863v1
- **当前分析依据**：全文段落节选 12 段（可追溯到页码；并非整篇排版、图表或公式核验）

> 以下字段由模型基于**全文段落节选**归纳；状态 `supported` 表示原文直接支持，`inferred` 表示推断，`unknown` 表示现有材料无法确定。

- **研究背景**：Industrial smoke emissions threaten natural ecosystems and human health, and computer vision has been proposed as a low-cost, convenient way to identify smoke. Industrial smoke detection is difficult because emission particles decay rapidly outside stacks or facilities and steam closely resembles smoke.
- **研究问题**：How to recognize industrial smoke emissions from video when smoke particles decay rapidly and steam is easily confused with smoke, by jointly exploiting spatial texture information and temporal motion information.
- **已有方法不足**：Industrial emission particles often decay rapidly outside the stacks or facilities, and steam is very similar to smoke, making industrial smoke detection challenging.；Smoke features are not as intuitive as general object recognition, so residual frames are used to highlight changing regions between frames.
- **核心创新**：A novel Spatio-Temporal Cross Network (STCNet) for recognizing industrial smoke emissions.；A spatial pathway for texture features and a temporal pathway for smoke motion information that guide each other.；An efficient and concise spatio-temporal dual pyramid architecture for better fusion of multi-scale spatiotemporal information.；Extensive experiments on a public dataset showing clear improvements over the best competitors on the RISE industrial smoke detection dataset by 6.2%.
- **方法**：An input video is split into N=8 equal subsections, and one RGB frame is sampled from each subsection. RGB frames feed the spatial pathway, while stacked RGB-channel residual frames (adjacent-frame differences) feed the temporal pathway. The two pathways use the same architecture but different weights. A spatio-temporal dual pyramid structure fuses multi-scale spatiotemporal information, and a cross operation lets the spatial and temporal branches guide each other before the final prediction.
- **架构与信息流**：STCNet is a Spatio-Temporal Cross Network with a spatial pathway that extracts texture features and a temporal pathway that captures smoke motion information. The temporal pathway has the same architecture as the spatial network but uses different weights. A spatio-temporal dual pyramid architecture fuses multi-scale spatiotemporal information, and a spatio-temporal feature cross operation lets the two pathways guide each other. An input video is split into N subsections of equal size, and one RGB frame is sampled from each subsection (N=8).
- **关键模块**：Spatial pathway (texture/appearance features)；Temporal pathway (motion features from stacked residual frames)；Residual frames obtained by subtracting adjacent frames；Spatio-temporal dual pyramid architecture for multi-scale fusion；Spatio-temporal feature cross operation；Multi-level spatio-temporal representation structure
- **数据集及用途**：RISE industrial smoke emission dataset — public dataset used for evaluation (splits S0–S5 reported in results table)
- **实验设置**：Evaluation on the RISE industrial smoke emission dataset.；Experiments conducted on a personal computer with an Intel Core i7-9700 CPU and an NVIDIA RTX2080TI GPU using the PyTorch framework.；I3D models and variants are considered baseline methods on the video smoke detection dataset.；8 frames used as input in the reported comparison.；Data augmentation (horizontal flipping, random resizing and cropping, perspective transformation, area erasing, and color jittering) same as in [29] used by default in the training stage.
- **评价指标**：F-score
- **主要结果**：STCNet achieves clear improvements on the challenging RISE industrial smoke detection dataset against the best competitors by 6.2%.；With 8 frames as input, STCNet gains 6.2% higher F-score than the RGB-I3D-TC method.；Data augmentation can further improve the performance of STCNet.；Average scores across S0–S5: STCNet-A .872, STCNet-B .882, STCNet-C .877, STCNet .885.
- **消融实验**：Variants STCNet-A, STCNet-B, and STCNet-C are compared with STCNet across splits S0–S5, with STCNet achieving the highest average (.885).；A plain CNN model based on SE-ResNeXt-50 is compared with original baseline methods, showing that a stronger backbone helps smoke recognition.；Grad-CAM is applied to visualize the active regions of the two pathways in input frames.
- **局限性**：未在摘要中明确说明
- **尚未回答的问题**：What exact input resolution and frame-sampling stride are used beyond N=8?；What are the precise definitions of STCNet-A, STCNet-B, and STCNet-C?；What are the exact baseline F-score values and the full comparison table?；How are the S0–S5 splits constructed (e.g., cross-validation or fixed splits)?
- **证据引用**：2011.04863；https://arxiv.org/abs/2011.04863v1；2011.04863#p0001；2011.04863#p0042；2011.04863#p0043；2011.04863#p0049；2011.04863#p0057；2011.04863#p0073；2011.04863#p0080；2011.04863#p0096
- **置信度（启发式）**：0.8（自评分数，非统计校准概率）

**结论级证据状态**

| 结论 ID | 类型 | 状态 | 结论 | 证据锚点 |
| --- | --- | --- | --- | --- |
| c001 | other | 原文直接支持 | The model consumes RGB frames sampled from video subsections as spatial-path input and stacked RGB-channel residual frames as temporal-path input. | 2011.04863#p0043；2011.04863#p0049 |
| c002 | other | 原文直接支持 | Residual frames are obtained by subtracting adjacent frames to highlight changing regions between frames. | 2011.04863#p0049 |
| c003 | architecture | 原文直接支持 | The spatial and temporal pathways share the same architecture but use different weights, with the spatial path focusing on appearance/background and the temporal branch on moving regions. | 2011.04863#p0057 |
| c004 | other | 原文直接支持 | With 8 frames as input, STCNet achieves a 6.2% higher F-score than RGB-I3D-TC on the RISE dataset. | 2011.04863#p0080 |
| c005 | other | 原文直接支持 | STCNet achieves the highest average score (.885) among the reported variants across splits S0–S5. | 2011.04863#p0096 |
| c006 | other | 无法确定 | The exact construction of the S0–S5 splits and the definitions of STCNet-A/B/C are not described in the supplied paragraphs. | — |

**原文证据**

- `2011.04863#p0001`（全文段落 · abstract · p.1）：「The proposed STCNet involves a spatial pathway to extract texture features and a temporal pathway to capture smoke motion information.」
- `2011.04863#p0042`（全文段落 · method · p.3）：「We assume that residual frames and RGB frames could focus on motion information and texture semantic information respectively.」
- `2011.04863#p0043`（全文段落 · method · p.3）：「For smoke video detection task, an input video is split into N subsections of same size, one RGB frame is sampled in each subsection (N=8 in this work).」
- `2011.04863#p0049`（全文段落 · method · p.3）：「In order to reserve color and long-term dependence information, stacked residual frames of RGB channel are set as temporal path input.」
- `2011.04863#p0057`（全文段落 · method · p.4）：「The spatial path focuses on the smoke appearance and background information, while the temporal branch focuses on the moving region.」

## 5. 复现难度与风险对比

| 论文 | 代码 | 数据集 | 算力需求 | 难度 | 主要风险 |
| --- | --- | --- | --- | --- | --- |
| STCNet: Spatio-Temporal Cross Network for Industrial Smoke Detection | not_provided | mentioned_in_abstract | unknown | medium | No code_url field present; abstract mentions a future GitHub link but it is not supplied as code_url, so code availability cannot be confirmed；RISE industrial smoke dataset is named but no access link, license, or split details are provided；Exact frame sampling, residual frame construction, and dual pyramid fusion details are only partially described in supplied paragraphs；No training schedule, hyperparameters, or total training time reported in supplied text；Single GPU (RTX2080TI) reported but memory footprint and batch size not stated |

### STCNet: Spatio-Temporal Cross Network for Industrial Smoke Detection

- **代码状态**：not_provided / 访问性 not_checked
- **数据集状态**：mentioned_in_abstract / 访问性 unclear
- **许可状态**：unknown
- **建议**：Feasible to attempt reproduction at medium difficulty: architecture and input pipeline (8 RGB frames plus stacked residual frames, spatial/temporal CNN paths, dual pyramid fusion) are described at a high level, and hardware is stated. However, code is not confirmed available, dataset access and license are unclear, and several training details are missing, so expect engineering effort to reconstruct preprocessing and training configuration.

| 维度 | 信息来源 | 评估 | 证据 |
| --- | --- | --- | --- |
| hardware | 论文明确提供 | Experiments conducted on a personal computer with Intel Core i7-9700 CPU and NVIDIA RTX2080TI GPU. | 2011.04863 |

**尚未确认**

- Whether the mentioned GitHub repository exists and is usable
- RISE dataset access procedure and license
- Training hyperparameters (optimizer, learning rate, epochs, batch size)
- VRAM usage and training time
- Exact fusion layer dimensions and cross operation details
- Full metric set beyond F-score

**下一步调查**

- Check the GitHub URL mentioned in the abstract for code availability (not supplied as code_url)
- Locate RISE industrial smoke dataset and confirm license and access
- Extract full method section for fusion and residual frame details
- Identify training hyperparameters from experiments section
- Reproduce with 8-frame sampling and residual frame input on RTX2080TI-class hardware

## 6. 证据核验结果

- **核验结论**：未通过
- **核验范围**：全文段落（`fulltext`）；未读取图表、公式或网页
- **是否建议返工**：是
- **核验摘要**：Full-text scope with supplied paragraph quotes for paper 2011.04863. Claims c001, c004, and c005 are directly supported by the supplied quotes (p0043/p0049 for RGB sampling and residual-frame input; p0080 for the 6.2% F-score gain; p0096 for the average scores). Claims c002 and c003 overreach their cited quotes: the supplied p0049 text does not describe adjacent-frame subtraction, and p0057 does not state shared architecture or differing weights. Several analysis and reproduction-assessment details (hardware, augmentation, baselines, Grad-CAM, RISE availability classification) are not backed by any supplied evidence quote and cannot be verified. c006 is correctly marked unknown. Deterministic citation checks confirm paragraph locatability but not semantic support. Rework recommended to align claims and assessments with supplied evidence. 部分引用仅完成可定位检查，语义支持仍需人工复核。
- **引用核验计数**：已验证 14；无效 0；不匹配 0；需复核 0
- **语义支持说明**：语义支持判定来自模型复核或确定性规则，用于辅助人工判断，不构成绝对事实。

**问题清单**

| 类型 | 论文 | 严重度 | 需要返工 | 说明 |
| --- | --- | --- | --- | --- |
| reproduction_dimensions_incomplete | 2011.04863 | medium | 是 | 复现评估缺少维度：architecture、code、comparison_controls、dataset、engineering_risk、environment、metrics、minimum_scope、resources、unknowns、workflow |
| unsupported_claim | 2011.04863 | medium | 是 | Claim c002 states residual frames are obtained by subtracting adjacent frames, but the supplied quote for p0049 only says 'stacked residual frames of RGB channel are set as temporal path input' and does not describe subtraction of adjacent frames. The subtraction mechanism is not entailed by the cited evidence. |
| unsupported_claim | 2011.04863 | medium | 是 | Claim c003 states the temporal pathway has the same architecture as the spatial network but different weights. The supplied p0057 quote only describes what each path focuses on (appearance/background vs moving region) and does not state shared architecture or different weights. |
| scope_overreach | 2011.04863 | medium | 是 | Analysis asserts specific preprocessing details (data augmentation list, I3D baselines, SE-ResNeXt-50 backbone, Grad-CAM visualization, hardware) that are not present in any supplied evidence quote; these appear to come from full text not provided in the evidence_details, so they cannot be verified from supplied material. |
| unsupported_claim | 2011.04863 | low | 否 | Claim c005 reports exact per-split and average scores (.872/.882/.877/.885) from p0096; the supplied quote is a garbled table fragment. The averages are locatable in the fragment, but the claim that STCNet is 'highest among reported variants' is supported only for the listed variants and the fragment does not establish what S0–S5 are. |
| reproduction_assessment_unsupported | 2011.04863 | low | 是 | Assessment states dataset_availability='mentioned_in_abstract' and lists RISE dataset access/license as unclear, but the abstract does not mention the RISE dataset; RISE appears only in the (unquoted) experiments section. The dataset availability classification is not supported by the abstract. |
| reproduction_assessment_unsupported | 2011.04863 | medium | 是 | Assessment claims 'Single GPU (RTX2080TI) reported' and hardware details, but no supplied evidence quote contains the hardware configuration; this cannot be verified from supplied material. |
| analysis_claim_unsupported | 2011.04863 | high | 是 | c002：The supplied p0049 quote only states stacked residual frames of RGB channel are the temporal path input; it does not describe adjacent-frame subtraction. The subtraction mechanism is not entailed by the cited evidence.；Residual frames are obtained by subtracting adjacent frames to highlight changing regions between frames. |

**无来源断言**

- Residual frames are obtained by subtracting adjacent frames (c002) — not entailed by p0049 quote
- Temporal pathway shares architecture with spatial network but uses different weights (c003) — not entailed by p0057 quote
- Data augmentation list, I3D/SE-ResNeXt-50 baselines, Grad-CAM visualization, and RTX2080TI hardware — absent from supplied evidence quotes
- RISE dataset availability 'mentioned_in_abstract' — abstract does not mention RISE
- Claim c002 states residual frames are obtained by subtracting adjacent frames, but the supplied quote for p0049 only says 'stacked residual frames of RGB channel are set as temporal path input' and does not describe subtraction of adjacent frames. The subtraction mechanism is not entailed by the cited evidence.
- Claim c003 states the temporal pathway has the same architecture as the spatial network but different weights. The supplied p0057 quote only describes what each path focuses on (appearance/background vs moving region) and does not state shared architecture or different weights.
- Claim c005 reports exact per-split and average scores (.872/.882/.877/.885) from p0096; the supplied quote is a garbled table fragment. The averages are locatable in the fragment, but the claim that STCNet is 'highest among reported variants' is supported only for the listed variants and the fragment does not establish what S0–S5 are.
- Assessment states dataset_availability='mentioned_in_abstract' and lists RISE dataset access/license as unclear, but the abstract does not mention the RISE dataset; RISE appears only in the (unquoted) experiments section. The dataset availability classification is not supported by the abstract.

**缺失证据**

- Quote establishing residual frames are computed by adjacent-frame subtraction
- Quote establishing shared architecture / different weights between pathways
- Quote for hardware configuration (CPU/GPU)
- Quote for data augmentation and baseline methods
- Definitions of STCNet-A/B/C and construction of S0–S5 splits

**结论级核验**

| 结论 ID | 判定 | 来源 | 理由 |
| --- | --- | --- | --- |
| 2011.04863:c001 | 已验证 | model | p0043 states one RGB frame is sampled per subsection (N=8); p0049 states stacked residual frames of RGB channel are the temporal path input. Both parts are directly entailed. |
| 2011.04863:c002 | 超出证据范围 | model | The supplied p0049 quote only states stacked residual frames of RGB channel are the temporal path input; it does not describe adjacent-frame subtraction. The subtraction mechanism is not entailed by the cited evidence. |
| 2011.04863:c003 | 需人工复核 | deterministic | 引用可定位；字符串匹配本身不证明语义支持，等待模型复核 |
| 2011.04863:c004 | 已验证 | model | p0080 directly states the 6.2% higher F-score than RGB-I3D-TC with 8 frames as input. |
| 2011.04863:c005 | 已验证 | model | p0096 fragment lists STCNet average .885 versus STCNet-A .872, STCNet-B .882, STCNet-C .877, supporting the highest-average claim among the listed variants. |
| 2011.04863:c006 | 明确无法确定 | model | Correctly marked unknown; the supplied paragraphs do not define the splits or variant configurations. |

**需人工复核的结论**

- 2011.04863:c003 引用可定位；字符串匹配本身不证明语义支持，等待模型复核

## 7. 研究建议

- **优先复现**：STCNet: Spatio-Temporal Cross Network for Industrial Smoke Detection（代码或数据信息相对完整）
- **下一步**：获取并解析 PDF 全文后，重新核验当前基于摘要的结论。

## 8. 局限性与待补充证据

- 论文元数据与摘要来自 **arXiv API**；arXiv 不覆盖全部学术出版物，“未检索到”不代表该领域没有相关论文。
- 部分论文已解析全文文本，但表格、公式与图表未单独解析；页码为 PDF 页面序号。
- 论文候选集的相关性排序是关键词启发式（标题/关键词/摘要加权）；全文段落检索可另行选择关键词、BM25、向量或混合模式。
- 复现难度是基于元数据的初步估计，未经实际复现验证。
- 待补充证据：Quote establishing residual frames are computed by adjacent-frame subtraction；Quote establishing shared architecture / different weights between pathways；Quote for hardware configuration (CPU/GPU)；Quote for data augmentation and baseline methods；Definitions of STCNet-A/B/C and construction of S0–S5 splits
