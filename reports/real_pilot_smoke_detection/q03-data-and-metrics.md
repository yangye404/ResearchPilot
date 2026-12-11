# ResearchPilot 研究报告

> **数据来源声明**：论文元数据与摘要来自 **arXiv API**，部分 PDF 已解析为带页码的文本段落。全文解析未覆盖图表、公式和排版，证据核验也不等于人工复现，请以原文为准。

- **请求 ID**：`48852e92d6ca`
- **生成时间**：2026-10-17T20:17:07+08:00
- **工作流状态**：`report_ready_with_issues`
- **证据返工次数**：1

## 1. 研究问题概述

**研究问题**：What datasets and evaluation metrics are used in the relevant research literature?

**主题**：Datasets and evaluation metrics　**年份范围**：2016–2026

**研究目标**

- Identify commonly used datasets in the relevant research area
- Identify standard evaluation metrics used to assess methods
- Understand how datasets and metrics are paired in prior work
- Surface emerging or alternative benchmarks and metrics

**约束**

- 无

## 2. 检索范围与数据来源

- **数据来源**：论文元数据与摘要来自 arXiv API（export.arxiv.org）；全文是否下载和解析以本次 fulltext_status 与证据核验范围为准。
- **候选论文数**：1
- **检索状态**：`ok`（候选池 1 条，最终返回 1 条）
- **检索查询**：datasets and evaluation metrics survey；benchmark datasets evaluation metrics；standard evaluation metrics machine learning datasets；evaluation metrics comparison datasets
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

- **研究背景**：Industrial smoke emissions threaten natural ecosystems and human health, and computer vision has been proposed as a low-cost way to identify smoke. Industrial smoke detection is difficult because emission particles decay rapidly outside stacks or facilities and because steam closely resembles smoke.
- **研究问题**：How to recognize industrial smoke emissions in video when smoke has no obvious contours or texture, decays rapidly, is easily confused with steam, and is hard to describe with effective smoke feature descriptors or optical flow.
- **已有方法不足**：Prior smoke detection approaches include convex-optimization detection from a single frame, handcrafted LBP-like features with KPCA and Gaussian process regression, and CNN-based recognition such as a 14-layer DNCNN.；Dynamic characteristics of smoke matter for recognition, and some works use dynamic texture descriptors such as h-LDS or combine Faster R-CNN with 3D CNN for spatio-temporal features.；General video understanding frameworks are reported to perform poorly on light smoke objects and to focus on obvious motion information.；For the RISE dataset, industrial smoke objects usually have no obvious contours and texture features, some samples are hard to recognize even by human eyes from a single image, and the lack of effective smoke feature descriptors makes smoke optical flow difficult to generate.
- **核心创新**：A novel Spatio-Temporal Cross Network (STCNet) for recognizing industrial smoke emissions.；A spatial pathway for texture features and a temporal pathway for smoke motion information that can guide each other.；An efficient and concise spatio-temporal dual pyramid architecture for better fusion of multi-scale spatiotemporal information.；Extensive experiments on a public dataset showing clear improvements over the best competitors on the RISE industrial smoke detection dataset by 6.2%.
- **方法**：RGB frames and residual frames (both with channel number 3) are processed by the spatial and temporal networks respectively. Residual frames are produced by subtracting adjacent frames to highlight changing regions while reserving color and long-term dependence information. The spatial and temporal pathways are designed to guide each other, and a concise spatio-temporal dual pyramid architecture fuses multi-scale spatiotemporal information. Convolution fusion was also tried for the cross connections but exposed slow convergence and reduced accuracy, so identity mapping was used instead.
- **架构与信息流**：STCNet is a two-path architecture: a spatial path using a CNN to extract smoke texture features from RGB frames and a temporal path using the same CNN without weight sharing to compute smoke motion features from stacked residual frames obtained by subtracting adjacent frames. The two pathways are intended to guide each other, and a spatio-temporal dual pyramid architecture fuses multi-scale spatiotemporal information. Identity mapping is used in the cross-connection arrows of the fusion design.
- **关键模块**：Spatial pathway (RGB frames, texture features)；Temporal pathway (residual frames, motion features)；Residual frames computed by subtracting adjacent frames；Spatio-temporal dual pyramid architecture for multi-scale fusion；Spatio-temporal feature cross operation；Identity mapping in cross connections
- **数据集及用途**：RISE industrial smoke emission dataset — public dataset used for training/evaluation and for the reported comparison; also used in the residual-frame illustration and Grad-CAM visualization
- **实验设置**：Evaluation on the RISE industrial smoke emission dataset.；Experiments conducted on a personal computer with an Intel Core i7-9700 CPU and an NVIDIA RTX2080TI GPU using the PyTorch framework.；Comparison against best competitors on RISE (specific baselines not enumerated in the supplied paragraphs).；Fusion comparison between convolution fusion and identity mapping for the cross connections.
- **评价指标**：未在摘要中明确说明（所提供段落未给出指标名称，仅报告相对提升 6.2%）
- **主要结果**：STCNet achieves clear improvements on the challenging RISE industrial smoke detection dataset against the best competitors by 6.2%.；Convolution fusion for the cross connections showed slow convergence speed and reduced accuracy compared with the identity-mapping design.
- **消融实验**：A fusion-method comparison was performed: replacing the orange-arrow addition operation with convolution fusion led to slow convergence and reduced accuracy, so identity mapping was adopted.
- **局限性**：Failure cases remain: smoke almost completely obscured by steam and smoke present in small amounts for a short duration may not be detected.；Convolution fusion in the cross connections reduced accuracy and slowed convergence.
- **尚未回答的问题**：Which evaluation metrics (e.g., accuracy, precision, recall, F1, mAP) are used is not stated in the supplied paragraphs.；The exact train/test split and dataset scale of RISE are not provided in the supplied paragraphs.；The specific baseline methods compared against are not enumerated in the supplied paragraphs.；The absolute performance values behind the 6.2% improvement are not given in the supplied paragraphs.
- **证据引用**：2011.04863；https://arxiv.org/abs/2011.04863v1；2011.04863#p0001；2011.04863#p0011；2011.04863#p0012；2011.04863#p0040；2011.04863#p0044；2011.04863#p0049；2011.04863#p0071；2011.04863#p0073；2011.04863#p0105
- **置信度（启发式）**：0.7（自评分数，非统计校准概率）

**结论级证据状态**

| 结论 ID | 类型 | 状态 | 结论 | 证据锚点 |
| --- | --- | --- | --- | --- |
| c001 | dataset | 原文直接支持 | The method is evaluated on the public RISE industrial smoke emission dataset. | 2011.04863#p0073；2011.04863#p0040 |
| c002 | other | 无法确定 | The supplied paragraphs do not name the evaluation metrics used; only a relative 6.2% improvement is reported. | — |
| c003 | architecture | 原文直接支持 | STCNet uses a spatial CNN pathway on RGB frames and a non-weight-sharing temporal CNN pathway on residual frames. | 2011.04863#p0044；2011.04863#p0049 |
| c004 | other | 原文直接支持 | STCNet improves over the best competitors on RISE by 6.2%. | 2011.04863#p0001 |
| c005 | ablation | 原文直接支持 | Convolution fusion for cross connections slowed convergence and reduced accuracy, so identity mapping was used. | 2011.04863#p0071 |
| c006 | other | 原文直接支持 | The model fails to detect smoke that is almost completely obscured by steam or present in small amounts for a short duration. | 2011.04863#p0105 |
| c007 | other | 原文直接支持 | Experiments used an Intel Core i7-9700 CPU and NVIDIA RTX2080TI GPU with PyTorch. | 2011.04863#p0073 |
| c008 | dataset | 无法确定 | The exact train/test split and scale of the RISE dataset are not stated in the supplied paragraphs. | — |

**原文证据**

- `2011.04863#p0001`（全文段落 · abstract · p.1）：「Industrial smoke emissions present a serious threat to natural ecosystems and human health.」
- `2011.04863#p0001`（全文段落 · abstract · p.1）：「However, industrial smoke detection is a challenging task because industrial emission particles are often decay rapidly outside the stacks or facilities and steam is very similar to smoke.」
- `2011.04863#p0011`（全文段落 · introduction · p.1）：「Yin et al. [38] proposed a deep normalization and convolutional neural network (DNCNN) with 14 layers for smoke recognition, in which batch normalization is used to speed up the training process and boost accuracy of smo」
- `2011.04863#p0012`（全文段落 · introduction · p.1）：「Lin et al. [6] proposed a joint detection framework for video smoke detection, in which faster RCNN is employed to generate suspected smoke boxes and 3D CNN is used to extract spatio-temporal features of the clip.」
- `2011.04863#p0040`（全文段落 · method · p.3）：「However, experiments suggest that general video understanding frameworks are not good at dealing with light smoke objects.」

## 5. 复现难度与风险对比

| 论文 | 代码 | 数据集 | 算力需求 | 难度 | 主要风险 |
| --- | --- | --- | --- | --- | --- |
| STCNet: Spatio-Temporal Cross Network for Industrial Smoke Detection | not_provided | mentioned_in_abstract | unknown | hard | No code repository is linked in the supplied metadata (code_url is null); the abstract only promises future release, so implementation must be reconstructed from the method description.；The RISE industrial smoke dataset is named but no access link, license, or download procedure is supplied; availability and terms are unclear.；Exact training schedule, hyperparameters, optimizer settings, and data preprocessing details are not present in the supplied paragraphs.；The spatio-temporal dual pyramid fusion and cross-operation details are only partially described in the supplied text, raising architecture-completeness risk.；Reported 6.2% improvement over best competitors cannot be verified without the baseline configurations and metric definitions.；Compute requirements (training time, memory, cost) are not stated in the abstract. |

### STCNet: Spatio-Temporal Cross Network for Industrial Smoke Detection

- **代码状态**：not_provided / 访问性 not_checked
- **数据集状态**：mentioned_in_abstract / 访问性 unclear
- **许可状态**：unknown
- **建议**：Treat as a hard reproduction: the architecture is described at a high level but no code is linked and the RISE dataset access/license is unspecified. Reconstructing STCNet and its dual-pyramid fusion from the paper alone is feasible in principle but requires resolving dataset access and filling in training details before committing compute.

| 维度 | 信息来源 | 评估 | 证据 |
| --- | --- | --- | --- |
| hardware | 论文明确提供 | A single NVIDIA RTX2080TI GPU with an Intel Core i7-9700 CPU was used. | 2011.04863 |

**尚未确认**

- Whether the promised code at the GitHub URL was ever released (code_url is null).
- RISE dataset download link, access conditions, and license.
- Exact evaluation metric used for the 6.2% improvement claim.
- Training hyperparameters, epochs, optimizer, and data splits.
- Training time, VRAM usage, and total compute cost.
- Backbone CNN architecture details and pyramid fusion dimensions.

**下一步调查**

- Check whether the GitHub URL mentioned in the abstract resolves to a public repository (not confirmed by input).
- Locate the RISE industrial smoke dataset and confirm its license and access terms.
- Extract the exact metric definition and baseline configurations from the full paper.
- Reconstruct the two-pathway architecture and dual pyramid fusion from the method section.
- Estimate compute budget from the stated RTX2080TI setup once training details are known.

## 6. 证据核验结果

- **核验结论**：未通过
- **核验范围**：全文段落（`fulltext`）；未读取图表、公式或网页
- **是否建议返工**：是
- **核验摘要**：Full-text scope with supplied evidence for 2011.04863. Most claims (c003, c005, c007) are directly entailed by supplied quotes. However, c004's 6.2% figure is not in the supplied p0001 excerpt, c006 cites p0105 with no supplied evidence, and several analysis statements (Grad-CAM, failure visualizations) reference paragraphs without supplied excerpts. Reproduction assessment contains judgment calls (difficulty, dataset availability from abstract) not grounded in supplied evidence. Deterministic issues already flag incomplete reproduction dimensions and are not repeated. 部分引用仅完成可定位检查，语义支持仍需人工复核。
- **引用核验计数**：已验证 16；无效 0；不匹配 0；需复核 0
- **语义支持说明**：语义支持判定来自模型复核或确定性规则，用于辅助人工判断，不构成绝对事实。

**问题清单**

| 类型 | 论文 | 严重度 | 需要返工 | 说明 |
| --- | --- | --- | --- | --- |
| reproduction_dimensions_incomplete | 2011.04863 | medium | 是 | 复现评估缺少维度：architecture、code、comparison_controls、dataset、engineering_risk、environment、metrics、minimum_scope、resources、unknowns、workflow |
| unsupported_claim | 2011.04863 | medium | 是 | Claim c004 cites p0001 (abstract) as evidence for the 6.2% improvement, but the supplied p0001 quote only covers the threat statement; the 6.2% figure appears in the abstract text but not in the supplied p0001 evidence quote. The number is absent from the cited evidence excerpt. |
| unsupported_claim | 2011.04863 | medium | 是 | Claim c006 cites p0105, but no p0105 evidence_details entry is supplied; the failure-case attribution (steam obscuration, small/short smoke) cannot be verified against supplied evidence. |
| unsupported_claim | 2011.04863 | low | 否 | Claim c001 cites p0040 for the RISE dataset; the supplied p0040 quote mentions 'the RISE dataset studied in this paper' but does not state it is public or used for evaluation. The 'public' and 'evaluated on' aspects are only partially supported by p0073. |
| scope_overreach | 2011.04863 | medium | 是 | Analysis claims (e.g., Grad-CAM visualizations, failure-case visualizations, residual-frame illustration) reference paragraph IDs p0100/p0105 that have no supplied evidence_details, so these cannot be verified from the supplied material. |
| reproduction_assessment_unsupported | 2011.04863 | low | 否 | Assessment states dataset_availability='mentioned_in_abstract' and dataset_access_status='unclear', but the abstract quote supplied does not mention the RISE dataset; dataset naming appears only in method/experiments paragraphs. The availability characterization is not grounded in supplied abstract evidence. |
| reproduction_assessment_unsupported | 2011.04863 | low | 否 | Assessment lists 'compute_requirements: unknown' and 'estimated_difficulty: hard' but the hardware (single RTX2080TI, i7-9700) is stated; difficulty rating is a judgment not entailed by supplied evidence. |
| acknowledged_unknown_handling | 2011.04863 | low | 否 | Claims c002 and c008 are marked 'unknown' and correctly reflect absent metric names and dataset split/scale; these are acknowledged unknowns, not verified claims. |

**无来源断言**

- c004: 6.2% improvement figure not present in the supplied p0001 evidence quote
- c006: failure-case attribution cites p0105 with no supplied evidence excerpt
- c001: 'public' dataset and evaluation use only partially supported by supplied p0040/p0073 quotes
- Claim c004 cites p0001 (abstract) as evidence for the 6.2% improvement, but the supplied p0001 quote only covers the threat statement; the 6.2% figure appears in the abstract text but not in the supplied p0001 evidence quote. The number is absent from the cited evidence excerpt.
- Claim c006 cites p0105, but no p0105 evidence_details entry is supplied; the failure-case attribution (steam obscuration, small/short smoke) cannot be verified against supplied evidence.
- Claim c001 cites p0040 for the RISE dataset; the supplied p0040 quote mentions 'the RISE dataset studied in this paper' but does not state it is public or used for evaluation. The 'public' and 'evaluated on' aspects are only partially supported by p0073.
- Assessment states dataset_availability='mentioned_in_abstract' and dataset_access_status='unclear', but the abstract quote supplied does not mention the RISE dataset; dataset naming appears only in method/experiments paragraphs. The availability characterization is not grounded in supplied abstract evidence.
- Assessment lists 'compute_requirements: unknown' and 'estimated_difficulty: hard' but the hardware (single RTX2080TI, i7-9700) is stated; difficulty rating is a judgment not entailed by supplied evidence.

**缺失证据**

- p0105 evidence excerpt for failure cases
- p0100 evidence excerpt for Grad-CAM/visualization claims
- Explicit metric name for the 6.2% improvement
- RISE dataset access/license details
- Baseline method enumeration

**结论级核验**

| 结论 ID | 判定 | 来源 | 理由 |
| --- | --- | --- | --- |
| 2011.04863:c001 | 需人工复核 | deterministic | 引用可定位；字符串匹配本身不证明语义支持，等待模型复核 |
| 2011.04863:c002 | 明确无法确定 | model | No supplied paragraph lists metric names; the 6.2% figure appears in the abstract text but not in the supplied p0001 excerpt. Correctly marked unknown. |
| 2011.04863:c003 | 已验证 | model | p0044 explicitly describes the two-path architecture with non-weight-sharing CNN; p0049 describes residual frames from subtracting adjacent frames. |
| 2011.04863:c004 | 超出证据范围 | deterministic | 数值 ['6.2'] 未出现在被引证据中 |
| 2011.04863:c005 | 已验证 | model | p0071 explicitly reports slow convergence and reduced accuracy, and states identity mapping was used. |
| 2011.04863:c006 | 引用无效 | deterministic | 缺少与 2011.04863#p0105 对应的结构化证据 |
| 2011.04863:c007 | 已验证 | model | p0073 states the CPU, GPU, and PyTorch framework. |
| 2011.04863:c008 | 明确无法确定 | model | p0073 names the dataset but gives no split or size; correctly marked unknown. |

**需人工复核的结论**

- 2011.04863:c001 引用可定位；字符串匹配本身不证明语义支持，等待模型复核

## 7. 研究建议

- **谨慎复现**：STCNet: Spatio-Temporal Cross Network for Industrial Smoke Detection（存在代码/数据/算力信息缺口）
- **下一步**：获取并解析 PDF 全文后，重新核验当前基于摘要的结论。

## 8. 局限性与待补充证据

- 论文元数据与摘要来自 **arXiv API**；arXiv 不覆盖全部学术出版物，“未检索到”不代表该领域没有相关论文。
- 部分论文已解析全文文本，但表格、公式与图表未单独解析；页码为 PDF 页面序号。
- 论文候选集的相关性排序是关键词启发式（标题/关键词/摘要加权）；全文段落检索可另行选择关键词、BM25、向量或混合模式。
- 复现难度是基于元数据的初步估计，未经实际复现验证。
- 待补充证据：p0105 evidence excerpt for failure cases；p0100 evidence excerpt for Grad-CAM/visualization claims；Explicit metric name for the 6.2% improvement；RISE dataset access/license details；Baseline method enumeration
