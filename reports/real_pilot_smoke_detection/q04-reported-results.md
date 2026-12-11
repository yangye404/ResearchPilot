# ResearchPilot 研究报告

> **数据来源声明**：论文元数据与摘要来自 **arXiv API**，部分 PDF 已解析为带页码的文本段落。全文解析未覆盖图表、公式和排版，证据核验也不等于人工复现，请以原文为准。

- **请求 ID**：`799579123eab`
- **生成时间**：2026-10-17T20:17:47+08:00
- **工作流状态**：`report_ready_with_issues`
- **证据返工次数**：1

## 1. 研究问题概述

**研究问题**：What experimental results are reported in the literature?

**主题**：Experimental results reporting　**年份范围**：2021–2026

**研究目标**

- Identify experimental studies and their reported results
- Summarize key experimental findings across relevant studies
- Compare experimental outcomes reported in the literature

**约束**

- 无

## 2. 检索范围与数据来源

- **数据来源**：论文元数据与摘要来自 arXiv API（export.arxiv.org）；全文是否下载和解析以本次 fulltext_status 与证据核验范围为准。
- **候选论文数**：1
- **检索状态**：`ok`（候选池 1 条，最终返回 1 条）
- **检索查询**：experimental results reported；experimental study results；experimental evaluation results；experimental findings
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

- **研究背景**：Industrial smoke emissions pose a serious threat to natural ecosystems and human health, and prior work has shown that computer vision is a low-cost, convenient way to identify smoke. Industrial smoke detection remains challenging because emission particles often decay rapidly outside stacks or facilities and because steam closely resembles smoke.
- **研究问题**：How to reliably recognize industrial smoke emissions in video, given that smoke objects often lack obvious contours and texture, are hard to recognize even from a single image, and are easily confused with steam; general video understanding frameworks reportedly focus on obvious motion and handle light smoke poorly.
- **已有方法不足**：General video understanding frameworks are reported to be poor at dealing with light smoke objects and seem to pay more attention to obvious motion information.；For the RISE dataset, industrial smoke objects usually have no obvious contours and texture features, and some samples are hard to recognize from a single image even for human eyes.；Due to the lack of effective smoke feature descriptors, it is difficult to generate a smoke optical flow representation.；Prior smoke recognition work faced a limitation in the number of smoke samples for training (addressed in prior work via synthetic samples).
- **核心创新**：A novel Spatio-Temporal Cross Network (STCNet) for recognizing industrial smoke emissions.；A spatial pathway for texture features and a temporal pathway for smoke motion information that are assumed to guide each other.；An efficient and concise spatio-temporal dual pyramid architecture for better fusion of multi-scale spatiotemporal information.；Extensive experiments on a public dataset showing clear improvements on the RISE industrial smoke detection dataset against the best competitors by 6.2%.
- **方法**：The paper proposes a Spatio-Temporal Cross Network (STCNet) for video-based industrial smoke detection. It decomposes spatial and temporal components of smoke videos, extracts texture features via a spatial CNN path and motion features via a temporal CNN path on residual frames, lets the two pathways guide each other, and fuses multi-scale spatiotemporal information through a dual pyramid structure. The method is evaluated on the RISE industrial smoke emission dataset.
- **架构与信息流**：STCNet is a two-path architecture: a spatial path using a CNN to extract smoke texture features from RGB frames, and a temporal path using the same CNN without weight sharing to compute smoke motion features from residual frames. RGB frames and residual frames (both with C=3 channels) are processed by the spatial and temporal networks respectively. The two pathways are designed to guide each other, and an efficient, concise spatio-temporal dual pyramid architecture fuses multi-scale spatiotemporal information. A dual pyramid variant is also designed in which connections fuse from the temporal to the spatial path.
- **关键模块**：Spatial pathway (CNN on RGB frames for texture features)；Temporal pathway (non-weight-sharing CNN on residual frames for motion features)；Spatio-temporal dual pyramid architecture for multi-scale fusion；Dual pyramid variant with temporal-to-spatial connections；Spatio-temporal feature cross operation
- **数据集及用途**：RISE industrial smoke emission dataset — public dataset used for training/evaluation and comparisons
- **实验设置**：Experiments conducted on a personal computer with an Intel Core i7-9700 CPU and an NVIDIA RTX2080TI GPU using the PyTorch framework.；Comparison with primary video understanding methods [10][12][14][16][35] on RISE, reported in Table II; abbreviations ND and FP mean no data augmentation and frame perturbation respectively.；Parameters, FLOPs, latency and throughput characterization of each method reported in Table III.；Ablation-style comparison of three models using the same hyperparameters, reported in Table IV.
- **评价指标**：未在摘要中明确说明（正文仅提及参数、FLOPs、延迟和吞吐量表征，以及对比表格中的性能结果，具体指标名称未在所给段落中给出）
- **主要结果**：STCNet achieves clear improvements on the challenging RISE industrial smoke detection dataset against the best competitors by 6.2% (as stated in the abstract).；Light steam is identified as a cause of false positives in the shown failure cases.
- **消融实验**：A dual pyramid variant with connections fusing from the temporal to the spatial path is designed, with detailed results stated to be reported in Section IV-D.；Three models are compared under the same hyperparameters, with results reported in Table IV; the specific ablation conclusions are not given in the supplied paragraphs.
- **局限性**：Light steam can lead to false positive detections (shown in Figure 9).；未在摘要中明确说明其他局限性。
- **尚未回答的问题**：What exact evaluation metric (e.g., accuracy, mAP) is used for the RISE comparisons?；What are the numeric results in Tables II, III and IV for each baseline and for STCNet?；What are the specific conclusions of the dual pyramid ablation in Section IV-D?；What data splits and training protocol were used on RISE?；How does STCNet compare quantitatively on efficiency (parameters, FLOPs, latency, throughput) against baselines?
- **证据引用**：2011.04863；https://arxiv.org/abs/2011.04863v1；2011.04863#p0001；2011.04863#p0040；2011.04863#p0044；2011.04863#p0065；2011.04863#p0073；2011.04863#p0078；2011.04863#p0081；2011.04863#p0106
- **置信度（启发式）**：0.7（自评分数，非统计校准概率）

**结论级证据状态**

| 结论 ID | 类型 | 状态 | 结论 | 证据锚点 |
| --- | --- | --- | --- | --- |
| c001 | other | 原文直接支持 | Industrial smoke detection is challenging because emission particles decay rapidly and steam resembles smoke. | 2011.04863#p0001 |
| c002 | architecture | 原文直接支持 | STCNet uses a spatial CNN path on RGB frames and a non-weight-sharing temporal CNN path on residual frames. | 2011.04863#p0044 |
| c003 | other | 原文直接支持 | General video understanding frameworks handle light smoke poorly and focus on obvious motion. | 2011.04863#p0040 |
| c004 | result | 原文直接支持 | STCNet improves over the best competitors on the RISE dataset by 6.2%. | 2011.04863；https://arxiv.org/abs/2011.04863v1 |
| c005 | other | 原文直接支持 | Comparisons against video understanding baselines and efficiency characterization are reported in Tables II and III. | 2011.04863#p0078；2011.04863#p0081 |
| c006 | ablation | 原文直接支持 | A dual pyramid variant with temporal-to-spatial fusion is evaluated, with details in Section IV-D. | 2011.04863#p0065 |
| c007 | limitation | 原文直接支持 | Light steam causes false positive detections. | 2011.04863#p0106 |
| c008 | metric | 无法确定 | The exact evaluation metric used for RISE comparisons is not specified in the supplied paragraphs. | — |
| c009 | result | 无法确定 | Numeric results for each baseline and for STCNet in Tables II–IV are not available in the supplied text. | — |

**原文证据**

- `2011.04863#p0001`（全文段落 · abstract · p.1）：「Industrial smoke emissions present a serious threat to natural ecosystems and human health.」
- `2011.04863#p0001`（全文段落 · abstract · p.1）：「The proposed STCNet involves a spatial pathway to extract texture features and a temporal pathway to capture smoke motion information.」
- `2011.04863#p0001`（全文段落 · abstract · p.1）：「In addition, we design an efficient and concise spatio-temporal dual pyramid architecture to ensure better fusion of multi-scale spatiotemporal information.」
- `2011.04863#p0040`（全文段落 · method · p.3）：「However, experiments suggest that general video understanding frameworks are not good at dealing with light smoke objects.」
- `2011.04863#p0040`（全文段落 · method · p.3）：「For the RISE dataset studied in this paper, industrial smoke objects usually have no obvious contours and texture features.」

## 5. 复现难度与风险对比

| 论文 | 代码 | 数据集 | 算力需求 | 难度 | 主要风险 |
| --- | --- | --- | --- | --- | --- |
| STCNet: Spatio-Temporal Cross Network for Industrial Smoke Detection | not_provided | mentioned_in_abstract | unknown | hard | No code_url field present in metadata; abstract mentions a future GitHub link but it is not supplied as code_url, so code availability cannot be confirmed；RISE industrial smoke detection dataset is referenced but no dataset link or access instructions are provided in the supplied text；No license information is stated in the supplied metadata or paragraphs；Training time, compute budget, and full hyperparameter settings are not reported in the supplied paragraphs；Architecture details (dual pyramid fusion, cross operation) are only partially described in the supplied excerpts；Only a single GPU (NVIDIA RTX2080TI) is mentioned; no distributed or multi-GPU setup described |

### STCNet: Spatio-Temporal Cross Network for Industrial Smoke Detection

- **代码状态**：not_provided / 访问性 not_checked
- **数据集状态**：mentioned_in_abstract / 访问性 unclear
- **许可状态**：unknown
- **建议**：Reproduction is feasible in principle given the described two-path architecture and the RISE dataset, but is risky: code is not confirmed available (code_url absent), dataset access and license are unclear, and key training details (hyperparameters, schedule, compute) are not in the supplied text. Treat as hard until code and dataset access are verified.

| 维度 | 信息来源 | 评估 | 证据 |
| --- | --- | --- | --- |
| hardware | 论文明确提供 | Single personal computer with Intel Core i7-9700 CPU and NVIDIA RTX2080TI GPU. | 2011.04863 |

**尚未确认**

- Whether the GitHub repository mentioned in the abstract is actually available
- RISE dataset access procedure and license
- PyTorch and CUDA versions
- Training schedule, epochs, learning rate, batch size
- Training time and VRAM requirements
- Exact backbone CNN architecture
- Precise metric definitions and train/val/test split

**下一步调查**

- Verify the GitHub repository mentioned in the abstract is reachable and licensed
- Locate RISE dataset access and license terms
- Extract full architecture and hyperparameter details from the full paper PDF
- Identify baseline methods corresponding to citations [10][12][14][16][35]
- Confirm PyTorch/CUDA versions and training schedule from the paper body

## 6. 证据核验结果

- **核验结论**：未通过
- **核验范围**：全文段落（`fulltext`）；未读取图表、公式或网页
- **是否建议返工**：是
- **核验摘要**：Full-text scope with one paper (2011.04863). Core architecture (c002), challenge framing (c001), and the 6.2% abstract figure (c004) are supported by supplied quotes. However, several claims and the reproduction assessment cite paragraph IDs (p0081, p0106) or the bare paper ID for which no verbatim quote was supplied, and the hardware dimension of the reproduction assessment is asserted without any supporting quote. The analysis also lists analyzed paragraphs (p0030, p0039, p0041, p0088, p0106) whose content was not provided. Deterministic citation checks confirm the supplied quotes are locatable, but locatability does not establish semantic support for the unquoted claims. Rework recommended to supply the missing quotes or downgrade the affected claims to inferred/unknown. 部分引用仅完成可定位检查，语义支持仍需人工复核。
- **引用核验计数**：已验证 16；无效 0；不匹配 0；需复核 0
- **语义支持说明**：语义支持判定来自模型复核或确定性规则，用于辅助人工判断，不构成绝对事实。

**问题清单**

| 类型 | 论文 | 严重度 | 需要返工 | 说明 |
| --- | --- | --- | --- | --- |
| reproduction_dimensions_incomplete | 2011.04863 | medium | 是 | 复现评估缺少维度：architecture、code、comparison_controls、dataset、engineering_risk、environment、metrics、minimum_scope、resources、unknowns、workflow |
| unsupported_claim | 2011.04863 | low | 否 | Claim c003 states general video understanding frameworks 'focus on obvious motion' and handle light smoke poorly. The supplied p0040 quote only covers the light-smoke part ('not good at dealing with light smoke objects'); the 'pay more attention to obvious motion' portion is truncated in the supplied evidence and not directly entailed by the quoted text. |
| citation_scope_overreach | 2011.04863 | low | 否 | Claim c004 cites only the paper ID and abstract URL, not a paragraph anchor, for the 6.2% figure. The figure is present in the supplied abstract, so the claim is supported, but the citation should point to the abstract paragraph (p0001) rather than the bare paper/URL. |
| evidence_ref_mismatch | 2011.04863 | medium | 是 | Claim c005 cites p0081 for the Table III efficiency characterization, but no p0081 quote is included in the supplied evidence_details; only p0078 (baseline comparison) is quoted. The Table III reference is asserted in the analysis but not backed by a supplied quote. |
| evidence_ref_mismatch | 2011.04863 | medium | 是 | Claim c007 cites p0106 for 'light steam causes false positives', but no p0106 quote is included in the supplied evidence_details. The claim is plausible from the analysis text but lacks a supplied verbatim quote. |
| evidence_ref_mismatch | 2011.04863 | low | 否 | Claim c006 cites p0065 for the dual pyramid variant and 'details in Section IV-D'; the supplied p0065 quote confirms the variant but does not mention Section IV-D. The section pointer is not entailed by the supplied quote. |
| reproduction_assessment_unsupported | 2011.04863 | medium | 是 | The assessment's hardware dimension cites only the bare paper ID ('2011.04863') with no paragraph anchor or quote, yet asserts specific hardware (i7-9700 CPU, RTX2080TI). No supplied evidence_details quote contains this hardware description, so the hardware claim is not verifiable from the supplied material. |
| reproduction_assessment_unsupported | 2011.04863 | low | 否 | The assessment states dataset_availability='mentioned_in_abstract' and dataset_access_status='unclear', but the supplied abstract does not name the RISE dataset; RISE appears only in the analysis text and p0073 quote. The 'mentioned_in_abstract' label is inaccurate. |

**无来源断言**

- c003: 'focus on obvious motion' portion not entailed by the supplied truncated p0040 quote
- c005: Table III efficiency characterization cited to p0081, but no p0081 quote supplied
- c007: light-steam false positives cited to p0106, but no p0106 quote supplied
- c006: 'details in Section IV-D' not present in the supplied p0065 quote
- Assessment hardware dimension: i7-9700 CPU / RTX2080TI GPU asserted without any supplied supporting quote
- Assessment: 'single GPU only, no multi-GPU described' asserted without supplied supporting quote
- Claim c003 states general video understanding frameworks 'focus on obvious motion' and handle light smoke poorly. The supplied p0040 quote only covers the light-smoke part ('not good at dealing with light smoke objects'); the 'pay more attention to obvious motion' portion is truncated in the supplied evidence and not directly entailed by the quoted text.
- The assessment's hardware dimension cites only the bare paper ID ('2011.04863') with no paragraph anchor or quote, yet asserts specific hardware (i7-9700 CPU, RTX2080TI). No supplied evidence_details quote contains this hardware description, so the hardware claim is not verifiable from the supplied material.

**缺失证据**

- Verbatim quote for p0081 (Table III efficiency characterization)
- Verbatim quote for p0106 (light steam false positives / Figure 9)
- Verbatim quote for hardware setup (CPU/GPU/PyTorch) supporting the assessment hardware dimension
- Verbatim quote for p0030, p0039, p0041, p0088 listed as analyzed but not quoted
- Paragraph anchor for the 6.2% improvement figure (should be p0001 abstract)
- Claim c005 cites p0081 for the Table III efficiency characterization, but no p0081 quote is included in the supplied evidence_details; only p0078 (baseline comparison) is quoted. The Table III reference is asserted in the analysis but not backed by a supplied quote.
- Claim c007 cites p0106 for 'light steam causes false positives', but no p0106 quote is included in the supplied evidence_details. The claim is plausible from the analysis text but lacks a supplied verbatim quote.
- Claim c006 cites p0065 for the dual pyramid variant and 'details in Section IV-D'; the supplied p0065 quote confirms the variant but does not mention Section IV-D. The section pointer is not entailed by the supplied quote.

**结论级核验**

| 结论 ID | 判定 | 来源 | 理由 |
| --- | --- | --- | --- |
| 2011.04863:c001 | 已验证 | model | The supplied abstract quote (p0001) explicitly states industrial emission particles decay rapidly and steam is very similar to smoke. |
| 2011.04863:c002 | 已验证 | model | The supplied p0044 quote directly describes the two-path architecture with non-weight-sharing CNN and RGB/residual frame inputs. |
| 2011.04863:c003 | 需人工复核 | deterministic | 结论与引用词项重合度较低（0.07），需要语义复核 |
| 2011.04863:c004 | 引用无效 | deterministic | https://arxiv.org/abs/2011.04863v1 只是来源链接，不能直接支持结论 |
| 2011.04863:c005 | 引用无效 | deterministic | 缺少与 2011.04863#p0081 对应的结构化证据 |
| 2011.04863:c006 | 需人工复核 | deterministic | 引用可定位；字符串匹配本身不证明语义支持，等待模型复核 |
| 2011.04863:c007 | 引用无效 | deterministic | 缺少与 2011.04863#p0106 对应的结构化证据 |
| 2011.04863:c008 | 明确无法确定 | model | Explicitly marked unknown; consistent with the supplied paragraphs, which reference Table II without naming a metric. |

**需人工复核的结论**

- 2011.04863:c003 结论与引用词项重合度较低（0.07），需要语义复核
- 2011.04863:c006 引用可定位；字符串匹配本身不证明语义支持，等待模型复核

## 7. 研究建议

- **谨慎复现**：STCNet: Spatio-Temporal Cross Network for Industrial Smoke Detection（存在代码/数据/算力信息缺口）
- **下一步**：获取并解析 PDF 全文后，重新核验当前基于摘要的结论。

## 8. 局限性与待补充证据

- 论文元数据与摘要来自 **arXiv API**；arXiv 不覆盖全部学术出版物，“未检索到”不代表该领域没有相关论文。
- 部分论文已解析全文文本，但表格、公式与图表未单独解析；页码为 PDF 页面序号。
- 论文候选集的相关性排序是关键词启发式（标题/关键词/摘要加权）；全文段落检索可另行选择关键词、BM25、向量或混合模式。
- 复现难度是基于元数据的初步估计，未经实际复现验证。
- 待补充证据：Verbatim quote for p0081 (Table III efficiency characterization)；Verbatim quote for p0106 (light steam false positives / Figure 9)；Verbatim quote for hardware setup (CPU/GPU/PyTorch) supporting the assessment hardware dimension；Verbatim quote for p0030, p0039, p0041, p0088 listed as analyzed but not quoted；Paragraph anchor for the 6.2% improvement figure (should be p0001 abstract)
