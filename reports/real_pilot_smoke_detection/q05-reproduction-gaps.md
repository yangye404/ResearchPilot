# ResearchPilot 研究报告

> **数据来源声明**：论文元数据与摘要来自 **arXiv API**，部分 PDF 已解析为带页码的文本段落。全文解析未覆盖图表、公式和排版，证据核验也不等于人工复现，请以原文为准。

- **请求 ID**：`ccaf3566ae1c`
- **生成时间**：2026-10-17T20:18:30+08:00
- **工作流状态**：`report_ready_with_issues`
- **证据返工次数**：1

## 1. 研究问题概述

**研究问题**：Which implementation details or reproduction conditions remain undisclosed in the literature?

**主题**：Undisclosed implementation details and reproduction conditions　**年份范围**：2016–2026

**研究目标**

- Identify commonly omitted implementation details in published research
- Identify commonly omitted reproduction conditions in published research
- Characterize reporting gaps that hinder reproducibility
- Survey proposed reporting standards or checklists addressing these gaps

**约束**

- 无

## 2. 检索范围与数据来源

- **数据来源**：论文元数据与摘要来自 arXiv API（export.arxiv.org）；全文是否下载和解析以本次 fulltext_status 与证据核验范围为准。
- **候选论文数**：1
- **检索状态**：`ok`（候选池 1 条，最终返回 1 条）
- **检索查询**：undisclosed implementation details reproducibility；reproduction conditions undisclosed experimental setup；missing implementation details reproducibility machine learning；transparency of implementation details research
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

- **研究背景**：Industrial smoke emissions threaten natural ecosystems and human health, and prior work has shown computer vision to be a low-cost, convenient way to identify smoke. Industrial smoke detection is difficult because emission particles often decay rapidly outside stacks or facilities and because steam closely resembles smoke.
- **研究问题**：How to recognize industrial smoke emissions robustly despite rapidly decaying emission particles and the visual similarity between steam and smoke, by jointly exploiting spatial texture and temporal motion cues.
- **已有方法不足**：Prior works have shown computer vision can identify smoke cheaply, but industrial smoke detection remains challenging because emission particles decay rapidly outside stacks or facilities.；Steam is very similar to smoke, which complicates discrimination.
- **核心创新**：A novel Spatio-Temporal Cross Network (STCNet) for recognizing industrial smoke emissions.；A spatial pathway to extract texture features and a temporal pathway to capture smoke motion information, assumed to guide each other.；An efficient and concise spatio-temporal dual pyramid architecture for better fusion of multi-scale spatiotemporal information.；Extensive experiments on a public dataset showing clear improvements on the RISE industrial smoke detection dataset against the best competitors by 6.2%.
- **方法**：The method is a two-path video smoke detection architecture. Let Frame_i and ResFrame_i be the i-th RGB frames and i-th residual frames in the spatial and temporal networks respectively, with C, T, H, W being channels, temporal length, height and width; C is 3 for both. Residual frames are computed with an expanding coefficient alpha that highlights frame differences, and the maximum residual frame pixel value is limited by beta (beta = 255 in experiments) to prevent numerical overflow. A spatio-temporal dual pyramid architecture fuses multi-scale spatiotemporal information, and a spatio-temporal feature cross operation lets the pathways guide each other.
- **架构与信息流**：STCNet is a two-path architecture: a spatial path using a CNN to extract smoke texture features from RGB frames and a temporal path using the same CNN without weight sharing to compute smoke motion features from residual frames. RGB frames and residual frames are processed by the spatial and temporal networks respectively. A spatio-temporal dual pyramid architecture fuses multi-scale spatiotemporal information, and a spatio-temporal feature cross operation lets the two pathways guide each other.
- **关键模块**：Spatial pathway (CNN on RGB frames for texture features)；Temporal pathway (same CNN, non-weight sharing, on residual frames for motion features)；Residual frame computation with expanding coefficient alpha and overflow-limiting parameter beta；Spatio-temporal dual pyramid architecture for multi-scale fusion；Spatio-temporal feature cross operation；Dual pyramid variant with connections fusing from temporal to spatial path；Grad-CAM based analysis of activated regions
- **数据集及用途**：RISE industrial smoke emission dataset: the first large-scale video dataset for recognizing industrial smoke emissions, containing 12,567 clips with 19 distinct views from cameras on three sites monitoring three different industrial facilities, spanning 30 days across four seasons in two years in the daytime, under diverse weather and lighting conditions; used for evaluation.；ImageNet: used for pre-training the SE-ResNeXt-50 backbone.
- **实验设置**：Experiments conducted on a personal computer with an Intel Core i7-9700 CPU and an NVIDIA RTX2080TI GPU using the PyTorch framework.；SGD optimization with mini-batch size 3, weight decay 0.0005, momentum 0.9, initial learning rate 0.001.；Pre-trained SE-ResNeXt-50 on ImageNet used as backbone because of its balance between accuracy and efficiency.；The framework was also tested with other backbone models such as MobileNetv2.；A dual pyramid variant with connections fusing from temporal to spatial path is evaluated, with details reported in Section IV-D.；Grad-CAM is used to show activated regions on 7x7 feature maps of the two branches (Section IV-E).
- **评价指标**：未在摘要中明确说明（摘要仅报告相对提升 6.2%，未给出指标名称）
- **主要结果**：STCNet achieves clear improvements on the challenging RISE industrial smoke detection dataset against the best competitors by 6.2%.
- **消融实验**：A dual pyramid variant, in which connections fuse from the temporal to the spatial path, is designed and its detailed results are reported in Section IV-D.；Grad-CAM activated regions on 7x7 feature maps of the two branches are shown in Section IV-E to analyze whether the model works as expected.；The proposed framework based on other backbone models, such as MobileNetv2, has also been tested.
- **局限性**：The third cause of false alarm is large moving fog, which may mislead the model to make wrong predictions; small areas and short duration steam or smoke object detection is still a challenging task.
- **尚未回答的问题**：Which evaluation metric (e.g., accuracy, F1, AUC) underlies the reported 6.2% improvement is not stated in the supplied paragraphs.；The exact train/validation/test split protocol for the RISE dataset is not described in the supplied paragraphs.；The specific baseline competitors compared against are not named in the supplied paragraphs.；The quantitative results of the dual pyramid variant and backbone comparisons (e.g., MobileNetv2) are not given in the supplied paragraphs.；The values of the expanding coefficient alpha and other residual-frame parameters beyond beta = 255 are not specified in the supplied paragraphs.；The number of frames T used per clip and input resolution are not stated in the supplied paragraphs.
- **证据引用**：2011.04863；https://arxiv.org/abs/2011.04863v1；2011.04863#p0001；2011.04863#p0039；2011.04863#p0044；2011.04863#p0051；2011.04863#p0052；2011.04863#p0060；2011.04863#p0065；2011.04863#p0070；2011.04863#p0073；2011.04863#p0075；2011.04863#p0077；2011.04863#p0107
- **置信度（启发式）**：0.72（自评分数，非统计校准概率）

**结论级证据状态**

| 结论 ID | 类型 | 状态 | 结论 | 证据锚点 |
| --- | --- | --- | --- | --- |
| c001 | architecture | 原文直接支持 | STCNet uses a two-path architecture with a spatial CNN path on RGB frames and a non-weight-sharing temporal CNN path on residual frames. | 2011.04863#p0044 |
| c002 | other | 原文直接支持 | The residual frame pixel maximum is limited by beta, set to 255 in experiments, to prevent numerical overflow. | 2011.04863#p0051 |
| c003 | dataset | 原文直接支持 | RISE contains 12,567 clips with 19 distinct views from cameras on three sites monitoring three different industrial facilities. | 2011.04863#p0075 |
| c004 | other | 原文直接支持 | Training used SGD with mini-batch size 3, weight decay 0.0005, momentum 0.9, initial learning rate 0.001, and an ImageNet pre-trained SE-ResNeXt-50 backbone. | 2011.04863#p0077 |
| c005 | result | 原文直接支持 | STCNet achieves a 6.2% improvement over the best competitors on the RISE dataset. | 2011.04863#p0001 |
| c006 | other | 无法确定 | The specific evaluation metric behind the reported 6.2% improvement is not identified in the supplied paragraphs. | — |
| c007 | other | 无法确定 | The train/validation/test split protocol for RISE is not described in the supplied paragraphs. | — |
| c008 | ablation | 原文直接支持 | A dual pyramid variant fusing temporal-to-spatial connections is evaluated, with details deferred to Section IV-D. | 2011.04863#p0065 |
| c009 | limitation | 原文直接支持 | Large moving fog can cause false alarms, and detecting small-area, short-duration steam or smoke remains challenging. | 2011.04863#p0107 |
| c010 | other | 无法确定 | The number of frames per clip and input resolution used by STCNet are not stated in the supplied paragraphs. | — |

**原文证据**

- `2011.04863#p0001`（全文段落 · abstract · p.1）：「However, industrial smoke detection is a challenging task because industrial emission particles are often decay rapidly outside the stacks or facilities and steam is very similar to smoke.」
- `2011.04863#p0044`（全文段落 · method · p.3）：「The proposed method is a two-path architecture, which consists of a spatial path using a CNN to extract smoke texture features and a temporal path using a same CNN (non-weight sharing) to calculate smoke motion features.」
- `2011.04863#p0051`（全文段落 · method · p.4）：「Then, the maximum residual frame pixel value is limited with the parameter 𝛽 ( 𝛽= 255 in experiments), its function is to prevent numerical overflow.」
- `2011.04863#p0065`（全文段落 · method · p.5）：「In addition, we also design a dual pyramid variant, in which connections fuse from the temporal to the spatial path. The detail results will be reported in Section Ⅳ-D.」
- `2011.04863#p0070`（全文段落 · method · p.5）：「In Section Ⅳ-E, we will show the activated regions on 7×7 size feature maps of two branches by Grad-CAM [46], which helps us to analyze whether the model working as expected.」

## 5. 复现难度与风险对比

| 论文 | 代码 | 数据集 | 算力需求 | 难度 | 主要风险 |
| --- | --- | --- | --- | --- | --- |
| STCNet: Spatio-Temporal Cross Network for Industrial Smoke Detection | not_provided | mentioned_in_abstract | unknown | medium | Code URL is mentioned in the abstract text but code_url field is absent, so repository availability is unconfirmed；RISE dataset access/licensing terms are not stated in the supplied text；No training schedule (epochs, iterations, learning-rate decay) is disclosed in the supplied paragraphs；Residual frame computation parameters (alpha expanding coefficient) are not fully specified in the supplied text；No reported training time, VRAM usage, or compute cost；Exact data preprocessing, clip sampling, and train/val/test split protocol are not described in the supplied paragraphs |

### STCNet: Spatio-Temporal Cross Network for Industrial Smoke Detection

- **代码状态**：not_provided / 访问性 unverified
- **数据集状态**：mentioned_in_abstract / 访问性 unclear
- **许可状态**：unknown
- **建议**：Feasible to attempt reproduction at medium difficulty: architecture, optimizer, batch size, weight decay, momentum, initial learning rate, and backbone (SE-ResNeXt-50 pretrained on ImageNet) are described, and the RISE dataset is named. However, code availability cannot be confirmed from the metadata (code_url absent), dataset access/licensing is unclear, and training schedule and preprocessing details are missing from the supplied text. Verify the repository and dataset access before committing compute.

| 维度 | 信息来源 | 评估 | 证据 |
| --- | --- | --- | --- |
| hardware | 论文明确提供 | Experiments were conducted on a personal computer with an Intel Core i7-9700 CPU and an NVIDIA RTX2080TI GPU. | 2011.04863 |

**尚未确认**

- Whether the GitHub repository at the abstract-stated URL is public and complete
- RISE dataset access procedure and license terms
- Number of training epochs and learning-rate schedule
- Value of the residual frame expanding coefficient alpha
- Exact evaluation metric definition
- Training time, VRAM usage, and compute cost
- Full list of baseline methods and their reported results
- Train/validation/test split protocol

**下一步调查**

- Check whether the repository mentioned in the abstract is publicly accessible and contains training code and configs
- Determine RISE dataset access requirements and license
- Obtain the full paper sections on training schedule, residual frame parameters, and evaluation metrics
- Confirm the evaluation metric and baseline comparisons before benchmarking
- Estimate compute needs from dataset size and batch size once the training schedule is known

## 6. 证据核验结果

- **核验结论**：未通过
- **核验范围**：全文段落（`fulltext`）；未读取图表、公式或网页
- **是否建议返工**：是
- **核验摘要**：Full-text scope with 12 supplied paragraphs for paper 2011.04863. Most claims (c001-c005, c008, c009) are directly entailed by the supplied quotes and verified. Claims c006, c007, c010 are explicitly marked unknown and are acknowledged as such. However, the analysis and assessment contain several assertions not supported by the supplied evidence: the extended RISE dataset description (30 days/four seasons/two years/daytime/weather), the MobileNetv2 alternative-backbone experiments, and the precise RGB->spatial / residual->temporal mapping (only partially entailed by a truncated quote). There is also an internal inconsistency about code availability (abstract states a GitHub URL, but assessment marks code as not_provided). Deterministic issues (incomplete reproduction dimensions) are already flagged and not repeated. Rework recommended to align claims with supplied evidence.
- **引用核验计数**：已验证 15；无效 0；不匹配 0；需复核 0
- **语义支持说明**：语义支持判定来自模型复核或确定性规则，用于辅助人工判断，不构成绝对事实。

**问题清单**

| 类型 | 论文 | 严重度 | 需要返工 | 说明 |
| --- | --- | --- | --- | --- |
| reproduction_dimensions_incomplete | 2011.04863 | medium | 是 | 复现评估缺少维度：architecture、code、comparison_controls、dataset、engineering_risk、environment、metrics、minimum_scope、resources、unknowns、workflow |
| unsupported_claim | 2011.04863 | low | 否 | The analysis states the spatial path uses a CNN on RGB frames and the temporal path uses 'the same CNN without weight sharing' on residual frames, and that 'RGB frames and residual frames are processed by the spatial and temporal networks respectively.' The supplied p0044 quote confirms the two-path architecture and non-weight sharing, but the explicit assignment of RGB->spatial and residual->temporal is only partially entailed; the quote is truncated mid-sentence at 'residual'. The mapping is plausible but not fully stated in the supplied excerpt. |
| scope_overreach | 2011.04863 | medium | 是 | The analysis asserts dataset details (12,567 clips, 19 views, three sites, 30 days, four seasons, two years, daytime, diverse weather/lighting) as a single dataset entry. The supplied p0075 quote only supports '12,567 clips with 19 distinct views from cameras on three sites that monitored three different industrial facilities.' The 30-day/four-season/two-year/daytime/weather details are not in the supplied evidence. |
| unsupported_claim | 2011.04863 | medium | 是 | The analysis claims the framework was 'also tested with other backbone models such as MobileNetv2' and lists this as experimental evidence and ablation. No supplied evidence paragraph (p0001, p0039, p0044, p0051, p0052, p0060, p0065, p0070, p0073, p0075, p0077, p0107) mentions MobileNetv2 or alternative backbones. |
| unsupported_claim | 2011.04863 | low | 否 | The analysis states 'The code will be available at: https://github.com/Caoyichao/STCNet' is in the abstract, but the assessment marks code_availability as 'not_provided' and code_url absent while the abstract text does contain the code URL. This is an internal inconsistency between the analysis and the assessment regarding code availability. |
| unsupported_claim | 2011.04863 | low | 否 | The assessment's reproduction_risks and unknowns assert that 'no training schedule (epochs, iterations, learning-rate decay)' and 'alpha expanding coefficient' are undisclosed. The supplied p0051 quote does mention alpha as an expanding coefficient but gives no value; this is consistent, but the claim that no learning-rate decay is disclosed cannot be verified from the supplied excerpts alone (only p0077 is given, which does not cover schedule). Marked as inferred rather than verified. |
| unsupported_claim | 2011.04863 | low | 否 | The assessment dimension 'hardware' cites evidence_refs ['2011.04863'] generically rather than the specific paragraph p0073 that contains the hardware statement. The hardware claim itself is supported by p0073, but the citation is imprecise. |
| analysis_claim_unsupported | 2011.04863 | high | 是 | c005：数值 ['6.2'] 未出现在被引证据中；STCNet achieves a 6.2% improvement over the best competitors on the RISE dataset. |

**无来源断言**

- RISE dataset spans 30 days across four seasons in two years in the daytime under diverse weather and lighting conditions (not in supplied p0075 excerpt)
- The framework was also tested with other backbone models such as MobileNetv2 (no supplied evidence)
- RGB frames and residual frames are processed by the spatial and temporal networks respectively (only partially entailed by truncated p0044 quote)
- The analysis states the spatial path uses a CNN on RGB frames and the temporal path uses 'the same CNN without weight sharing' on residual frames, and that 'RGB frames and residual frames are processed by the spatial and temporal networks respectively.' The supplied p0044 quote confirms the two-path architecture and non-weight sharing, but the explicit assignment of RGB->spatial and residual->temporal is only partially entailed; the quote is truncated mid-sentence at 'residual'. The mapping is plausible but not fully stated in the supplied excerpt.
- The analysis claims the framework was 'also tested with other backbone models such as MobileNetv2' and lists this as experimental evidence and ablation. No supplied evidence paragraph (p0001, p0039, p0044, p0051, p0052, p0060, p0065, p0070, p0073, p0075, p0077, p0107) mentions MobileNetv2 or alternative backbones.
- The analysis states 'The code will be available at: https://github.com/Caoyichao/STCNet' is in the abstract, but the assessment marks code_availability as 'not_provided' and code_url absent while the abstract text does contain the code URL. This is an internal inconsistency between the analysis and the assessment regarding code availability.
- The assessment's reproduction_risks and unknowns assert that 'no training schedule (epochs, iterations, learning-rate decay)' and 'alpha expanding coefficient' are undisclosed. The supplied p0051 quote does mention alpha as an expanding coefficient but gives no value; this is consistent, but the claim that no learning-rate decay is disclosed cannot be verified from the supplied excerpts alone (only p0077 is given, which does not cover schedule). Marked as inferred rather than verified.
- The assessment dimension 'hardware' cites evidence_refs ['2011.04863'] generically rather than the specific paragraph p0073 that contains the hardware statement. The hardware claim itself is supported by p0073, but the citation is imprecise.

**缺失证据**

- Evidence paragraph supporting MobileNetv2 / alternative backbone experiments
- Evidence paragraph supporting full RISE dataset description (30 days, four seasons, two years, daytime, weather/lighting)
- Evidence for the claim that no learning-rate decay schedule is disclosed (only p0077 supplied)
- Evidence for the value of alpha (only symbolic mention in p0051)

**结论级核验**

| 结论 ID | 判定 | 来源 | 理由 |
| --- | --- | --- | --- |
| 2011.04863:c001 | 已验证 | model | p0044 explicitly states the two-path architecture with spatial CNN for texture and a same CNN (non-weight sharing) for motion features; the RGB/residual mapping is consistent with the truncated quote. |
| 2011.04863:c002 | 已验证 | model | p0051 states beta = 255 in experiments and its overflow-prevention function. |
| 2011.04863:c003 | 已验证 | model | p0075 gives these exact figures. |
| 2011.04863:c004 | 已验证 | model | p0077 lists these exact hyperparameters and backbone. |
| 2011.04863:c005 | 超出证据范围 | deterministic | 数值 ['6.2'] 未出现在被引证据中 |
| 2011.04863:c006 | 明确无法确定 | model | Explicitly marked unknown; the abstract reports only a relative percentage without naming a metric. |
| 2011.04863:c007 | 明确无法确定 | model | Explicitly marked unknown; supplied dataset and implementation paragraphs give no split protocol. |
| 2011.04863:c008 | 已验证 | model | p0065 states the variant exists and points to Section IV-D for results. |

**需人工复核的结论**

- 无

## 7. 研究建议

- **优先复现**：STCNet: Spatio-Temporal Cross Network for Industrial Smoke Detection（代码或数据信息相对完整）
- **下一步**：获取并解析 PDF 全文后，重新核验当前基于摘要的结论。

## 8. 局限性与待补充证据

- 论文元数据与摘要来自 **arXiv API**；arXiv 不覆盖全部学术出版物，“未检索到”不代表该领域没有相关论文。
- 部分论文已解析全文文本，但表格、公式与图表未单独解析；页码为 PDF 页面序号。
- 论文候选集的相关性排序是关键词启发式（标题/关键词/摘要加权）；全文段落检索可另行选择关键词、BM25、向量或混合模式。
- 复现难度是基于元数据的初步估计，未经实际复现验证。
- 待补充证据：Evidence paragraph supporting MobileNetv2 / alternative backbone experiments；Evidence paragraph supporting full RISE dataset description (30 days, four seasons, two years, daytime, weather/lighting)；Evidence for the claim that no learning-rate decay schedule is disclosed (only p0077 supplied)；Evidence for the value of alpha (only symbolic mention in p0051)
