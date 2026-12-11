# ResearchPilot 研究报告

> **测试夹具声明**：本报告使用 `[TEST FIXTURE ONLY]` 标记的人工测试论文与段落，仅验证 ResearchPilot 的工程流程、证据定位与报告渲染。它不代表真实论文分析质量、真实检索效果或任何学术结论。

- **请求 ID**：`f6cf006636cf`
- **生成时间**：2026-10-17T19:09:39+08:00
- **工作流状态**：`report_ready`
- **证据返工次数**：0

## 1. 研究问题概述

**研究问题**：How does temporal attention affect smoke detection?

**主题**：How does temporal attention affect smoke detection?　**年份范围**：2024–2026

**研究目标**

- 梳理 How does temporal attention affect smoke detection? 的主要方法与证据

**约束**

- 仅使用检索到的论文元数据与摘要
- 证据核验范围限于标题与摘要，不涉及全文
- 不引用未提供的外部来源

## 2. 检索范围与数据来源

- **数据来源**：当前检索结果为本地模拟数据集，来源域名 example.invalid 不可解析，不代表任何真实发表文献。
- **候选论文数**：1
- **检索状态**：`ok`（候选池 1 条，最终返回 1 条）
- **检索查询**：How does temporal attention affect smoke detection
- **证据范围**：全文段落 + 标题摘要
- **证据分层**：全文段落、摘要、外部来源（仅链接，未读取）与模型推断分别标记；推断不能当作原文事实。
- **全文获取**：1/1 篇已解析（3 页 / 9 段）；失败或不可用 0 篇

## 3. 候选论文列表

| # | 标题 | 年份 | 来源 | 论文 ID | 摘要页 | PDF |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | [TEST FIXTURE ONLY] Temporal Smoke Detection | 2025 | test_fixture | `stage5-test-only-001` | [摘要页](https://example.invalid/stage5/test-only) | [PDF](https://example.invalid/stage5/test-only.pdf) |

## 4. 论文方法与贡献对比

### [TEST FIXTURE ONLY] Temporal Smoke Detection

- **作者**：Fixture Author
- **来源**：`test_fixture`（模拟数据）
- **论文 ID**：`stage5-test-only-001`
- **摘要页**：https://example.invalid/stage5/test-only
- **PDF**：https://example.invalid/stage5/test-only.pdf
- **当前分析依据**：全文段落节选 9 段（可追溯到页码；并非整篇排版、图表或公式核验）

> 以下字段由模型基于**全文段落节选**归纳；状态 `supported` 表示原文直接支持，`inferred` 表示推断，`unknown` 表示现有材料无法确定。

- **研究背景**：Early smoke detection is critical for fire safety, but visual conditions can change rapidly across scenes.
- **研究问题**：We study smoke detection under limited annotation budgets and propose a lightweight temporal detector for early wildfire smoke recognition.
- **已有方法不足**：Prior single-frame detectors are limited under low illumination and often miss small distant plumes.
- **核心创新**：We study smoke detection under limited annotation budgets and propose a lightweight temporal detector for early wildfire smoke recognition.
- **方法**：We study smoke detection under limited annotation budgets and propose a lightweight temporal detector for early wildfire smoke recognition. The architecture combines a MobileNetV3 encoder with a temporal attention module that aggregates three consecutive frames.
- **架构与信息流**：We study smoke detection under limited annotation budgets and propose a lightweight temporal detector for early wildfire smoke recognition. The architecture combines a MobileNetV3 encoder with a temporal attention module that aggregates three consecutive frames.
- **关键模块**：We study smoke detection under limited annotation budgets and propose a lightweight temporal detector for early wildfire smoke recognition.；The architecture combines a MobileNetV3 encoder with a temporal attention module that aggregates three consecutive frames.
- **数据集及用途**：We evaluate on SmokeBench using accuracy and F1, with a fixed 70/15/15 train/validation/test split.
- **实验设置**：We evaluate on SmokeBench using accuracy and F1, with a fixed 70/15/15 train/validation/test split.
- **评价指标**：accuracy；f1；fps
- **主要结果**：The model reports 93.5% accuracy and 0.91 F1 on the SmokeBench test split.；The system runs at 42 FPS on a single GPU, but training duration and software versions are not reported.
- **消融实验**：An ablation without temporal attention reduces accuracy to 87.2% on the same test split.
- **局限性**：A limitation is sensitivity to night-time illumination and small distant plumes.
- **尚未回答的问题**：所选材料明确未报告训练时长或部分实现细节
- **证据引用**：stage5-test-only-001；https://example.invalid/stage5/test-only；stage5-test-only-001#p0001；stage5-test-only-001#p0004；stage5-test-only-001#p0005；stage5-test-only-001#p0006；stage5-test-only-001#p0007；stage5-test-only-001#p0002；stage5-test-only-001#p0003；stage5-test-only-001#p0008；stage5-test-only-001#p0009
- **置信度（启发式）**：0.65（自评分数，非统计校准概率）

**结论级证据状态**

| 结论 ID | 类型 | 状态 | 结论 | 证据锚点 |
| --- | --- | --- | --- | --- |
| c001 | background | 原文直接支持 | Early smoke detection is critical for fire safety, but visual conditions can change rapidly across scenes. | stage5-test-only-001#p0002 |
| c002 | problem | 原文直接支持 | We study smoke detection under limited annotation budgets and propose a lightweight temporal detector for early wildfire smoke recognition. | stage5-test-only-001#p0001 |
| c003 | prior_limitation | 原文直接支持 | Prior single-frame detectors are limited under low illumination and often miss small distant plumes. | stage5-test-only-001#p0003 |
| c004 | method | 原文直接支持 | The architecture combines a MobileNetV3 encoder with a temporal attention module that aggregates three consecutive frames. | stage5-test-only-001#p0004 |
| c005 | dataset | 原文直接支持 | We evaluate on SmokeBench using accuracy and F1, with a fixed 70/15/15 train/validation/test split. | stage5-test-only-001#p0005 |
| c006 | result | 原文直接支持 | The model reports 93.5% accuracy and 0.91 F1 on the SmokeBench test split. | stage5-test-only-001#p0006 |
| c007 | result | 原文直接支持 | The system runs at 42 FPS on a single GPU, but training duration and software versions are not reported. | stage5-test-only-001#p0009 |
| c008 | ablation | 原文直接支持 | An ablation without temporal attention reduces accuracy to 87.2% on the same test split. | stage5-test-only-001#p0007 |
| c009 | limitation | 原文直接支持 | A limitation is sensitivity to night-time illumination and small distant plumes. | stage5-test-only-001#p0008 |
| c010 | metric | 原文直接支持 | Reported metric: accuracy | stage5-test-only-001#p0005 |
| c011 | metric | 原文直接支持 | Reported metric: f1 | stage5-test-only-001#p0005 |
| c012 | metric | 原文直接支持 | Reported metric: fps | stage5-test-only-001#p0009 |

**原文证据**

- `stage5-test-only-001#p0001`（全文段落 · abstract · p.1）：「We study smoke detection under limited annotation budgets and propose a lightweight temporal detector for early wildfire smoke recognition.」
- `stage5-test-only-001#p0004`（全文段落 · method · p.2）：「The architecture combines a MobileNetV3 encoder with a temporal attention module that aggregates three consecutive frames.」
- `stage5-test-only-001#p0005`（全文段落 · experiments · p.2）：「We evaluate on SmokeBench using accuracy and F1, with a fixed 70/15/15 train/validation/test split.」
- `stage5-test-only-001#p0006`（全文段落 · results · p.2）：「The model reports 93.5% accuracy and 0.91 F1 on the SmokeBench test split.」
- `stage5-test-only-001#p0007`（全文段落 · results · p.2）：「An ablation without temporal attention reduces accuracy to 87.2% on the same test split.」

## 5. 复现难度与风险对比

| 论文 | 代码 | 数据集 | 算力需求 | 难度 | 主要风险 |
| --- | --- | --- | --- | --- | --- |
| [TEST FIXTURE ONLY] Temporal Smoke Detection | not_provided | mentioned_in_abstract | The system runs at 42 FPS on a single GPU, but training duration and software versions are not reported. | hard | 论文未提供代码链接，需要自行实现；代码仓库与数据集的可访问性尚未实际检查 |

### [TEST FIXTURE ONLY] Temporal Smoke Detection

- **代码状态**：not_provided / 访问性 not_checked
- **数据集状态**：mentioned_in_abstract / 访问性 not_checked
- **许可状态**：unknown
- **建议**：建议先补充代码或数据获取信息，再决定是否投入复现。

| 维度 | 信息来源 | 评估 | 证据 |
| --- | --- | --- | --- |
| code | 论文明确提供 | 元数据未提供代码仓库链接 | stage5-test-only-001 |
| dataset | 论文明确提供 | 摘要提及数据集；获取方式与许可尚未确认 | stage5-test-only-001 |
| environment | 论文明确提供 | The system runs at 42 FPS on a single GPU, but training duration and software versions are not reported. | stage5-test-only-001 |
| architecture | 论文明确提供 | We study smoke detection under limited annotation budgets and propose a lightweight temporal detector for early wildfire smoke recognition.；The architecture combines a MobileNetV3 encoder with a temporal attention module that aggregates three consecutive frames. | stage5-test-only-001 |
| workflow | 论文明确提供 | We evaluate on SmokeBench using accuracy and F1, with a fixed 70/15/15 train/validation/test split.；The model reports 93.5% accuracy and 0.91 F1 on the SmokeBench test split. | stage5-test-only-001 |
| metrics | 论文明确提供 | 可计算指标候选：accuracy、f1、fps | stage5-test-only-001 |
| hardware | 论文明确提供 | The system runs at 42 FPS on a single GPU, but training duration and software versions are not reported. | stage5-test-only-001 |
| resources | 估计（非事实） | 未估算具体显存、训练时长或费用；需要实测或作者说明。 | stage5-test-only-001 |
| engineering_risk | 估计（非事实） | 论文未提供代码链接，需要自行实现；代码仓库与数据集的可访问性尚未实际检查 | stage5-test-only-001 |
| minimum_scope | 估计（非事实） | 先复现数据加载、模型前向与单一评价指标；暂不扩展到全部实验。 | stage5-test-only-001 |
| comparison_controls | 估计（非事实） | 比较时需固定数据划分、预处理、评价指标与运行环境。 | stage5-test-only-001 |
| unknowns | 尚未核实 | 代码可访问性、数据许可、环境版本、训练流程和硬件需求仍待核实。 | — |

**尚未确认**

- 代码仓库是否可访问
- 数据集获取方式与许可
- 环境依赖与关键版本
- 训练、验证、测试流程
- 硬件、显存与训练时长

**下一步调查**

- 核对代码仓库能否匿名访问及许可
- 确认数据集下载、申请与许可条款
- 从全文或仓库补齐环境版本与训练流程
- 在目标硬件上做最小前向/训练计时

## 6. 证据核验结果

- **核验结论**：通过
- **核验范围**：全文段落（`fulltext`）；未读取图表、公式或网页
- **是否建议返工**：否
- **核验摘要**：离线规则未发现机械错误；语义支持仍需人工复核。
- **引用核验计数**：已验证 15；无效 0；不匹配 0；需复核 0
- **语义支持说明**：语义支持判定来自模型复核或确定性规则，用于辅助人工判断，不构成绝对事实。

**问题清单**

_未发现问题。_

**无来源断言**

- 无

**缺失证据**

- 无

**结论级核验**

| 结论 ID | 判定 | 来源 | 理由 |
| --- | --- | --- | --- |
| stage5-test-only-001:c001 | 已验证 | model | 离线语义规则判断引用与结论直接相关 |
| stage5-test-only-001:c002 | 已验证 | model | 离线语义规则判断引用与结论直接相关 |
| stage5-test-only-001:c003 | 已验证 | model | 离线语义规则判断引用与结论直接相关 |
| stage5-test-only-001:c004 | 已验证 | model | 离线语义规则判断引用与结论直接相关 |
| stage5-test-only-001:c005 | 已验证 | model | 离线语义规则判断引用与结论直接相关 |
| stage5-test-only-001:c006 | 已验证 | model | 离线语义规则判断引用与结论直接相关 |
| stage5-test-only-001:c007 | 已验证 | model | 离线语义规则判断引用与结论直接相关 |
| stage5-test-only-001:c008 | 已验证 | model | 离线语义规则判断引用与结论直接相关 |

**需人工复核的结论**

- 无

## 7. 研究建议

- **谨慎复现**：[TEST FIXTURE ONLY] Temporal Smoke Detection（存在代码/数据/算力信息缺口）
- **下一步**：接入真实学术 API 与全文后，重新执行本工作流以替换模拟结论。

## 8. 局限性与待补充证据

- 论文数据为**模拟数据**，不代表真实发表文献。
- 部分论文已解析全文文本，但表格、公式与图表未单独解析；页码为 PDF 页面序号。
- 未接入真实学术 API，检索结果不代表领域研究现状。
- 论文候选集的相关性排序是关键词启发式；全文段落检索可另行选择关键词、BM25、向量或混合模式。
- 复现难度是基于元数据的启发式判断，未经实际复现验证。
