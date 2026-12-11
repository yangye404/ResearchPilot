# ResearchPilot 研究报告

> **数据来源声明**：本报告基于**本地模拟论文数据集**生成，所有 `source_url` 均指向不可解析的 `example.invalid` 域名。**这不是真实文献调研结果**，不得用于学术引用或事实判断。

- **请求 ID**：`312c087e3f0d`
- **生成时间**：2026-10-17T13:30:19+08:00
- **工作流状态**：`report_ready`
- **证据返工次数**：0

## 1. 研究问题概述

**研究问题**：How do temporal features improve wildfire smoke detection?

**主题**：How do temporal features improve wildfire smoke detection?　**年份范围**：2024–2026

**研究目标**

- 梳理 How do temporal features improve wildfire smoke detection? 的主要方法与证据

**约束**

- 仅使用检索到的论文元数据与摘要
- 证据核验范围限于标题与摘要，不涉及全文
- 不引用未提供的外部来源

## 2. 检索范围与数据来源

- **数据来源**：当前检索结果为本地模拟数据集，来源域名 example.invalid 不可解析，不代表任何真实发表文献。
- **候选论文数**：3
- **检索状态**：`ok`（候选池 7 条，最终返回 3 条）
- **检索查询**：How do temporal features improve wildfire smoke detection
- **证据范围**：仅标题与摘要（`abstract_only`）
- **全文获取**：0/3 篇已解析（0 页 / 0 段）；失败或不可用 3 篇

## 3. 候选论文列表

| # | 标题 | 年份 | 来源 | 论文 ID | 摘要页 | PDF |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | Deep Learning for Early Smoke Detection in Surveillance Video | 2024 | mock | `mock-smoke-2024-01` | [摘要页](https://example.invalid/mock-papers/mock-smoke-2024-01) | — |
| 2 | Transformer-Based Smoke Detection with Limited Annotations | 2026 | mock | `mock-smoke-2026-07` | [摘要页](https://example.invalid/mock-papers/mock-smoke-2026-07) | — |
| 3 | 轻量化深度学习烟雾检测方法研究 | 2025 | mock | `mock-smoke-2025-02` | [摘要页](https://example.invalid/mock-papers/mock-smoke-2025-02) | — |

## 4. 论文方法与贡献对比

### Deep Learning for Early Smoke Detection in Surveillance Video

- **作者**：Li Wei、Chen Yu、Zhang Hao
- **来源**：`mock`（模拟数据）
- **论文 ID**：`mock-smoke-2024-01`
- **摘要页**：https://example.invalid/mock-papers/mock-smoke-2024-01
- **当前分析依据**：仅基于标题与摘要；**未获取或解析全文**

> 以下字段由模型基于**摘要**归纳，措辞可能与原文不同；无法从摘要判断的内容标记为“未在摘要中明确说明”。

- **研究问题**：Early smoke detection is critical for fire safety.
- **方法**：We propose a lightweight spatiotemporal network that combines a MobileNetV3 backbone with a temporal attention module.
- **主要贡献**：We propose a lightweight spatiotemporal network that combines a MobileNetV3 backbone with a temporal attention module.
- **实验证据**：On the public SmokeBench dataset, the method reports 94.2% accuracy and 12 FPS on a single RTX 3060 GPU.
- **局限性**：The main limitation is sensitivity to night-time illumination.
- **证据引用**：mock-smoke-2024-01；https://example.invalid/mock-papers/mock-smoke-2024-01
- **置信度（启发式）**：0.65（自评分数，非统计校准概率）

### Transformer-Based Smoke Detection with Limited Annotations

- **作者**：H. Tanaka、Y. Sato
- **来源**：`mock`（模拟数据）
- **论文 ID**：`mock-smoke-2026-07`
- **摘要页**：https://example.invalid/mock-papers/mock-smoke-2026-07
- **当前分析依据**：仅基于标题与摘要；**未获取或解析全文**

> 以下字段由模型基于**摘要**归纳，措辞可能与原文不同；无法从摘要判断的内容标记为“未在摘要中明确说明”。

- **研究问题**：We study smoke detection under limited annotation budgets using a vision transformer backbone.
- **方法**：未在摘要中明确说明方法
- **主要贡献**：未在摘要中明确说明
- **实验证据**：The paper reports results on a dataset that is not released publicly and does not provide training cost details.
- **局限性**：We study smoke detection under limited annotation budgets using a vision transformer backbone.
- **证据引用**：mock-smoke-2026-07；https://example.invalid/mock-papers/mock-smoke-2026-07
- **置信度（启发式）**：0.65（自评分数，非统计校准概率）

### 轻量化深度学习烟雾检测方法研究

- **作者**：王明、李静
- **来源**：`mock`（模拟数据）
- **论文 ID**：`mock-smoke-2025-02`
- **摘要页**：https://example.invalid/mock-papers/mock-smoke-2025-02
- **当前分析依据**：仅基于标题与摘要；**未获取或解析全文**

> 以下字段由模型基于**摘要**归纳，措辞可能与原文不同；无法从摘要判断的内容标记为“未在摘要中明确说明”。

- **研究问题**：针对现有烟雾检测模型参数量大的问题，本文提出一种轻量化卷积网络。
- **方法**：针对现有烟雾检测模型参数量大的问题，本文提出一种轻量化卷积网络。 我们在自建烟雾数据集上进行实验，模型参数量减少约 40%。
- **主要贡献**：针对现有烟雾检测模型参数量大的问题，本文提出一种轻量化卷积网络。
- **实验证据**：我们在自建烟雾数据集上进行实验，模型参数量减少约 40%。；摘要未给出具体精度数值，也未说明训练所使用的硬件配置。
- **局限性**：摘要未给出具体精度数值，也未说明训练所使用的硬件配置。
- **证据引用**：mock-smoke-2025-02；https://example.invalid/mock-papers/mock-smoke-2025-02
- **置信度（启发式）**：0.45（自评分数，非统计校准概率）

## 5. 复现难度与风险对比

| 论文 | 代码 | 数据集 | 算力需求 | 难度 | 主要风险 |
| --- | --- | --- | --- | --- | --- |
| Deep Learning for Early Smoke Detection in Surveillance Video | available | mentioned_in_abstract | On the public SmokeBench dataset, the method reports 94.2% accuracy and 12 FPS on a single RTX 3060 GPU.；Training takes about 6 hours. | medium | 摘要信息有限，实际复现成本仍需全文确认 |
| Transformer-Based Smoke Detection with Limited Annotations | not_provided | mentioned_in_abstract | The paper reports results on a dataset that is not released publicly and does not provide training cost details. | hard | 论文未提供代码链接，需要自行实现 |
| 轻量化深度学习烟雾检测方法研究 | not_provided | mentioned_in_abstract | 摘要未给出具体精度数值，也未说明训练所使用的硬件配置。 | hard | 论文未提供代码链接，需要自行实现 |

## 6. 证据核验结果

- **核验结论**：通过
- **核验范围**：仅标题与摘要（`abstract_only`）；未读取全文、图表或网页
- **是否建议返工**：否
- **核验摘要**：未在标题与摘要范围内发现无来源的结论。核验范围仅限摘要。

**问题清单**

_未发现问题。_

**无来源断言**

- 无

**缺失证据**

- 无

## 7. 研究建议

- **优先复现**：Deep Learning for Early Smoke Detection in Surveillance Video（代码或数据信息相对完整）
- **谨慎复现**：Transformer-Based Smoke Detection with Limited Annotations、轻量化深度学习烟雾检测方法研究（存在代码/数据/算力信息缺口）
- **下一步**：接入真实学术 API 与全文后，重新执行本工作流以替换模拟结论。

## 8. 局限性与待补充证据

- 论文数据为**模拟数据**，不代表真实发表文献。
- 只有标题与摘要，没有全文、实验表格或附录，核验结论仅限摘要范围。
- 未接入真实学术 API，检索结果不代表领域研究现状。
- 复现难度是基于元数据的启发式判断，未经实际复现验证。
