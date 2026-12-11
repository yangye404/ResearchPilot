# ResearchPilot 研究报告

> **数据来源声明**：本报告基于**本地模拟论文数据集**生成，所有 `source_url` 均指向不可解析的 `example.invalid` 域名。**这不是真实文献调研结果**，不得用于学术引用或事实判断。

- **请求 ID**：`39c51c3e667d`
- **生成时间**：2026-10-17T11:36:35+08:00
- **工作流状态**：`report_ready`
- **证据返工次数**：1

## 1. 研究问题概述

**研究问题**：分析 2024—2026 年深度学习烟雾检测研究，比较不同方法的特点，并评估这些论文的复现难度。

**主题**：深度学习烟雾检测　**年份范围**：2024–2026

**研究目标**

- 梳理 2024—2026 年深度学习烟雾检测的代表性研究与方法
- 比较不同方法的技术特点、网络架构与创新点
- 评估各论文的复现难度，包括数据可得性、代码开源情况与实验配置
- 总结该领域的研究趋势与可复现性现状

**约束**

- 时间范围限定为 2024—2026 年
- 聚焦深度学习方法
- 需比较方法特点
- 需评估论文复现难度

## 2. 检索范围与数据来源

- **数据来源**：当前检索结果为本地模拟数据集，来源域名 example.invalid 不可解析，不代表任何真实发表文献。
- **候选论文数**：3
- **检索状态**：`ok`（远程候选 7 条，最终返回 3 条）
- **检索查询**：deep learning smoke detection 2024 2025 2026；smoke detection transformer deep learning 2025；wildfire smoke detection deep learning 2024 2025；video smoke detection deep learning 2025
- **证据范围**：仅标题与摘要（`abstract_only`）

## 3. 候选论文列表

| # | 标题 | 年份 | 来源 | 论文 ID | 摘要页 | PDF |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | Deep Learning for Early Smoke Detection in Surveillance Video | 2024 | mock | `mock-smoke-2024-01` | [摘要页](https://example.invalid/mock-papers/mock-smoke-2024-01) | — |
| 2 | 轻量化深度学习烟雾检测方法研究 | 2025 | mock | `mock-smoke-2025-02` | [摘要页](https://example.invalid/mock-papers/mock-smoke-2025-02) | — |
| 3 | Transformer-Based Smoke Detection with Limited Annotations | 2026 | mock | `mock-smoke-2026-07` | [摘要页](https://example.invalid/mock-papers/mock-smoke-2026-07) | — |

## 4. 论文方法与贡献对比

### Deep Learning for Early Smoke Detection in Surveillance Video

- **作者**：Li Wei、Chen Yu、Zhang Hao
- **来源**：`mock`（模拟数据）
- **论文 ID**：`mock-smoke-2024-01`
- **摘要页**：https://example.invalid/mock-papers/mock-smoke-2024-01
- **当前分析依据**：仅基于标题与摘要；**未获取或解析全文**

> 以下字段由模型基于**摘要**归纳，措辞可能与原文不同；无法从摘要判断的内容标记为“未在摘要中明确说明”。

- **研究问题**：监控视频中的早期烟雾检测对消防安全至关重要；论文针对该任务提出方法，并指出夜间光照敏感性是主要局限。
- **方法**：提出一种轻量级时空网络，将 MobileNetV3 主干网络与时间注意力模块相结合。
- **主要贡献**：提出一种结合 MobileNetV3 主干与时间注意力模块的轻量级时空网络，用于监控视频早期烟雾检测；在公开 SmokeBench 数据集上报告 94.2% 准确率，单张 RTX 3060 GPU 上达到 12 FPS；训练耗时约 6 小时
- **实验证据**：在公开 SmokeBench 数据集上报告 94.2% 准确率；单张 RTX 3060 GPU 上达到 12 FPS；训练耗时约 6 小时
- **局限性**：对夜间光照敏感
- **证据引用**：mock-smoke-2024-01；https://example.invalid/mock-papers/mock-smoke-2024-01；10.0000/mock.2024.01
- **置信度（启发式）**：0.9（自评分数，非统计校准概率）

### 轻量化深度学习烟雾检测方法研究

- **作者**：王明、李静
- **来源**：`mock`（模拟数据）
- **论文 ID**：`mock-smoke-2025-02`
- **摘要页**：https://example.invalid/mock-papers/mock-smoke-2025-02
- **当前分析依据**：仅基于标题与摘要；**未获取或解析全文**

> 以下字段由模型基于**摘要**归纳，措辞可能与原文不同；无法从摘要判断的内容标记为“未在摘要中明确说明”。

- **研究问题**：现有烟雾检测模型参数量大。
- **方法**：提出一种轻量化卷积网络，并在自建烟雾数据集上进行实验。
- **主要贡献**：提出一种轻量化卷积网络以应对现有烟雾检测模型参数量大的问题；在自建烟雾数据集上进行实验，模型参数量减少约 40%
- **实验证据**：在自建烟雾数据集上进行实验，模型参数量减少约 40%；摘要未给出具体精度数值，也未说明训练所使用的硬件配置
- **局限性**：未在摘要中明确说明
- **证据引用**：mock-smoke-2025-02；https://example.invalid/mock-papers/mock-smoke-2025-02
- **置信度（启发式）**：0.4（自评分数，非统计校准概率）

### Transformer-Based Smoke Detection with Limited Annotations

- **作者**：H. Tanaka、Y. Sato
- **来源**：`mock`（模拟数据）
- **论文 ID**：`mock-smoke-2026-07`
- **摘要页**：https://example.invalid/mock-papers/mock-smoke-2026-07
- **当前分析依据**：仅基于标题与摘要；**未获取或解析全文**

> 以下字段由模型基于**摘要**归纳，措辞可能与原文不同；无法从摘要判断的内容标记为“未在摘要中明确说明”。

- **研究问题**：在标注预算有限（limited annotation budgets）的条件下进行烟雾检测。
- **方法**：使用视觉 Transformer（vision transformer）骨干网络进行烟雾检测。
- **主要贡献**：研究标注预算有限条件下的烟雾检测问题；采用视觉 Transformer 骨干网络
- **实验证据**：未提供（摘要中未说明实验设置或结果）
- **局限性**：所用数据集未公开（not released publicly）；未提供训练成本细节（does not provide training cost details）；未提及代码仓库（No code repository is mentioned）
- **证据引用**：mock-smoke-2026-07；https://example.invalid/mock-papers/mock-smoke-2026-07
- **置信度（启发式）**：0.6（自评分数，非统计校准概率）

## 5. 复现难度与风险对比

| 论文 | 代码 | 数据集 | 算力需求 | 难度 | 主要风险 |
| --- | --- | --- | --- | --- | --- |
| Deep Learning for Early Smoke Detection in Surveillance Video | available | mentioned_in_abstract | Single RTX 3060 GPU; training takes about 6 hours | medium | Dataset SmokeBench is only mentioned in the abstract; no dataset link is provided；Reported performance is sensitive to night-time illumination, which may be hard to replicate without the original lighting conditions；Temporal attention module details are not described in the abstract；Results are from a simulated mock paper and may not correspond to a real publication |
| 轻量化深度学习烟雾检测方法研究 | not_provided | mentioned_in_abstract | unknown | unknown | 自建烟雾数据集未公开，数据获取与构建方式不明；未提供代码链接，模型实现细节无法直接复用；摘要未给出具体精度数值，难以验证复现效果；未说明训练硬件配置，实验环境无法对齐 |
| Transformer-Based Smoke Detection with Limited Annotations | not_provided | not_provided | unknown | hard | No code repository is mentioned, so the implementation must be recreated from the abstract alone；The dataset is not released publicly, so the reported results cannot be verified on the same data；Training cost details are not provided, so compute requirements are unknown；The abstract gives no architectural details beyond a vision transformer backbone；The abstract gives no hyperparameters or training procedure details |

## 6. 证据核验结果

- **核验结论**：通过（无高危/需返工问题，但仍存在提示项）
- **核验范围**：仅标题与摘要（`abstract_only`），未读取全文、PDF 或网页
- **是否建议返工**：否
- **核验摘要**：All three papers' analyses and reproduction assessments are broadly consistent with the supplied titles and abstracts. Method descriptions, reported metrics (94.2% accuracy, 12 FPS, ~6 hours training, ~40% parameter reduction), and stated limitations (night-time sensitivity, non-public dataset, no code mention, missing training cost) all appear in the abstracts. Minor overreach exists where code availability for mock-smoke-2024-01 is treated as abstract-supported (it derives from a mock code_url metadata field) and where mock-smoke-2026-07 is said to require reimplementation from the abstract alone. No full text, PDF, or web sources were consulted; verification is limited to abstract_only scope.

**问题清单**

| 类型 | 论文 | 严重度 | 需要返工 | 说明 |
| --- | --- | --- | --- | --- |
| overreach_from_abstract | mock-smoke-2024-01 | low | 否 | The assessment states 'Code is available via the supplied code_url' and treats code_availability as 'available'. The abstract itself does not mention any code repository; the code_url is a metadata field (example.invalid mock URL), not abstract evidence. The recommendation should be framed as metadata-based, not abstract-supported. |
| unsupported_inference | mock-smoke-2024-01 | low | 否 | The reproduction risk 'Temporal attention module details are not described in the abstract' is a valid observation, but the assessment's claim that reproduction is 'feasible' relies on code availability that is not evidenced in the abstract; feasibility should be conditioned on the mock code_url only. |
| unsupported_inference | mock-smoke-2026-07 | low | 否 | The assessment lists 'The abstract gives no hyperparameters or training procedure details' as a reproduction risk. The abstract indeed omits these, but the assessment also asserts 'the implementation must be recreated from the abstract alone' — this is an inference beyond the abstract, which only says no code repository is mentioned (code could exist elsewhere). |
| scope_mismatch | — | low | 否 | The research plan asks for cross-paper comparison of method characteristics and an overall reproducibility trend summary, but the supplied analyses/assessments are per-paper only; no comparative synthesis is present. This is a gap relative to the stated research goals, though within abstract-only scope it may be acceptable. |

**无来源断言**

- mock-smoke-2024-01: 'Code is available via the supplied code_url' — code availability is not stated in the abstract; only a mock metadata URL is supplied.
- mock-smoke-2026-07: 'the implementation must be recreated from the abstract alone' — the abstract only states no code repository is mentioned, not that no implementation exists.
- The reproduction risk 'Temporal attention module details are not described in the abstract' is a valid observation, but the assessment's claim that reproduction is 'feasible' relies on code availability that is not evidenced in the abstract; feasibility should be conditioned on the mock code_url only.
- The assessment lists 'The abstract gives no hyperparameters or training procedure details' as a reproduction risk. The abstract indeed omits these, but the assessment also asserts 'the implementation must be recreated from the abstract alone' — this is an inference beyond the abstract, which only says no code repository is mentioned (code could exist elsewhere).

**缺失证据**

- No abstract-level evidence of code release for mock-smoke-2024-01 (code_url is a mock metadata field, not abstract content).
- No comparative synthesis across the three papers addressing the research goal of comparing method characteristics.
- No abstract-level dataset link or access conditions for SmokeBench in mock-smoke-2024-01.

## 7. 研究建议

- **优先复现**：Deep Learning for Early Smoke Detection in Surveillance Video（代码或数据信息相对完整）
- **谨慎复现**：轻量化深度学习烟雾检测方法研究、Transformer-Based Smoke Detection with Limited Annotations（存在代码/数据/算力信息缺口）
- **下一步**：接入真实学术 API 与全文后，重新执行本工作流以替换模拟结论。

## 8. 局限性与待补充证据

- 论文数据为**模拟数据**，不代表真实发表文献。
- 只有标题与摘要，没有全文、实验表格或附录，核验结论仅限摘要范围。
- 未接入真实学术 API，检索结果不代表领域研究现状。
- 复现难度是基于元数据的启发式判断，未经实际复现验证。
- 待补充证据：No abstract-level evidence of code release for mock-smoke-2024-01 (code_url is a mock metadata field, not abstract content).；No comparative synthesis across the three papers addressing the research goal of comparing method characteristics.；No abstract-level dataset link or access conditions for SmokeBench in mock-smoke-2024-01.
