# ResearchPilot 研究报告

> **数据来源声明**：本报告基于**本地模拟论文数据集**生成，所有 `source_url` 均指向不可解析的 `example.invalid` 域名。**这不是真实文献调研结果**，不得用于学术引用或事实判断。

- **请求 ID**：`ff964ad8a433`
- **生成时间**：2026-10-17T12:46:58+08:00
- **工作流状态**：`report_ready`
- **证据返工次数**：0

## 1. 研究问题概述

**研究问题**：请分析 2024—2026 年深度学习烟雾检测研究

**主题**：深度学习烟雾检测　**年份范围**：2024–2026

**研究目标**

- 梳理 深度学习烟雾检测 的主要方法与证据

**约束**

- 仅使用检索到的论文元数据与摘要
- 证据核验范围限于标题与摘要，不涉及全文
- 不引用未提供的外部来源

## 2. 检索范围与数据来源

- **数据来源**：当前检索结果为本地模拟数据集，来源域名 example.invalid 不可解析，不代表任何真实发表文献。
- **候选论文数**：1
- **检索状态**：`ok`（远程候选 1 条，最终返回 1 条）
- **检索查询**：深度学习烟雾检测
- **证据范围**：全文段落 + 标题摘要
- **全文获取**：1/1 篇已解析（2 页 / 5 段）；失败或不可用 0 篇

## 3. 候选论文列表

| # | 标题 | 年份 | 来源 | 论文 ID | 摘要页 | PDF |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | Deep Learning for Early Smoke Detection | 2025 | mock | `demo-fulltext-001` | [摘要页](https://example.invalid/demo/demo-fulltext-001) | [PDF](https://example.invalid/demo/demo-fulltext-001.pdf) |

## 4. 论文方法与贡献对比

### Deep Learning for Early Smoke Detection

- **作者**：Demo Author
- **来源**：`mock`（模拟数据）
- **论文 ID**：`demo-fulltext-001`
- **摘要页**：https://example.invalid/demo/demo-fulltext-001
- **PDF**：https://example.invalid/demo/demo-fulltext-001.pdf
- **当前分析依据**：全文段落（可追溯到页码）

> 以下字段由模型基于**摘要与全文段落**归纳；下方「原文证据」逐字来自解析文本。

- **研究问题**：Early smoke detection remains challenging in surveillance video.
- **方法**：On the SmokeBench dataset the model reports 94.2 percent accuracy and 12 FPS on one GPU.
- **主要贡献**：未在所选全文段落中明确说明
- **实验证据**：On the SmokeBench dataset the model reports 94.2 percent accuracy and 12 FPS on one GPU.
- **局限性**：未在所选全文段落中明确说明
- **证据引用**：demo-fulltext-001；https://example.invalid/demo/demo-fulltext-001；demo-fulltext-001#p0001；demo-fulltext-001#p0003；demo-fulltext-001#p0004
- **置信度（启发式）**：0.45（自评分数，非统计校准概率）

**原文证据**

- `p0001`（abstract · p.1）：「Early smoke detection remains challenging in surveillance video.」
- `p0003`（method · p.1）：「We combine a MobileNetV3 backbone with a temporal attention module for smoke detection.」
- `p0004`（experiments · p.2）：「On the SmokeBench dataset the model reports 94.2 percent accuracy and 12 FPS on one GPU.」

## 5. 复现难度与风险对比

| 论文 | 代码 | 数据集 | 算力需求 | 难度 | 主要风险 |
| --- | --- | --- | --- | --- | --- |
| Deep Learning for Early Smoke Detection | not_provided | unknown | unknown | unknown | 论文未提供代码链接，需要自行实现；摘要未说明数据集获取方式；摘要未说明算力或训练时长 |

## 6. 证据核验结果

- **核验结论**：通过
- **核验范围**：全文段落（`fulltext`）；未读取图表、公式或网页
- **是否建议返工**：否
- **核验摘要**：未在标题与摘要范围内发现无来源的结论。核验范围仅限摘要。

**问题清单**

_未发现问题。_

**无来源断言**

- 无

**缺失证据**

- 无

## 7. 研究建议

- **谨慎复现**：Deep Learning for Early Smoke Detection（存在代码/数据/算力信息缺口）
- **下一步**：接入真实学术 API 与全文后，重新执行本工作流以替换模拟结论。

## 8. 局限性与待补充证据

- 论文数据为**模拟数据**，不代表真实发表文献。
- 部分论文已解析全文文本，但表格、公式与图表未单独解析；页码为 PDF 页面序号。
- 未接入真实学术 API，检索结果不代表领域研究现状。
- 复现难度是基于元数据的启发式判断，未经实际复现验证。
