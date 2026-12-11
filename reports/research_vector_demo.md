# ResearchPilot 研究报告

> **数据来源声明**：本报告基于**本地模拟论文数据集**生成，所有 `source_url` 均指向不可解析的 `example.invalid` 域名。**这不是真实文献调研结果**，不得用于学术引用或事实判断。

- **请求 ID**：`f86cdb8b28fd`
- **生成时间**：2026-10-17T13:14:29+08:00
- **工作流状态**：`report_ready`
- **证据返工次数**：0

## 1. 研究问题概述

**研究问题**：How do temporal attention features improve wildfire smoke detection? 2024-2026

**主题**：How do temporal attention features improve wildfire smoke detection?　**年份范围**：2024–2026

**研究目标**

- 梳理 How do temporal attention features improve wildfire smoke detection? 的主要方法与证据

**约束**

- 仅使用检索到的论文元数据与摘要
- 证据核验范围限于标题与摘要，不涉及全文
- 不引用未提供的外部来源

## 2. 检索范围与数据来源

- **数据来源**：当前检索结果为本地模拟数据集，来源域名 example.invalid 不可解析，不代表任何真实发表文献。
- **候选论文数**：2
- **检索状态**：`ok`（候选池 2 条，最终返回 2 条）
- **检索查询**：How do temporal attention features improve wildfire smoke detection
- **证据范围**：全文段落 + 标题摘要
- **全文获取**：2/2 篇已解析（3 页 / 8 段）；失败或不可用 0 篇

## 3. 候选论文列表

| # | 标题 | 年份 | 来源 | 论文 ID | 摘要页 | PDF |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | Temporal Attention for Wildfire Smoke Detection | 2025 | mock | `demo-vec-a` | [摘要页](https://example.invalid/demo/vec-a) | [PDF](https://example.invalid/demo/vec-a.pdf) |
| 2 | Wildfire Smoke Detection with Weak Supervision | 2024 | mock | `demo-vec-b` | [摘要页](https://example.invalid/demo/vec-b) | [PDF](https://example.invalid/demo/vec-b.pdf) |

## 4. 论文方法与贡献对比

### Temporal Attention for Wildfire Smoke Detection

- **作者**：A. Chen
- **来源**：`mock`（模拟数据）
- **论文 ID**：`demo-vec-a`
- **摘要页**：https://example.invalid/demo/vec-a
- **PDF**：https://example.invalid/demo/vec-a.pdf
- **当前分析依据**：全文段落（可追溯到页码）

> 以下字段由模型基于**摘要与全文段落**归纳；下方「原文证据」逐字来自解析文本。

- **研究问题**：Early wildfire smoke detection remains challenging in surveillance video.
- **方法**：未在所选全文段落中明确说明方法
- **主要贡献**：未在所选全文段落中明确说明
- **实验证据**：未提供（所选全文段落中未说明实验设置或结果）
- **局限性**：未在所选全文段落中明确说明
- **证据引用**：demo-vec-a；https://example.invalid/demo/vec-a；demo-vec-a#p0001；demo-vec-a#p0003；demo-vec-a#p0005
- **置信度（启发式）**：0.45（自评分数，非统计校准概率）

**原文证据**

- `p0001`（abstract · p.1）：「Early wildfire smoke detection remains challenging in surveillance video.」
- `p0003`（method · p.1）：「We combine a MobileNetV3 backbone with a temporal attention module for smoke detection.」
- `p0005`（conclusion · p.2）：「Temporal features make the detector robust to slow-moving plumes.」

### Wildfire Smoke Detection with Weak Supervision

- **作者**：B. Li
- **来源**：`mock`（模拟数据）
- **论文 ID**：`demo-vec-b`
- **摘要页**：https://example.invalid/demo/vec-b
- **PDF**：https://example.invalid/demo/vec-b.pdf
- **当前分析依据**：全文段落（可追溯到页码）

> 以下字段由模型基于**摘要与全文段落**归纳；下方「原文证据」逐字来自解析文本。

- **研究问题**：Wildfire smoke detection with few labels is still underexplored.
- **方法**：未在所选全文段落中明确说明方法
- **主要贡献**：未在所选全文段落中明确说明
- **实验证据**：Accuracy drops by 3.1 points when the annotation budget is halved.
- **局限性**：未在所选全文段落中明确说明
- **证据引用**：demo-vec-b；https://example.invalid/demo/vec-b；demo-vec-b#p0001；demo-vec-b#p0002；demo-vec-b#p0003
- **置信度（启发式）**：0.45（自评分数，非统计校准概率）

**原文证据**

- `p0001`（abstract · p.1）：「Wildfire smoke detection with few labels is still underexplored.」
- `p0002`（method · p.1）：「A vision transformer is fine-tuned with weak supervision and pseudo labels.」
- `p0003`（results · p.1）：「Accuracy drops by 3.1 points when the annotation budget is halved.」

## 5. 复现难度与风险对比

| 论文 | 代码 | 数据集 | 算力需求 | 难度 | 主要风险 |
| --- | --- | --- | --- | --- | --- |
| Temporal Attention for Wildfire Smoke Detection | not_provided | unknown | unknown | unknown | 论文未提供代码链接，需要自行实现；摘要未说明数据集获取方式；摘要未说明算力或训练时长 |
| Wildfire Smoke Detection with Weak Supervision | not_provided | unknown | unknown | unknown | 论文未提供代码链接，需要自行实现；摘要未说明数据集获取方式；摘要未说明算力或训练时长 |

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

- **谨慎复现**：Temporal Attention for Wildfire Smoke Detection、Wildfire Smoke Detection with Weak Supervision（存在代码/数据/算力信息缺口）
- **下一步**：接入真实学术 API 与全文后，重新执行本工作流以替换模拟结论。

## 8. 局限性与待补充证据

- 论文数据为**模拟数据**，不代表真实发表文献。
- 部分论文已解析全文文本，但表格、公式与图表未单独解析；页码为 PDF 页面序号。
- 未接入真实学术 API，检索结果不代表领域研究现状。
- 复现难度是基于元数据的启发式判断，未经实际复现验证。
