# ResearchPilot 真实论文端到端验证

> **数据分类**：本报告只使用一篇从真实学术来源获取并解析的论文。`real=True`、`paper.is_simulated=false`，没有使用 `[TEST FIXTURE ONLY]` 数据。

## 来源与数据完整性

- **分类代码**：`real_academic_paper`
- **论文**：STCNet: Spatio-Temporal Cross Network for Industrial Smoke Detection
- **作者**：Yichao Cao、Qingfei Tang、Xiaobo Lu、Fan Li、Jinde Cao
- **年份**：2020
- **来源**：`arxiv` / `2011.04863`
- **摘要页**：https://arxiv.org/abs/2011.04863v1
- **PDF**：https://arxiv.org/pdf/2011.04863v1
- **PDF SHA-256**：`da86781a5dea105c1176b7d5b8b1c0134f912f58fcc6b02907d750bccb9a512b`
- **获取时间**：2026-10-17T20:10:53+08:00
- **许可记录**：unknown: license/use restrictions were not verified; consult source_url before redistribution
- **解析器**：`pymupdf 1.28.2`
- **解析结果**：`parsed`，10 页 / 164 段
- **数据集指纹**：`40b81c39bbc181b18b9d83acece5d21c72246fef03cf006b607da954f679dea5`
- **数据集路径**：`G:\ResearchPilot\eval_data\real\pilot_smoke_detection`

## 运行配置

- **Agent 模型模式**：`live:deepseek/deepseek-chat`
- **检索模式**：`keyword`
- **每问全文段落上限**：12
- **运行时间**：2026-10-17T20:15:21+08:00

## 自动核验结果

| 问题 | 工作流状态 | 全文证据 | 引用可定位 | 引用/摘录不一致 | 无依据数值问题 | 核验通过 |
| --- | --- | --- | --- | --- | --- | --- |
| q01-core-method | `report_ready_with_issues` | 是 | 是 | 0 | 0 | 否 |
| q02-model-inputs | `report_ready_with_issues` | 是 | 是 | 0 | 0 | 否 |
| q03-data-and-metrics | `report_ready_with_issues` | 是 | 是 | 0 | 0 | 否 |
| q04-reported-results | `report_ready_with_issues` | 是 | 是 | 0 | 0 | 否 |
| q05-reproduction-gaps | `report_ready_with_issues` | 是 | 是 | 0 | 0 | 否 |

- **自动核验状态**：`completed_with_issues`
- **自动核验说明**：自动流程已执行，但至少一个问题未通过最终证据核验，或存在未完成运行、证据定位、引用一致性/数值问题；需查看逐问结果与人工复核模板。
- **人工复核状态**：`pending`。`human_review.pending.json` 只是待填写模板；本报告不把自动规则或模型自评称为人工验证。

## 检索指标

> **未计算 Hit@K、MRR 或 Recall@K。** 当前数据集只有五个验证问题，没有任何 `confirmed` 人工相关性标注，因此不存在可用于检索指标的真值。

## 逐问题结果

### q01-core-method

**问题**：What is the core method proposed by the paper?

- **Agent 回答文件**：`q01-core-method.md`
- **完整 JSON**：`q01-core-method.json`
- **实际证据段落**：`2011.04863#p0001`、`2011.04863#p0007`、`2011.04863#p0011`、`2011.04863#p0012`、`2011.04863#p0019`、`2011.04863#p0022`、`2011.04863#p0039`、`2011.04863#p0042`、`2011.04863#p0044`、`2011.04863#p0073`、`2011.04863#p0080`、`2011.04863#p0097`
- **核验范围**：`fulltext`
- **错误类别**：无

### q02-model-inputs

**问题**：What input information does the model use?

- **Agent 回答文件**：`q02-model-inputs.md`
- **完整 JSON**：`q02-model-inputs.json`
- **实际证据段落**：`2011.04863#p0001`、`2011.04863#p0012`、`2011.04863#p0037`、`2011.04863#p0039`、`2011.04863#p0042`、`2011.04863#p0043`、`2011.04863#p0049`、`2011.04863#p0057`、`2011.04863#p0059`、`2011.04863#p0073`、`2011.04863#p0080`、`2011.04863#p0096`
- **核验范围**：`fulltext`
- **错误类别**：无

### q03-data-and-metrics

**问题**：What datasets and evaluation metrics are used?

- **Agent 回答文件**：`q03-data-and-metrics.md`
- **完整 JSON**：`q03-data-and-metrics.json`
- **实际证据段落**：`2011.04863#p0001`、`2011.04863#p0011`、`2011.04863#p0012`、`2011.04863#p0039`、`2011.04863#p0040`、`2011.04863#p0044`、`2011.04863#p0049`、`2011.04863#p0056`、`2011.04863#p0071`、`2011.04863#p0073`、`2011.04863#p0100`、`2011.04863#p0105`
- **核验范围**：`fulltext`
- **错误类别**：无

### q04-reported-results

**问题**：What experimental results are reported?

- **Agent 回答文件**：`q04-reported-results.md`
- **完整 JSON**：`q04-reported-results.json`
- **实际证据段落**：`2011.04863#p0001`、`2011.04863#p0030`、`2011.04863#p0039`、`2011.04863#p0040`、`2011.04863#p0041`、`2011.04863#p0044`、`2011.04863#p0065`、`2011.04863#p0073`、`2011.04863#p0078`、`2011.04863#p0081`、`2011.04863#p0088`、`2011.04863#p0106`
- **核验范围**：`fulltext`
- **错误类别**：无

### q05-reproduction-gaps

**问题**：Which implementation details or reproduction conditions remain undisclosed?

- **Agent 回答文件**：`q05-reproduction-gaps.md`
- **完整 JSON**：`q05-reproduction-gaps.json`
- **实际证据段落**：`2011.04863#p0001`、`2011.04863#p0039`、`2011.04863#p0044`、`2011.04863#p0051`、`2011.04863#p0052`、`2011.04863#p0060`、`2011.04863#p0065`、`2011.04863#p0070`、`2011.04863#p0073`、`2011.04863#p0075`、`2011.04863#p0077`、`2011.04863#p0107`
- **核验范围**：`fulltext`
- **错误类别**：无

## 尚未完成的验证

- 人工逐条阅读并确认引用是否支持结论；
- 人工检查是否遗漏关键证据；
- 人工核对实验数值与原文条件；
- 在增加 `confirmed` 标注后运行真实检索指标评估。

## 文件边界

- 自动核验：`machine_verification.json`
- 待人工填写的复核：`human_review.pending.json`
- 运行与数据来源清单：`run_manifest.json` 与数据集目录中的 `acquisition.json`
