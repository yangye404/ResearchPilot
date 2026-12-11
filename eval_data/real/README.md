# 本地真实评估数据目录

把真实评估数据放在这里，例如：

```text
eval_data/real/my-dataset/
├── dataset.json
├── corpus.jsonl
├── queries.jsonl
└── pdfs/                 # 可选，默认不提交
```

该目录下的数据默认被 `.gitignore` 忽略。请先阅读
[../README.md](../README.md) 的格式、标注规则与指标定义。

## 单篇真实论文快速流程

可以直接复用内置 arXiv + PDF 管线生成数据集，不需要手工拼 JSON：

```powershell
python -m researchpilot real-acquire `
    --arxiv-id 2011.04863 `
    --dataset-dir eval_data/real/pilot_smoke_detection

python -m researchpilot real-run `
    --dataset eval_data/real/pilot_smoke_detection `
    --out-dir reports/real_pilot_smoke_detection `
    --mode offline --retrieval keyword --fulltext-paragraphs 12
```

`real-acquire` 默认只获取 1 篇，并记录 PDF SHA-256、解析器版本、获取时间、
许可状态（无法确认时为 `unknown`）、失败阶段与诊断信息。`real-run` 固定该论文，
逐条运行 `queries.jsonl` 中的问题。

`real-run` 会生成两份独立记录：

* `machine_verification.json`：自动规则与模型辅助核验；
* `human_review.pending.json`：待人工填写的复核模板，默认 `review_status=pending`。

只有人工填写 `citations_exist`、`citations_support_claims`、`human_judgment`
等字段后，才形成人工复核记录。自动核验不能被称为人工验证。

## 手工数据集流程

1. 确认论文 PDF 的使用与再分发许可；
2. 用现有 PDF 解析流程得到 `PaperParagraph` 字段，导出 `corpus.jsonl`；
3. 人工编写并复核 `queries.jsonl`，只把确认段落标为 `confirmed`；
4. 运行数据校验：

```powershell
python -m researchpilot.evaluation --dataset eval_data/real/my-dataset --validate-only
```

5. 校验通过后运行真实评估，建议把报告写到独立的真实评估文件名，避免覆盖
   阶段四 B 的合成报告。
