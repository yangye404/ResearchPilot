# 真实论文检索评估数据

本目录只提供**格式说明与本地数据约定**，仓库中不包含真实论文、PDF、
人工标注或真实评估指标。没有本地真实语料时，评估命令会明确报错，不会用
`evaluation.py` 中的合成语料代替。

真实数据建议放在 `eval_data/real/<dataset-name>/`。该目录默认被 `.gitignore`
忽略，避免把受版权或许可限制的 PDF、段落文本和标注误提交。

## 目录约定

```text
eval_data/
├── README.md
└── real/
    ├── README.md
    └── <dataset-name>/          # 默认不进入 Git
        ├── dataset.json         # 可选，但真实评估强烈建议提供
        ├── corpus.jsonl         # 每行一篇论文及段落
        ├── queries.jsonl        # 每行一条查询及人工标注
        └── pdfs/                # 可选；默认不提交
```

`--dataset` 也可以指向单个 `.json` 文件：

```json
{
  "manifest": {"name": "my-real-dataset", "version": "1"},
  "papers": [],
  "queries": []
}
```

## `dataset.json`

```json
{
  "name": "wildfire-smoke-real-v1",
  "version": "1",
  "description": "已获得本地许可的论文段落评估集",
  "license": "逐篇记录在 corpus.jsonl 中；使用前请再次确认再分发许可",
  "annotation_protocol": "标注者先阅读查询与段落，只把能直接回答查询的段落标为 confirmed；模型候选只标为 candidate。",
  "corpus_file": "corpus.jsonl",
  "queries_file": "queries.jsonl"
}
```

`license`、`annotation_protocol` 会写入评估报告，便于审计。每篇论文还必须在
`corpus.jsonl` 中单独记录 `license`。

## `corpus.jsonl`

每行是一个 JSON 对象。下面只是**字段模板**，尖括号内容不是可运行数据：

```json
{
  "paper": {
    "paper_id": "<stable-paper-id>",
    "title": "<paper title>",
    "authors": ["<author>"],
    "year": 2024,
    "abstract": "<abstract>",
    "keywords": ["<keyword>"],
    "source_url": "https://<original-abstract-page>",
    "pdf_url": "https://<original-pdf-url>",
    "source": "arxiv",
    "is_simulated": false,
    "categories": ["cs.CV"]
  },
  "pdf_sha256": "<64 lowercase hex characters>",
  "pdf_path": "pdfs/<local-file>.pdf",
  "license": "<license or redistribution note>",
  "parser": "pymupdf",
  "parser_version": "<parser version>",
  "parser_config": {
    "max_paragraph_chars": 1200,
    "min_paragraph_chars": 25
  },
  "parse_status": "parsed",
  "parse_message": null,
  "retrieved_at": "2026-10-17T12:00:00+08:00",
  "paragraphs": [
    {
      "paper_id": "<stable-paper-id>",
      "paragraph_id": "p0001",
      "section": "abstract",
      "page_start": 1,
      "page_end": 1,
      "text": "<verbatim paragraph text>"
    }
  ]
}
```

要求：

* `paper.is_simulated` 必须是 `false`，`paper.source` 不能是 `mock`；
* `pdf_sha256` 是 PDF 文件内容的 SHA-256，不是文件名或 URL 的哈希；
* `paragraphs` 必须来自实际解析结果，`paragraph_id` 在论文内唯一；
* `page_start <= page_end`，页码是 PDF 页面序号；
* `parser` / `parser_version` / `parser_config` 用于记录解析版本；
* `parse_status` 取 `parsed` / `empty_text` / `parse_failed` / `unavailable`；
  非 `parsed` 的论文可以没有段落，校验器会把它与普通“无段落”区分开；
* `pdf_path` 可选。若提供且文件存在，校验器会重新计算并比对 SHA-256；
  原始 PDF 默认不提交；
* `license` 必填。不要假设所有 PDF 都允许再分发。

如果已有项目生成的 `FullTextDocument`，可以直接复用现有解析结果：

```python
from researchpilot.evaluation_data import evaluation_paper_from_document

record = evaluation_paper_from_document(
    paper,
    document,
    pdf_sha256="<64 lowercase hex characters>",
    license="<license note>",
)
```

不会重新下载或解析 PDF；`download_failed` / `not_available` 等状态会映射为
`parse_status="unavailable"`，`empty_text` / `parse_failed` 保持原语义。

计算 PDF 哈希：

```powershell
Get-FileHash .\pdfs\<file>.pdf -Algorithm SHA256
```

## `queries.jsonl`

```json
{
  "query_id": "q-method-001",
  "text": "<natural language query>",
  "category": "method",
  "notes": "<optional reviewer note>",
  "relevant": [
    {
      "paper_id": "<stable-paper-id>",
      "paragraph_id": "p0003",
      "status": "confirmed",
      "rationale": "<why this paragraph answers the query>"
    },
    {
      "paper_id": "<another-paper-id>",
      "paragraph_id": "p0002",
      "status": "candidate",
      "rationale": "<model or annotator candidate; not ground truth>"
    }
  ]
}
```

标注规则：

* `confirmed`：人工复核后确认能直接支持该查询的段落；
* `candidate`：模型或人工候选，**不参与任何指标**；
* 一条查询可以有多个 confirmed 段落，也可以暂时没有 confirmed 段落；
* 推荐类别：`method`、`dataset`、`model_structure`、`metric`、`ablation`、
  `cross_paper`、`other`；
* 不要为了让某个策略得分更高而删改标注或删除失败查询。

## 指标规则

* 只有 `confirmed` 标注进入指标；`candidate` 只用于复核。
* **计分查询**：至少有一个 confirmed 相关段落的查询。
* **Hit@K**：前 K 条候选中至少有一个 confirmed 相关段落。
* **MRR**：第一个 confirmed 相关段落排名的倒数；未命中为 0。
* **Recall@K**：前 K 条命中的 confirmed 段落数 / 该查询全部 confirmed 段落数。
* 没有 confirmed 标注的查询不进入 Hit@K、MRR、Recall@K 的任何分母，
  在报告中单独列为“未计分查询”。
* 所有策略使用同一份段落快照、同一批查询、同一组过滤条件、同一
  `top_k` / `candidate_k` / `rrf_k`。

## 离线评估

```powershell
# 只校验数据，不加载 BGE
python -m researchpilot.evaluation --dataset eval_data/real/<dataset> --validate-only

# 真实语料评估；BGE 模型需已缓存或指向本地模型目录
python -m researchpilot.evaluation `
    --dataset eval_data/real/<dataset> `
    --embedding bge `
    --model D:\models\bge-small-en-v1.5 `
    --top-k 5 --candidate-k 20 --rrf-k 60 `
    --out reports/retrieval_eval_real_<dataset>.md `
    --json-out reports/retrieval_eval_real_<dataset>.json

# 完全离线的管线自检（Hashing 不代表语义效果）
python -m researchpilot.evaluation `
    --dataset eval_data/real/<dataset> --embedding hashing --json
```

阶段四 B 的合成评估命令保持不变：

```powershell
python -m researchpilot.evaluation --embedding hashing --out reports/retrieval_eval_hashing.md
python -m researchpilot.evaluation --embedding bge --out reports/retrieval_eval_bge.md `
    --json-out reports/retrieval_eval_bge.json
```

真实评估不会自动写入合成报告文件名；如需覆盖，必须显式加 `--force`。

## 许可与隐私

* 不提交真实 PDF、段落全文或标注，除非你已确认许可允许再分发。
* `eval_data/real/*` 默认被忽略；确认许可后可对经过审核的小型标注文件
  使用 `git add -f`，但不要提交 PDF、模型权重、FAISS 索引或密钥。
* 评估输出只记录论文 ID、段落 ID、排名和指标，不复制无关全文。
